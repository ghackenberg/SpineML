"""Verwaltet das Dreamer-Gesamtmodell und steuert seine getrennten Trainingsphasen."""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import pickle
import sys
from time import perf_counter, time_ns

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.utils import configure_logger

from .EpisodeReplayBuffer import positive_integer
from .DreamerEpisodeRunner import DreamerEpisodeRunner
from .DreamerNetworks import DreamerPolicy
from .EpisodeFileDataset import EpisodeFileDataset
from .EpisodeReplayBuffer import EpisodeReplayBuffer


class DreamerModel(BaseAlgorithm):
    """Das Weltmodell lernt reale Verläufe; Actor und Critic lernen in seiner Vorstellung."""

    policy_aliases = {"DreamerPolicy": DreamerPolicy, "CandidateDreamerPolicy": DreamerPolicy}

    def __init__(
        self,
        policy=DreamerPolicy,
        env=None,
        learning_rate=0.0003,
        batch_size=8,
        sequence_length=32,
        imagination_horizon=15,
        gamma=1.0,
        policy_kwargs=None,
        environment_creators=None,
        seed=None,
        device="cuda",
        verbose=0,
        tensorboard_log=None,
        _init_setup_model=True,
        observation_space=None,
        action_space=None,
        network_schema=None,
    ):
        if str(device).split(":", 1)[0] != "cuda":
            raise ValueError("Dreamer benötigt eine CUDA-GPU; kein CPU-Fallback.")
        if not torch.cuda.is_available():
            raise ValueError("CUDA ist für Dreamer in dieser PyTorch-Installation nicht verfügbar.")
        selected_policy_kwargs = dict(policy_kwargs or {})
        if network_schema is not None:
            selected_policy_kwargs["network_schema"] = network_schema
        selected_policy_kwargs["imagination_horizon"] = positive_integer(
            "imagination_horizon", imagination_horizon,
        )
        if not math.isfinite(gamma) or not 0 < gamma <= 1:
            raise ValueError("gamma muss größer als 0 und höchstens 1 sein.")
        selected_policy_kwargs["gamma"] = float(gamma)
        super().__init__(
            policy, env, learning_rate, policy_kwargs=selected_policy_kwargs,
            seed=seed, device=device, verbose=verbose, tensorboard_log=tensorboard_log,
            support_multi_env=True, supported_action_spaces=(spaces.Discrete,),
        )
        if observation_space is not None:
            self.observation_space = observation_space
        if action_space is not None:
            self.action_space = action_space
        self.network_schema = selected_policy_kwargs.get("network_schema")
        self.batch_size = positive_integer("batch_size", batch_size)
        self.sequence_length = positive_integer("sequence_length", sequence_length)
        self.imagination_horizon = int(imagination_horizon)
        self.gamma = float(gamma)
        self.environment_creators = environment_creators
        self.replay_buffer = None
        self._replay_rng = np.random.default_rng(seed)
        self._episode_runner = None
        self.total_episodes = 0
        self.episodes_collected = 0
        self.completed_episodes = 0
        self.truncated_episodes = 0
        self.collected_transitions = 0
        self.completed_batches = 0
        self.policy_version = 0
        self.worker_pids = []
        self.last_loss = None
        self.last_train_metrics = {}
        self.last_validation_metrics = {}
        self.training_phase = "not_started"
        self.phase_progress = {}
        self.phase_elapsed_seconds = {}
        self.world_model_updates_completed = 0
        self.imagination_updates_completed = 0
        # Beim Laden muss diese Version aus der gespeicherten Datei stammen.
        self.input_schema_version = 6 if _init_setup_model else None
        if _init_setup_model:
            self._setup_model()

    def _setup_model(self):
        if self.input_schema_version != 6:
            raise ValueError("Dreamer benötigt Schema 6 mit Restanzahlen ausschließlich je Route. Ältere Netzstände bitte neu trainieren.")
        if self.network_schema is None:
            raise ValueError("Dreamer benötigt das aktuelle Beobachtungsschema. Alte Netzstände bitte neu trainieren.")
        if not issubclass(self.policy_class, DreamerPolicy):
            raise ValueError("DreamerModel benötigt DreamerPolicy.")
        self._setup_lr_schedule()
        self.set_random_seed(self.seed)
        self.policy = self.policy_class(
            self.observation_space, self.action_space, self.lr_schedule,
            **self.policy_kwargs,
        ).to(self.device)

    def _get_torch_save_params(self):
        return ["policy", "policy.optimizer"], []

    @classmethod
    def load(cls, path, env=None, device="cuda", **kwargs):
        return super().load(path, env=env, device=device, **kwargs)

    def _excluded_save_params(self):
        excluded = super()._excluded_save_params()
        excluded.extend((
            "environment_creators", "_episode_runner", "replay_buffer",
            "replay_episodes", "replay_transitions",  # Alte gespeicherte Einstellungen nicht erneut schreiben.
        ))
        return excluded

    def save_replay_buffer(self, path):
        """Speichert den Sequenzspeicher separat; nur eigenen Pickle-Dateien vertrauen."""
        with Path(path).open("wb") as stream:
            pickle.dump(self.replay_buffer, stream, protocol=pickle.HIGHEST_PROTOCOL)

    def _prepare_training(self, total_episodes, callback):
        # Keine Salabim-Episode im Hauptprozess starten: nur Zähler und Anzeige vorbereiten.
        self.total_episodes = positive_integer("total_episodes", total_episodes)
        self.episodes_collected = 0
        self.completed_episodes = 0
        self.truncated_episodes = 0
        self.num_timesteps = 0
        self.collected_transitions = 0
        self.completed_batches = 0
        self._episode_num = 0
        self._num_timesteps_at_start = 0
        self._current_progress_remaining = 1.0
        self.start_time = time_ns()
        self.worker_pids = []
        self.last_validation_metrics = {}
        self.phase_elapsed_seconds = {}
        self.world_model_updates_completed = 0
        self.imagination_updates_completed = 0
        self.ep_info_buffer = deque(maxlen=self._stats_window_size)
        self.ep_success_buffer = deque(maxlen=self._stats_window_size)
        if not self._custom_logger:
            self._logger = configure_logger(self.verbose, self.tensorboard_log, "DreamerModel", True)
        return self._init_callback(callback)

    def _record_episode(self, episode, callback, store_in_replay=True):
        decisions = len(episode["actions"])
        self.num_timesteps += decisions
        self.collected_transitions += decisions
        self.episodes_collected += 1
        info = dict(episode["info"])
        if episode["truncated"] or info.get("training_limit_terminated", False):
            self.truncated_episodes += 1
        else:
            self.completed_episodes += 1
        self._episode_num += 1
        if store_in_replay:
            self.replay_buffer.add(episode)
        if episode["worker_pid"] not in self.worker_pids:
            self.worker_pids.append(episode["worker_pid"])
        info.update({
            "policy_version": episode["policy_version"],
            "worker_pid": episode["worker_pid"],
            "worker_id": episode["worker_id"],
            "episode_elapsed_seconds": episode["elapsed_seconds"],
        })
        dones = np.array([True])
        self._update_info_buffer([info], dones)
        callback.update_locals({"infos": [info], "dones": dones})
        return callback.on_step()

    def _report_phase(self, phase, completed, total, phase_callback, metrics=None):
        self.training_phase = phase
        self.phase_progress = {"completed": completed, "total": total}
        if phase_callback is not None:
            phase_callback(phase, completed, total, dict(metrics or {}))

    def _learn_offline_updates(self, phase, updates, phase_callback):
        # Hier sind sämtliche Simulations-Worker bereits beendet.
        started_at = perf_counter()
        self._report_phase(phase, 0, updates, phase_callback)
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        try:
            for update in range(updates):
                windows = self.replay_buffer.sample_sequences(
                    self.batch_size, self.sequence_length, self._replay_rng,
                )
                if phase == "world_model":
                    metrics = self.policy.train_world_model(windows)
                    self.world_model_updates_completed += 1
                else:
                    metrics = self.policy.train_imagination(windows)
                    self.imagination_updates_completed += 1
                self.last_train_metrics = {}
                for name, value in metrics.items():
                    value = float(value)
                    if not math.isfinite(value):
                        raise ValueError(f"Dreamer lieferte eine nichtendliche Trainingskennzahl: {name}.")
                    self.last_train_metrics[name] = value
                    self.logger.record(f"{phase}/{name}", value)
                self.last_loss = self.last_train_metrics.get("loss")
                self._n_updates += 1
                self.completed_batches += 1
                self.logger.record(f"{phase}/updates", update + 1)
                self.logger.dump(step=self._n_updates)
                self._report_phase(phase, update + 1, updates, phase_callback, self.last_train_metrics)
        finally:
            self.phase_elapsed_seconds[phase] = perf_counter() - started_at

    def learn(
        self, total_episodes, callback=None, *, world_model_updates=10,
        imagination_updates=10, phase_callback=None, data_directory=None,
    ):
        """Sammelt zuerst Daten und trainiert danach ohne weitere Salabim-Aufrufe."""
        total_episodes = positive_integer("total_episodes", total_episodes)
        if total_episodes < 2:
            raise ValueError("Die getrennten Dreamer-Phasen benötigen mindestens zwei Episoden: Lernen und Prüfung.")
        world_model_updates = positive_integer("world_model_updates", world_model_updates)
        imagination_updates = positive_integer("imagination_updates", imagination_updates)
        if not self.environment_creators:
            raise ValueError("Dreamer benötigt environment_creators für unabhängige Simulations-Worker.")
        callback = self._prepare_training(total_episodes, callback)
        callback.on_training_start(locals(), globals())
        try:
            validation_replay = self._collect_episodes(
                total_episodes, callback, phase_callback, data_directory,
            )
            if self.training_phase == "cancelled":
                return self
            self._learn_offline_updates("world_model", world_model_updates, phase_callback)
            self._validate_world_model(validation_replay, phase_callback)
            # Ab hier bleiben Encoder, Dynamik, Decoder und Vorhersageköpfe unverändert.
            self._learn_offline_updates("imagination", imagination_updates, phase_callback)
            self.policy_version += 1
            self._report_phase("finished", 1, 1, phase_callback)
        finally:
            callback.on_training_end()
        return self

    def _collect_episodes(self, total_episodes, callback, phase_callback, data_directory):
        """Sammelt reale Episoden und hält eine davon für die Weltmodellprüfung zurück."""
        validation_replay = EpisodeReplayBuffer(1, sys.maxsize)
        if data_directory is None:
            self.replay_buffer = EpisodeReplayBuffer(total_episodes, sys.maxsize)
        else:
            self.replay_buffer = EpisodeFileDataset(data_directory)
        started_at = perf_counter()
        self._report_phase("collection", 0, total_episodes, phase_callback)
        self._episode_runner = DreamerEpisodeRunner(
            self.environment_creators, self.observation_space, self.action_space,
            self.policy.inference_kwargs(), self.seed or 0,
        )
        callback.on_rollout_start()
        try:
            self._episode_runner.start(
                self.policy.inference_state_dict(), self.policy_version, total_episodes=total_episodes,
            )
            while not self._episode_runner.finished:
                episode = self._episode_runner.get_completed()
                if episode is None:
                    continue
                # Diese vollständige Episode wird nie für Parameteränderungen verwendet.
                validation_episode = episode["collection_ticket"] == total_episodes
                if validation_episode:
                    validation_replay.add(episode)
                    if data_directory is not None:
                        path = Path(data_directory) / "validation_episode.pkl"
                        with path.open("xb") as stream:
                            pickle.dump(episode, stream, protocol=pickle.HIGHEST_PROTOCOL)
                if not self._record_episode(episode, callback, store_in_replay=not validation_episode):
                    self.training_phase = "cancelled"
                    return validation_replay
                self._report_phase("collection", self.episodes_collected, total_episodes, phase_callback)
        finally:
            self._episode_runner.close()
            self._episode_runner = None
            self.phase_elapsed_seconds["collection"] = perf_counter() - started_at
        callback.on_rollout_end()
        return validation_replay

    def _validate_world_model(self, validation_replay, phase_callback):
        """Prüft das Weltmodell mit der zurückgehaltenen Episode, ohne weiterzulernen."""
        started_at = perf_counter()
        self._report_phase("validation", 0, 1, phase_callback)
        validation_rng = np.random.default_rng(self.seed)
        windows = validation_replay.sample_sequences(
            self.batch_size, self.sequence_length, validation_rng,
        )
        self.last_validation_metrics = self.policy.validate_sequences(windows)
        self.last_validation_metrics["held_out_episodes"] = len(validation_replay)
        validation_seed = validation_replay.episodes[0].get("seed")
        if validation_seed is not None:
            self.last_validation_metrics["held_out_seed"] = int(validation_seed)
        self.phase_elapsed_seconds["validation"] = perf_counter() - started_at
        self._report_phase("validation", 1, 1, phase_callback, self.last_validation_metrics)

