"""Verwaltet das Dreamer-Gesamtmodell und steuert seine getrennten Trainingsphasen."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
import json
import math
from numbers import Integral
from pathlib import Path
import pickle
import re
import sys
from time import perf_counter, time_ns
from zipfile import ZipFile

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.save_util import open_path
from stable_baselines3.common.utils import configure_logger

from .EpisodeReplayBuffer import positive_integer
from .DreamerEpisodeRunner import DreamerEpisodeRunner
from .DreamerNetworks import DreamerPolicy
from .DreamerArchitecture import DREAMER_ARCHITECTURE_VERSION, DREAMER_TRAINING_CHECKPOINT_VERSION
from .EpisodeFileDataset import EpisodeFileDataset
from .EpisodeStorage import DiskEpisode, open_episode
from .EpisodeReplayBuffer import EpisodeReplayBuffer
from .EpisodeWindowSampling import episode_window
from ..Shared.TrainingCheckpoint import atomic_write, capture_random_state, restore_random_state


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
        # Anzahl vorgestellter Schritte pro Startzustand; das Weltmodell sagt Zustand/Zeitsummen voraus, RLReward bewertet sie ohne Salabim.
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
        self.imagination_update_attempts = 0
        self.imagination_updates_skipped = 0
        self.rounds_completed = 0
        self.round_history = []
        self.validation_episodes_collected = 0
        self.real_policy_evaluation = {}
        self._checkpoint_boundary = False
        self._resume_checkpoint = None
        self._training_configuration = None
        self._validation_files = []
        # Beim Laden muss diese Version aus der gespeicherten Datei stammen.
        self.input_schema_version = 6 if _init_setup_model else None
        self.dreamer_architecture_version = DREAMER_ARCHITECTURE_VERSION if _init_setup_model else None
        if _init_setup_model:
            self._setup_model()

    @staticmethod
    def _require_architecture_version(version):
        if isinstance(version, bool) or not isinstance(version, int) or version != DREAMER_ARCHITECTURE_VERSION:
            raise ValueError(
                "Dieser Dreamer-Netzstand verwendet nicht die aktuelle Weltmodell-Architektur "
                "ohne Aktionskandidaten und mit fester RLReward-Bewertung. "
                "Ältere Netzstände bitte neu trainieren; gelernte Belohnungsköpfe, "
                "Zeitkennzahlen und Episodenmetadaten sind nicht unverändert kompatibel."
            )

    def _require_current_architecture(self):
        self._require_architecture_version(getattr(self, "dreamer_architecture_version", None))

    def _validate_imagination_counters(self):
        names = ("imagination_update_attempts", "imagination_updates_completed", "imagination_updates_skipped")
        values = [getattr(self, name, None) for name in names]
        if (any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values)
                or values[0] != values[1] + values[2]):
            raise ValueError("Die Dreamer-Zähler für versuchte, ausgeführte und übersprungene Actor-Updates sind inkonsistent.")

    def _setup_model(self):
        self._require_current_architecture()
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
        # Reject old architectures before SB3 deserializes large CUDA tensors.
        # Only the plain JSON integer is read here; policy classes are not unpickled.
        stream = open_path(path, "r", suffix="zip")
        owned_stream = isinstance(path, (str, Path))
        position = None if owned_stream else stream.tell()
        try:
            with ZipFile(stream) as archive:
                try:
                    data = json.loads(archive.read("data"))
                except (KeyError, json.JSONDecodeError, UnicodeDecodeError) as error:
                    raise ValueError("Die Datei enthält keine gültigen Dreamer-Modellinformationen.") from error
            if not isinstance(data, dict):
                raise ValueError("Die Datei enthält keine gültigen Dreamer-Modellinformationen.")
            cls._require_architecture_version(data.get("dreamer_architecture_version"))
        finally:
            if owned_stream:
                stream.close()
            else:
                stream.seek(position)
        return super().load(path, env=env, device=device, **kwargs)

    def _excluded_save_params(self):
        excluded = super()._excluded_save_params()
        excluded.extend((
            "environment_creators", "_episode_runner", "replay_buffer",
            "replay_episodes", "replay_transitions",  # Alte gespeicherte Einstellungen nicht erneut schreiben.
            "_training_checkpoint_state", "_resume_checkpoint",
        ))
        return excluded

    def save_training_checkpoint(self, path):
        """Sichert Netze, Adam und den Dateiverlauf nur zwischen vollständig gelernten Runden."""
        if not getattr(self, "_checkpoint_boundary", False) or self._episode_runner is not None:
            raise RuntimeError("Ein Dreamer-Zwischenstand ist nur an einer abgeschlossenen Rundengrenze sicher.")
        self._require_current_architecture()
        self._validate_imagination_counters()
        if self._training_configuration is None:
            raise RuntimeError("Die Dreamer-Trainingsvorbereitung ist noch nicht abgeschlossen.")
        if not isinstance(self.replay_buffer, EpisodeFileDataset):
            raise RuntimeError("Zum Fortsetzen wird der gespeicherte Dreamer-Dateiverlauf benötigt.")
        try:
            directory = self.replay_buffer.directory.relative_to(Path(path).resolve().parent)
        except ValueError as error:
            raise ValueError("Lern-Episoden und Dreamer-Checkpoint müssen im selben Trainingsordner liegen.") from error
        self._training_checkpoint_state = {
            "version": DREAMER_TRAINING_CHECKPOINT_VERSION,
            "dreamer_architecture_version": self.dreamer_architecture_version,
            "configuration": deepcopy(self._training_configuration),
            "total_episodes": self.total_episodes,
            "data_directory": directory.as_posix(),
            "replay": self.replay_buffer.state_dict(),
            "validation_files": deepcopy(self._validation_files),
            "random_state": capture_random_state(),
            "replay_random_state": deepcopy(self._replay_rng.bit_generator.state),
        }
        try:
            self.save(path, include=["_training_checkpoint_state"])
        finally:
            del self._training_checkpoint_state

    @classmethod
    def load_training_checkpoint(cls, path, *, environment_creators=(), device="cuda"):
        """Lädt nur eigene, vertrauenswürdige Trainingsstände samt referenzierter Episodendateien."""
        model = cls.load(path, device=device)
        model._require_current_architecture()
        state = getattr(model, "_training_checkpoint_state", None)
        if not isinstance(state, dict) or state.get("version") != DREAMER_TRAINING_CHECKPOINT_VERSION:
            raise ValueError("Diese Datei enthält keinen fortsetzbaren Dreamer-Trainingsstand.")
        if state.get("dreamer_architecture_version") != DREAMER_ARCHITECTURE_VERSION:
            raise ValueError("Der Dreamer-Trainingsstand gehört zu einer älteren Weltmodell-Architektur.")
        model._validate_imagination_counters()
        relative = state.get("data_directory")
        if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("Ungültiger Lern-Datenpfad im Dreamer-Checkpoint.")
        parent = Path(path).resolve().parent
        directory = (parent / relative).resolve()
        if directory != parent and parent not in directory.parents:
            raise ValueError("Der Lern-Datenpfad verlässt den Trainingsordner.")
        model.replay_buffer = EpisodeFileDataset.from_state(directory, state.get("replay"))
        if len(model.replay_buffer) != model.episodes_collected:
            raise ValueError("Episodenzähler und Dateiverlauf des Dreamer-Checkpoints stimmen nicht überein.")
        if model.policy_version != model.rounds_completed or len(model.round_history) != model.rounds_completed:
            raise ValueError("Der Dreamer-Checkpoint enthält keine abgeschlossene Lerngrenze.")
        model._training_configuration = deepcopy(state["configuration"])
        model._validation_files = deepcopy(state.get("validation_files", []))
        model._load_validation_replay()
        model._replay_rng.bit_generator.state = deepcopy(state["replay_random_state"])
        model.environment_creators = tuple(environment_creators)
        model._episode_runner = None
        model._checkpoint_boundary = True
        model._resume_checkpoint = state
        del model._training_checkpoint_state
        restore_random_state(state["random_state"])
        return model

    def _load_validation_replay(self):
        """Öffnet dieselben Prüfepisoden; zusätzliche Dateien werden nicht als Lerndaten übernommen."""
        files = self._validation_files
        expected = set(self._training_configuration["validation_seeds"])
        if not isinstance(files, list) or len(files) != len(expected):
            raise ValueError("Der Dreamer-Checkpoint enthält keinen vollständigen festen Prüfkorpus.")
        replay = EpisodeReplayBuffer(len(expected), sys.maxsize)
        seen = set()
        for entry in files:
            if not isinstance(entry, dict):
                raise ValueError("Ungültiger Prüfdateieintrag im Dreamer-Checkpoint.")
            name, seed, steps, size = (entry.get(key) for key in ("file", "seed", "steps", "bytes"))
            if (not isinstance(name, str)
                    or re.fullmatch(r"(?:validation_[0-9]{6,}\.pkl|rollout_[0-9a-f]{32}\.episode)", name) is None
                    or isinstance(seed, bool) or not isinstance(seed, int) or seed not in expected or seed in seen
                    or isinstance(steps, bool) or not isinstance(steps, int) or steps < 1
                    or isinstance(size, bool) or not isinstance(size, int) or size < 1):
                raise ValueError("Ungültige Prüfdatei oder Prüf-Seed im Dreamer-Checkpoint.")
            path = self.replay_buffer.directory / name
            if (not path.is_file() or path.is_symlink() or path.resolve().parent != self.replay_buffer.directory
                    or path.stat().st_size != size):
                raise ValueError(f"Gespeicherte Prüfepisode fehlt oder wurde verändert: {name}.")
            if path.suffix == ".episode":
                episode = open_episode(path)
            else:
                # Kompatibilität mit bereits vorhandenen eigenen Trainingsständen.
                with path.open("rb") as stream:
                    episode = pickle.load(stream)
            if episode.get("seed") != seed or len(episode.get("actions", ())) != steps:
                raise ValueError("Prüfepisode und Dreamer-Checkpoint stimmen nicht überein.")
            replay.add(episode)
            seen.add(seed)
        return replay

    def _prepare_resumed_training(self, total_episodes, callback):
        self.total_episodes = total_episodes
        self.start_time = time_ns()
        self._num_timesteps_at_start = self.num_timesteps
        if not self._custom_logger:
            self._logger = configure_logger(self.verbose, self.tensorboard_log, "DreamerModel", False)
        return self._init_callback(callback)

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
        self.imagination_update_attempts = 0
        self.imagination_updates_skipped = 0
        self.rounds_completed = 0
        self.round_history = []
        self.validation_episodes_collected = 0
        self.real_policy_evaluation = {}
        self.ep_info_buffer = deque(maxlen=self._stats_window_size)
        self.ep_success_buffer = deque(maxlen=self._stats_window_size)
        if not self._custom_logger:
            self._logger = configure_logger(self.verbose, self.tensorboard_log, "DreamerModel", True)


        # Bereitet das Callback-Objekt vor, verknüpft es mit diesem Modell und gibt es an learn() zurück.
        # Der Callback dient als Hook (wie ein "Spion"): Wir rufen seine Methoden z. B. beim Trainingsstart und am Episodenende auf.
        return self._init_callback(callback)

    def _record_episode(self, episode, callback):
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

    # Speichert Phase und Fortschritt (z. B. 2 von 4 Episoden fertig) und meldet sie samt Messwerten an phase_callback, falls vorhanden.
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
                else:
                    self.imagination_update_attempts += 1
                    metrics = self.policy.train_imagination(windows)
                self.last_train_metrics = {}
                for name, value in metrics.items():
                    value = float(value)
                    if not math.isfinite(value):
                        raise ValueError(f"Dreamer lieferte eine nichtendliche Trainingskennzahl: {name}.")
                    self.last_train_metrics[name] = value
                    self.logger.record(f"{phase}/{name}", value)
                # Older test policies without this flag still represent a real update.
                performed = self.last_train_metrics.get("optimizer_step_performed", 1.0)
                if performed not in (0.0, 1.0) or (phase == "world_model" and performed != 1.0):
                    raise ValueError("Dreamer lieferte eine ungültige Optimiererschritt-Kennzeichnung.")
                if phase == "imagination":
                    skipped = self.last_train_metrics.get("imagination_update_skipped", 1.0 - performed)
                    if skipped != 1.0 - performed:
                        raise ValueError("Dreamer meldete widersprüchliche Actor-Updatezähler.")
                    if performed:
                        self.imagination_updates_completed += 1
                    else:
                        self.imagination_updates_skipped += 1
                    self.last_train_metrics.update({
                        "imagination_update_attempts": float(self.imagination_update_attempts),
                        "imagination_updates_completed": float(self.imagination_updates_completed),
                        "imagination_updates_skipped": float(self.imagination_updates_skipped),
                    })
                else:
                    self.world_model_updates_completed += 1
                self.last_loss = self.last_train_metrics.get("loss")
                if performed:
                    self._n_updates += 1
                    self.completed_batches += 1
                self.logger.record(f"{phase}/updates", update + 1)
                self.logger.dump(step=self._n_updates)
                self._report_phase(phase, update + 1, updates, phase_callback, self.last_train_metrics)
        finally:
            self.phase_elapsed_seconds[phase] = self.phase_elapsed_seconds.get(phase, 0.0) + perf_counter() - started_at

    @staticmethod
    def _checked_seeds(name, values, minimum=1):
        seeds = tuple(values)
        if len(seeds) < minimum:
            raise ValueError(f"{name} benötigt mindestens {minimum} verschiedene Simulations-Seeds.")
        if any(isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**64 for seed in seeds):
            raise ValueError(f"{name} benötigt ganze Simulations-Seeds zwischen 0 und 2**64-1.")
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"{name} darf keine doppelten Seeds enthalten.")
        return tuple(int(seed) for seed in seeds)

    def learn(
        self, total_episodes, callback=None, *, data_directory,
        train_seeds, validation_seeds, evaluation_seeds, episodes_per_round=None,
        world_model_updates=10, imagination_updates=10, phase_callback=None,
        resume=False, checkpoint_callback=None,
    ):
        """Wechselt echte Datensammlung und Lernen ab; prüft Modell und Policy auf getrennten Seeds."""
        total_episodes = positive_integer("total_episodes", total_episodes)
        if total_episodes < 2:
            raise ValueError("Dreamer benötigt mindestens zwei Lern-Episoden für wiederholte Sammel-/Lernrunden.")
        if data_directory is None:
            raise ValueError("data_directory muss einen Ordner für die Lern-Episoden angeben.")
        # Simulations-Seeds für Lern-Episoden des Weltmodells.
        train_seeds = self._checked_seeds("train_seeds", train_seeds)
        # Mindestens zwei Simulations-Seeds zur Prüfung der Weltmodellvorhersagen, ohne Lernen.
        validation_seeds = self._checked_seeds("validation_seeds", validation_seeds, 2)
        # Mindestens zwei Simulations-Seeds zum Salabim-Vergleich von Anfangs- und End-Actor.
        evaluation_seeds = self._checked_seeds("evaluation_seeds", evaluation_seeds, 2)
        
        if (set(train_seeds) & set(validation_seeds) or set(train_seeds) & set(evaluation_seeds)
                or set(validation_seeds) & set(evaluation_seeds)):
            raise ValueError("Lern-, Weltmodell-Prüf- und abschließende Test-Seeds müssen getrennt sein.")
        world_model_updates = positive_integer("world_model_updates", world_model_updates)
        imagination_updates = positive_integer("imagination_updates", imagination_updates)
        if not self.environment_creators:
            raise ValueError("Dreamer benötigt environment_creators für unabhängige Simulations-Worker.")
        if episodes_per_round is None:
            episodes_per_round = min(len(self.environment_creators), max(1, total_episodes // 2))
        episodes_per_round = positive_integer("episodes_per_round", episodes_per_round)
        if episodes_per_round >= total_episodes:
            raise ValueError("episodes_per_round muss für mindestens zwei Lernrunden kleiner als total_episodes sein.")
        if not isinstance(resume, bool):
            raise ValueError("resume muss True oder False sein.")
        if checkpoint_callback is not None and not callable(checkpoint_callback):
            raise TypeError("checkpoint_callback muss aufrufbar sein.")
        configuration = {
            "train_seeds": list(train_seeds), "validation_seeds": list(validation_seeds),
            "evaluation_seeds": list(evaluation_seeds), "episodes_per_round": episodes_per_round,
            "world_model_updates": world_model_updates, "imagination_updates": imagination_updates,
        }
        
        
        if resume:
            checkpoint = getattr(self, "_resume_checkpoint", None)
            if not isinstance(checkpoint, dict):
                raise ValueError("Fortsetzen benötigt load_training_checkpoint(), nicht das normale Laden zur Vorhersage.")
            if configuration != checkpoint["configuration"]:
                raise ValueError("Seeds, Rundengröße und Updatezahlen müssen zum Dreamer-Checkpoint passen.")
            if total_episodes < checkpoint["total_episodes"] or total_episodes < self.episodes_collected:
                raise ValueError("Das Gesamtbudget darf beim Fortsetzen nicht verkleinert werden.")
            if "final" in self.real_policy_evaluation and total_episodes != checkpoint["total_episodes"]:
                raise ValueError("Ein bereits abschließend getestetes Dreamer-Training darf nicht nachträglich erweitert werden.")
            if self.replay_buffer.directory != Path(data_directory).resolve():
                raise ValueError("Der Lern-Datenordner muss zum Dreamer-Checkpoint passen.")
            callback = self._prepare_resumed_training(total_episodes, callback)
            validation_replay = self._load_validation_replay()
            validation_before = dict(self.last_validation_metrics)
        else:
            self._checkpoint_boundary = False
            self._resume_checkpoint = None
            self._training_configuration = configuration
            self._validation_files = []
            self.replay_buffer = EpisodeFileDataset(data_directory)
            callback = self._prepare_training(total_episodes, callback)

        # Gibt dem Callback Einblick in die lokalen Variablen von learn() und die globalen Namen dieser Python-Datei.
        callback.on_training_start(locals(), globals())
        try:
            if resume:
                self._replay_rng.bit_generator.state = deepcopy(checkpoint["replay_random_state"])
                restore_random_state(checkpoint["random_state"])
                self._resume_checkpoint = None
            else:
                # Sammelt vor dem Lernen eine echte Salabim-Prüfepisode pro Seed aus validation_seeds.
                validation_replay = self._collect_validation_episodes(validation_seeds, phase_callback)
                # Misst mit diesen Prüfepisoden die Weltmodellfehler vor dem ersten Gewichtsupdate.
                validation_before = self._validate_world_model(validation_replay, phase_callback)
                # Testet den Actor vor dem Training in Salabim und speichert die Ergebnisse.
                # Späterer Vergleich: derselbe Actor nach dem Lernen im Weltmodell, erneut in Salabim mit denselben evaluation_seeds.
                self.real_policy_evaluation["initial"] = self._evaluate_policy(
                    evaluation_seeds, "initial", phase_callback,
                )
                self._checkpoint_boundary = True
                if checkpoint_callback is not None:
                    checkpoint_callback(self)


            total_rounds = math.ceil(total_episodes / episodes_per_round)
            
            
            while self.episodes_collected < total_episodes:
                self._checkpoint_boundary = False
                count = min(episodes_per_round, total_episodes - self.episodes_collected)
                offset = self.episodes_collected
                seeds = tuple(train_seeds[(offset + index) % len(train_seeds)] for index in range(count))
                version_before = self.policy_version
                self._report_phase("round", self.rounds_completed + 1, total_rounds, phase_callback)
                if not self._collect_episodes(seeds, callback, phase_callback):
                    return self
                before_world = getattr(self, "world_model_updates_completed", 0)
                before_attempts = getattr(self, "imagination_update_attempts", 0)
                before_completed = getattr(self, "imagination_updates_completed", 0)
                before_skipped = getattr(self, "imagination_updates_skipped", 0)
                self._learn_offline_updates("world_model", world_model_updates, phase_callback)
                validation_after = self._validate_world_model(validation_replay, phase_callback)
                # Nur während dieser Actor-/Critic-Updates bleibt das Weltmodell fest.
                self._learn_offline_updates("imagination", imagination_updates, phase_callback)
                self.policy_version += 1
                self.rounds_completed += 1
                changes = {
                    name: validation_after[name] - validation_before[name]
                    for name in validation_after
                    if name in validation_before
                    and name.endswith(("_mse", "_mae", "_precision", "_recall", "_coverage"))
                }
                self.round_history.append({
                    "round": self.rounds_completed, "learning_episodes": count,
                    "episodes_collected": self.episodes_collected,
                    "policy_version_before": version_before, "policy_version_after": self.policy_version,
                    "validation_before": dict(validation_before), "validation_after": dict(validation_after),
                    "validation_delta": changes,
                    "world_model_updates": getattr(self, "world_model_updates_completed", 0) - before_world,
                    "imagination_update_attempts": getattr(self, "imagination_update_attempts", 0) - before_attempts,
                    "imagination_updates": getattr(self, "imagination_updates_completed", 0) - before_completed,
                    "imagination_updates_skipped": getattr(self, "imagination_updates_skipped", 0) - before_skipped,
                })
                validation_before = validation_after
                self._checkpoint_boundary = True
                if checkpoint_callback is not None:
                    checkpoint_callback(self)
            self._checkpoint_boundary = False
            if "final" not in self.real_policy_evaluation:
                self.real_policy_evaluation["final"] = self._evaluate_policy(
                    evaluation_seeds, "final", phase_callback,
                )
            # Vergleicht die Salabim-Ergebnisse: initial (Actor vor dem Training) gegen final (Actor nach dem Training).
            # Beide Tests verwenden dieselben evaluation_seeds; verglichen werden nicht Salabim und Weltmodell.
            self.real_policy_evaluation["comparison"] = self._compare_policy_runs(
                self.real_policy_evaluation["initial"], self.real_policy_evaluation["final"],
            )
            self._report_phase("finished", 1, 1, phase_callback)
            self._checkpoint_boundary = True
            if checkpoint_callback is not None:
                checkpoint_callback(self)
        finally:
            callback.on_training_end()
        return self

    def _run_episodes(self, episode_seeds, phase, on_episode, phase_callback, *, deterministic=False):
        """Startet frische Worker mit dem aktuellen Netzstand und schließt sie vor jedem Lernen."""
        episode_seeds = tuple(episode_seeds)
        
        started_at = perf_counter()
        self._report_phase(phase, 0, len(episode_seeds), phase_callback)
        
        self._episode_runner = DreamerEpisodeRunner(
            self.environment_creators, self.observation_space, self.action_space,
            self.policy.inference_kwargs(), (self.seed or 0) + self.episodes_collected,
        )
        tickets = set()
        try:
            self._episode_runner.start(
                self.policy.inference_state_dict(), self.policy_version, total_episodes=len(episode_seeds),
                episode_seeds=episode_seeds, deterministic=deterministic,
                episode_directory=self.replay_buffer.directory,
            )
            while not self._episode_runner.finished:
                episode = self._episode_runner.get_completed()
                if episode is None:
                    continue
                ticket = episode["collection_ticket"]
                if ticket in tickets or not 1 <= ticket <= len(episode_seeds):
                    raise ValueError("Dreamer-Worker lieferte eine doppelte oder unbekannte Episodennummer.")
                if episode["seed"] != episode_seeds[len(episode_seeds) - ticket]:
                    raise ValueError("Dreamer-Worker hat nicht den vorgesehenen Simulations-Seed ausgeführt.")
                tickets.add(ticket)
                if on_episode(episode) is False:
                    self.training_phase = "cancelled"
                    return False
                self._report_phase(phase, len(tickets), len(episode_seeds), phase_callback)
            if len(tickets) != len(episode_seeds):
                raise RuntimeError("Dreamer-Sammlung endete vor dem angeforderten Episodenbudget.")
            return True
        finally:
            self._episode_runner.close()
            self._episode_runner = None
            self.phase_elapsed_seconds[phase] = self.phase_elapsed_seconds.get(phase, 0.0) + perf_counter() - started_at

    def _collect_episodes(self, episode_seeds, callback, phase_callback):
        """Ergänzt nur Lern-Episoden im bereits bestehenden Dateidataset."""
        callback.on_rollout_start()
        try:
            return self._run_episodes(
                episode_seeds, "collection", lambda episode: self._record_episode(episode, callback), phase_callback,
            )
        finally:
            callback.on_rollout_end()

    def _collect_validation_episodes(self, seeds, phase_callback):


        # Hält nur die Dateiverweise und kleinen Metadaten der Prüfepisoden im RAM.
        # Beobachtungen bleiben auf Festplatte; eine Episode pro validation_seed, nicht evaluation_seed.
        validation_replay = EpisodeReplayBuffer(len(seeds), sys.maxsize)
        self._validation_files = []

        # Registriert jede fertige Prüfdatei getrennt von den Lern-Episoden.
        def receive(episode):
            validation_replay.add(episode)
            self.validation_episodes_collected += 1
            if isinstance(episode, DiskEpisode):
                path = episode.path
                if path.parent != self.replay_buffer.directory or path.is_symlink():
                    raise ValueError("Die Prüfdatei muss im eigenen Episodenordner liegen.")
            else:
                # Unterstützt ältere Aufrufer mit bereits vorhandenen RAM-Episoden.
                path = self.replay_buffer.directory / f"validation_{episode['collection_ticket']:06d}.pkl"
                if path.exists() or path.is_symlink():
                    raise FileExistsError(f"Die Prüfdatei ist bereits vorhanden: {path}.")

                def write(temporary):
                    with temporary.open("wb") as stream:
                        pickle.dump(episode, stream, protocol=pickle.HIGHEST_PROTOCOL)

                atomic_write(path, write)
            self._validation_files.append({
                "file": path.name, "seed": episode["seed"], "steps": len(episode["actions"]),
                "bytes": path.stat().st_size,
            })

        self._run_episodes(seeds, "validation_collection", receive, phase_callback, deterministic=True)
        return validation_replay

    def _validate_world_model(self, validation_replay, phase_callback):
        """Vergleicht alle Modellstände auf denselben Anfangs-, Mittel- und Endfenstern aller Prüfläufe."""
        started_at = perf_counter()
        self._report_phase("validation", 0, 1, phase_callback)
        windows = []
        length = max(self.sequence_length, self.imagination_horizon)
        for episode in sorted(validation_replay.episodes, key=lambda value: value["seed"]):
            steps = len(episode["actions"])
            starts = sorted({0, max(0, (steps - length) // 2), max(0, steps - length)})
            windows.extend(episode_window(episode, start, min(start + length, steps)) for start in starts)
        self.last_validation_metrics = self.policy.validate_sequences(windows)
        self.last_validation_metrics["held_out_episodes"] = len(validation_replay)
        self.phase_elapsed_seconds["validation"] = self.phase_elapsed_seconds.get("validation", 0.0) + perf_counter() - started_at
        self._report_phase("validation", 1, 1, phase_callback, self.last_validation_metrics)
        return dict(self.last_validation_metrics)

    def _evaluate_policy(self, seeds, label, phase_callback):
        """Führt Anfangs- und Endpolicy auf denselben unbenutzten Test-Seeds aus; kein Lernen."""
        runs = []

        def receive(episode):
            info = episode["info"]
            truncated = bool(episode["truncated"] or info.get("training_limit_terminated", False))
            reward = float(sum(episode["rewards"]))
            cost = float(info["global_cost"])
            if not math.isfinite(reward) or not math.isfinite(cost):
                raise ValueError("Salabim-Test lieferte eine nichtendliche Belohnung oder Kostenkennzahl.")
            runs.append({
                "seed": episode["seed"], "policy_version": episode["policy_version"],
                "terminated": bool(episode["terminated"] and not truncated), "truncated": truncated,
                "reward": reward, "global_cost": cost, "metrics": dict(info.get("metrics", {})),
                "decisions": len(episode["actions"]),
            })

        self._run_episodes(seeds, "evaluation_" + label, receive, phase_callback, deterministic=True)
        return sorted(runs, key=lambda value: value["seed"])

    @staticmethod
    def _compare_policy_runs(initial, final):
        if [run["seed"] for run in initial] != [run["seed"] for run in final] or not initial:
            raise ValueError("Der Policyvergleich benötigt dieselben nichtleeren Test-Seeds vor und nach dem Lernen.")
        pairs = []
        for before, after in zip(initial, final):
            pairs.append({
                "seed": before["seed"], "reward_delta": after["reward"] - before["reward"],
                "cost_delta": (after["global_cost"] - before["global_cost"]
                               if before["terminated"] and after["terminated"] else None),
                "initial_completed": before["terminated"], "final_completed": after["terminated"],
            })
        result = {"per_seed": pairs}
        for label, runs in (("initial", initial), ("final", final)):
            result[label + "_completed_runs"] = sum(run["terminated"] for run in runs)
            result[label + "_mean_reward"] = float(np.mean([run["reward"] for run in runs]))
            result[label + "_reward_std"] = float(np.std([run["reward"] for run in runs]))
            result[label + "_mean_cost"] = (float(np.mean([run["global_cost"] for run in runs]))
                                             if all(run["terminated"] for run in runs) else None)
        result["mean_reward_delta"] = result["final_mean_reward"] - result["initial_mean_reward"]
        result["mean_cost_delta"] = (result["final_mean_cost"] - result["initial_mean_cost"]
                                      if all(pair["cost_delta"] is not None for pair in pairs) else None)
        return result

