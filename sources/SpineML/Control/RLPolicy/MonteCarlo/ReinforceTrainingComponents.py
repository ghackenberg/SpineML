from dataclasses import dataclass
import json
import os
from time import perf_counter

import gymnasium as gym
import math
import numpy as np
import torch
from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy, Reinforce
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Collector
from tianshou.env import SubprocVectorEnv
from tianshou.trainer import OnPolicyTrainer, OnPolicyTrainerParams

from .GrowingEpisodeBuffer import GrowingVectorReplayBuffer


class _EpisodeInfo(gym.Wrapper):
    def __init__(self, env, worker_number=0, episode_offset=0):
        super().__init__(env)
        self.worker_number = worker_number
        self._episodes_completed = episode_offset
        if hasattr(self.env, "episode_index"):
            self.env.episode_index = episode_offset

    def reset(self, **kwargs):
        self.started_at = perf_counter()
        observation, _ = self.env.reset(**kwargs)
        return observation, {"episode_summary": ""}

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        summary = ""
        if terminated or truncated:
            self._episodes_completed += 1
            info = dict(info)
            info["worker_pid"] = os.getpid()
            info["episode_elapsed_seconds"] = perf_counter() - self.started_at
            info["training_worker_number"] = self.worker_number
            info["next_episode_index"] = self._episodes_completed
            summary = json.dumps(info, allow_nan=False)
        return observation, reward, terminated, truncated, {"episode_summary": summary}


@dataclass(frozen=True)
class _ProcessEnvironment:
    environment_creator: object
    worker_number: int = 0
    episode_offset: int = 0

    def __call__(self):
        torch.set_num_threads(1)
        environment = self.environment_creator()
        wrapped_environment = _EpisodeInfo(environment, self.worker_number, self.episode_offset)
        return wrapped_environment


class CompleteEpisodeCollector(Collector):
    def collect(self, *args, **kwargs):
        statistics = super().collect(*args, **kwargs)
        if len(self.buffer) != statistics.n_collected_steps:
            raise RuntimeError(
                "Die gespeicherten Entscheidungseinträge stimmen nicht mit der Sammlung überein. "
                "Mit unvollständigen Episodendaten wurde nicht trainiert."
            )
        if len(self.buffer.unfinished_index()):
            raise RuntimeError("REINFORCE darf hier nur aus vollständigen Episoden lernen.")
        return statistics


class PastEpisodeBaselineReinforce(Reinforce):
    """Subtrahiert nur einen festen Vergleichswert aus früheren Sammlungen."""

    def __init__(self, *, baseline_value, report_signal, **kwargs):
        super().__init__(**kwargs)
        self._baseline_value = baseline_value
        self._report_signal = report_signal

    def _preprocess_batch(self, batch, buffer, indices):
        batch = super()._preprocess_batch(batch, buffer, indices)
        baseline = float(self._baseline_value())
        raw = np.asarray(batch.returns).copy()
        if not len(raw) or not np.isfinite(raw).all() or not math.isfinite(baseline):
            raise ValueError("Die Return-Baseline benötigt endliche, nichtleere Lernsignale.")
        advantage = raw - baseline
        batch.raw_returns = raw
        batch.advantages = advantage
        # Tianshous unveränderter REINFORCE-Loss liest dieses Feld als Lerngewicht.
        batch.returns = advantage
        self._report_signal({
            "baseline_used": baseline, "transitions": int(raw.size),
            "raw_return_mean": float(raw.mean()), "raw_return_min": float(raw.min()),
            "raw_return_max": float(raw.max()), "raw_return_std": float(raw.std()),
            "advantage_mean": float(advantage.mean()), "advantage_std": float(advantage.std()),
            "advantage_min": float(advantage.min()), "advantage_max": float(advantage.max()),
            "positive": int((advantage > 0).sum()), "negative": int((advantage < 0).sum()),
            "zero": int((advantage == 0).sum()),
        })
        return batch


def create_algorithm(model):
    # Die Tianshou-Hülle macht unser Actor-Netz zu einer RL-Policy mit den Methoden für REINFORCE-Training und stochastische Aktionsauswahl (Exploration).
    policy = DiscreteActorPolicy(
        actor=model.policy,
        action_space=model.action_space,
        observation_space=model.observation_space,
    )

    # Konfiguriert das Lernverfahren: REINFORCE berechnet den Loss, PyTorch dessen Gradienten und Adam passt damit Gewichte und Bias an; die Lernrate skaliert die Anpassung.
    # Diese Berechnungen erfolgen erst später beim Lernen, nicht beim Erstellen dieses Objekts.
    algorithm_class = Reinforce
    options = {}
    if model.baseline_mode in ("past-episode-mean", "past-total-return"):
        algorithm_class = PastEpisodeBaselineReinforce

        def baseline_value():
            return model.return_baseline_value

        def report_signal(signal):
            model.last_learning_signal = signal

        options = {"baseline_value": baseline_value, "report_signal": report_signal}
    return algorithm_class(
        policy=policy,
        gamma=model.gamma,
        return_standardization=False,
        optim=AdamOptimizerFactory(lr=model.learning_rate),
        **options,
    )


def create_collector(model):
    worker_count = len(model.environment_creators)

    worker_creators = []

    for worker_number, creator in enumerate(model.environment_creators):
        worker_creator = _ProcessEnvironment(
            creator, worker_number, model.worker_episode_counts[worker_number],
        )
        worker_creators.append(worker_creator)

    #Speichert die gesammelten Erfahrungen.
    # Nächste Beobachtung wird nicht gespeichert
    # Ein Teilpuffer pro Worker
    buffer = GrowingVectorReplayBuffer(worker_count)

    # Startet und verwaltet die Worker-Prozesse mit unseren parallelen Fabriksimulationen.
    # Die Simulation
    environments = SubprocVectorEnv(worker_creators, context="spawn")
    try:

        #Ein zentraler Collector verbindet
        # unsere Policy mit den parallelen Fabriksimulationen und
        # ihren getrennten Pufferbereichen.

        return CompleteEpisodeCollector(
            model.algorithm,
            environments,
            buffer,
            on_episode_done_hook=model._record_episode,
        )
    except BaseException:
        environments.close()
        raise


def create_trainer(model, collector):
    parameters = OnPolicyTrainerParams(
        # Dieser Collector sammelt die Episoden und schreibt ihre Einträge in den Puffer.
        training_collector=collector,
        # Deaktiviert die Anzahl einzelner env.step()-Aufrufe als Sammelziel.
        collection_step_num_env_steps=None,
        # Aktiviert die Episodenanzahl als Sammelziel: so viele vollständige Episoden vor dem Lernen sammeln.
        collection_step_num_episodes=model.episodes_per_update,
        # Pro execute_epoch()-Aufruf einmal Episoden sammeln und anschließend daraus lernen.
        epoch_num_steps=1,
        # Die Einträge aller gesammelten Episoden werden nach der Return-Berechnung gemischt und in Minibatches aufgeteilt.
        # Ein Eintrag enthält u. a. Zustand (Beobachtung), gewählte Aktion und Belohnung; beim Lernen zusätzlich den Return.
        # Gewünschte Anzahl solcher Einträge pro Minibatch; pro Minibatch ein Adam-Gewichtsupdate.
        batch_size=model.batch_size,
        # Deaktiviert die zusätzlichen Konsolenausgaben des Tianshou-Trainers.
        verbose=False,
        # Deaktiviert den Fortschrittsbalken des Tianshou-Trainers.
        show_progress=False,
    )

    trainer = OnPolicyTrainer(model.algorithm, parameters)

    trainer.reset()
    return trainer
