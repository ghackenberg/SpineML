"""Sammelt unabhängige Salabim-Episoden für den zentralen Dreamer-Lerner."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
from io import BytesIO
import math
import multiprocessing
from numbers import Integral
import os
from pathlib import Path
import queue
import re
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

import numpy as np

from .EpisodeStorage import EpisodeWriter, open_episode


def _reward_time_totals(info, previous=None):
    """Liest zwei echte kumulierte Zeitsummen; keine Schätzung aus Aktionsindizes."""
    totals = info.get("reward_time_totals")
    if not isinstance(totals, Mapping):
        raise ValueError("Dreamer-Lerndaten benötigen echte kumulierte Reward-Zeiten.")
    values = []
    for index, name in enumerate(("total_transport_time", "tool_change_time")):
        value = totals.get(name)
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"Die kumulierte Reward-Zeit {name} muss endlich und nichtnegativ sein.")
        try:
            value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Die kumulierte Reward-Zeit {name} fehlt oder ist keine Zahl.") from error
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Die kumulierte Reward-Zeit {name} muss endlich und nichtnegativ sein.")
        if previous is not None and value < previous[index] - 1e-8:
            raise ValueError(f"Die kumulierte Reward-Zeit {name} darf nicht abnehmen.")
        values.append(value)
    return values


def _send_result(results, message, abort):
    # Eine begrenzte Warteschlange verhindert unbegrenzten RAM-Verbrauch.
    while not abort.is_set():
        try:
            results.put(message, timeout=0.2)
            return
        except queue.Full:
            pass


def _run_dreamer_worker(
    worker_id, factory, observation_space, action_space, policy_kwargs,
    seed, saved_parameters, version, results, abort, remaining_episodes,
    total_episodes, episode_seeds, deterministic, episode_directory,
):
    environment = None
    writer = None
    failure = None
    try:
        import torch as th
        from .DreamerInference import DreamerInferencePolicy

        th.set_num_threads(1)
        # Nur das Netz erhält einen eigenen Torch-Seed; Salabims Zufallsfolge bleibt getrennt.
        th.manual_seed(seed + worker_id)
        environment = factory()
        unwrapped = getattr(environment, "unwrapped", None)
        # Nur die echte SpineRLEnv stellt diese Opt-in-Erweiterung bereit.
        # Kleine synthetische Runner-Tests benötigen weiterhin keine Fabrikdaten.
        collect_reward_metrics = unwrapped is not None and hasattr(unwrapped, "include_reward_metrics")
        if collect_reward_metrics:
            unwrapped.include_reward_metrics = True
        policy = DreamerInferencePolicy(
            observation_space, action_space, **policy_kwargs,
        ).to("cuda")
        # Alle Sammel-Episoden verwenden denselben unveränderten Netzstand.
        parameters = th.load(BytesIO(saved_parameters), map_location="cuda", weights_only=True)
        policy.load_state_dict(parameters, strict=True)
        del parameters, saved_parameters
        policy.set_training_mode(False)
        episode_index = 0
        while not abort.is_set():
            with remaining_episodes.get_lock():
                if abort.is_set() or remaining_episodes.value == 0:
                    break
                # Eindeutige Nummer vor dem Start, unabhängig von der späteren Laufdauer.
                collection_ticket = remaining_episodes.value
                remaining_episodes.value -= 1
            episode_number = total_episodes - collection_ticket
            # Der Aktionszufall hängt von der Episode ab, nicht vom schnellsten Worker.
            th.manual_seed((seed + episode_number) % (2**64))
            # Das rekurrente Gedächtnis beginnt für jede Episode wieder leer.
            recurrent_state = None
            started_at = perf_counter()
            if episode_seeds is None:
                observation, reset_info = environment.reset()
            else:
                episode_seed = episode_seeds[episode_number]
                observation, reset_info = environment.reset(seed=episode_seed)
                if "episode_seed" in reset_info and reset_info["episode_seed"] != episode_seed:
                    raise ValueError("Die Dreamer-Umgebung hat den vorgegebenen Episoden-Seed nicht verwendet.")
            # Keep exact IDs/configuration once per episode, outside the learned state.
            # Small synthetic runner tests do not expose a SpineRLEnv/encoder.
            unwrapped = getattr(environment, "unwrapped", None)
            encoder = getattr(unwrapped, "encoder", None)
            request = getattr(unwrapped, "_request", None)
            state_adapter_context = None
            if encoder is not None or request is not None:
                if encoder is None or request is None:
                    raise ValueError("Die Dreamer-Umgebung liefert keinen vollständigen Start-Snapshot.")
                from .DreamerStateAdapter import DreamerStateAdapter

                state_adapter_context = deepcopy(DreamerStateAdapter.capture(encoder, request))
                if collect_reward_metrics:
                    evaluation = unwrapped.reward_model._evaluation
                    state_adapter_context["reward_context"] = {
                        "global_weights": asdict(evaluation.weights),
                        "reference_values": dict(evaluation.baseline_reference_values),
                        "max_simulation_time": float(unwrapped.max_simulation_time),
                    }
            reward_time_totals = None
            if collect_reward_metrics:
                if state_adapter_context is None:
                    raise ValueError("Die Dreamer-Umgebung liefert keinen vollständigen Reward-Kontext.")
                reward_time_totals = [_reward_time_totals(reset_info)]
            # Jede Beobachtung sofort speichern; keine vollständige Episode im RAM sammeln.
            writer = EpisodeWriter(episode_directory)
            writer.start(observation)
            terminated = False
            truncated = False
            info = reset_info

            while not terminated and not truncated:
                if abort.is_set():
                    return
                selected, recurrent_state = policy.predict(
                    observation, state=recurrent_state, deterministic=deterministic,
                )
                action = int(np.asarray(selected).item())
                if not 0 <= action < action_space.n or not observation["candidates"]["mask"][action]:
                    raise ValueError("Dreamer hat keinen gültigen Aktionskandidaten gewählt.")
                observation, reward, terminated, truncated, info = environment.step(action)
                if reward_time_totals is not None:
                    reward_time_totals.append(_reward_time_totals(info, reward_time_totals[-1]))
                # Auch die letzte Folgebeobachtung gehört zum Verlauf: T Aktionen, T+1 Zustände.
                writer.append(action, float(reward), bool(terminated), bool(truncated), observation)

            if episode_seeds is not None and "episode_seed" in info and info["episode_seed"] != episode_seed:
                raise ValueError("Die Dreamer-Umgebung meldet am Episodenende einen abweichenden Seed.")
            episode_index += 1
            metadata = {
                "policy_version": int(version),
                "seed": episode_seed if episode_seeds is not None else info.get("episode_seed", reset_info.get("episode_seed")),
                "info": info,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "worker_id": worker_id,
                "worker_pid": os.getpid(),
                "episode_index": episode_index,
                "collection_ticket": collection_ticket,
                "elapsed_seconds": perf_counter() - started_at,
                "state_adapter_context": state_adapter_context,
            }
            if reward_time_totals is not None:
                # T+1 kleine Zahlenpaare: eines für jeden gespeicherten Zustand.
                metadata["reward_time_totals"] = reward_time_totals
            path = writer.finish(metadata)
            writer.close()
            writer = None
            # Nur der Dateiname geht durch die Queue, nicht alle Beobachtungsarrays.
            _send_result(results, ("episode", worker_id, {"episode_file": path.name}), abort)
            # Ohne gemeinsame Episodenbarriere die nächste Sammel-Episode beginnen.
    except BaseException:
        failure = traceback.format_exc()
    finally:
        if writer is not None:
            try:
                writer.close()
            except BaseException:
                failure = traceback.format_exc()
        if environment is not None:
            try:
                environment.close()
            except BaseException:
                failure = traceback.format_exc()
        if failure is not None:
            _send_result(results, ("error", worker_id, failure), abort)
        _send_result(results, ("done", worker_id, None), abort)
        if abort.is_set():
            results.cancel_join_thread()


class DreamerEpisodeRunner:
    """Salabim-Worker sammeln Episoden; ihre Netzauswahl läuft auf CUDA."""

    def __init__(self, factories, observation_space, action_space, policy_kwargs, seed=0):
        self.factories = tuple(factories)
        if not self.factories:
            raise ValueError("Mindestens ein Simulations-Worker ist erforderlich.")
        self.observation_space = observation_space
        self.action_space = action_space
        self.policy_kwargs = dict(policy_kwargs)
        self.seed = int(seed)
        self._context = multiprocessing.get_context("spawn")
        self._results = None
        self._abort = self._context.Event()
        self._remaining_episodes = None
        self._processes = []
        self._worker_count = 0
        self._finished_workers = set()
        self._started = False
        self._closed = False
        self._episode_directory = None
        self._temporary_episode_directory = None

    # Startet Worker-Prozesse, die zusammen total_episodes Episoden sammeln; jeder Worker nutzt eine eigene Kopie der Netzgewichte.
    def start(
        self, policy_state, version=0, *, total_episodes: int,
        episode_seeds=None, deterministic=False, episode_directory=None,
    ):
        if self._started or self._closed:
            raise RuntimeError("Dieser Episoden-Runner kann nur einmal gestartet werden.")
        if not isinstance(total_episodes, int) or isinstance(total_episodes, bool) or total_episodes < 1:
            raise ValueError("total_episodes muss eine positive ganze Zahl sein.")
        if not isinstance(deterministic, bool):
            raise ValueError("deterministic muss True oder False sein.")
        if episode_seeds is not None:
            episode_seeds = tuple(episode_seeds)
            if len(episode_seeds) != total_episodes:
                raise ValueError("Für jede Dreamer-Episode muss genau ein Simulations-Seed angegeben werden.")
            if any(
                isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < 2**64
                for value in episode_seeds
            ):
                raise ValueError("Dreamer-Episoden-Seeds müssen ganze Zahlen zwischen 0 und 2**64-1 sein.")
            episode_seeds = tuple(int(value) for value in episode_seeds)
        
        
        self._started = True
        self._worker_count = min(len(self.factories), total_episodes)
        try:
            import torch as th

            if episode_directory is None:
                self._temporary_episode_directory = TemporaryDirectory(prefix="spineml-dreamer-")
                episode_directory = self._temporary_episode_directory.name
            self._episode_directory = Path(episode_directory).resolve()
            self._episode_directory.mkdir(parents=True, exist_ok=True)
            with BytesIO() as stream:
                th.save(policy_state, stream)
                saved_parameters = stream.getvalue()
            self._results = self._context.Queue(maxsize=max(2, self._worker_count))
            self._remaining_episodes = self._context.Value("q", total_episodes)
            for worker_id in range(self._worker_count):
                process = self._context.Process(
                    target=_run_dreamer_worker,
                    args=(
                        worker_id, self.factories[worker_id], self.observation_space,
                        self.action_space, self.policy_kwargs, self.seed, saved_parameters, int(version),
                        self._results, self._abort, self._remaining_episodes,
                        total_episodes, episode_seeds, deterministic, str(self._episode_directory),
                    ),
                )
                process.start()
                self._processes.append(process)
        except BaseException:
            self.close()
            raise

    @property
    def finished(self):
        return self._started and len(self._finished_workers) == self._worker_count

    def _check_processes(self):
        for worker_id, process in enumerate(self._processes):
            if process.exitcode is not None and process.exitcode != 0:
                raise RuntimeError(f"Dreamer-Worker {worker_id} endete mit Code {process.exitcode}.")

    def get_completed(self, timeout=0.2):
        """Liefert die nächste fertige Episode, nicht eine feste Worker-Reihenfolge."""
        if not self._started or self._closed:
            raise RuntimeError("Der Episoden-Runner ist nicht aktiv.")
        deadline = perf_counter() + timeout
        while not self.finished:
            self._check_processes()
            try:
                kind, worker_id, episode = self._results.get(timeout=max(deadline - perf_counter(), 0.0))
            except queue.Empty:
                self._check_processes()
                normally_finished = []
                for worker_id, process in enumerate(self._processes):
                    if process.exitcode == 0 and worker_id not in self._finished_workers:
                        normally_finished.append(worker_id)
                if not normally_finished:
                    return None
                # Zwischen Timeout und Exitcode-Prüfung kann die Endmeldung
                # angekommen sein. Erst die Queue leeren, dann ihr Fehlen melden.
                try:
                    kind, worker_id, episode = self._results.get_nowait()
                except queue.Empty:
                    raise RuntimeError(
                        f"Dreamer-Worker {normally_finished[0]} endete ohne Endmeldung."
                    ) from None
            if kind == "episode":
                if (not isinstance(episode, dict) or set(episode) != {"episode_file"}
                        or not isinstance(episode["episode_file"], str)
                        or re.fullmatch(r"rollout_[0-9a-f]{32}\.episode", episode["episode_file"]) is None):
                    raise ValueError("Dreamer-Worker lieferte keinen gültigen Episodendateinamen.")
                path = self._episode_directory / episode["episode_file"]
                if path.resolve().parent != self._episode_directory or path.is_symlink():
                    raise ValueError("Die Episodendatei verlässt den vorgesehenen Datenordner.")
                return open_episode(path)
            if kind == "error":
                raise RuntimeError(f"Dreamer-Worker {worker_id} ist fehlgeschlagen:\n{episode}")
            self._finished_workers.add(worker_id)
        self._check_processes()
        return None

    def close(self):
        """Beendet nur die eigenen Worker und ihre Verbindungen, auch bei Abbruch."""
        if self._closed:
            return
        self._closed = True
        self._abort.set()
        deadline = perf_counter() + 5.0
        for process in self._processes:
            process.join(timeout=max(deadline - perf_counter(), 0.0))
        for process in self._processes:
            if process.is_alive():
                process.terminate()
        for process in self._processes:
            process.join(timeout=2.0)
        if self._results is not None:
            self._results.cancel_join_thread()
            self._results.close()
        if self._temporary_episode_directory is not None:
            self._temporary_episode_directory.cleanup()
            self._temporary_episode_directory = None

