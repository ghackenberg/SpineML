"""Verteilt unabhängige Policy-Simulationsläufe auf einen Prozesspool."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Callable, Iterable

from ..SimulationInterface.PolicyInterface import Policy
from ..GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics
from .FactoryLoader import _resolve_model_path, load_layout_and_scenario
from .SimulationRunner import SimulationRunner


_IS_WINDOWS = os.name == "nt"
_STOP_POLL_SECONDS = 0.1
_STOP_CLEANUP_SECONDS = 10.0


class SimulationStoppedError(RuntimeError):
    """Die angeforderte Pause wurde nach bestätigter Poolbereinigung erreicht."""


class SimulationCleanupError(RuntimeError):
    """Eigene Worker konnten nicht sicher beendet werden; keinen neuen Pool starten."""

    def __init__(self, worker_pids, failures):
        self.worker_pids = tuple(worker_pids)
        self.failures = tuple(failures)
        super().__init__("Bereinigung des Simulationspools unbestätigt: " + "; ".join(self.failures))


@dataclass(frozen=True)
class SimulationRunRequest:
    """Policy und Seed, optional mit endlicher Grenze und Teilkennzahlen."""

    policy_factory: Callable[[int], Policy]
    seed: int
    max_simulation_time: float | None = None
    allow_incomplete: bool = False

    def __post_init__(self) -> None:
        limit = self.max_simulation_time
        if limit is not None and (
            isinstance(limit, bool)
            or not isinstance(limit, (int, float))
            or not math.isfinite(limit)
            or limit <= 0
        ):
            raise ValueError("max_simulation_time must be positive and finite, or None.")
        if not isinstance(self.allow_incomplete, bool):
            raise ValueError("allow_incomplete must be a bool.")


@dataclass(frozen=True)
class SimulationRunResult:
    """Produktionskennzahlen, Laufzeit und Prozess-ID eines fertigen Laufs."""

    metrics: GlobalSimulationMetrics
    elapsed_seconds: float
    worker_pid: int


# Jeder Prozess verwendet seinen eigenen Runner.
_worker_runner: SimulationRunner | None = None
_worker_stop = None


class _InterruptiblePolicy(Policy):
    """Check the pool's cancellation signal before each simulation decision."""

    def __init__(self, policy, stop):
        self.policy = policy
        self.stop = stop

    def make_decision(self, observation):
        if self.stop.is_set():
            raise SimulationStoppedError("Simulation angehalten.")
        return self.policy.make_decision(observation)


# Lädt einmal pro Worker-Prozess Layout und Szenario
# und erstellt dessen eigenen Runner.
def _initialize_simulation_worker(model_file: str, stop=None) -> None:
    global _worker_runner, _worker_stop
    _worker_stop = stop
    if stop is not None and stop.is_set():
        return

    layout, scenario = load_layout_and_scenario(model_file)
    _worker_runner = SimulationRunner(layout, scenario)


# Erstellt die Policy und führt einen Simulationslauf mit dem Runner dieses Workers aus.
# Gibt Produktionskennzahlen, Laufzeit und die PID des Worker-Prozesses zurück.
def _execute_simulation_request(request: SimulationRunRequest) -> SimulationRunResult:
    if _worker_stop is not None and _worker_stop.is_set():
        raise SimulationStoppedError("Simulation vor dem Start angehalten.")
    if _worker_runner is None:
        raise RuntimeError("Der Simulationsworker wurde noch nicht initialisiert.")

    started_at = time.perf_counter()
    previous_till = _worker_runner.till
    try:
        if request.max_simulation_time is not None:
            _worker_runner.till = request.max_simulation_time
        policy = request.policy_factory(request.seed)
        if _worker_stop is not None:
            policy = _InterruptiblePolicy(policy, _worker_stop)
        metrics = _worker_runner.run_policy(
            policy, request.seed, allow_incomplete=request.allow_incomplete,
        )
    finally:
        # Der prozesslokale Runner wird wiederverwendet; ein begrenzter
        # Suchlauf darf spätere Legacy-/Baseline-Läufe nicht verändern.
        _worker_runner.till = previous_till

    return SimulationRunResult(
        metrics=metrics,
        elapsed_seconds=time.perf_counter() - started_at,
        worker_pid=os.getpid(),
    )


def _terminate_owned_pool_workers(workers, deadline, failures) -> None:
    for worker in workers:
        try:
            alive = worker.is_alive()
            if _IS_WINDOWS and alive:
                taskkill = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"),
                                        "System32", "taskkill.exe")
                try:
                    result = subprocess.run(
                        [taskkill, "/PID", str(worker.pid), "/T", "/F"],
                        shell=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        text=True, errors="replace", check=False,
                        timeout=max(0.001, deadline - time.monotonic()),
                    )
                    # Zwischen is_alive und taskkill kann der Worker regulär enden.
                    # Den Prozesshandle prüfen, unabhängig vom Windows-Sprachpaket.
                    if result.returncode == 128:
                        worker.join(timeout=max(0.0, min(0.25, deadline - time.monotonic())))
                        if not worker.is_alive() and worker.exitcode == 0:
                            continue
                    if result.returncode != 0:
                        failures.append(f"Worker {worker.pid}: taskkill {result.returncode}: "
                                        f"{result.stdout or ''} {result.stderr or ''}".strip())
                except (OSError, subprocess.SubprocessError) as error:
                    failures.append(f"Worker {worker.pid}: Baumterminierung fehlgeschlagen: {error}")
            elif _IS_WINDOWS and not alive and worker.exitcode != 0:
                # Nach einem unerwartet verstorbenen Launcher ist eine
                # nachträgliche PID-Suche weder sicher noch ausreichend.
                failures.append(f"Worker {worker.pid} war vor der Baumterminierung bereits beendet")
            if worker.is_alive():
                worker.terminate()
        except (OSError, RuntimeError, ValueError) as error:
            failures.append(f"Worker {getattr(worker, 'pid', '?')}: {error}")

    for worker in workers:
        try:
            worker.join(timeout=max(0.0, deadline - time.monotonic()))
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=max(0.0, deadline - time.monotonic()))
            if worker.is_alive():
                failures.append(f"Worker {worker.pid} wurde nicht rechtzeitig beendet")
        except (OSError, RuntimeError, ValueError) as error:
            failures.append(f"Worker {getattr(worker, 'pid', '?')} nicht bestätigt beendet: {error}")


class ParallelSimulationRunner:
    """Verteilt Simulationsläufe auf mehrere Prozesse und sammelt ihre Ergebnisse."""

    def __init__(
        self,
        model_file: str | Path,
        max_workers: int | None = None,
    ) -> None:
        self.model_path = _resolve_model_path(model_file)
        if max_workers is None:
            max_workers = os.cpu_count()
            if not max_workers:
                max_workers = 1
            if os.name == "nt":
                max_workers = min(max_workers, 61)
        self.max_workers = max_workers
        self._executor: ProcessPoolExecutor | None = None
        self._closed = False
        self._stop_event = threading.Event()
        self._worker_stop = None
        self._submitted = set()
        self._cleanup_complete = True
        self._cleanup_error: SimulationCleanupError | None = None

    @property
    def stop_requested(self) -> bool:
        return self._stop_event.is_set()

    @property
    def cleanup_complete(self) -> bool:
        """Nur True, wenn kein eigener Pool mehr bereinigt werden muss."""
        return self._cleanup_complete

    def request_stop(self) -> None:
        """Fordert eine Pause an; blockiert weder UI-Thread noch laufende Callbacks."""
        # Nur run_many()/close() verändern den Executor. Insbesondere niemals
        # aus einem UI-Callback shutdown(wait=True) oder Worker-Terminierung aufrufen.
        self._stop_event.set()

    def _stop_executor(self) -> None:
        """Beendet ausschließlich die eigenen Worker, mit begrenzter Wartezeit.

        Unter Windows muss die Baumterminierung VOR terminate() erfolgen: Ein
        zuerst beendeter venv-/Python-Launcher könnte sein echtes Python-Kind
        verwaisen lassen. taskkill verwendet nur die aktuellen, noch lebenden
        Worker-Handles dieses Executors, niemals Prozessnamen oder fremde PIDs.
        Ein fehlgeschlagener Baumbefehl bleibt auch nach direktem Fallback ein
        Bereinigungsfehler; der Aufrufer darf dann keinen neuen Lauf freigeben.
        """
        self._closed = True
        if self._cleanup_error is not None:
            raise self._cleanup_error
        executor = self._executor
        if executor is None:
            self._cleanup_complete = True
            return
        self._cleanup_complete = False
        failures = []
        processes = getattr(executor, "_processes", None)
        if not isinstance(processes, dict):
            failures.append("Eigene Worker-Handles konnten nicht ermittelt werden")
            workers = ()
        else:
            # Vor shutdown() sichern, das die privaten Referenzen entfernt.
            # Ohne max_tasks_per_child startet der Manager keine Ersatzworker;
            # alle submit()-Aufrufe sind hier bereits beendet.
            workers = tuple(processes.values())
        manager = getattr(executor, "_executor_manager_thread", None)
        deadline = time.monotonic() + _STOP_CLEANUP_SECONDS

        # Abbruch an der nächsten Entscheidung. Den normalen Poolabschluss
        # verwenden, sobald alle laufenden Aufträge ihre Antwort gesendet haben.
        if self._worker_stop is not None:
            self._worker_stop.set()
            for future in self._submitted:
                future.cancel()
            pending = [future for future in self._submitted if not future.done()]
            if pending:
                wait(pending, timeout=_STOP_CLEANUP_SECONDS / 2)
            if (not failures and all(f.done() for f in self._submitted)
                    and not getattr(executor, "_broken", False)):
                executor.shutdown(wait=False, cancel_futures=True)
                if manager is not None:
                    manager.join(timeout=max(0.0, deadline - time.monotonic()))
                if ((manager is None or not manager.is_alive())
                        and all(not w.is_alive() and w.exitcode == 0 for w in workers)):
                    self._executor = None
                    self._submitted.clear()
                    self._cleanup_complete = True
                    return
                failures.append("Reguläres Ende der Simulationsworker nicht bestätigt")

        # Der Broken-Pool-Manager würde nach dem ersten toten Worker die
        # übrigen Launcher direkt terminieren. Seine eigene Shutdown-Sperre
        # verhindert das, bis alle eigenen Bäume beendet wurden.
        shutdown_lock = getattr(executor, "_shutdown_lock", None)
        lock_held = False
        if _IS_WINDOWS and shutdown_lock is not None:
            lock_held = shutdown_lock.acquire(timeout=max(0.0, deadline - time.monotonic()))
            if not lock_held:
                failures.append("Die Pool-Shutdown-Sperre wurde nicht rechtzeitig verfügbar")
        elif _IS_WINDOWS and manager is not None:
            failures.append("Die Pool-Shutdown-Sperre konnte nicht ermittelt werden")
        try:
            _terminate_owned_pool_workers(workers, deadline, failures)
        finally:
            if lock_held:
                shutdown_lock.release()

        try:
            # Zuerst begrenzt auf den nach Worker-Ende aufwachenden Manager
            # warten. shutdown() selbst würde auf dessen Sperre warten und
            # könnte bei unbestätigter Manager-Bereinigung unbegrenzt hängen.
            if manager is not None:
                manager.join(timeout=max(0.0, deadline - time.monotonic()))
                if manager.is_alive():
                    failures.append("Der Pool-Verwaltungsthread wurde nicht rechtzeitig beendet")
                else:
                    executor.shutdown(wait=False, cancel_futures=True)
            else:
                executor.shutdown(wait=False, cancel_futures=True)
        except (OSError, RuntimeError, ValueError) as error:
            failures.append(f"Poolabschluss fehlgeschlagen: {error}")
        if failures:
            # Executor und Worker-Handles behalten; Fehler nicht in einen
            # vermeintlich erfolgreichen Stop umwandeln oder später vergessen.
            self._cleanup_error = SimulationCleanupError(
                [getattr(worker, "pid", None) for worker in workers], failures)
            raise self._cleanup_error
        self._executor = None
        self._cleanup_complete = True

    def run_many(
        self,
        requests: Iterable[SimulationRunRequest],
        on_completed: Callable[[int, SimulationRunResult], None] | None = None,
    ) -> tuple[SimulationRunResult, ...]:
        """Meldet fertige Läufe sofort und gibt Ergebnisse in Eingabereihenfolge zurück."""
        if self._stop_event.is_set():
            self._stop_executor()
            raise SimulationStoppedError("Die Simulationsläufe wurden angehalten.")
        if self._closed:
            raise RuntimeError("Der ParallelSimulationRunner wurde bereits geschlossen.")

        # Sammelt die Simulationsaufträge; jeder enthält eine Policy-Factory und einen Seed.
        batch = tuple(requests)
        if self._stop_event.is_set():
            self._stop_executor()
            raise SimulationStoppedError("Die Simulationsläufe wurden angehalten.")
        if not batch:
            return ()

        # Den Pool beim ersten Auftrag starten und für weitere Aufrufe behalten.
        futures = {}
        results = {}

        def record_completed(future, *, stopping=False):
            index = futures[future]
            if index in results or future.cancelled():
                return
            # Ein Stop bewahrt erfolgreiche fertige Seeds auch dann, wenn ein
            # anderer Future gleichzeitig fehlschlug. Unvollständige Seeds
            # bleiben im Checkpoint offen und werden beim Fortsetzen neu geplant.
            if stopping and future.exception() is not None:
                return
            result = future.result()
            results[index] = result
            if on_completed is not None:
                on_completed(index, result)

        def stop():
            try:
                for future in futures:
                    if future.done():
                        record_completed(future, stopping=True)
            finally:
                for future in futures:
                    future.cancel()
                self._stop_executor()
            # Auch Resultate übernehmen, die während der Bereinigung noch
            # regulär im Elternprozess angekommen sind; keinen Callback doppeln.
            for future in futures:
                if future.done():
                    record_completed(future, stopping=True)
            raise SimulationStoppedError("Die Simulationsläufe wurden angehalten.")

        try:
            # Den Pool beim ersten Auftrag starten und für weitere Aufrufe behalten.
            if self._stop_event.is_set():
                stop()
            if self._executor is None:
                self._worker_stop = multiprocessing.get_context("spawn").Event()
                self._executor = ProcessPoolExecutor(
                    max_workers=self.max_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_initialize_simulation_worker,
                    initargs=(str(self.model_path), self._worker_stop),
                )
                self._cleanup_complete = False
            # Übergibt jeden Simulationsauftrag an den Pool.
            for index, request in enumerate(batch):
                if self._stop_event.is_set():
                    stop()
                # Beauftragt einen Worker mit diesem Lauf;
                # der Future macht das Ergebnis nach Abschluss abrufbar.
                future = self._executor.submit(_execute_simulation_request, request)
                futures[future] = index
                self._submitted.add(future)

            # Nicht unbegrenzt in as_completed() warten: Eine UI-Pause wird
            # auch dann bemerkt, wenn kein einziger Seed zeitnah fertig wird.
            pending = set(futures)
            while pending:
                if self._stop_event.is_set():
                    stop()
                completed, pending = wait(pending, timeout=_STOP_POLL_SECONDS,
                                          return_when=FIRST_COMPLETED)
                if self._stop_event.is_set():
                    stop()
                for future in completed:
                    record_completed(future)
            if self._stop_event.is_set():
                stop()
        except BaseException:
            for future in futures:
                future.cancel()
            if self._stop_event.is_set():
                self._stop_executor()
            raise

        # Die Rückgabe folgt der Auftragsreihenfolge, nicht der Fertigstellung.
        ordered_results = []
        for index in range(len(batch)):
            ordered_results.append(results[index])
        self._submitted.clear()
        return tuple(ordered_results)

    def close(self) -> None:
        """Beendet den Pool und wartet auf bereits laufende Simulationen."""
        self._closed = True
        if self._stop_event.is_set():
            self._stop_executor()
            return
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self._cleanup_complete = True

    def __enter__(self) -> ParallelSimulationRunner:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
