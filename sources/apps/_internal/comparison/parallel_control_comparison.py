"""Run the single web interface's common comparison in isolated worker processes.

Only this explicit command starts simulations. Importing the module, validating
a plan or showing a report never loads Torch or starts a process. CPU policies
share a bounded spawn pool; NN cases use a separate, single CUDA worker so the
CPU pool cannot accidentally fill GPU memory with independent CUDA contexts.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import multiprocessing
import os
from pathlib import Path
import queue
import random
import sys
from time import monotonic, perf_counter


SOURCES_DIRECTORY = Path(__file__).resolve().parents[3]
if str(SOURCES_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCES_DIRECTORY))

from apps._internal.worker_limits import process_pool_worker_limit

_PROGRESS_QUEUE = None
_NETWORK_CACHE = None


def _positive_integer(value, name, maximum=None):
    if type(value) is not int or value < 1 or maximum is not None and value > maximum:
        message = f"{name} muss eine positive ganze Zahl"
        if maximum is not None:
            message += f" bis {maximum}"
        raise ValueError(message + " sein.")
    return value


def build_cases(plan: dict) -> list[dict]:
    """One independent episode per controller/seed, with policy draws for NN only."""
    from apps._internal.comparison.evaluate_trained_policy import validate_seeds

    seeds = validate_seeds(plan.get("test_seeds"))
    controllers = plan.get("controllers")
    if not isinstance(controllers, list) or not controllers:
        raise ValueError("Mindestens eine Steuerung ist erforderlich.")
    identifiers = []
    cases = []
    for controller in controllers:
        if (not isinstance(controller, dict) or not isinstance(controller.get("id"), str)
                or not controller["id"] or controller.get("kind") not in
                ("random", "heuristic", "monte_carlo")):
            raise ValueError("Ungültige Steuerung im Vergleichsplan.")
        identifier = controller["id"]
        if identifier in identifiers:
            raise ValueError("Steuerungskennungen müssen eindeutig sein.")
        identifiers.append(identifier)
        draws = None
        if controller["kind"] == "monte_carlo":
            if type(controller.get("deterministic")) is not bool:
                raise ValueError("Der Auswahlmodus des Netzes fehlt.")
            if not controller["deterministic"]:
                draws = validate_seeds(plan.get("policy_seeds"), "Policy")
        for seed in seeds:
            policy_seeds = draws
            if policy_seeds is None:
                policy_seeds = [seed]
            for draw in policy_seeds:
                cases.append({"policy": identifier, "seed": seed, "policy_seed": draw})
    return cases


def validate_plan(plan: dict) -> dict:
    """Validate coordinator inputs without importing a simulator or neural library."""
    if not isinstance(plan, dict) or plan.get("format_version") != 2:
        raise ValueError("Ein gemeinsamer Vergleichsplan mit Format 2 ist erforderlich.")
    result = deepcopy(plan)
    result["cases"] = build_cases(result)
    context = result.get("artifact_context")
    if not isinstance(context, dict) or not isinstance(context.get("environment"), dict):
        raise ValueError("Die gemeinsame Bewertung und Umgebungskonfiguration fehlen.")
    if not isinstance(context.get("global_weights"), dict) or not context["global_weights"]:
        raise ValueError("Gemeinsame global_weights fehlen.")
    references = context.get("baseline_reference_values")
    preparation = result.get("reference_preparation")
    pending_references = references is None
    if pending_references:
        from apps._internal.comparison.evaluate_trained_policy import validate_seeds
        from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

        if result.get("reference_source") != "calibration" or not isinstance(preparation, dict):
            raise ValueError("Für fehlende Referenzwerte ist eine Referenzvorbereitung erforderlich.")
        reference_seeds = validate_seeds(preparation.get("seeds"), "Referenz")
        if set(reference_seeds) & set(result["test_seeds"]):
            raise ValueError("Referenz- und Test-Seeds müssen getrennt sein.")
        if any(controller["kind"] == "monte_carlo" for controller in result["controllers"]):
            raise ValueError("Ein Netzvergleich muss seine gespeicherten Referenzwerte verwenden.")
        if (not isinstance(result.get("model_file"), str)
                or not model_file_matches(result["model_file"], context.get("model_sha256"))):
            raise ValueError("Die Referenzvorbereitung gehört nicht zur ausgewählten Fabrik.")
    elif not isinstance(references, dict) or not references:
        raise ValueError("Gemeinsame baseline_reference_values fehlen.")
    else:
        for name in ("makespan", "total_tardiness", "total_transport_time", "tool_change_time"):
            value = references.get(name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"Die gemeinsame Zeitreferenz {name} muss positiv und endlich sein.")
    limit = context["environment"].get("max_simulation_time")
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("Die gemeinsame simulierte Zeitgrenze muss positiv und endlich sein.")
    preparation_limit = preparation.get("max_simulation_time") if pending_references else None
    if pending_references and (isinstance(preparation_limit, bool)
                               or preparation_limit != limit):
        raise ValueError("Referenz- und Testläufe müssen dieselbe Simulationszeitgrenze verwenden.")
    worker_limit = process_pool_worker_limit()
    result["cpu_workers"] = _positive_integer(result.get("cpu_workers", min(2, worker_limit)), "CPU-Worker", worker_limit)
    has_network = any(controller["kind"] == "monte_carlo" for controller in result["controllers"])
    if has_network:
        result["gpu_workers"] = _positive_integer(result.get("gpu_workers", 1), "GPU-Worker", 1)
    else:
        if type(result.get("gpu_workers", 0)) is not int or result.get("gpu_workers", 0) not in (0, 1):
            raise ValueError("Ein Vergleich ohne Netz benötigt keinen GPU-Worker.")
        result["gpu_workers"] = 0
    for name in ("model_file", "report_file", "progress_file"):
        if not isinstance(result.get(name), str) or not result[name]:
            raise ValueError(f"{name} fehlt.")
    report, progress = Path(result["report_file"]).resolve(), Path(result["progress_file"]).resolve()
    if report == progress or report.suffix.lower() != ".json" or progress.suffix.lower() != ".json":
        raise ValueError("Bericht und Fortschritt benötigen verschiedene JSON-Dateien.")
    protected = {Path(result["model_file"]).resolve()}
    for controller in result["controllers"]:
        if controller["kind"] == "monte_carlo":
            directory = Path(controller.get("run_dir", "")).resolve()
            checkpoint_name = controller.get("checkpoint_file", "model.pt")
            if (not isinstance(checkpoint_name, str) or not checkpoint_name
                    or Path(checkpoint_name).name != checkpoint_name or ":" in checkpoint_name
                    or "\\" in checkpoint_name or "/" in checkpoint_name):
                raise ValueError("Der Netzcheckpoint muss ein einfacher Dateiname sein.")
            protected.update((directory / "manifest.json", directory / checkpoint_name))
    if report in protected or progress in protected:
        raise ValueError("Vergleichsberichte dürfen keine Fabrik- oder Modelldatei ersetzen.")
    preserved = result.get("resume_runs", [])
    if not isinstance(preserved, list):
        raise ValueError("Die übernommenen Vergleichsläufe müssen als Liste vorliegen.")
    previous_elapsed = result.get("resume_elapsed_seconds", 0.0)
    if (isinstance(previous_elapsed, bool) or not isinstance(previous_elapsed, (int, float))
            or not math.isfinite(previous_elapsed) or previous_elapsed < 0):
        raise ValueError("Die übernommene Vergleichslaufzeit muss endlich und nicht negativ sein.")
    expected = {_case_key(case) for case in result["cases"]}
    seen = set()
    for run in preserved:
        if not isinstance(run, dict) or run.get("error") or run.get("status") == "failed":
            raise ValueError("Ein fehlerhafter Testfall darf nicht als fertiges Ergebnis übernommen werden.")
        if (not isinstance(run.get("policy"), str) or type(run.get("seed")) is not int
                or type(run.get("policy_seed")) is not int):
            raise ValueError("Die Kennung eines übernommenen Vergleichsfalls fehlt.")
        key = _case_key(run)
        if key not in expected or key in seen:
            raise ValueError("Übernommene Vergleichsfälle sind doppelt oder gehören nicht zum Versuchsplan.")
        seen.add(key)
    if preserved:
        if pending_references:
            raise ValueError("Gespeicherte Testläufe benötigen bereits feststehende Referenzwerte.")
        from apps._internal.comparison.comparison_report import build_comparison_view
        from apps._internal.comparison.evaluate_trained_policy import summarize_results

        build_comparison_view({**result, "status": "in_progress", "runs": preserved, "failed_cases": [],
                               "elapsed_seconds": 0.0,
                               "summary": summarize_results(preserved, result["cases"], execution_ok=True)})
    return result


def _atomic_json(path: Path, payload: dict) -> None:
    from apps._internal.comparison.comparison_storage import atomic_json

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, payload)


def _stop_requested(plan) -> bool:
    """Read the cooperative signal for this exact report, never a PID."""
    report = Path(plan["report_file"]).resolve()
    signal = report.with_name("stop_requested.json")
    try:
        if signal.is_symlink():
            return False
        with signal.open(encoding="utf-8-sig") as stream:
            request = json.load(stream)
        return (isinstance(request, dict) and request.get("format_version") == 1
                and request.get("controller") == "web_evaluation"
                and isinstance(request.get("report_file"), str)
                and Path(request["report_file"]).resolve() == report)
    except (OSError, ValueError, TypeError):
        return False


def _mark_interrupted(report, *, cleanup_confirmed):
    # Keep the existing status vocabulary so partial reports remain resumable.
    # In particular, interrupted work is neither a completed simulation nor a
    # simulation-time-limit result, and receives no invented run/metric entry.
    report.update(status="failed", interrupted=True, stop_reason="user_request",
                  stop_requested=True, cleanup_confirmed=cleanup_confirmed)


def _report_context_matches(plan, report):
    expected, actual = plan.get("artifact_context"), report.get("artifact_context")
    if expected == actual:
        return True
    # A running calibration is allowed to add only its measured reference values.
    if (plan.get("reference_source") != "calibration" or not isinstance(expected, dict)
            or expected.get("baseline_reference_values") is not None or not isinstance(actual, dict)):
        return False
    prepared = deepcopy(actual)
    references = prepared.pop("baseline_reference_values", None)
    original = deepcopy(expected)
    original.pop("baseline_reference_values", None)
    if prepared != original or not isinstance(references, dict) or not references:
        return False
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or value <= 0 for value in references.values()):
        return False
    recorded, settings = report.get("reference_preparation"), plan.get("reference_preparation")
    matches = (isinstance(recorded, dict) and isinstance(settings, dict)
            and recorded.get("status") == "finished"
            and recorded.get("model_sha256") == expected.get("model_sha256")
            and recorded.get("global_weights") == expected.get("global_weights")
            and recorded.get("seeds") == settings.get("seeds")
            and recorded.get("max_simulation_time") == settings.get("max_simulation_time"))
    if not matches:
        return False
    from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import (
        GlobalSimulationEvaluation, GlobalSimulationWeights,
    )

    try:
        rows = recorded["metrics_by_seed"]
        measured = [_checked_reference_metrics(rows[str(seed)]) for seed in settings["seeds"]]
        computed = GlobalSimulationEvaluation(GlobalSimulationWeights(**expected["global_weights"])).calculate_baseline_reference_values(measured)
        return computed == references
    except (KeyError, TypeError, ValueError):
        return False


def preserve_interrupted_report(plan, *, cleanup_confirmed=True) -> dict:
    """Finalize an existing checkpoint after the supervisor reaped its process."""
    from apps._internal.comparison.evaluate_trained_policy import summarize_results

    report_path, progress_path = Path(plan["report_file"]), Path(plan["progress_file"])
    with report_path.open(encoding="utf-8-sig") as stream:
        report = json.load(stream)
    if not isinstance(report, dict) or report.get("format_version") != 2:
        raise ValueError("Der Vergleichszwischenstand ist nicht lesbar.")
    for name in ("controllers", "test_seeds", "policy_seeds"):
        if report.get(name) != plan.get(name):
            raise ValueError("Der Vergleichszwischenstand gehört nicht zum gestoppten Auftrag.")
    if not _report_context_matches(plan, report):
        raise ValueError("Der Vergleichszwischenstand verwendet andere Bewertungsbedingungen.")
    if report.get("cases") != build_cases(plan) or not isinstance(report.get("runs"), list):
        raise ValueError("Die gespeicherten Testfälle gehören nicht zum gestoppten Auftrag.")
    _mark_interrupted(report, cleanup_confirmed=cleanup_confirmed)
    report["summary"] = summarize_results(report["runs"], report["cases"], execution_ok=False)
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    if not cleanup_confirmed:
        report["cleanup_uncertain"] = True
    _atomic_json(report_path, report)
    _atomic_json(progress_path, {"format_version": 2, "status": "failed", "interrupted": True,
                                "stop_requested": True, "cleanup_confirmed": cleanup_confirmed,
                                "cleanup_uncertain": not cleanup_confirmed,
                                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                                "elapsed_seconds": report.get("elapsed_seconds", 0.0),
                                "expected_runs": len(report["cases"]),
                                "recorded_runs": len(report["runs"]),
                                "failed_runs": len(report.get("failed_cases") or []),
                                "pending_runs": len(report["cases"]) - len(report["runs"])
                                                - len(report.get("failed_cases") or []),
                                "active_cases": [], "cpu_workers": plan["cpu_workers"],
                                "gpu_workers": plan["gpu_workers"],
                                "phase": report.get("phase", "comparison"),
                                "reference_calibration": report.get("reference_calibration")})
    return report


def _case_key(case):
    return case["policy"], case["seed"], case["policy_seed"]


def _initialize_worker(progress_queue):
    global _PROGRESS_QUEUE
    _PROGRESS_QUEUE = progress_queue


def _send_progress(case, started, *, decisions=0, simulation_hours=None):
    if _PROGRESS_QUEUE is None:
        return
    value = {**case, "worker_pid": os.getpid(), "decisions": int(decisions),
             "simulation_hours": simulation_hours, "elapsed_seconds": perf_counter() - started,
             "case_elapsed_seconds": perf_counter() - started}
    try:
        _PROGRESS_QUEUE.put_nowait(value)
    except queue.Full:
        pass  # Telemetry must not stop or change an otherwise valid simulation.


def _common_score(metrics, completed, waits, decisions, context):
    from SpineML.Control.RLPolicy.Shared.TrainingSetup import evaluation_from_context
    from SpineML.GlobalEvaluation.TotalCost import total_cost

    evaluation = evaluation_from_context(context)
    cost = evaluation.calculate_weighted_sum_of_metrics_relative_to_baseline(metrics)
    version = context["environment"].get("cost_version", "legacy")
    if version in ('completion_v2', 'production_v3'):
        scored = total_cost(cost, metrics.__dict__, completed, waits, decisions, version=version)
    else:
        scored = None
    return {"global_cost": float(cost), "total_cost": scored, "cost_complete": completed}


def _cpu_case(job, started):
    from dataclasses import asdict
    from SpineML.Control.RandomPolicy.RandomPolicy import RandomPolicy
    from SpineML.Control.HeuristicPolicy.HeuristicPolicyFactory import HeuristicPolicyFactory
    from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
    from SpineML.SimulationExecution.FactoryLoader import load_layout_and_scenario
    from SpineML.SimulationExecution.SimulationRunner import SimulationRunner

    case, controller, context = job["case"], job["controller"], job["artifact_context"]
    layout, scenario = load_layout_and_scenario(job["model_file"])

    class MetricsRunner(SimulationRunner):
        last_metrics = None

        def collect_global_metrics(self, sim_layout, sim_scenario, simulation_end_time):
            self.last_metrics = super().collect_global_metrics(sim_layout, sim_scenario, simulation_end_time)
            return self.last_metrics

    if controller["kind"] == "random":
        policy = RandomPolicy(case["policy_seed"])
    else:
        values = controller.get("weights")
        if values is not None:
            factory = HeuristicPolicyFactory(HeuristicWeights(**values))
        else:
            factory = HeuristicPolicyFactory()
        policy = factory(case["policy_seed"])
    original_decision = policy.make_decision
    last_progress = 0

    def with_progress(observation):
        nonlocal last_progress
        decision = original_decision(observation)
        count = policy.decision_count
        if count - last_progress >= 250:
            last_progress = count
            _send_progress(case, started, decisions=count,
                           simulation_hours=float(observation.simulation_configuration_snapshot["time"]))
        return decision

    policy.make_decision = with_progress
    runner = MetricsRunner(layout, scenario, till=context["environment"]["max_simulation_time"])
    try:
        metrics = runner.run_policy(policy, case["seed"])
    except RuntimeError:
        if (runner.last_metrics is None or runner.last_metrics.unfinished_jobs == 0
                or runner.last_run_statistics is None
                or runner.last_run_statistics.get("simulation_end_time") is None
                or runner.last_run_statistics["simulation_end_time"] < runner.till):
            raise  # A technical simulation failure is not a time-limit result.
        metrics = runner.last_metrics
    completed = metrics.unfinished_jobs == 0
    waits, decisions = int(policy.voluntary_wait_count), int(policy.decision_count)
    limit_reason = None
    if not completed:
        limit_reason = "max_simulation_time"
    return {**case, "terminated": completed, "truncated": not completed,
            "limit_reason": limit_reason,
            "metrics": asdict(metrics), "decisions": decisions,
            "voluntary_wait_count": waits,
            "simulation_end_time": runner.last_run_statistics["simulation_end_time"],
            **_common_score(metrics, completed, waits, decisions, context)}


def _network_for(controller):
    """Keep at most one network resident in the dedicated GPU worker."""
    global _NETWORK_CACHE
    import torch
    from SpineML.Control.RLPolicy.Shared.TrainedPolicy import training_algorithm_classes

    checkpoint = Path(controller["run_dir"]) / controller.get("checkpoint_file", "model.pt")
    cache_key = str(checkpoint.resolve()), checkpoint.stat().st_mtime_ns
    if _NETWORK_CACHE is not None and _NETWORK_CACHE[0] == cache_key:
        return _NETWORK_CACHE[1]
    _NETWORK_CACHE = None
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA ist für die Netz-Auswertung nicht verfügbar; kein CPU-Fallback.")
    torch.set_num_threads(1)
    probe = torch.ones(1, device="cuda")
    torch.cuda.synchronize()
    del probe
    with (Path(controller["run_dir"]) / "manifest.json").open(encoding="utf-8-sig") as stream:
        manifest = json.load(stream)
    algorithm_class, policy_class = training_algorithm_classes(manifest)
    network = algorithm_class.load(checkpoint, device="cuda", seed=None)
    if not isinstance(network.policy, policy_class):
        raise ValueError("Der Netzcheckpoint passt nicht zur angegebenen Policyklasse.")
    network.policy.set_training_mode(False)
    _NETWORK_CACHE = cache_key, network
    return network


def _nn_case(job, started):
    import numpy as np
    import torch
    from SpineML.Control.RLPolicy.Shared.SpineRLEnv import SpineRLEnv
    from SpineML.Control.RLPolicy.Shared.TrainingSetup import validate_training_context, evaluation_from_context
    from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics
    from apps._internal.comparison.evaluate_trained_policy import initial_policy_rng_states

    case, controller, common = job["case"], job["controller"], job["artifact_context"]
    _, _, config = validate_training_context(controller["context"], job["model_file"])
    config["max_simulation_time"] = common["environment"]["max_simulation_time"]
    config["response_timeout"] = common["environment"].get("response_timeout", config["response_timeout"])
    # Encoder dimensions remain specific to the saved model; only the scoring
    # reference and episode budget are shared across comparison controllers.
    environment = SpineRLEnv(job["model_file"], evaluation_from_context(common),
                             include_debug_info=False, **config)
    try:
        network = _network_for(controller)
        if (network.observation_space != environment.observation_space
                or network.action_space != environment.action_space
                or network.network_schema != environment.encoder.network_schema):
            raise ValueError("Netz-Ein-/Ausgabe oder Feldzuordnung passen nicht zur Fabrik.")
        device = torch.device("cuda")
        gpu_index = torch.cuda.current_device()
        policy_python, policy_numpy, policy_cuda = initial_policy_rng_states(
            case["policy_seed"], numpy=np, torch=torch, device=device)
        observation, info = environment.reset(seed=case["seed"])
        terminated = truncated = False
        reward_sum = 0.0
        state = None
        decisions = 0
        while not terminated and not truncated:
            python_state, numpy_state = random.getstate(), np.random.get_state()
            try:
                random.setstate(policy_python)
                np.random.set_state(policy_numpy)
                with torch.random.fork_rng(devices=[gpu_index]):
                    torch.cuda.set_rng_state(policy_cuda, gpu_index)
                    if controller.get('mask_wait'):
                        options = {'mask_wait_candidates': environment.unwrapped._request.candidates}
                    else:
                        options = {}
                    action, state = network.predict(observation, state=state,
                                                    deterministic=controller["deterministic"], **options)
                    policy_cuda = torch.cuda.get_rng_state(gpu_index)
                policy_python, policy_numpy = random.getstate(), np.random.get_state()
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
            observation, reward, terminated, truncated, info = environment.step(int(np.asarray(action).item()))
            reward_sum += float(reward)
            decisions = int(info.get("decision_count", decisions + 1))
            if decisions and decisions % 250 == 0 and not (terminated or truncated):
                _send_progress(case, started, decisions=decisions,
                               simulation_hours=float(info["simulation_time"]))
        metrics = GlobalSimulationMetrics(**info["metrics"])
        waits = int(info.get("voluntary_wait_count", 0))
        completed = bool(terminated) and not truncated and metrics.unfinished_jobs == 0
        return {**case, "terminated": bool(terminated), "truncated": bool(truncated),
                "metrics": dict(info["metrics"]), "decisions": decisions,
                "voluntary_wait_count": waits, "reward": reward_sum,
                "simulation_end_time": info.get("simulation_time"),
                "limit_reason": info.get("truncation_reason"),
                "mask_wait": bool(controller.get("mask_wait")),
                **_common_score(metrics, completed, waits, decisions, common)}
    finally:
        environment.close()


def run_case(job):
    """Executed only in an owned spawn worker. Return errors, never fake metrics."""
    started = perf_counter()
    case = job["case"]
    _send_progress(case, started)
    try:
        if job['controller']['kind'] == 'monte_carlo':
            run = _nn_case(job, started)
        else:
            run = _cpu_case(job, started)
        # A non-finite metric is a technical failure, not a cheap production
        # result. Validate before it can poison all future atomic report saves.
        json.dumps(run, allow_nan=False)
        return {**run, "worker_pid": os.getpid(), "elapsed_seconds": perf_counter() - started}
    except Exception as error:
        return {**case, "status": "failed", "worker_pid": os.getpid(),
                "elapsed_seconds": perf_counter() - started,
                "error": {"type": type(error).__name__, "message": str(error)}}


def _shutdown_pool(executor, *, abort=False):
    """Only process handles created by this executor can be terminated here."""
    if executor is None:
        return
    if not abort:
        executor.shutdown(wait=True, cancel_futures=True)
        return
    processes = list((getattr(executor, "_processes", None) or {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    deadline = monotonic() + 5
    for process in processes:
        process.join(timeout=max(0.0, deadline - monotonic()))
    for process in processes:
        if process.is_alive() and hasattr(process, "kill"):
            process.kill()
    deadline = monotonic() + 5
    for process in processes:
        process.join(timeout=max(0.0, deadline - monotonic()))
    executor.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        if process.is_alive():
            raise RuntimeError("Eigene Vergleichsworker konnten nicht vollständig beendet werden.")


def _reference_case(job):
    """One complete standard-heuristic run; imported only in an explicit worker."""
    from dataclasses import asdict
    from SpineML.Control.HeuristicPolicy.HeuristicPolicyFactory import HeuristicPolicyFactory
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches
    from SpineML.SimulationExecution.FactoryLoader import load_layout_and_scenario
    from SpineML.SimulationExecution.SimulationRunner import SimulationRunner

    if not model_file_matches(job["model_file"], job["model_sha256"]):
        raise ValueError("Die Fabrikdatei wurde vor dem Referenzlauf geändert.")
    layout, scenario = load_layout_and_scenario(job["model_file"])
    runner = SimulationRunner(layout, scenario, till=job["max_simulation_time"])
    metrics = runner.run_policy(HeuristicPolicyFactory()(job["seed"]), job["seed"])
    return {"seed": job["seed"], "metrics": asdict(metrics),
            "statistics": dict(runner.last_run_statistics)}


def _checked_reference_metrics(value):
    """Reference runs must be complete, finite measurements, never test results."""
    from dataclasses import asdict
    from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics

    if not isinstance(value, dict):
        raise ValueError("Ein Referenzlauf benötigt erfasste Produktionskennzahlen.")
    try:
        metrics = GlobalSimulationMetrics(**value)
    except TypeError as error:
        raise ValueError("Die Kennzahlen des Referenzlaufs sind unvollständig.") from error
    for name, metric in asdict(metrics).items():
        if (isinstance(metric, bool) or not isinstance(metric, (int, float))
                or not math.isfinite(metric) or metric < 0):
            raise ValueError("Referenzkennzahlen müssen endlich und nichtnegativ sein.")
        if name not in ("makespan", "total_tardiness", "total_transport_time", "tool_change_time") and type(metric) is not int:
            raise ValueError("Referenz-Jobzahlen müssen ganze Zahlen sein.")
    if (metrics.total_jobs < 1 or metrics.unfinished_jobs != 0
            or metrics.completed_jobs != metrics.total_jobs):
        raise ValueError("Ein Referenzlauf muss innerhalb der Zeitgrenze alle Jobs abschließen.")
    return metrics


def _prepare_references(plan, report, save, pools, executor_factory, context,
                        progress_queue, reference_function):
    """Prepare/reuse only this factory's baseline, before scheduling any test case."""
    if plan["artifact_context"].get("baseline_reference_values") is not None:
        return True
    from dataclasses import asdict
    from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import (
        GlobalSimulationEvaluation, GlobalSimulationWeights,
    )

    settings = plan["reference_preparation"]
    seeds = settings["seeds"]
    identity = {"model_sha256": plan["artifact_context"]["model_sha256"],
                "global_weights": plan["artifact_context"]["global_weights"],
                "seeds": list(seeds), "max_simulation_time": settings["max_simulation_time"]}
    calibration_file = Path(plan["report_file"]).with_name("reference_calibration.json")
    saved = deepcopy(plan.get("resume_reference_metrics") or {})
    if not isinstance(saved, dict) or set(saved) - {str(seed) for seed in seeds}:
        raise ValueError("Die gesicherten Referenzläufe passen nicht zu den Referenz-Seeds.")
    if calibration_file.exists():
        with calibration_file.open(encoding="utf-8-sig") as stream:
            checkpoint = json.load(stream)
        if (not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1
                or any(checkpoint.get(key) != value for key, value in identity.items())):
            raise ValueError("Die Referenzsicherung gehört zu einer anderen Fabrik oder Bewertung.")
        recorded = checkpoint.get("metrics_by_seed")
        if not isinstance(recorded, dict) or set(recorded) - {str(seed) for seed in seeds}:
            raise ValueError("Die Referenzsicherung enthält unbekannte Seeds.")
        for key, value in recorded.items():
            if key in saved and saved[key] != value:
                raise ValueError("Die Referenzsicherungen widersprechen sich.")
            saved[key] = value
    for value in saved.values():
        _checked_reference_metrics(value)
    statistics = {}
    report["phase"] = "reference_calibration"

    def persist(status="in_progress"):
        _atomic_json(calibration_file, {"format_version": 1, **identity,
                                      "metrics_by_seed": saved,
                                      "statistics_by_seed": statistics,
                                      "status": status})
        report["reference_preparation"] = {**identity, "status": status,
            "completed_seeds": [seed for seed in seeds if str(seed) in saved],
            "metrics_by_seed": deepcopy(saved)}
        report["reference_calibration"] = {"status": status,
            "completed_runs": len(saved), "expected_runs": len(seeds)}
        save()

    persist()
    missing = deque(seed for seed in seeds if str(seed) not in saved)
    pending = {}
    if missing and not _stop_requested(plan):
        pools["cpu"] = executor_factory(max_workers=plan["cpu_workers"], mp_context=context,
                                         initializer=_initialize_worker, initargs=(progress_queue,))

    def submit():
        while missing and len(pending) < plan["cpu_workers"] and not _stop_requested(plan):
            seed = missing.popleft()
            job = {"model_file": plan["model_file"], "model_sha256": identity["model_sha256"],
                   "seed": seed, "max_simulation_time": settings["max_simulation_time"]}
            pending[pools["cpu"].submit(reference_function, job)] = seed

    try:
        submit()
        while pending:
            finished, _ = wait(tuple(pending), timeout=0.25, return_when=FIRST_COMPLETED)
            finished.update(future for future in pending if future.done())
            for future in finished:
                seed = pending.pop(future)
                result = future.result()
                if not isinstance(result, dict) or result.get("seed") != seed:
                    raise ValueError("Der Referenzworker lieferte einen falschen Seed.")
                metrics = _checked_reference_metrics(result.get("metrics"))
                saved[str(seed)] = asdict(metrics)
                statistics[str(seed)] = result.get("statistics")
                persist()
            if _stop_requested(plan):
                persist("interrupted")
                return False
            submit()
        if _stop_requested(plan):
            persist("interrupted")
            return False
        evaluation = GlobalSimulationEvaluation(GlobalSimulationWeights(**identity["global_weights"]))
        references = evaluation.calculate_baseline_reference_values(
            [_checked_reference_metrics(saved[str(seed)]) for seed in seeds])
        if any(not math.isfinite(value) or value <= 0 for value in references.values()):
            raise ValueError("Die ermittelten Zeitreferenzen müssen positiv und endlich sein.")
        plan["artifact_context"]["baseline_reference_values"] = references
        report["artifact_context"] = deepcopy(plan["artifact_context"])
        report["phase"] = "comparison"
        persist("finished")
        return True
    finally:
        for future in pending:
            future.cancel()


def run_comparison(plan, *, executor_factory=None, case_function=None,
                   reference_function=None) -> dict:
    """Coordinate bounded CPU/GPU pools, persist every real result and progress."""
    from apps._internal.comparison.evaluate_trained_policy import summarize_results

    plan = validate_plan(plan)
    executor_factory = executor_factory or ProcessPoolExecutor
    case_function = case_function or run_case
    reference_function = reference_function or _reference_case
    report_path, progress_path = Path(plan["report_file"]), Path(plan["progress_file"])
    if report_path.exists() or progress_path.exists():
        raise FileExistsError("Für einen neuen Vergleich müssen neue Berichtsdateien verwendet werden.")
    controllers = {}
    for item in plan["controllers"]:
        controllers[item["id"]] = item
    cases = plan["cases"]
    runs = deepcopy(plan.get("resume_runs") or [])
    completed_keys = {_case_key(run) for run in runs}
    queues = {"cpu": deque(), "gpu": deque()}
    for case in cases:
        if _case_key(case) in completed_keys:
            continue
        if controllers[case['policy']]['kind'] == 'monte_carlo':
            kind = 'gpu'
        else:
            kind = 'cpu'
        queues[kind].append(case)
    started = perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    failed = []
    active = {}
    report = {"format_version": 2, "algorithm": "ControlComparison", "status": "in_progress",
              "phase": ("reference_calibration" if plan["artifact_context"].get("baseline_reference_values") is None
                        else "comparison"),
              "started_at_utc": started_utc, "test_seeds": plan["test_seeds"],
              "deterministic": plan.get("deterministic"), "policy_seeds": plan.get("policy_seeds"),
              "modes": plan.get("modes"),
              "controllers": plan["controllers"], "cases": cases,
              "artifact_context": plan["artifact_context"],
              "model_sha256": plan["artifact_context"].get("model_sha256"),
              "local_model_sha256": plan.get("local_model_sha256"),
              "model_file": plan["model_file"], "cpu_workers": plan["cpu_workers"],
              "gpu_workers": plan["gpu_workers"], "runs": runs, "failed_cases": failed,
              "cost_version": plan["artifact_context"]["environment"].get("cost_version", "legacy"),
              "optimization_provenance": plan.get("optimization_provenance"),
              "case_implementation_hashes": plan.get("case_implementation_hashes"),
              "warnings": list(plan.get("warnings") or [])}
    if plan.get("resume_source_report"):
        report.update(resume_source_report=plan["resume_source_report"],
                      resume_attempt=plan["resume_attempt"],
                      reused_runs=len(runs), elapsed_seconds_before_attempt=plan["resume_elapsed_seconds"])
    optimized = None
    for controller in plan["controllers"]:
        if controller["kind"] == "heuristic" and controller.get("weights") is not None:
            optimized = controller
            break
    if optimized is not None:
        report['optimized_weights_source'] = {'source': 'saved_comparison_plan', 'weights': optimized['weights'],
                                            'provenance': optimized.get('provenance', plan.get('optimization_provenance'))}
    else:
        report['optimized_weights_source'] = None
    report["optimized_weights_sources"] = [
        {"controller": controller["id"], "report_file": controller.get("optimization_report"),
         "weights": controller["weights"], "provenance": controller.get("provenance", plan.get("optimization_provenance"))}
        for controller in plan["controllers"]
        if controller["kind"] == "heuristic" and controller.get("weights") is not None
    ]
    if plan.get("reference_run_dir"):
        report["reference_run_dir"] = plan["reference_run_dir"]
    for name in ("reference_source", "reference_file", "reference_preparation"):
        if name in plan:
            report[name] = deepcopy(plan[name])

    def save():
        report["attempt_elapsed_seconds"] = perf_counter() - started
        report["elapsed_seconds"] = float(plan.get("resume_elapsed_seconds", 0.0)) + report["attempt_elapsed_seconds"]
        report["summary"] = summarize_results(runs, cases, execution_ok=report["status"] != "failed")
        _atomic_json(report_path, report)
        _atomic_json(progress_path, {"format_version": 2, "status": report["status"],
                                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                                    "elapsed_seconds": report["elapsed_seconds"],
                                    "expected_runs": len(cases), "recorded_runs": len(runs),
                                    "failed_runs": len(failed),
                                    "pending_runs": len(cases) - len(runs) - len(failed) - len(active),
                                    "active_cases": list(active.values()),
                                    "phase": report.get("phase", "comparison"),
                                    "reference_preparation": report.get("reference_preparation"),
                                    "reference_calibration": report.get("reference_calibration"),
                                    "interrupted": bool(report.get("interrupted")),
                                    "stop_requested": bool(report.get("stop_requested")),
                                    "cleanup_confirmed": report.get("cleanup_confirmed"),
                                    "cleanup_uncertain": bool(report.get("cleanup_uncertain")),
                                    "cpu_workers": plan["cpu_workers"], "gpu_workers": plan["gpu_workers"]})

    save()
    if _stop_requested(plan):
        _mark_interrupted(report, cleanup_confirmed=True)
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        return report  # No queue, executor, worker, CUDA context or simulation was started.
    context = multiprocessing.get_context("spawn")
    progress_queue = context.Queue(maxsize=1024)
    pools = {}
    pending = {}
    limits = {"cpu": plan["cpu_workers"], "gpu": plan["gpu_workers"]}
    aborted = False
    try:
        if not _prepare_references(plan, report, save, pools, executor_factory,
                                   context, progress_queue, reference_function):
            aborted = True
            _mark_interrupted(report, cleanup_confirmed=False)
            return report
        for kind in ("cpu", "gpu"):
            if queues[kind] and kind not in pools and not _stop_requested(plan):
                pools[kind] = executor_factory(max_workers=limits[kind], mp_context=context,
                                               initializer=_initialize_worker, initargs=(progress_queue,))

        def submit_available():
            for kind, pool in pools.items():
                inflight = 0
                for pending_kind, pending_case in pending.values():
                    if pending_kind == kind:
                        inflight += 1
                while queues[kind] and inflight < limits[kind] and not _stop_requested(plan):
                    case = queues[kind].popleft()
                    job = {"case": case, "controller": controllers[case["policy"]],
                           "artifact_context": plan["artifact_context"], "model_file": plan["model_file"]}
                    future = pool.submit(case_function, job)
                    pending[future] = kind, case
                    inflight += 1

        submit_available()
        last_save = perf_counter()
        while pending:
            finished, _ = wait(tuple(pending), timeout=0.25, return_when=FIRST_COMPLETED)
            telemetry_changed = False
            while True:
                try:
                    update = progress_queue.get_nowait()
                except queue.Empty:
                    break
                key = _case_key(update)
                if key not in completed_keys:
                    active[key] = update
                    telemetry_changed = True
            # Harvest every result already available before aborting; do not
            # discard a just-completed case merely because Stop was clicked.
            finished.update(future for future in pending if future.done())
            for future in finished:
                _, case = pending.pop(future)
                result = future.result()  # Broken workers abort scheduling, not masquerade as limits.
                if not isinstance(result, dict) or _case_key(result) != _case_key(case):
                    raise ValueError("Ein Vergleichsworker lieferte einen falschen Testfall.")
                json.dumps(result, allow_nan=False)
                completed_keys.add(_case_key(case))
                active.pop(_case_key(case), None)
                if result.get("error") is not None:
                    failed.append(result)
                    print(f"{case['policy']}, Seed {case['seed']}: Fehler: {result['error']['message']}", flush=True)
                else:
                    runs.append(result)
                    print(f"{case['policy']}, Seed {case['seed']}: abgeschlossen={result['terminated']}, "
                          f"Kosten={result['global_cost']:.5f}", flush=True)
                save()
                last_save = perf_counter()
            if _stop_requested(plan) and len(runs) + len(failed) < len(cases):
                aborted = True
                _mark_interrupted(report, cleanup_confirmed=False)
                save()
                break
            submit_available()
            if telemetry_changed and perf_counter() - last_save >= 0.5:
                save()
                last_save = perf_counter()
        if _stop_requested(plan) and len(runs) + len(failed) < len(cases):
            aborted = True
            _mark_interrupted(report, cleanup_confirmed=False)
        elif failed:
            report['status'] = 'failed'
        else:
            report['status'] = 'finished'
    except BaseException as error:
        aborted = True
        report["status"] = "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        cleanup_errors = []
        if aborted:
            for future in pending:
                future.cancel()
        for pool in pools.values():
            try:
                _shutdown_pool(pool, abort=aborted)
            except Exception as error:
                cleanup_errors.append(str(error))
        if cleanup_errors:
            report["status"] = "failed"
            report["cleanup_uncertain"] = True
            report["cleanup_errors"] = cleanup_errors
            report["cleanup_confirmed"] = False
        else:
            report["cleanup_confirmed"] = True
        active.clear()
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        progress_queue.close()
        progress_queue.cancel_join_thread()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        with args.plan.open(encoding="utf-8-sig") as stream:
            plan = json.load(stream)
        result = run_comparison(plan)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Vergleich fehlgeschlagen: {error}", file=sys.stderr, flush=True)
        return 1
    if result['status'] == 'finished':
        return 0
    else:
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
