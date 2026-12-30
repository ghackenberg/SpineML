"""Existing heuristic exports and in-process ownership; no simulations or file writes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import math
from numbers import Integral, Real
from pathlib import Path
import threading

from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights


_OPTIMIZATION_REGISTRY = {}
_OPTIMIZATION_REGISTRY_LOCK = threading.Lock()


def running_optimizations(project_root) -> list[dict]:
    """Read active searches shared by browser sessions in this Python process."""
    root = Path(project_root).resolve()
    with _OPTIMIZATION_REGISTRY_LOCK:
        entry = _OPTIMIZATION_REGISTRY.get(root)
        if entry is None:
            return []
        state = entry["state"]
        if not state.get("running"):
            del _OPTIMIZATION_REGISTRY[root]
            return []
        return [{"model_file": entry["model_file"], "status": "active",
                 "blocks_start": True, "phase": state.get("phase")}]


def register_optimization(project_root, state, model_file) -> None:
    """Claim one search per process/root; the caller holds the shared start lock."""
    root = Path(project_root).resolve()
    if not isinstance(state, Mapping) or state.get("running") is not True:
        raise ValueError("Nur eine gestartete Gewichtssuche kann registriert werden.")
    factory = Path(model_file)
    if not factory.is_absolute():
        factory = root / factory
    factory = str(factory.resolve())
    with _OPTIMIZATION_REGISTRY_LOCK:
        previous = _OPTIMIZATION_REGISTRY.get(root)
        if previous is not None and previous["state"].get("running"):
            raise RuntimeError("Es läuft bereits eine Gewichtssuche für dieses Projekt.")
        _OPTIMIZATION_REGISTRY[root] = {"state": state, "model_file": factory}


def finish_optimization(project_root, state) -> None:
    """Release only this exact search, never a newer browser session's owner."""
    root = Path(project_root).resolve()
    with _OPTIMIZATION_REGISTRY_LOCK:
        entry = _OPTIMIZATION_REGISTRY.get(root)
        if entry is not None and entry["state"] is state:
            del _OPTIMIZATION_REGISTRY[root]


def _json_value(value, name="Export"):
    """Make an independent JSON-compatible copy, rejecting nonfinite numbers."""
    if is_dataclass(value) and not isinstance(value, type):
        copied = {}
        for field in fields(value):
            item = getattr(value, field.name)
            copied[field.name] = _json_value(item, f"{name}.{field.name}")
        return copied
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str):
                raise ValueError(f"{name} enthält einen Schlüssel, der kein Text ist.")
        copied = {}
        for key, item in value.items():
            copied[key] = _json_value(item, f"{name}.{key}")
        return copied
    if isinstance(value, (tuple, list)):
        copied = []
        for index, item in enumerate(value):
            copied.append(_json_value(item, f"{name}[{index}]"))
        return copied
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        if not math.isfinite(value):
            raise ValueError(f"{name} enthält eine nicht endliche Zahl.")
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise ValueError(f"{name} enthält keinen unterstützten JSON-Wert.")


def _validated_result(value):
    result = _json_value(value, "Optimierungsergebnis")
    if not isinstance(result, dict):
        raise ValueError("Ein vorhandenes Optimierungsergebnis ist erforderlich.")
    expected_names = set()
    for field in fields(HeuristicWeights):
        expected_names.add(field.name)
    # Also support a real HeuristicWeights instance or its complete dictionary.
    if set(result) == expected_names:
        result = {"best_weights": result}
    weights = result.get("best_weights")
    if not isinstance(weights, dict) or set(weights) != expected_names:
        raise ValueError("Der vollständige optimierte Gewichtssatz fehlt oder hat unbekannte Felder.")
    for weight in weights.values():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError("Optimierte Gewichte müssen endliche Zahlen sein.")
        if not math.isfinite(weight):
            raise ValueError("Optimierte Gewichte müssen endliche Zahlen sein.")
    # Use exactly the validation used when these weights are loaded later.
    HeuristicWeights(**weights)
    return result


def _existing(state):
    if not isinstance(state, Mapping):
        raise ValueError("Der Optimierungszustand muss ein Dictionary sein.")
    if "running" in state and not isinstance(state["running"], bool):
        raise ValueError("running muss True oder False sein.")
    report = state.get("run_report")
    if report is not None:
        report = _json_value(report, "Laufbericht")
        if not isinstance(report, dict):
            raise ValueError("Der vorhandene Laufbericht muss ein Dictionary sein.")
    current = None
    if state.get("result") is not None:
        current = _validated_result(state["result"])
    reported = None
    if report is not None:
        results = report.get("results")
        if isinstance(results, dict) and results.get("optimization_result") is not None:
            reported = _validated_result(results["optimization_result"])
    if current is None and reported is None:
        raise ValueError("Es gibt noch keinen optimierten Gewichtssatz zum Speichern.")
    if current is not None and reported is not None:
        for key in current.keys() & reported.keys():
            if current[key] != reported[key]:
                raise ValueError("Optimierungsergebnis und gespeicherter Laufbericht stimmen nicht überein.")
    if reported is not None:
        result = reported
    else:
        result = current

    def available(key, report_value=None):
        value = None
        if state.get(key) is not None:
            value = _json_value(state[key], key)
        if report_value is not None:
            if value not in (None, {}, []) and value != report_value:
                raise ValueError(f"{key} stimmt nicht mit dem vorhandenen Laufbericht überein.")
            return report_value
        return value

    report_configuration = None
    report_results = {}
    if report:
        report_configuration = report.get("configuration")
        report_results = report.get("results", {})
    configuration = available("configuration", report_configuration)
    report_references = None
    if isinstance(report_results, dict):
        report_references = report_results.get("baseline_reference_values")
    references = available("baseline_reference_values", report_references)
    if configuration is not None and not isinstance(configuration, dict):
        raise ValueError("Die vorhandene Konfiguration muss ein Dictionary sein.")
    if references is not None and not isinstance(references, dict):
        raise ValueError("Die vorhandenen Referenzwerte müssen ein Dictionary sein.")

    complete_report = False
    if report is not None and configuration and reported is not None:
        simulation_count = report.get("simulation_count")
        elapsed_seconds = report.get("elapsed_seconds")
        valid_count = type(simulation_count) is int and simulation_count >= 0
        valid_elapsed = (isinstance(elapsed_seconds, (int, float))
                         and not isinstance(elapsed_seconds, bool)
                         and elapsed_seconds >= 0)
        complete_report = (report.get("execution_mode") in ("sequential", "parallel")
                           and valid_count and valid_elapsed)
    if state.get("running") is True:
        status = "in_progress"
    elif state.get("error") or (report and report.get("status") == "failed"):
        status = "failed"
    elif report and report.get("status") == "in_progress":
        status = "in_progress"
    else:
        if complete_report:
            status = "finished"
        else:
            status = "partial"
    source = "available_optimization_result"
    if reported is not None:
        source = "run_report"
    provenance = {"status": status, "source": source}
    if configuration is not None:
        # Includes only recorded model identity, search/test seeds, global weights, etc.
        provenance["configuration"] = configuration
    if references is not None:
        provenance["baseline_reference_values"] = references
    for key in ("execution_mode", "started_at_utc", "elapsed_seconds", "error"):
        report_value = None
        if report:
            report_value = report.get(key)
        value = available(key, report_value)
        if value is not None:
            provenance[key] = value
    return result, report, provenance


def weights_export(state: Mapping) -> dict:
    """Export existing local weights and their recorded origin, for --optimized-weights."""
    result, _, provenance = _existing(state)
    return {"format_version": 1, "artifact_type": "heuristic_weights",
            "best_weights": result["best_weights"], "provenance": provenance}


def build_optimization_export(state: Mapping) -> dict:
    """Export recorded results and provenance without rerunning or inventing missing data."""
    result, report, provenance = _existing(state)
    payload = {"format_version": 1, "artifact_type": "heuristic_optimization",
               "optimization_result": result, "provenance": provenance}
    if report is not None:
        payload["run_report"] = report
    else:
        for key in ("baseline_metrics", "candidate_evaluations", "benchmark_metrics",
                    "benchmark", "costs", "metrics", "phase_seconds"):
            if state.get(key) is not None:
                payload[key] = _json_value(state[key], key)
    return payload
