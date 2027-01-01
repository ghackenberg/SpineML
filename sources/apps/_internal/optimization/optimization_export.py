"""Existing heuristic exports and in-process ownership; no simulations or file writes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import json
import math
from numbers import Integral, Real
from pathlib import Path
import threading

from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
from SpineML.SimulationExecution.FactoryIdentity import model_file_matches


_OPTIMIZATION_REGISTRY = {}
_OPTIMIZATION_REGISTRY_LOCK = threading.Lock()
_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_SAVED_METRIC_FIELDS = (
    ("Makespan", "makespan", None),
    ("Total job tardiness", "total_tardiness", None),
    ("Transport time", "total_transport_time", None),
    ("Tool change time", "tool_change_time", None),
    ("Scrap rate (%)", "scrap_rate", "scrap_job_count"),
    ("Rework rate (%)", "rework_rate", "rework_job_count"),
    ("Downgrade rate (%)", "downgrade_rate", "downgraded_job_count"),
)


def assert_heuristic_score_compatibility(payload, *, project_root=None):
    """Blockiert Gewichte mit nachweislich anderen Auswahl-/Bewertungsregeln.

    Das Fehlen einer Prüfsumme ist kein Kompatibilitätsnachweis. Solche
    einfachen Gewichtsdateien bleiben jedoch als bestehende API zulässig.
    Gespeicherte Berichte und Graphen werden durch diese Prüfung nicht gefiltert.
    """
    provenance = payload.get("provenance") if isinstance(payload, Mapping) else None
    configuration = provenance.get("configuration") if isinstance(provenance, Mapping) else None
    hashes = configuration.get("evaluation_source_hashes") if isinstance(configuration, Mapping) else None
    rule_files = (
        "SpineML/Control/HeuristicPolicy/LocalHeuristicActionEvaluator.py",
        "SpineML/Control/HeuristicPolicy/HeuristicActionSelector.py",
    )
    if not isinstance(hashes, Mapping) or not any(name in hashes for name in rule_files):
        return
    from apps._internal.optimization.optimization_resume import _code_hash

    root = Path(project_root or _PROJECT_ROOT).resolve()
    for rule_file in rule_files:
        if rule_file not in hashes:
            continue
        expected = hashes[rule_file]
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError("Die gespeicherte Prüfsumme der Heuristik-Auswahl- oder "
                             "Bewertungsregeln ist ungültig.")
        current = _code_hash((root / "sources" / rule_file).read_text(encoding="utf-8-sig"))
        if current != expected:
            raise ValueError("Die Heuristik-Auswahl- oder Bewertungsregeln wurden geändert. "
                             "Diese Gewichte müssen mit den aktuellen Regeln neu optimiert werden. "
                             "Gespeicherte Berichte und Graphen bleiben erhalten.")


def _saved_number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return value
        except OverflowError:
            pass
    return None


def _saved_nonnegative_number(value):
    value = _saved_number(value)
    return value if value is not None and value >= 0 else None


def _saved_integer(value, minimum=0):
    if type(value) is int and value >= minimum:
        return value
    return None


def _saved_first(sources, key, validator=None):
    for source in sources:
        value = source.get(key)
        if validator is not None:
            value = validator(value)
        if value is not None:
            return value
    return None


def _saved_metric_value(metrics, attribute, count_attribute):
    value = _saved_number(metrics.get(attribute))
    if count_attribute is None:
        return value
    if value is None:
        # Rates are properties, not dataclass fields, in current saved reports.
        # Require both recorded counts; constructing the dataclass would silently
        # supply zero defaults for fields absent from an older report.
        count = _saved_number(metrics.get(count_attribute))
        total = _saved_number(metrics.get("total_jobs"))
        if count is None or total is None or count < 0 or total < 0:
            return None
        value = count / total if total else 0.0
    return _saved_number(value)


def _saved_metric_row(evaluation, candidate):
    # Failed/time-limited candidates do not describe completed production runs.
    # Preserve their actual seed metrics in the payload, not a misleading mean.
    if evaluation.get("valid", True) is not True:
        return None
    seeds = evaluation.get("metrics_by_seed")
    if not isinstance(seeds, list) or not seeds or not all(isinstance(seed, dict) for seed in seeds):
        return None
    row = {"Candidate": candidate}
    for label, attribute, count_attribute in _SAVED_METRIC_FIELDS:
        values = [_saved_metric_value(seed, attribute, count_attribute) for seed in seeds]
        # A partial seed mean is not the mean displayed by a live optimization.
        value = sum(values) / len(values) if all(value is not None for value in values) else None
        if value is not None and count_attribute is not None:
            value *= 100.0
        row[label] = _saved_number(value)
    if all(row[label] is None for label, _, _ in _SAVED_METRIC_FIELDS):
        return None
    return row


def _saved_ordered_evaluations(records):
    """Recover live callback order, never turn a missing predecessor into candidate 1."""
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ValueError("Der gespeicherte Kandidatenverlauf enthält keine gültige Auswertungsliste.")
    if not records:
        return []
    indexed = any("candidate" in item or "iteration" in item for item in records)
    if not indexed:
        ordered = list(enumerate(records, 1))
    else:
        indexed_records = []
        for item in records:
            iteration = _saved_integer(item.get("iteration", 1), 1)
            candidate = _saved_integer(item.get("candidate"), 1)
            if iteration is None or candidate is None:
                raise ValueError("Im gespeicherten Verlauf fehlen Kandidatennummern.")
            indexed_records.append((iteration, candidate, item))
        indexed_records.sort(key=lambda item: item[:2])
        previous_iteration = 0
        previous_candidate = 0
        offset = 0
        ordered = []
        for iteration, candidate, item in indexed_records:
            if iteration != previous_iteration:
                if iteration != previous_iteration + 1:
                    raise ValueError("Im gespeicherten Verlauf fehlen Suchrunden.")
                offset += previous_candidate
                previous_iteration = iteration
                previous_candidate = 0
            if candidate <= previous_candidate:
                raise ValueError("Im gespeicherten Verlauf kommen Kandidaten doppelt vor.")
            ordered.append((offset + candidate, item))
            previous_candidate = candidate
    evaluations = []
    for candidate, item in ordered:
        evaluation = item.get("evaluation", item)
        if not isinstance(evaluation, dict):
            raise ValueError("Der gespeicherte Kandidatenverlauf enthält eine ungültige Auswertung.")
        evaluations.append((candidate, evaluation))
    return evaluations


def _saved_direct_costs(value):
    if not isinstance(value, list) or not value:
        return []
    if not all(item is None or _saved_number(item) is not None for item in value):
        raise ValueError("Der gespeicherte Kostenverlauf enthält ungültige Werte.")
    return list(value)


def _saved_direct_metrics(value):
    if not isinstance(value, list) or not value:
        return []
    rows = []
    candidates = set()
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("Der gespeicherte Kennzahlenverlauf enthält eine ungültige Zeile.")
        candidate = _saved_integer(item.get("Candidate"), 1)
        if candidate is None or candidate in candidates:
            raise ValueError("Im gespeicherten Kennzahlenverlauf fehlen Kandidatennummern oder kommen doppelt vor.")
        candidates.add(candidate)
        row = {"Candidate": candidate}
        for label, _, _ in _SAVED_METRIC_FIELDS:
            row[label] = _saved_number(item.get(label))
        if any(row[label] is not None for label, _, _ in _SAVED_METRIC_FIELDS):
            rows.append(row)
    rows.sort(key=lambda row: row["Candidate"])
    return rows


def _saved_history(payload, results):
    costs, metrics, warnings = [], [], []
    recorded_history = False
    valid_candidates = set()
    for source in (results, payload):
        records = source.get("candidate_evaluations")
        if records is None or records == []:
            continue
        try:
            evaluations = _saved_ordered_evaluations(records)
            recorded_history = True
            valid_candidates = {candidate for candidate, item in evaluations if item.get("valid", True) is True}
            values = {candidate: (_saved_number(item.get("mean_global_cost"))
                                  if item.get("valid", True) is True else None)
                      for candidate, item in evaluations}
            if values:
                costs = [values.get(candidate) for candidate in range(1, max(values) + 1)]
            if any(item.get("valid", True) is not True for _, item in evaluations):
                warnings.append("Ungültige Kandidaten haben keine Produktionsmittelwerte; ihre tatsächlichen Seed-Kennzahlen bleiben im Bericht erhalten.")
            if any(value is None for value in values.values()):
                warnings.append("Gespeicherte Kandidatenkosten fehlen teilweise; Lücken werden nicht durch Nullwerte ersetzt.")
            for candidate, evaluation in evaluations:
                row = _saved_metric_row(evaluation, candidate)
                if row is not None:
                    metrics.append(row)
            break
        except ValueError as error:
            warnings.append(str(error))
    # Older exports stored the already-assembled live graph data at top level.
    for key, reader in (("costs", _saved_direct_costs), ("metrics", _saved_direct_metrics)):
        if recorded_history and (key == "costs" or not valid_candidates):
            continue
        if (costs if key == "costs" else metrics):
            continue
        for source in (results, payload):
            try:
                values = reader(source.get(key))
                if key == "metrics" and recorded_history:
                    values = [row for row in values if row["Candidate"] in valid_candidates]
                if values:
                    if key == "costs":
                        costs = values
                    else:
                        metrics = values
                    break
            except ValueError as error:
                warnings.append(str(error))
    if any(row[label] is None for row in metrics for label, _, _ in _SAVED_METRIC_FIELDS):
        warnings.append("Gespeicherte Kennzahlen fehlen teilweise; Lücken werden nicht durch Nullwerte ersetzt.")
    return costs, metrics, " ".join(dict.fromkeys(warnings)) or None


def _latest_search_continuations(found, root):
    """Show one current row per continued search without changing saved files."""
    reports = {item[2]["report_file"]: item[2] for item in found}
    predecessors = {}
    for _, _, row in found:
        report = row["payload"].get("run_report", {})
        source = report.get("continued_from")
        # Additional rounds without an exact checkpoint restart the search.
        if report.get("continuation_mode") == "new_rounds" or not isinstance(source, str) or not source:
            continue
        try:
            source_path = Path(source)
            if not source_path.is_absolute():
                source_path = root / source_path
            source = str(source_path.resolve())
        except (OSError, ValueError):
            continue
        previous = reports.get(source)
        if previous is None or source == row["report_file"]:
            continue
        # Only join explicitly linked reports under the same evaluation rules.
        weights = row["configuration"].get("global_weights")
        if not isinstance(weights, dict) or weights != previous["configuration"].get("global_weights"):
            continue
        if not row["seeds"] or row["seeds"] != previous["seeds"]:
            continue
        references = row["baseline_reference_values"]
        previous_references = previous["baseline_reference_values"]
        if references and previous_references and references != previous_references:
            continue
        predecessors[row["report_file"]] = source

    latest = []
    shown = set()
    # found is ordered newest first, so the first row represents its chain.
    for _, _, row in found:
        current = row["report_file"]
        visited = set()
        while current in predecessors and current not in visited:
            visited.add(current)
            current = predecessors[current]
        # Do not hide any report belonging to a malformed continuation cycle.
        identity = row["report_file"] if current in visited else current
        if identity not in shown:
            latest.append(row)
            shown.add(identity)
    return latest


def list_optimization_results(model_file, *, project_root=None, global_weights=None) -> list[dict]:
    """Read saved search histories for exactly this factory and optional evaluation.

    Only ``rl_runs/optimization/*/optimization_report.json`` is inspected. No
    factory is imported, simulation started, or artifact changed. ``costs`` and
    ``metrics`` have the same shape and candidate order as the live web graphs;
    unavailable values stay absent/None, never synthetic zero measurements.
    Older folders from an exact continuation appear as one logical search.
    """
    root = Path(project_root or _PROJECT_ROOT).resolve()
    factory = Path(model_file)
    if not factory.is_absolute():
        factory = root / factory
    factory = factory.resolve()
    expected_weights = _json_value(global_weights) if global_weights is not None else None
    found = []
    for path in (root / "rl_runs/optimization").glob("*/optimization_report.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(payload, dict):
                continue
            # Reject non-finite numbers anywhere in an otherwise valid JSON file.
            payload = _json_value(payload, "Gespeicherter Laufbericht")
            report = payload.get("run_report", {})
            provenance = payload.get("provenance", {})
            if not isinstance(report, dict) or not isinstance(provenance, dict):
                continue
            results = report.get("results", {})
            if not isinstance(results, dict):
                continue
            configurations = [source["configuration"] for source in (report, provenance, payload)
                              if isinstance(source.get("configuration"), dict)]
            if not configurations:
                continue
            configuration = configurations[0]
            if not model_file_matches(factory, configuration.get("model_sha256")):
                continue
            if any("model_sha256" in item and not model_file_matches(factory, item["model_sha256"])
                   for item in configurations[1:]):
                continue
            if expected_weights is not None and any(item.get("global_weights") != expected_weights
                                                    for item in configurations):
                continue
            result = _saved_first((results, payload), "optimization_result")
            if result is not None and not isinstance(result, dict):
                continue
            result = result or {}
            if result.get("valid", True) is not True or (isinstance(result.get("best_evaluation"), dict)
                    and result["best_evaluation"].get("valid", True) is not True):
                result = {}
            costs, metrics, history_warning = _saved_history(payload, results)
            sources = (report, provenance, payload)
            status = _saved_first((provenance, report, payload), "status")
            if not isinstance(status, str) or not status:
                status = "unknown"
            references = _saved_first((results, provenance, payload), "baseline_reference_values")
            if not isinstance(references, dict):
                references = None
            seeds = configuration.get("seeds")
            if not isinstance(seeds, list):
                seeds = None
            workers = _saved_first(sources + (configuration,), "max_workers",
                                   lambda value: _saved_integer(value, 1))
            if workers is None:
                workers = _saved_first(sources + (configuration,), "workers",
                                       lambda value: _saved_integer(value, 1))
            row = {
                "id": path.parent.name,
                "directory": str(path.parent.resolve()),
                "report_file": str(path.resolve()),
                "status": status,
                "configuration": configuration,
                "best_mean_global_cost": _saved_number(result.get("best_mean_global_cost")),
                "iterations": _saved_integer(configuration.get("iterations"), 1),
                "seeds": seeds,
                "workers": workers,
                "elapsed_seconds": _saved_first(sources, "elapsed_seconds", _saved_nonnegative_number),
                "simulation_count": _saved_first(sources, "simulation_count", _saved_integer),
                "started_at_utc": _saved_first(sources, "started_at_utc"),
                "costs": costs,
                "metrics": metrics,
                "baseline_reference_values": references,
                "history_available": bool(costs or metrics),
                "history_warning": history_warning,
                "result": result or None,
                "payload": payload,
            }
            found.append((path.stat().st_mtime, path.parent.name, row))
        except (OSError, UnicodeError, ValueError, TypeError, RecursionError):
            # A corrupt/unreadable file must not hide another usable saved run.
            continue
    found.sort(key=lambda item: item[:2], reverse=True)
    return _latest_search_continuations(found, root)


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
                 "directory": state.get("artifact_directory"),
                 "blocks_start": True, "phase": state.get("phase"),
                 "stop_requested": bool(state.get("stop_requested")),
                 "cleanup_uncertain": bool(state.get("cleanup_uncertain")),
                 "stop_supported": "runner" in state,
                 "can_stop": "runner" in state and not state.get("stop_requested") and not state.get("cleanup_uncertain")}]


def request_optimization_stop(project_root):
    """Fordert nur den eigenen aktiven Prozesspool zum Stoppen auf."""
    root = Path(project_root).resolve()
    with _OPTIMIZATION_REGISTRY_LOCK:
        entry = _OPTIMIZATION_REGISTRY.get(root)
        if entry is None or not entry["state"].get("running"):
            raise RuntimeError("Es läuft keine heuristische Optimierung.")
        state = entry["state"]
        if state.get("cleanup_uncertain"):
            raise RuntimeError("Der Prozessstatus ist ungeklärt; es wird kein fremder Prozess beendet.")
        if "runner" not in state:
            raise RuntimeError("Dieser Lauf wurde vor dem Update gestartet. Die neue Stoppfunktion ist erst nach einem Neustart der Weboberfläche verfügbar.")
        state["stop_requested"] = True
        # Erst das Flag setzen: Ein gleichzeitig startender Worker sieht es,
        # oder sein inzwischen veröffentlichter Runner wird hier gestoppt.
        runner = state.get("runner")
        request_stop = getattr(runner, "request_stop", None) if runner is not None else None
        if runner is not None and not callable(request_stop):
            state["stop_requested"] = False
            raise RuntimeError("Der laufende Prozesspool unterstützt noch keinen Stopp.")
        state["phase"] = "Optimierung stoppen und gesicherte Ergebnisse behalten …"
    if runner is not None:
        request_stop()
    return {"stop_requested": True, "model_file": entry["model_file"]}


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
    if result.get("valid", True) is not True or (isinstance(result.get("best_evaluation"), dict)
            and result["best_evaluation"].get("valid", True) is not True):
        raise ValueError("Ein ungültiger Kandidat kann nicht als optimierter Gewichtssatz gespeichert werden.")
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


def _existing(state, *, allow_missing_result=False):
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
    if current is None and reported is None and not allow_missing_result:
        raise ValueError("Es gibt noch keinen optimierten Gewichtssatz zum Speichern.")
    if current is None and reported is None and report is None and not state.get("candidate_evaluations"):
        raise ValueError("Es gibt noch keinen gespeicherten Suchverlauf zum Exportieren.")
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
    if report is not None and configuration:
        simulation_count = report.get("simulation_count")
        elapsed_seconds = report.get("elapsed_seconds")
        valid_count = type(simulation_count) is int and simulation_count >= 0
        valid_elapsed = (isinstance(elapsed_seconds, (int, float))
                         and not isinstance(elapsed_seconds, bool)
                         and elapsed_seconds >= 0)
        complete_report = (report.get("execution_mode") in ("sequential", "parallel")
                           and valid_count and valid_elapsed)
    recorded_status = report.get("status") if report else None
    if state.get("cleanup_uncertain") or recorded_status == "cleanup_uncertain":
        status = "cleanup_uncertain"
    elif state.get("running") is True:
        status = "stopping" if state.get("stop_requested") or recorded_status == "stopping" else "in_progress"
    elif state.get("error") or recorded_status == "failed":
        status = "failed"
    elif recorded_status in ("finished", "in_progress", "paused", "stopping", "partial", "interrupted"):
        # Complete telemetry also exists for paused/partial runs; it is not
        # evidence that the saved search actually reached its terminal state.
        status = recorded_status
    else:
        if complete_report:
            status = "finished"
        else:
            status = "partial"
    source = "available_optimization_result"
    if report is not None:
        source = "run_report"
    elif result is None:
        source = "recorded_candidate_evaluations"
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
    result, report, provenance = _existing(state, allow_missing_result=True)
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
