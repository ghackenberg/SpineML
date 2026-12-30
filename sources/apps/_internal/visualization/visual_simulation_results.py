"""Gespeicherte Einzelläufe lesen und ihre Abschlusskennzahlen anzeigen."""

from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path

from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import (
    GlobalSimulationEvaluation, GlobalSimulationMetrics, GlobalSimulationWeights,
)
from SpineML.SimulationExecution.FactoryIdentity import model_file_matches


_TIMES = ("makespan", "total_tardiness", "total_transport_time", "tool_change_time")
_COUNTS = ("total_jobs", "completed_jobs", "unfinished_jobs", "rework_job_count",
           "scrap_job_count", "downgraded_job_count")
_WEIGHTS = tuple(field.name for field in fields(GlobalSimulationWeights))


def _read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Die Ergebnisdatei muss ein Dictionary enthalten.")
    return value


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return value if math.isfinite(value) and value >= 0 else None
    except OverflowError:
        return None


def _count(value):
    return value if type(value) is int and _number(value) is not None else None


def _rate(metrics, name):
    count, total = _count(metrics.get(name)), _count(metrics.get("total_jobs"))
    if count is None or total is None or count > total:
        return None
    if total == 0:
        return 0.0 if count == 0 else None
    return 100.0 * count / total


def _context(plan):
    """Nur den mit diesem Lauf gespeicherten Kostenmaßstab verwenden."""
    context = plan.get("evaluation_context")
    if not isinstance(context, dict):
        return None
    weights = context.get("global_weights")
    references = context.get("baseline_reference_values")
    if not isinstance(weights, dict) or not isinstance(references, dict):
        return None
    if any(_number(weights.get(name)) is None for name in _WEIGHTS):
        return None
    if any(_number(references.get(name)) is None or references[name] <= 0 for name in _TIMES):
        return None
    # Nur die tatsächlich bewerteten Größen bestimmen die Kostengrundlage.
    return {"global_weights": {name: float(weights[name]) for name in _WEIGHTS},
            "baseline_reference_values": {name: float(references[name]) for name in _TIMES}}


def evaluation_context_id(context):
    """Gleiche Gewichte und Referenzen bekommen dieselbe kurze Kennung."""
    if context is None:
        return None
    text = json.dumps(context, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _complete_metrics(metrics):
    # Keine Dataclass-Vorgaben für fehlende Messwerte einsetzen.
    if any(_number(metrics.get(name)) is None for name in _TIMES):
        return False
    if any(_count(metrics.get(name)) is None for name in _COUNTS):
        return False
    total = metrics["total_jobs"]
    if metrics["completed_jobs"] + metrics["unfinished_jobs"] != total:
        return False
    return all(metrics[name] <= total for name in _COUNTS if name != "total_jobs")


def _global_cost(metrics, context):
    if context is None or not _complete_metrics(metrics):
        return None
    recorded = {name: metrics[name] for name in _TIMES + _COUNTS}
    evaluation = GlobalSimulationEvaluation(
        GlobalSimulationWeights(**context["global_weights"]),
        baseline_reference_values=context["baseline_reference_values"],
    )
    value = evaluation.calculate_weighted_sum_of_metrics_relative_to_baseline(
        GlobalSimulationMetrics(**recorded))
    return _number(value)


def visualization_result(job, plan, *, global_weights=None):
    """Eine Ergebniszeile erzeugen, ohne Dateien zu verändern."""
    progress = job.get("progress") or {}
    metrics = progress.get("metrics") or {}
    if not isinstance(metrics, dict):
        metrics = {}
    outcome = progress.get("outcome")
    state = job.get("status")
    confirmed = job.get("cleanup_confirmed") is True
    job_counts_known = all(_count(metrics.get(name)) is not None
                           for name in ("total_jobs", "completed_jobs", "unfinished_jobs"))
    completed = (confirmed and state == "finished" and outcome == "completed"
                 and job_counts_known and metrics["unfinished_jobs"] == 0
                 and metrics["completed_jobs"] == metrics["total_jobs"])
    if completed:
        status = "Abgeschlossen"
    elif state == "failed":
        status = "Fehlgeschlagen"
    elif state in ("cleanup_uncertain", "unverified"):
        status = "Prozessstatus ungeklärt"
    elif state in ("starting", "running", "stopping") or not confirmed:
        status = "Läuft" if state != "stopping" else "Wird gestoppt"
    else:
        status = "Unvollständig"
    context = _context(plan)
    context_id = evaluation_context_id(context)
    expected_weights_match = (global_weights is None or
                              context is not None and context["global_weights"] == global_weights)
    cost = _global_cost(metrics, context) if completed and expected_weights_match else None
    note = ""
    if not completed:
        note = "Kein vollständiger Produktionslauf; keine vergleichbaren globalen Kosten."
    elif context is None:
        note = "Keine gespeicherte Bewertungsgrundlage; globale Kosten bleiben leer."
    elif not expected_weights_match:
        note = "Andere globale Bewertungsgewichte; Kosten sind hier nicht vergleichbar."
    elif cost is None:
        note = "Kostenkennzahlen fehlen oder sind ungültig."
    directory = Path(job["directory"])
    row = {
        "Lauf": directory.name,
        "Steuerung": job.get("label", plan.get("label", "Unbekannt")),
        "Simulations-Seed": _count(job.get("seed", plan.get("seed"))),
        "Status": status,
        "Globale Kosten ↓": cost,
        "Produktionsdauer (h) ↓": _number(metrics.get("makespan")),
        "Gesamtverspätung (h) ↓": _number(metrics.get("total_tardiness")),
        "Transportzeit (h) ↓": _number(metrics.get("total_transport_time")),
        "Werkzeugwechselzeit (h) ↓": _number(metrics.get("tool_change_time")),
        "Fertige Jobs": _count(metrics.get("completed_jobs")),
        "Jobs gesamt": _count(metrics.get("total_jobs")),
        "Offene Jobs": _count(metrics.get("unfinished_jobs")),
        "Intakte Jobs (%) ↑": _rate(metrics, "intact_jobs"),
        "Nacharbeit (%) ↓": _rate(metrics, "rework_job_count"),
        "Herabgestuft (%) ↓": _rate(metrics, "downgraded_job_count"),
        "Ausschuss (%) ↓": _rate(metrics, "scrap_job_count"),
        "Bewertungsgrundlage": context_id,
        "Hinweis": note,
    }
    return {"id": directory.name, "directory": str(directory),
            "model_file": job.get("model_file"), "model_sha256": job.get("model_sha256"),
            "evaluation_context_id": context_id, "evaluation_context": context,
            "cost_comparable": cost is not None, "global_cost": cost,
            "row": row}


def list_visualization_results(model_file, *, project_root=None, global_weights=None):
    """Vorhandene Läufe genau dieser Fabrik lesen, neueste zuerst."""
    from .visual_simulation_jobs import PROJECT_ROOT, read_visualization

    root = Path(project_root or PROJECT_ROOT).resolve()
    factory = Path(model_file).resolve()
    candidates = []
    for path in (root / "rl_runs/visualization").glob("*/execution.json"):
        try:
            job = read_visualization(path.parent, project_root=root)
            if Path(job["model_file"]).resolve() != factory:
                continue
            if not model_file_matches(factory, job.get("model_sha256")):
                continue
            # Erst abgeschlossene/gestoppte Aufrufe gehören in die Ergebnistabelle.
            if job.get("blocks_start"):
                continue
            progress = job.get("progress") or {}
            if job.get("status") == "failed" or progress.get("status") == "failed" or progress.get("outcome") == "failed":
                continue  # Fehlerprotokolle behalten, aber nicht als Produktionsergebnisse anzeigen.
            plan = _read_json(path.with_name("plan.json"))
            result = visualization_result(job, plan, global_weights=global_weights)
            candidates.append((path.stat().st_mtime, path.parent.name, result))
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            continue
    candidates.sort(key=lambda item: item[:2], reverse=True)
    results = [item[2] for item in candidates]
    # Eine einzige Vergleichstabelle darf unterschiedliche Referenzen nicht
    # unbemerkt mischen. Maßstab ist der neueste vollständige gültige Lauf.
    reference = next((item["evaluation_context_id"] for item in results if item["cost_comparable"]), None)
    for result in results:
        result["comparison_context_id"] = reference
        if result["cost_comparable"] and result["evaluation_context_id"] != reference:
            result["row"]["Globale Kosten ↓"] = None
            result["row"]["Hinweis"] = "Andere Zeitreferenzen; Kosten sind mit der aktuellen Tabellengruppe nicht vergleichbar."
            result["cost_comparable"] = False
    return results
