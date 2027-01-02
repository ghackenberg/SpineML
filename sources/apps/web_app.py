"""Gemeinsame Weboberfläche für Optimierung, Gewichte und Steuerungsvergleich."""

from __future__ import annotations

import os
import hashlib
import json
import math
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

SOURCES_DIRECTORY = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(SOURCES_DIRECTORY)]:
    sys.path.insert(0, str(SOURCES_DIRECTORY))

# Spawn lädt dieses Hauptmodul erneut, benötigt dort aber keine Weboberfläche.
if __name__ != "__mp_main__":
    import altair as alt
    import pandas as pd
    import streamlit as st


from apps._internal.worker_limits import process_pool_worker_limit


EXAMPLE_FILE = "example_0.py"
MAX_WORKERS = process_pool_worker_limit()
SEEDS = [1, 2]
# Nur für den abschließenden Vergleich, nicht für die Gewichtssuche.
TEST_SEEDS = [101, 102, 103, 104, 105]
ITERATIONS = 50
INITIAL_WEIGHT_STEP = 0.10
RESTART_AFTER_NO_IMPROVEMENT = 20
MAX_RESTARTS = 3
MAX_SIMULATION_TIME = 10000.0
SEARCH_SEED = 0

# Diese Kennzahlen gehen in die globale Bewertung ein.
SCORED_METRICS = (
    "Makespan",
    "Total job tardiness",
    "Transport time",
    "Tool change time",
    "Rework rate (%)",
    "Scrap rate (%)",
    "Downgrade rate (%)",
)

JOB_RATE_METRICS = (
    "Rework rate (%)",
    "Scrap rate (%)",
    "Downgrade rate (%)",
)


def default_optimization_settings():
    """Vorgaben für eine neue Gewichtssuche; keine Simulation wird gestartet."""
    return {
        "max_workers": min(4, MAX_WORKERS),
        "seeds": list(SEEDS),
        "iterations": ITERATIONS,
        "initial_weight_step": INITIAL_WEIGHT_STEP,
        "restart_after_no_improvement": RESTART_AFTER_NO_IMPROVEMENT,
        "max_restarts": MAX_RESTARTS,
        "max_simulation_time": MAX_SIMULATION_TIME,
        "search_seed": SEARCH_SEED,
    }


def validate_optimization_settings(settings=None, *, max_workers=None):
    """Prüft und kopiert die Einstellungen vor dem Start des Hintergrundthreads."""
    values = default_optimization_settings()
    if settings is not None:
        if not isinstance(settings, dict):
            raise ValueError("Die Sucheinstellungen müssen ein Dictionary sein.")
        unknown = set(settings) - set(values)
        if unknown:
            raise ValueError("Unbekannte Sucheinstellung: " + ", ".join(sorted(unknown)))
        values.update(settings)
    if max_workers is not None:
        values["max_workers"] = max_workers
    for name in ("max_workers", "iterations", "restart_after_no_improvement"):
        if type(values[name]) is not int or values[name] < 1:
            raise ValueError(f"{name} muss eine positive ganze Zahl sein.")
    if values["max_workers"] > MAX_WORKERS:
        raise ValueError(f"Workerzahl muss zwischen 1 und {MAX_WORKERS} liegen.")
    if type(values["max_restarts"]) is not int or values["max_restarts"] < 0:
        raise ValueError("Die Anzahl der Neustarts muss eine ganze Zahl ab 0 sein.")
    step = values["initial_weight_step"]
    if (isinstance(step, bool) or not isinstance(step, (int, float))
            or not math.isfinite(step) or not 0.000001 <= step <= 1):
        raise ValueError("Die Anfangsstreuung muss zwischen 0.000001 und 1 liegen.")
    values["initial_weight_step"] = float(step)
    limit = values["max_simulation_time"]
    if (isinstance(limit, bool) or not isinstance(limit, (int, float))
            or not math.isfinite(limit) or limit <= 0):
        raise ValueError("Die Simulationszeitgrenze muss positiv und endlich sein.")
    values["max_simulation_time"] = float(limit)
    seed_values = values["seeds"]
    if not isinstance(seed_values, (list, tuple)) or not seed_values:
        raise ValueError("Mindestens ein Simulations-Seed ist erforderlich.")
    for seed in seed_values:
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Simulations-Seeds müssen ganze Zahlen zwischen 0 und 2**32-1 sein.")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("Simulations-Seeds dürfen nicht doppelt vorkommen.")
    values["seeds"] = list(seed_values)
    if type(values["search_seed"]) is not int or not 0 <= values["search_seed"] < 2**32:
        raise ValueError("Der Such-Seed muss eine ganze Zahl zwischen 0 und 2**32-1 sein.")
    return values


# Definiert die unveränderten globalen Produktionsziele für den Elternprozess.
def _global_evaluation() -> GlobalSimulationEvaluation:
    return GlobalSimulationEvaluation(
        GlobalSimulationWeights(
            # Weight für die gesamte Durchlaufzeit bis zum letzten Abschluss.
            makespan=5.0,
            # Weight für die aufsummierten positiven Verspätungen einzelner Jobs.
            total_tardiness=4.0,
            # Weight für die gesamte Transportzeit aller Roboter.
            total_transport_time=1.0,
            # Weight für Werkzeugwechsel sowie Montage- und Demontagezeiten.
            tool_change_time=1.0,
            # Strafe für den Anteil der Jobs, die nachgearbeitet wurden.
            rework_job_penalty=3.0,
            # Strafe für den Anteil der Jobs, die als Scrap endeten.
            scrap_job_penalty=4.0,
            # Penalize the share of downgraded jobs.
            downgrade_job_penalty=3.0,
        )
    )


# Erstellt den Optimierer, ohne die Modelldefinition im Elternprozess zu laden.
def create_optimizer(model_file: str, max_workers=None):
    """Erstellt die Gewichtssuche mit einem verwalteten Simulationspool."""
    worker_count = MAX_WORKERS if max_workers is None else max_workers
    if type(worker_count) is not int or not 1 <= worker_count <= MAX_WORKERS:
        raise ValueError(f"Workerzahl muss zwischen 1 und {MAX_WORKERS} liegen.")
    model_path = _resolve_model_path(model_file)
    runner = ParallelSimulationRunner(model_path, max_workers=worker_count)
    return LocalHeuristicWeightOptimizer(
        simulation_runner=runner,
        global_evaluation=_global_evaluation(),
    )


def _optimization_configuration(model_file, timing_context="streamlit", *, settings=None):
    """Hält Fabrik, Quellstand und Einstellungen für den Ergebnisexport fest."""
    from apps._internal.optimization.optimization_resume import simulation_evaluation_hashes

    model_path = _resolve_model_path(model_file)
    settings = validate_optimization_settings(settings)
    source_hash = hashlib.sha256()
    simulation_hash = hashlib.sha256()
    source_files = [Path(__file__).resolve()]
    for source_file in sorted((SOURCES_DIRECTORY / "SpineML").rglob("*.py")):
        source_files.append(source_file)
    for source_file in source_files:
        block = (str(source_file.relative_to(SOURCES_DIRECTORY)).encode("utf-8")
                 + b"\0" + source_file.read_bytes() + b"\0")
        source_hash.update(block)
        if source_file != Path(__file__).resolve():
            simulation_hash.update(block)
    return {
        "model_file": model_path.name,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "source_sha256": source_hash.hexdigest(),
        "simulation_source_sha256": simulation_hash.hexdigest(),
        "evaluation_source_version": 1,
        "evaluation_source_hashes": simulation_evaluation_hashes(SOURCES_DIRECTORY.parent),
        "python_version": sys.version,
        "salabim_version": version("salabim"),
        "platform": sys.platform,
        "processor": os.environ.get("PROCESSOR_IDENTIFIER"),
        "logical_processors": os.cpu_count(),
        "timing_context": timing_context,
        "algorithm": "one_plus_one_es",
        **settings,
        "test_seeds": list(TEST_SEEDS),
        "initial_weights": asdict(HeuristicWeights()),
        "global_weights": asdict(_global_evaluation().weights),
    }


# Berechnet den Mittelwert einer Kennzahl über alle Seeds.
def _mean_metric(metrics_by_seed, attribute_name: str) -> float:
    total_value = 0.0
    for metrics in metrics_by_seed:
        total_value += float(getattr(metrics, attribute_name))
    return total_value / len(metrics_by_seed)


# Zeichnet die mittleren globalen Kosten je Kandidat.
def global_costs_per_candidate(costs, container=None, *, key=None):
    if not costs:
        return
    data = pd.DataFrame(
        {
            "Candidate": range(1, len(costs) + 1),
            "Mean global cost": costs,
        }
    )
    best_costs = []
    best = None
    for cost in costs:
        if cost is not None and (best is None or cost < best):
            best = cost
        best_costs.append(best)
    data["Best so far"] = best_costs
    data = data.melt(id_vars=["Candidate"], var_name="Curve", value_name="Cost")
    chart = (
        alt.Chart(alt.NamedData(name="optimization_costs"))
        .mark_line(point=True)
        .encode(
            x=alt.X("Candidate:Q", title="Bewerteter Gewichtssatz"),
            y=alt.Y(
                "Cost:Q",
                title="Mittlere globale Kosten",
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color("Curve:N", title="Verlauf",
                            scale=alt.Scale(domain=["Mean global cost", "Best so far"],
                                            range=["#f28e2b", "#249b68"])),
            tooltip=["Candidate:Q", "Curve:N", "Cost:Q"],
        )
        .interactive(name="optimization_cost_zoom")
        .properties(datasets={"optimization_costs": _chart_records(data)})
    )
    if container is None:
        target = st
    else:
        target = container
    target.altair_chart(chart, width="stretch", key=key)


def _chart_records(frame):
    """Keep dataset names/spec stable and transport undefined values as null, not zero."""
    values = frame.astype(object)
    known_values = frame.notna()
    values = values.where(known_values, None)
    return values.to_dict("records")


# Zeichnet die mittleren Kennzahlen je Kandidat.
def mean_metrics_per_candidate(metrics, container=None, *, key=None):
    if not metrics:
        return
    frame = pd.DataFrame(metrics).reindex(columns=["Candidate", *SCORED_METRICS])
    frame = frame.melt(
        id_vars=["Candidate"],
        value_vars=SCORED_METRICS,
        var_name="Metric",
        value_name="Value",
    )
    frame["Value"] = pd.to_numeric(frame["Value"], errors="coerce").replace(
        [float("inf"), float("-inf")], float("nan"),
    )
    metric_charts = []
    for index, metric_name in enumerate(SCORED_METRICS):
        values = frame.loc[frame["Metric"] == metric_name, "Value"]
        if not values.notna().any():
            continue
        metric_charts.append(
            alt.Chart(alt.NamedData(name="optimization_metrics"))
            .transform_filter(alt.FieldEqualPredicate(field="Metric", equal=metric_name))
            .mark_line(point=True)
            .encode(
                x=alt.X("Candidate:Q", title="Bewerteter Gewichtssatz"),
                y=alt.Y(
                    "Value:Q",
                    title="Mean across seeds",
                    scale=alt.Scale(zero=False),
                ),
                color=alt.Color("Metric:N", title="Metric",
                                scale=alt.Scale(domain=list(SCORED_METRICS)), legend=None),
                tooltip=["Candidate:Q", "Metric:N", "Value:Q"],
            )
            .properties(height=180, title=metric_name)
            .interactive(name=f"optimization_metrics_zoom_{index}")
        )
    if not metric_charts:
        return
    # Explicit panels do not create an axis-only spare slot for an odd count.
    chart = (
        alt.concat(*metric_charts, columns=2)
        .resolve_scale(y="independent")
        .properties(datasets={"optimization_metrics": _chart_records(frame)})
    )
    if container is None:
        target = st
    else:
        target = container
    target.altair_chart(chart, width="stretch", key=key)


def _candidate_metric_changes(metrics):
    """Trennt relative Zeitänderungen von Quotendifferenzen in Prozentpunkten."""
    metric_columns = ["Candidate"]
    for metric_name in SCORED_METRICS:
        metric_columns.append(metric_name)
    frame = pd.DataFrame(metrics)[metric_columns].copy()
    for metric_name in SCORED_METRICS:
        frame[metric_name] = pd.to_numeric(frame[metric_name], errors="coerce")
    frame = frame.sort_values("Candidate")
    reference_rows = frame.loc[frame["Candidate"] == 1]
    if reference_rows.empty:
        reference = pd.Series(index=metric_columns, dtype=float)
    else:
        reference = reference_rows.iloc[0]
    changes = frame.melt(
        id_vars=["Candidate"],
        value_vars=SCORED_METRICS,
        var_name="Metric",
        value_name="Mean value",
    )
    changes["Reference mean"] = changes["Metric"].map(reference)
    changes["Change"] = changes["Mean value"] - changes["Reference mean"]
    is_rate = changes["Metric"].isin(JOB_RATE_METRICS)
    rate_changes = changes.loc[is_rate].copy()
    time_changes = changes.loc[~is_rate].copy()
    zero_reference = time_changes["Reference mean"] == 0.0
    zero_time_metrics = tuple(time_changes.loc[zero_reference, "Metric"].unique())
    # Gegenüber einer Zeitreferenz null ist keine relative Änderung definiert.
    # Die absoluten Werte bleiben erhalten; keine künstliche Nullkurve zeichnen.
    time_changes.loc[zero_reference, "Change"] = float("nan")
    valid_reference = ~zero_reference
    time_changes.loc[valid_reference, "Change"] = (
        time_changes.loc[valid_reference, "Change"]
        / time_changes.loc[valid_reference, "Reference mean"].abs()
        * 100.0
    )
    return time_changes, rate_changes, zero_time_metrics


# Zeichnet Zeiten in relativen Prozent und Jobquoten getrennt in Prozentpunkten.
def metric_deviation_from_candidate_1(metrics, container=None, *, key=None):
    if not metrics:
        return
    if not any(row.get("Candidate") == 1 for row in metrics):
        target = st if container is None else container
        target.caption("Für die Abweichungskurven fehlen die Kennzahlen von Kandidat 1. Die vorhandenen absoluten Werte bleiben sichtbar.")
        return
    time_changes, rate_changes, zero_time_metrics = _candidate_metric_changes(metrics)
    time_note = "Compared with candidate 1; negative values mean lower times."
    if zero_time_metrics:
        time_note += (
            " No relative curve for zero reference: "
            + ", ".join(zero_time_metrics)
            + ". See the absolute values in Mean metrics per candidate."
        )
    time_chart = (
        alt.Chart(alt.NamedData(name="optimization_time_changes"))
        .mark_line(point=True)
        .encode(
            x=alt.X("Candidate:Q", title="Candidate"),
            y=alt.Y("Change:Q", title="Time change from candidate 1 (%)"),
            color=alt.Color("Metric:N", title="Time metric"),
            tooltip=[
                "Candidate:Q", "Metric:N", "Mean value:Q", "Reference mean:Q",
                alt.Tooltip("Change:Q", title="Change (%)", format=".3f"),
            ],
        )
        .properties(
            height=220,
            title=alt.TitleParams(text="Relative change in time metrics", subtitle=time_note),
        )
        .interactive(name="time_metric_zoom")
    )
    rate_chart = (
        alt.Chart(alt.NamedData(name="optimization_rate_changes"))
        .mark_line(point=True)
        .encode(
            x=alt.X("Candidate:Q", title="Candidate"),
            y=alt.Y("Change:Q", title="Rate change from candidate 1 (percentage points)"),
            color=alt.Color("Metric:N", title="Job rate"),
            tooltip=[
                "Candidate:Q", "Metric:N",
                alt.Tooltip("Mean value:Q", title="Mean rate (%)"),
                alt.Tooltip("Reference mean:Q", title="Reference rate (%)"),
                alt.Tooltip("Change:Q", title="Change (percentage points)", format=".3f"),
            ],
        )
        .properties(
            height=220,
            title=alt.TitleParams(
                text="Change in job rates",
                subtitle="Difference in percentage points: 0% to 5% is +5 percentage points.",
            ),
        )
        .interactive(name="job_rate_zoom")
    )
    chart = (alt.vconcat(time_chart, rate_chart, spacing=30)
             .resolve_scale(color="independent")
             .properties(datasets={
                 "optimization_time_changes": _chart_records(time_changes),
                 "optimization_rate_changes": _chart_records(rate_changes),
             }))
    if container is None:
        target = st
    else:
        target = container
    target.altair_chart(chart, width="stretch", key=key)


# Führt die Referenzläufe mit der Standardheuristik aus und berechnet die Zeitreferenzen.
def _collect_baseline_metrics(state, optimizer, *, seeds=None):
    if seeds is None:
        seeds = default_optimization_settings()["seeds"]
    seed_values = tuple(seeds)
    if not seed_values:
        raise ValueError("Mindestens ein Seed ist erforderlich.")

    saved = state.setdefault("baseline_seed_metrics", {})
    state["phase"] = f"Referenzläufe: {len(saved)}/{len(seed_values)} abgeschlossen"
    factory = HeuristicPolicyFactory(HeuristicWeights())
    requests = []
    remaining = [seed for seed in seed_values if str(seed) not in saved]
    for seed in remaining:
        requests.append(SimulationRunRequest(factory, seed,
                        max_simulation_time=state["settings"]["max_simulation_time"]))

    def on_completed(index, result):
        # Nur Statusdaten ändern; dieser Callback läuft im Elternprozess.
        if result.metrics.unfinished_jobs > 0:
            raise RuntimeError("Ein Referenzlauf hat die Simulationszeitgrenze ohne vollständigen Abschluss erreicht. "
                               "Eine größere Grenze oder eine andere Fabrikkonfiguration ist erforderlich.")
        saved[str(remaining[index])] = asdict(result.metrics)
        state["phase"] = f"Referenzläufe: {len(saved)}/{len(seed_values)} abgeschlossen"
        _save_optimization_progress(state)

    results = tuple(optimizer.simulation_runner.run_many(requests, on_completed=on_completed)) if requests else ()
    if len(results) != len(remaining):
        raise ValueError("Der Runner muss genau ein Ergebnis je Seed liefern.")
    for index, result in enumerate(results):
        if str(remaining[index]) not in saved:
            on_completed(index, result)
    state["phase"] = f"Referenzläufe: {len(seed_values)}/{len(seed_values)} abgeschlossen"

    baseline_metrics = []
    baseline_rows = []
    for seed in seed_values:
        baseline_rows.append(saved[str(seed)])
        baseline_metrics.append(GlobalSimulationMetrics(**saved[str(seed)]))
    state["baseline_metrics"] = baseline_rows
    state["baseline_reference_values"] = (
        optimizer.global_evaluation.calculate_baseline_reference_values(baseline_metrics)
    )


def _saved_search_runs(search_state):
    if not search_state:
        return 0
    count = sum(len(item["evaluation"]["metrics_by_seed"]) for item in search_state["history"])
    # Der offene ES-Kandidat steht noch nicht im Verlauf. Auch direkt nach
    # seinem letzten Seed-Callback gehören alle Ergebnisse zum Zwischenstand.
    for row in search_state["seed_metrics"]:
        count += sum(value is not None for value in row)
    return count


def _optimization_elapsed(state):
    """Zählt nur Rechenzeit der Versuche, nicht die Pause zwischen ihnen."""
    return state.get("elapsed_before_attempt", 0.0) + time.perf_counter() - state["started_at"]


def _save_optimization_progress(state):
    """Sichert die Suche atomar; fertige Ergebnisse werden nicht erneut simuliert."""
    if not state.get("configuration"):
        return
    from apps._internal.comparison.comparison_jobs import _atomic_json

    directory = Path(state["artifact_directory"]) if state.get("artifact_directory") else None
    elapsed = _optimization_elapsed(state)
    evaluations = [{"iteration": item["iteration"], "candidate": item["candidate"],
                    "evaluation": asdict(item["evaluation"])} for item in state["candidate_evaluations"]]
    # Beim Fortsetzen sind frühere Ergebnisse schon gesichert, auch bevor
    # alle Live-Graphen wiederhergestellt sind. Nie durch leere Listen ersetzen.
    saved = {(item["iteration"], item["candidate"]): item
             for item in (state.get("search_state") or {}).get("history", [])}
    saved.update({(item["iteration"], item["candidate"]): item for item in evaluations})
    evaluations = [saved[key] for key in sorted(saved)]
    result = asdict(state["result"]) if state.get("result") is not None else None
    valid_evaluations = [item["evaluation"] for item in evaluations
                         if item["evaluation"].get("valid", True)
                         and item["evaluation"].get("mean_global_cost") is not None]
    if result is None and valid_evaluations:
        best = min(valid_evaluations, key=lambda item: item["mean_global_cost"])
        result = {"best_weights": best["weights"], "best_mean_global_cost": best["mean_global_cost"],
                  "best_evaluation": best, "evaluations": []}
    if state.get("cleanup_uncertain"):
        status = "cleanup_uncertain"
    elif state.get("stopped"):
        status = "paused"
    elif state.get("error"):
        status = "failed"
    elif state.get("finished"):
        status = "finished"
    elif state["running"]:
        status = "stopping" if state.get("stop_requested") else "in_progress"
    else:
        status = "finished"
    checkpoint = {"format_version": 2, "configuration": state["configuration"], "settings": state["settings"],
                  "baseline_metrics": state["baseline_metrics"],
                  "baseline_seed_metrics": state.get("baseline_seed_metrics", {}),
                  "baseline_reference_values": state["baseline_reference_values"],
                  "search_state": state.get("search_state"), "started_at_utc": state["started_at_utc"],
                  "elapsed_seconds": elapsed, "resume_from": state.get("resume_from")}
    if directory is not None:
        _atomic_json(directory / "optimization_checkpoint.json", checkpoint)
    recorded_runs = _saved_search_runs(state.get("search_state")) if state.get("search_state") else sum(
        len(item["evaluation"]["metrics_by_seed"]) for item in evaluations)
    simulation_count = max(len(state["baseline_metrics"]), len(state.get("baseline_seed_metrics", {}))) + recorded_runs
    report = {"status": status, "execution_mode": "parallel", "max_workers": state["settings"]["max_workers"],
              "started_at_utc": state["started_at_utc"], "elapsed_seconds": elapsed,
              "phase_seconds": dict(state["phase_seconds"]), "configuration": state["configuration"],
              "simulation_count": simulation_count,
              "reused_simulation_count": state.get("reused_simulation_count", 0),
              "new_simulation_count": simulation_count - state.get("reused_simulation_count", 0),
              "results": {"baseline_metrics": state["baseline_metrics"],
                          "baseline_reference_values": state["baseline_reference_values"],
                          "candidate_evaluations": evaluations, "optimization_result": result,
                          "benchmark_metrics": state["benchmark_metrics"], "benchmark": state["benchmark"]}}
    provenance = {"status": status, "configuration": state["configuration"],
                  "baseline_reference_values": state["baseline_reference_values"], "source": "run_report"}
    if state.get("error"):
        report["error"] = state["error"]
        provenance["error"] = state["error"]
    if state.get("resume_from"):
        report["continued_from"] = state["resume_from"]
    if state.get("continuation_mode"):
        report["continuation_mode"] = state["continuation_mode"]
    payload = {"format_version": 1, "artifact_type": "heuristic_optimization", "provenance": provenance,
               "run_report": report, "optimization_result": result}
    if directory is not None:
        _atomic_json(directory / "optimization_report.json", payload)
    if directory is not None and status == "finished" and result is not None:
        _atomic_json(directory / "heuristic_weights.json", {"format_version": 1, "artifact_type": "heuristic_weights",
                     "best_weights": result["best_weights"], "provenance": provenance})
    state["run_report"] = report


# Bereitet den UI-Zustand vor; der Hintergrundthread verwaltet den Prozesspool.
def _start_optimization(state, model_file, *, max_workers=None, persist_results=False, settings=None,
                        resume_from=None, additional_iterations=None):
    if state.get("running"):
        raise RuntimeError("Es läuft bereits eine Optimierung.")
    resumed = None
    if resume_from is not None:
        from apps._internal.optimization.optimization_resume import read_optimization_resume
        resumed = read_optimization_resume(resume_from, model_file, project_root=SOURCES_DIRECTORY.parent,
                    global_weights=asdict(_global_evaluation().weights), additional_iterations=additional_iterations)
        settings = resumed["settings"]
    search_settings = validate_optimization_settings(settings, max_workers=max_workers)
    worker_count = search_settings["max_workers"]
    from apps._internal.comparison import comparison_jobs as comparison_controller
    from apps._internal.training import training_jobs as training_controller
    from apps._internal.optimization.optimization_export import (
        running_optimizations, register_optimization, finish_optimization,
    )
    from apps._internal.visualization.visual_simulation_jobs import running_visualizations

    # Ein veralteter Browserknopf darf keinen laufenden Rechenauftrag übergehen.
    # Die Sperre gilt nur für die Startprüfung, nicht für die Simulationen.
    with comparison_controller._start_lock(SOURCES_DIRECTORY.parent):
        if state.get("running"):
            raise RuntimeError("Es läuft bereits eine Optimierung.")
        if running_optimizations(SOURCES_DIRECTORY.parent):
            raise RuntimeError("Eine Gewichtssuche läuft bereits in einer anderen Sitzung. Kein zweiter Start.")
        if training_controller.running_trainings(project_root=SOURCES_DIRECTORY.parent):
            raise RuntimeError("Ein Training läuft oder sein Prozessstatus ist unklar. Keine Gewichtssuche gestartet.")
        if any(job.get("blocks_start") for job in comparison_controller.running_evaluations(project_root=SOURCES_DIRECTORY.parent)):
            raise RuntimeError("Ein Steuerungsvergleich läuft oder sein Prozessstatus ist unklar. Keine Gewichtssuche gestartet.")
        if any(job.get("blocks_start") for job in running_visualizations(project_root=SOURCES_DIRECTORY.parent)):
            raise RuntimeError("Eine Visualisierung läuft oder ihr Prozessstatus ist unklar. Keine Gewichtssuche gestartet.")
        state.update(_empty_optimization_state())
        state["settings"] = dict(search_settings)
        state["settings"]["seeds"] = list(search_settings["seeds"])
        state["running"] = True
        state["started_at_utc"] = datetime.now(timezone.utc).isoformat()
        state["started_at"] = time.perf_counter()
        state["elapsed_seconds"] = 0.0
        if persist_results:
            if resumed is not None and resumed["mode"] in ("preparation", "resume"):
                # Fortsetzen aktualisiert denselben Suchlauf und dieselbe Zeile.
                folder = Path(resumed["source_report"]).parent
            else:
                folder = SOURCES_DIRECTORY.parent / "rl_runs/optimization" / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])
                folder.mkdir(parents=True, exist_ok=False)
            state["artifact_directory"] = str(folder)
        if resumed is not None:
            if resumed["mode"] in ("preparation", "resume"):
                state["started_at_utc"] = resumed.get("started_at_utc") or state["started_at_utc"]
                state["elapsed_before_attempt"] = float(resumed.get("elapsed_seconds") or 0)
                state["phase_seconds"] = dict(resumed.get("phase_seconds") or {})
                # Ältere Fortsetzungen können noch einen Vorgänger haben.
                # Keinen Verweis des Berichts auf sich selbst erzeugen.
                previous = resumed.get("continued_from")
                if previous and Path(previous).resolve() != Path(resumed["source_report"]).resolve():
                    state["resume_from"] = previous
                state["continuation_mode"] = resumed.get("continuation_mode")
            else:
                state["resume_from"] = resumed["source_report"]
                state["continuation_mode"] = "new_rounds"
            state["search_state"] = resumed["resume_state"]
            state["baseline_metrics"] = resumed["baseline_metrics"]
            state["baseline_seed_metrics"] = resumed.get("baseline_seed_metrics", {})
            state["baseline_reference_values"] = resumed["baseline_reference_values"]
            state["reused_simulation_count"] = max(len(resumed["baseline_metrics"]), len(state["baseline_seed_metrics"])) + _saved_search_runs(resumed["resume_state"])
        try:
            register_optimization(SOURCES_DIRECTORY.parent, state, model_file)
        except Exception:
            state["running"] = False
            finish_optimization(SOURCES_DIRECTORY.parent, state)
            raise
    progress_iteration = None
    completed_candidates = set()
    pending_evaluations = {}
    next_to_plot = 1
    iteration_offset = 0

    def record_evaluation(candidate, evaluation):
        state["candidate_evaluations"].append({
            "iteration": progress_iteration,
            "candidate": candidate,
            "evaluation": evaluation,
        })
        global_candidate = iteration_offset + candidate
        # Eine Pause kann spätere vollständige Kandidaten vor ihren Vorgängern
        # freigeben. Deren Originalposition erhalten; fehlend ist null, nicht 0.
        state["costs"].extend([None] * max(0, global_candidate - len(state["costs"])))
        state["costs"][global_candidate - 1] = evaluation.mean_global_cost
        metrics_by_seed = evaluation.metrics_by_seed
        if metrics_by_seed and evaluation.valid:
            state["metrics"].append({
                "Candidate": global_candidate,
                "Makespan": _mean_metric(metrics_by_seed, "makespan"),
                "Total job tardiness": _mean_metric(metrics_by_seed, "total_tardiness"),
                "Transport time": _mean_metric(metrics_by_seed, "total_transport_time"),
                "Tool change time": _mean_metric(metrics_by_seed, "tool_change_time"),
                "Scrap rate (%)": _mean_metric(metrics_by_seed, "scrap_rate") * 100.0,
                "Rework rate (%)": _mean_metric(metrics_by_seed, "rework_rate") * 100.0,
                "Downgrade rate (%)": _mean_metric(metrics_by_seed, "downgrade_rate") * 100.0,
            })

    def flush_completed_candidates():
        # Auch hinter einer Lücke wartende fertige Kandidaten gehören zum
        # gesicherten Zwischenstand und zur Wahl seines besten Gewichtssatzes.
        for candidate in sorted(pending_evaluations):
            record_evaluation(candidate, pending_evaluations[candidate])
        pending_evaluations.clear()

    def progress(iteration, evaluation, candidate, total_candidates):
        nonlocal progress_iteration, next_to_plot, iteration_offset
        if progress_iteration != iteration:
            progress_iteration = iteration
            completed_candidates.clear()
            pending_evaluations.clear()
            next_to_plot = 1
            iteration_offset = len(state["costs"])
        state["iteration"] = iteration
        state["total_candidates"] = total_candidates

        if evaluation is not None and candidate not in completed_candidates:
            if not 1 <= candidate <= total_candidates:
                raise ValueError("Die Kandidatennummer liegt außerhalb der aktuellen Iteration.")
            completed_candidates.add(candidate)
            pending_evaluations[candidate] = evaluation
        # candidate ist der Originalindex; angezeigt wird die Zahl fertiger Gewichtssätze.
        state["candidate"] = len(completed_candidates)
        state["phase"] = (
            f"Gewichtssatz {iteration}/{search_settings['iterations']}: "
            f"{len(completed_candidates)}/{total_candidates} Bewertung abgeschlossen"
        )

        # Später fertige Vorgänger geben gepufferte Ergebnisse in Originalreihenfolge frei.
        # So bleibt Kandidat 1 auch für die Abweichungskurve die ursprüngliche Referenz.
        while next_to_plot in pending_evaluations:
            record_evaluation(next_to_plot, pending_evaluations.pop(next_to_plot))
            next_to_plot += 1

    def worker():
        optimizer = None
        search_started_at = None
        try:
            # Auch die Initialisierung kann fehlschlagen und gehört in diesen Fehlerpfad.
            state["configuration"] = dict(_optimization_configuration(model_file, settings=search_settings))
            state["configuration"]["includes_policy_comparison"] = False
            initial_weights = HeuristicWeights(**resumed["initial_local_weights"]) if resumed else HeuristicWeights()
            state["configuration"]["initial_weights"] = asdict(initial_weights)
            if resumed and resumed["resume_state"] is not None:
                from apps._internal.optimization.optimization_resume import evaluation_from_dict
                # Auch fertige Kandidaten der angefangenen Runde wieder anzeigen.
                # Der Optimierer überspringt diese später bei der Berechnung.
                for item in sorted(resumed["history"], key=lambda row: (row["iteration"], row["candidate"])):
                    total = (len(resumed["resume_state"]["candidates"])
                             if item["iteration"] == resumed["resume_state"]["iteration"]
                             else max(row["candidate"] for row in resumed["history"] if row["iteration"] == item["iteration"]))
                    progress(item["iteration"], evaluation_from_dict(item["evaluation"]), item["candidate"], total)
            _save_optimization_progress(state)
            optimizer = create_optimizer(model_file, max_workers=worker_count)
            state["runner"] = optimizer.simulation_runner
            if state.get("stop_requested"):
                optimizer.simulation_runner.request_stop()
            state["phase_seconds"]["initialization"] = state["phase_seconds"].get("initialization", 0) + (
                time.perf_counter() - state["started_at"]
            )
            state["phase"] = "Referenzwerte mit den ursprünglichen Gewichten berechnen …"
            phase_started_at = time.perf_counter()
            if resumed and state["baseline_reference_values"]:
                optimizer.global_evaluation.baseline_reference_values = dict(state["baseline_reference_values"])
            else:
                _collect_baseline_metrics(state, optimizer, seeds=search_settings["seeds"])
            state["phase_seconds"]["baseline"] = state["phase_seconds"].get("baseline", 0) + time.perf_counter() - phase_started_at
            _save_optimization_progress(state)
            def checkpoint(search_state):
                state["search_state"] = search_state
                _save_optimization_progress(state)
            search_started_at = time.perf_counter()
            state["result"] = optimizer.optimize_iteratively(
                initial_local_weights=initial_weights,
                seeds=search_settings["seeds"],
                iterations=search_settings["iterations"],
                initial_local_weight_step_fraction=search_settings["initial_weight_step"],
                restart_after_no_improvement=search_settings["restart_after_no_improvement"],
                max_restarts=search_settings["max_restarts"],
                max_simulation_time=search_settings["max_simulation_time"],
                search_seed=search_settings["search_seed"],
                progress_callback=progress,
                resume_state=resumed["resume_state"] if resumed else None,
                checkpoint_callback=checkpoint,
            )
        except SimulationStoppedError:
            state["stopped"] = True
            state["phase"] = "Optimierung pausiert. Gesicherte Ergebnisse bleiben erhalten."
        except Exception as error:
            state["error"] = str(error)
        finally:
            if search_started_at is not None:
                state["phase_seconds"]["weight_search"] = state["phase_seconds"].get("weight_search", 0) + time.perf_counter() - search_started_at
            shutdown_started_at = time.perf_counter()
            try:
                if optimizer is not None:
                    close_runner = getattr(optimizer.simulation_runner, "close", None)
                    if callable(close_runner):
                        state["phase"] = "Simulationsworker beenden …"
                        close_runner()
            except Exception as error:
                state["cleanup_uncertain"] = True
                close_error = f"Simulation workers could not be closed: {error}"
                if state["error"]:
                    state["error"] = f"{state['error']}\n{close_error}"
                else:
                    state["error"] = close_error
            finally:
                # Die Gesamtzeit enthält auch das Warten auf die Poolbeendigung.
                state["phase_seconds"]["shutdown"] = state["phase_seconds"].get("shutdown", 0) + time.perf_counter() - shutdown_started_at
                state["elapsed_seconds"] = _optimization_elapsed(state)
                try:
                    if state["error"] is None:
                        expected_configuration = dict(_optimization_configuration(model_file, settings=search_settings))
                        expected_configuration["includes_policy_comparison"] = False
                        expected_configuration["initial_weights"] = asdict(initial_weights)
                        # Webtexte und Poolverwaltung verändern keine gemessenen
                        # Produktionskennzahlen. Der Fachcode bleibt separat geprüft.
                        ignored = {"source_sha256", "simulation_source_sha256"}
                        saved_check = {key: value for key, value in state["configuration"].items() if key not in ignored}
                        expected_check = {key: value for key, value in expected_configuration.items() if key not in ignored}
                        if saved_check != expected_check:
                            raise RuntimeError("Modell, Quellcode oder Einstellungen wurden während des Laufs geändert.")
                except Exception as error:
                    state["error"] = str(error)
                finally:
                    # Bis der letzte Stand gespeichert ist, bleibt der Start
                    # weiterer Aufträge gesperrt, auch in anderen Browser-Tabs.
                    state["finished"] = not state.get("cleanup_uncertain")
                    if state.get("cleanup_uncertain"):
                        state["phase"] = "Worker-Bereinigung ungeklärt. Weitere Starts bleiben gesperrt."
                    elif state.get("stopped"):
                        state["phase"] = "Optimierung pausiert. Gesicherte Ergebnisse bleiben erhalten."
                    try:
                        flush_completed_candidates()
                        _save_optimization_progress(state)
                    except Exception as error:
                        state["error"] = str(error)
                    finally:
                        if not state.get("cleanup_uncertain"):
                            state["running"] = False
                            state["runner"] = None
                            finish_optimization(SOURCES_DIRECTORY.parent, state)

    try:
        threading.Thread(target=worker, daemon=True).start()
    except Exception as error:
        # Wenn schon der Threadstart scheitert, wurde noch kein Pool angelegt.
        state["error"] = str(error)
        state["elapsed_seconds"] = _optimization_elapsed(state)
        try:
            _save_optimization_progress(state)
        except Exception as save_error:
            state["error"] = str(save_error)
        finally:
            state["running"] = False
            finish_optimization(SOURCES_DIRECTORY.parent, state)


# Der öffentliche Einstieg liegt im Projektordner; Streamlit führt nur die Seite aus.
if __name__ == "__main__" and not st.runtime.exists():
    print("Bitte SpineML über 'python sources/tools/start_web.py' im Projektordner starten.")
    raise SystemExit(1)

from SpineML.Control.HeuristicPolicy.HeuristicPolicyFactory import HeuristicPolicyFactory
from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import (
    GlobalSimulationEvaluation,
    GlobalSimulationMetrics,
    GlobalSimulationWeights,
)
from SpineML.Control.HeuristicPolicy.WeightOptimization.LocalHeuristicWeightOptimizer import LocalHeuristicWeightOptimizer
from SpineML.SimulationExecution.ParallelSimulationRunner import (
    ParallelSimulationRunner,
    SimulationStoppedError,
    SimulationRunRequest,
)
from SpineML.SimulationExecution.FactoryLoader import _resolve_model_path

# Anfangszustand der Optimierung für die Weboberfläche.
def _empty_optimization_state():
    return {
        "running": False,
        "iteration": 0,
        "candidate": 0,
        "total_candidates": 0,
        "costs": [],
        "metrics": [],
        "result": None,
        "benchmark": None,
        "baseline_reference_values": {},
        "baseline_metrics": [],
        "benchmark_metrics": {},
        "candidate_evaluations": [],
        "configuration": None,
        "run_report": None,
        "phase_seconds": {},
        "execution_mode": "parallel",
        "started_at_utc": None,
        "phase": "",
        "error": None,
        "started_at": None,
        "elapsed_seconds": None,
        "elapsed_before_attempt": 0.0,
        "artifact_directory": None,
        "settings": None,
        "search_state": None,
        "resume_from": None,
        "continuation_mode": None,
        "reused_simulation_count": 0,
        "baseline_seed_metrics": {},
        "runner": None,
        "stop_requested": False,
        "stopped": False,
        "cleanup_uncertain": False,
        "finished": False,
    }


def _render_saved_optimization_results(model_file, *, project_root, global_weights, optimization_state=None, blocked=False):
    """Eine Tabellenwahl zeigt vorhandene Ergebnisse, ohne die Gewichte zu wechseln."""
    from apps._internal.optimization.optimization_export import list_optimization_results, running_optimizations
    from apps._internal.optimization.optimization_resume import optimization_resume_status

    try:
        runs = list_optimization_results(model_file, project_root=project_root, global_weights=global_weights)
    except (OSError, ValueError, TypeError) as error:
        st.warning(f"Gespeicherte Optimierungen sind nicht lesbar: {error}")
        return
    if not runs:
        st.info("Für diese Fabrik ist noch kein passender Optimierungsbericht gespeichert.")
        return
    status_labels = {"finished": "Abgeschlossen", "partial": "Zwischenstand", "failed": "Zwischenstand",
                     "in_progress": "Zwischenstand", "paused": "Zwischenstand", "interrupted": "Zwischenstand",
                     "stopping": "Wird gestoppt", "cleanup_uncertain": "Prozessstatus ungeklärt"}
    rows = []
    active_directories = {str(Path(job["directory"]).resolve()) for job in running_optimizations(project_root)
                          if job.get("directory")}
    for run in runs:
        elapsed = run.get("elapsed_seconds")
        if run.get("status") == "finished":
            availability = "Nicht erforderlich"
        elif run["directory"] in active_directories:
            availability = "Läuft – zuerst stoppen"
        elif run.get("status") == "cleanup_uncertain":
            availability = "Prozessstatus ungeklärt"
        else:
            check = optimization_resume_status(run["report_file"], model_file, project_root=project_root,
                        global_weights=global_weights,
                        additional_iterations=st.session_state.get("optimization_extra_rounds_" + run["id"], 0))
            availability = ("Vorübergehend gesperrt" if blocked else "Möglich") if check["can_resume"] else "Nicht möglich"
        rows.append({
            "Suchlauf": run["id"],
            "Status": status_labels.get(run.get("status"), "Unbekannt"),
            "Fortsetzen": availability,
            "Bester Suchkostenwert ↓": run.get("best_mean_global_cost"),
            "Verfahren": "(1+1)-ES" if run.get("configuration", {}).get("algorithm") == "one_plus_one_es" else "Gespeicherte Suche",
            "Max. Bewertungen": (run.get("iterations")
                                  if run.get("configuration", {}).get("algorithm") == "one_plus_one_es" else None),
            "Optimierungs-Seeds": ", ".join(map(str, run.get("seeds") or [])),
            "Worker": run.get("workers"),
            "Laufzeit (min)": elapsed / 60 if elapsed is not None else None,
        })
    # Neue oder entfernte Läufe dürfen gespeicherte Zeilenindizes nicht auf
    # einen anderen Lauf verschieben. Dann wird die Auswahl zurückgesetzt.
    identity = str(Path(model_file).resolve()) + "\0" + "\0".join(run["id"] for run in runs)
    view_key = "optimization_results_view_" + str(Path(model_file).resolve())
    revision_key = view_key + "_revision"
    table_key = ("optimization_results_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
                 + "_" + str(st.session_state.get(revision_key, 0)))
    defaults = [index for index, run in enumerate(runs)
                if run["report_file"] == st.session_state.get(view_key)]
    formats = {"Bester Suchkostenwert ↓": "{:.4f}", "Max. Bewertungen": "{:.0f}", "Worker": "{:.0f}", "Laufzeit (min)": "{:.2f}"}
    selection = st.dataframe(pd.DataFrame(rows).style.format(formats, na_rep="—"),
        hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key=table_key,
        selection_default={"selection": {"rows": defaults}})
    selected_rows = selection.selection.rows
    if not selected_rows:
        st.session_state[view_key] = None
        st.caption("Einen Suchlauf in der Tabelle auswählen, um seine Graphen zu sehen.")
        return
    index = selected_rows[0]
    if type(index) is not int or not 0 <= index < len(runs):
        st.session_state[view_key] = None
        st.warning("Die gespeicherten Läufe haben sich geändert. Bitte erneut auswählen.")
        return
    run = runs[index]
    st.session_state[view_key] = run["report_file"]
    if run.get("status") in ("in_progress", "failed", "partial", "paused", "interrupted"):
        additional = st.number_input("Zusätzliche Kandidatenbewertungen", min_value=0,
            value=None if "optimization_extra_rounds_" + run["id"] in st.session_state else 0,
            key="optimization_extra_rounds_" + run["id"],
            help="0 behält bei einem unterbrochenen Lauf das bisherige Gesamtbudget bei. Ein positiver Wert fügt entsprechend viele Kandidatenbewertungen hinzu.", disabled=blocked)
        check = optimization_resume_status(run["report_file"], model_file, project_root=project_root,
                    global_weights=global_weights, additional_iterations=int(additional))
        resume = check["resume"]
        if st.button("Optimierung fortsetzen", type="primary", key="optimization_continue_" + Path(model_file).stem,
                     disabled=blocked or resume is None or optimization_state is None):
            try:
                _start_optimization(optimization_state, str(model_file), persist_results=True,
                                    resume_from=run["report_file"], additional_iterations=int(additional),
                                    max_workers=min(resume["settings"]["max_workers"], MAX_WORKERS))
            except (OSError, ValueError, TypeError, RuntimeError) as error:
                st.error(f"Optimierung nicht fortgesetzt: {error}")
            else:
                if optimization_state.get("running") and not optimization_state.get("error"):
                    # Oben erscheint der Live-Verlauf. Die gespeicherten Graphen
                    # nicht doppelt anzeigen; eine neue Tabellenwahl bleibt möglich.
                    st.session_state[view_key] = None
                    st.session_state[revision_key] = st.session_state.get(revision_key, 0) + 1
                st.rerun()
        if blocked:
            st.info("Fortsetzen ist vorübergehend gesperrt: Ein Rechenauftrag läuft oder sein Prozessstatus ist ungeklärt. Zuerst den laufenden Auftrag beenden oder stoppen.")
        elif not check["can_resume"]:
            st.warning("Fortsetzen nicht möglich: " + check["reason"])
        elif optimization_state is None:
            st.warning("Der Startzustand der Oberfläche fehlt. Bitte die Seite neu laden.")
        else:
            st.caption(check["reason"])
    elif run.get("status") in ("stopping", "cleanup_uncertain"):
        st.warning("Die Worker-Beendigung ist noch nicht bestätigt. Bis dahin bleibt Fortsetzen gesperrt.")
    st.subheader("Graphen des ausgewählten Suchlaufs")
    st.caption(f"Suchlauf: {run['id']}. Für einen neuen Steuerungsvergleich werden die gewünschten Varianten separat ausgewählt.")
    if run.get("history_warning"):
        st.warning(run["history_warning"])
    costs = run.get("costs") or []
    metrics = run.get("metrics") or []
    if costs:
        global_costs_per_candidate(costs, key=table_key + "_costs")
    if metrics:
        st.subheader("Mittlere Kennzahlen je Gewichtssatz")
        mean_metrics_per_candidate(metrics, key=table_key + "_metrics")
        st.subheader("Abweichung vom ersten Gewichtssatz")
        metric_deviation_from_candidate_1(metrics, key=table_key + "_deviations")
    if not costs and not metrics:
        st.info("Dieser Bericht enthält keinen gespeicherten Kandidatenverlauf für Graphen.")


def _streamlit_app():
    from apps._internal.comparison.training_and_comparison_ui import _seed_values, render_control_comparison, render_training_stage
    from apps._internal import factory_catalog
    from apps._internal.comparison import comparison_jobs as comparison_controller
    from apps._internal.training import training_jobs as training_controller
    from apps._internal.optimization.optimization_export import running_optimizations, request_optimization_stop
    from apps._internal.web.page_navigation import current_book_page, restore_page_inputs, render_page_navigation
    from apps._internal.visualization import visual_simulation_jobs as visualization_controller

    st.set_page_config(page_title="SpineML · Werkzeug für Fabriksteuerungen", layout="wide")
    page = current_book_page(st)
    restore_page_inputs(st, page)
    if page == 1:
        st.title("SpineML · Werkzeug für Fabriksteuerungen")
        st.caption("Fabrik simulieren · Heuristiken optimieren · Netze trainieren · Steuerungen vergleichen")
    page_titles = {1: "Simulation mit Visualisierung", 2: "Heuristikoptimierung", 3: "Neuronale Netze", 4: "Steuerungsvergleich"}
    st.caption(f"Seite {page} von 4 · {page_titles[page]}")
    if page == 1 and os.environ.get("SPINEML_WEB_SESSION_ID"):
        st.caption("Verwaltete Sitzung: Schließen des letzten SpineML-Tabs beendet nach etwa 8 Sekunden "
                   "auch laufende Optimierungen, Trainings, Vergleiche und Visualisierungen. Gespeicherte Dateien bleiben erhalten.")
    root = SOURCES_DIRECTORY.parent
    if "optimization_state" not in st.session_state:
        st.session_state.optimization_state = _empty_optimization_state()
    state = st.session_state.optimization_state
    try:
        optimization_jobs = running_optimizations(root)
        optimization_busy = bool(optimization_jobs)
        training_jobs = training_controller.training_jobs(project_root=root)
        training_busy = False
        for job in training_jobs:
            if job.get("blocks_start"):
                training_busy = True
                break
        comparison_jobs = comparison_controller.running_evaluations(project_root=root)
        comparison_busy = False
        for job in comparison_jobs:
            if job.get("blocks_start"):
                comparison_busy = True
                break
        visualization_jobs = visualization_controller.running_visualizations(project_root=root)
        visualization_busy = any(job.get("blocks_start") for job in visualization_jobs)
    except (OSError, ValueError, RuntimeError) as error:
        optimization_jobs = training_jobs = comparison_jobs = visualization_jobs = []
        optimization_busy = training_busy = comparison_busy = visualization_busy = True
        st.warning(f"Der Status eines laufenden Auftrags ist nicht geklärt: {error}")
    examples = factory_catalog.discover_examples(project_root=root)
    if not examples:
        @st.fragment(run_every=5)
        def wait_for_examples():
            if factory_catalog.discover_examples(project_root=root):
                st.rerun()

        wait_for_examples()
        st.error("Keine unterstützte Beispiel-Fabrikkonfiguration gefunden.")
        return
    example_by_path = {}
    for example in examples:
        path = Path(example["path"]).resolve()
        example_by_path[path] = example
    example_paths = list(example_by_path)
    active_factory = None
    for job in optimization_jobs + training_jobs + comparison_jobs + visualization_jobs:
        if not job.get("blocks_start") or not job.get("model_file"):
            continue
        job_factory = Path(job["model_file"]).resolve()
        if job_factory in example_by_path:
            active_factory = job_factory
            break
    if active_factory is not None and not state.get("running"):
        st.session_state["selected_factory"] = active_factory
    if st.session_state.get("selected_factory") not in example_by_path:
        requested_model = os.environ.get("SPINEML_MODEL_FILE", EXAMPLE_FILE)
        try:
            requested_name = _resolve_model_path(requested_model).name
        except (OSError, ValueError):
            requested_name = Path(requested_model).name
        default_factory = example_paths[0]
        for path in example_paths:
            if path.name == requested_name:
                default_factory = path
                break
        st.session_state["selected_factory"] = default_factory
    # Dauerhafte Auswahl getrennt vom Widget speichern, das nur auf Seite 1 steht.
    selected_model_path = st.session_state["selected_factory"]
    st.session_state["selected_factory"] = selected_model_path
    factory_section = st.container(border=True) if page == 1 else None
    if page == 1:
        def select_factory():
            selected = st.session_state.get("factory_picker")
            if selected in example_by_path:
                st.session_state["selected_factory"] = selected

        st.session_state["factory_picker"] = selected_model_path
        with factory_section:
            st.subheader("Fabrikauswahl und Übersicht")
            st.selectbox(
                "Fabrikkonfiguration auswählen", options=example_paths, index=None,
                format_func=lambda path: example_by_path[path]["label"], key="factory_picker",
                on_change=select_factory,
                disabled=state.get("running", False) or optimization_busy or training_busy or comparison_busy or visualization_busy,
            )
    from SpineML.SimulationExecution.FactoryIdentity import model_file_hashes

    identity = str(selected_model_path) + ":" + sorted(model_file_hashes(selected_model_path))[0]
    previous = st.session_state.get("active_factory_identity")
    if previous is not None and previous != identity and not state.get("running"):
        st.session_state.optimization_state = _empty_optimization_state()
        state = st.session_state.optimization_state
        for key in list(st.session_state):
            if key.startswith("control_comparison_") or key.startswith("training_stage_"):
                del st.session_state[key]
    st.session_state["active_factory_identity"] = identity
    global_weights = asdict(_global_evaluation().weights)
    optimization_view = state
    if optimization_busy and not state.get("running"):
        optimization_view = dict(state, running=True)
    description = example_by_path[selected_model_path].get("description")
    if page == 1 and description:
        factory_section.caption(description)

    rendered_busy = (bool(state.get("running") or optimization_busy), training_busy, comparison_busy, visualization_busy)

    @st.fragment(run_every=5)
    def workflow_status():
        if page == 1 and factory_catalog.discover_examples(project_root=root) != examples:
            st.rerun()
        try:
            nets = factory_catalog.list_trained_models(selected_model_path, project_root=root, global_weights=global_weights)
            saved_weights, _ = factory_catalog.reuse_saved_weights(selected_model_path, project_root=root, global_weights=global_weights)
            active_optimization = running_optimizations(root)
            active_training = training_controller.running_trainings(project_root=root)
            active_comparison = [job for job in comparison_controller.running_evaluations(project_root=root) if job.get("blocks_start")]
            active_visualization = [job for job in visualization_controller.running_visualizations(project_root=root) if job.get("blocks_start")]
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            st.warning(f"Gesamtstatus nicht sicher lesbar: {error}")
            return
        optimizing = bool(state.get("running") or active_optimization)
        heuristic_ready = saved_weights is not None or bool(state.get("result") is not None and state.get("run_report") and not state.get("error") and not optimizing)
        snapshot = (identity, optimizing, bool(active_training), bool(active_comparison), bool(active_visualization), heuristic_ready, len(nets))
        previous_status = st.session_state.get("workflow_status_snapshot")
        st.session_state["workflow_status_snapshot"] = snapshot
        current_busy = (optimizing, bool(active_training), bool(active_comparison), bool(active_visualization))
        if current_busy != rendered_busy or (previous_status is not None and previous_status != snapshot):
            st.rerun()
        if page == 1:
            first, second, third, fourth = st.columns(4)
            heuristic_status = "Bereit" if heuristic_ready else "Noch offen"
            if optimizing:
                heuristic_status = "Läuft"
            first.metric("Heuristikoptimierung", heuristic_status)
            network_status = f"{len(nets)} fertig" if nets else "Noch offen"
            if active_training:
                network_status = "Training aktiv / Status prüfen"
            second.metric("Neuronale Netze", network_status)
            comparison_status = "Auswahl möglich"
            if optimizing or active_training or active_visualization:
                comparison_status = "Gesperrt"
            if active_comparison:
                comparison_status = "Aktiv / Status prüfen"
            third.metric("Steuerungsvergleich", comparison_status)
            fourth.metric("Visualisierung", "Aktiv / Status prüfen" if active_visualization else "Auswahl möglich")
        else:
            # Auf den Folgeseiten nur laufende Aufträge und ihre Stoppknöpfe zeigen.
            first = second = third = fourth = st
        if active_optimization:
            job = active_optimization[0]
            if first.button("Heuristik stoppen", type="primary", key="stop_active_optimization",
                            disabled=not job.get("can_stop")):
                try:
                    request_optimization_stop(root)
                except (OSError, ValueError, TypeError, RuntimeError) as error:
                    first.error(f"Stoppen nicht möglich: {error}")
                else:
                    st.rerun()
            if job.get("stop_requested"):
                first.caption("Wird gestoppt. Gesicherte Teilergebnisse bleiben erhalten.")
            elif not job.get("stop_supported"):
                first.caption("Dieser Lauf wurde vor dem Update gestartet und unterstützt den neuen Stoppknopf noch nicht.")
            if job.get("cleanup_uncertain"):
                first.warning("Worker-Ende nicht bestätigt. Weitere Starts bleiben gesperrt.")
        for job in active_training:
            if second.button("Training stoppen", type="primary", key="stop_active_training_" + job["directory"],
                             disabled=not job.get("can_stop") or bool(job.get("stop_requested"))):
                try:
                    training_controller.stop_training(job["directory"])
                except (OSError, ValueError, TypeError, RuntimeError) as error:
                    second.error(f"Stoppen nicht möglich: {error}")
                else:
                    st.rerun()
            if job.get("stop_requested"):
                second.caption(job.get("phase") or "Training wird gestoppt.")
            elif not job.get("immediate_stop_supported") and job.get("can_stop"):
                second.caption("Dieser ältere Lauf pausiert erst nach der nächsten gesicherten Lernphase.")
            elif not job.get("can_stop"):
                second.warning(job.get("detail") or "Prozessstatus ungeklärt. Weitere Starts bleiben gesperrt.")
        for job in active_comparison:
            if third.button("Vergleich stoppen", type="primary", key="stop_active_comparison_" + job["directory"],
                            disabled=not job.get("can_stop")):
                try:
                    comparison_controller.request_comparison_stop(job["directory"], project_root=root)
                except (OSError, ValueError, TypeError, RuntimeError) as error:
                    third.error(f"Stoppen nicht möglich: {error}")
                else:
                    st.rerun()
            if job.get("stop_requested"):
                third.caption("Wird gestoppt. Fertige Testfälle bleiben erhalten.")
            elif not job.get("can_stop"):
                third.caption(job.get("detail") or "Prozessstatus ungeklärt oder Lauf vor dem Update gestartet.")
        for job in active_visualization:
            if fourth.button("Simulation stoppen", type="primary", key="stop_active_visualization_" + job["directory"],
                             disabled=not job.get("can_stop")):
                try:
                    visualization_controller.stop_visualization(job["directory"], project_root=root)
                except (OSError, ValueError, TypeError, RuntimeError) as error:
                    fourth.error(f"Stoppen nicht möglich: {error}")
                else:
                    st.rerun()
            if job.get("stop_requested"):
                fourth.caption("Simulation wird gestoppt.")
            elif not job.get("can_stop"):
                fourth.warning("Prozessstatus ungeklärt. Weitere Starts bleiben gesperrt.")
        if page != 1:
            return
        if optimizing:
            next_step = "Gewichtssuche auf Seite 2 verfolgen. Die übrigen Starts bleiben gesperrt."
        elif active_training:
            next_step = "Trainingsfortschritt auf Seite 3 ansehen; bei Bedarf sicher stoppen."
        elif active_comparison:
            next_step = "Ergebnisse auf Seite 4 im Steuerungsvergleich verfolgen."
        elif active_visualization:
            next_step = "Die 3D-Ansicht und den Simulationsstatus auf dieser Seite ansehen."
        elif not heuristic_ready and not nets:
            next_step = "Hier eine Simulation starten, auf Seite 2 optimieren, auf Seite 3 trainieren oder auf Seite 4 die Basissteuerungen vergleichen."
        elif not nets:
            next_step = "Hier eine Simulation starten oder auf Seite 4 die gewünschten Heuristiken und Basissteuerungen vergleichen. Ein Netz ist optional."
        else:
            next_step = "Hier eine Simulation starten oder auf Seite 4 die gewünschten Steuerungen für den Vergleich auswählen."
        st.caption("Nächster Schritt: " + next_step)

    if factory_section is not None:
        with factory_section:
            workflow_status()
    else:
        workflow_status()
    cpu_workers = (state.get("settings") or default_optimization_settings())["max_workers"]
    if page == 1:
        from apps._internal.visualization.visual_simulation_page import render_visualization_page
        render_visualization_page(st, selected_model_path, project_root=root, global_weights=global_weights,
                                  blocked=state.get("running", False) or optimization_busy or training_busy or comparison_busy or visualization_busy)
        render_page_navigation(st, page)
        return
    if page == 3:
        render_training_stage(selected_model_path, optimization_state=optimization_view,
                              cpu_workers=int(cpu_workers), global_weights=global_weights)
        render_page_navigation(st, page)
        return
    if page == 4:
        report = os.environ.get("SPINEML_COMPARISON_REPORT")
        render_control_comparison(Path(report) if report else None,
                                  model_file=selected_model_path, optimization_state=optimization_view,
                                  cpu_workers=int(cpu_workers), global_weights=global_weights)
        render_page_navigation(st, page)
        return
    optimization_section = st.container(border=True)
    optimization_settings = default_optimization_settings()
    optimization_blocked = state["running"] or optimization_busy or training_busy or comparison_busy or visualization_busy
    input_prefix = "optimization_es_input_" + hashlib.sha256(str(selected_model_path).encode("utf-8")).hexdigest()[:16] + "_"
    def input_default(name, default):
        return None if input_prefix + name in st.session_state else default
    with optimization_section:
        st.header("2 · Heuristische Optimierung")
        st.caption("(1+1)-Evolutionsstrategie: Ein neuer Gewichtssatz wird mit dem aktuellen Satz verglichen. "
                   "Der insgesamt beste gültige Satz bleibt auch bei einem Neustart erhalten.")
        basic, search, randomness = st.tabs(["Grundeinstellungen", "Suchverfahren", "Seeds"])
        with basic:
            first, second = st.columns(2)
            optimization_settings["iterations"] = first.number_input("Maximale Kandidatenbewertungen", min_value=1, value=input_default("iterations", int(optimization_settings["iterations"])), help="Gesamtzahl geprüfter Gewichtssätze einschließlich Start und Neustarts. Jeder Satz benötigt einen Lauf je Optimierungs-Seed.", key=input_prefix + "iterations", disabled=optimization_blocked)
            optimization_settings["max_workers"] = second.number_input("Parallele CPU-Worker für die Gewichtssuche", min_value=1, max_value=MAX_WORKERS, value=input_default("workers", int(optimization_settings["max_workers"])), help="Die Obergrenze richtet sich nach der CPU-Anzahl dieses Rechners und technischen Grenzen des Prozesspools, nicht nach einer festen Projektvorgabe.", key=input_prefix + "workers", disabled=optimization_blocked)
            optimization_settings["max_simulation_time"] = first.number_input("Simulationszeitgrenze je Lauf (h)", min_value=0.000001, value=input_default("simulation_limit", float(optimization_settings["max_simulation_time"])), format="%.6f", help="Endliche Grenze in simulierten Fabrikstunden für Referenz- und Suchläufe. Ein unvollständiger Suchkandidat kann nicht gewinnen. Referenzläufe müssen vollständig enden.", key=input_prefix + "simulation_limit", disabled=optimization_blocked)
            st.caption("Das Kandidatenbudget zählt auch verworfene Sätze. Referenzläufe kommen einmal zusätzlich hinzu.")
        with search:
            first, second = st.columns(2)
            optimization_settings["initial_weight_step"] = first.number_input("Anfangsstreuung σ", min_value=0.000001, max_value=1.0, value=input_default("step", float(optimization_settings["initial_weight_step"])), step=0.05, format="%.6f", help="Standardabweichung der normalverteilten Gewichtsänderungen, kein fester Betrag und kein Prozentsatz. Größere Werte erlauben weiter entfernte Varianten.", key=input_prefix + "step", disabled=optimization_blocked)
            optimization_settings["restart_after_no_improvement"] = second.number_input("Neustart nach N erfolglosen Mutationen", min_value=1, value=input_default("restart", int(optimization_settings["restart_after_no_improvement"])), help="Danach beginnt eine neue lokale Suche von einem zufälligen Satz aus. Der globale Bestwert bleibt gespeichert.", key=input_prefix + "restart", disabled=optimization_blocked)
            optimization_settings["max_restarts"] = first.number_input("Maximale Neustarts", min_value=0, value=input_default("max_restarts", int(optimization_settings["max_restarts"])), help="Zusätzliche Startpunkte neben dem ersten Satz. Ihre Bewertungen zählen zum selben Kandidatenbudget. 0 bedeutet keine Neustarts.", key=input_prefix + "max_restarts", disabled=optimization_blocked)
        with randomness:
            optimization_seed_text = st.text_input("Optimierungs-Seeds", value=input_default("seeds", ", ".join(map(str, optimization_settings["seeds"]))), help="Einzelwerte oder Bereiche, zum Beispiel 1, 2 oder 1-5. Keine zurückgehaltenen Test-Seeds verwenden.", key=input_prefix + "seeds", disabled=optimization_blocked)
            optimization_settings["search_seed"] = st.number_input("Such-Seed für Mutationen und Neustarts", min_value=0, max_value=2**32 - 1, value=input_default("search_seed", int(optimization_settings["search_seed"])), help="Bestimmt die Zufallsfolge der Gewichtssuche, nicht den Fabrikzufall.", key=input_prefix + "search_seed", disabled=optimization_blocked)
        start_optimization = st.button("Gewichtsoptimierung starten", key="optimization_start_" + selected_model_path.stem, type="primary", disabled=optimization_blocked)
    if start_optimization:
        try:
            optimization_settings["seeds"] = _seed_values(optimization_seed_text)
            _start_optimization(state, str(selected_model_path), settings=optimization_settings, persist_results=True)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            optimization_section.error(f"Gewichtssuche nicht gestartet: {error}")
        else:
            st.rerun()
    if state["running"]:
        # Refresh only this progress block; do not block access to the NN controls below.
        @st.fragment(run_every=1)
        def optimization_progress():
            if not state["running"]:
                st.rerun()  # Refresh saved weights and comparison readiness after completion.
                return
            if state.get("started_at") is not None:
                st.caption(
                    f"Laufzeit: {_optimization_elapsed(state):.1f} Sekunden"
                )
            status_message = state["phase"]
            if not status_message:
                status_message = "Gewichtssätze werden geprüft …"
            st.info(status_message)
            completed_count = len(state["costs"])
            budget = state["settings"]["iterations"]
            st.progress(min(1.0, completed_count / budget),
                        text=f"{completed_count} von {budget} Gewichtssätzen bewertet")
            search = state.get("search_state") or {}
            if search:
                st.caption(f"Aktuelle Streuung σ: {search['step']:.6f} · "
                           f"Neustarts: {search['restart_count']} / {state['settings']['max_restarts']}")
            if state["costs"]:
                # Emit charts directly at the same positions: st.empty() here would
                # blank each chart before replacing it on every one-second refresh.
                global_costs_per_candidate(state["costs"], key="optimization_live_costs")
                mean_metrics_per_candidate(
                    state["metrics"],
                    key="optimization_live_metrics",
                )
                metric_deviation_from_candidate_1(
                    state["metrics"],
                    key="optimization_live_deviations",
                )
                valid_costs = [value for value in state["costs"] if value is not None]
                if valid_costs:
                    st.caption(f"Bester mittlerer Kostenwert: {min(valid_costs):.4f}")
                invalid_count = sum(not item["evaluation"].valid for item in state["candidate_evaluations"])
                if invalid_count:
                    st.caption(f"Nicht vollständig abgeschlossene Gewichtssätze: {invalid_count}. "
                               "Für diese Sätze wird kein gültiger Kostenmittelwert angezeigt.")
            elif state["candidate"]:
                st.caption(
                    "Fertige Ergebnisse werden in der Reihenfolge der Gewichtssätze angezeigt."
                )
            else:
                st.caption("Noch kein Gewichtssatz vollständig geprüft.")

        with optimization_section:
            optimization_progress()

    with st.container(border=True):
        st.header("Optimierungsergebnisse")
        if state.get("elapsed_seconds") is not None and not state["running"]:
            st.caption(
                f"Laufzeit des letzten Suchlaufs dieser Sitzung: {state['elapsed_seconds']:.1f} Sekunden "
                "(einschließlich Beenden der Worker)"
            )
        if state["error"]:
            st.error(state["error"])
        _render_saved_optimization_results(selected_model_path, project_root=root, global_weights=global_weights,
                                           optimization_state=state, blocked=optimization_blocked)

    render_page_navigation(st, page)


if __name__ == "__main__" and st.runtime.exists():
    _streamlit_app()
