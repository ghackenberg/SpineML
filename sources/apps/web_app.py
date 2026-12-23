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


EXAMPLE_FILE = "example_5.py"
MAX_WORKERS = os.cpu_count()
if not MAX_WORKERS:
    MAX_WORKERS = 1
MAX_WORKERS = min(MAX_WORKERS, 20)
SEEDS = [1, 2]
# Nur für den abschließenden Vergleich, nicht für die Gewichtssuche.
TEST_SEEDS = [101, 102, 103, 104, 105]
ITERATIONS = 2
INITIAL_WEIGHT_STEP = 0.40
EXPLORATION_CANDIDATES = 3
RESTART_AFTER_NO_IMPROVEMENT = 2
STOP_AFTER_NO_IMPROVEMENT = 4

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
    model_path = _resolve_model_path(model_file)
    runner = ParallelSimulationRunner(model_path, max_workers=max_workers or MAX_WORKERS)
    return LocalHeuristicWeightOptimizer(
        simulation_runner=runner,
        global_evaluation=_global_evaluation(),
    )


def _optimization_configuration(model_file, timing_context="streamlit"):
    """Hält Fabrik, Quellstand und Einstellungen für den Ergebnisexport fest."""
    model_path = _resolve_model_path(model_file)
    source_hash = hashlib.sha256()
    source_files = [Path(__file__).resolve()]
    for source_file in sorted((SOURCES_DIRECTORY / "SpineML").rglob("*.py")):
        source_files.append(source_file)
    for source_file in source_files:
        source_hash.update(str(source_file.relative_to(SOURCES_DIRECTORY)).encode("utf-8"))
        source_hash.update(b"\0")
        source_hash.update(source_file.read_bytes())
        source_hash.update(b"\0")
    return {
        "model_file": model_path.name,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "source_sha256": source_hash.hexdigest(),
        "python_version": sys.version,
        "salabim_version": version("salabim"),
        "platform": sys.platform,
        "processor": os.environ.get("PROCESSOR_IDENTIFIER"),
        "logical_processors": os.cpu_count(),
        "timing_context": timing_context,
        "seeds": list(SEEDS),
        "test_seeds": list(TEST_SEEDS),
        "iterations": ITERATIONS,
        "initial_weight_step": INITIAL_WEIGHT_STEP,
        "exploration_candidates": EXPLORATION_CANDIDATES,
        "restart_after_no_improvement": RESTART_AFTER_NO_IMPROVEMENT,
        "stop_after_no_improvement": STOP_AFTER_NO_IMPROVEMENT,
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
    chart = (
        alt.Chart(alt.NamedData(name="optimization_costs"))
        .mark_line(point=True, color="#f28e2b")
        .encode(
            x=alt.X("Candidate:Q", title="Candidate"),
            y=alt.Y(
                "Mean global cost:Q",
                title="Mean global cost",
                scale=alt.Scale(zero=False),
            ),
            tooltip=["Candidate:Q", "Mean global cost:Q"],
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
    frame = pd.DataFrame(metrics)
    frame = frame.melt(
        id_vars=["Candidate"],
        value_vars=SCORED_METRICS,
        var_name="Metric",
        value_name="Value",
    )
    chart = (
        alt.Chart(alt.NamedData(name="optimization_metrics"))
        .mark_line(point=True)
        .encode(
            x=alt.X("Candidate:Q", title="Candidate"),
            y=alt.Y(
                "Value:Q",
                title="Mean across seeds",
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color("Metric:N", title="Metric"),
            facet=alt.Facet("Metric:N", columns=2, title=None),
            tooltip=["Candidate:Q", "Metric:N", "Value:Q"],
        )
        .properties(height=180)
        .resolve_scale(y="independent")
        .interactive(name="optimization_metrics_zoom")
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
    frame = frame.sort_values("Candidate")
    reference = frame.iloc[0]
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
def _collect_baseline_metrics(state, optimizer):
    seed_values = tuple(SEEDS)
    if not seed_values:
        raise ValueError("Mindestens ein Seed ist erforderlich.")

    state["phase"] = f"Baseline: 0/{len(seed_values)} seeds completed"
    factory = HeuristicPolicyFactory(HeuristicWeights())
    requests = []
    for seed in seed_values:
        requests.append(SimulationRunRequest(factory, seed))
    completed_indices = set()

    def on_completed(index, result):
        # Nur Statusdaten ändern; dieser Callback läuft im Elternprozess.
        completed_indices.add(index)
        state["phase"] = (
            f"Baseline: {len(completed_indices)}/{len(seed_values)} seeds completed"
        )

    results = tuple(optimizer.simulation_runner.run_many(requests, on_completed=on_completed))
    if len(results) != len(seed_values):
        raise ValueError("Der Runner muss genau ein Ergebnis je Seed liefern.")
    state["phase"] = f"Baseline: {len(seed_values)}/{len(seed_values)} seeds completed"

    baseline_metrics = []
    baseline_rows = []
    for result in results:
        baseline_metrics.append(result.metrics)
        baseline_rows.append(asdict(result.metrics))
    state["baseline_metrics"] = baseline_rows
    state["baseline_reference_values"] = (
        optimizer.global_evaluation.calculate_baseline_reference_values(baseline_metrics)
    )


# Bereitet den UI-Zustand vor; der Hintergrundthread verwaltet den Prozesspool.
def _start_optimization(state, model_file, *, max_workers=None, persist_results=False):
    if state.get("running"):
        raise RuntimeError("Es läuft bereits eine Optimierung.")
    if max_workers is None:
        worker_count = MAX_WORKERS
    else:
        worker_count = max_workers
    if type(worker_count) is not int or not 1 <= worker_count <= MAX_WORKERS:
        raise ValueError(f"Workerzahl muss zwischen 1 und {MAX_WORKERS} liegen.")
    state.update(_empty_optimization_state())
    state["running"] = True
    state["started_at_utc"] = datetime.now(timezone.utc).isoformat()
    state["started_at"] = time.perf_counter()
    state["elapsed_seconds"] = 0.0
    progress_iteration = None
    completed_candidates = set()
    pending_evaluations = {}
    next_to_plot = 1
    iteration_offset = 0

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
            f"Suchrunde {iteration}: "
            f"{len(completed_candidates)}/{total_candidates} Gewichtssätze geprüft"
        )

        # Später fertige Vorgänger geben gepufferte Ergebnisse in Originalreihenfolge frei.
        # So bleibt Kandidat 1 auch für die Abweichungskurve die ursprüngliche Referenz.
        while next_to_plot in pending_evaluations:
            completed_evaluation = pending_evaluations.pop(next_to_plot)
            state["candidate_evaluations"].append({
                "iteration": iteration,
                "candidate": next_to_plot,
                "evaluation": completed_evaluation,
            })
            global_candidate = iteration_offset + next_to_plot
            state["costs"].append(completed_evaluation.mean_global_cost)
            metrics_by_seed = completed_evaluation.metrics_by_seed
            if metrics_by_seed:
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
            next_to_plot += 1

    def worker():
        optimizer = None
        try:
            # Auch die Initialisierung kann fehlschlagen und gehört in diesen Fehlerpfad.
            state["configuration"] = dict(_optimization_configuration(model_file))
            state["configuration"]["includes_policy_comparison"] = False
            optimizer = create_optimizer(model_file, max_workers=worker_count)
            state["phase_seconds"]["initialization"] = (
                time.perf_counter() - state["started_at"]
            )
            state["phase"] = "Referenzwerte mit den ursprünglichen Gewichten berechnen …"
            phase_started_at = time.perf_counter()
            _collect_baseline_metrics(state, optimizer)
            state["phase_seconds"]["baseline"] = time.perf_counter() - phase_started_at
            phase_started_at = time.perf_counter()
            state["result"] = optimizer.optimize_iteratively(
                initial_local_weights=HeuristicWeights(),
                seeds=SEEDS,
                iterations=ITERATIONS,
                initial_local_weight_step_fraction=INITIAL_WEIGHT_STEP,
                exploration_candidate_count=EXPLORATION_CANDIDATES,
                restart_after_no_improvement=RESTART_AFTER_NO_IMPROVEMENT,
                stop_after_no_improvement=STOP_AFTER_NO_IMPROVEMENT,
                progress_callback=progress,
            )
            state["phase_seconds"]["weight_search"] = time.perf_counter() - phase_started_at
        except Exception as error:
            state["error"] = str(error)
        finally:
            shutdown_started_at = time.perf_counter()
            try:
                if optimizer is not None:
                    close_runner = getattr(optimizer.simulation_runner, "close", None)
                    if callable(close_runner):
                        state["phase"] = "Simulationsworker beenden …"
                        close_runner()
            except Exception as error:
                close_error = f"Simulation workers could not be closed: {error}"
                if state["error"]:
                    state["error"] = f"{state['error']}\n{close_error}"
                else:
                    state["error"] = close_error
            finally:
                # Die Gesamtzeit enthält auch das Warten auf die Poolbeendigung.
                state["phase_seconds"]["shutdown"] = time.perf_counter() - shutdown_started_at
                state["elapsed_seconds"] = time.perf_counter() - state["started_at"]
                try:
                    if state["error"] is None:
                        expected_configuration = dict(_optimization_configuration(model_file))
                        expected_configuration["includes_policy_comparison"] = False
                        if state["configuration"] != expected_configuration:
                            raise RuntimeError("Modell, Quellcode oder Einstellungen wurden während des Laufs geändert.")
                        candidate_evaluations = []
                        for item in state["candidate_evaluations"]:
                            candidate_evaluations.append({
                                "iteration": item["iteration"],
                                "candidate": item["candidate"],
                                "evaluation": asdict(item["evaluation"]),
                            })
                        simulation_count = len(state["baseline_metrics"])
                        for item in candidate_evaluations:
                            simulation_count += len(item["evaluation"]["metrics_by_seed"])
                        state["run_report"] = {
                            "execution_mode": "parallel",
                            "max_workers": worker_count,
                            "started_at_utc": state["started_at_utc"],
                            "elapsed_seconds": state["elapsed_seconds"],
                            "phase_seconds": dict(state["phase_seconds"]),
                            "simulation_count": simulation_count,
                            "configuration": state["configuration"],
                            "results": {
                                "baseline_metrics": state["baseline_metrics"],
                                "baseline_reference_values": state["baseline_reference_values"],
                                "candidate_evaluations": candidate_evaluations,
                                "optimization_result": asdict(state["result"]),
                                "benchmark_metrics": state["benchmark_metrics"],
                                "benchmark": state["benchmark"],
                            },
                        }
                        if persist_results:
                            from apps._internal.optimization.optimization_export import build_optimization_export, weights_export

                            export_state = dict(state)
                            export_state["running"] = False
                            folder = SOURCES_DIRECTORY.parent / "rl_runs/optimization" / (
                                datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])
                            folder.mkdir(parents=True, exist_ok=False)
                            for filename, payload in (
                                ("heuristic_weights.json", weights_export(export_state)),
                                ("optimization_report.json", build_optimization_export(export_state)),
                            ):
                                with (folder / filename).open("x", encoding="utf-8") as stream:
                                    json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
                            state["artifact_directory"] = str(folder)
                except Exception as error:
                    state["error"] = str(error)
                finally:
                    state["running"] = False

    try:
        threading.Thread(target=worker, daemon=True).start()
    except Exception as error:
        # Wenn schon der Threadstart scheitert, wurde noch kein Pool angelegt.
        state["error"] = str(error)
        state["elapsed_seconds"] = time.perf_counter() - state["started_at"]
        state["running"] = False


# Der öffentliche Einstieg liegt im Projektordner; Streamlit führt nur die Seite aus.
if __name__ == "__main__" and not st.runtime.exists():
    print("Bitte SpineML über 'python sources/tools/start_web.py' im Projektordner starten.")
    raise SystemExit(1)

from SpineML.Control.HeuristicPolicy.HeuristicPolicyFactory import HeuristicPolicyFactory
from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import (
    GlobalSimulationEvaluation,
    GlobalSimulationWeights,
)
from SpineML.Control.HeuristicPolicy.WeightOptimization.LocalHeuristicWeightOptimizer import LocalHeuristicWeightOptimizer
from SpineML.SimulationExecution.ParallelSimulationRunner import (
    ParallelSimulationRunner,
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
        "artifact_directory": None,
    }


def _streamlit_app():
    from apps._internal.comparison.training_and_comparison_ui import render_control_comparison, render_training_stage
    from apps._internal import factory_catalog
    from apps._internal.comparison import comparison_jobs as comparison_controller
    from apps._internal.training import training_jobs as training_controller
    from apps._internal.optimization.optimization_export import build_optimization_export, weights_export

    st.set_page_config(page_title="SpineML · Optimierung und Steuerungsvergleich", layout="wide")
    st.title("SpineML · Optimierung und Steuerungsvergleich")
    if os.environ.get("SPINEML_WEB_SESSION_ID"):
        st.caption("Verwaltete Sitzung: Schließen des letzten SpineML-Tabs beendet nach etwa 8 Sekunden "
                   "auch laufende Optimierungen, Trainings und Vergleiche. Gespeicherte Dateien bleiben erhalten.")
    root = SOURCES_DIRECTORY.parent
    if "optimization_state" not in st.session_state:
        st.session_state.optimization_state = _empty_optimization_state()
    state = st.session_state.optimization_state
    try:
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
    except (OSError, ValueError, RuntimeError) as error:
        training_jobs = comparison_jobs = []
        training_busy = comparison_busy = True
        st.warning(f"Der Status eines laufenden Auftrags ist nicht geklärt: {error}")
    examples = factory_catalog.discover_examples(project_root=root)
    if not examples:
        st.error("Keine unterstützte Beispiel-Fabrikkonfiguration gefunden.")
        return
    example_by_path = {}
    for example in examples:
        path = Path(example["path"]).resolve()
        example_by_path[path] = example
    example_paths = list(example_by_path)
    active_factory = None
    for job in training_jobs + comparison_jobs:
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
    def example_label(path):
        return example_by_path[path]["label"]

    selected_model_path = st.selectbox(
        "Fabrikkonfiguration auswählen", options=example_paths, index=None,
        format_func=example_label, key="selected_factory",
        disabled=state.get("running", False) or training_busy or comparison_busy,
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
    description = example_by_path[selected_model_path].get("description")
    if description:
        st.caption(description)
    st.caption("Ein Werkzeug für austauschbare und optimierbare Steuerungen von SpineML-Fabriken. "
               f"Ablauf für {selected_model_path.name}: Heuristik optimieren und Netz prüfen oder trainieren – "
               "in beliebiger Reihenfolge, aber nicht gleichzeitig. Sind beide fertig, wird der Steuerungsvergleich freigegeben.")
    with st.expander("Was ist allgemein – und was gehört zum Beispiel?"):
        st.write("Die Schnittstelle zwischen Simulationskern und Steuerung sowie die Optimierung und Auswertung "
                 "sind für Fabriken im unterstützten SpineML-Modellschema wiederverwendbar. "
                 "Die Heuristikgewichte werden für die jeweilige Fabrikkonfiguration optimiert.")
        st.write("Ein neuronales Netz gilt nur für die geprüfte Fabrikkonfiguration und Bewertungsgrundlage. "
                 "Ein passendes fertig trainiertes Netz wird wiederverwendet; andernfalls kann ein neues trainiert werden. "
                 "Automatische Übertragbarkeit auf beliebige Layouts ist nicht nachgewiesen. Optimiert wird die Steuerung, nicht die Geometrie.")
    st.header("1 · Heuristische Optimierung")
    st.caption("Die Simulationen der Gewichtssuche laufen in getrennten parallelen Worker-Prozessen.")
    optimization_workers = st.number_input(
        "Parallele CPU-Worker für die Gewichtssuche", min_value=1, max_value=MAX_WORKERS,
        value=min(4, MAX_WORKERS), step=1, disabled=state["running"] or training_busy or comparison_busy,
        key="optimization_worker_count")
    execution_description = f"bis zu {optimization_workers} Simulationen gleichzeitig"
    st.caption(f"Fabrik: {selected_model_path.name} · {execution_description}. "
               "Jeder Worker simuliert einen Gewichtssatz mit einem Simulations-Seed.")
    if comparison_busy or training_busy:
        st.info("Während eines laufenden oder ungeklärten Trainings oder Vergleichs bleibt die Fabrikauswahl gesperrt.")
    if training_busy and not comparison_busy:
        st.info("Das Netztraining läuft oder sein Status ist noch nicht geklärt. "
                "Die Heuristikoptimierung ist deshalb gesperrt, damit beide nicht um CPU-Ressourcen konkurrieren.")
    elapsed_display = st.empty()
    st.button(
        "Gewichtsoptimierung starten",
        disabled=state["running"] or training_busy or comparison_busy,
        on_click=_start_optimization,
        args=(state, str(selected_model_path)),
        kwargs={"max_workers": int(optimization_workers), "persist_results": True},
    )

    if state["running"]:
        # Refresh only this progress block; do not block access to the NN controls below.
        @st.fragment(run_every=1)
        def optimization_progress():
            if not state["running"]:
                st.rerun()  # Refresh saved weights and comparison readiness after completion.
                return
            if state.get("started_at") is not None:
                st.caption(
                    f"Laufzeit: {time.perf_counter() - state['started_at']:.1f} Sekunden"
                )
            status_message = state["phase"]
            if not status_message:
                status_message = "Gewichtssätze werden geprüft …"
            st.info(status_message)
            st.write(f"Suchrunde: {state['iteration']}")
            candidate_number = state["candidate"]
            total_candidates = state["total_candidates"]
            if not total_candidates:
                total_candidates = "?"
            st.write(
                f"Fertige Gewichtssätze: {candidate_number} / {total_candidates}"
            )
            if state["total_candidates"]:
                st.progress(
                    state["candidate"] / state["total_candidates"]
                )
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
                st.caption(
                    f"Letzter mittlerer Kostenwert: "
                    f"{state['costs'][-1]:.2f}"
                )
            elif state["candidate"]:
                st.caption(
                    "Fertige Ergebnisse werden in der Reihenfolge der Gewichtssätze angezeigt."
                )
            else:
                st.caption("Noch kein Gewichtssatz vollständig geprüft.")

        optimization_progress()

    st.header("2 · Ergebnisse und Gewichte speichern")
    if state.get("elapsed_seconds") is not None and not state["running"]:
        elapsed_display.caption(
            f"Gesamtlaufzeit: {state['elapsed_seconds']:.1f} Sekunden "
            "(einschließlich Beenden der Worker)"
        )
    if state["error"]:
        st.error(state["error"])
    elif state["result"] is not None and state.get("run_report") is not None:
        st.success("Heuristikoptimierung abgeschlossen")
        global_costs_per_candidate(state["costs"])
        st.subheader("Mittlere Kennzahlen je Gewichtssatz")
        mean_metrics_per_candidate(state["metrics"])
        st.subheader("Abweichung vom ersten Gewichtssatz")
        metric_deviation_from_candidate_1(state["metrics"])
        st.write("Beste Heuristikgewichte", state["result"].best_weights)
        st.write(
            "Bester mittlerer globaler Kostenwert der Gewichtssuche",
            state["result"].best_mean_global_cost,
        )
        st.write(
            "Zeitreferenzwerte der Gewichtssuche",
            state["baseline_reference_values"],
        )
        try:
            saved_weights = weights_export(state)
            saved_results = build_optimization_export(state)
        except (TypeError, ValueError, KeyError) as error:
            st.warning(f"Das Ergebnis ist noch nicht vollständig exportierbar: {error}")
        else:
            st.caption("Die JSON-Datei enthält die tatsächlich optimierten Heuristikgewichte "
                       "mit ihrer Herkunft, keine neuronalen Netzgewichte.")
            if state.get("artifact_directory"):
                st.success("Gewichte und vollständiger Bericht wurden auf diesem PC gespeichert.")
                st.code(state["artifact_directory"], language=None)
            st.caption("Der gemeinsame Vergleich unten übernimmt diese Gewichte direkt; "
                       "ein erneutes Hochladen der gerade berechneten JSON-Datei ist nicht nötig.")
            st.download_button(
                "Optimierte Gewichte speichern (JSON)",
                data=json.dumps(saved_weights, ensure_ascii=False, indent=2, allow_nan=False),
                file_name=f"heuristic_weights_{selected_model_path.stem}.json",
                mime="application/json", key="optimization_weights_download",
            )
            st.download_button(
                "Optimierungsergebnisse speichern (JSON)",
                data=json.dumps(saved_results, ensure_ascii=False, indent=2, allow_nan=False),
                file_name=f"heuristic_results_{selected_model_path.stem}.json",
                mime="application/json", key="optimization_results_download",
            )
    elif not state["running"] and not state["error"]:
        cached_weights, cached_path = factory_catalog.reuse_saved_weights(
            selected_model_path, project_root=root, global_weights=global_weights)
        if cached_weights is not None:
            st.success("Passende gespeicherte Heuristikgewichte wurden wiedergefunden.")
            st.write("Gespeicherte Heuristikgewichte", cached_weights["best_weights"])
            st.caption(f"Datei: {cached_path}. Diese Gewichte werden für die weiteren Schritte wiederverwendet.")
            st.download_button("Gespeicherte Heuristikgewichte (JSON)",
                               json.dumps(cached_weights, ensure_ascii=False, indent=2, allow_nan=False),
                               file_name=f"heuristic_weights_{selected_model_path.stem}.json", mime="application/json",
                               key="cached_optimization_weights_download")
            cached_report = Path(cached_path).with_name("optimization_report.json")
            if cached_report.is_file():
                st.download_button("Gespeicherten Optimierungsbericht herunterladen (JSON)", cached_report.read_bytes(),
                                   file_name=f"heuristic_results_{selected_model_path.stem}.json", mime="application/json",
                                   key="cached_optimization_report_download")
        else:
            st.info("Nach einer abgeschlossenen Optimierung erscheinen hier die Ergebnisse "
                    "und die Downloads für Gewichte und vollständigen Bericht.")

    st.header("3 · Passendes neuronales Netz")
    trained_model = render_training_stage(selected_model_path, optimization_state=state,
                                          cpu_workers=int(optimization_workers), global_weights=global_weights)
    st.header("4 · Steuerungsvergleich")
    comparison_report = os.environ.get("SPINEML_COMPARISON_REPORT")
    report_path = None
    if comparison_report:
        report_path = Path(comparison_report)
    render_control_comparison(report_path,
                              model_file=selected_model_path, optimization_state=state,
                              cpu_workers=int(optimization_workers), trained_model=trained_model,
                              global_weights=global_weights)


if __name__ == "__main__" and st.runtime.exists():
    _streamlit_app()
