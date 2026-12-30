"""Liest Suchsicherungen; das Lesen startet weder Pool noch Simulation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import stat

from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
from SpineML.Control.HeuristicPolicy.WeightOptimization.LocalHeuristicWeightOptimizer import WeightEvaluation
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics
from SpineML.SimulationExecution.FactoryIdentity import model_file_matches


_SETTING_NAMES = ("max_workers", "seeds", "iterations", "initial_weight_step", "exploration_candidates",
                 "restart_after_no_improvement", "stop_after_no_improvement", "search_seed")


def evaluation_from_dict(value):
    """Wandelt nur eine gespeicherte Bewertung zurück in ihre Datenklasse."""
    if not isinstance(value, dict):
        raise ValueError("Die gespeicherte Kandidatenbewertung fehlt.")
    return WeightEvaluation(weights=HeuristicWeights(**value["weights"]),
        objective_values=tuple(value["objective_values"]), mean_global_cost=value["mean_global_cost"],
        metrics_by_seed=tuple(GlobalSimulationMetrics(**item) for item in value["metrics_by_seed"]))


def _read_json(path):
    for component in reversed((path, *path.parents)):
        info = component.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("Eine Suchsicherung darf keine Verknüpfung sein.")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Eine Suchsicherung muss ein JSON-Objekt enthalten.")
    json.dumps(value, allow_nan=False)
    return value


def simulation_source_hash(project_root):
    """Fingerabdruck der Simulations- und Steuerungsdateien, ohne Webtexte."""
    sources = Path(project_root) / "sources"
    digest = hashlib.sha256()
    for path in sorted((sources / "SpineML").rglob("*.py")):
        digest.update(str(path.relative_to(sources)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _settings(configuration, saved=None):
    result = {}
    for name in _SETTING_NAMES:
        value = (saved or {}).get(name, configuration.get(name))
        if value is None:
            raise ValueError(f"Die gespeicherte Sucheinstellung {name} fehlt.")
        result[name] = deepcopy(value)
    for name in ("max_workers", "iterations", "restart_after_no_improvement", "stop_after_no_improvement"):
        if type(result[name]) is not int or result[name] < 1:
            raise ValueError(f"Ungültige Sucheinstellung {name}.")
    seeds = result["seeds"]
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)):
        raise ValueError("Die gespeicherten Simulations-Seeds sind ungültig.")
    if type(result["exploration_candidates"]) is not int or result["exploration_candidates"] < 0:
        raise ValueError("Die gespeicherte Zahl der Zufallssätze ist ungültig.")
    if type(result["search_seed"]) is not int or not 0 <= result["search_seed"] < 2**32:
        raise ValueError("Der gespeicherte Such-Seed ist ungültig.")
    step = result["initial_weight_step"]
    if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or not 0 < step <= 1:
        raise ValueError("Die gespeicherte Schrittweite ist ungültig.")
    return result


def read_optimization_resume(report_file, model_file, *, project_root=None, global_weights=None,
                             additional_iterations=None):
    """Bereitet genau einen gespeicherten Lauf vor; führt keine Berechnung aus.

    Neue Sicherungen enthalten jeden abgeschlossenen Kandidaten-Seed-Lauf.
    Ältere Berichte erlauben nur neue Suchrunden ab ihrem besten Gewichtssatz.
    """
    root = Path(project_root or Path(__file__).resolve().parents[4]).resolve()
    path = Path(report_file)
    if not path.is_absolute():
        path = root / path
    path = Path(os.path.abspath(path))
    if path.name != "optimization_report.json" or path.parent.parent != root / "rl_runs/optimization":
        raise ValueError("Nur ein gespeicherter Optimierungsbericht dieses Projekts kann fortgesetzt werden.")
    report = _read_json(path)
    checkpoint_file = path.with_name("optimization_checkpoint.json")
    checkpoint = _read_json(checkpoint_file) if checkpoint_file.exists() else None
    provenance = report.get("provenance") or {}
    run_report = report.get("run_report") or {}
    if not isinstance(provenance, dict) or not isinstance(run_report, dict):
        raise ValueError("Der gespeicherte Optimierungsbericht ist ungültig.")
    results = run_report.get("results") or {}
    if not isinstance(results, dict):
        raise ValueError("Der gespeicherte Optimierungsbericht enthält keine gültigen Ergebnisse.")
    configuration = ((checkpoint or {}).get("configuration") or provenance.get("configuration")
                     or run_report.get("configuration") or report.get("configuration"))
    if not isinstance(configuration, dict) or not model_file_matches(model_file, configuration.get("model_sha256")):
        raise ValueError("Dieser Suchlauf gehört nicht zur ausgewählten Fabrik.")
    if global_weights is not None and configuration.get("global_weights") != global_weights:
        raise ValueError("Der Suchlauf verwendet andere globale Bewertungsgewichte.")
    saved_settings = deepcopy((checkpoint or {}).get("settings") or {})
    if not isinstance(saved_settings, dict):
        raise ValueError("Die gespeicherten Sucheinstellungen sind ungültig.")
    if checkpoint is None:
        # Frühere Berichte speicherten die Workerzahl neben der Konfiguration.
        saved_settings.setdefault("max_workers", run_report.get("max_workers", provenance.get("max_workers")))
        # Eine neue Suche benötigt einen neuen festen Startwert, keinen rekonstruierten RNG-Stand.
        saved_settings.setdefault("search_seed", configuration.get("search_seed", 0))
    settings = _settings(configuration, saved_settings)
    if additional_iterations is not None and (type(additional_iterations) is not int or additional_iterations < 0):
        raise ValueError("Zusätzliche Suchrunden müssen eine nichtnegative ganze Zahl sein.")
    baseline_metrics = ((checkpoint or {}).get("baseline_metrics") or results.get("baseline_metrics")
                        or report.get("baseline_metrics") or [])
    references = ((checkpoint or {}).get("baseline_reference_values")
                  or provenance.get("baseline_reference_values") or results.get("baseline_reference_values") or {})
    state = (checkpoint or {}).get("search_state")
    if state is not None and not isinstance(state, dict):
        raise ValueError("Die gespeicherte Suchsicherung ist ungültig.")
    if additional_iterations == 0:
        if checkpoint is not None and (state is None or not state.get("finished")):
            additional_iterations = None
        else:
            raise ValueError("Zusätzliche Suchrunden größer als 0 sind für diesen abgeschlossenen oder älteren Lauf nötig.")
    data = {"settings": settings, "configuration": deepcopy(configuration),
            "baseline_metrics": deepcopy(baseline_metrics), "baseline_reference_values": deepcopy(references),
            "baseline_seed_metrics": deepcopy((checkpoint or {}).get("baseline_seed_metrics") or {}),
            "resume_state": None, "history": [],
            "initial_local_weights": asdict(HeuristicWeights(**configuration.get("initial_weights", {}))),
            "source_report": str(path), "mode": "preparation",
            "reason": "Noch kein gesicherter Suchstand: Die Vorbereitung startet mit den gespeicherten Einstellungen erneut."}
    if checkpoint is not None:
        if checkpoint.get("format_version") != 1:
            raise ValueError("Die Version der Suchsicherung wird nicht unterstützt.")
        expected_core = configuration.get("simulation_source_sha256")
        if not expected_core or simulation_source_hash(root) != expected_core:
            raise ValueError("Simulations- oder Steuerungscode wurde seit der Sicherung geändert. Diese Suche kann nicht unverändert fortgesetzt werden.")
        if state is None:
            if additional_iterations is not None:
                settings["iterations"] += additional_iterations
            return data
        if not isinstance(state, dict) or state.get("format_version") != 1:
            raise ValueError("Die gespeicherte Suchsicherung ist ungültig.")
        if not references or not baseline_metrics:
            raise ValueError("Für die Suchsicherung fehlen die festen Referenzwerte.")
        fixed = state.get("settings") or {}
        if (fixed.get("seeds") != settings["seeds"] or fixed.get("global_weights") != configuration.get("global_weights")
                or fixed.get("baseline_reference_values") != references):
            raise ValueError("Suchsicherung und Bewertungsbedingungen passen nicht zusammen.")
        if state.get("finished") and state.get("stop_reason") != "no_improvement":
            if additional_iterations is None:
                raise ValueError("Die gespeicherten Suchrunden sind abgeschlossen. Für weitere Suche zusätzliche Suchrunden angeben.")
            settings["iterations"] = max(state["iteration"] - 1, settings["iterations"]) + additional_iterations
        elif additional_iterations is not None and not state.get("finished"):
            settings["iterations"] += additional_iterations
        if state.get("stop_reason") != "no_improvement":
            data.update(mode="resume", reason="Die Suche setzt ihren gesicherten Stand fort; fertige Seed-Läufe werden übernommen.",
                        resume_state=deepcopy(state), history=deepcopy(state.get("history") or []),
                        initial_local_weights=deepcopy(fixed["initial_weights"]))
            return data
        saved_best = state.get("best_evaluation")
    else:
        saved_best = results.get("optimization_result") or report.get("optimization_result") or {}
        saved_best = saved_best.get("best_evaluation") or saved_best
    if not isinstance(saved_best, dict) or not isinstance(saved_best.get("weights", saved_best.get("best_weights")), dict):
        raise ValueError("Dieser ältere Lauf enthält weder eine Suchsicherung noch einen besten Gewichtssatz.")
    initial = HeuristicWeights(**saved_best.get("weights", saved_best.get("best_weights")))
    if not references or not baseline_metrics:
        raise ValueError("Für zusätzliche Suchrunden fehlen die gespeicherten Referenzläufe.")
    if additional_iterations is not None:
        settings["iterations"] = additional_iterations
    data.update(mode="new_rounds", initial_local_weights=asdict(initial),
        reason="Neue Suchrunden ab dem gespeicherten besten Gewichtssatz. Ohne vollständige Suchsicherung beginnen Schrittweite, Suchzufall und Zähler neu.")
    return data
