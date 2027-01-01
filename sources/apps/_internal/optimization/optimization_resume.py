"""Liest Suchsicherungen; das Lesen startet weder Pool noch Simulation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, fields
import ast
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import stat
import subprocess

from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
from SpineML.Control.HeuristicPolicy.WeightOptimization.LocalHeuristicWeightOptimizer import WeightEvaluation
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics
from SpineML.SimulationExecution.FactoryIdentity import model_file_matches


_ALGORITHM = "one_plus_one_es"
_SETTING_NAMES = ("max_workers", "seeds", "iterations", "initial_weight_step",
                 "restart_after_no_improvement", "max_restarts", "max_simulation_time", "search_seed")
_FIXED_WEIGHT_NAMES = {"complete_job_weight", "wait_action_weight", "wait_defect_job_weight",
                       "deadline_missed_wait_penalty_weight"}


def _saved_weights(value, initial=None):
    names = {item.name for item in fields(HeuristicWeights)}
    if (not isinstance(value, dict) or set(value) != names
            or any(isinstance(item, bool) or not isinstance(item, (int, float))
                   or not math.isfinite(item) or not 1e-6 <= item <= 1 for item in value.values())):
        raise ValueError("Die Suchsicherung enthält keinen vollständigen gültigen ES-Gewichtssatz.")
    if initial is not None and any(value[name] != initial[name] for name in _FIXED_WEIGHT_NAMES):
        raise ValueError("Die Suchsicherung verändert ein festes lokales Gewicht.")
    return deepcopy(value)


def _tuple_state(value):
    return tuple(_tuple_state(item) for item in value) if isinstance(value, (list, tuple)) else value


def evaluation_from_dict(value, initial_weights=None):
    """Wandelt nur eine gespeicherte Bewertung zurück in ihre Datenklasse."""
    if not isinstance(value, dict):
        raise ValueError("Die gespeicherte Kandidatenbewertung fehlt.")
    valid = value.get("valid", True)
    if not isinstance(valid, bool):
        raise ValueError("Die Gültigkeit der gespeicherten Kandidatenbewertung ist ungültig.")
    reason = value.get("failure_reason")
    if reason is not None and not isinstance(reason, str):
        raise ValueError("Der gespeicherte Fehlergrund ist ungültig.")
    objectives = value.get("objective_values")
    if objectives is not None:
        if not isinstance(objectives, (list, tuple)):
            raise ValueError("Die gespeicherten Bewertungszahlen sind ungültig.")
        objectives = tuple(objectives)
    cost = value.get("mean_global_cost")
    numbers = (() if objectives is None else objectives) + (() if cost is None else (cost,))
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item)
           for item in numbers if item is not None) or (valid and
           (objectives is None or cost is None or any(item is None for item in objectives))):
        raise ValueError("Die gespeicherten Bewertungszahlen sind ungültig.")
    metrics = value.get("metrics_by_seed", [])
    if not isinstance(metrics, (list, tuple)) or not all(isinstance(item, dict) for item in metrics):
        raise ValueError("Die gespeicherten Seed-Kennzahlen sind ungültig.")
    weights = value["weights"]
    if initial_weights is not None:
        weights = _saved_weights(weights, initial_weights)
    return WeightEvaluation(weights=HeuristicWeights(**weights),
        objective_values=objectives, mean_global_cost=cost,
        metrics_by_seed=tuple(GlobalSimulationMetrics(**item) for item in metrics),
        valid=valid, failure_reason=reason)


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


_POOL_FILE = "SpineML/SimulationExecution/ParallelSimulationRunner.py"
_WORKER_NAMES = {"SimulationRunRequest", "SimulationRunResult",
                 "_initialize_simulation_worker", "_execute_simulation_request"}


def _code_hash(source, *, worker_only=False):
    tree = ast.parse(source)
    if worker_only:
        # Poolstart, Stoppen und Callback-Reihenfolge sind Organisation. Die
        # tatsächliche Fallberechnung und ihre verwendeten Imports bleiben geprüft.
        technical_names = {"ParallelSimulationRunner", "SimulationStoppedError", "SimulationCleanupError",
                           "_terminate_owned_pool_workers", "_IS_WINDOWS", "_STOP_POLL_SECONDS", "_STOP_CLEANUP_SECONDS"}
        technical_imports = {"multiprocessing", "subprocess", "threading", "Path", "Iterable"}
        nodes = []
        found = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                if node.name in _WORKER_NAMES:
                    found.add(node.name)
                if node.name not in technical_names:
                    nodes.append(node)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.ImportFrom) and node.module == "concurrent.futures":
                    continue
                names = [name for name in node.names if (name.asname or name.name.split(".")[0]) not in technical_imports]
                if names:
                    node.names = names
                    nodes.append(node)
            elif isinstance(node, ast.Assign) and all(isinstance(target, ast.Name) and target.id in technical_names for target in node.targets):
                continue
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in technical_names:
                continue
            else:
                nodes.append(node)
        if found != _WORKER_NAMES:
            raise ValueError("Die Berechnung des Simulationsworkers ist nicht vollständig prüfbar.")
        tree.body = nodes
    # Kommentare und Zeilenumbrüche sind nicht Teil des AST. Auch reine
    # Dokumentation soll einen gespeicherten Lern-/Suchstand nicht ungültig machen.
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()


def simulation_evaluation_hashes(project_root):
    """Prüft Fachcode getrennt von Webtexten und der Poolverwaltung."""
    sources = Path(project_root) / "sources"
    result = {}
    for path in sorted((sources / "SpineML").rglob("*.py")):
        name = path.relative_to(sources).as_posix()
        result[name] = _code_hash(path.read_text(encoding="utf-8-sig"), worker_only=name == _POOL_FILE)
    return result


@lru_cache(maxsize=32)
def _old_pool_source(root, revision):
    return subprocess.check_output(["git", "show", revision + ":sources/" + _POOL_FILE],
                                   cwd=root, stderr=subprocess.DEVNULL, timeout=5)


def _legacy_pool_compatible(project_root, expected):
    """Alte Gesamtsicherung nur bei nachweislich identischen übrigen Dateien lesen."""
    root = Path(project_root)
    sources = root / "sources"
    files = [(path.relative_to(sources), path.read_bytes())
             for path in sorted((sources / "SpineML").rglob("*.py"))]
    current_worker = _code_hash((sources / _POOL_FILE).read_text(encoding="utf-8-sig"), worker_only=True)
    try:
        revisions = subprocess.check_output(
            ["git", "log", "-8", "--format=%H", "--", "sources/" + _POOL_FILE],
            cwd=root, stderr=subprocess.DEVNULL, timeout=5).decode().splitlines()
        for revision in revisions:
            if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
                continue
            old = _old_pool_source(str(root), revision)
            if _code_hash(old.decode("utf-8-sig"), worker_only=True) != current_worker:
                continue
            normalized = old.replace(b"\r\n", b"\n")
            for pool_bytes in (old, normalized, normalized.replace(b"\n", b"\r\n")):
                digest = hashlib.sha256()
                for name, content in files:
                    digest.update(str(name).encode("utf-8"))
                    digest.update(b"\0")
                    digest.update(pool_bytes if name.as_posix() == _POOL_FILE else content)
                    digest.update(b"\0")
                if digest.hexdigest() == expected:
                    return True
    except (OSError, UnicodeError, SyntaxError, ValueError, subprocess.SubprocessError):
        pass
    return False


def _check_source(configuration, root):
    saved = configuration.get("evaluation_source_hashes")
    if saved is not None:
        if configuration.get("evaluation_source_version") != 1 or not isinstance(saved, dict):
            raise ValueError("Die gespeicherte Fachcode-Prüfung wird nicht unterstützt.")
        current = simulation_evaluation_hashes(root)
        changed = sorted(name for name in set(saved) | set(current) if saved.get(name) != current.get(name))
        if changed:
            names = ", ".join(Path(name).name for name in changed[:3])
            raise ValueError("Simulations- oder Bewertungslogik geändert: " + names + ". Der alte Suchstand ist nicht kompatibel.")
        return ""
    expected = configuration.get("simulation_source_sha256")
    if expected and simulation_source_hash(root) == expected:
        return ""
    if expected and _legacy_pool_compatible(root, expected):
        return "Technische Pooländerung geprüft: Simulation, Bewertung und Worker-Berechnung sind unverändert."
    raise ValueError("Der alte Programmstand kann nicht als kompatibel bestätigt werden. Die gespeicherten Ergebnisse bleiben erhalten; eine neue Gewichtssuche ist nötig.")


def _settings(configuration, saved=None):
    result = {}
    for name in _SETTING_NAMES:
        value = (saved or {}).get(name, configuration.get(name))
        if value is None:
            raise ValueError(f"Die gespeicherte Sucheinstellung {name} fehlt.")
        result[name] = deepcopy(value)
    for name in ("max_workers", "iterations", "restart_after_no_improvement"):
        if type(result[name]) is not int or result[name] < 1:
            raise ValueError(f"Ungültige Sucheinstellung {name}.")
    seeds = result["seeds"]
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Die gespeicherten Simulations-Seeds sind ungültig.")
    if type(result["max_restarts"]) is not int or result["max_restarts"] < 0:
        raise ValueError("Die gespeicherte maximale Zahl der Neustarts ist ungültig.")
    if type(result["search_seed"]) is not int or not 0 <= result["search_seed"] < 2**32:
        raise ValueError("Der gespeicherte Such-Seed ist ungültig.")
    step = result["initial_weight_step"]
    if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or not 1e-6 <= step <= 1:
        raise ValueError("Die gespeicherte Schrittweite ist ungültig.")
    limit = result["max_simulation_time"]
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("Die gespeicherte maximale Simulationszeit ist ungültig.")
    return result


def read_optimization_resume(report_file, model_file, *, project_root=None, global_weights=None,
                             additional_iterations=None):
    """Bereitet genau einen gespeicherten Lauf vor; führt keine Berechnung aus.

    Nur Format 2 enthält den vollständigen Zustand der (1+1)-ES. Historische
    Ergebnisse bleiben lesbar und anwendbar, werden aber nicht als ES fortgesetzt.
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
    if checkpoint is None or checkpoint.get("format_version") != 2:
        raise ValueError("Dieser ältere Suchlauf enthält keine (1+1)-ES-Sicherung im Format 2 und kann nicht fortgesetzt werden. Gespeicherte Ergebnisse bleiben ansehbar und anwendbar.")
    provenance = report.get("provenance") or {}
    run_report = report.get("run_report") or {}
    if not isinstance(provenance, dict) or not isinstance(run_report, dict):
        raise ValueError("Der gespeicherte Optimierungsbericht ist ungültig.")
    results = run_report.get("results") or {}
    if not isinstance(results, dict):
        raise ValueError("Der gespeicherte Optimierungsbericht enthält keine gültigen Ergebnisse.")
    configuration = (checkpoint.get("configuration") or provenance.get("configuration")
                     or run_report.get("configuration") or report.get("configuration"))
    if not isinstance(configuration, dict) or not model_file_matches(model_file, configuration.get("model_sha256")):
        raise ValueError("Dieser Suchlauf gehört nicht zur ausgewählten Fabrik.")
    if configuration.get("algorithm") != _ALGORITHM:
        raise ValueError("Die Suchsicherung gehört nicht zur (1+1)-ES. Gespeicherte Ergebnisse bleiben ansehbar und anwendbar.")
    if global_weights is not None and configuration.get("global_weights") != global_weights:
        raise ValueError("Der Suchlauf verwendet andere globale Bewertungsgewichte.")
    saved_settings = deepcopy(checkpoint.get("settings") or {})
    if not isinstance(saved_settings, dict):
        raise ValueError("Die gespeicherten Sucheinstellungen sind ungültig.")
    settings = _settings(configuration, saved_settings)
    if any(name in saved_settings and name in configuration and saved_settings[name] != configuration[name]
           for name in _SETTING_NAMES):
        raise ValueError("Suchsicherung und gespeicherte Sucheinstellungen passen nicht zusammen.")
    if additional_iterations is not None and (type(additional_iterations) is not int or additional_iterations < 0):
        raise ValueError("Zusätzliche Kandidatenbewertungen müssen eine nichtnegative ganze Zahl sein.")
    baseline_metrics = (checkpoint.get("baseline_metrics") or results.get("baseline_metrics")
                        or report.get("baseline_metrics") or [])
    references = (checkpoint.get("baseline_reference_values")
                  or provenance.get("baseline_reference_values") or results.get("baseline_reference_values") or {})
    if (not isinstance(baseline_metrics, list) or not all(isinstance(item, dict) for item in baseline_metrics)
            or not isinstance(references, dict)):
        raise ValueError("Die gespeicherten Referenzläufe sind ungültig.")
    state = checkpoint.get("search_state")
    if state is not None and not isinstance(state, dict):
        raise ValueError("Die gespeicherte Suchsicherung ist ungültig.")
    if additional_iterations == 0:
        additional_iterations = None
    initial_weights = _saved_weights(configuration.get("initial_weights"))
    data = {"settings": settings, "configuration": deepcopy(configuration),
            "baseline_metrics": deepcopy(baseline_metrics), "baseline_reference_values": deepcopy(references),
            "baseline_seed_metrics": deepcopy(checkpoint.get("baseline_seed_metrics") or {}),
            "resume_state": None, "history": [],
            "initial_local_weights": asdict(HeuristicWeights(**initial_weights)),
            "source_report": str(path), "mode": "preparation",
            "started_at_utc": checkpoint.get("started_at_utc") or run_report.get("started_at_utc"),
            "elapsed_seconds": checkpoint.get("elapsed_seconds", run_report.get("elapsed_seconds", 0)),
            "phase_seconds": deepcopy(run_report.get("phase_seconds") or {}),
            "continued_from": run_report.get("continued_from"),
            "continuation_mode": run_report.get("continuation_mode"),
            "reason": "Noch kein gesicherter Suchstand: Die Vorbereitung startet mit den gespeicherten Einstellungen erneut."}
    elapsed = data["elapsed_seconds"]
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Die gespeicherte Laufzeit ist ungültig.")
    phases = data["phase_seconds"]
    if not isinstance(phases, dict) or any(isinstance(value, bool) or not isinstance(value, (int, float))
                                          or not math.isfinite(value) or value < 0 for value in phases.values()):
        raise ValueError("Die gespeicherten Phasenlaufzeiten sind ungültig.")
    if data["started_at_utc"] is not None and not isinstance(data["started_at_utc"], str):
        raise ValueError("Der gespeicherte Startzeitpunkt ist ungültig.")
    previous = data["continued_from"]
    if previous is not None:
        if not isinstance(previous, str) or not previous:
            raise ValueError("Der Verweis auf den früheren Suchstand ist ungültig.")
        previous_path = Path(previous)
        data["continued_from"] = str((previous_path if previous_path.is_absolute() else root / previous_path).resolve())
    if data["continuation_mode"] not in (None, "new_rounds"):
        raise ValueError("Die gespeicherte Fortsetzungsart ist ungültig.")
    data["compatibility_note"] = _check_source(configuration, root)
    if state is None:
        if additional_iterations is not None:
            settings["iterations"] += additional_iterations
        return data
    if state.get("format_version") != 2 or state.get("algorithm") != _ALGORITHM:
        raise ValueError("Die gespeicherte Suchsicherung ist keine (1+1)-ES-Sicherung im Format 2.")
    required = {"iteration", "target_iterations", "current_weights", "current_evaluation", "step",
                "best_evaluation", "best_memory", "restart_count", "no_improvement_count", "candidates",
                "seed_metrics", "history", "rng_state", "finished", "stop_reason", "candidate_kind"}
    if not required.issubset(state):
        raise ValueError("Die gespeicherte ES-Suchsicherung ist unvollständig.")
    if not references or len(baseline_metrics) != len(settings["seeds"]):
        raise ValueError("Für die Suchsicherung fehlen die festen Referenzwerte oder vollständige Referenzläufe.")
    fixed = state.get("settings")
    expected = {"seeds": settings["seeds"], "initial_weights": data["initial_local_weights"],
                "initial_step": settings["initial_weight_step"],
                "restart_after_no_improvement": settings["restart_after_no_improvement"],
                "max_restarts": settings["max_restarts"], "max_simulation_time": settings["max_simulation_time"],
                "search_seed": settings["search_seed"], "global_weights": configuration.get("global_weights"),
                "baseline_reference_values": references,
                "active_weight_names": [item.name for item in fields(HeuristicWeights)
                                        if item.name not in _FIXED_WEIGHT_NAMES]}
    if not isinstance(fixed, dict) or fixed != expected:
        raise ValueError("Suchsicherung und ES-Einstellungen oder Bewertungsbedingungen passen nicht zusammen.")
    iteration = state.get("iteration")
    target = state.get("target_iterations")
    if (type(iteration) is not int or type(target) is not int or target < 1
            or not 1 <= iteration <= target + 1 or target > settings["iterations"]):
        raise ValueError("Der gespeicherte Kandidatenindex passt nicht zum Bewertungsbudget.")
    if not isinstance(state.get("finished"), bool):
        raise ValueError("Der gespeicherte Abschlussstatus ist ungültig.")
    history = state.get("history")
    if (not isinstance(history, list)
            or any(not isinstance(item, dict) or type(item.get("iteration")) is not int
                   or item["iteration"] != index or item.get("candidate") != 1
                   or not isinstance(item.get("evaluation"), dict)
                   for index, item in enumerate(history, 1))
            or len(history) != iteration - 1):
        raise ValueError("Der gespeicherte ES-Kandidatenverlauf ist ungültig.")
    _saved_weights(state["current_weights"], initial_weights)
    step = state["step"]
    if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or not 1e-6 <= step <= 1:
        raise ValueError("Die gespeicherte ES-Schrittweite ist ungültig.")
    if (any(type(state[name]) is not int or state[name] < 0 for name in ("restart_count", "no_improvement_count"))
            or state["restart_count"] > settings["max_restarts"]
            or state["candidate_kind"] not in ("initial", "mutation", "restart")):
        raise ValueError("Die gespeicherten ES-Zähler oder der Kandidatentyp sind ungültig.")
    candidates, matrix = state["candidates"], state["seed_metrics"]
    if (not isinstance(candidates, list) or not isinstance(matrix, list)
            or len(candidates) > 1 or len(matrix) != len(candidates)):
        raise ValueError("Die Suchsicherung muss null oder einen offenen ES-Kandidaten enthalten.")
    if candidates:
        _saved_weights(candidates[0], initial_weights)
        if (iteration > settings["iterations"] or not isinstance(matrix[0], list)
                or len(matrix[0]) != len(settings["seeds"])
                or any(item is not None and not isinstance(item, dict) for item in matrix[0])):
            raise ValueError("Die gespeicherten Seed-Ergebnisse passen nicht zum ES-Kandidaten.")
    if not isinstance(state["best_memory"], list):
        raise ValueError("Das gespeicherte Verbesserungs-Memory ist ungültig.")
    for item in history:
        evaluation_from_dict(item["evaluation"], initial_weights)
    memory = [evaluation_from_dict(saved, initial_weights) for saved in state["best_memory"]]
    if state["best_evaluation"] is not None:
        evaluation_from_dict(state["best_evaluation"], initial_weights)
    if (any(not item.valid for item in memory)
            or any(right.mean_global_cost >= left.mean_global_cost for left, right in zip(memory, memory[1:]))
            or (state["best_memory"][-1] if memory else None) != state["best_evaluation"]):
        raise ValueError("Das gespeicherte Verbesserungs-Memory passt nicht zum gültigen Bestwert oder verbessert sich nicht strikt.")
    current = (evaluation_from_dict(state["current_evaluation"], initial_weights)
               if state["current_evaluation"] is not None else None)
    if current is not None and state["current_evaluation"]["weights"] != state["current_weights"]:
        raise ValueError("Der gespeicherte Parent passt nicht zu seinen Gewichten.")
    if state["candidate_kind"] == "mutation" and (current is None or not current.valid):
        raise ValueError("Eine ES-Mutation benötigt einen gültigen gespeicherten Parent.")
    try:
        random.Random().setstate(_tuple_state(state["rng_state"]))
    except (TypeError, ValueError, IndexError) as error:
        raise ValueError("Die gespeicherte ES enthält keinen gültigen Zufallszustand.") from error
    if state.get("stop_reason") in ("no_improvement", "no_valid_parent", "stagnation"):
        raise ValueError("Diese (1+1)-ES hat ihre Neustartgrenze erreicht und ist beendet. Zusätzliches Bewertungsbudget setzt sie nicht fort; eine neue Suche muss ausdrücklich gestartet werden.")
    if state.get("finished") and state.get("stop_reason") != "budget_exhausted":
        raise ValueError("Der gespeicherte Beendigungsgrund erlaubt kein exaktes Fortsetzen.")
    if state["stop_reason"] not in (None, "budget_exhausted"):
        raise ValueError("Der gespeicherte Beendigungsgrund der ES ist ungültig.")
    if ((state["finished"] or iteration > settings["iterations"]
         or (state["stop_reason"] == "budget_exhausted" and settings["iterations"] <= target))
            and additional_iterations is None):
        raise ValueError("Das gespeicherte Bewertungsbudget ist ausgeschöpft. Für weitere Suche zusätzliche Kandidatenbewertungen größer als 0 angeben.")
    if additional_iterations is not None:
        settings["iterations"] += additional_iterations
    data.update(mode="resume", reason="Die (1+1)-ES setzt ihren gesicherten Stand fort; fertige Seed-Läufe werden übernommen.",
                resume_state=deepcopy(state), history=deepcopy(history),
                initial_local_weights=deepcopy(fixed["initial_weights"]))
    return data


def optimization_resume_status(report_file, model_file, *, project_root=None, global_weights=None,
                               additional_iterations=0):
    """Lesbare Freigabe und Begründung; startet keine Berechnung."""
    try:
        resume = read_optimization_resume(report_file, model_file, project_root=project_root,
                                         global_weights=global_weights, additional_iterations=additional_iterations)
    except (OSError, ValueError, TypeError, KeyError, SyntaxError, RuntimeError, OverflowError) as error:
        return {"can_resume": False, "reason": str(error), "resume": None}
    reason = resume.get("compatibility_note") or resume["reason"]
    return {"can_resume": True, "reason": reason, "resume": resume}
