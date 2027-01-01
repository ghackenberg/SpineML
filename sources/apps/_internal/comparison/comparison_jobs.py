"""Startet und überwacht Vergleichsläufe nach einem Klick in der Weboberfläche.

Die Simulationen laufen in eigenen Prozessen. Das Lesen von Berichten oder
Importieren dieses Moduls startet keinen Vergleich.
"""

from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import stat
import subprocess
import sys
from time import monotonic
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[4]
_IS_WINDOWS = os.name == "nt"
_NONTERMINAL = {"starting", "running", "cleanup_uncertain"}


class EvaluationBusyError(RuntimeError):
    """An active or uncertain evaluation must be resolved before another start."""


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON-Objekt erwartet: {path}")
    return value


def _atomic_json(path: Path, value: dict) -> None:
    from apps._internal.comparison.comparison_storage import atomic_json

    atomic_json(path, value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _seeds(value, name, *, allow_empty=False):
    message = f"{name}: verschiedene nichtnegative ganze Seeds erforderlich."
    if not isinstance(value, list) or (not value and not allow_empty):
        raise ValueError(message)
    for seed in value:
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError(message)
    if len(set(value)) != len(value):
        raise ValueError(message)
    return list(value)


def _checkpoint(directory: Path, manifest: dict) -> Path:
    name = manifest.get("checkpoint_file", "model.pt")
    if (not isinstance(name, str) or not name or ":" in name or "\0" in name
            or PurePosixPath(name).name != name or PureWindowsPath(name).name != name
            or Path(name).suffix.lower() != ".pt"):
        raise ValueError("Ein .pt-Dateiname innerhalb des Modellordners ist erforderlich.")
    result = directory / name
    if not result.is_file():
        raise ValueError(f"Vorhersagemodell fehlt: {result}")
    return result


def _local_factory(context, root, model_file=None):
    """Resolve a moved factory by content, never by its filename alone."""
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

    saved_file = context.get("model_file")
    if not isinstance(saved_file, str) or not saved_file or "\0" in saved_file:
        raise ValueError("Die gespeicherte Fabrikdatei fehlt.")
    if model_file is not None:
        selected = Path(model_file)
        if not selected.is_absolute():
            selected = root / selected
        selected = selected.resolve()
        if not selected.is_file() or not model_file_matches(selected, context.get("model_sha256")):
            raise ValueError("Die gewählte lokale Fabrikdatei passt nicht zum gespeicherten Modell.")
        return selected
    saved = Path(saved_file)
    if saved.is_absolute():
        candidates = [saved]
    else:
        candidates = [root / saved]
    # Windows manifests are also portable to another user's checkout.
    basename = PureWindowsPath(saved_file).name
    examples = root / "sources/simulationexamples"
    if examples.is_dir():
        candidates.extend(sorted(examples.rglob(basename)))
        # Auch nach einer Umbenennung zählt der unveränderte Dateiinhalt.
        candidates.extend(sorted(examples.glob("*.py")))
    for candidate in candidates:
        if candidate.is_file() and model_file_matches(candidate, context.get("model_sha256")):
            return candidate.resolve()
    raise ValueError("Keine lokale Fabrikdatei mit der gespeicherten Prüfsumme gefunden.")


def discover_models(project_root=None, model_file=None) -> list[Path]:
    """Find current saved Monte-Carlo exports without loading a neural network."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    manifests = list((root / "trained_models/monte-carlo").glob("**/manifest.json"))
    manifests += list((root / "rl_runs").glob("*/manifest.json"))
    manifests += list((root / "rl_runs/monte-carlo").glob("*/manifest.json"))
    found = set()
    for path in manifests:
        try:
            manifest = _read_json(path)
            if manifest.get("algorithm") != "TianshouREINFORCE":
                continue
            build_evaluation_plan(path.parent, True, project_root=root, model_file=model_file)
            found.add(path.parent.resolve())
        except (OSError, ValueError, TypeError):
            continue
    return sorted(found, key=str)


def build_evaluation_plan(run_dir, deterministic: bool, *, project_root=None,
                          python_executable=None, policy_seeds=(501, 502, 503),
                          comparisons=True, model_file=None) -> dict:
    """Validate the existing manifest and describe a new, unchanged evaluation."""
    if type(deterministic) is not bool or type(comparisons) is not bool:
        raise ValueError("deterministic und comparisons müssen True oder False sein.")
    root, directory = Path(project_root or PROJECT_ROOT).resolve(), Path(run_dir).resolve()
    manifest_path = directory / "manifest.json"
    manifest = _read_json(manifest_path)
    if (manifest.get("algorithm") != "TianshouREINFORCE"
            or manifest.get("policy_class") not in ("MonteCarloPolicy", "ReinforcePolicy")):
        raise ValueError("Ein aktuelles gespeichertes Monte-Carlo-Modell ist erforderlich.")
    checkpoint = _checkpoint(directory, manifest)
    context = manifest.get("artifact_context")
    if not isinstance(context, dict) or type(context.get("schema_version")) is not int or context["schema_version"] != 6:
        raise ValueError("Das gespeicherte Beobachtungsschema 6 fehlt.")
    factory = _local_factory(context, root, model_file)
    environment = context.get("environment")
    if not isinstance(environment, dict):
        raise ValueError("Die gespeicherten Umgebungseinstellungen fehlen.")
    for name in ("max_simulation_time", "response_timeout"):
        value = environment.get(name)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"Ungültige gespeicherte Einstellung {name}.")
    for name in ("global_weights", "baseline_reference_values"):
        if not isinstance(context.get(name), dict) or not context[name]:
            raise ValueError(f"Die gespeicherten Werte {name} fehlen.")
    seeds = _seeds(manifest.get("evaluation_seeds"), "Test-Seeds")
    baseline = manifest.get("baseline")
    if not isinstance(baseline, dict):
        raise ValueError("Gespeicherte Baseline-Seeds fehlen.")
    training = _seeds(manifest.get("train_seeds"), "Trainings-Seeds")
    reference = _seeds(baseline.get("seeds"), "Baseline-Seeds")
    validation = _seeds(manifest.get("validation_seeds") or [], "Prüf-Seeds", allow_empty=True)
    development = _seeds(manifest.get("development_seeds") or [], "Entwicklungs-Seeds", allow_empty=True)
    if set(seeds) & set(training + reference + validation + development):
        raise ValueError("Die Test-Seeds überschneiden sich mit Training oder Referenz/Prüfung.")
    draws = None
    network_runs_per_seed = 1
    if not deterministic:
        draws = _seeds(list(policy_seeds), "Policy-Seeds")
        network_runs_per_seed = len(draws)
    executable = str(Path(python_executable or sys.executable).resolve())
    evaluator = root / "sources/apps/_internal/comparison/evaluate_trained_policy.py"
    if not evaluator.is_file():
        raise ValueError("Das Auswertungsprogramm fehlt im Projekt.")
    comparison_runs_per_seed = 0
    if comparisons:
        comparison_runs_per_seed = 2
    expected_runs = len(seeds) * (network_runs_per_seed + comparison_runs_per_seed)
    input_hashes = {}
    for path in (manifest_path, checkpoint, factory, evaluator):
        input_hashes[str(path)] = _sha256(path)
    return {"format_version": 1, "project_root": str(root), "run_dir": str(directory),
            "python_executable": executable, "evaluator": str(evaluator),
            "model_file": str(factory), "checkpoint": str(checkpoint),
            "deterministic": deterministic, "comparisons": comparisons,
            "test_seeds": seeds, "policy_seeds": draws,
            "expected_runs": expected_runs,
            "simulated_time_limit_hours": environment["max_simulation_time"],
            "response_timeout": environment["response_timeout"],
            "input_hashes": input_hashes}


def _optimized_payload(value):
    """Validate local heuristic weights without importing Torch or running a factory."""
    if value is None:
        return None, None
    if isinstance(value, (str, Path)):
        value = _read_json(Path(value))
    if not isinstance(value, dict):
        raise ValueError("Optimierte Heuristikgewichte müssen ein JSON-Objekt sein.")
    from dataclasses import asdict
    from apps._internal.optimization.optimization_export import (
        _validated_result, assert_heuristic_score_compatibility,
    )

    assert_heuristic_score_compatibility(value)
    result = _validated_result(value.get("optimization_result", value))
    from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights

    weights = asdict(HeuristicWeights(**result["best_weights"]))
    # Detach the plan from Streamlit's mutable session state.
    payload = json.loads(json.dumps(value, allow_nan=False))
    return payload, weights


def _case_implementation_hashes(evaluator):
    """Die fachliche Fallberechnung getrennt von Start- und Anzeige-Code prüfen."""
    names = {"_common_score", "_cpu_case", "_network_for", "_nn_case", "run_case"}
    tree = ast.parse(Path(evaluator).read_text(encoding="utf-8-sig"))
    result = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            result[node.name] = hashlib.sha256(ast.dump(node).encode("utf-8")).hexdigest()
    if set(result) != names:
        raise ValueError("Die Berechnung der Vergleichsfälle ist nicht vollständig vorhanden.")
    return result


def _reference_implementation_hashes(evaluator):
    """Die Berechnung gespeicherter Referenzen getrennt von Orchestration prüfen."""
    names = {"_reference_case", "_checked_reference_metrics", "_prepare_references"}
    tree = ast.parse(Path(evaluator).read_text(encoding="utf-8-sig"))
    result = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            result[node.name] = hashlib.sha256(ast.dump(node).encode("utf-8")).hexdigest()
    if set(result) != names:
        raise ValueError("Die Berechnung der Vergleichsreferenzen ist nicht vollständig vorhanden.")
    return result


def build_comparison_plan(run_dirs, *, project_root=None, model_file=None,
                          optimized_weights=None, modes=("deterministic",), cpu_workers=None,
                          policy_seeds=(501, 502, 503), optimization_provenance=None,
                          python_executable=None, test_seeds=None, base_controllers=None,
                          optimized_runs=None, reference_run_dir=None,
                          comparison_context=None, reference_preparation=None,
                          reference_source=None, reference_file=None) -> dict:
    """Describe one common benchmark; reading/planning starts no worker or GPU."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    explicit_selection = base_controllers is not None or optimized_runs is not None or reference_run_dir is not None
    if not isinstance(run_dirs, (tuple, list)):
        raise ValueError("Die ausgewählten Modellordner müssen als Liste vorliegen.")
    for value in run_dirs:
        if not isinstance(value, (str, Path)):
            raise ValueError("Mindestens einen gespeicherten Monte-Carlo-Modellordner auswählen.")
    directories = []
    for value in run_dirs:
        directories.append(Path(value).resolve())
    if len(set(directories)) != len(directories):
        raise ValueError("Ein Modellordner wurde mehrfach ausgewählt.")
    directories.sort(key=str)
    selected_base = ["random", "heuristic_default"]
    if base_controllers is not None:
        if (not isinstance(base_controllers, (tuple, list))
                or any(value not in selected_base for value in base_controllers)
                or len(set(base_controllers)) != len(base_controllers)):
            raise ValueError("Nur Zufallssteuerung und Standardheuristik als Basissteuerungen auswählen.")
        selected_base = [value for value in selected_base if value in base_controllers]
    optimization_files = []
    if optimized_runs is not None:
        if not isinstance(optimized_runs, (tuple, list)):
            raise ValueError("Die gespeicherten Heuristik-Ergebnisse müssen als Liste vorliegen.")
        for value in optimized_runs:
            if not isinstance(value, (str, Path)):
                raise ValueError("Für jedes Heuristik-Ergebnis ist eine Berichtsdatei erforderlich.")
            path = Path(value)
            if not path.is_absolute():
                path = root / path
            optimization_files.append(path.resolve())
        if len(set(optimization_files)) != len(optimization_files):
            raise ValueError("Ein Heuristik-Ergebnis wurde mehrfach ausgewählt.")
        optimization_files.sort(key=str)
        if optimized_weights is not None:
            raise ValueError("Gespeicherte Heuristik-Ergebnisse und einzelne Gewichte nicht gleichzeitig übergeben.")
    if not isinstance(modes, (tuple, list)) or not modes:
        raise ValueError("Deterministische und/oder stochastische Auswertung auswählen.")
    for value in modes:
        if value not in ("deterministic", "stochastic"):
            raise ValueError("Deterministische und/oder stochastische Auswertung auswählen.")
    if len(set(modes)) != len(modes):
        raise ValueError("Deterministische und/oder stochastische Auswertung auswählen.")
    from apps._internal.worker_limits import process_pool_worker_limit

    worker_limit = process_pool_worker_limit()
    if cpu_workers is None:
        cpu_workers = min(2, worker_limit)
    if type(cpu_workers) is not int or not 1 <= cpu_workers <= worker_limit:
        raise ValueError(f"Die CPU-Workerzahl muss zwischen 1 und {worker_limit} liegen.")
    ordered_modes = []
    for value in ("deterministic", "stochastic"):
        if value in modes:
            ordered_modes.append(value)
    modes = ordered_modes
    payload, weights = _optimized_payload(optimized_weights)
    participant_count = (len(selected_base) + len(optimization_files)
                         + int(weights is not None) + len(directories) * len(modes))
    if participant_count < 2:
        raise ValueError("Mindestens zwei Steuerungen für den Vergleich auswählen.")
    draws = None
    if "stochastic" in modes:
        draws = _seeds(list(policy_seeds), "Policy-Seeds")
    model_plans = []
    for directory in directories:
        model_plans.append(build_evaluation_plan(
            directory, True, project_root=root, model_file=model_file,
            python_executable=python_executable))
    manifests = []
    for directory in directories:
        manifests.append(_read_json(directory / "manifest.json"))
    reference_plan = None
    reference_directory = None
    neutral_context = False
    preparation = None
    context_source = "network"
    context_file = None
    if model_plans:
        if comparison_context is not None or reference_preparation is not None:
            raise ValueError("Teilnehmende Netze bestimmen ihren gespeicherten Bewertungskontext selbst.")
        context_plan = model_plans[0]
        context_manifest = manifests[0]
        common = deepcopy(context_manifest["artifact_context"])
        factory = Path(context_plan["model_file"])
        selected_seeds = context_plan["test_seeds"]
    elif comparison_context is not None or reference_run_dir is None:
        from apps._internal.comparison.comparison_context import checked_context, independent_context

        neutral_context = True
        provenance_source = None
        if optimization_files:
            source_payload, _ = _optimized_payload(optimization_files[0])
            provenance_source = source_payload.get("provenance")
            if not isinstance(provenance_source, dict) or provenance_source.get("status") != "finished":
                raise ValueError("Das Heuristikergebnis für die Vergleichsgrundlage muss erfolgreich abgeschlossen sein.")
            context_file = str(optimization_files[0])
        elif weights is not None:
            provenance_source = optimization_provenance or (payload or {}).get("provenance")
            if not isinstance(provenance_source, dict) or provenance_source.get("status") != "finished":
                raise ValueError("Für die optimierten Gewichte fehlen abgeschlossene Bewertungsbedingungen.")
        if model_file is None:
            if comparison_context is not None:
                factory = _local_factory(comparison_context, root)
            elif provenance_source is not None:
                factory = _local_factory(provenance_source.get("configuration") or {}, root)
            else:
                raise ValueError("Für einen Vergleich ohne Netz zuerst eine Fabrik auswählen.")
        else:
            factory = Path(model_file)
            if not factory.is_absolute():
                factory = root / factory
            factory = factory.resolve()
            if not factory.is_file():
                raise ValueError("Die ausgewählte Fabrikdatei fehlt.")
        if comparison_context is not None:
            context_source = reference_source
            if context_source not in ("optimization", "calibration"):
                raise ValueError("Die unabhängige Vergleichsgrundlage hat keine gültige Herkunft.")
            common = checked_context(comparison_context, factory,
                                     allow_pending=context_source == "calibration")
            preparation = deepcopy(reference_preparation)
            if context_source == "calibration" and not isinstance(preparation, dict):
                raise ValueError("Für die Vergleichsgrundlage fehlen die Kalibrierungseinstellungen.")
            if context_source == "optimization" and preparation is not None:
                raise ValueError("Gespeicherte Heuristikreferenzen benötigen keine Kalibrierung.")
            context_file = reference_file or context_file
            selected_seeds = list(test_seeds) if test_seeds is not None else []
        else:
            common, selected_seeds, preparation = independent_context(
                factory, _sha256(factory), provenance=provenance_source)
            context_source = "optimization" if provenance_source is not None else "calibration"
        if preparation is not None:
            prep_seeds = _seeds(preparation.get("seeds"), "Vergleichsreferenz-Seeds")
            if set(preparation) != {"seeds", "max_simulation_time"}:
                raise ValueError("Unbekannte Einstellungen der Vergleichskalibrierung.")
            limit = preparation.get("max_simulation_time")
            if (isinstance(limit, bool) or not isinstance(limit, (int, float))
                    or not math.isfinite(limit) or limit <= 0
                    or limit != common["environment"]["max_simulation_time"]):
                raise ValueError("Die Zeitgrenze der Vergleichskalibrierung passt nicht zum Vergleich.")
        context_plan = {"python_executable": str(Path(python_executable or sys.executable).resolve())}
    else:
        reference_directory = Path(reference_run_dir).resolve()
        reference_plan = build_evaluation_plan(
            reference_directory, True, project_root=root, model_file=model_file,
            python_executable=python_executable)
        context_plan = reference_plan
        context_manifest = _read_json(reference_directory / "manifest.json")
        common = deepcopy(context_manifest["artifact_context"])
        factory = Path(context_plan["model_file"])
        selected_seeds = context_plan["test_seeds"]
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

    common["model_file"] = str(factory)
    if len(model_plans) > 1:
        common_seeds = set(selected_seeds)
        for model_plan in model_plans[1:]:
            common_seeds.intersection_update(model_plan["test_seeds"])
        if not common_seeds:
            raise ValueError("Die ausgewählten Netze haben keine gemeinsamen gespeicherten Test-Seeds.")
        selected_seeds = sorted(common_seeds)
    if test_seeds is not None:
        selected_seeds = list(test_seeds)
    seeds = _seeds(selected_seeds, "Test-Seeds")
    if preparation is not None and set(seeds) & set(prep_seeds):
        raise ValueError("Die Test-Seeds überschneiden sich mit den Vergleichsreferenzläufen.")
    if reference_plan is not None and not set(seeds).issubset(reference_plan["test_seeds"]):
        raise ValueError("Die Test-Seeds müssen zum gespeicherten Bewertungskontext gehören.")
    for manifest, model_plan in zip(manifests, model_plans):
        context = manifest["artifact_context"]
        if not model_file_matches(factory, context["model_sha256"]):
            raise ValueError("Für einen gemeinsamen Vergleich müssen alle Netze dieselbe Fabrik verwenden.")
        for name in ("global_weights", "baseline_reference_values"):
            if context.get(name) != common.get(name):
                raise ValueError("Die ausgewählten Netze haben unterschiedliche Bewertungsgewichte oder Zeitreferenzen. Für einen direkten Vergleich sind gemeinsame Bewertungsbedingungen erforderlich.")
        for name, default in (("max_simulation_time", None), ("response_timeout", 120.0), ("cost_version", "legacy")):
            if context["environment"].get(name, default) != common["environment"].get(name, default):
                raise ValueError("Die ausgewählten Netze haben unterschiedliche Simulationszeitgrenzen oder Umgebungsbedingungen. Nur Netze mit gemeinsamem Vergleichsbudget können zusammen gestartet werden.")
        if len(model_plans) > 1 and not set(seeds).issubset(model_plan["test_seeds"]):
            raise ValueError("Die gemeinsamen Test-Seeds müssen bei jedem ausgewählten Netz als Testfälle gespeichert sein.")
        forbidden = set(manifest["train_seeds"]) | set(manifest["baseline"]["seeds"])
        forbidden.update(manifest.get("validation_seeds") or [])
        settings = manifest.get("training_settings") or {}
        for key in ("development_seeds", "validation_seeds"):
            forbidden.update(settings.get(key) or manifest.get(key) or [])
        if set(seeds) & forbidden:
            raise ValueError("Die gemeinsamen Test-Seeds wurden von einem ausgewählten Netz zum Lernen oder Prüfen verwendet.")
        if Path(model_plan["model_file"]) != factory:
            raise ValueError("Die lokalen Fabrikdateien der ausgewählten Netze unterscheiden sich.")
    # Trainingszuschläge dürfen sich unterscheiden; der Endvergleich verwendet
    # für jedes Netz dieselbe Kostenformel. Originalkontexte bleiben erhalten.
    common["environment"].update(training_wait_weight=1.0, unfinished_job_weight=20.0,
                                 time_limit_penalty=30.0)
    provenance = deepcopy(optimization_provenance or (payload or {}).get("provenance") or {})
    warnings = []
    if weights is not None:
        status = provenance.get("status")
        if status in ("in_progress", "failed"):
            raise ValueError("Die heuristische Optimierung muss vor dem Vergleich erfolgreich beendet sein.")
        configuration = provenance.get("configuration") or {}
        if configuration:
            if not model_file_matches(factory, configuration.get("model_sha256")):
                raise ValueError("Die optimierten Heuristikgewichte gehören zu einer anderen Fabrik.")
            if configuration.get("global_weights") != common["global_weights"]:
                raise ValueError("Die Heuristik wurde mit anderen globalen Produktionszielen optimiert.")
            used = set(configuration.get("seeds") or []) | set(configuration.get("baseline_seeds") or [])
            if set(seeds) & used:
                raise ValueError("Die Test-Seeds überschneiden sich mit der heuristischen Gewichtssuche.")
        else:
            warnings.append("Für die geladenen Heuristikgewichte fehlen Herkunft und Such-Seeds; ein unabhängiger Abschlusstest ist damit nicht belegt.")
        search_references = provenance.get("baseline_reference_values")
        if search_references and search_references != common["baseline_reference_values"]:
            warnings.append("Die Heuristik-Suche verwendete andere Zeitreferenzen. Für diesen Endvergleich werden alle Steuerungen neu mit den hier angezeigten gemeinsamen Referenzen bewertet; Suchkosten werden nicht übernommen.")
    elif not optimization_files:
        warnings.append("Keine optimierten Heuristikgewichte ausgewählt; diese Steuerung nimmt noch nicht teil.")
    for manifest in manifests:
        if manifest["artifact_context"]["model_sha256"] != _sha256(factory):
            warnings.append("Die Fabrik ist inhaltlich identisch; ein gespeicherter Dateihash verwendet andere LF/CRLF-Zeilenumbrüche. Originalmanifeste bleiben unverändert.")
            break
    controllers = []
    if "random" in selected_base:
        controllers.append({"id": "random", "kind": "random", "label": "Zufallssteuerung"})
    if "heuristic_default" in selected_base:
        controllers.append({"id": "heuristic_default", "kind": "heuristic", "label": "Standardheuristik", "weights": None})
    if weights is not None:
        controllers.append({"id": "heuristic_optimized", "kind": "heuristic", "label": "Optimierte Heuristik", "weights": weights})
    for index, path in enumerate(optimization_files):
        saved_payload, saved_weights = _optimized_payload(path)
        saved_provenance = saved_payload.get("provenance") or {}
        if not isinstance(saved_provenance, dict):
            raise ValueError(f"Die Herkunft des Heuristik-Ergebnisses {path.parent.name} ist ungültig.")
        configuration = saved_provenance.get("configuration") or {}
        if not isinstance(configuration, dict):
            raise ValueError(f"Die Konfiguration des Heuristik-Ergebnisses {path.parent.name} ist ungültig.")
        if saved_provenance.get("status") != "finished":
            raise ValueError(f"Die Heuristikoptimierung {path.parent.name} ist nicht erfolgreich abgeschlossen.")
        if not model_file_matches(factory, configuration.get("model_sha256")):
            raise ValueError(f"Das Heuristik-Ergebnis {path.parent.name} gehört zu einer anderen Fabrik.")
        if configuration.get("global_weights") != common["global_weights"]:
            raise ValueError(f"Das Heuristik-Ergebnis {path.parent.name} verwendet andere globale Produktionsziele.")
        search_seeds = _seeds(configuration.get("seeds"), "Such-Seeds")
        baseline_seeds = _seeds(configuration.get("baseline_seeds") or [], "Referenz-Seeds", allow_empty=True)
        if set(seeds) & set(search_seeds + baseline_seeds):
            raise ValueError(f"Die Test-Seeds überschneiden sich mit der Gewichtssuche von {path.parent.name}.")
        if saved_provenance.get("baseline_reference_values") != common["baseline_reference_values"]:
            warnings.append(f"Heuristik {path.parent.name}: Für den Vergleich gelten die gemeinsamen Zeitreferenzen, nicht die Kostenwerte der Gewichtssuche.")
        label = path.parent.name
        if sum(item.parent.name == label for item in optimization_files) > 1:
            try:
                label = str(path.parent.relative_to(root))
            except ValueError:
                label = str(path.parent)
        controllers.append({"id": f"heuristic_optimized_{index}", "kind": "heuristic",
                            "label": f"Optimierte Heuristik · {label}", "weights": saved_weights,
                            "optimization_report": str(path), "provenance": saved_provenance})
    for index, (directory, manifest) in enumerate(zip(directories, manifests)):
        settings = manifest.get("training_settings") or {}
        mask_wait = settings.get("mask_wait", manifest.get("mask_wait", False))
        if type(mask_wait) is not bool:
            raise ValueError("Der gespeicherte Wartemasken-Modus ist ungültig.")
        for mode in modes:
            deterministic = mode == "deterministic"
            mode_label = "stochastisch"
            if deterministic:
                mode_label = "deterministisch"
            model_label = directory.name
            if sum(item.name == directory.name for item in directories) > 1:
                try:
                    model_label = str(directory.relative_to(root))
                except ValueError:
                    model_label = str(directory)
            label = f"Monte Carlo · {model_label} · {mode_label}"
            controllers.append({"id": f"monte_carlo_{index}_{mode}", "kind": "monte_carlo", "label": label,
                                "run_dir": str(directory), "checkpoint_file": manifest.get("checkpoint_file", "model.pt"),
                                "deterministic": deterministic, "mask_wait": mask_wait,
                                "context": deepcopy(manifest["artifact_context"])})
    if explicit_selection and len(controllers) < 2:
        raise ValueError("Mindestens zwei Steuerungen für den Vergleich auswählen.")
    cases = []
    for control in controllers:
        for seed in seeds:
            case_draws = [seed]
            if control.get("deterministic") is False:
                case_draws = draws
            for draw in case_draws:
                cases.append({"policy": control["id"], "seed": seed, "policy_seed": draw})
    evaluator = root / "sources/apps/_internal/comparison/parallel_control_comparison.py"
    if not evaluator.is_file():
        raise ValueError("Das Programm für den gemeinsamen Worker-Vergleich fehlt.")
    input_hashes = {}
    input_hashes[str(factory.resolve())] = _sha256(factory)
    for model_plan in model_plans:
        input_hashes.update(model_plan["input_hashes"])
    if reference_plan is not None:
        input_hashes.update(reference_plan["input_hashes"])
    for path in optimization_files:
        input_hashes[str(path)] = _sha256(path)
    # Capture the actual shared simulation/control code as well as model files.
    code_files = list((root / "sources/SpineML").rglob("*.py"))
    code_files.extend([evaluator, Path(__file__).resolve(), root / "sources/apps/_internal/comparison/comparison_report.py"])
    if neutral_context:
        code_files.append(root / "sources/apps/_internal/comparison/comparison_context.py")
    for path in code_files:
        if path.is_file():
            input_hashes[str(path.resolve())] = _sha256(path)
    deterministic = None
    if modes == ["deterministic"]:
        deterministic = True
    elif modes == ["stochastic"]:
        deterministic = False
    plan = {"format_version": 2, "project_root": str(root), "python_executable": context_plan["python_executable"],
            "evaluator": str(evaluator), "run_dirs": list(map(str, directories)), "model_file": str(factory),
            "artifact_context": common, "controllers": controllers, "cases": cases,
            "test_seeds": seeds, "policy_seeds": draws, "modes": modes,
            "deterministic": deterministic,
            "cpu_workers": cpu_workers, "gpu_workers": 1 if directories else 0,
            "expected_runs": len(cases), "simulated_time_limit_hours": common["environment"]["max_simulation_time"],
            "response_timeout": common["environment"]["response_timeout"],
            "cost_version": common["environment"].get("cost_version", "legacy"),
            "local_model_sha256": _sha256(factory),
            "optimized_weights": payload, "optimization_provenance": provenance, "warnings": warnings,
            "case_implementation_hashes": _case_implementation_hashes(evaluator),
            "input_hashes": input_hashes}
    if explicit_selection:
        plan.update(base_controllers=selected_base,
                    optimized_runs=list(map(str, optimization_files)) if optimized_runs is not None else None,
                    reference_run_dir=str(reference_directory) if reference_directory is not None else None)
    if neutral_context:
        plan.update(reference_source=context_source, reference_file=context_file,
                    reference_preparation=preparation,
                    comparison_context=deepcopy(common))
        if context_source == "calibration":
            plan["reference_implementation_hashes"] = _reference_implementation_hashes(evaluator)
    return plan


def _moment(value):
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if result.tzinfo:
            return result.astimezone(timezone.utc)
        return None
    except (AttributeError, ValueError, TypeError):
        return None


def _process_snapshot(pid):
    """Read process existence/creation time only. Never signal or terminate it."""
    if pid is None:
        return {"alive": False, "created_at_utc": None}
    if type(pid) is not int or not 1 <= pid <= 2**32 - 1:
        return {"alive": None, "created_at_utc": None}
    if _IS_WINDOWS:
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            alive = None
            if ctypes.get_last_error() == 87:
                alive = False
            return {"alive": alive, "created_at_utc": None}
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return {"alive": None, "created_at_utc": None}
            created = wintypes.FILETIME()
            exited = wintypes.FILETIME()
            kernel_time = wintypes.FILETIME()
            user_time = wintypes.FILETIME()
            stamp = None
            if kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                      ctypes.byref(kernel_time), ctypes.byref(user_time)):
                ticks = (created.dwHighDateTime << 32) + created.dwLowDateTime
                stamp = datetime.fromtimestamp(ticks / 10_000_000 - 11_644_473_600, timezone.utc).isoformat()
            return {"alive": code.value == 259, "created_at_utc": stamp}
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return {"alive": True, "created_at_utc": None}
    except ProcessLookupError:
        return {"alive": False, "created_at_utc": None}
    except PermissionError:
        return {"alive": None, "created_at_utc": None}
    except OSError:
        return {"alive": None, "created_at_utc": None}


def _comparison_stop_target(directory_or_report_file, root):
    """Validate an exact web-owned comparison path without following links."""
    selected = Path(directory_or_report_file)
    if not selected.is_absolute():
        selected = root / selected
    selected = Path(os.path.abspath(selected))
    directory = selected.parent if selected.name == "evaluation.json" else selected
    allowed = root / "rl_runs/comparison"
    if directory.parent != allowed:
        raise ValueError("Nur ein eigener gespeicherter Steuerungsvergleich kann gestoppt werden.")
    for path in (root / "rl_runs", allowed, directory, directory / "execution.json", directory / "plan.json"):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("Verknüpfungen werden für Stoppanforderungen nicht verwendet.")
        if not (stat.S_ISDIR(info.st_mode) if path in (root / "rl_runs", allowed, directory)
                else stat.S_ISREG(info.st_mode)):
            raise ValueError("Der Vergleichspfad ist keine gewöhnliche Datei oder kein Ordner.")
    metadata, plan = _read_json(directory / "execution.json"), _read_json(directory / "plan.json")
    if (metadata.get("controller") != "web_evaluation" or metadata.get("format_version") != 2
            or metadata.get("stop_protocol_version") != 1
            or plan.get("format_version") != 2
            or Path(plan.get("project_root", "")).resolve() != root
            or Path(plan.get("evaluator", "")).resolve()
                != root / "sources/apps/_internal/comparison/parallel_control_comparison.py"
            or Path(plan.get("report_file", "")).resolve() != directory / "evaluation.json"
            or Path(plan.get("progress_file", "")).resolve() != directory / "progress.json"
            or Path(metadata.get("report_file", "")).resolve() != directory / "evaluation.json"
            or _moment(metadata.get("started_at_utc")) is None):
        raise ValueError("Der Auftrag ist kein eindeutig zugeordneter eigener Steuerungsvergleich.")
    if (metadata.get("status") not in ("starting", "running")
            or metadata.get("cleanup_uncertain") or metadata.get("cleanup_error")):
        raise ValueError("Nur ein startender oder laufender Vergleich kann gestoppt werden.")
    pids = [metadata.get("supervisor_pid"), metadata.get("evaluator_pid")]
    if any(pid is not None and (type(pid) is not int or not 1 <= pid <= 2**32 - 1) for pid in pids):
        raise ValueError("Der gespeicherte Vergleichsprozess ist nicht eindeutig.")
    if metadata["status"] == "running" and not any(
            pid is not None and _process_snapshot(pid)["alive"] is not False for pid in pids):
        raise ValueError("Der protokollierte Vergleich läuft nicht mehr; seine Bereinigung muss geklärt werden.")
    for optional in ("stop_requested.json", "evaluation.json", "progress.json"):
        candidate = directory / optional
        if not candidate.exists() and not candidate.is_symlink():
            continue
        info = candidate.lstat()
        if (not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & 0x400):
            raise ValueError("Vergleichsdateien dürfen keine Verknüpfungen sein.")
    return directory, metadata, plan


def _comparison_stop_requested(directory):
    from apps._internal.comparison.parallel_control_comparison import _stop_requested

    return _stop_requested({"report_file": str(directory / "evaluation.json")})


def request_comparison_stop(directory_or_report_file, *, project_root=None) -> dict:
    """Request a cooperative stop of this owned job; never signal a stored PID."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    directory, metadata, _ = _comparison_stop_target(directory_or_report_file, root)
    if not _comparison_stop_requested(directory):
        _atomic_json(directory / "stop_requested.json", {
            "format_version": 1, "controller": "web_evaluation",
            "report_file": str(directory / "evaluation.json"),
            "requested_at_utc": datetime.now(timezone.utc).isoformat(),
        })
    return {"directory": str(directory), "report_file": str(directory / "evaluation.json"),
            "status": "stop_requested", "stop_requested": True, "can_stop": False,
            "job_status": metadata["status"], "blocks_start": True}


def running_evaluations(project_root=None) -> list[dict]:
    """Report active/uncertain/stale jobs, including pre-existing manual launches."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    jobs = []
    for path in (root / "rl_runs/comparison").glob("*/execution.json"):
        try:
            data = _read_json(path)
        except (OSError, ValueError):
            jobs.append({"directory": str(path.parent), "report_file": str(path.with_name("evaluation.json")),
                         "status": "unverified", "blocks_start": True, "can_stop": False,
                         "stop_requested": False, "detail": "Startprotokoll nicht lesbar."})
            continue
        if (data.get("status") not in _NONTERMINAL and not data.get("cleanup_uncertain")
                and data.get("cleanup_confirmed") is not False and not data.get("cleanup_error")):
            continue
        try:
            launch = _read_json(path.with_name("launch.json"))
        except (OSError, ValueError):
            launch = {}
        pid = data.get("evaluator_pid") or data.get("supervisor_pid") or launch.get("supervisor_pid")
        snapshot = _process_snapshot(pid)
        status, detail = "stale", "Der protokollierte Prozess ist nicht mehr aktiv."
        if (data.get("status") == "cleanup_uncertain" or data.get("cleanup_uncertain")
                or data.get("cleanup_error")
                or (data.get("status") not in ("starting", "running")
                    and data.get("cleanup_confirmed") is False)):
            status, detail = "unverified", "Prozessbereinigung ist nicht bestätigt."
        elif snapshot["alive"] is True:
            created, started = _moment(snapshot["created_at_utc"]), _moment(data.get("started_at_utc"))
            if created and started and abs((created - started).total_seconds()) <= 180:
                status, detail = "active", "Der protokollierte Prozess ist aktiv."
            else:
                status, detail = "unverified", "Ein Prozess mit dieser PID lebt; seine Identität ist nicht sicher bestätigt."
        elif snapshot["alive"] is None:
            status, detail = "unverified", "Der Prozessstatus kann nicht sicher geprüft werden."
        elif pid is None and data.get("status") == "starting":
            status, detail = "unverified", "Ein Startprotokoll ohne bestätigte Prozessnummer muss zuerst geklärt werden."
        stop_requested = _comparison_stop_requested(path.parent)
        can_stop = False
        try:
            _comparison_stop_target(path.parent, root)
            can_stop = not stop_requested
        except (OSError, ValueError, TypeError):
            pass
        if stop_requested and status != "stale":
            detail = "Stopp angefordert; die eigenen Vergleichsworker werden bereinigt."
        run_dirs = data.get("run_dirs")
        selection = {key: data.get(key) for key in ("base_controllers", "optimized_runs", "reference_run_dir")}
        if not isinstance(run_dirs, list) or not run_dirs:
            try:
                plan = _read_json(path.with_name("plan.json"))
                run_dirs = plan.get("run_dirs")
                if not run_dirs and isinstance(plan.get("run_dir"), str):
                    run_dirs = [plan["run_dir"]]
                for key in selection:
                    if key not in data:
                        selection[key] = plan.get(key)
            except (OSError, ValueError):
                run_dirs = []
        jobs.append({"directory": str(path.parent), "report_file": str(path.with_name("evaluation.json")),
                     "status": status, "blocks_start": True, "detail": detail,
                     "can_stop": can_stop, "stop_requested": stop_requested,
                     "model_file": data.get("model_file"),
                     "run_dirs": run_dirs,
                     **selection,
                     "evaluator_pid": data.get("evaluator_pid"), "supervisor_pid": data.get("supervisor_pid"),
                     "deterministic": data.get("deterministic"), "started_at_utc": data.get("started_at_utc")})
    return jobs


def _command(plan, directory):
    if plan.get("format_version") == 2:
        return [plan["python_executable"], "-u", plan["evaluator"], "--plan", str(directory / "plan.json")]
    command = [plan["python_executable"], "-u", plan["evaluator"], "--run-dir", plan["run_dir"],
               "--model", plan["model_file"], "--seeds"]
    for seed in plan["test_seeds"]:
        command.append(str(seed))
    command.extend(["--output", str(directory / "evaluation.json")])
    if not plan["deterministic"]:
        command.extend(["--stochastic", "--policy-seeds"])
        for seed in plan["policy_seeds"]:
            command.append(str(seed))
    if not plan["comparisons"]:
        command.append("--skip-comparisons")
    return command


@contextmanager
def _start_lock(root):
    # Dieser gemeinsame Sperrdateiname bleibt auch bei Modul-Umbenennungen gleich.
    lock = root / "rl_runs/comparison/.web_evaluation_start.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise EvaluationBusyError("Ein Start wird bereits vorbereitet; kein zweiter Start erlaubt.") from error
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"owner_pid": os.getpid(), "created_at_utc": datetime.now(timezone.utc).isoformat()}, stream)
        yield
    finally:
        lock.unlink()


def start_evaluation(run_dir, deterministic: bool, *, project_root=None,
                     python_executable=None, policy_seeds=(501, 502, 503),
                     comparisons=True, model_file=None) -> dict:
    """Start exactly one new job after an explicit click; preserve all old files."""
    plan = build_evaluation_plan(run_dir, deterministic, project_root=project_root,
                                 python_executable=python_executable, policy_seeds=policy_seeds,
                                 comparisons=comparisons, model_file=model_file)
    return _start_plan(plan)


def start_comparison(run_dirs, **options) -> dict:
    """Explicitly launch one shared benchmark of all selected control systems."""
    return _start_plan(build_comparison_plan(run_dirs, **options))


def _context_options(plan):
    """Neutrale Vergleichsbedingungen bei Supervisor/Resume eingefroren halten."""
    if plan.get("reference_source") not in ("optimization", "calibration"):
        return {}
    return {"comparison_context": deepcopy(plan["artifact_context"]),
            "reference_preparation": deepcopy(plan.get("reference_preparation")),
            "reference_source": plan["reference_source"],
            "reference_file": plan.get("reference_file")}


def _resume_reference_context(saved, report, directory):
    """Übernimmt nur die erwartete Referenzergänzung für genau diese Fabrik."""
    from apps._internal.comparison.comparison_context import checked_context, checked_reference_metrics

    original = saved.get("artifact_context")
    recorded = report.get("artifact_context")
    if not isinstance(original, dict) or not isinstance(recorded, dict):
        raise ValueError("Die gespeicherten Vergleichsbedingungen fehlen.")
    options = _context_options(saved)
    if saved.get("reference_source") != "calibration":
        if recorded != original:
            raise ValueError("Vergleichsbericht und gespeicherte Bewertungsbedingungen widersprechen sich.")
        return options, {}
    original_without_refs = {key: value for key, value in original.items() if key != "baseline_reference_values"}
    recorded_without_refs = {key: value for key, value in recorded.items() if key != "baseline_reference_values"}
    if original_without_refs != recorded_without_refs:
        raise ValueError("Die Kalibrierung gehört zu anderen Fabrik- oder Bewertungsbedingungen.")
    context = checked_context(recorded, saved["model_file"], allow_pending=True)
    if (original.get("baseline_reference_values") is not None
            and original["baseline_reference_values"] != context.get("baseline_reference_values")):
        raise ValueError("Die festen Vergleichsreferenzen wurden verändert.")
    preparation = saved.get("reference_preparation")
    if not isinstance(preparation, dict):
        raise ValueError("Die gespeicherte Vergleichskalibrierung fehlt.")
    seeds = _seeds(preparation.get("seeds"), "Vergleichsreferenz-Seeds")
    expected = {"model_sha256": original["model_sha256"], "global_weights": original["global_weights"],
                "seeds": seeds, "max_simulation_time": preparation["max_simulation_time"]}
    metrics = checked_reference_metrics(saved.get("resume_reference_metrics") or {}, seeds)
    records = []
    reported_preparation = report.get("reference_preparation")
    if reported_preparation is not None:
        # Vor dem ersten Kalibrierungsschritt oder bei schon übernommenen
        # Referenzen enthält der Bericht nur die unveränderten Parameter.
        # Fertige Referenzen brauchen unten trotzdem ihren Messnachweis.
        if reported_preparation != preparation:
            records.append(reported_preparation)
    cache = directory / "reference_calibration.json"
    if cache.exists():
        records.append(_read_json(cache))
    for record in records:
        if not isinstance(record, dict) or any(record.get(key) != value for key, value in expected.items()):
            raise ValueError("Gespeicherte Referenzläufe gehören nicht zu dieser Fabrik und Vergleichsgrundlage.")
        additional = checked_reference_metrics(record.get("metrics_by_seed") or {}, seeds)
        for seed, value in additional.items():
            if seed in metrics and metrics[seed] != value:
                raise ValueError("Gespeicherte Referenzkennzahlen widersprechen sich.")
            metrics[seed] = value
    if context.get("baseline_reference_values") is not None:
        from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import (
            GlobalSimulationEvaluation, GlobalSimulationMetrics, GlobalSimulationWeights,
        )

        if set(metrics) != {str(seed) for seed in seeds}:
            raise ValueError("Die fertigen Vergleichsreferenzen benötigen sämtliche gespeicherten Referenzläufe.")
        evaluation = GlobalSimulationEvaluation(GlobalSimulationWeights(**context["global_weights"]))
        calculated = evaluation.calculate_baseline_reference_values(
            GlobalSimulationMetrics(**metrics[str(seed)]) for seed in seeds)
        if calculated != context["baseline_reference_values"]:
            raise ValueError("Die Vergleichsreferenzen passen nicht zu ihren gespeicherten Messwerten.")
    options["comparison_context"] = context
    return options, metrics


def _comparison_resume_plan(report_file, root):
    """Übernimmt nur gültige abgeschlossene Fälle eines unveränderten Versuchs."""
    from apps._internal.comparison.comparison_run_safety import _source_directory, _assert_inactive
    from apps._internal.comparison.comparison_report import build_comparison_view
    from apps._internal.comparison.parallel_control_comparison import build_cases

    directory = _source_directory(report_file, root)
    _assert_inactive(directory, root)
    source = directory / "evaluation.json"
    saved_file = directory / "plan.json"
    saved, report = _read_json(saved_file), _read_json(source)
    if saved.get("format_version") != 2 or report.get("format_version") != 2:
        raise ValueError("Dieser ältere Vergleich enthält keinen fortsetzbaren gemeinsamen Vergleichsplan.")
    if Path(saved.get("project_root", "")).resolve() != root:
        raise ValueError("Der Vergleichsplan gehört zu einem anderen Projektordner.")
    build_comparison_view(report)
    for name in ("controllers", "test_seeds", "policy_seeds"):
        if report.get(name) != saved.get(name):
            raise ValueError("Vergleichsbericht und gespeicherte Einstellungen widersprechen sich.")
    context_options, reference_metrics = _resume_reference_context(saved, report, directory)
    if report.get("cases") != build_cases(saved):
        raise ValueError("Die gespeicherten Testfälle passen nicht zum Vergleichsplan.")
    preserved = [deepcopy(run) for run in report["runs"]
                 if run.get("status") != "failed" and not run.get("error")]
    expected = len(build_cases(saved))
    if len(preserved) == expected:
        raise ValueError("Dieser Vergleich ist bereits vollständig abgeschlossen.")
    plan = build_comparison_plan(
        saved["run_dirs"], project_root=root, model_file=saved["model_file"],
        python_executable=saved["python_executable"], optimized_weights=saved.get("optimized_weights"),
        modes=saved["modes"], cpu_workers=saved["cpu_workers"], policy_seeds=saved.get("policy_seeds") or (),
        optimization_provenance=saved.get("optimization_provenance"), test_seeds=saved["test_seeds"],
        base_controllers=saved.get("base_controllers"), optimized_runs=saved.get("optimized_runs"),
        reference_run_dir=saved.get("reference_run_dir"), **context_options)
    for name in ("controllers", "artifact_context", "cases"):
        expected = report.get(name) if name == "artifact_context" else saved.get(name)
        if plan[name] != expected:
            raise ValueError("Netze, Heuristikgewichte oder Bewertungsbedingungen wurden seit diesem Vergleich verändert.")
    old_hashes = saved.get("input_hashes")
    if not isinstance(old_hashes, dict) or not old_hashes:
        raise ValueError("Die Herkunft der Eingabedateien ist nicht gespeichert.")
    orchestration = {str(Path(__file__).resolve()), str(Path(plan["evaluator"]).resolve()),
                     str(root / "sources/apps/_internal/comparison/comparison_report.py"),
                     str(root / "sources/SpineML/SimulationExecution/ParallelSimulationRunner.py")}
    weight_search = root / "sources/SpineML/Control/HeuristicPolicy/WeightOptimization"
    for filename, digest in plan["input_hashes"].items():
        if filename in orchestration or Path(filename).is_relative_to(weight_search):
            continue
        if old_hashes.get(filename) != digest:
            raise ValueError("Fabrik, Netz oder Simulationsprogramm wurde verändert. Dieser Vergleich kann nicht unverändert fortgesetzt werden.")
    if preserved:
        recorded = saved.get("case_implementation_hashes")
        verified = recorded == plan["case_implementation_hashes"]
        # Ältere Pläne haben nur die Prüfsumme der gesamten Auswertungsdatei.
        if recorded is None:
            verified = old_hashes.get(str(Path(plan["evaluator"]).resolve())) == _sha256(Path(plan["evaluator"]))
        if not verified:
            raise ValueError("Die frühere Berechnung der vorhandenen Ergebnisse ist nicht mehr unverändert nachweisbar. Alte und neue Ergebnisse werden deshalb nicht gemischt.")
    if saved.get("reference_source") == "calibration" and (
            reference_metrics or plan["artifact_context"].get("baseline_reference_values") is not None):
        if saved.get("reference_implementation_hashes") != plan.get("reference_implementation_hashes"):
            raise ValueError("Die Berechnung der gespeicherten Vergleichsreferenzen wurde verändert. Diese Messungen können nicht übernommen werden.")
    elapsed = report.get("elapsed_seconds", 0.0)
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Die gespeicherte Vergleichslaufzeit ist ungültig.")
    attempt = report.get("resume_attempt", 0)
    if type(attempt) is not int or attempt < 0:
        raise ValueError("Die gespeicherte Fortsetzungsnummer ist ungültig.")
    plan.update(resume_source_report=str(source), resume_source_sha256=_sha256(source),
                resume_runs=preserved, resume_elapsed_seconds=float(elapsed),
                resume_attempt=attempt + 1)
    if saved.get("reference_source") == "calibration":
        plan["resume_reference_metrics"] = reference_metrics
    plan["input_hashes"][str(source)] = plan["resume_source_sha256"]
    plan["input_hashes"][str(saved_file)] = _sha256(saved_file)
    reference_cache = directory / "reference_calibration.json"
    if saved.get("reference_source") == "calibration" and reference_cache.is_file():
        plan["input_hashes"][str(reference_cache)] = _sha256(reference_cache)
    return plan


def comparison_resume_status(report_file, *, project_root=None) -> dict:
    """Liest die Fortsetzbarkeit; startet weder Worker noch Simulationen."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    result = {"can_resume": False, "reason": "", "completed_cases": 0, "pending_cases": 0}
    try:
        from apps._internal.comparison.comparison_run_safety import _source_directory
        from apps._internal.comparison.comparison_report import build_comparison_view

        source = _source_directory(report_file, root) / "evaluation.json"
        report = _read_json(source)
        if report.get("format_version") != 2:
            raise ValueError("Dieser ältere Vergleich enthält keinen fortsetzbaren gemeinsamen Vergleichsplan.")
        view = build_comparison_view(report)
        completed = sum(not row["failed"] for row in view["runs"])
        result.update(completed_cases=completed, pending_cases=view["expected_runs"] - completed)
        plan = _comparison_resume_plan(report_file, root)
        result.update(completed_cases=len(plan["resume_runs"]),
                      pending_cases=plan["expected_runs"] - len(plan["resume_runs"]))
        from apps._internal.optimization.optimization_export import running_optimizations
        from apps._internal.training.training_jobs import running_trainings
        from apps._internal.visualization.visual_simulation_jobs import running_visualizations

        if running_optimizations(root) or running_trainings(project_root=root) or any(
                job.get("blocks_start") for job in running_evaluations(project_root=root)) or any(
                job.get("blocks_start") for job in running_visualizations(project_root=root)):
            raise EvaluationBusyError("Ein Auftrag läuft oder sein Prozessstatus ist ungeklärt.")
        result.update(can_resume=True, reason="Vorhandene Ergebnisse bleiben erhalten; nur offene oder fehlerhafte Testfälle werden neu ausgeführt.")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        result["reason"] = str(error)
    return result


def resume_comparison(report_file, *, project_root=None) -> dict:
    """Startet einen neuen Fortsetzungsversuch; der Originalbericht bleibt unverändert."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    return _start_plan(_comparison_resume_plan(report_file, root))


def _start_plan(plan) -> dict:
    plan = deepcopy(plan)
    root = Path(plan["project_root"])
    with _start_lock(root):
        from apps._internal.optimization.optimization_export import running_optimizations
        from apps._internal.visualization.visual_simulation_jobs import running_visualizations

        if any(job.get("blocks_start") for job in running_visualizations(project_root=root)):
            raise EvaluationBusyError("Eine Visualisierung läuft bereits oder ihr Prozessstatus ist unklar.")
        if running_optimizations(root):
            raise EvaluationBusyError("Eine heuristische Gewichtssuche läuft bereits.")
        for job in running_evaluations(root):
            if job["blocks_start"]:
                raise EvaluationBusyError("Eine Auswertung läuft bereits oder ihr Prozessstatus ist unklar.")
        from apps._internal.training.training_jobs import running_trainings

        for job in running_trainings(project_root=root):
            if job.get("blocks_start"):
                raise EvaluationBusyError("Ein Netztraining läuft bereits oder sein Prozessstatus ist unklar.")
        if plan.get("resume_source_report"):
            plan = _comparison_resume_plan(plan["resume_source_report"], root)
        deterministic = plan["deterministic"]
        if deterministic is None:
            mode = "mixed"
        elif deterministic:
            mode = "deterministic"
        else:
            mode = "stochastic"
        if plan.get("format_version") == 2:
            prefix = "all_controls"
        else:
            prefix = Path(plan["run_dir"]).name
        name = f"{prefix}_{mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
        directory = root / "rl_runs/comparison" / name
        directory.mkdir()
        if plan.get("format_version") == 2:
            plan["report_file"] = str(directory / "evaluation.json")
            plan["progress_file"] = str(directory / "progress.json")
            if plan.get("optimized_weights") is not None:
                _atomic_json(directory / "optimized_weights.json", plan["optimized_weights"])
        metadata = {"status": "starting", "started_at_utc": datetime.now(timezone.utc).isoformat(),
                    "web_session_id": os.environ.get("SPINEML_WEB_SESSION_ID"),
                    "finished_at_utc": None, "supervisor_pid": None, "evaluator_pid": None,
                    "returncode": None, "report_file": str(directory / "evaluation.json"),
                    "expected_runs": plan["expected_runs"], "test_seeds": plan["test_seeds"],
                    "policy_seeds": plan["policy_seeds"], "deterministic": deterministic,
                    "model_file": plan["model_file"],
                    "run_dirs": plan.get("run_dirs", [plan.get("run_dir")]),
                    "simulated_time_limit_hours": plan["simulated_time_limit_hours"],
                    "real_process_time_limit": None, "controller": "web_evaluation",
                    "cleanup_confirmed": False,
                    "format_version": plan.get("format_version", 1),
                    "cpu_workers": plan.get("cpu_workers"), "gpu_workers": plan.get("gpu_workers")}
        if plan.get("format_version") == 2:
            metadata["stop_protocol_version"] = 1
        for key in ("base_controllers", "optimized_runs", "reference_run_dir"):
            if key in plan:
                metadata[key] = plan[key]
        if plan.get("resume_source_report"):
            metadata.update(resume_source_report=plan["resume_source_report"],
                            resumed_cases=len(plan["resume_runs"]),
                            pending_cases=plan["expected_runs"] - len(plan["resume_runs"]))
        _atomic_json(directory / "plan.json", plan)
        _atomic_json(directory / "execution.json", metadata)
        supervisor_command = [plan["python_executable"], str(Path(__file__).resolve()), "--supervise", str(directory)]
        options = {"cwd": str(root), "shell": False, "start_new_session": not _IS_WINDOWS}
        if _IS_WINDOWS:
            options["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        process = None
        try:
            with (directory / "supervisor.log").open("x", encoding="utf-8") as output:
                process = subprocess.Popen(supervisor_command, stdout=output, stderr=output, **options)
            _atomic_json(directory / "launch.json", {"supervisor_pid": process.pid})
        except OSError as error:
            metadata.update(status="failed", finished_at_utc=datetime.now(timezone.utc).isoformat(),
                            cleanup_confirmed=process is None,
                            error={"type": type(error).__name__, "message": str(error)})
            if process is not None:
                # The launch succeeded but recording it failed. Only this owned
                # Popen tree may be stopped; never arbitrary PIDs from reports.
                metadata["supervisor_pid"] = process.pid
                try:
                    from apps._internal.web.process_cleanup import _stop_owned_tree
                    _stop_owned_tree(process, supervisor_command)
                    metadata["cleanup_confirmed"] = True
                except BaseException as cleanup_error:
                    metadata["status"] = "cleanup_uncertain"
                    metadata["cleanup_error"] = str(cleanup_error)
            _atomic_json(directory / "execution.json", metadata)
            raise
        return {**metadata, "directory": str(directory), "supervisor_pid": process.pid}


def _supervise(directory: Path) -> int:
    """Internal background worker. This is not a second web interface."""
    metadata = _read_json(directory / "execution.json")
    saved = _read_json(directory / "plan.json")
    process = None
    code = 1
    forced_stop = False
    metadata.update(supervisor_pid=os.getpid(), cleanup_confirmed=False)
    try:
        _atomic_json(directory / "execution.json", metadata)
        if saved.get("format_version") == 2 and _comparison_stop_requested(directory):
            # A stop during startup must not launch even an evaluator/worker.
            # The normal report builder can safely checkpoint the validated
            # empty/reused subset because it reads the signal before pools.
            from apps._internal.comparison.parallel_control_comparison import run_comparison

            report = run_comparison(saved)
            metadata.update(status="failed", interrupted=True, stop_requested=True,
                            stop_reason="user_request", returncode=1,
                            cleanup_confirmed=report.get("cleanup_confirmed") is True)
            return 1
        if saved.get("format_version") == 2:
            if saved.get("resume_source_report"):
                plan = _comparison_resume_plan(saved["resume_source_report"], Path(saved["project_root"]))
            else:
                plan = build_comparison_plan(
                    saved["run_dirs"], project_root=saved["project_root"],
                    python_executable=saved["python_executable"], model_file=saved["model_file"],
                    optimized_weights=saved["optimized_weights"], modes=saved["modes"],
                    cpu_workers=saved["cpu_workers"], policy_seeds=saved["policy_seeds"] or (),
                    optimization_provenance=saved["optimization_provenance"], test_seeds=saved["test_seeds"],
                    base_controllers=saved.get("base_controllers"),
                    optimized_runs=saved.get("optimized_runs"), reference_run_dir=saved.get("reference_run_dir"),
                    **_context_options(saved),
                )
            plan.update(report_file=str(directory / "evaluation.json"), progress_file=str(directory / "progress.json"))
        else:
            plan = build_evaluation_plan(saved["run_dir"], saved["deterministic"],
                                         project_root=saved["project_root"], python_executable=saved["python_executable"],
                                         policy_seeds=saved["policy_seeds"] or (), comparisons=saved["comparisons"],
                                         model_file=saved["model_file"])
        if plan != saved:
            raise ValueError("Eingabedateien oder Auswertungseinstellungen wurden vor dem Start verändert.")
        report_path = directory / "evaluation.json"
        if report_path.exists():
            raise ValueError("Ein vorhandener Auswertungsbericht wird nicht überschrieben.")
        if plan.get("format_version") == 2 and _comparison_stop_requested(directory):
            from apps._internal.comparison.parallel_control_comparison import run_comparison

            report = run_comparison(plan)
            metadata.update(status="failed", interrupted=True, stop_requested=True,
                            stop_reason="user_request", returncode=1,
                            cleanup_confirmed=report.get("cleanup_confirmed") is True)
            return 1
        command = _command(plan, directory)
        with (directory / "stdout.log").open("x", encoding="utf-8") as stdout, \
                (directory / "stderr.log").open("x", encoding="utf-8") as stderr:
            options = {"cwd": plan["project_root"], "shell": False,
                       "start_new_session": not _IS_WINDOWS}
            if _IS_WINDOWS:
                options["creationflags"] = subprocess.CREATE_NO_WINDOW
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr, **options)
            metadata.update(status="running", supervisor_pid=os.getpid(), evaluator_pid=process.pid,
                            command=command, python_executable=plan["python_executable"])
            _atomic_json(directory / "execution.json", metadata)
            stop_started = None
            while True:
                try:
                    code = process.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    if plan.get("format_version") == 2 and _comparison_stop_requested(directory):
                        if stop_started is None:
                            stop_started = monotonic()
                            metadata["stop_requested"] = True
                            _atomic_json(directory / "execution.json", metadata)
                        elif monotonic() - stop_started >= 30.0:
                            # The evaluator normally aborts its owned pools in
                            # <=250 ms. Only its actual Popen tree is a bounded
                            # fallback if that cooperative cleanup gets stuck.
                            from apps._internal.web.process_cleanup import _stop_owned_tree

                            metadata["interrupted"] = True
                            try:
                                _stop_owned_tree(process, command)
                            except BaseException as cleanup_error:
                                # Reaping the launcher alone cannot undo a
                                # failed tree cleanup or prove its workers gone.
                                metadata.update(status="cleanup_uncertain", cleanup_uncertain=True,
                                                cleanup_error=str(cleanup_error))
                                raise
                            forced_stop = True
                            code = process.returncode if process.returncode is not None else 1
                            break
        metadata["returncode"] = code
        unchanged = True
        for path, digest in plan["input_hashes"].items():
            if not Path(path).is_file() or _sha256(Path(path)) != digest:
                unchanged = False
                break
        metadata["inputs_unchanged"] = unchanged
        stopping = plan.get("format_version") == 2 and _comparison_stop_requested(directory)
        if stopping and (forced_stop or not report_path.exists()):
            from apps._internal.comparison.parallel_control_comparison import (
                preserve_interrupted_report, run_comparison,
            )

            if report_path.exists():
                report = preserve_interrupted_report(plan, cleanup_confirmed=True)
            else:
                report = run_comparison(plan)
        else:
            report = _read_json(report_path)
        if stopping and report.get("interrupted"):
            metadata.update(interrupted=True, stop_requested=True, stop_reason="user_request")
        if report.get("cleanup_uncertain") or report.get("cleanup_confirmed") is False:
            metadata["cleanup_uncertain"] = True
            raise RuntimeError("Die Bereinigung der eigenen Vergleichsworker ist nicht bestätigt.")
        if report.get("interrupted"):
            if not stopping:
                raise ValueError("Ein unterbrochener Bericht enthält keine passende Stoppanforderung.")
            metadata.update(status="failed", interrupted=True, stop_requested=True,
                            stop_reason="user_request", cleanup_confirmed=True)
            return code or 1
        if code != 0 or report.get("status") != "finished" or not unchanged:
            raise RuntimeError(f"Auswertung nicht erfolgreich abgeschlossen (Endcode {code}).")
        if not isinstance(report.get("runs"), list) or len(report["runs"]) != plan["expected_runs"]:
            raise ValueError("Der Abschlussbericht enthält nicht alle angeforderten Läufe.")
        metadata["status"] = "finished"
    except BaseException as error:
        metadata["status"] = "failed"
        if metadata.get("cleanup_uncertain"):
            metadata["status"] = "cleanup_uncertain"
        metadata["error"] = {"type": type(error).__name__, "message": str(error)}
        if process is not None and process.poll() is None:
            try:
                from apps._internal.web.process_cleanup import _stop_owned_tree
                _stop_owned_tree(process, metadata.get("command", []))
            except BaseException as cleanup_error:
                metadata["status"] = "cleanup_uncertain"
                metadata["cleanup_error"] = str(cleanup_error)
        if metadata.get("interrupted") and (directory / "evaluation.json").exists():
            try:
                from apps._internal.comparison.parallel_control_comparison import preserve_interrupted_report

                preserve_interrupted_report(saved, cleanup_confirmed=metadata["status"] != "cleanup_uncertain")
            except (OSError, ValueError, TypeError, KeyError) as checkpoint_error:
                metadata["checkpoint_error"] = str(checkpoint_error)
        code = code or 1
    finally:
        if metadata.get("status") == "cleanup_uncertain" or metadata.get("cleanup_uncertain"):
            metadata["cleanup_confirmed"] = False
        elif process is None or process.poll() is not None:
            metadata["cleanup_confirmed"] = True
        else:
            metadata.update(status="cleanup_uncertain", cleanup_confirmed=False,
                            cleanup_error="Der eigene Auswertungsprozess ist nicht bestätigt beendet.")
        metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(directory / "execution.json", metadata)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervise", type=Path, required=True)
    args = parser.parse_args(argv)
    return _supervise(args.supervise.resolve())


if __name__ == "__main__":
    # The supervisor may be invoked by absolute file path, not python -m.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    raise SystemExit(main())
