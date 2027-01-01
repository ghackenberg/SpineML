"""Findet Fabrikbeispiele, gespeicherte Heuristikgewichte und fertige Netze.

Hier werden nur Dateien gelesen. Die Fabriken werden erst in den
Simulationsworkern aufgebaut.
"""

from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path
import re

from SpineML.SimulationExecution.FactoryIdentity import model_file_matches


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Ein JSON-Objekt ist erforderlich: {path.name}")
    return value


def _example_order(example):
    order = []
    for part in re.split(r"(\d+)", example["id"]):
        if part.isdigit():
            order.append(int(part))
        else:
            order.append(part)
    return (example["path"].parent.name == "factory_configurations", order)


def discover_examples(project_root=None) -> list[dict]:
    """Liest die Beschreibungen der Beispieldateien, ohne sie auszuführen."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    directories = (root / "sources/simulationexamples", root / "factory_configurations")
    examples = []

    for path in (path for directory in directories for path in directory.glob("*.py")):
        if path.name.startswith("_"):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            assignments = {}
            names = set()
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    targets = node.targets
                elif isinstance(node, ast.AnnAssign):
                    targets = [node.target]
                else:
                    continue

                for target in targets:
                    if not isinstance(target, ast.Name):
                        continue
                    names.add(target.id)
                    if target.id in ("EXAMPLE_TITLE", "EXAMPLE_DESCRIPTION"):
                        value = ast.literal_eval(node.value)
                        if isinstance(value, str):
                            assignments[target.id] = value

            if "layout" not in names or "scenario" not in names:
                continue
        except (OSError, UnicodeError, SyntaxError, ValueError, TypeError):
            continue

        default_label = path.stem.replace("example-", "Example ")
        default_label = default_label.replace("_", " ").capitalize()
        label = assignments.get("EXAMPLE_TITLE", default_label)
        parts = path.stem.split("_")
        if len(parts) == 2 and parts[0] == "example" and parts[1].isdigit():
            label = "Example " + parts[1]
        description = "SpineML-Fabrik mit Layout und Auftragskonfiguration."
        examples.append({
            "id": path.stem,
            "label": label,
            "path": path.resolve(),
            "description": assignments.get("EXAMPLE_DESCRIPTION", description),
        })

    examples.sort(key=_example_order)
    return examples


def _weight_file_order(path):
    newest_first = -path.stat().st_mtime
    return newest_first, str(path)


def reuse_saved_weights(model_file, *, project_root=None, global_weights=None):
    """Findet die neuesten fertigen Gewichte für genau diese Fabrik und Bewertung."""
    from apps._internal.comparison.comparison_jobs import _optimized_payload

    root = Path(project_root or PROJECT_ROOT).resolve()
    factory = Path(model_file).resolve()
    candidates = list((root / "rl_runs/optimization").glob("*/heuristic_weights.json"))
    candidates.sort(key=_weight_file_order)

    for path in candidates:
        try:
            payload = _read_json(path)
            provenance = payload.get("provenance")
            if not isinstance(provenance, dict):
                continue
            if provenance.get("status") != "finished":
                continue

            configuration = provenance.get("configuration")
            if not isinstance(configuration, dict):
                continue
            if not model_file_matches(factory, configuration.get("model_sha256")):
                continue
            if global_weights is not None and configuration.get("global_weights") != global_weights:
                continue

            _optimized_payload(payload)
            return deepcopy(payload), path.resolve()
        except (OSError, UnicodeError, ValueError, TypeError, KeyError):
            continue
    return None, None


def _saved_model_order(path, root):
    priority = 1
    if path.parent.name == "mc_masked_baseline_1000":
        priority = 0
    if path.parent.parent in (root / "rl_runs/training", root / "trained_models/monte-carlo"):
        try:
            job = _read_json(root / "rl_runs/training_jobs" / path.parent.name / "execution.json")
            if job.get("controller") == "web_training" and job.get("status") == "finished":
                priority = -1
        except (OSError, UnicodeError, ValueError, TypeError):
            pass
    newest_first = -path.stat().st_mtime
    return priority, newest_first, str(path)


def _manifest_paths(root):
    paths = list((root / "trained_models/monte-carlo").glob("**/manifest.json"))
    paths.extend((root / "rl_runs/training").glob("**/manifest.json"))
    paths.extend((root / "rl_runs").glob("*/manifest.json"))
    paths = list(set(paths))

    def model_order(path):
        return _saved_model_order(path, root)

    paths.sort(key=model_order)
    return paths


def list_trained_models(model_file, *, project_root=None, optimization_provenance=None,
                        global_weights=None):
    """Findet alle vollständig trainierten Netze für diese Fabrik und Bewertung."""
    from apps._internal.comparison.comparison_jobs import build_evaluation_plan
    from SpineML.Control.RLPolicy.Shared.TrainingSetup import validate_training_context

    root = Path(project_root or PROJECT_ROOT).resolve()
    factory = Path(model_file).resolve()
    provenance = {}
    if isinstance(optimization_provenance, dict):
        provenance = optimization_provenance
    configuration = provenance.get("configuration") or {}
    expected_hash = configuration.get("model_sha256")
    if expected_hash is not None and not model_file_matches(factory, expected_hash):
        return []

    expected_weights = global_weights
    if expected_weights is None:
        expected_weights = configuration.get("global_weights")
    search_seeds = set(configuration.get("seeds") or [])
    search_seeds.update(configuration.get("baseline_seeds") or [])

    models = []
    for path in _manifest_paths(root):
        try:
            manifest = _read_json(path)
            context = manifest.get("artifact_context")
            if not isinstance(context, dict):
                continue
            if not model_file_matches(factory, context.get("model_sha256")):
                continue
            if expected_weights is not None and context.get("global_weights") != expected_weights:
                continue

            report = _read_json(path.with_name("training_report.json"))
            # Erst der beendete Hintergrundauftrag bestätigt den Trainingsabschluss.
            job_status = root / "rl_runs/training_jobs" / path.parent.name / "execution.json"
            if job_status.is_file():
                execution = _read_json(job_status)
                if execution.get("status") != "finished":
                    continue
                if execution.get("inputs_unchanged") is False:
                    continue
                if execution.get("output_dir") and Path(execution["output_dir"]).resolve() != path.parent.resolve():
                    continue

            episodes = report.get("episodes")
            requested = manifest.get("requested_episodes", report.get("requested_episodes"))
            if report.get("status") != "finished":
                continue
            if type(episodes) is not int or episodes < 1:
                continue
            if type(requested) is not int or requested < 1 or episodes < requested:
                continue
            if search_seeds & set(manifest.get("evaluation_seeds") or []):
                continue

            plan = build_evaluation_plan(path.parent, True, project_root=root, model_file=factory)
            if Path(plan["checkpoint"]).stat().st_size == 0:
                continue
            validate_training_context(context, factory)
            models.append(path.parent.resolve())
        except (OSError, UnicodeError, ValueError, TypeError, KeyError, ImportError):
            continue
    return models


def find_trained_model(model_file, *, project_root=None, optimization_provenance=None,
                       global_weights=None):
    """Liefert den bevorzugten passenden Netzstand; startet kein Training."""
    models = list_trained_models(model_file, project_root=project_root,
                                 optimization_provenance=optimization_provenance,
                                 global_weights=global_weights)
    if models:
        return models[0]
    return None
