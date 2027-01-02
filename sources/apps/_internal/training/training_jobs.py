"""Explicit background Monte-Carlo training jobs for the single web interface.

No Torch imports and no training on import, discovery or progress reads. Only
``start_training`` launches a hidden owner process after a user's start click.
Progress, logs and results are displayed in the web interface.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[4]
_IS_WINDOWS = os.name == "nt"
_NONTERMINAL = {"starting", "running", "stopping", "cleanup_uncertain"}
_STOP_POLL_SECONDS = 0.25
_CHECKPOINT_PROGRESS = re.compile(r"Trainingsstand gesichert:\s*(\d+)\s*/\s*(\d+)")
_DEVELOPMENT = re.compile(r"(?m)^Entwicklungsprüfung\s+(\d+):\s*(\w+)[^\r\n]*$")


class TrainingBusyError(RuntimeError):
    """Another owned training/evaluation is active or cannot be safely ruled out."""


def _read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Ein JSON-Objekt ist erforderlich: {path}")
    return value


def _helpers():
    # Local import also permits the evaluator to check running_trainings without
    # a module-import cycle. This module never imports a neural library.
    from apps._internal.comparison import comparison_jobs as comparison_controller
    return comparison_controller


def _factory_path(model_file, root):
    factory = Path(model_file)
    if factory.is_absolute():
        candidates = [factory]
    else:
        candidates = [root / factory, root / "sources/simulationexamples" / factory]
    for path in candidates:
        if path.is_file():
            factory = path.resolve()
            if factory.suffix.lower() != ".py":
                break
            return factory
    raise ValueError("Eine vorhandene Python-Fabrikdatei ist erforderlich.")


def default_training_settings():
    """Vorgaben für ein neues Netz; jeder Aufruf liefert ein eigenes Dictionary."""
    from apps._internal.worker_limits import logical_cpu_count

    return {
        "episodes": 1000, "workers": min(2, logical_cpu_count()), "episodes_per_update": 2,
        "batch_size": 64, "learning_rate": 0.0001, "gamma": 1.0,
        "baseline_mode": "past-total-return", "embedding_dim": 32, "hidden_dim": 64,
        "mask_wait": True, "seed": 201, "train_seeds": list(range(1, 31)),
        "baseline_seeds": list(range(31, 41)), "development_seeds": [41, 42],
        "evaluation_seeds": list(range(91, 101)), "development_every": 100,
        "checkpoint_every": 1, "limit_safety_factor": 2.0,
        "unfinished_job_weight": 20.0, "time_limit_penalty": 30.0,
        "training_wait_weight": 0.0,
    }


def validate_training_settings(settings=None, *, workers=None):
    """Prüft Formulareingaben, bevor Ordner oder Prozesse angelegt werden."""
    from apps._internal.worker_limits import logical_cpu_count

    values = default_training_settings()
    if settings is not None:
        if not isinstance(settings, dict):
            raise ValueError("Trainingseinstellungen müssen ein Dictionary sein.")
        unknown = set(settings) - set(values)
        if unknown:
            raise ValueError("Unbekannte Trainingseinstellung: " + ", ".join(sorted(unknown)))
        values.update(settings)
    if workers is not None:
        values["workers"] = workers
    for name in ("episodes", "workers", "episodes_per_update", "batch_size", "embedding_dim",
                 "hidden_dim", "development_every", "checkpoint_every"):
        if type(values[name]) is not int or values[name] < 1:
            raise ValueError(f"{name} muss eine positive ganze Zahl sein.")
    worker_limit = logical_cpu_count()
    if values["workers"] > worker_limit:
        raise ValueError(f"Auf diesem PC sind höchstens {worker_limit} Simulations-Worker vorgesehen.")
    if type(values["seed"]) is not int or not 0 <= values["seed"] <= 2**32 - values["workers"]:
        raise ValueError("Der Trainings-Seed einschließlich Worker-Versatz muss zwischen 0 und 2**32-1 liegen.")
    for name in ("learning_rate", "gamma", "limit_safety_factor", "unfinished_job_weight",
                 "time_limit_penalty", "training_wait_weight"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} muss eine endliche Zahl sein.")
        values[name] = float(value)
    if values["learning_rate"] <= 0 or not 0 <= values["gamma"] <= 1:
        raise ValueError("Die Lernrate muss positiv sein; Gamma muss zwischen 0 und 1 liegen.")
    if values["limit_safety_factor"] <= 1:
        raise ValueError("Der Reservefaktor für die Simulationszeitgrenze muss größer als 1 sein.")
    for name in ("unfinished_job_weight", "time_limit_penalty", "training_wait_weight"):
        if values[name] < 0:
            raise ValueError(f"{name} darf nicht negativ sein.")
    if values["baseline_mode"] not in ("none", "past-episode-mean", "past-total-return"):
        raise ValueError("Unbekannte Lernbaseline.")
    if values["baseline_mode"] == "past-episode-mean" and values["gamma"] != 1:
        raise ValueError("past-episode-mean benötigt Gamma 1.")
    if type(values["mask_wait"]) is not bool:
        raise ValueError("mask_wait muss True oder False sein.")
    if values["mask_wait"] and values["training_wait_weight"]:
        raise ValueError("Bei aktiver Wartemaske muss das Gewicht der freiwilligen Wartequote 0 bleiben.")
    used = set()
    for name in ("train_seeds", "baseline_seeds", "development_seeds", "evaluation_seeds"):
        group = values[name]
        if not isinstance(group, (list, tuple)) or not group:
            raise ValueError(f"{name} benötigt mindestens einen Seed.")
        if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in group):
            raise ValueError(f"{name} benötigt ganze Seeds zwischen 0 und 2**32-1.")
        if len(set(group)) != len(group) or used.intersection(group):
            raise ValueError("Seeds dürfen sich weder innerhalb einer Gruppe noch zwischen den Gruppen wiederholen.")
        used.update(group)
        values[name] = list(group)
    if len(values["baseline_seeds"]) < 2:
        raise ValueError("Für die automatische Zeitgrenze werden mindestens zwei Referenz-Seeds benötigt.")
    return values


def _plan_settings(plan):
    values = default_training_settings()
    for name in values:
        if name in plan:
            values[name] = plan[name]
    return values


def _current_global_weights(root):
    """Liest nur die festen Bewertungsgewichte, ohne die Oberfläche auszuführen."""
    source = root / "sources/apps/web_app.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_global_evaluation":
            for child in ast.walk(node):
                if (isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                        and child.func.id == "GlobalSimulationWeights"):
                    try:
                        return {item.arg: ast.literal_eval(item.value) for item in child.keywords}
                    except (ValueError, TypeError) as error:
                        raise ValueError("Die globalen Bewertungsgewichte sind nicht fest lesbar.") from error
    raise ValueError("Die globalen Bewertungsgewichte fehlen in der Anwendung.")


def build_training_plan(model_file, *, project_root=None, python_executable=None, workers=None, settings=None):
    """Beschreibt einen neuen Lauf, ohne die Fabrik oder das Netz auszuführen."""
    settings = validate_training_settings(settings, workers=workers)
    root = Path(project_root or PROJECT_ROOT).resolve()
    factory = _factory_path(model_file, root)
    trainer = root / "sources/apps/_internal/training/train_monte_carlo.py"
    if not trainer.is_file():
        raise ValueError("Das Monte-Carlo-Trainingsprogramm fehlt im Projekt.")
    helper = _helpers()
    paths = [factory, trainer, root / "sources/apps/web_app.py"]
    paths.extend((root / "sources/SpineML").rglob("*.py"))
    helper_files = (
        "monte_carlo_training.py", "monte_carlo_reports.py", "training_checkpoints.py",
        "training_history.py", "training_jobs.py")
    for name in helper_files:
        paths.append(root / "sources/apps/_internal/training" / name)
    paths.append(root / "sources/apps/_internal/comparison/evaluate_trained_policy.py")
    inputs = {}
    for path in paths:
        if path.is_file():
            inputs[str(path.resolve())] = helper._sha256(path)
    return {"format_version": 2, "kind": "monte_carlo_web_training", "project_root": str(root),
            "python_executable": str(Path(python_executable or sys.executable).resolve()),
            "trainer": str(trainer), "model_file": str(factory),
            "model_sha256": helper._sha256(factory), "algorithm": "monte-carlo", "device": "cuda",
            "global_weights": _current_global_weights(root),
            **settings,
            "input_hashes": inputs}


def _command(plan):
    if plan.get("resume"):
        command = [plan["python_executable"], "-u", plan["trainer"], "--resume", plan["output_dir"],
                   "--model", plan["model_file"]]
        if plan.get("stop_request_file"):
            command.extend(["--stop-request-file", plan["stop_request_file"]])
        return command
    settings = _plan_settings(plan)
    command = [plan["python_executable"], "-u", plan["trainer"], "--algorithm", "monte-carlo",
               "--device", "cuda", "--model", plan["model_file"], "--output", plan["output_dir"],
               "--episodes", str(settings["episodes"])]
    for name in ("workers", "episodes_per_update", "seed", "batch_size", "learning_rate", "gamma",
                 "baseline_mode", "embedding_dim", "hidden_dim", "training_wait_weight", "unfinished_job_weight",
                 "time_limit_penalty", "development_every", "checkpoint_every", "limit_safety_factor"):
        command.extend(["--" + name.replace("_", "-"), str(settings[name])])
    for name in ("train_seeds", "baseline_seeds", "development_seeds", "evaluation_seeds"):
        command.append("--" + name.replace("_", "-"))
        command.extend(str(seed) for seed in settings[name])
    if settings["mask_wait"]:
        command.append("--mask-wait")
    if plan.get("stop_request_file"):
        command.extend(["--stop-request-file", plan["stop_request_file"]])
    return command


def _validate_provenance(value, plan):
    """Check optimization origin without importing/executing the Streamlit app."""
    if value is None:
        return
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

    json.dumps(value, allow_nan=False)
    if not isinstance(value, dict) or value.get("status") != "finished":
        raise ValueError("Nur vollständig abgeschlossene Optimierungsherkunft darf übernommen werden.")
    configuration = value.get("configuration")
    if (not isinstance(configuration, dict)
            or not model_file_matches(plan["model_file"], configuration.get("model_sha256"))):
        raise ValueError("Die Optimierungsherkunft passt nicht zur ausgewählten Fabrik.")
    source = Path(plan["project_root"]) / "sources/apps/web_app.py"
    if source.is_file():
        tree = ast.parse(source.read_text(encoding="utf-8-sig"))
        weights = None
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_global_evaluation":
                for child in ast.walk(node):
                    if (isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                            and child.func.id == "GlobalSimulationWeights"):
                        try:
                            weights = {}
                            for item in child.keywords:
                                weights[item.arg] = ast.literal_eval(item.value)
                        except (ValueError, TypeError):
                            weights = None
        if weights is None or configuration.get("global_weights") != weights:
            raise ValueError("Die Optimierung verwendete andere oder nicht prüfbare globale Trainingsziele.")


def _tail(path, max_bytes=65_536):
    from apps._internal.comparison.comparison_progress import read_log_tail
    try:
        return read_log_tail(path, max_bytes=max_bytes)
    except OSError:
        return ""


def _last_jsonl(path, counter):
    text = _tail(path)
    records = []
    for line in text.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue  # Concurrent/incomplete last writes are not progress.
        if isinstance(value, dict) and type(value.get(counter)) is int and value[counter] >= 0:
            records.append(value)
    if not records:
        return {}
    latest = records[0]
    for record in records:
        if record[counter] > latest[counter]:
            latest = record
    return latest


def _finished_artifacts(plan):
    """Verify completion from plain metadata; do not deserialize neural weights."""
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

    output = Path(plan["output_dir"])
    report = _read_json(output / "training_report.json")
    manifest = _read_json(output / "manifest.json")
    context = manifest.get("artifact_context") or {}
    target = plan["episodes"]
    if (report.get("status") != "finished" or type(report.get("episodes")) is not int
            or report["episodes"] != target
            or report.get("requested_episodes", target) != target
            or manifest.get("algorithm") != "TianshouREINFORCE"
            or manifest.get("requested_episodes") != target
            or manifest.get("policy_class") not in ("MonteCarloPolicy", "ReinforcePolicy")
            or context.get("schema_version") != 6
            or not model_file_matches(plan["model_file"], context.get("model_sha256"))):
        raise ValueError(f"Das Training ist noch nicht mit {target} Episoden und passender Fabrik abgeschlossen.")
    for name in ("model.pt", "training_checkpoint.pt", "manifest.json"):
        path = output / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Der vollständige Trainingsabschluss fehlt: {name}")
    return report


def _saved_progress(output, logs, target):
    """Zählt nur bestätigte Sicherungen, nicht schon gesammelte neue Episoden."""
    progress = {"episodes": 0, "collections": 0, "gradient_updates": 0}
    try:
        saved = _read_json(output / "checkpoint_progress.json")
        manifest = _read_json(output / "manifest.json")
        filename = saved.get("checkpoint_file")
        if (not isinstance(filename, str) or Path(filename).name != filename
                or filename != manifest.get("training_checkpoint_file")
                or saved.get("training_run_id") != manifest.get("training_run_id")
                or not (output / filename).is_file() or (output / filename).stat().st_size == 0):
            raise ValueError("Die Fortschrittsangabe passt nicht zur Trainingssicherung.")
        if "training_signature" in saved:
            from apps._internal.training.training_checkpoints import training_signature
            if saved["training_signature"] != training_signature(manifest):
                raise ValueError("Die Fortschrittsangabe gehört zu anderen Trainingseinstellungen.")
        if "checkpoint_sha256" in saved:
            if saved["checkpoint_sha256"] != _helpers()._sha256(output / filename):
                raise ValueError("Checkpoint und Fortschrittsdatei wurden nicht gemeinsam gesichert.")
        for name in progress:
            if type(saved.get(name)) is not int or saved[name] < 0:
                raise ValueError("Ungültiger gespeicherter Fortschritt.")
        if saved["episodes"] > target:
            raise ValueError("Die Sicherung überschreitet das Trainingsziel.")
        progress.update({name: saved[name] for name in progress})
        return progress
    except (OSError, ValueError, TypeError, KeyError):
        pass
    # Ältere Läufe haben noch keine separate Fortschrittsdatei. Die Meldung
    # wird erst nach dem erfolgreichen atomaren Schreiben ausgegeben.
    for match in _CHECKPOINT_PROGRESS.finditer(logs):
        if int(match.group(2)) == target:
            progress["episodes"] = max(progress["episodes"], min(target, int(match.group(1))))
    return progress


def _check_inputs(plan):
    helper = _helpers()
    if not isinstance(plan.get("input_hashes"), dict) or not plan["input_hashes"]:
        raise ValueError("Die Herkunft des Trainingsprogramms fehlt.")
    root = Path(plan["project_root"]).resolve()
    orchestration_files = {root / "sources/apps/web_app.py",
                           root / "sources/apps/_internal/training/training_jobs.py",
                           root / "sources/SpineML/SimulationExecution/ParallelSimulationRunner.py"}
    for filename, digest in plan["input_hashes"].items():
        path = Path(filename)
        if not path.is_absolute():
            path = root / path
        path = Path(os.path.abspath(path))
        # Oberfläche, Auftragsverwaltung und reine Poolsteuerung führen keine
        # Lernupdates aus. Nur diese drei exakten, unverlinkten Pfade sind frei.
        # Fabrik, Encoder, Reward, Trainer und Checkpoint-Code bleiben streng geprüft.
        if path in orchestration_files and path.is_file():
            components = [path]
            components.extend(parent for parent in path.parents if parent.is_relative_to(root))
            if all(not component.is_symlink()
                   and not getattr(component.lstat(), "st_file_attributes", 0) & 0x400
                   for component in components):
                continue
        if not path.is_file() or helper._sha256(path) != digest:
            raise ValueError("Fabrik oder Trainingsprogramm wurden seit dem Start verändert. "
                             "Dieser Lauf kann nicht unverändert fortgesetzt werden.")


def _managed_job(directory, project_root=None):
    directory = Path(directory).resolve()
    plan = _read_json(directory / "plan.json")
    root = Path(project_root or plan["project_root"]).resolve()
    if root != Path(plan["project_root"]).resolve() or directory.parent != root / "rl_runs/training_jobs":
        raise ValueError("Nur eigene Trainingsaufträge dieses Projekts dürfen geändert werden.")
    output = Path(plan["output_dir"]).resolve()
    if output.parent not in (root / "trained_models/monte-carlo", root / "rl_runs/training"):
        raise ValueError("Der Modellordner gehört nicht zu diesem Projekt.")
    return directory, plan, root


def _resume_manifest(plan):
    from apps._internal.training.training_checkpoints import read_resume_manifest
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

    manifest = read_resume_manifest(plan["output_dir"])
    settings = manifest["training_settings"]
    if settings.get("episodes") != plan["episodes"]:
        raise ValueError("Trainingsziel und gespeicherter Lernstand widersprechen sich.")
    if not model_file_matches(plan["model_file"], manifest.get("artifact_context", {}).get("model_sha256")):
        raise ValueError("Die Fabrik passt nicht zur gespeicherten Trainingssicherung.")
    for name in default_training_settings():
        if name in settings and name in plan and settings[name] != plan[name]:
            raise ValueError(f"Die gespeicherte Trainingseinstellung {name} wurde verändert.")
    checkpoint = Path(plan["output_dir"]) / manifest["training_checkpoint_file"]
    if checkpoint.stat().st_size == 0:
        raise ValueError("Die Trainingssicherung ist leer.")
    return manifest


def _process_state(metadata, launch):
    """Use stored process creation times, not a bare historical PID."""
    helper = _helpers()
    if metadata.get("status") == "cleanup_uncertain":
        return "cleanup_uncertain", True, "Die Bereinigung eigener Trainingsprozesse ist nicht bestätigt."
    candidates = [(metadata.get("supervisor_pid") or launch.get("supervisor_pid"),
                   metadata.get("supervisor_created_at_utc") or launch.get("supervisor_created_at_utc")),
                  (metadata.get("trainer_pid"), metadata.get("trainer_created_at_utc"))]
    uncertain = False
    has_pid = False
    for pid, identity in candidates:
        if pid is None:
            continue
        has_pid = True
        snapshot = helper._process_snapshot(pid)
        if snapshot["alive"] is None:
            uncertain = True
        elif snapshot["alive"]:
            observed = helper._moment(snapshot.get("created_at_utc"))
            expected = helper._moment(identity)
            if expected and observed and abs((observed - expected).total_seconds()) <= 1:
                return "active", True, "Der eigene Trainingsprozess ist aktiv."
            if expected and observed:
                continue  # Diese historische PID gehört inzwischen einem anderen Prozess.
            if expected is None:
                start = helper._moment(metadata.get("started_at_utc"))
                if observed and start and abs((observed - start).total_seconds()) <= 180:
                    return "active", True, "Der eigene Trainingsprozess ist aktiv."
            uncertain = True
    if not has_pid and metadata.get("status") == "failed":
        return "failed", False, "Der Auftrag scheiterte vor dem Start eines Trainingsprozesses."
    if uncertain or not has_pid:
        return "unverified", True, "Der Trainingsprozessstatus ist nicht sicher geklärt."
    protocol = metadata.get("stop_protocol_version", 0)
    modern_owner = type(protocol) is int and protocol >= 1
    cleanup_pending = (metadata.get("status") == "stopping"
                       or modern_owner and metadata.get("status") in _NONTERMINAL)
    if cleanup_pending and not metadata.get("cleanup_confirmed"):
        return "cleanup_uncertain", True, "Das Ende des Besitzprozesses bestätigt noch keine Bereinigung seiner Trainings-Worker."
    return "failed", False, "Der Prozess endete ohne bestätigten vollständigen Trainingsabschluss."


def _training_stop_request(directory, metadata, plan):
    """Read a request for this attempt only; old requests must not stop a resume."""
    try:
        request = _read_json(Path(directory) / "stop_requested.json")
    except (OSError, ValueError, TypeError):
        return None
    if request.get("output_dir") != plan.get("output_dir"):
        return None
    if "attempt" in request and request["attempt"] != metadata.get("attempt", 1):
        return None
    helper = _helpers()
    requested = helper._moment(request.get("requested_at_utc"))
    started = helper._moment(metadata.get("attempt_started_at_utc") or metadata.get("started_at_utc"))
    if requested is None or (started is not None and requested < started):
        return None
    request["mode"] = "immediate" if request.get("mode") == "immediate" else "checkpoint"
    return request


def _dead_training_owners(metadata, launch):
    """An absent owner is necessary, but never sufficient, to release a job."""
    helper = _helpers()
    owners = (
        (metadata.get("supervisor_pid") or launch.get("supervisor_pid"),
         metadata.get("supervisor_created_at_utc") or launch.get("supervisor_created_at_utc")),
        (metadata.get("trainer_pid"), metadata.get("trainer_created_at_utc")),
    )
    found = False
    for pid, created in owners:
        if pid is None:
            continue
        if type(pid) is not int or pid <= 0 or helper._moment(created) is None:
            return False
        found = True
        # A reused PID is deliberately inconclusive here. Never kill or adopt
        # a process from historical metadata, even if its identity differs.
        if helper._process_snapshot(pid).get("alive") is not False:
            return False
    return found


def _orphan_workers_absent(plan):
    from apps._internal.web.training_process_inventory import training_workers_absent

    return training_workers_absent(plan)


def reconcile_orphaned_trainings(project_root=None):
    """Release verifiably abandoned jobs without launching or killing processes.

    Keep checkpoints and logs untouched. Missing process/worker evidence keeps
    the existing safety block; a vanished supervisor alone proves no cleanup.
    """
    from apps._internal.training.training_checkpoints import training_run_lock

    root = Path(project_root or PROJECT_ROOT).resolve()
    helper = _helpers()
    recovered = []
    paths = []
    for path in (root / "rl_runs/training_jobs").glob("*/execution.json"):
        try:
            metadata = _read_json(path)
            if metadata.get("status") not in _NONTERMINAL:
                continue
            try:
                launch = _read_json(path.parent / "launch.json")
            except (OSError, ValueError):
                launch = {}
            if _dead_training_owners(metadata, launch):
                paths.append(path)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    if not paths:
        return recovered
    try:
        with helper._start_lock(root):
            for path in paths:
                try:
                    metadata = _read_json(path)
                    if metadata.get("status") not in _NONTERMINAL:
                        continue
                    directory, plan, _ = _managed_job(path.parent, root)
                    try:
                        launch = _read_json(directory / "launch.json")
                    except (OSError, ValueError):
                        launch = {}
                    if not _dead_training_owners(metadata, launch) or not _orphan_workers_absent(plan):
                        continue
                    output = Path(plan["output_dir"])
                    # Do not create model directories or follow a replaced path
                    # merely to repair administrative metadata.
                    if not output.is_dir() or output.is_symlink() or getattr(output.lstat(), "st_file_attributes", 0) & 0x400:
                        continue
                    with training_run_lock(output):
                        if (_read_json(path) != metadata
                                or not _dead_training_owners(metadata, launch)
                                or not _orphan_workers_absent(plan)):
                            continue
                        progress = _saved_progress(output, _tail(directory / "stdout.log"), plan["episodes"])
                        now = datetime.now(timezone.utc).isoformat()
                        previous = metadata["status"]
                        request = _training_stop_request(directory, metadata, plan)
                        metadata.update(status="interrupted", cleanup_confirmed=True,
                                        episodes=progress["episodes"], finished_at_utc=now,
                                        recovered_at_utc=now, recovered_from_status=previous,
                                        cleanup_evidence="absent_owners_no_python_workers_and_free_training_lock")
                        if request:
                            metadata.update(stopped_by_user=True, stop_mode=request["mode"],
                                            stop_requested_at_utc=request["requested_at_utc"])
                        try:
                            _resume_manifest(plan)
                        except (OSError, ValueError, TypeError, KeyError) as error:
                            metadata["resume_error"] = str(error)
                        else:
                            metadata["status"] = "paused"
                            metadata.pop("resume_error", None)
                        helper._atomic_json(path, metadata)
                        recovered.append(str(directory))
                except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                    # A locked output, unreadable census or corrupt metadata is
                    # not evidence that an unverified job is safe to release.
                    continue
    except helper.EvaluationBusyError:
        pass  # Another start/resume owns the shared lock; try on the next refresh.
    return recovered


def read_training_job(directory):
    """Read bounded progress/log snapshots; never launch or stop a process."""
    directory = Path(directory).resolve()
    metadata = _read_json(directory / "execution.json")
    plan = _read_json(directory / "plan.json")
    output = Path(plan["output_dir"])
    target = plan.get("episodes", 1000)
    if type(target) is not int or target < 1:
        raise ValueError("Das Trainingsziel ist ungültig.")
    logs = _tail(directory / "stdout.log")
    stderr = _tail(directory / "stderr.log")
    episode = _last_jsonl(output / "episodes.jsonl", "episode")
    collection = _last_jsonl(output / "collections.jsonl", "collection")
    saved = _saved_progress(output, logs, target)
    episodes = saved["episodes"]
    if collection.get("episodes", 0) <= episodes:
        saved["collections"] = max(saved["collections"], collection.get("collection", 0))
        saved["gradient_updates"] = max(saved["gradient_updates"], collection.get("gradient_updates", 0))
    phase = "Vorbereitung und Heuristik-Kalibrierung"
    if episodes:
        phase = "Training"
    development = list(_DEVELOPMENT.finditer(logs))
    if development and logs.rstrip().endswith(development[-1].group(0)):
        phase = "Entwicklungsprüfung"
    stop_request = _training_stop_request(directory, metadata, plan)
    stop_protocol = metadata.get("stop_protocol_version", 0)
    immediate_supported = type(stop_protocol) is int and stop_protocol >= 1
    result = {**metadata, "directory": str(directory), "output_dir": str(output),
              "model_file": plan["model_file"], "total_episodes": target, "episodes": episodes,
              "episodes_safe": episodes, "settings": _plan_settings(plan),
              "global_weights": plan.get("global_weights"),
              "model_name": plan.get("model_name") or output.name,
              "episodes_logged": episode.get("episode", 0),
              "collections": saved["collections"],
              "gradient_updates": saved["gradient_updates"],
              "phase": phase, "log_tail": logs, "stderr_tail": stderr,
              "blocks_start": False, "execution_status": metadata.get("status"),
              "resumable": False, "restartable": False, "can_restart": False,
              "stop_requested": stop_request is not None,
              "stop_mode": stop_request["mode"] if stop_request else None,
              "stop_protocol_version": stop_protocol,
              "immediate_stop_supported": immediate_supported}
    try:
        launch = _read_json(directory / "launch.json")
    except (OSError, ValueError):
        launch = {}
    status = metadata.get("status")
    if status in _NONTERMINAL:
        result["status"], result["blocks_start"], result["detail"] = _process_state(metadata, launch)
    elif status == "finished":
        try:
            report = _finished_artifacts(plan)
            result.update(episodes=target, episodes_safe=target, phase="Abgeschlossen",
                          completed_episodes=report.get("completed_episodes"),
                          limit_episodes=report.get("limit_episodes"))
        except (OSError, ValueError, TypeError) as error:
            result.update(status="failed", detail=str(error), phase="Abschluss unvollständig")
    elif status in ("failed", "paused", "interrupted"):
        process_status, blocked, detail = _process_state(metadata, launch)
        if blocked:
            result.update(status=process_status, blocks_start=True, detail=detail)
        elif status == "interrupted":
            result.update(status="interrupted", phase="Gestoppt")
        elif status == "paused":
            result.update(status="paused", phase="Pausiert")
        else:
            result["phase"] = "Fehlgeschlagen"
    else:
        result.update(status="unverified", blocks_start=True, detail="Unbekannter Trainingsstatus.")
    if result["blocks_start"] and result["stop_requested"] and result["status"] == "active":
        phase = "Pause nach der nächsten gesicherten Lernphase angefordert"
        if result["stop_mode"] == "immediate":
            phase = "Training wird gestoppt; letzter gesicherter Lernstand bleibt erhalten"
        elif not immediate_supported:
            phase = "Ältere Trainingsprozessversion: Pause nach der nächsten gesicherten Lernphase angefordert"
        result.update(status="stopping", phase=phase)
    # A previous soft pause may be upgraded to an explicit immediate stop.
    result["can_stop"] = (result["blocks_start"] and result["status"] in ("active", "stopping")
                          and result["stop_mode"] != "immediate")
    if not result["blocks_start"] and result["status"] != "finished":
        try:
            _check_inputs(plan)
            manifest = _resume_manifest(plan)
            result["checkpoint_file"] = str(output / manifest["training_checkpoint_file"])
            # Bei einer Pause nach der letzten Sammlung können noch Prüfungen
            # und der bestätigte Abschluss fehlen. Fortsetzen sammelt dann
            # keine zusätzliche Episode, sondern schließt den Lauf sauber ab.
            result["resumable"] = episodes <= target
            if result["status"] == "interrupted":
                result.update(status="paused", phase="Pausiert")
        except (OSError, ValueError, TypeError, KeyError) as error:
            result["resume_error"] = str(error)
            try:
                _restart_settings(plan, result)
            except (OSError, ValueError, TypeError, RuntimeError) as restart_error:
                result["restart_error"] = str(restart_error)
            else:
                result.update(restartable=True, can_restart=True)
                if result["status"] in ("paused", "interrupted"):
                    result.update(status="interrupted", phase="Gestoppt; Vorbereitung erneut starten")
    elapsed = metadata.get("elapsed_seconds", 0.0)
    if result["blocks_start"]:
        started = _helpers()._moment(metadata.get("attempt_started_at_utc") or metadata.get("started_at_utc"))
        if started:
            elapsed = metadata.get("elapsed_seconds_before_attempt", 0.0) + max(
                0.0, (datetime.now(timezone.utc) - started).total_seconds())
    result["elapsed_seconds"] = elapsed
    return result


def training_jobs(project_root=None):
    root = Path(project_root or PROJECT_ROOT).resolve()
    reconcile_orphaned_trainings(root)
    rows = []
    for path in (root / "rl_runs/training_jobs").glob("*/execution.json"):
        try:
            rows.append(read_training_job(path.parent))
        except (OSError, ValueError, TypeError, KeyError) as error:
            rows.append({"directory": str(path.parent), "status": "unverified", "blocks_start": True,
                         "episodes": 0, "total_episodes": 1000, "detail": str(error)})
    def start_time(row):
        return row.get("started_at_utc", ""), row["directory"]

    rows.sort(key=start_time, reverse=True)
    return rows


def running_trainings(project_root=None):
    running = []
    for job in training_jobs(project_root):
        if job.get("blocks_start"):
            running.append(job)
    return running


def _assert_no_active_jobs(root):
    from apps._internal.optimization.optimization_export import running_optimizations
    from apps._internal.visualization.visual_simulation_jobs import running_visualizations

    if any(job.get("blocks_start") for job in running_visualizations(project_root=root)):
        raise TrainingBusyError("Es läuft bereits eine Visualisierung, oder ihr Prozessstatus ist unklar.")
    if running_optimizations(root):
        raise TrainingBusyError("Es läuft bereits eine heuristische Gewichtssuche.")
    if running_trainings(root):
        raise TrainingBusyError("Es läuft bereits ein Training, oder sein Prozessstatus ist unklar.")
    for row in _helpers().running_evaluations(root):
        if row.get("blocks_start"):
            raise TrainingBusyError("Es läuft bereits ein Steuerungsvergleich, oder sein Prozessstatus ist unklar.")


def _launch_owner(plan, directory, metadata):
    helper = _helpers()
    metadata["cleanup_confirmed"] = False
    metadata["stop_protocol_version"] = 1
    helper._atomic_json(directory / "plan.json", plan)
    helper._atomic_json(directory / "launch.json", {})
    helper._atomic_json(directory / "execution.json", metadata)
    supervisor_command = [plan["python_executable"], "-u", str(Path(__file__).resolve()), "--supervise", str(directory)]
    options = {"cwd": plan["project_root"], "shell": False, "start_new_session": not _IS_WINDOWS}
    if _IS_WINDOWS:
        options["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    process = None
    try:
        with (directory / "supervisor.log").open("a", encoding="utf-8") as output_stream:
            process = subprocess.Popen(supervisor_command, stdout=output_stream, stderr=output_stream, **options)
        identity = helper._process_snapshot(process.pid).get("created_at_utc")
        helper._atomic_json(directory / "launch.json", {"supervisor_pid": process.pid,
                                                       "supervisor_created_at_utc": identity})
    except (OSError, ValueError) as error:
        metadata.update(status="failed", error={"type": type(error).__name__, "message": str(error)},
                        finished_at_utc=datetime.now(timezone.utc).isoformat())
        if process is not None:
            metadata["supervisor_pid"] = process.pid
            try:
                from apps._internal.web.process_cleanup import _stop_owned_tree
                _stop_owned_tree(process, supervisor_command)
            except BaseException as cleanup_error:
                metadata.update(status="cleanup_uncertain", cleanup_error=str(cleanup_error))
        helper._atomic_json(directory / "execution.json", metadata)
        raise
    return {**metadata, "directory": str(directory), "supervisor_pid": process.pid,
            "blocks_start": True}


def start_training(model_file, *, project_root=None, workers=None, settings=None, model_name=None,
                   optimization_provenance=None, global_weights=None, allow_retraining=False):
    """Create exactly one fresh training job on an explicit UI button click."""
    if type(allow_retraining) is not bool:
        raise ValueError("allow_retraining muss True oder False sein.")
    plan = build_training_plan(model_file, project_root=project_root, workers=workers, settings=settings)
    if model_name is None:
        model_name = Path(plan["model_file"]).stem
    if not isinstance(model_name, str) or not model_name.strip() or len(model_name.strip()) > 80:
        raise ValueError("Der Modellname muss 1 bis 80 Zeichen enthalten.")
    plan["model_name"] = model_name.strip()
    _validate_provenance(optimization_provenance, plan)
    plan["optimization_provenance"] = optimization_provenance
    helper = _helpers()
    root = Path(plan["project_root"])
    reconcile_orphaned_trainings(root)
    with helper._start_lock(root):
        _assert_no_active_jobs(root)
        # Ein altes Browserfenster darf nicht versehentlich ein zweites Netz
        # trainieren. Ein bewusst gewähltes neues Training bleibt möglich.
        from apps._internal.factory_catalog import find_trained_model

        # A finished network is reusable independently of the heuristic search.
        # Search/test-seed compatibility is checked when planning a comparison.
        finished_model = find_trained_model(plan["model_file"], project_root=root,
                                           global_weights=global_weights)
        if finished_model is not None and not allow_retraining:
            raise TrainingBusyError(f"Ein passendes fertig trainiertes Netz ist bereits vorhanden: {finished_model}. "
                                    "Ein neues Training muss ausdrücklich gewählt werden.")
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", plan["model_name"]).strip("_")[:60]
        if not stem:
            raise ValueError("Der Modellname benötigt mindestens einen Buchstaben oder eine Zahl.")
        identifier = f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
        directory = root / "rl_runs/training_jobs" / identifier
        output = root / "trained_models/monte-carlo" / identifier
        directory.mkdir(parents=True, exist_ok=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError("Ein vorhandener Trainingsordner wird nicht überschrieben.")
        plan["output_dir"] = str(output)
        plan["stop_request_file"] = str(directory / "stop_requested.json")
        now = datetime.now(timezone.utc).isoformat()
        metadata = {"status": "starting", "controller": "web_training",
                    "web_session_id": os.environ.get("SPINEML_WEB_SESSION_ID"),
                    "started_at_utc": now, "attempt_started_at_utc": now, "finished_at_utc": None,
                    "attempt": 1, "elapsed_seconds": 0.0, "elapsed_seconds_before_attempt": 0.0,
                    "supervisor_pid": None, "trainer_pid": None, "returncode": None,
                    "model_file": plan["model_file"], "model_sha256": plan["model_sha256"],
                    "output_dir": str(output), "total_episodes": plan["episodes"], "episodes": 0,
                    "command": _command(plan)}
        return _launch_owner(plan, directory, metadata)


def request_training_stop(directory, *, immediate=False):
    """Ask the owner to pause, or stop promptly at the last atomic checkpoint.

    No stored PID is terminated here. Only the supervisor holding the actual
    ``Popen`` handle may stop its trainer and confirm owned-tree cleanup.
    """
    if type(immediate) is not bool:
        raise ValueError("immediate muss True oder False sein.")
    directory, plan, root = _managed_job(directory)
    reconcile_orphaned_trainings(root)
    helper = _helpers()
    with helper._start_lock(root):
        job = read_training_job(directory)
        if not job.get("can_stop"):
            if job.get("stop_requested") and job.get("status") not in ("unverified", "cleanup_uncertain"):
                return job
            raise TrainingBusyError("Dieser Trainingsprozess ist nicht eindeutig aktiv; keine neue Pausenanforderung.")
        if job.get("stop_requested") and not immediate:
            return job
        # An owner that is already running old Python code cannot acquire the
        # polling loop through a source edit. Its existing checkpoint pause is
        # the only supported protocol; do not promise an immediate termination.
        mode = "immediate" if immediate and job.get("immediate_stop_supported") else "checkpoint"
        helper._atomic_json(directory / "stop_requested.json", {
            "requested_at_utc": datetime.now(timezone.utc).isoformat(), "output_dir": plan["output_dir"],
            "attempt": job.get("attempt", 1), "mode": mode})
    return read_training_job(directory)


def stop_training(directory):
    """Explicit UI stop: promptly stop the owned tree; retain committed checkpoints."""
    return request_training_stop(directory, immediate=True)


def _selected_training_job(value, root):
    """Ordnet genau einen Modellordner seinem gespeicherten Webauftrag zu."""
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    path = Path(os.path.abspath(path))
    for component in reversed((path, *path.parents)):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue  # Ein früher fehlgeschlagener Start hat noch keinen Modellordner.
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("Ein Trainingsauftrag über eine Verknüpfung wird nicht fortgesetzt.")
    jobs = root / "rl_runs/training_jobs"
    if path.parent == jobs:
        return _managed_job(path, root)
    if path.parent not in (root / "trained_models/monte-carlo", root / "rl_runs/training"):
        raise ValueError("Nur ein gespeichertes Training dieses Projekts kann fortgesetzt werden.")
    found = []
    for candidate in jobs.glob("*/plan.json"):
        try:
            plan = _read_json(candidate)
            if Path(plan["output_dir"]).resolve() == path:
                found.append(candidate.parent)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    if len(found) != 1:
        raise ValueError("Zu diesem Netz ist kein eindeutiger Webauftrag zum Fortsetzen gespeichert.")
    return _managed_job(found[0], root)


def _restart_settings(plan, job):
    """Ein Neustart darf keinen vorhandenen Lernstand als fortgesetzt ausgeben."""
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

    if job.get("blocks_start"):
        raise TrainingBusyError("Das Training läuft noch oder sein Prozessstatus ist ungeklärt.")
    if job.get("status") == "finished" or job.get("episodes", 0) != 0:
        raise ValueError("Ein vorhandener Lernstand wird nicht durch einen Neustart ersetzt.")
    output = Path(plan["output_dir"])
    if output.exists() and (not output.is_dir() or output.is_symlink()
                            or getattr(output.lstat(), "st_file_attributes", 0) & 0x400):
        raise ValueError("Der Modellordner muss ein unverlinkter Ordner dieses Trainings sein.")
    # A killed atomic writer can leave a hidden temporary .pt file. It is not a
    # committed checkpoint and must not turn a never-started run into a resume.
    if output.is_dir() and any(path.stat().st_size for path in output.glob("*.pt")
                              if path.is_file() and not path.name.startswith(".")):
        raise ValueError("Es sind bereits Netzdateien vorhanden. Für diesen Lauf ist eine passende Trainingssicherung erforderlich.")
    if not model_file_matches(plan["model_file"], plan.get("model_sha256")):
        raise ValueError("Die Fabrikdatei wurde seit diesem Trainingsauftrag verändert.")
    return validate_training_settings(_plan_settings(plan))


def training_resume_status(value, *, project_root=None):
    """Beschreibt Fortsetzen oder erneute Vorbereitung; startet keinen Prozess."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    result = {"can_resume": False, "can_restart": False, "job_directory": None,
              "reason": "Für diesen Lauf ist keine Trainingssicherung vorhanden.",
              "restart_reason": "", "episodes": 0, "total_episodes": 0}
    try:
        directory, plan, _ = _selected_training_job(value, root)
        reconcile_orphaned_trainings(root)
        job = read_training_job(directory)
        result.update(job_directory=str(directory), episodes=job.get("episodes", 0),
                      total_episodes=job.get("total_episodes", plan["episodes"]))
        if job.get("blocks_start"):
            result["reason"] = "Das Training läuft noch oder sein Prozessstatus ist ungeklärt."
            return result
        if job.get("status") == "finished":
            result["reason"] = "Das eingestellte Episodenziel ist bereits vollständig gelernt."
            return result
        if job.get("resumable"):
            result.update(can_resume=True, reason="Der gesicherte Lernstand wird mit denselben Einstellungen fortgesetzt.")
            return result
        result["reason"] = job.get("resume_error") or result["reason"]
        try:
            _restart_settings(plan, job)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            result["restart_reason"] = str(error)
        else:
            result.update(can_restart=True,
                reason="Es wurde noch keine Episode gelernt und keine Netzsicherung angelegt.",
                restart_reason="Die Vorbereitung wird mit den gespeicherten Lernparametern im selben Auftrag erneut gestartet. Es entsteht keine zusätzliche Tabellenzeile; ein Lernstand wird dabei nicht vorgetäuscht.")
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as error:
        result["reason"] = str(error)
    return result


def restart_training(value, *, project_root=None):
    """Wiederholt eine unvollständige Vorbereitung im selben Trainingsauftrag."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    directory, plan, _ = _selected_training_job(value, root)
    reconcile_orphaned_trainings(root)
    with _helpers()._start_lock(root):
        job = read_training_job(directory)
        settings = _restart_settings(plan, job)
        _assert_no_active_jobs(root)
        current = build_training_plan(plan["model_file"], project_root=root,
                                     python_executable=plan.get("python_executable"), settings=settings)
        current.update(output_dir=plan["output_dir"], model_name=plan.get("model_name") or Path(plan["output_dir"]).name)
        _archive_training_preparation(directory, plan, job)
        return _launch_training_attempt(directory, current, job)


def _archive_training_preparation(directory, plan, job):
    """Bewahrt ungesicherte Vorbereitungsdateien auf, statt sie zu überschreiben."""
    from apps._internal.training.training_checkpoints import training_run_lock

    output = Path(plan["output_dir"])
    with training_run_lock(output):
        _restart_settings(plan, job)
        files = [path for path in output.iterdir() if path.name != ".training.lock"]
        if not files:
            return
        if any(path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & 0x400 for path in files):
            raise ValueError("Vorbereitungsdateien dürfen keine Verknüpfungen enthalten.")
        archives = directory / "preparation_attempts"
        if archives.exists() and (archives.is_symlink() or getattr(archives.lstat(), "st_file_attributes", 0) & 0x400):
            raise ValueError("Der Sicherungsordner darf keine Verknüpfung sein.")
        archive = archives / (str(job.get("attempt", 1)) + "_" + uuid4().hex[:8])
        archive.mkdir(parents=True, exist_ok=False)
        for path in files:
            path.rename(archive / path.name)


def resume_training(directory, *, project_root=None):
    """Setzt genau diesen Lauf mit seinen gespeicherten Einstellungen fort."""
    directory, plan, root = _managed_job(directory, project_root)
    reconcile_orphaned_trainings(root)
    helper = _helpers()
    with helper._start_lock(root):
        job = read_training_job(directory)
        if job.get("blocks_start"):
            raise TrainingBusyError("Der bisherige Prozess ist noch aktiv oder sein Ende ist nicht sicher geklärt.")
        if not job.get("resumable"):
            raise ValueError(job.get("resume_error") or "Dieser Lauf hat keine fortsetzbare Trainingssicherung.")
        _assert_no_active_jobs(root)
        _check_inputs(plan)
        _resume_manifest(plan)
        plan["resume"] = True
        return _launch_training_attempt(directory, plan, job)


def _launch_training_attempt(directory, plan, job):
    """Aktualisiert den letzten Stand, ohne Auftrag oder Modellordner zu wechseln."""
    stop_file = directory / "stop_requested.json"
    if stop_file.is_file():
        stop_file.unlink()
    plan["stop_request_file"] = str(stop_file)
    metadata = _read_json(directory / "execution.json")
    for name in ("error", "cleanup_error", "stop_mode", "stop_requested_at_utc", "stopped_at_utc",
                 "stopped_by_user", "restartable", "can_restart", "resume_error", "inputs_unchanged"):
        metadata.pop(name, None)
    metadata.update(status="starting", finished_at_utc=None, returncode=None,
                    cleanup_confirmed=False, stop_protocol_version=1,
                    supervisor_pid=None, supervisor_created_at_utc=None,
                    trainer_pid=None, trainer_created_at_utc=None,
                    attempt=metadata.get("attempt", 1) + 1,
                    attempt_started_at_utc=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds_before_attempt=job.get("elapsed_seconds", 0.0),
                    web_session_id=os.environ.get("SPINEML_WEB_SESSION_ID"),
                    episodes=job["episodes"], command=_command(plan))
    return _launch_owner(plan, directory, metadata)


def _record_training_stopped(metadata, plan, directory):
    """Record an intentional stop only after owned-process cleanup succeeded."""
    progress = _saved_progress(Path(plan["output_dir"]), _tail(directory / "stdout.log"), plan["episodes"])
    metadata.update(status="interrupted", episodes=progress["episodes"], stop_mode="immediate",
                    stopped_by_user=True, cleanup_confirmed=True,
                    stopped_at_utc=datetime.now(timezone.utc).isoformat())
    try:
        _resume_manifest(plan)
    except (OSError, ValueError, TypeError, KeyError) as error:
        metadata["resume_error"] = str(error)
    else:
        metadata.update(status="paused")
        metadata.pop("resume_error", None)


def _supervise(directory):
    """Verwaltet den unsichtbaren Trainer und bestätigt sein Prozessende."""
    from apps._internal.training.training_checkpoints import has_run_data
    helper = _helpers()
    directory = Path(directory).resolve()
    metadata = _read_json(directory / "execution.json")
    process, code = None, 1
    cleanup_attempted = False
    started = time.monotonic()
    try:
        directory, plan, root = _managed_job(directory)
        metadata.update(supervisor_pid=os.getpid(),
                        stop_protocol_version=1,
                        supervisor_created_at_utc=helper._process_snapshot(os.getpid()).get("created_at_utc"))
        request = _training_stop_request(directory, metadata, plan)
        if request and request["mode"] == "immediate":
            _record_training_stopped(metadata, plan, directory)
            return 0  # Stop during startup: do not launch even a trainer.
        validate_training_settings(_plan_settings(plan))
        _check_inputs(plan)
        output = Path(plan["output_dir"])
        if plan.get("resume"):
            _resume_manifest(plan)
        elif output.exists() and (not output.is_dir() or has_run_data(output)):
            raise ValueError("Der neue Trainingsordner muss fehlen oder leer sein.")
        elif plan.get("global_weights") is not None and _current_global_weights(root) != plan["global_weights"]:
            raise ValueError("Die globalen Bewertungsgewichte wurden seit dem Trainingsstart verändert.")
        request = _training_stop_request(directory, metadata, plan)
        if request and request["mode"] == "immediate":
            _record_training_stopped(metadata, plan, directory)
            return 0
        command = _command(plan)
        options = {"cwd": plan["project_root"], "shell": False, "start_new_session": not _IS_WINDOWS}
        if _IS_WINDOWS:
            options["creationflags"] = subprocess.CREATE_NO_WINDOW
        with (directory / "stdout.log").open("a", encoding="utf-8") as stdout, \
                (directory / "stderr.log").open("a", encoding="utf-8") as stderr:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr, **options)
            metadata.update(status="running", command=command, supervisor_pid=os.getpid(), trainer_pid=process.pid,
                            supervisor_created_at_utc=helper._process_snapshot(os.getpid()).get("created_at_utc"),
                            trainer_created_at_utc=helper._process_snapshot(process.pid).get("created_at_utc"))
            helper._atomic_json(directory / "execution.json", metadata)
            while True:
                # This handle was created above by this owner. Never reconstruct
                # a process from historical trainer_pid/supervisor_pid metadata.
                request = _training_stop_request(directory, metadata, plan)
                if request and request["mode"] == "immediate" and process.poll() is None:
                    metadata.update(status="stopping", stop_mode="immediate",
                                    stop_requested_at_utc=request["requested_at_utc"], cleanup_confirmed=False)
                    helper._atomic_json(directory / "execution.json", metadata)
                    from apps._internal.web.process_cleanup import _stop_owned_tree

                    cleanup_attempted = True
                    _stop_owned_tree(process, command)
                    metadata["returncode"] = process.returncode
                    _record_training_stopped(metadata, plan, directory)
                    return 0
                try:
                    code = process.wait(timeout=_STOP_POLL_SECONDS)
                    break
                except subprocess.TimeoutExpired:
                    continue
        request = _training_stop_request(directory, metadata, plan)
        metadata["returncode"] = code
        metadata["cleanup_confirmed"] = True
        try:
            _check_inputs(plan)
            metadata["inputs_unchanged"] = True
        except ValueError:
            metadata["inputs_unchanged"] = False
            raise
        if code != 0:
            raise RuntimeError(f"Training nicht erfolgreich abgeschlossen (Endcode {code}).")
        report = _read_json(output / "training_report.json")
        if report.get("status") == "finished":
            report = _finished_artifacts(plan)
            metadata.update(status="finished", episodes=plan["episodes"],
                            completed_episodes=report.get("completed_episodes"),
                            limit_episodes=report.get("limit_episodes"))
        elif report.get("status") in ("interrupted", "paused", "planned_stop"):
            _resume_manifest(plan)
            progress = _saved_progress(output, _tail(directory / "stdout.log"), plan["episodes"])
            metadata.update(status="paused", episodes=progress["episodes"])
            if request:
                metadata.update(stopped_by_user=True, stop_mode=request["mode"],
                                stop_requested_at_utc=request["requested_at_utc"])
        else:
            raise ValueError("Der Trainingsprozess hat keinen gültigen Abschluss oder gesicherten Pausenstand gemeldet.")
    except BaseException as error:
        metadata.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        if cleanup_attempted:
            # A failed tree cleanup is deliberately not retried as a successful
            # direct-child kill: descendants may still own CUDA/worker resources.
            metadata.update(status="cleanup_uncertain", cleanup_confirmed=False, cleanup_error=str(error))
        elif process is not None and process.poll() is None:
            try:
                from apps._internal.web.process_cleanup import _stop_owned_tree
                _stop_owned_tree(process, metadata.get("command", []))
                metadata["cleanup_confirmed"] = True
            except BaseException as cleanup_error:
                metadata.update(status="cleanup_uncertain", cleanup_confirmed=False, cleanup_error=str(cleanup_error))
        code = code or 1
    finally:
        metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["elapsed_seconds"] = metadata.get("elapsed_seconds_before_attempt", 0.0) + max(
            0.0, time.monotonic() - started)
        helper._atomic_json(directory / "execution.json", metadata)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervise", type=Path, required=True)
    args = parser.parse_args(argv)
    return _supervise(args.supervise)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    raise SystemExit(main())
