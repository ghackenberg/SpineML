"""Explicit background Monte-Carlo training jobs for the single web interface.

No Torch imports and no training on import, discovery or progress reads. Only
``start_training`` launches a hidden owner process after a user's start click.
Its optional visible console is a read-only log viewer, not the trainer's owner.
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
_NONTERMINAL = {"starting", "running", "cleanup_uncertain"}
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
    return {
        "episodes": 1000, "workers": min(2, os.cpu_count() or 1), "episodes_per_update": 2,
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
    worker_limit = min(20, os.cpu_count() or 1)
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
    interface_files = {root / "sources/apps/web_app.py",
                       root / "sources/apps/_internal/training/training_jobs.py"}
    for filename, digest in plan["input_hashes"].items():
        path = Path(filename)
        if not path.is_absolute():
            path = root / path
        path = Path(os.path.abspath(path))
        # Oberfläche und Auftragsverwaltung führen keine Lernupdates aus.
        # Fabrik, Encoder, Reward, Trainer und Checkpoint-Code bleiben streng geprüft.
        if (path in interface_files and path.is_file() and not path.is_symlink()
                and not getattr(path.lstat(), "st_file_attributes", 0) & 0x400):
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
    return "failed", False, "Der Prozess endete ohne bestätigten vollständigen Trainingsabschluss."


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
    result = {**metadata, "directory": str(directory), "output_dir": str(output),
              "model_file": plan["model_file"], "total_episodes": target, "episodes": episodes,
              "episodes_safe": episodes, "settings": _plan_settings(plan),
              "model_name": plan.get("model_name") or output.name,
              "episodes_logged": episode.get("episode", 0),
              "collections": saved["collections"],
              "gradient_updates": saved["gradient_updates"],
              "phase": phase, "log_tail": logs, "stderr_tail": stderr,
              "blocks_start": False, "execution_status": metadata.get("status"),
              "resumable": False, "stop_requested": (directory / "stop_requested.json").is_file()}
    try:
        launch = _read_json(directory / "launch.json")
    except (OSError, ValueError):
        launch = {}
    try:
        console = _read_json(directory / "console.json")
        result.update(console)
    except (OSError, ValueError):
        pass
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
        elif status in ("paused", "interrupted"):
            result.update(status="paused", phase="Pausiert")
        else:
            result["phase"] = "Fehlgeschlagen"
    else:
        result.update(status="unverified", blocks_start=True, detail="Unbekannter Trainingsstatus.")
    if result["blocks_start"] and result["stop_requested"] and result["status"] == "active":
        result.update(status="stopping", phase="Pause nach der nächsten gesicherten Lernphase angefordert")
    result["can_stop"] = result["blocks_start"] and result["status"] == "active" and not result["stop_requested"]
    if not result["blocks_start"] and result["status"] != "finished":
        try:
            _check_inputs(plan)
            manifest = _resume_manifest(plan)
            result["checkpoint_file"] = str(output / manifest["training_checkpoint_file"])
            # Bei einer Pause nach der letzten Sammlung können noch Prüfungen
            # und der bestätigte Abschluss fehlen. Fortsetzen sammelt dann
            # keine zusätzliche Episode, sondern schließt den Lauf sauber ab.
            result["resumable"] = episodes <= target
        except (OSError, ValueError, TypeError, KeyError) as error:
            result["resume_error"] = str(error)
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


def _launch_console(plan, directory):
    if not _IS_WINDOWS:
        return {"console_pid": None, "console_warning": "Eine separate Windows-Konsole ist auf diesem System nicht verfügbar."}
    command = [plan["python_executable"], "-u", str(Path(__file__).resolve()), "--console", str(directory)]
    process = subprocess.Popen(command, cwd=plan["project_root"], shell=False,
                               creationflags=subprocess.CREATE_NEW_CONSOLE)
    return {"console_pid": process.pid, "console_command": command}


def _assert_no_active_jobs(root):
    from apps._internal.optimization.optimization_export import running_optimizations

    if running_optimizations(root):
        raise TrainingBusyError("Es läuft bereits eine heuristische Gewichtssuche.")
    if running_trainings(root):
        raise TrainingBusyError("Es läuft bereits ein Training, oder sein Prozessstatus ist unklar.")
    for row in _helpers().running_evaluations(root):
        if row.get("blocks_start"):
            raise TrainingBusyError("Es läuft bereits ein Steuerungsvergleich, oder sein Prozessstatus ist unklar.")


def _launch_owner(plan, directory, metadata, show_console):
    helper = _helpers()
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
    console = {"console_pid": None}
    if show_console:
        try:
            console = _launch_console(plan, directory)
        except OSError as error:
            console["console_warning"] = f"Training gestartet, aber Konsole nicht geöffnet: {error}"
    helper._atomic_json(directory / "console.json", console)
    return {**metadata, **console, "directory": str(directory), "supervisor_pid": process.pid,
            "blocks_start": True}


def start_training(model_file, *, project_root=None, workers=None, settings=None, model_name=None,
                   optimization_provenance=None, global_weights=None, show_console=True,
                   allow_retraining=False):
    """Create exactly one fresh training job on an explicit UI button click."""
    if type(show_console) is not bool:
        raise ValueError("show_console muss True oder False sein.")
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
        return _launch_owner(plan, directory, metadata, show_console)


def request_training_stop(directory):
    """Fordert eine Pause an; beendet keinen Prozess mitten in einem Lernschritt."""
    directory, plan, root = _managed_job(directory)
    helper = _helpers()
    with helper._start_lock(root):
        job = read_training_job(directory)
        if not job.get("can_stop"):
            if job.get("stop_requested"):
                return job
            raise TrainingBusyError("Dieser Trainingsprozess ist nicht eindeutig aktiv; keine neue Pausenanforderung.")
        helper._atomic_json(directory / "stop_requested.json", {
            "requested_at_utc": datetime.now(timezone.utc).isoformat(), "output_dir": plan["output_dir"]})
    return read_training_job(directory)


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
    if output.is_dir() and any(path.stat().st_size for path in output.glob("*.pt") if path.is_file()):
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
                restart_reason="Die Vorbereitung kann mit den gespeicherten Lernparametern und der aktuellen Bewertung in einem neuen Lauf erneut gestartet werden. Der alte Lauf bleibt erhalten.")
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as error:
        result["reason"] = str(error)
    return result


def restart_training(value, *, project_root=None, show_console=True):
    """Startet eine fehlgeschlagene Vorbereitung neu, ohne alte Dateien zu ändern."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    directory, plan, _ = _selected_training_job(value, root)
    job = read_training_job(directory)
    settings = _restart_settings(plan, job)
    name = str(plan.get("model_name") or Path(plan["output_dir"]).name)
    return start_training(plan["model_file"], project_root=root, settings=settings,
                          model_name=(name[:73] + "_erneut"), show_console=show_console,
                          allow_retraining=True)


def resume_training(directory, *, project_root=None, show_console=True):
    """Setzt genau diesen Lauf mit seinen gespeicherten Einstellungen fort."""
    if type(show_console) is not bool:
        raise ValueError("show_console muss True oder False sein.")
    directory, plan, root = _managed_job(directory, project_root)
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
        stop_file = directory / "stop_requested.json"
        if stop_file.is_file():
            stop_file.unlink()
        plan.update(resume=True, stop_request_file=str(stop_file))
        metadata = _read_json(directory / "execution.json")
        metadata.pop("error", None)
        metadata.update(status="starting", finished_at_utc=None, returncode=None,
                        supervisor_pid=None, supervisor_created_at_utc=None,
                        trainer_pid=None, trainer_created_at_utc=None,
                        attempt=metadata.get("attempt", 1) + 1,
                        attempt_started_at_utc=datetime.now(timezone.utc).isoformat(),
                        elapsed_seconds_before_attempt=job.get("elapsed_seconds", 0.0),
                        web_session_id=os.environ.get("SPINEML_WEB_SESSION_ID"),
                        episodes=job["episodes"], command=_command(plan))
        return _launch_owner(plan, directory, metadata, show_console)


def _supervise(directory):
    """Own the trainer; a viewer window may close without terminating this owner."""
    helper = _helpers()
    directory = Path(directory).resolve()
    metadata = _read_json(directory / "execution.json")
    saved = _read_json(directory / "plan.json")
    process, code = None, 1
    started = time.monotonic()
    try:
        directory, plan, root = _managed_job(directory)
        validate_training_settings(_plan_settings(plan))
        _check_inputs(plan)
        output = Path(plan["output_dir"])
        if plan.get("resume"):
            _resume_manifest(plan)
        elif output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError("Der neue Trainingsordner muss fehlen oder leer sein.")
        elif plan.get("global_weights") is not None and _current_global_weights(root) != plan["global_weights"]:
            raise ValueError("Die globalen Bewertungsgewichte wurden seit dem Trainingsstart verändert.")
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
            code = process.wait()
        metadata["returncode"] = code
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
        else:
            raise ValueError("Der Trainingsprozess hat keinen gültigen Abschluss oder gesicherten Pausenstand gemeldet.")
    except BaseException as error:
        metadata.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        if process is not None and process.poll() is None:
            try:
                from apps._internal.web.process_cleanup import _stop_owned_tree
                _stop_owned_tree(process, metadata.get("command", []))
            except BaseException as cleanup_error:
                metadata.update(status="cleanup_uncertain", cleanup_error=str(cleanup_error))
        code = code or 1
    finally:
        metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["elapsed_seconds"] = metadata.get("elapsed_seconds_before_attempt", 0.0) + max(
            0.0, time.monotonic() - started)
        helper._atomic_json(directory / "execution.json", metadata)
    return code


def _console(directory):
    """Read-only console progress; Ctrl+C/closing this window does not stop training."""
    print("SpineML - Monte-Carlo-Training", flush=True)
    print("Dieses Fenster zeigt nur Fortschritt. Schliessen beendet NICHT das Training.", flush=True)
    previous_count, previous_text = None, ""
    try:
        while True:
            job = read_training_job(directory)
            count = job["episodes"]
            if count != previous_count:
                print(f"\nTrainingsfortschritt: {count}/{job['total_episodes']} Episoden", flush=True)
                previous_count = count
            text = job["log_tail"]
            if text != previous_text:
                overlap = min(len(previous_text), len(text))
                while overlap and not previous_text.endswith(text[:overlap]):
                    overlap -= 1
                line_ending = "\n"
                if text.endswith("\n"):
                    line_ending = ""
                print(text[overlap:], end=line_ending, flush=True)
                previous_text = text
            if job["status"] in ("finished", "paused", "failed", "cleanup_uncertain"):
                print(f"\nStatus: {job['status']}", flush=True)
                if job.get("stderr_tail"):
                    print(job["stderr_tail"], flush=True)
                print(f"Berichte: {job['output_dir']}", flush=True)
                return 0
            time.sleep(0.75)
    except KeyboardInterrupt:
        return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--supervise", type=Path)
    commands.add_argument("--console", type=Path)
    args = parser.parse_args(argv)
    if args.supervise:
        return _supervise(args.supervise)
    return _console(args.console)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    raise SystemExit(main())
