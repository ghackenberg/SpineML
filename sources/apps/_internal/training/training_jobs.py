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
import os
from pathlib import Path
import re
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


def build_training_plan(model_file, *, project_root=None, python_executable=None, workers=2):
    """Describe a fresh fixed 1,000-episode run without executing the factory."""
    if type(workers) is not int or not 1 <= workers <= 2:
        raise ValueError("Für das Webtraining sind ein oder zwei Worker vorgesehen.")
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
    return {"format_version": 1, "kind": "monte_carlo_web_training", "project_root": str(root),
            "python_executable": str(Path(python_executable or sys.executable).resolve()),
            "trainer": str(trainer), "model_file": str(factory),
            "model_sha256": helper._sha256(factory), "algorithm": "monte-carlo",
            "episodes": 1000, "workers": workers, "episodes_per_update": workers,
            "train_seeds": list(range(1, 31)), "baseline_seeds": list(range(31, 41)),
            "development_seeds": [41, 42], "evaluation_seeds": list(range(91, 101)),
            "seed": 201, "device": "cuda", "batch_size": 64, "learning_rate": 0.0001,
            "gamma": 1.0, "baseline_mode": "past-total-return", "mask_wait": True,
            "training_wait_weight": 0.0,
            "development_every": 100, "checkpoint_every": 1, "limit_safety_factor": 2.0,
            "input_hashes": inputs}


def _command(plan):
    command = [plan["python_executable"], "-u", plan["trainer"], "--algorithm", "monte-carlo",
               "--device", "cuda", "--model", plan["model_file"], "--output", plan["output_dir"],
               "--episodes", "1000", "--workers", str(plan["workers"]),
               "--episodes-per-update", str(plan["episodes_per_update"])]
    command.append("--train-seeds")
    for seed in plan["train_seeds"]:
        command.append(str(seed))
    command.append("--baseline-seeds")
    for seed in plan["baseline_seeds"]:
        command.append(str(seed))
    command.append("--evaluation-seeds")
    for seed in plan["evaluation_seeds"]:
        command.append(str(seed))
    command.extend([
        "--seed", "201", "--batch-size", "64", "--learning-rate", "0.0001",
        "--gamma", "1", "--baseline-mode", "past-total-return", "--mask-wait",
        "--training-wait-weight", "0",
        "--development-every", "100", "--checkpoint-every", "1", "--limit-safety-factor", "2",
    ])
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
    if (report.get("status") != "finished" or type(report.get("episodes")) is not int
            or report["episodes"] != 1000
            or report.get("requested_episodes", 1000) != 1000
            or manifest.get("algorithm") != "TianshouREINFORCE"
            or manifest.get("requested_episodes") != 1000
            or manifest.get("policy_class") not in ("MonteCarloPolicy", "ReinforcePolicy")
            or context.get("schema_version") != 6
            or not model_file_matches(plan["model_file"], context.get("model_sha256"))):
        raise ValueError("Das Training ist noch nicht mit 1.000 Episoden und passender Fabrik abgeschlossen.")
    for name in ("model.pt", "training_checkpoint.pt", "manifest.json"):
        path = output / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Der vollständige Trainingsabschluss fehlt: {name}")
    return report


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
            if expected is None:
                start = helper._moment(metadata.get("started_at_utc"))
                if observed and start and abs((observed - start).total_seconds()) <= 180:
                    return "active", True, "Der eigene Trainingsprozess ist aktiv."
            uncertain = True
    if uncertain or not has_pid:
        return "unverified", True, "Der Trainingsprozessstatus ist nicht sicher geklärt."
    return "failed", False, "Der Prozess endete ohne bestätigten vollständigen Trainingsabschluss."


def read_training_job(directory):
    """Read bounded progress/log snapshots; never launch or stop a process."""
    directory = Path(directory).resolve()
    metadata = _read_json(directory / "execution.json")
    plan = _read_json(directory / "plan.json")
    output = Path(plan["output_dir"])
    logs = _tail(directory / "stdout.log")
    stderr = _tail(directory / "stderr.log")
    episode = _last_jsonl(output / "episodes.jsonl", "episode")
    collection = _last_jsonl(output / "collections.jsonl", "collection")
    episodes = min(1000, max(episode.get("episode", 0), collection.get("episodes", 0)))
    # The console checkpoint message is a fallback before history files become
    # visible, never an invented future episode count.
    for match in _CHECKPOINT_PROGRESS.finditer(logs):
        if int(match.group(2)) == 1000:
            episodes = max(episodes, min(1000, int(match.group(1))))
    phase = "Vorbereitung und Heuristik-Kalibrierung"
    if episodes:
        phase = "Training"
    development = list(_DEVELOPMENT.finditer(logs))
    if development and logs.rstrip().endswith(development[-1].group(0)):
        phase = "Entwicklungsprüfung"
    result = {**metadata, "directory": str(directory), "output_dir": str(output),
              "model_file": plan["model_file"], "total_episodes": 1000, "episodes": episodes,
              "episodes_logged": episode.get("episode", 0),
              "collections": collection.get("collection", 0),
              "gradient_updates": collection.get("gradient_updates", 0),
              "phase": phase, "log_tail": logs, "stderr_tail": stderr,
              "blocks_start": False, "execution_status": metadata.get("status")}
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
            result.update(episodes=1000, phase="Abgeschlossen",
                          completed_episodes=report.get("completed_episodes"),
                          limit_episodes=report.get("limit_episodes"))
        except (OSError, ValueError, TypeError) as error:
            result.update(status="failed", detail=str(error), phase="Abschluss unvollständig")
    elif status == "failed":
        result["phase"] = "Fehlgeschlagen"
    else:
        result.update(status="unverified", blocks_start=True, detail="Unbekannter Trainingsstatus.")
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


def start_training(model_file, *, project_root=None, workers=2,
                   optimization_provenance=None, global_weights=None, show_console=True,
                   allow_retraining=False):
    """Create exactly one fresh training job on an explicit UI button click."""
    if type(show_console) is not bool:
        raise ValueError("show_console muss True oder False sein.")
    if type(allow_retraining) is not bool:
        raise ValueError("allow_retraining muss True oder False sein.")
    plan = build_training_plan(model_file, project_root=project_root, workers=workers)
    _validate_provenance(optimization_provenance, plan)
    plan["optimization_provenance"] = optimization_provenance
    helper = _helpers()
    root = Path(plan["project_root"])
    with helper._start_lock(root):
        busy = bool(running_trainings(root))
        if not busy:
            for row in helper.running_evaluations(root):
                if row["blocks_start"]:
                    busy = True
                    break
        if busy:
            raise TrainingBusyError("Es läuft bereits ein Training oder Vergleich, oder der Prozessstatus ist unklar.")
        # Ein altes Browserfenster darf nicht versehentlich ein zweites Netz
        # trainieren. Ein bewusst gewähltes neues Training bleibt möglich.
        from apps._internal.factory_catalog import find_trained_model

        # A finished network is reusable independently of the heuristic search.
        # Search/test-seed compatibility is checked when planning a comparison.
        finished_model = find_trained_model(plan["model_file"], project_root=root,
                                           global_weights=global_weights)
        if finished_model is not None and not allow_retraining:
            raise TrainingBusyError(f"Ein passendes fertig trainiertes Netz ist bereits vorhanden: {finished_model}. "
                                    "Dieses Netz verwenden; kein neues 1.000er-Training gestartet.")
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(plan["model_file"]).stem)[:50]
        identifier = f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
        directory = root / "rl_runs/training_jobs" / identifier
        output = root / "rl_runs/training" / identifier
        directory.mkdir(parents=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError("Ein vorhandener Trainingsordner wird nicht überschrieben.")
        plan["output_dir"] = str(output)
        metadata = {"status": "starting", "controller": "web_training",
                    "web_session_id": os.environ.get("SPINEML_WEB_SESSION_ID"),
                    "started_at_utc": datetime.now(timezone.utc).isoformat(), "finished_at_utc": None,
                    "supervisor_pid": None, "trainer_pid": None, "returncode": None,
                    "model_file": plan["model_file"], "model_sha256": plan["model_sha256"],
                    "output_dir": str(output), "total_episodes": 1000, "episodes": 0,
                    "command": _command(plan)}
        helper._atomic_json(directory / "plan.json", plan)
        helper._atomic_json(directory / "execution.json", metadata)
        supervisor_command = [plan["python_executable"], "-u", str(Path(__file__).resolve()), "--supervise", str(directory)]
        options = {"cwd": str(root), "shell": False, "start_new_session": not _IS_WINDOWS}
        if _IS_WINDOWS:
            options["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        process = None
        try:
            with (directory / "supervisor.log").open("x", encoding="utf-8") as output_stream:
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


def _supervise(directory):
    """Own the trainer; a viewer window may close without terminating this owner."""
    helper = _helpers()
    directory = Path(directory).resolve()
    metadata = _read_json(directory / "execution.json")
    saved = _read_json(directory / "plan.json")
    process, code = None, 1
    try:
        plan = build_training_plan(saved["model_file"], project_root=saved["project_root"],
                                   python_executable=saved["python_executable"], workers=saved["workers"])
        plan.update(output_dir=saved["output_dir"], optimization_provenance=saved.get("optimization_provenance"))
        if plan != saved:
            raise ValueError("Trainingsprogramm, Fabrik oder Einstellungen wurden vor dem Start verändert.")
        output = Path(plan["output_dir"])
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError("Der neue Trainingsordner muss fehlen oder leer sein.")
        command = _command(plan)
        options = {"cwd": plan["project_root"], "shell": False, "start_new_session": not _IS_WINDOWS}
        if _IS_WINDOWS:
            options["creationflags"] = subprocess.CREATE_NO_WINDOW
        with (directory / "stdout.log").open("x", encoding="utf-8") as stdout, \
                (directory / "stderr.log").open("x", encoding="utf-8") as stderr:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr, **options)
            metadata.update(status="running", command=command, supervisor_pid=os.getpid(), trainer_pid=process.pid,
                            supervisor_created_at_utc=helper._process_snapshot(os.getpid()).get("created_at_utc"),
                            trainer_created_at_utc=helper._process_snapshot(process.pid).get("created_at_utc"))
            helper._atomic_json(directory / "execution.json", metadata)
            code = process.wait()
        metadata["returncode"] = code
        unchanged = True
        for path, digest in plan["input_hashes"].items():
            source = Path(path)
            if not source.is_file() or helper._sha256(source) != digest:
                unchanged = False
                break
        metadata["inputs_unchanged"] = unchanged
        if code != 0 or not unchanged:
            raise RuntimeError(f"Training nicht erfolgreich abgeschlossen (Endcode {code}).")
        report = _finished_artifacts(plan)
        metadata.update(status="finished", episodes=1000, completed_episodes=report.get("completed_episodes"),
                        limit_episodes=report.get("limit_episodes"))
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
        helper._atomic_json(directory / "execution.json", metadata)
    return code


def _console(directory):
    """Read-only console progress; Ctrl+C/closing this window does not stop training."""
    print("SpineML - Monte-Carlo-Training (1.000 Episoden)", flush=True)
    print("Dieses Fenster zeigt nur Fortschritt. Schliessen beendet NICHT das Training.", flush=True)
    previous_count, previous_text = None, ""
    try:
        while True:
            job = read_training_job(directory)
            count = job["episodes"]
            if count != previous_count:
                print(f"\nTrainingsfortschritt: {count}/1000 Episoden", flush=True)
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
            if job["status"] in ("finished", "failed", "cleanup_uncertain"):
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
