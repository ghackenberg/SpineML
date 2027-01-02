"""Startet und beendet genau eine eigene Fabrikvisualisierung."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import threading
import time
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[4]
_REGISTRY = {}
_REGISTRY_LOCK = threading.RLock()
_TERMINAL = {"finished", "stopped", "failed"}


def _read_json(path):
    from .visualization_io import read_json
    return read_json(path)


def _write_json(path, value):
    from .visualization_io import write_json
    write_json(path, value)


def _directory(value, root):
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    path = Path(os.path.abspath(path))
    # Auch Windows-Kurzpfade dürfen dieselbe eigene Laufmappe bezeichnen,
    # Verknüpfungen entlang des angegebenen Pfads dagegen nicht.
    for component in (path, *path.parents):
        info = component.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("Visualisierungspfade dürfen keine Verknüpfungen sein.")
    path = path.resolve()
    allowed = root / "rl_runs/visualization"
    if path.parent != allowed:
        raise ValueError("Nur eine Visualisierung dieses Projekts ist erlaubt.")
    for component in (root / "rl_runs", allowed, path):
        info = component.lstat()
        if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & 0x400):
            raise ValueError("Visualisierungsordner dürfen keine Verknüpfungen sein.")
    for name in ("execution.json", "plan.json", "progress.json"):
        candidate = path / name
        if candidate.exists() or candidate.is_symlink():
            info = candidate.lstat()
            if (not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)
                    or getattr(info, "st_file_attributes", 0) & 0x400):
                raise ValueError("Visualisierungsdateien dürfen keine Verknüpfungen sein.")
    return path


def available_controls(model_file, *, project_root=None, global_weights=None):
    """Liest passende fertige Steuerungen, ohne Simulation oder Netz zu starten."""
    from apps._internal import factory_catalog
    from apps._internal.optimization.optimization_export import list_optimization_results
    from apps._internal.comparison.comparison_jobs import _optimized_payload

    root = Path(project_root or PROJECT_ROOT).resolve()
    model = Path(model_file).resolve()
    examples = factory_catalog.discover_examples(project_root=root)
    if model not in {Path(item["path"]).resolve() for item in examples}:
        raise ValueError("Die Fabrik ist nicht im Fabrikkatalog dieses Projekts vorhanden.")
    controls = [{"id": "random", "label": "Zufallssteuerung", "policy_kind": "random"},
                {"id": "standard_heuristic", "label": "Standardheuristik", "policy_kind": "standard_heuristic"}]
    for run in list_optimization_results(model, project_root=root, global_weights=global_weights):
        result = run.get("result") or {}
        if run.get("status") != "finished" or not result.get("best_weights"):
            continue
        try:
            _, local_weights = _optimized_payload(run["payload"])
        except (ValueError, TypeError, KeyError):
            continue
        report = str(Path(run["report_file"]).resolve())
        controls.append({"id": "optimized:" + report, "label": "Optimierte Heuristik · " + run["id"],
                         "policy_kind": "optimized_heuristic", "weights_file": report,
                         "local_weights": local_weights})
    for directory in factory_catalog.list_trained_models(model, project_root=root, global_weights=global_weights):
        directory = Path(directory).resolve()
        controls.append({"id": "model:" + str(directory), "label": "Monte Carlo · " + directory.name,
                         "policy_kind": "monte_carlo", "run_directory": str(directory)})
    return controls


def _evaluation_context(model_file, selected, root, global_weights):
    """Die Kostenbasis beim Start festhalten, nicht später neu bestimmen."""
    from apps._internal import factory_catalog
    from apps._internal.optimization.optimization_export import list_optimization_results

    networks = [selected["run_directory"]] if selected["policy_kind"] == "monte_carlo" else factory_catalog.list_trained_models(
        model_file, project_root=root, global_weights=global_weights)
    for directory in networks:
        context = _read_json(Path(directory) / "manifest.json").get("artifact_context") or {}
        if context.get("global_weights") and context.get("baseline_reference_values"):
            return {"global_weights": context["global_weights"],
                    "baseline_reference_values": context["baseline_reference_values"],
                    "environment": context.get("environment", {})}
    reports = list_optimization_results(model_file, project_root=root, global_weights=global_weights)
    if selected.get("weights_file"):
        reports.sort(key=lambda item: item["report_file"] != selected["weights_file"])
    for report in reports:
        if report.get("status") != "finished":
            continue
        weights = report["configuration"].get("global_weights")
        references = report.get("baseline_reference_values")
        if weights and references:
            return {"global_weights": weights, "baseline_reference_values": references}
    return None


def _log_tail(directory):
    try:
        with (directory / "simulation.log").open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 16000))
            return stream.read().decode("utf-8", errors="replace")[-8000:]
    except OSError:
        return ""


def _last_log_error(tail):
    errors = [line.strip() for line in tail.splitlines()
              if line.startswith(("PermissionError:", "RuntimeError:", "ValueError:", "OSError:", "TimeoutError:"))]
    return errors[-1] if errors else None


def read_visualization(directory, *, project_root=None):
    root = Path(project_root or PROJECT_ROOT).resolve()
    directory = _directory(directory, root)
    value = _read_json(directory / "execution.json")
    if value.get("controller") != "web_visualization" or value.get("directory") != str(directory):
        raise ValueError("Die Datei beschreibt keinen passenden Visualisierungsauftrag.")
    try:
        progress = _read_json(directory / "progress.json")
    except FileNotFoundError:
        progress = {}
    with _REGISTRY_LOCK:
        entry = _REGISTRY.get(str(directory))
        stop_requested = bool(entry and entry["stop"].is_set())
        if entry and entry.get("cleanup_error"):
            value.update(status="cleanup_uncertain", cleanup_confirmed=False, error=entry["cleanup_error"])
    blocks = not (value.get("status") in _TERMINAL and value.get("cleanup_confirmed") is True)
    value.update(directory=str(directory), progress=progress,
                 recent_actions=progress.get("recent_actions", []), blocks_start=blocks,
                 stop_requested=stop_requested or bool(value.get("stop_requested")),
                 can_stop=bool(entry and blocks and not stop_requested and value.get("status") != "cleanup_uncertain"))
    if blocks and entry is None:
        value.update(status="unverified", can_stop=False,
                     detail="Der Besitzerprozess ist nicht mehr verfügbar. Der Prozessstatus muss erst geklärt werden.")
    if blocks and value.get("started_at_utc"):
        try:
            started = datetime.fromisoformat(value["started_at_utc"])
            value["elapsed_seconds"] = max(0, (datetime.now(timezone.utc) - started).total_seconds())
        except (ValueError, TypeError):
            pass
    value["log_tail"] = _log_tail(directory)
    if value.get("status") == "failed" and value.get("error") in (None, "Die Visualisierung wurde ohne vollständigen Abschluss beendet."):
        value["error"] = _last_log_error(value["log_tail"]) or value.get("error")
    if progress.get("error") and not value.get("error"):
        value["error"] = progress["error"]
    return value


def running_visualizations(project_root=None):
    root = Path(project_root or PROJECT_ROOT).resolve()
    discard_incomplete_visualizations(project_root=root)
    found = []
    for path in (root / "rl_runs/visualization").glob("*/execution.json"):
        try:
            job = read_visualization(path.parent, project_root=root)
        except (OSError, ValueError, TypeError) as error:
            job = {"directory": str(path.parent), "status": "unverified", "can_stop": False,
                   "blocks_start": True, "detail": str(error)}
        if job["blocks_start"]:
            found.append(job)
    return found


def discard_incomplete_visualization(directory, *, project_root=None):
    """Discard an unusable result only after its owner confirmed process cleanup.

    Never remove an active/unknown job or a complete result. In particular,
    an old PID or missing owner is not evidence that deletion is safe.
    """
    from .visual_simulation_results import is_complete_visualization

    root = Path(project_root or PROJECT_ROOT).resolve()
    try:
        directory = _directory(directory, root)
        with _REGISTRY_LOCK:
            # The monitor keeps this entry until its log stream is closed.
            if str(directory) in _REGISTRY:
                return False
            job = read_visualization(directory, project_root=root)
            if (job.get("blocks_start") or job.get("cleanup_confirmed") is not True
                    or job.get("status") not in _TERMINAL
                    or is_complete_visualization(job)):
                return False
            plan = _read_json(directory / "plan.json")
            if (plan.get("controller") != "web_visualization"
                    or Path(plan["project_root"]).resolve() != root
                    or Path(job["project_root"]).resolve() != root
                    or Path(plan["output_directory"]).resolve() != directory
                    or Path(plan["model_file"]).resolve() != Path(job["model_file"]).resolve()
                    or plan.get("model_sha256") != job.get("model_sha256")):
                return False
            for path in directory.rglob("*"):
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                    return False
            shutil.rmtree(directory)
        return True
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return False


def discard_incomplete_visualizations(project_root=None):
    """Remove only confirmed terminal incomplete runs; leave all live jobs intact."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    discarded = []
    for path in (root / "rl_runs/visualization").glob("*/execution.json"):
        if discard_incomplete_visualization(path.parent, project_root=root):
            discarded.append(str(path.parent))
    return discarded


def _monitor(directory, entry):
    process, owner = entry["process"], entry["owner"]
    stopped = False
    stop_deadline = None
    error = None
    try:
        while process.poll() is None:
            if entry["stop"].wait(0.2):
                stopped = True
                if stop_deadline is None:
                    stop_deadline = time.monotonic() + 8
                if time.monotonic() >= stop_deadline:
                    break
                # Erst Zeit für einen geordneten Stopp lassen. Ein hängender
                # Prozess wird danach über seinen eigenen Job beendet.
                time.sleep(0.1)
        # Auch nach einem natürlichen Ende werden eigene Restprozesse bereinigt.
        owner.close()
    except Exception as failure:
        error = str(failure)
    try:
        with _REGISTRY_LOCK:
            stopped = stopped or entry["stop"].is_set()
            entry["cleanup_error"] = error
            value = _read_json(directory / "execution.json")
            value.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),
                         elapsed_seconds=time.monotonic() - entry["started"],
                         cleanup_confirmed=error is None, stop_requested=stopped)
            if error is not None:
                value.update(status="cleanup_uncertain", error=error)
            else:
                try:
                    progress = _read_json(directory / "progress.json")
                except (OSError, ValueError):
                    progress = {}
                complete = process.returncode == 0 and progress.get("status") == "finished"
                if complete and progress.get("outcome") == "completed":
                    value["status"] = "finished"
                elif stopped or (complete and progress.get("outcome") == "stopped"):
                    value["status"] = "stopped"
                else:
                    value["status"] = "finished" if complete else "failed"
                if not complete and not stopped:
                    value["error"] = progress.get("error") or (_last_log_error(_log_tail(directory)) or
                                         "Die Visualisierung wurde ohne vollständigen Abschluss beendet.")
            _write_json(directory / "execution.json", value)
    except Exception as failure:
        entry["cleanup_error"] = str(failure)
    finally:
        entry["log_stream"].close()
    if error is None and not entry.get("cleanup_error"):
        with _REGISTRY_LOCK:
            _REGISTRY.pop(str(directory), None)
        discard_incomplete_visualization(directory, project_root=value.get("project_root", PROJECT_ROOT))


def start_visualization(model_file, choice, *, seed=91, animation_speed=5, project_root=None, global_weights=None):
    from apps._internal.comparison import comparison_jobs
    from apps._internal.training import training_jobs
    from apps._internal.optimization.optimization_export import running_optimizations
    from apps._internal.web.web_session_processes import OwnedWebProcesses
    from SpineML.SimulationExecution.FactoryIdentity import model_file_hashes

    root = Path(project_root or PROJECT_ROOT).resolve()
    model = Path(model_file).resolve()
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Der Simulations-Seed muss zwischen 0 und 2**32-1 liegen.")
    if (isinstance(animation_speed, bool) or not isinstance(animation_speed, (int, float))
            or not math.isfinite(animation_speed) or not 0 < animation_speed <= 1000):
        raise ValueError("Die Animationsgeschwindigkeit muss größer als 0 und höchstens 1000 sein.")
    if not isinstance(choice, dict):
        raise ValueError("Eine gespeicherte Steuerung muss ausgewählt werden.")
    available = available_controls(model, project_root=root, global_weights=global_weights)
    selected = next((item for item in available if item["id"] == choice.get("id")), None)
    if selected is None:
        raise ValueError("Die gewählte Steuerung ist nicht mehr verfügbar oder passt nicht zur Fabrik.")

    with comparison_jobs._start_lock(root):
        if (running_visualizations(root) or running_optimizations(root)
                or training_jobs.running_trainings(project_root=root)
                or any(job.get("blocks_start") for job in comparison_jobs.running_evaluations(project_root=root))):
            raise RuntimeError("Ein anderer Auftrag läuft oder sein Prozessstatus ist ungeklärt.")
        evaluation_context = _evaluation_context(model, selected, root, global_weights)
        directory = root / "rl_runs/visualization" / uuid4().hex
        directory.mkdir(parents=True, exist_ok=False)
        directory = _directory(directory, root)
        owner = OwnedWebProcesses()
        plan = dict(selected, format_version=1, controller="web_visualization", project_root=str(root),
                    model_file=str(model), model_sha256=sorted(model_file_hashes(model))[0], seed=seed,
                    animation_speed=float(animation_speed), output_directory=str(directory), owner_pid=os.getpid(),
                    private_job_name=owner.job_name, gate_file=str(directory / "start_ready.json"),
                    visualization_mode="browser", evaluation_context=evaluation_context)
        metadata = {"format_version": 1, "controller": "web_visualization", "directory": str(directory),
                    "project_root": str(root), "model_file": str(model), "label": selected["label"],
                    "model_sha256": plan["model_sha256"],
                    "policy_kind": selected["policy_kind"], "seed": seed, "status": "starting",
                    "visualization_mode": "browser",
                    "cleanup_confirmed": False, "started_at_utc": datetime.now(timezone.utc).isoformat(),
                    "web_session_id": os.environ.get("SPINEML_WEB_SESSION_ID")}
        process = None
        log_stream = None
        try:
            _write_json(directory / "plan.json", plan)
            _write_json(directory / "execution.json", metadata)
            env = os.environ.copy()
            paths = [str(root / "sources/apps/_internal/web/bootstrap"), str(root / "sources")]
            if env.get("PYTHONPATH"):
                paths.append(env["PYTHONPATH"])
            env["PYTHONPATH"] = os.pathsep.join(paths)
            options = {"cwd": str(root), "env": env, "shell": False}
            if os.name == "nt":
                env["SPINEML_WEB_JOB_NAME"] = owner.job_name
                env["SPINEML_WEB_VENV_PYTHON"] = env.get("SPINEML_WEB_VENV_PYTHON", sys.executable)
                options["creationflags"] = subprocess.CREATE_NO_WINDOW
            else:
                env.pop("SPINEML_WEB_JOB_NAME", None)
                env.pop("SPINEML_WEB_VENV_PYTHON", None)
                options["start_new_session"] = True
            command = [sys.executable, "-X", "utf8", "-u", "-m",
                       "apps._internal.visualization.visual_simulation_runtime", "--plan", str(directory / "plan.json")]
            log_stream = (directory / "simulation.log").open("w", encoding="utf-8")
            process = subprocess.Popen(command, stdout=log_stream, stderr=log_stream, **options)
            if os.name == "nt":
                owner.track_launcher(process)
            else:
                owner.attach(process)
            entry = {"process": process, "owner": owner, "stop": threading.Event(),
                     "started": time.monotonic(), "log_stream": log_stream}
            with _REGISTRY_LOCK:
                _REGISTRY[str(directory)] = entry
            metadata.update(status="running", launcher_pid=process.pid)
            _write_json(directory / "execution.json", metadata)
            _write_json(directory / "start_ready.json", {"ready": True})
            threading.Thread(target=_monitor, args=(directory, entry), daemon=True,
                             name="SpineML-visualization").start()
        except Exception as failure:
            cleanup_error = None
            try:
                owner.close()
            except Exception as error:
                cleanup_error = str(error)
            metadata.update(status="cleanup_uncertain" if cleanup_error else "failed",
                            cleanup_confirmed=cleanup_error is None,
                            error=str(failure) + ("; " + cleanup_error if cleanup_error else ""))
            _write_json(directory / "execution.json", metadata)
            if log_stream is not None:
                log_stream.close()
            if cleanup_error is None:
                with _REGISTRY_LOCK:
                    _REGISTRY.pop(str(directory), None)
                discard_incomplete_visualization(directory, project_root=root)
            raise
    return read_visualization(directory, project_root=root)


def stop_visualization(directory, *, project_root=None):
    root = Path(project_root or PROJECT_ROOT).resolve()
    directory = _directory(directory, root)
    with _REGISTRY_LOCK:
        entry = _REGISTRY.get(str(directory))
        current = read_visualization(directory, project_root=root)
        if not current["blocks_start"]:
            return current
        if entry is None or current.get("status") == "cleanup_uncertain":
            raise RuntimeError("Der eigene aktive Prozess ist nicht sicher verfügbar; kein Beenden über gespeicherte PIDs.")
        _write_json(directory / "stop_requested.json", {"requested": True})
        entry["stop"].set()
        value = _read_json(directory / "execution.json")
        value.update(status="stopping", stop_requested=True)
        _write_json(directory / "execution.json", value)
    return read_visualization(directory, project_root=root)
