"""Verschiebt gespeicherte Trainingsläufe ins Archiv und stellt sie wieder her."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import stat
from uuid import uuid4

from apps._internal.comparison import comparison_jobs
from apps._internal.training import training_jobs


def _absolute(path, root=None):
    value = Path(path)
    if not value.is_absolute() and root is not None:
        value = root / value
    return Path(os.path.abspath(value))


def _ordinary(path, *, missing=False):
    """Prüft auch Elternordner, bevor ein Pfad gelesen oder verschoben wird."""
    for component in reversed((path, *path.parents)):
        try:
            info = component.lstat()
        except FileNotFoundError:
            if missing:
                continue
            raise
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("Verknüpfungen und Windows-Junctions werden nicht verschoben.")
        if component != path and not stat.S_ISDIR(info.st_mode):
            raise ValueError("Ein Elternpfad ist kein gewöhnlicher Ordner.")


def _ordinary_tree(directory):
    _ordinary(directory)
    if not directory.is_dir():
        raise ValueError("Der gespeicherte Lauf ist kein Ordner.")
    pending = [directory]
    while pending:
        for path in pending.pop().iterdir():
            _ordinary(path)
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                pending.append(path)
            elif not stat.S_ISREG(mode):
                raise ValueError("Der Lauf enthält keine gewöhnliche Datei.")


def _output_path(value, root):
    output = _absolute(value, root)
    parents = (root / "trained_models/monte-carlo", root / "rl_runs/training", root / "rl_runs")
    reserved = {"comparison", "comparison_archive", "optimization", "training", "training_jobs",
                "training_archive", "web_sessions"}
    if output.parent not in parents or (output.parent == root / "rl_runs" and output.name in reserved):
        raise ValueError("Nur ein einzelner Modellordner dieses Projekts kann entfernt werden.")
    _ordinary(output, missing=True)
    return output


def _read_optional(path):
    if not path.exists():
        return None
    _ordinary(path)
    return comparison_jobs._read_json(path)


def _matching_job(output, root):
    jobs = root / "rl_runs/training_jobs"
    _ordinary(jobs, missing=True)
    found = []
    for plan_path in jobs.glob("*/plan.json"):
        try:
            _ordinary(plan_path)
            plan = comparison_jobs._read_json(plan_path)
            matches = _absolute(plan["output_dir"], root) == output
        except (OSError, ValueError, TypeError, KeyError):
            if plan_path.parent.name == output.name:
                raise ValueError("Die Herkunft dieses Trainingsauftrags ist nicht eindeutig.")
            continue
        if matches:
            _ordinary_tree(plan_path.parent)
            found.append((plan_path.parent, plan))
    named_job = jobs / output.name
    _ordinary(named_job, missing=True)
    if named_job.exists() and not any(directory == named_job for directory, _ in found):
        raise ValueError("Der gleichnamige Trainingsauftrag gehört nicht eindeutig zu diesem Netz.")
    if len(found) > 1:
        raise ValueError("Mehrere Trainingsaufträge verweisen auf denselben Modellordner.")
    return found[0] if found else (None, None)


def _identity(output, plan):
    manifest = _read_optional(output / "manifest.json")
    context = None
    if manifest is not None:
        if manifest.get("algorithm") != "TianshouREINFORCE":
            raise ValueError("Der Modellordner enthält kein unterstütztes Monte-Carlo-Netz.")
        context = manifest.get("artifact_context")
    if context is None and plan:
        context = plan
    if not isinstance(context, dict) or not re.fullmatch(r"[0-9a-fA-F]{64}", str(context.get("model_sha256", ""))):
        raise ValueError("Die zugehörige Fabrik ist nicht eindeutig gespeichert.")
    if plan and plan.get("model_sha256") != context["model_sha256"]:
        from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

        if not model_file_matches(plan["model_file"], context["model_sha256"]):
            raise ValueError("Netz und Trainingsauftrag gehören zu verschiedenen Fabriken.")
    return {"model_file": context.get("model_file"), "model_sha256": context["model_sha256"]}


def _check_run_lock(output):
    """Auch ein manuell gestartetes Training darf seinen Ordner behalten."""
    path = output / ".training.lock"
    if not path.exists():
        return
    _ordinary(path)
    with path.open("r+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        except OSError as error:
            raise RuntimeError("Dieser Modellordner wird noch von einem Training verwendet.") from error


def _assert_unused(output, job, root):
    for active in training_jobs.running_trainings(project_root=root):
        active_output = active.get("output_dir")
        if ((active_output and _absolute(active_output, root) == output)
                or (job is not None and _absolute(active["directory"], root) == job)
                or not active_output):
            raise RuntimeError("Das Training läuft noch oder sein Prozessstatus ist ungeklärt.")
    for active in comparison_jobs.running_evaluations(project_root=root):
        if not active.get("blocks_start"):
            continue
        paths = list(active.get("run_dirs") or [])
        if active.get("reference_run_dir"):
            paths.append(active["reference_run_dir"])
        if not paths or any(not isinstance(value, (str, Path)) or not str(value) for value in paths):
            raise RuntimeError("Ein laufender Vergleich hat keine eindeutig gespeicherte Netzauswahl.")
        if any(_absolute(value, root) == output for value in paths):
            raise RuntimeError("Ein laufender oder ungeklärter Vergleich verwendet dieses Netz.")
    if job is not None:
        current = training_jobs.read_training_job(job)
        if current.get("blocks_start"):
            raise RuntimeError("Der Trainingsauftrag ist noch aktiv oder nicht sicher beendet.")
    _check_run_lock(output)


def _archive_path(value, root):
    archive = _absolute(value, root)
    if archive.parent != root / "rl_runs/training_archive":
        raise ValueError("Nur ein einzelnes Trainingsarchiv dieses Projekts kann wiederhergestellt werden.")
    _ordinary_tree(archive)
    return archive


def _archive_record(directory, root):
    metadata = comparison_jobs._read_json(directory / "archive.json")
    if metadata.get("format_version") != 1 or metadata.get("artifact_type") != "archived_training":
        raise ValueError("Dieses Archiv enthält keinen gespeicherten Trainingslauf.")
    if metadata.get("state") not in ("moving", "archived", "recovery_required", "restored"):
        raise ValueError("Der Archivzustand ist nicht eindeutig.")
    output = _output_path(metadata["original_directory"], root)
    job = None
    if metadata.get("job_directory") is not None:
        job = _absolute(metadata["job_directory"], root)
        if job.parent != root / "rl_runs/training_jobs":
            raise ValueError("Das Archiv enthält keinen eigenen Trainingsauftrag.")
        _ordinary(job, missing=True)
    if type(metadata.get("model_present")) is not bool:
        raise ValueError("Die Archivbeschreibung des Modellordners fehlt.")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", str(metadata.get("model_sha256", ""))):
        raise ValueError("Die Fabrikkennung des Archivs fehlt.")
    expected = {"archive.json"}
    if metadata["model_present"]:
        expected.add("model")
    if job is not None:
        expected.add("job")
    if any(path.name not in expected for path in directory.iterdir()):
        raise ValueError("Das Archiv enthält zusätzliche, nicht zugeordnete Dateien.")
    return metadata, output, job


def archive_training(output_dir, *, project_root=None) -> Path:
    """Archiviert Netz, Lernprotokolle und den zugehörigen inaktiven Webauftrag."""
    root = _absolute(project_root or comparison_jobs.PROJECT_ROOT)
    output = _output_path(output_dir, root)
    with comparison_jobs._start_lock(root):
        output = _output_path(output_dir, root)
        job, plan = _matching_job(output, root)
        present = output.exists()
        if present:
            _ordinary_tree(output)
        if not present and job is None:
            raise ValueError("Der ausgewählte Trainingslauf ist nicht mehr vorhanden.")
        identity = _identity(output, plan)
        _assert_unused(output, job, root)
        archive_root = root / "rl_runs/training_archive"
        _ordinary(archive_root, missing=True)
        archive_root.mkdir(parents=True, exist_ok=True)
        destination = archive_root / f"{output.name}_{uuid4().hex}"
        destination.mkdir(exist_ok=False)
        metadata = {"format_version": 1, "artifact_type": "archived_training", "state": "moving",
                    "model_name": output.name, "original_directory": output.relative_to(root).as_posix(),
                    "model_present": present,
                    "job_directory": job.relative_to(root).as_posix() if job is not None else None,
                    "archived_at_utc": datetime.now(timezone.utc).isoformat(), **identity}
        comparison_jobs._atomic_json(destination / "archive.json", metadata)
        moved = []
        try:
            for source, target in ((output, destination / "model"), (job, destination / "job")):
                if source is not None and source.exists():
                    source.rename(target)
                    moved.append((source, target))
            metadata["state"] = "archived"
            comparison_jobs._atomic_json(destination / "archive.json", metadata)
        except BaseException:
            try:
                for source, target in reversed(moved):
                    target.rename(source)
                (destination / "archive.json").unlink()
                destination.rmdir()
            except OSError as rollback_error:
                metadata["state"] = "recovery_required"
                comparison_jobs._atomic_json(destination / "archive.json", metadata)
                raise RuntimeError(f"Archivierung unterbrochen; die Dateien bleiben unter {destination} erhalten.") from rollback_error
            raise
    return destination


def list_archived_trainings(model_file, *, project_root=None) -> list[dict]:
    """Liest nur archivierte Läufe der ausgewählten Fabrik, ohne das Netz zu laden."""
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

    root = _absolute(project_root or comparison_jobs.PROJECT_ROOT)
    directory = root / "rl_runs/training_archive"
    try:
        _ordinary(directory)
        candidates = list(directory.iterdir())
    except (OSError, ValueError):
        return []
    found = []
    for candidate in candidates:
        try:
            candidate = _archive_path(candidate, root)
            metadata, output, _ = _archive_record(candidate, root)
            if metadata.get("state") == "restored":
                continue
            if not model_file_matches(model_file, metadata["model_sha256"]):
                continue
            found.append({"id": candidate.name, "directory": str(candidate), "model_name": output.name,
                          "original_directory": str(output), "state": metadata.get("state"),
                          "archived_at_utc": metadata.get("archived_at_utc", ""),
                          "model_file": metadata.get("model_file"), "model_sha256": metadata["model_sha256"]})
        except (OSError, ValueError, TypeError, KeyError):
            continue
    found.sort(key=lambda row: (row["archived_at_utc"], row["id"]), reverse=True)
    return found


def restore_training(archive_directory, *, project_root=None) -> Path:
    """Stellt den ursprünglichen Speicherort wieder her, ohne ein Training zu starten."""
    root = _absolute(project_root or comparison_jobs.PROJECT_ROOT)
    directory = _archive_path(archive_directory, root)
    with comparison_jobs._start_lock(root):
        directory = _archive_path(archive_directory, root)
        metadata, output, job = _archive_record(directory, root)
        if metadata.get("state") == "restored":
            raise ValueError("Dieser Trainingslauf wurde bereits wiederhergestellt.")
        _assert_unused(output, job if job is not None and job.exists() else None, root)
        if (directory / "model").exists():
            _check_run_lock(directory / "model")
        parts = []
        if metadata["model_present"]:
            parts.append((directory / "model", output))
        if job is not None:
            parts.append((directory / "job", job))
        for source, target in parts:
            if target.exists() or target.is_symlink():
                raise FileExistsError("Ein vorhandener Modellordner oder Trainingsauftrag wird nicht überschrieben.")
            if not source.is_dir():
                raise ValueError("Ein Bestandteil des Trainingsarchivs fehlt.")
            _ordinary(source)
            _ordinary(target, missing=True)
        moved = []
        try:
            for source, target in parts:
                target.parent.mkdir(parents=True, exist_ok=True)
                source.rename(target)
                moved.append((source, target))
            metadata["state"] = "restored"
            comparison_jobs._atomic_json(directory / "archive.json", metadata)
        except BaseException:
            for source, target in reversed(moved):
                target.rename(source)
            raise
    return output
