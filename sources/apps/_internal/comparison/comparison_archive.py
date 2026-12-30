"""Entfernt bestätigte Vergleiche aus der Anzeige, ohne ihre Dateien zu löschen."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
from uuid import uuid4

from apps._internal.comparison import comparison_jobs


_ARCHIVE_INFO = "archive_info.json"


def _ordinary_path(path):
    """Verknüpfungen und Windows-Junctions dürfen kein Archivziel umlenken."""
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError(f"Verknüpfungen werden nicht verschoben: {path.name}")
    return info


def _checked_directory(directory, allowed, root):
    for path in (root / "rl_runs", allowed, directory, directory / "evaluation.json"):
        _ordinary_path(path)
    if not (directory / "evaluation.json").is_file() or not directory.is_dir():
        raise ValueError("Die ausgewählte Berichtsdatei ist nicht mehr vorhanden.")
    # Vor dem Verschieben auch den gesamten Inhalt prüfen, ohne Links zu folgen.
    pending = [directory]
    while pending:
        current = pending.pop()
        for path in current.iterdir():
            info = _ordinary_path(path)
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif not stat.S_ISREG(info.st_mode):
                raise ValueError("Der Vergleichsordner enthält keine gewöhnliche Datei.")
    return directory


def _absolute_path(value, root):
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    return Path(os.path.abspath(path))


def _source_directory(report_file, root):
    report = _absolute_path(report_file, root)
    allowed = root / "rl_runs/comparison"
    if report.name != "evaluation.json" or report.parent.parent != allowed:
        raise ValueError("Nur ein gespeicherter Steuerungsvergleich kann entfernt werden.")
    return _checked_directory(report.parent, allowed, root)


def _archive_directory(value, root):
    directory = _absolute_path(value, root)
    allowed = root / "rl_runs/comparison_archive"
    if directory.parent != allowed:
        raise ValueError("Nur ein archivierter Steuerungsvergleich kann wiederhergestellt werden.")
    return _checked_directory(directory, allowed, root)


def _original_name(directory):
    metadata = _optional_json(directory / _ARCHIVE_INFO)
    if metadata:
        if metadata.get("format_version") != 1 or metadata.get("kind") != "comparison_archive":
            raise ValueError("Die Archivherkunft ist nicht lesbar.")
        name = metadata.get("original_name")
    else:
        # Frühere Archive hatten noch keine Herkunftsdatei.
        match = re.fullmatch(r"(.+)_[0-9a-f]{32}", directory.name)
        if match is None:
            raise ValueError("Der ursprüngliche Vergleichsname ist nicht bekannt.")
        name = match.group(1)
    if (not isinstance(name, str) or name in ("", ".", "..") or ":" in name or "\0" in name
            or name.rstrip(" .") != name or any(character in name for character in '<>"|?*')
            or PurePosixPath(name).name != name or PureWindowsPath(name).name != name
            or PureWindowsPath(name).is_reserved()):
        raise ValueError("Der ursprüngliche Vergleichsname ist ungültig.")
    return name


def _optional_json(path):
    if not path.exists():
        return {}
    return comparison_jobs._read_json(path)


def _assert_inactive(directory, root):
    for job in comparison_jobs.running_evaluations(project_root=root):
        if Path(job["directory"]).resolve() == directory and job.get("blocks_start"):
            raise RuntimeError("Ein laufender oder ungeklärter Vergleich kann nicht entfernt werden.")

    execution = _optional_json(directory / "execution.json")
    launch = _optional_json(directory / "launch.json")
    report = comparison_jobs._read_json(directory / "evaluation.json")
    progress = _optional_json(directory / "progress.json")
    if execution and execution.get("status") not in (
            "starting", "running", "finished", "failed", "cleanup_uncertain"):
        raise ValueError("Der gespeicherte Prozessstatus ist nicht eindeutig.")
    for data in (execution, report, progress):
        if (data.get("status") == "cleanup_uncertain" or data.get("cleanup_uncertain")
                or data.get("cleanup_confirmed") is False or data.get("cleanup_error")):
            raise RuntimeError("Die Prozessbereinigung dieses Vergleichs ist nicht bestätigt.")

    # Auch ein irrtümlich als fertig markierter Bericht darf nicht verschoben
    # werden, solange ein protokollierter Prozess noch lebt oder unprüfbar ist.
    processes = [execution.get("supervisor_pid"), execution.get("evaluator_pid"),
                 launch.get("supervisor_pid")]
    active_cases = progress.get("active_cases") or []
    if not isinstance(active_cases, list):
        raise ValueError("Der gespeicherte Workerstatus ist nicht lesbar.")
    for case in active_cases:
        if not isinstance(case, dict) or case.get("worker_pid") is None:
            raise ValueError("Der gespeicherte Workerstatus ist nicht lesbar.")
        processes.append(case.get("worker_pid"))
    started = comparison_jobs._moment(execution.get("started_at_utc"))
    finished = comparison_jobs._moment(execution.get("finished_at_utc"))
    confirmed_end = (execution.get("status") in ("finished", "failed")
                     and execution.get("cleanup_confirmed") is True
                     and started is not None and finished is not None and finished >= started)
    for pid in processes:
        if pid is None:
            continue
        if type(pid) is not int or not 1 <= pid <= 2**32 - 1:
            raise ValueError("Die gespeicherte Prozessnummer ist ungültig.")
        snapshot = comparison_jobs._process_snapshot(pid)
        if snapshot["alive"] is False:
            continue
        created = comparison_jobs._moment(snapshot.get("created_at_utc"))
        if created and started and finished:
            # Prozessnummern können inzwischen zu einem anderen Prozess gehören.
            if (created - started).total_seconds() < -180 or (created - finished).total_seconds() > 180:
                continue
            raise RuntimeError("Ein zum Vergleich passender Prozess ist noch aktiv oder nicht sicher prüfbar.")
        if snapshot["alive"] is True or not confirmed_end:
            raise RuntimeError("Ein protokollierter Prozess ist noch aktiv oder nicht sicher prüfbar.")
        # Eine bestätigte Sitzungsbereinigung belegt das Ende auch dann, wenn
        # Windows eine längst vergebene Prozessnummer nicht mehr prüfen lässt.
    if (report.get("status") == "in_progress"
            and not any(pid is not None for pid in processes)
            and execution.get("status") not in ("finished", "failed")):
        raise RuntimeError("Der Prozessstatus dieses Zwischenstands ist nicht sicher geklärt.")


def archive_comparison(report_file, *, project_root=None) -> Path:
    """Verschiebt genau einen inaktiven Lauf nach Bestätigung ins lokale Archiv.

    Modellgewichte und Optimierungsergebnisse bleiben unberührt. Die
    Weboberfläche liest nur ``comparison``, nicht ``comparison_archive``.
    """
    root = Path(project_root or comparison_jobs.PROJECT_ROOT).resolve()
    directory = _source_directory(report_file, root)
    archive = root / "rl_runs/comparison_archive"
    if archive.exists() or archive.is_symlink():
        _ordinary_path(archive)
        if not archive.is_dir():
            raise ValueError("Das Archivziel ist kein Ordner.")
    with comparison_jobs._start_lock(root):
        # Unter derselben Sperre prüfen, die auch neue Vergleiche schützt.
        directory = _source_directory(report_file, root)
        _assert_inactive(directory, root)
        if archive.exists() or archive.is_symlink():
            _ordinary_path(archive)
        archive.mkdir(exist_ok=True)
        destination = archive / f"{directory.name}_{uuid4().hex}"
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("Ein vorhandener Archivordner wird nicht überschrieben.")
        info_file = directory / _ARCHIVE_INFO
        if info_file.exists():
            metadata = comparison_jobs._read_json(info_file)
            if (metadata.get("kind") != "comparison_archive" or metadata.get("format_version") != 1
                    or metadata.get("original_name") != directory.name):
                raise ValueError("Eine fremde Archivherkunft wird nicht überschrieben.")
        else:
            comparison_jobs._atomic_json(info_file, {"format_version": 1,
                "kind": "comparison_archive", "original_name": directory.name})
        directory.rename(destination)
    return destination


def list_archived_comparisons(model_file, *, project_root=None) -> list[dict]:
    """Liest entfernte Vergleiche dieser Fabrik, ohne etwas wiederherzustellen."""
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

    root = Path(project_root or comparison_jobs.PROJECT_ROOT).resolve()
    archive = root / "rl_runs/comparison_archive"
    if not archive.exists():
        return []
    _ordinary_path(root / "rl_runs")
    _ordinary_path(archive)
    rows = []
    for entry in archive.iterdir():
        try:
            directory = _archive_directory(entry, root)
            report_file = directory / "evaluation.json"
            report = comparison_jobs._read_json(report_file)
            context = report.get("artifact_context") or {}
            expected = context.get("model_sha256") or report.get("model_sha256")
            if not model_file_matches(model_file, expected):
                continue
            original_name = _original_name(directory)
            row = {"id": original_name, "directory": str(directory),
                   "report_file": str(report_file), "original_name": original_name,
                   "original_directory": str(root / "rl_runs/comparison" / original_name)}
            stamp = directory.stat().st_mtime
            info = directory / _ARCHIVE_INFO
            if info.is_file():
                stamp = info.stat().st_mtime
            rows.append((stamp, directory.name, row))
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    rows.sort(key=lambda item: item[:2], reverse=True)
    return [row for _, _, row in rows]


def restore_comparison(archive_directory, *, project_root=None) -> Path:
    """Stellt einen entfernten Vergleich am ursprünglichen Platz wieder her."""
    root = Path(project_root or comparison_jobs.PROJECT_ROOT).resolve()
    directory = _archive_directory(archive_directory, root)
    active = root / "rl_runs/comparison"
    if active.exists() or active.is_symlink():
        _ordinary_path(active)
    with comparison_jobs._start_lock(root):
        directory = _archive_directory(archive_directory, root)
        _assert_inactive(directory, root)
        destination = active / _original_name(directory)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("Am ursprünglichen Platz liegt bereits ein Vergleich. Es wird nichts überschrieben.")
        directory.rename(destination)
    return destination / "evaluation.json"
