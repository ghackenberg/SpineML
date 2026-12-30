"""Entfernt bestätigte Vergleiche aus der Anzeige, ohne ihre Dateien zu löschen."""

from __future__ import annotations

import os
from pathlib import Path
import stat
from uuid import uuid4

from apps._internal.comparison import comparison_jobs


def _ordinary_path(path):
    """Verknüpfungen und Windows-Junctions dürfen kein Archivziel umlenken."""
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError(f"Verknüpfungen werden nicht verschoben: {path.name}")
    return info


def _source_directory(report_file, root):
    report = Path(report_file)
    if not report.is_absolute():
        report = root / report
    report = Path(os.path.abspath(report))
    allowed = root / "rl_runs/comparison"
    if report.name != "evaluation.json" or report.parent.parent != allowed:
        raise ValueError("Nur ein gespeicherter Steuerungsvergleich kann entfernt werden.")
    for path in (root / "rl_runs", allowed, report.parent, report):
        _ordinary_path(path)
    if not report.is_file() or not report.parent.is_dir():
        raise ValueError("Die ausgewählte Berichtsdatei ist nicht mehr vorhanden.")
    # Vor dem Verschieben auch den gesamten Inhalt prüfen, ohne Links zu folgen.
    pending = [report.parent]
    while pending:
        directory = pending.pop()
        for path in directory.iterdir():
            info = _ordinary_path(path)
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif not stat.S_ISREG(info.st_mode):
                raise ValueError("Der Vergleichsordner enthält keine gewöhnliche Datei.")
    return report.parent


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
    for pid in processes:
        if pid is not None and comparison_jobs._process_snapshot(pid)["alive"] is not False:
            raise RuntimeError("Ein protokollierter Prozess ist noch aktiv oder nicht sicher prüfbar.")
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
        directory.rename(destination)
    return destination
