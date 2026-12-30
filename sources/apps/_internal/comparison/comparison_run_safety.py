"""Prüft gespeicherte Vergleichsläufe vor einer unveränderten Fortsetzung."""

from __future__ import annotations

import os
from pathlib import Path
import stat

from apps._internal.comparison import comparison_jobs


def _ordinary_path(path):
    """Verknüpfungen und Windows-Junctions dürfen keinen Laufpfad umlenken."""
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError(f"Verknüpfungen werden nicht verwendet: {path.name}")
    return info


def _checked_directory(directory, allowed, root):
    for path in (root / "rl_runs", allowed, directory, directory / "evaluation.json"):
        _ordinary_path(path)
    if not (directory / "evaluation.json").is_file() or not directory.is_dir():
        raise ValueError("Die ausgewählte Berichtsdatei ist nicht mehr vorhanden.")
    # Auch den gesamten Inhalt prüfen, ohne Links zu folgen.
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
        raise ValueError("Nur ein gespeicherter Steuerungsvergleich kann fortgesetzt werden.")
    return _checked_directory(report.parent, allowed, root)


def _optional_json(path):
    if not path.exists():
        return {}
    return comparison_jobs._read_json(path)


def _assert_inactive(directory, root):
    for job in comparison_jobs.running_evaluations(project_root=root):
        if Path(job["directory"]).resolve() == directory and job.get("blocks_start"):
            raise RuntimeError("Ein laufender oder ungeklärter Vergleich kann nicht fortgesetzt werden.")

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

    # Auch ein irrtümlich als fertig markierter Bericht darf nicht fortgesetzt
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
