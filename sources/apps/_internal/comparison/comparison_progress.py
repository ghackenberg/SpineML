"""Read-only progress from evaluator reports and bounded console-log tails."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import re


RL_POLICY = "RL (Tianshou REINFORCE)"
_POLICIES = (RL_POLICY, "Random", "Heuristic (default)", "Heuristic (optimized)")
_LINE = re.compile(
    r"^(?P<policy>RL \(Tianshou REINFORCE\)|Random|Heuristic \(default\)|Heuristic \(optimized\)), "
    r"Seed (?P<seed>\d+)(?:, Policy-Seed (?P<policy_seed>\d+))?: (?P<message>.+)$"
)
_PROGRESS = re.compile(
    r"^(?P<decisions>\d+) Entscheidungen, Simulationszeit=(?P<hours>\d+(?:\.\d+)?) h, "
    r"Laufzeit=(?P<seconds>\d+(?:\.\d+)?) s$"
)
_FINISHED = re.compile(r"^abgeschlossen=(?:True|False),")


def read_log_tail(path: str | Path, max_bytes: int = 65_536) -> str:
    """Read at most max_bytes; an incomplete first line of a long log is dropped.

    Missing/unreadable logs are not silently represented as empty logs: callers
    can display an explicit warning. A writer's incomplete final line is ignored
    by the progress parser until it forms a complete known progress message.
    """
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes muss eine positive ganze Zahl sein.")
    with Path(path).open("rb") as stream:
        stream.seek(0, 2)
        size = stream.tell()
        start = max(0, size - max_bytes)
        stream.seek(start)
        raw = stream.read(max_bytes)
    if start:
        _, separator, raw = raw.partition(b"\n")
        if not separator:
            return ""
    return raw.decode("utf-8-sig", errors="replace").replace("\r\n", "\n")


def _moment(value) -> datetime | None:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value):
            return None
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (ValueError, OverflowError, OSError):
            return None
    elif isinstance(value, str):
        try:
            result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    # Do not invent a timezone for ambiguous local timestamps.
    if result.tzinfo is None or result.utcoffset() is None:
        return None
    return result.astimezone(timezone.utc)


def _case_plan(report: dict) -> list[dict]:
    seeds = report.get("test_seeds")
    draws = report.get("policy_seeds")
    summary = report.get("summary")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("Gültige, verschiedene Test-Seeds fehlen.")
    for seed in seeds:
        if type(seed) is not int or seed < 0:
            raise ValueError("Gültige, verschiedene Test-Seeds fehlen.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Gültige, verschiedene Test-Seeds fehlen.")
    if draws is not None:
        if not isinstance(draws, list) or not draws:
            raise ValueError("Die Policy-Seeds sind ungültig.")
        for seed in draws:
            if type(seed) is not int or seed < 0:
                raise ValueError("Die Policy-Seeds sind ungültig.")
        if len(set(draws)) != len(draws):
            raise ValueError("Die Policy-Seeds sind ungültig.")
    if not isinstance(summary, list) or not summary:
        raise ValueError("Die angeforderten Steuerungen fehlen.")
    policies = []
    for item in summary:
        if isinstance(item, dict):
            policies.append(item.get("policy"))
    if len(policies) != len(summary):
        raise ValueError("Die angeforderten Steuerungen sind ungültig.")
    for policy in policies:
        if policy not in _POLICIES:
            raise ValueError("Die angeforderten Steuerungen sind ungültig.")
    if len(set(policies)) != len(policies):
        raise ValueError("Die angeforderten Steuerungen sind ungültig.")
    # The evaluator runs NN first, then its comparison policies in this order.
    cases = []
    for policy in _POLICIES:
        if policy not in policies:
            continue
        for seed in seeds:
            case_draws = [seed]
            if policy == RL_POLICY and draws is not None:
                case_draws = draws
            for policy_seed in case_draws:
                cases.append({"policy": policy, "seed": seed, "policy_seed": policy_seed})
    return cases


def _key(case: dict) -> tuple:
    return case.get("policy"), case.get("seed"), case.get("policy_seed", case.get("seed"))


def _parallel_progress(report, log_text, execution, log_mtime, now, progress):
    """Use explicit worker snapshots, never infer a running case from its order."""
    from apps._internal.comparison.comparison_report import comparison_plan

    controllers, cases = comparison_plan(report)
    case_numbers = {}
    for number, case in enumerate(cases, 1):
        case_numbers[_key(case)] = number
    runs, failures = report.get("runs"), report.get("failed_cases", [])
    if not isinstance(runs, list) or not isinstance(failures, list):
        raise ValueError("Die erfassten Einzelläufe oder Fehlerfälle fehlen.")
    recorded = set()
    failed_count = 0
    all_runs = []
    for run in runs:
        all_runs.append((run, False))
    for run in failures:
        all_runs.append((run, True))
    for run, explicit_failure in all_runs:
        if (not isinstance(run, dict) or not isinstance(run.get("policy"), str)
                or type(run.get("seed")) is not int or type(run.get("policy_seed")) is not int
                or _key(run) not in case_numbers or _key(run) in recorded):
            raise ValueError("Die erfassten Testfälle passen nicht zur Testmatrix.")
        recorded.add(_key(run))
        failed_count += explicit_failure or bool(run.get("error")) or run.get("status") == "failed"
    if not isinstance(execution, dict):
        execution = {}
    execution_status = execution.get("status")
    status = report["status"]
    if execution_status in ("failed", "cleanup_uncertain"):
        status = "failed"
    elif execution_status == "finished" and status != "finished":
        status = "incomplete"
    if progress is None:
        progress = report.get("progress", {})
    if not isinstance(progress, dict):
        raise ValueError("Der Worker-Fortschritt muss ein JSON-Objekt sein.")
    snapshots = progress.get("active_cases", report.get("active_cases", []))
    if not isinstance(snapshots, list):
        raise ValueError("Die Liste aktiver Worker ist ungültig.")
    active, active_keys = [], set()

    def number(value, name, integer=False):
        if value is None:
            return None
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0 or integer and type(value) is not int):
            raise ValueError(f"{name} ist ungültig.")
        return value

    if status == "in_progress":
        for snapshot in snapshots:
            if (not isinstance(snapshot, dict) or not isinstance(snapshot.get("policy"), str)
                    or type(snapshot.get("seed")) is not int or type(snapshot.get("policy_seed")) is not int
                    or _key(snapshot) not in case_numbers):
                raise ValueError("Ein aktiver Worker gehört nicht zur Vergleichsmatrix.")
            key = _key(snapshot)
            if key in active_keys:
                raise ValueError("Ein Testfall steht doppelt im Worker-Fortschritt.")
            active_keys.add(key)
            if key in recorded:
                # The atomic report and progress files can be read on opposite
                # sides of a completion. A recorded case is never still active.
                continue
            spec = controllers[snapshot["policy"]]
            active.append({"policy": snapshot["policy"], "control": spec["label"],
                           "kind": spec["kind"], "deterministic": spec.get("deterministic"),
                           "seed": snapshot["seed"], "policy_seed": snapshot["policy_seed"],
                           "case_number": case_numbers[key],
                           "worker_pid": number(snapshot.get("worker_pid"), "Worker-PID", True),
                           "decisions": number(snapshot.get("decisions"), "Entscheidungszahl", True),
                           "simulation_hours": number(snapshot.get("simulation_hours", snapshot.get("simulation_time")), "Simulationszeit"),
                           "case_elapsed_seconds": number(snapshot.get("case_elapsed_seconds", snapshot.get("elapsed_seconds")), "Falllaufzeit")})
    def case_number(item):
        return item["case_number"]

    active.sort(key=case_number)
    if now is None:
        current_time = datetime.now(timezone.utc)
    else:
        current_time = _moment(now)
    if current_time is None:
        raise ValueError("now muss einen eindeutigen Zeitpunkt mit Zeitzone enthalten.")
    log_time = _moment(log_mtime)
    started, finished = _moment(execution.get("started_at_utc")), _moment(execution.get("finished_at_utc"))
    elapsed = number(report.get("elapsed_seconds"), "Berichtslaufzeit")
    source = None
    if elapsed is not None:
        source = "report_snapshot"
    end = None
    if finished is not None:
        end = finished
    elif status == "in_progress":
        end = current_time
    if started is not None and end is not None and end >= started:
        elapsed, source = (end - started).total_seconds(), "supervisor_clock"
    lines = []
    for line in log_text.splitlines():
        if line.strip():
            lines.append(line.strip())
    progress_observed = False
    for item in active:
        if item["decisions"] is not None:
            progress_observed = True
            break
    log_updated_at = None
    log_age_seconds = None
    if log_time:
        log_updated_at = log_time.isoformat()
        log_age_seconds = max(0.0, (current_time - log_time).total_seconds())
    latest_log_line = None
    if lines:
        latest_log_line = lines[-1]
    return {"status": status, "report_status": report["status"], "execution_status": execution_status,
            "expected_runs": len(cases), "recorded_runs": len(recorded),
            "failed_runs": failed_count, "active_cases": active,
            "active_count": len(active), "pending_count": len(cases) - len(recorded) - len(active),
            "cpu_workers": progress.get("cpu_workers", report.get("cpu_workers")),
            "gpu_workers": progress.get("gpu_workers", report.get("gpu_workers")),
            "current_case": None, "decisions": None, "simulation_hours": None, "case_elapsed_seconds": None,
            "progress_observed": progress_observed,
            "total_elapsed_seconds": elapsed, "elapsed_source": source,
            "log_updated_at": log_updated_at,
            "log_age_seconds": log_age_seconds,
            "latest_log_line": latest_log_line, "log_completions_not_in_report": 0}


def build_live_progress(report: dict, log_text: str, execution: dict | None = None,
                        log_mtime=None, now=None, progress: dict | None = None) -> dict:
    """Infer the next case, but attach only progress logged for that exact case.

    Report counts remain report counts. A completion line may identify the next
    case while a read races with report writing, but is never an invented result.
    An execution status is supervisor metadata, not a check of any process PID.
    No ETA or percentage of episode completion is estimated from simulated time.
    """
    if not isinstance(report, dict) or report.get("status") not in (
            "in_progress", "failed", "finished"):
        raise ValueError("Der Berichtsstatus ist ungültig.")
    if not isinstance(log_text, str):
        raise ValueError("Das Protokoll muss Text sein.")
    if report.get("format_version") == 2:
        return _parallel_progress(report, log_text, execution, log_mtime, now, progress)
    cases = _case_plan(report)
    keys = set()
    for case in cases:
        keys.add(_key(case))
    runs = report.get("runs")
    if not isinstance(runs, list):
        raise ValueError("Die erfassten Einzelläufe fehlen.")
    recorded = set()
    for run in runs:
        if not isinstance(run, dict) or _key(run) not in keys or _key(run) in recorded:
            raise ValueError("Die erfassten Testfälle passen nicht zur Testmatrix.")
        recorded.add(_key(run))
    if not isinstance(execution, dict):
        execution = {}
    execution_status = execution.get("status")
    status = report["status"]
    if execution_status == "failed":
        status = "failed"
    elif execution_status == "finished" and status != "finished":
        # A stopped supervisor plus an unfinished report is not a live run.
        status = "incomplete"

    latest = {}
    log_finished = set()
    lines = []
    for line in log_text.splitlines():
        if line.strip():
            lines.append(line.strip())
    for line in lines:
        match = _LINE.fullmatch(line)
        if match is None:
            continue
        data = match.groupdict()
        seed = int(data["seed"])
        policy_seed = seed
        if data["policy_seed"]:
            policy_seed = int(data["policy_seed"])
        key = (data["policy"], seed, policy_seed)
        if key not in keys:
            continue
        if _FINISHED.match(data["message"]):
            log_finished.add(key)
            latest.pop(key, None)
            continue
        progress = _PROGRESS.fullmatch(data["message"])
        if progress is not None and key not in log_finished:
            latest[key] = {"decisions": int(progress["decisions"]),
                           "simulation_hours": float(progress["hours"]),
                           "case_elapsed_seconds": float(progress["seconds"])}

    current = None
    values = {"decisions": None, "simulation_hours": None, "case_elapsed_seconds": None}
    if status == "in_progress":
        for number, case in enumerate(cases, 1):
            key = _key(case)
            if key not in recorded and key not in log_finished:
                current = {**case, "case_number": number}
                values.update(latest.get(key, {}))
                break

    if now is None:
        current_time = datetime.now(timezone.utc)
    else:
        current_time = _moment(now)
    if current_time is None:
        raise ValueError("now muss einen eindeutigen Zeitpunkt mit Zeitzone enthalten.")
    log_time = _moment(log_mtime)
    started = _moment(execution.get("started_at_utc"))
    finished = _moment(execution.get("finished_at_utc"))
    report_elapsed = report.get("elapsed_seconds")
    total_elapsed = None
    if (isinstance(report_elapsed, (int, float)) and not isinstance(report_elapsed, bool)
            and math.isfinite(report_elapsed) and report_elapsed >= 0):
        total_elapsed = float(report_elapsed)
    elapsed_source = None
    if total_elapsed is not None:
        elapsed_source = "report_snapshot"
    end = None
    if finished is not None:
        end = finished
    elif status == "in_progress":
        end = current_time
    if started is not None and end is not None and end >= started:
        total_elapsed = (end - started).total_seconds()
        elapsed_source = "supervisor_clock"
    log_updated_at = None
    log_age_seconds = None
    if log_time:
        log_updated_at = log_time.isoformat()
        log_age_seconds = max(0.0, (current_time - log_time).total_seconds())
    latest_log_line = None
    if lines:
        latest_log_line = lines[-1]
    return {"status": status, "report_status": report["status"],
            "execution_status": execution_status, "expected_runs": len(cases),
            "recorded_runs": len(recorded), "current_case": current, **values,
            "progress_observed": values["decisions"] is not None,
            "total_elapsed_seconds": total_elapsed, "elapsed_source": elapsed_source,
            "log_updated_at": log_updated_at,
            "log_age_seconds": log_age_seconds,
            "latest_log_line": latest_log_line,
            "log_completions_not_in_report": len(log_finished - recorded)}
