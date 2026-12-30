"""Read-only evaluator report tables; no training or simulation execution."""

from __future__ import annotations

import csv
import io
import math
from statistics import mean, stdev


RL_POLICY = "RL (Tianshou REINFORCE)"
POLICY_LABELS = {
    RL_POLICY: "Monte Carlo",
    "Random": "Zufallssteuerung",
    "Heuristic (default)": "Standardheuristik",
    "Heuristic (optimized)": "Optimierte Heuristik",
}
TIME_METRICS = ("makespan", "total_tardiness", "total_transport_time", "tool_change_time")
COUNT_METRICS = (
    "total_jobs", "completed_jobs", "unfinished_jobs", "intact_jobs",
    "rework_job_count", "scrap_job_count", "downgraded_job_count",
)
RATE_COUNTS = {
    "intact_percent": "intact_jobs",
    "rework_percent": "rework_job_count",
    "scrap_percent": "scrap_job_count",
    "downgrade_percent": "downgraded_job_count",
}
VALUE_NAMES = ("global_cost", *TIME_METRICS, *COUNT_METRICS, *RATE_COUNTS, "elapsed_seconds")
EXTRA_VALUE_NAMES = ("total_cost", "decisions", "voluntary_wait_count", "simulation_end_time")


def _number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} muss eine Zahl sein.")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} muss endlich und nichtnegativ sein.")
    return float(value)


def _seeds(value, name: str) -> list[int]:
    message = f"{name} muss verschiedene nichtnegative ganzzahlige Seeds enthalten."
    if not isinstance(value, list) or not value:
        raise ValueError(message)
    for seed in value:
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError(message)
    if len(set(value)) != len(value):
        raise ValueError(message)
    return value


def _values(run: dict) -> dict:
    metrics = run.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("Ein Lauf enthält keine Produktionskennzahlen.")
    result = {"global_cost": _number(run.get("global_cost"), "Globale Kosten"),
              "elapsed_seconds": _number(run.get("elapsed_seconds"), "Laufzeit")}
    for name in TIME_METRICS:
        result[name] = _number(metrics.get(name), name)
    for name in COUNT_METRICS:
        value = metrics.get(name)
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} muss eine nichtnegative ganze Zahl sein.")
        result[name] = value
    total = result["total_jobs"]
    for name in COUNT_METRICS:
        if name != "total_jobs" and result[name] > total:
            raise ValueError("Eine Jobanzahl ist größer als die Gesamtzahl.")
    for name, count_name in RATE_COUNTS.items():
        if total:
            result[name] = 100.0 * result[count_name] / total
        else:
            result[name] = 0.0
    return result


def _legacy_comparison_view(report: dict) -> dict:
    """Recompute complete groups, averaging policy draws before simulation seeds."""
    if not isinstance(report, dict):
        raise ValueError("Der Bericht muss ein JSON-Objekt sein.")
    status = report.get("status")
    if status not in ("in_progress", "failed", "finished"):
        raise ValueError("Unbekannter Berichtsstatus.")
    seeds = _seeds(report.get("test_seeds"), "Test-Seeds")
    policy_seeds = report.get("policy_seeds")
    if policy_seeds is not None:
        policy_seeds = _seeds(policy_seeds, "Policy-Seeds")
        if report.get("deterministic") is not False:
            raise ValueError("Policy-Seed-Matrix benötigt stochastische Aktionsauswahl.")
    summary = report.get("summary")
    if not isinstance(summary, list) or not summary:
        raise ValueError("Die Liste der angeforderten Steuerungen fehlt.")
    policies = []
    for item in summary:
        if not isinstance(item, dict) or item.get("policy") not in POLICY_LABELS:
            raise ValueError("Unbekannte Steuerung im Bericht.")
        policy = item["policy"]
        if policy in policies:
            raise ValueError("Eine Steuerung steht doppelt in der Zusammenfassung.")
        policies.append(policy)
    if RL_POLICY not in policies:
        raise ValueError("Der Monte-Carlo-Lauf fehlt im Bericht.")
    expected = {}
    for policy in policies:
        expected[policy] = set()
        for seed in seeds:
            draws = [seed]
            if policy == RL_POLICY and policy_seeds is not None:
                draws = policy_seeds
            for policy_seed in draws:
                expected[policy].add((seed, policy_seed))
    runs = report.get("runs")
    if not isinstance(runs, list):
        raise ValueError("Die Einzelläufe müssen eine Liste sein.")
    indexed = {}
    for policy in policies:
        indexed[policy] = {}
    flat = []
    for run in runs:
        if not isinstance(run, dict) or run.get("policy") not in indexed:
            raise ValueError("Ein Lauf gehört zu keiner angeforderten Steuerung.")
        policy = run["policy"]
        seed, policy_seed = run.get("seed"), run.get("policy_seed", run.get("seed"))
        if type(seed) is not int or type(policy_seed) is not int:
            raise ValueError("Ein Lauf hat ungültige Seed-Angaben.")
        key = (seed, policy_seed)
        if key not in expected[policy]:
            raise ValueError("Ein Lauf gehört nicht zur angeforderten Testmatrix.")
        if key in indexed[policy]:
            raise ValueError("Ein Testfall steht doppelt im Bericht.")
        if type(run.get("terminated")) is not bool or type(run.get("truncated")) is not bool:
            raise ValueError("Die Endflags eines Laufs sind ungültig.")
        values = _values(run)
        completed = (run["terminated"] and not run["truncated"]
                     and values["unfinished_jobs"] == 0)
        row = {"policy": policy, "control": POLICY_LABELS[policy], "seed": seed,
               "policy_seed": policy_seed, "completed": completed,
               "truncated": run["truncated"],
               "limit_reason": str(run.get("limit_reason") or ""), **values}
        indexed[policy][key] = row
        flat.append(row)
    seed_rows, policy_rows = [], []
    for policy in policies:
        policy_seed_rows = []
        for seed in seeds:
            keys = set()
            for key in expected[policy]:
                if key[0] == seed:
                    keys.add(key)
            group = []
            for key in keys:
                if key in indexed[policy]:
                    group.append(indexed[policy][key])
            complete_group = len(group) == len(keys)
            completed_runs = 0
            truncated_runs = 0
            for record in group:
                if record["completed"]:
                    completed_runs += 1
                else:
                    complete_group = False
                if record["truncated"]:
                    truncated_runs += 1
            row = {"policy": policy, "control": POLICY_LABELS[policy], "seed": seed,
                   "expected_runs": len(keys), "recorded_runs": len(group),
                   "completed_runs": completed_runs,
                   "truncated_runs": truncated_runs,
                   "statistics_valid": complete_group}
            for name in VALUE_NAMES:
                if complete_group:
                    values = []
                    for record in group:
                        values.append(record[name])
                    row[name] = mean(values)
                else:
                    row[name] = None
            policy_seed_rows.append(row)
            seed_rows.append(row)
        actual = list(indexed[policy].values())
        valid = status == "finished"
        for record in policy_seed_rows:
            if not record["statistics_valid"]:
                valid = False
                break
        completed_runs = 0
        truncated_runs = 0
        for record in actual:
            if record["completed"]:
                completed_runs += 1
            if record["truncated"]:
                truncated_runs += 1
        row = {"policy": policy, "control": POLICY_LABELS[policy],
               "expected_runs": len(expected[policy]), "recorded_runs": len(actual),
               "completed_runs": completed_runs,
               "truncated_runs": truncated_runs,
               "missing_runs": len(expected[policy]) - len(actual), "statistics_valid": valid}
        for name in VALUE_NAMES:
            if valid:
                values = []
                for record in policy_seed_rows:
                    values.append(record[name])
                row[name] = mean(values)
            else:
                row[name] = None
        row["cost_std_across_seeds"] = None
        if valid and len(seeds) > 1:
            costs = []
            for record in policy_seed_rows:
                costs.append(record["global_cost"])
            row["cost_std_across_seeds"] = stdev(costs)
        policy_rows.append(row)
    elapsed = _number(report.get("elapsed_seconds", 0), "Berichtslaufzeit")
    exported_policy_seeds = None
    if policy_seeds is not None:
        exported_policy_seeds = list(policy_seeds)
    expected_runs = 0
    for keys in expected.values():
        expected_runs += len(keys)
    completed_runs = 0
    truncated_runs = 0
    for record in flat:
        if record["completed"]:
            completed_runs += 1
        if record["truncated"]:
            truncated_runs += 1
    return {"status": status, "test_seeds": list(seeds),
            "policy_seeds": exported_policy_seeds,
            "expected_runs": expected_runs,
            "recorded_runs": len(flat), "completed_runs": completed_runs,
            "truncated_runs": truncated_runs,
            "elapsed_seconds": elapsed, "policies": policy_rows,
            "per_seed": seed_rows, "runs": flat}


def comparison_plan(report: dict) -> tuple[dict, list[dict]]:
    """Validate named controllers and their complete, explicitly recorded case matrix.

    Only the version-2 format permits several networks/modes or a comparison
    without a network. Legacy reports keep their fixed, stricter policy names.
    This function reads metadata only; it never loads model weights.
    """
    if not isinstance(report, dict) or report.get("format_version") != 2:
        raise ValueError("Ein gemeinsamer Vergleich im Berichtsformat 2 ist erforderlich.")
    seeds = _seeds(report.get("test_seeds"), "Test-Seeds")
    draws = report.get("policy_seeds")
    if draws is not None:
        draws = _seeds(draws, "Policy-Seeds")
    controllers = report.get("controllers")
    if not isinstance(controllers, list) or not controllers:
        raise ValueError("Die Beschreibungen der angeforderten Steuerungen fehlen.")
    indexed = {}
    expected = set()
    for spec in controllers:
        if (not isinstance(spec, dict) or not isinstance(spec.get("id"), str)
                or not spec["id"].strip() or spec["id"] in indexed
                or spec.get("kind") not in ("random", "heuristic", "monte_carlo")
                or not isinstance(spec.get("label"), str) or not spec["label"].strip()):
            raise ValueError("Eine Steuerungsbeschreibung ist ungültig oder doppelt.")
        if spec["kind"] == "monte_carlo" and type(spec.get("deterministic")) is not bool:
            raise ValueError("Der Auswahlmodus eines Netzes fehlt.")
        indexed[spec["id"]] = spec
        stochastic = spec["kind"] == "monte_carlo" and not spec["deterministic"]
        if stochastic and draws is None:
            raise ValueError("Für eine stochastische Netzprüfung fehlen die Policy-Seeds.")
        for seed in seeds:
            case_draws = [seed]
            if stochastic:
                case_draws = draws
            for draw in case_draws:
                expected.add((spec["id"], seed, draw))
    cases = report.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Die angeforderte Vergleichsmatrix fehlt.")
    actual = set()
    for case in cases:
        if (not isinstance(case, dict) or not isinstance(case.get("policy"), str)
                or case["policy"] not in indexed
                or type(case.get("seed")) is not int or type(case.get("policy_seed")) is not int):
            raise ValueError("Ein angeforderter Testfall ist ungültig.")
        key = case["policy"], case["seed"], case["policy_seed"]
        if key in actual:
            raise ValueError("Ein Testfall steht doppelt in der Vergleichsmatrix.")
        actual.add(key)
    if actual != expected:
        raise ValueError("Die Vergleichsmatrix enthält nicht genau alle angeforderten Seeds und Modi.")
    return indexed, cases


def _optional_number(value, name):
    if value is None:
        return None
    return _number(value, name)


def _error_message(error):
    if isinstance(error, dict):
        return str(error.get("message") or error.get("type") or "Technischer Fehler")
    return str(error or "Technischer Fehler")


def _mean_present(rows, name, valid):
    if not valid or not rows:
        return None
    values = []
    for row in rows:
        if row[name] is None:
            return None
        values.append(row[name])
    return mean(values)


def _common_comparison_view(report: dict) -> dict:
    controllers, cases = comparison_plan(report)
    status = report.get("status")
    if status not in ("in_progress", "failed", "finished"):
        raise ValueError("Unbekannter Berichtsstatus.")
    seeds = report["test_seeds"]
    summary = report.get("summary")
    if not isinstance(summary, list) or len(summary) != len(controllers):
        raise ValueError("Die Zusammenfassung passt nicht zu den angeforderten Steuerungen.")
    summary_policies = set()
    for item in summary:
        if not isinstance(item, dict) or not isinstance(item.get("policy"), str):
            raise ValueError("Die Zusammenfassung passt nicht zu den angeforderten Steuerungen.")
        summary_policies.add(item["policy"])
    if summary_policies != set(controllers):
        raise ValueError("Die Zusammenfassung passt nicht zu den angeforderten Steuerungen.")
    expected = {}
    indexed = {}
    for policy in controllers:
        expected[policy] = set()
        indexed[policy] = {}
    for case in cases:
        policy = case["policy"]
        expected[policy].add((case["seed"], case["policy_seed"]))
    runs, failures = report.get("runs"), report.get("failed_cases", [])
    if not isinstance(runs, list) or not isinstance(failures, list):
        raise ValueError("Die Einzelläufe oder Fehlerfälle sind ungültig.")
    flat = []
    all_names = (*VALUE_NAMES, *EXTRA_VALUE_NAMES)
    all_runs = []
    for run in runs:
        all_runs.append((run, False))
    for run in failures:
        all_runs.append((run, True))
    for run, explicit_failure in all_runs:
        if (not isinstance(run, dict) or not isinstance(run.get("policy"), str)
                or run["policy"] not in indexed):
            raise ValueError("Ein Lauf gehört zu keiner angeforderten Steuerung.")
        policy = run["policy"]
        seed, draw = run.get("seed"), run.get("policy_seed", run.get("seed"))
        key = seed, draw
        if type(seed) is not int or type(draw) is not int or key not in expected[policy]:
            raise ValueError("Ein Lauf gehört nicht zur angeforderten Vergleichsmatrix.")
        if key in indexed[policy]:
            raise ValueError("Ein Testfall steht doppelt im Bericht.")
        failed = explicit_failure or run.get("status") == "failed" or bool(run.get("error"))
        error_message = ""
        if failed:
            error_message = _error_message(run.get("error"))
        spec = controllers[policy]
        row = {"policy": policy, "control": spec["label"], "kind": spec["kind"],
               "seed": seed, "policy_seed": draw, "failed": failed,
               "error": error_message,
               "worker_pid": run.get("worker_pid"),
               "completed": False, "truncated": False, "limit_reason": ""}
        if failed:
            # Unknown production metrics remain unknown, never successful zeros.
            for name in all_names:
                row[name] = None
            row["elapsed_seconds"] = _optional_number(run.get("elapsed_seconds"), "Laufzeit")
        else:
            if (type(run.get("terminated")) is not bool or type(run.get("truncated")) is not bool
                    or run["terminated"] == run["truncated"]):
                raise ValueError("Die Endflags eines Laufs sind ungültig.")
            values = _values(run)
            row.update(values)
            for name in EXTRA_VALUE_NAMES:
                row[name] = _optional_number(run.get(name), name)
            for name in ("decisions", "voluntary_wait_count"):
                if row[name] is not None and type(run[name]) is not int:
                    raise ValueError("Entscheidungs- und Warteanzahl müssen ganze Zahlen sein.")
            row.update(completed=(run["terminated"] and not run["truncated"]
                                  and values["unfinished_jobs"] == 0),
                       truncated=run["truncated"], limit_reason=str(run.get("limit_reason") or ""))
        indexed[policy][key] = row
        flat.append(row)

    seed_rows, policy_rows = [], []
    for policy, spec in controllers.items():
        own_seed_rows = []
        for seed in seeds:
            keys = set()
            for key in expected[policy]:
                if key[0] == seed:
                    keys.add(key)
            group = []
            for key in keys:
                if key in indexed[policy]:
                    group.append(indexed[policy][key])
            full = len(group) == len(keys)
            completed_runs = 0
            truncated_runs = 0
            failed_runs = 0
            costs_present = True
            for record in group:
                if record["completed"]:
                    completed_runs += 1
                if record["truncated"]:
                    truncated_runs += 1
                if record["failed"]:
                    failed_runs += 1
                    full = False
                if record["total_cost"] is None:
                    costs_present = False
            complete = full and completed_runs == len(group)
            row = {"policy": policy, "control": spec["label"], "kind": spec["kind"], "seed": seed,
                   "expected_runs": len(keys), "recorded_runs": len(group),
                   "completed_runs": completed_runs,
                   "truncated_runs": truncated_runs,
                   "failed_runs": failed_runs,
                   "statistics_valid": complete,
                   "total_cost_statistics_valid": full and costs_present}
            for name in all_names:
                row[name] = _mean_present(group, name, complete)
            # TotalCost contains explicit failure/timeout penalties; unlike raw
            # production means it can describe a fully observed time-limit run.
            row["total_cost"] = _mean_present(group, "total_cost", row["total_cost_statistics_valid"])
            own_seed_rows.append(row)
            seed_rows.append(row)
        actual = list(indexed[policy].values())
        valid = status == "finished"
        score_valid = status == "finished"
        for record in own_seed_rows:
            if not record["statistics_valid"]:
                valid = False
            if not record["total_cost_statistics_valid"]:
                score_valid = False
        completed_runs = 0
        truncated_runs = 0
        failed_runs = 0
        for record in actual:
            if record["completed"]:
                completed_runs += 1
            if record["truncated"]:
                truncated_runs += 1
            if record["failed"]:
                failed_runs += 1
        row = {"policy": policy, "control": spec["label"], "kind": spec["kind"],
               "expected_runs": len(expected[policy]), "recorded_runs": len(actual),
               "completed_runs": completed_runs,
               "truncated_runs": truncated_runs,
               "failed_runs": failed_runs,
               "missing_runs": len(expected[policy]) - len(actual), "statistics_valid": valid,
               "total_cost_statistics_valid": score_valid}
        for name in all_names:
            row[name] = _mean_present(own_seed_rows, name, valid)
        row["total_cost"] = _mean_present(own_seed_rows, "total_cost", score_valid)
        row["cost_std_across_seeds"] = None
        if valid and len(seeds) > 1:
            costs = []
            for record in own_seed_rows:
                costs.append(record["global_cost"])
            row["cost_std_across_seeds"] = stdev(costs)
        row["total_cost_std_across_seeds"] = None
        if score_valid and len(seeds) > 1:
            costs = []
            for record in own_seed_rows:
                costs.append(record["total_cost"])
            row["total_cost_std_across_seeds"] = stdev(costs)
        policy_rows.append(row)
    context = report.get("artifact_context")
    environment = None
    if isinstance(context, dict):
        environment = context.get("environment")
    cost_version = report.get("cost_version")
    if cost_version is None and isinstance(environment, dict):
        cost_version = environment.get("cost_version")
    successful_runs = 0
    for run in runs:
        if not run.get("error") and run.get("status") != "failed":
            successful_runs += 1
    completed_runs = 0
    truncated_runs = 0
    failed_runs = 0
    for record in flat:
        if record["completed"]:
            completed_runs += 1
        if record["truncated"]:
            truncated_runs += 1
        if record["failed"]:
            failed_runs += 1
    return {"format_version": 2, "status": status, "test_seeds": list(seeds),
            "policy_seeds": report.get("policy_seeds"),
            "controllers": list(controllers.values()),
            "expected_runs": len(cases), "recorded_runs": len(flat),
            "successful_runs": successful_runs,
            "completed_runs": completed_runs,
            "truncated_runs": truncated_runs,
            "failed_runs": failed_runs,
            "cost_version": cost_version,
            "elapsed_seconds": _number(report.get("elapsed_seconds", 0), "Berichtslaufzeit"),
            "policies": policy_rows, "per_seed": seed_rows, "runs": flat}


def build_comparison_view(report: dict) -> dict:
    """Build read-only legacy or explicit multi-controller result tables."""
    if isinstance(report, dict) and report.get("format_version") == 2:
        return _common_comparison_view(report)
    return _legacy_comparison_view(report)


def records_csv(rows: list[dict]) -> str:
    """CSV download without writing a file; strings cannot become spreadsheet formulas."""
    if not rows:
        return ""
    fields = []
    seen_fields = set()
    for row in rows:
        for key in row:
            if key not in seen_fields:
                fields.append(key)
                seen_fields.add(key)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        exported = {}
        for key, value in row.items():
            if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
                value = "'" + value
            exported[key] = value
        writer.writerow(exported)
    return output.getvalue()


def _saved_comparison_models(report: dict) -> tuple[list[str], list[str], str]:
    """Describe recorded networks without resolving or opening their paths."""
    from pathlib import PurePosixPath, PureWindowsPath

    def recorded_path(value):
        # Archives may have been produced on another operating system. In
        # particular, a Windows checkpoint still has a parent on a POSIX host.
        if "\\" in value or PureWindowsPath(value).drive:
            return PureWindowsPath(value)
        return PurePosixPath(value)

    directories, names, modes = [], [], set()
    if report.get("format_version") == 2:
        for controller in report["controllers"]:
            if controller["kind"] != "monte_carlo":
                continue
            directory = controller.get("run_dir")
            if isinstance(directory, str) and directory.strip():
                if directory not in directories:
                    directories.append(directory)
                    names.append(recorded_path(directory).name or directory)
            modes.add(controller["deterministic"])
    else:
        checkpoint = report.get("checkpoint")
        if isinstance(checkpoint, str) and checkpoint.strip():
            directory = recorded_path(checkpoint).parent
            directories.append(str(directory))
            names.append(directory.name or str(directory))
        if type(report.get("deterministic")) is bool:
            modes.add(report["deterministic"])
    selection_mode = "unknown"
    if report.get("format_version") == 2 and not modes:
        selection_mode = "not_applicable"
    elif modes == {True}:
        selection_mode = "deterministic"
    elif modes == {False}:
        selection_mode = "stochastic"
    elif modes == {True, False}:
        selection_mode = "mixed"
    return directories, names, selection_mode


def _saved_comparison_path_info(path, *, directory=False):
    """Reject linked/reparse archive paths before following any directory."""
    import stat

    for component in reversed((path, *path.parents)):
        info = component.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("Linked comparison archive paths are not supported.")
        is_directory = component != path or directory
        if is_directory and not stat.S_ISDIR(info.st_mode):
            raise ValueError("A comparison archive directory is not an ordinary directory.")
        if not is_directory and not stat.S_ISREG(info.st_mode):
            raise ValueError("A comparison report is not an ordinary file.")
    return info


def list_comparison_results(model_file, *, project_root=None) -> list[dict]:
    """List this factory's saved comparisons, independently of selected networks.

    Each valid ``rl_runs/comparison/*/evaluation.json`` is a separate row, in
    newest-file-first order. The existing report view supplies all run counts;
    incomplete, failed and interrupted reports keep their original semantics.
    Reports with linked or reparse path components are not followed.
    Neither network files nor the factory are executed or changed.
    """
    import json
    from pathlib import Path

    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

    root = Path(project_root) if project_root is not None else Path(__file__).absolute().parents[4]
    directory = root.absolute() / "rl_runs/comparison"
    try:
        _saved_comparison_path_info(directory, directory=True)
        paths = list(directory.glob("*/evaluation.json"))
    except (OSError, ValueError):
        return []
    results = []
    for path in paths:
        try:
            report_info = _saved_comparison_path_info(path)
            report = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(report, dict):
                continue
            context = report.get("artifact_context")
            expected = context.get("model_sha256") if isinstance(context, dict) else None
            if expected is None:
                expected = report.get("model_sha256")
            if not model_file_matches(model_file, expected):
                continue
            view = build_comparison_view(report)
            model_dirs, model_names, selection_mode = _saved_comparison_models(report)
            if view.get("format_version") == 2:
                controller_names = [controller["label"] for controller in view["controllers"]]
            else:
                controller_names = [policy["control"] for policy in view["policies"]]
            report_file = str(path.absolute())
            row = {"id": path.parent.name, "report_file": report_file,
                   "status": view["status"], "raw_status": report.get("status"),
                   "interrupted": report.get("interrupted", False),
                   "model_dirs": model_dirs, "model_names": model_names,
                   "controller_names": controller_names,
                   "selection_mode": selection_mode,
                   "test_seeds": list(view["test_seeds"]),
                   "expected_runs": view["expected_runs"],
                   "recorded_runs": view["recorded_runs"],
                   "completed_runs": view["completed_runs"],
                   "truncated_runs": view["truncated_runs"],
                   "elapsed_seconds": view["elapsed_seconds"]}
            if "failed_runs" in view:
                row["failed_runs"] = view["failed_runs"]
            results.append((report_info.st_mtime, report_file, row))
        except (OSError, UnicodeError, ValueError, TypeError, AttributeError,
                KeyError, OverflowError, RecursionError):
            # One malformed, disappearing or unreadable archive must not hide
            # any independently valid comparison.
            continue
    results.sort(key=lambda result: (-result[0], result[1]))
    return [result[2] for result in results]
