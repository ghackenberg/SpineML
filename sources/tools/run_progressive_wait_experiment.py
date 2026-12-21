"""Fresh capped progressive-wait pilot with a verified historical constant control.

A fresh two-episode constant-mode check must reproduce the historical first
update before a fresh twelve-episode progressive arm may start. No old model is
loaded for training and no global/default configuration is changed.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

SOURCES = Path(__file__).resolve().parents[1]
ROOT = SOURCES.parent
if str(SOURCES) not in sys.path:
    sys.path.insert(0, str(SOURCES))

from tools import run_gamma_experiment as shared
from tools import run_wait_penalty_experiment as training

RATE, CAP = 0.0001, 10
ARMS = {"constant_check": {"rate": RATE, "episodes": 2, "mode": "constant", "cap": CAP},
        "progressive": {"rate": RATE, "episodes": 12, "mode": "progressive", "cap": CAP}}
DEFAULT_CONTROL = ROOT / "rl_runs/experiments/wait_penalty_20261221_1059/wait_penalty/experiment_arm_report.json"


def parser():
    result = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    result.add_argument("--reference-run", type=Path, default=ROOT / "trained_models/monte-carlo/mc_201")
    result.add_argument("--control-report", type=Path, default=DEFAULT_CONTROL)
    result.add_argument("--model", type=Path, default=SOURCES / "examples/normal/example-5.py")
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--episodes", type=int, default=12)
    result.add_argument("--gamma", type=float, default=1.0)
    result.add_argument("--baseline-mode", default="none")
    result.add_argument("--voluntary-wait-penalty", type=float, default=RATE)
    result.add_argument("--voluntary-wait-penalty-mode", default="progressive")
    result.add_argument("--voluntary-wait-penalty-cap", type=int, default=CAP)
    result.add_argument("--development-seeds", type=int, nargs="+", default=[41, 42])
    result.add_argument("--trace-decisions", type=int, default=200)
    result.add_argument("--max-arm-seconds", type=int, default=1800)
    result.add_argument("--worker-arm", choices=tuple(ARMS), help=argparse.SUPPRESS)
    return result


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _base_context(context):
    result = deepcopy(context)
    result.pop("model_file", None)
    for key in ("voluntary_wait_penalty", "voluntary_wait_penalty_mode", "voluntary_wait_penalty_cap"):
        result["environment"].pop(key, None)
    return result


def _protocol_record(record, mode):
    """Normalize only a local copy; historical constant artifacts remain byte-identical."""
    result = dict(record)
    result.setdefault("voluntary_wait_penalty_mode", "constant")
    result.setdefault("voluntary_wait_penalty_cap", CAP)
    training._require(result["voluntary_wait_penalty_mode"], mode, "observed penalty mode")
    training._require(result["voluntary_wait_penalty_cap"], CAP, "observed penalty cap")
    training.validate_episode_arithmetic(result, RATE)
    return result


def validate_report(report, mode, episodes):
    for key, expected in (("status", "finished"), ("gamma", 1.0), ("baseline_mode", "none"),
                          ("voluntary_wait_penalty", RATE)):
        training._require(report.get(key), expected, f"report {key}")
    training._require(report.get("voluntary_wait_penalty_mode", "constant"), mode, "report mode")
    training._require(report.get("voluntary_wait_penalty_cap", CAP), CAP, "report cap")
    if report["initial_state"].get("baseline_state") != training.EMPTY_BASELINE:
        raise ValueError("Every arm requires an empty, fresh baseline.")
    records = report["training_episodes"]
    if len(records) != episodes or report["training"].get("episodes") != episodes:
        raise ValueError("The complete requested training budget must be recorded.")
    if sorted(row["collection"] for row in report["collections"]) != list(range(episodes // 2 + 1)):
        raise ValueError("Initial collection0 and all complete collection updates are required.")
    for number in range(1, episodes // 2 + 1):
        if sorted(row["worker_number"] for row in records if row["collection"] == number) != [0, 1]:
            raise ValueError("Each collection must contain one complete episode from each worker.")
    for row in records:
        _protocol_record(row, mode)
    training._first_update(report)
    if episodes > 2:
        runs = report["development_sampling"]
        if sorted((r["simulation_seed"], r["policy_seed"], r["mode"]) for r in runs) != [
                (41, 501, "sampling"), (42, 501, "sampling")]:
            raise ValueError("Both full development sampling runs are required.")
        for row in runs:
            if not (row["terminated"] or row["truncated"]):
                raise ValueError("Development runs must be complete episodes, not prefixes.")
            _protocol_record(row, mode)
        prefixes = report["start_prefixes"]
        if sorted((r["seed"], r["policy_seed"], r["mode"]) for r in prefixes) != [
                (41, 501, "argmax"), (41, 501, "sampling"), (42, 501, "argmax"), (42, 501, "sampling")]:
            raise ValueError("All four final maximum-200-decision prefixes are required.")
        for prefix in prefixes:
            decisions = prefix["decisions"]
            if isinstance(decisions, bool) or not isinstance(decisions, int) or not 1 <= decisions <= 200:
                raise ValueError("A final prefix must contain one to two hundred decisions.")
            if mode == "constant" and decisions != 200:
                raise ValueError("The historical constant control must retain its known 200-decision prefixes.")
            if decisions < 200 and not (prefix.get("episode_end_observed") is True
                                        and (prefix.get("terminated") is True or prefix.get("truncated") is True)):
                raise ValueError("A short progressive prefix must have an observed episode termination/truncation.")


def experiment_plan(args):
    """Read-only preflight with no imports of training, simulation, NumPy or Torch runtimes."""
    for key, expected in (("episodes", 12), ("gamma", 1.0), ("baseline_mode", "none"),
                          ("voluntary_wait_penalty", RATE), ("voluntary_wait_penalty_mode", "progressive"),
                          ("voluntary_wait_penalty_cap", CAP), ("trace_decisions", 200), ("max_arm_seconds", 1800)):
        training._require(getattr(args, key), expected, key)
    if args.development_seeds != [41, 42] or any(isinstance(seed, bool) for seed in args.development_seeds):
        raise ValueError("Controlled development seeds must be [41, 42].")
    plan = shared.experiment_plan(args)
    for key, expected in (("learning_rate", 0.0001), ("batch_size", 64), ("network_seed", 201)):
        training._require(plan[key], expected, key)
    control_path = args.control_report.resolve()
    directory = control_path.parent
    output = Path(plan["output"])
    if control_path.name != "experiment_arm_report.json" or output == directory.parent or directory.parent in output.parents:
        raise ValueError("Use a complete control report and a new output outside its historical experiment.")
    paths = {"control_report": control_path, "control_manifest": directory / "manifest.json",
             "control_original_plan": directory.parent / "experiment.json",
             "control_original_comparison": directory.parent / "comparison.json"}
    control, manifest, original, comparison = (_read(path) for path in paths.values())
    validate_report(control, "constant", 12)
    training._require(control.get("arm"), "wait_penalty", "historical constant control arm")
    training._require(original.get("status"), "finished", "historical experiment status")
    training._require(comparison.get("status"), "finished", "historical comparison status")
    for key in ("episodes_per_arm", "workers", "episodes_per_update", "learning_rate", "batch_size", "network_seed",
                "train_seeds", "development_seeds", "policy_seed", "trace_decisions", "factory_sha256",
                "reference_manifest_sha256", "reference_model_sha256"):
        training._require(original.get(key), plan[key], f"historical {key}")
    if original.get("fresh_initialization") is not True or original.get("reference_weights_loaded_for_training") is not False:
        raise ValueError("The historical constant control must itself have been freshly initialized.")
    checks = comparison["fairness_checks"]
    required = ("identical_initial_weights", "identical_initial_rng", "identical_cached_start_observations",
                "identical_first_collection_base_trajectory", "reward_arithmetic_validated")
    if (checks["zero_penalty_check"].get("first_update_weights_identical") is not True
            or any(checks["wait_penalty"].get(key) is not True for key in required)
            or comparison.get("penalty_B") != control):
        raise ValueError("The historical constant pilot must have passed its equivalence/fairness checks.")
    for key, expected in (("workers", 2), ("requested_workers", 2), ("requested_episodes", 12),
                          ("train_seeds", plan["train_seeds"]), ("evaluation_seeds", [41, 42])):
        training._require(manifest.get(key), expected, f"control manifest {key}")
    for key, expected in (("gamma", 1.0), ("baseline_mode", "none"), ("seed", 201),
                          ("learning_rate", 0.0001), ("batch_size", 64), ("episodes_per_update", 2),
                          ("voluntary_wait_penalty", RATE)):
        training._require(manifest["hyperparameters"].get(key), expected, f"control hyperparameter {key}")
    reference = _read(Path(plan["reference_run"]) / "manifest.json")
    if _base_context(manifest["artifact_context"]) != _base_context(reference["artifact_context"]):
        raise ValueError("Historical constant control has a different factory/evaluation/environment context.")
    environment = manifest["artifact_context"]["environment"]
    for key, expected in (("voluntary_wait_penalty", RATE), ("voluntary_wait_penalty_mode", "constant"),
                          ("voluntary_wait_penalty_cap", CAP)):
        training._require(environment.get(key, "constant" if key.endswith("mode") else CAP), expected, key)
    files = list(paths.values()) + [path for path in (directory / "model.pt", directory / "initial_model.pt",
                                                     directory / "training_checkpoint.pt") if path.is_file()]
    plan.pop("gammas")
    plan.pop("gamma_units")
    plan.update({"experiment_type": "progressive_wait_penalty_historical_constant_control",
                 "gamma": 1.0, "baseline_mode": "none", "voluntary_wait_penalty": RATE,
                 "voluntary_wait_penalty_mode": "progressive", "voluntary_wait_penalty_cap": CAP,
                 "arms": deepcopy(ARMS), "fresh_training_budget": 14, "control_reused": True,
                 "arm_execution": "sequential_subprocesses_constant_check_then_progressive",
                 **{key: str(path) for key, path in paths.items()},
                 "control_file_hashes": {str(path): shared.sha256(path) for path in files},
                 "historical_source_hashes": original.get("source_hashes", {}),
                 "limitations": [
                     "Historical constant12 is reused only after a fresh constant2 first-update equivalence check.",
                     "One network seed and twelve episodes: exploratory, not proof of final quality.",
                     "Eligibility is unchanged; progressive charge units are min(per-object eligible-wait streak,10).",
                     "Global costs exclude shaping; augmented training returns include it.",
                     "After the shared first collection, changed policies may produce different trajectories.",
                     "Development seeds are diagnostic, not an untouched final test.",
                     "Prefix stops are not episode limits and provide no complete episode costs."]})
    return plan


def verify_inputs(plan):
    training.verify_inputs(plan)


def validate_match(control, current, *, constant_check):
    mode, budget = ("constant", 2) if constant_check else ("progressive", 12)
    validate_report(current, mode, budget)
    for key in ("policy_sha256", "rng_sha256"):
        if control["initial_state"][key] != current["initial_state"][key]:
            raise ValueError(f"Initial {key} differs from the historical constant control.")
    def probes(report):
        rows = report["initial_state"]["start_probabilities"]
        result = {row["seed"]: row for row in rows}
        if len(rows) != 2 or set(result) != {41, 42}:
            raise ValueError("Cached initial probes must contain exactly seeds41/42.")
        return result
    if probes(control) != probes(current):
        raise ValueError("Cached initial observations/probabilities differ.")
    keys = ("worker_number", "seed", "decision_count", "reward_reason", "global_cost",
            "base_terminal_reward", "action_sha256", "voluntary_wait_count")
    def first(report, fields):
        return sorted(tuple(row[key] for key in fields) for row in report["training_episodes"] if row["collection"] == 1)
    if first(control, keys) != first(current, keys):
        raise ValueError("First-collection BASE actions/costs/end rewards differ before learning.")
    identical_update = training._first_update(control) == training._first_update(current)
    returns_equal = first(control, ("worker_number", "training_return")) == first(current, ("worker_number", "training_return"))
    if constant_check and (not identical_update or not returns_equal):
        raise ValueError("Constant-path first-update weights and training returns must match historical control exactly.")
    old_units = sorted((row["worker_number"], row.get("episode_wait_penalty_units", row["voluntary_wait_count"]))
                       for row in control["training_episodes"] if row["collection"] == 1)
    new_units = first(current, ("worker_number", "episode_wait_penalty_units"))
    if not constant_check and (old_units == new_units or returns_equal):
        raise ValueError("Progressive first-collection penalty units and augmented returns must expose the changed treatment.")
    return {"identical_initial_weights": True, "identical_initial_rng": True,
            "identical_cached_start_observations": True, "identical_first_collection_base_trajectory": True,
            "reward_arithmetic_validated": True, "first_update_weights_identical": identical_update,
            "first_update_weights_equality_required": constant_check,
            "first_collection_penalty_units_differ": old_units != new_units,
            "first_collection_augmented_returns_differ": not returns_equal}


def run_arm(plan, arm):
    if (plan["arms"] != ARMS or plan["gamma"] != 1.0 or plan["baseline_mode"] != "none"
            or plan["voluntary_wait_penalty"] != RATE or plan["voluntary_wait_penalty_mode"] != "progressive"
            or plan["voluntary_wait_penalty_cap"] != CAP):
        raise ValueError("Only the fixed constant2-check/progressive12 protocol at base0.0001/cap10 is supported.")
    verify_inputs(plan)
    training._run_training_arm(plan, arm, protocol=deepcopy(ARMS[arm]), source_manifest=plan["control_manifest"],
        experiment_metadata={"historical_constant_control_report": plan["control_report"],
                             "historical_constant_control_sha256": plan["control_file_hashes"][plan["control_report"]]},
        evaluate=arm == "progressive")


def run_experiment(args):
    plan = experiment_plan(args)
    plan["source_hashes"] = {**training.current_source_hashes(),
        str(Path(__file__).relative_to(ROOT)): shared.sha256(Path(__file__))}
    verify_inputs(plan)
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=False)
    for key, name in (("control_report", "historical_constant_report.json"),
                      ("control_manifest", "historical_constant_manifest.json"),
                      ("control_original_plan", "historical_constant_experiment.json"),
                      ("control_original_comparison", "historical_constant_comparison.json")):
        (output / name).write_bytes(Path(plan[key]).read_bytes())
    plan["status"] = "running"
    shared.write_json(output / "experiment.json", plan)
    active = None
    try:
        control, reports, checks = _read(plan["control_report"]), {}, {}
        for arm in ARMS:
            verify_inputs(plan)
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--output", str(output), "--worker-arm", arm]
            with (output / f"{arm}.log").open("x", encoding="utf-8") as stream:
                active = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                began = monotonic()
                print(f"Started {arm}: PID {active.pid}; log {output / (arm + '.log')}", flush=True)
                while True:
                    try:
                        code = active.wait(timeout=10)
                        break
                    except subprocess.TimeoutExpired:
                        if monotonic() - began > plan["max_arm_seconds"]:
                            shared.stop_owned_process(active)
                            raise TimeoutError(f"Watchdog expired for {arm}; no complete result.")
                if code:
                    raise RuntimeError(f"{arm} exited with code{code}; see its log.")
            verify_inputs(plan)
            reports[arm] = _read(output / arm / "experiment_arm_report.json")
            checks[arm] = validate_match(control, reports[arm], constant_check=arm == "constant_check")
            shared.write_json(output / f"{arm}_checks.json", checks[arm])
        shared.write_json(output / "comparison.json", {"status": "finished", "control_reused": True,
            "fairness_checks": checks, "fresh_training_budget": 14,
            "historical_constant_control": control, "constant_check": reports["constant_check"],
            "progressive": reports["progressive"], "control_provenance": {
                "report": plan["control_report"], "file_hashes": plan["control_file_hashes"],
                "historical_source_hashes": plan["historical_source_hashes"], "current_source_hashes": plan["source_hashes"]},
            "limitations": plan["limitations"]})
        plan["status"] = "finished"
    except BaseException as error:
        if active is not None:
            shared.stop_owned_process(active)
        plan["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, TimeoutError)) else "failed"
        plan["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        plan["finished_at"] = datetime.now(timezone.utc).isoformat()
        shared.write_json(output / "experiment.json", plan)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.worker_arm:
        run_arm(_read(args.output.resolve() / "experiment.json"), args.worker_arm)
    else:
        run_experiment(args)


if __name__ == "__main__":
    main()
