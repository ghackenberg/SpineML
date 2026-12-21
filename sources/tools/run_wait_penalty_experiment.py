"""Controlled voluntary-wait experiment: historical A, zero-path check, fresh B.

Preflight and comparison use only the standard library. Training happens solely
in two sequential, isolated CUDA subprocesses (2 + 12 complete episodes).
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from time import monotonic, perf_counter
from types import SimpleNamespace

SOURCES = Path(__file__).resolve().parents[1]
ROOT = SOURCES.parent
if str(SOURCES) not in sys.path:
    sys.path.insert(0, str(SOURCES))

from tools import run_gamma_experiment as shared

GAMMA = 1.0
BASELINE_MODE = "none"
RATE = 0.0001
CONSTANT_MODE = "constant"
PENALTY_CAP = 10
ARMS = {"zero_penalty_check": {"rate": 0.0, "episodes": 2},
        "wait_penalty": {"rate": RATE, "episodes": 12}}
EMPTY_BASELINE = {"episode_count": 0, "return_sum": 0.0, "value": 0.0}
DEFAULT_CONTROL = ROOT / "rl_runs/experiments/baseline_ab_20261221_0953/no_baseline/experiment_arm_report.json"


def parser():
    result = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    result.add_argument("--reference-run", type=Path, default=ROOT / "trained_models/monte-carlo/mc_201")
    result.add_argument("--control-report", type=Path, default=DEFAULT_CONTROL)
    result.add_argument("--model", type=Path, default=SOURCES / "examples/normal/example-5.py")
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--episodes", type=int, default=12)
    result.add_argument("--voluntary-wait-penalty", type=float, default=RATE)
    result.add_argument("--voluntary-wait-penalty-mode", default=CONSTANT_MODE)
    result.add_argument("--voluntary-wait-penalty-cap", type=int, default=PENALTY_CAP)
    result.add_argument("--gamma", type=float, default=GAMMA)
    result.add_argument("--baseline-mode", default=BASELINE_MODE)
    result.add_argument("--development-seeds", type=int, nargs="+", default=[41, 42])
    result.add_argument("--trace-decisions", type=int, default=200)
    result.add_argument("--max-arm-seconds", type=int, default=1800)
    result.add_argument("--worker-arm", choices=tuple(ARMS), help=argparse.SUPPRESS)
    return result


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _require(actual, expected, label):
    if isinstance(actual, bool) or actual != expected:
        raise ValueError(f"Controlled protocol requires {label}={expected!r}, received {actual!r}.")


def _normalized_context(context):
    context = deepcopy(context)
    context.pop("model_file", None)  # Factory identity is its independently checked hash.
    context["environment"].setdefault("voluntary_wait_penalty", 0.0)
    context["environment"].setdefault("voluntary_wait_penalty_mode", CONSTANT_MODE)
    context["environment"].setdefault("voluntary_wait_penalty_cap", PENALTY_CAP)
    return context


def _first_update(report):
    entries = [entry for entry in report["collections"] if entry["collection"] == 1]
    if len(entries) != 1 or not entries[0].get("policy_sha256"):
        raise ValueError("Exactly one first-update policy hash is required.")
    return entries[0]["policy_sha256"]


def validate_control(plan, control, manifest, original_plan):
    """Require a genuinely matched, finished historical twelve-episode control."""
    for label, value, expected in (
            ("control status", control.get("status"), "finished"),
            ("control arm", control.get("arm"), "no_baseline"),
            ("control gamma", control.get("gamma"), GAMMA),
            ("control baseline", control.get("baseline_mode"), BASELINE_MODE),
            ("original experiment status", original_plan.get("status"), "finished")):
        _require(value, expected, label)
    for key in ("episodes_per_arm", "workers", "episodes_per_update", "learning_rate", "batch_size",
                "network_seed", "train_seeds", "development_seeds", "policy_seed", "trace_decisions",
                "factory_sha256", "reference_manifest_sha256", "reference_model_sha256"):
        _require(original_plan.get(key), plan[key], f"historical {key}")
    _require(original_plan.get("gamma"), GAMMA, "historical gamma")
    if (original_plan.get("fresh_initialization") is not True
            or original_plan.get("reference_weights_loaded_for_training") is not False):
        raise ValueError("The historical control must have used a fresh network, not reference weights.")
    for key, expected in (("workers", 2), ("requested_workers", 2), ("requested_episodes", 12),
                          ("train_seeds", plan["train_seeds"]), ("evaluation_seeds", [41, 42])):
        _require(manifest.get(key), expected, f"control manifest {key}")
    for key, expected in (("gamma", GAMMA), ("baseline_mode", BASELINE_MODE),
                          ("seed", 201), ("learning_rate", 0.0001),
                          ("batch_size", 64), ("episodes_per_update", 2)):
        _require(manifest.get("hyperparameters", {}).get(key), expected, f"control {key}")
    reference_manifest = _read(Path(plan["reference_run"]) / "manifest.json")
    if _normalized_context(manifest["artifact_context"]) != _normalized_context(reference_manifest["artifact_context"]):
        raise ValueError("Historical control and reference factory/environment contexts differ.")
    _require(manifest["artifact_context"]["environment"].get("voluntary_wait_penalty", 0.0), 0.0,
             "historical voluntary_wait_penalty")
    _require(manifest["artifact_context"]["environment"].get("voluntary_wait_penalty_mode", CONSTANT_MODE),
             CONSTANT_MODE, "historical voluntary_wait_penalty_mode")
    _require(manifest["artifact_context"]["environment"].get("voluntary_wait_penalty_cap", PENALTY_CAP),
             PENALTY_CAP, "historical voluntary_wait_penalty_cap")
    episodes = control.get("training_episodes", [])
    if len(episodes) != 12 or control.get("training", {}).get("episodes") != 12:
        raise ValueError("The reused control must contain twelve complete training episode records.")
    collections = control.get("collections", [])
    if (sorted(entry["collection"] for entry in collections if entry["collection"] > 0) != list(range(1, 7))
            or sum(entry["collection"] == 0 for entry in collections) > 1
            or any(entry["collection"] < 0 for entry in collections)):
        raise ValueError("The reused control must contain six complete collections.")
    for number in range(1, 7):
        if sum(episode["collection"] == number for episode in episodes) != 2:
            raise ValueError("Every historical collection must contain two episode records.")
    if control["initial_state"].get("baseline_state") != EMPTY_BASELINE:
        raise ValueError("The historical control must start with an empty baseline.")
    _first_update(control)
    runs = control.get("development_sampling", [])
    if sorted((run["simulation_seed"], run["policy_seed"], run["mode"]) for run in runs) != [
            (41, 501, "sampling"), (42, 501, "sampling")]:
        raise ValueError("Historical development runs do not match seeds 41/42 and policy seed 501.")
    if any(not (run.get("terminated") or run.get("truncated")) for run in runs):
        raise ValueError("Historical development evaluation must contain full episodes.")
    prefixes = control.get("start_prefixes", [])
    if sorted((p["seed"], p["policy_seed"], p["mode"], p["decisions"]) for p in prefixes) != [
            (41, 501, "argmax", 200), (41, 501, "sampling", 200),
            (42, 501, "argmax", 200), (42, 501, "sampling", 200)]:
        raise ValueError("Historical start prefixes do not match the controlled 200-decision protocol.")


def experiment_plan(args):
    """Read-only preflight; never import simulation/torch, start training or create output."""
    for name, expected in (("episodes", 12), ("gamma", GAMMA), ("baseline_mode", BASELINE_MODE),
                           ("voluntary_wait_penalty", RATE), ("trace_decisions", 200),
                           ("max_arm_seconds", 1800)):
        _require(getattr(args, name), expected, name)
    _require(getattr(args, "voluntary_wait_penalty_mode", CONSTANT_MODE), CONSTANT_MODE, "voluntary_wait_penalty_mode")
    _require(getattr(args, "voluntary_wait_penalty_cap", PENALTY_CAP), PENALTY_CAP, "voluntary_wait_penalty_cap")
    if args.development_seeds != [41, 42] or any(isinstance(seed, bool) for seed in args.development_seeds):
        raise ValueError("Controlled development seeds must be [41, 42].")
    plan = shared.experiment_plan(args)
    for name, expected in (("learning_rate", 0.0001), ("batch_size", 64), ("network_seed", 201)):
        _require(plan[name], expected, name)
    control_path = args.control_report.resolve()
    if control_path.name != "experiment_arm_report.json":
        raise ValueError("Historical control must be an experiment_arm_report.json file.")
    control_dir = control_path.parent
    original_plan_path = control_dir.parent / "experiment.json"
    output = Path(plan["output"])
    if output == control_dir.parent or control_dir.parent in output.parents:
        raise ValueError("New output must not be inside the historical experiment.")
    control, manifest, original_plan = _read(control_path), _read(control_dir / "manifest.json"), _read(original_plan_path)
    validate_control(plan, control, manifest, original_plan)
    files = [control_path, control_dir / "manifest.json", original_plan_path]
    files.extend(path for path in (control_dir / "model.pt", control_dir / "initial_model.pt",
                                   control_dir / "training_checkpoint.pt") if path.is_file())
    plan.pop("gammas")
    plan.pop("gamma_units")
    plan.update({"experiment_type": "voluntary_wait_penalty_historical_control_ab",
                 "gamma": GAMMA, "baseline_mode": BASELINE_MODE, "voluntary_wait_penalty": RATE,
                 "voluntary_wait_penalty_mode": CONSTANT_MODE, "voluntary_wait_penalty_cap": PENALTY_CAP,
                 "arms": deepcopy(ARMS), "fresh_training_budget": 14,
                 "arm_execution": "sequential_subprocesses_zero_check_then_B",
                 "control_reused": True, "control_report": str(control_path),
                 "control_manifest": str(control_dir / "manifest.json"),
                 "control_original_plan": str(original_plan_path),
                 "control_file_hashes": {str(path): shared.sha256(path) for path in files},
                 "historical_source_hashes": original_plan.get("source_hashes", {}),
                 "penalty_definition": "base reward minus rate for selected wait with a non-wait alternative",
                 "limitations": [
                     "Historical A is reused, not rerun under the modified sources; zero-path check is required.",
                     "One network seed and twelve episodes: exploratory, not proof of final quality.",
                     "Reward shaping changes the training objective, not the global cost metric.",
                     "After the shared first collection, changed policies may produce different trajectories.",
                     "Development seeds are diagnostic, not an untouched final test.",
                     "Start prefixes are not complete episodes and do not provide full episode costs."]})
    return plan


def verify_inputs(plan):
    checks = {str(Path(plan["reference_run"]) / "manifest.json"): plan["reference_manifest_sha256"],
              plan["reference_checkpoint"]: plan["reference_model_sha256"],
              plan["model_file"]: plan["factory_sha256"], **plan["control_file_hashes"]}
    checks.update({str(ROOT / name): value for name, value in plan.get("source_hashes", {}).items()})
    for name, expected in checks.items():
        if shared.sha256(Path(name)) != expected:
            raise ValueError(f"An immutable experiment input changed: {name}")


def validate_episode_arithmetic(episode, rate):
    """Validate actual collected reward sum against independently logged shaping components."""
    count = episode["voluntary_wait_count"]
    if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= episode["decision_count"]:
        raise ValueError("Invalid voluntary wait count.")
    values = [rate, episode["base_terminal_reward"], episode["training_return"], episode["episode_wait_penalty"]]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values) or rate < 0:
        raise ValueError("Reward arithmetic needs finite numeric values and a nonnegative rate.")
    mode = episode.get("voluntary_wait_penalty_mode", CONSTANT_MODE)
    cap = episode.get("voluntary_wait_penalty_cap", PENALTY_CAP)
    if mode not in (CONSTANT_MODE, "progressive") or isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError("Invalid penalty mode/cap metadata.")
    if mode == "progressive" and "episode_wait_penalty_units" not in episode:
        raise ValueError("Progressive reward arithmetic requires observed penalty units.")
    units = episode.get("episode_wait_penalty_units", count)
    if (isinstance(units, bool) or not isinstance(units, int) or not count <= units <= count * cap
            or mode == CONSTANT_MODE and units != count):
        raise ValueError("Invalid penalty units for the observed voluntary wait count/mode/cap.")
    penalty = rate * units
    if not math.isclose(episode["episode_wait_penalty"], penalty, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("Episode penalty is not rate times the observed penalty units.")
    expected = episode["base_terminal_reward"] - penalty
    if not math.isclose(episode["training_return"], expected, rel_tol=1e-7, abs_tol=1e-8):
        raise ValueError("Actual training return is not base terminal reward minus episode penalty.")
    return {"validated": True, "expected_training_return": expected}


def validate_match(control, current, *, zero_penalty):
    """Compare pre-learning trajectories by BASE reward, never shaped return or later B weights."""
    for field in ("policy_sha256", "rng_sha256"):
        if control["initial_state"][field] != current["initial_state"][field]:
            raise ValueError(f"Initial {field} differs from historical control.")
    if current["initial_state"].get("baseline_state") != EMPTY_BASELINE:
        raise ValueError("Fresh arm must have an empty initial baseline.")
    def probes(report):
        values = report["initial_state"]["start_probabilities"]
        result = {p["seed"]: p["initial_observation_sha256"] for p in values}
        if len(result) != 2 or set(result) != {41, 42}:
            raise ValueError("Expected cached start observations for seeds 41 and 42.")
        return result
    if probes(control) != probes(current):
        raise ValueError("Initial cached observations differ from historical control.")
    keys = ("worker_number", "seed", "decision_count", "reward_reason", "global_cost", "action_sha256")
    def first(report, shaped):
        result = []
        for episode in report["training_episodes"]:
            if episode["collection"] == 1:
                reward = episode["base_terminal_reward"] if shaped else episode["reward"]
                result.append(tuple(episode[key] for key in keys) + (reward,))
        if len(result) != 2:
            raise ValueError("First collection must contain exactly two complete episode records.")
        return sorted(result)
    if first(control, False) != first(current, True):
        raise ValueError("First-collection actions/costs/base terminal rewards differ before learning.")
    for episode in current["training_episodes"]:
        validate_episode_arithmetic(episode, 0.0 if zero_penalty else RATE)
    identical_update = _first_update(control) == _first_update(current)
    if zero_penalty and not identical_update:
        raise ValueError("Zero-penalty first-update weights do not match the historical control.")
    first_episodes = [e for e in current["training_episodes"] if e["collection"] == 1]
    changed_return = any(e["training_return"] != e["base_terminal_reward"] for e in first_episodes)
    if not zero_penalty and not changed_return:
        raise ValueError("Penalty B has no changed first-collection training return.")
    return {"identical_initial_weights": True, "identical_initial_rng": True,
            "identical_cached_start_observations": True, "identical_first_collection_base_trajectory": True,
            "reward_arithmetic_validated": True, "first_update_weights_identical": identical_update,
            "first_update_weights_equality_required": zero_penalty,
            "first_collection_augmented_return_differs": changed_return}


def _statistics(values):
    if not values:
        return None
    mean = math.fsum(values) / len(values)
    return {"count": len(values), "mean": mean, "min": min(values), "max": max(values),
            "std": math.sqrt(math.fsum((v - mean) ** 2 for v in values) / len(values)),
            "positive": sum(v > 0 for v in values), "negative": sum(v < 0 for v in values),
            "zero": sum(v == 0 for v in values)}


def _reward_to_go(rewards):
    total, values = 0.0, []
    for value in reversed(rewards):
        total += float(value)
        values.append(total)
    return list(reversed(values))


def run_arm(plan, arm):
    """Strict historical 2+12 protocol; other experiments use explicit injection below."""
    if plan["gamma"] != GAMMA or plan["baseline_mode"] != BASELINE_MODE or plan["arms"] != ARMS:
        raise ValueError("Only gamma=1, baseline_mode='none' and the fixed 2+12 protocol are supported.")
    _require(plan.get("voluntary_wait_penalty_mode", CONSTANT_MODE), CONSTANT_MODE, "historical experiment penalty mode")
    _require(plan.get("voluntary_wait_penalty_cap", PENALTY_CAP), PENALTY_CAP, "historical experiment penalty cap")
    verify_inputs(plan)
    _run_training_arm(plan, arm, protocol=ARMS[arm], source_manifest=plan["control_manifest"],
                      experiment_metadata={
                          "historical_control_report": plan["control_report"],
                          "historical_control_sha256": plan["control_file_hashes"][plan["control_report"]]},
                      evaluate=arm == "wait_penalty")


def _run_training_arm(plan, arm, *, protocol, source_manifest, experiment_metadata, evaluate):
    """Shared fresh training path with explicit episode/rate protocol, never global overrides.

    The calling experiment validates its own complete protocol and immutable inputs.
    This function owns only its new arm directory and never loads reference weights.
    """
    if plan["gamma"] != GAMMA or plan["baseline_mode"] != BASELINE_MODE:
        raise ValueError("The shared wait-penalty training path requires gamma=1 and baseline_mode='none'.")
    rate, budget = protocol["rate"], protocol["episodes"]
    mode = protocol.get("mode", plan.get("voluntary_wait_penalty_mode", CONSTANT_MODE))
    cap = protocol.get("cap", plan.get("voluntary_wait_penalty_cap", PENALTY_CAP))
    if (isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate < 0
            or isinstance(budget, bool) or not isinstance(budget, int) or budget < 2 or budget % 2):
        raise ValueError("Explicit training protocol needs a nonnegative finite rate and a positive even episode budget.")
    if mode not in (CONSTANT_MODE, "progressive") or isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError("Explicit training protocol needs a supported penalty mode and positive integer cap.")
    import numpy as np
    import torch
    from SpineML.Control.RLPolicy.MonteCarlo.MonteCarloModel import MonteCarloModel
    from SpineML.Control.RLPolicy.Shared.SpineRLEnv import SpineRLEnv
    from SpineML.Control.RLPolicy.Shared.TrainingCheckpoint import capture_random_state
    from SpineML.Control.RLPolicy.Shared.TrainingSetup import EnvironmentCreator, validate_training_context
    from tools.action_diagnostics import trace_prefix
    from tools.monte_carlo_reports import write_manifest
    from tools.training_checkpoints import checkpoint_callback

    output = Path(plan["output"]) / arm
    output.mkdir(exist_ok=False)
    manifest = _read(source_manifest)
    context = deepcopy(manifest["artifact_context"])
    context["model_file"] = plan["model_file"]
    context["environment"]["voluntary_wait_penalty"] = rate
    context["environment"]["voluntary_wait_penalty_mode"] = mode
    context["environment"]["voluntary_wait_penalty_cap"] = cap
    model_path, evaluation, env_config = validate_training_context(context, plan["model_file"])
    _require(env_config.get("voluntary_wait_penalty"), rate, "effective environment penalty")
    _require(env_config.get("voluntary_wait_penalty_mode"), mode, "effective environment penalty mode")
    _require(env_config.get("voluntary_wait_penalty_cap"), cap, "effective environment penalty cap")
    torch.set_num_threads(1)
    random.seed(plan["network_seed"])
    np.random.seed(plan["network_seed"])
    creators = tuple(EnvironmentCreator(model_path, context, env_config, tuple(plan["train_seeds"]), number)
                     for number in range(plan["workers"]))
    shape_environment = creators[0]()
    episode_records, collection_records, signals = [], [], {}

    class ObservedModel(MonteCarloModel):
        def _record_episode(self, batch):
            super()._record_episode(batch)
            info = json.loads(batch.info.episode_summary[-1])
            rewards = [float(value) for value in batch.rew]
            actual_return = math.fsum(rewards)
            count = int(info["voluntary_wait_count"])
            if mode == "progressive" and "episode_wait_penalty_units" not in info:
                raise RuntimeError("Progressive environment did not report penalty units.")
            episode = {"collection": self.collections_completed + 1,
                       "worker_number": info["training_worker_number"], "seed": info["episode_seed"],
                       "decision_count": len(batch), "reward_reason": info["reward_reason"],
                       "global_cost": float(info["global_cost"]), "reward": actual_return,
                       "base_terminal_reward": float(info["base_reward"]), "training_return": actual_return,
                       "voluntary_wait_count": count,
                       "episode_wait_penalty_units": int(info.get("episode_wait_penalty_units", count)),
                       "voluntary_wait_penalty_mode": mode, "voluntary_wait_penalty_cap": cap,
                       "episode_wait_penalty": float(info["episode_wait_penalty"]),
                       "action_sha256": shared.state_digest(np.asarray(batch.act)),
                       "simulation_time": info["simulation_time"], "truncation_reason": info.get("truncation_reason")}
            validate_episode_arithmetic(episode, rate)
            if not math.isclose(float(info["episode_training_return"]), actual_return, rel_tol=1e-7, abs_tol=1e-8):
                raise RuntimeError("Environment return differs from actual sum(batch.rew).")
            signal = signals.setdefault(episode["collection"], {"base": [], "augmented": []})
            signal["base"].extend([episode["base_terminal_reward"]] * len(batch))
            signal["augmented"].extend(_reward_to_go(rewards))
            episode_records.append(episode)
            with (output / "episodes.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(episode, allow_nan=False) + "\n")
            print(f"{arm}: episode {self.episodes_collected}/{budget}, seed {episode['seed']}, "
                  f"cost {episode['global_cost']:.5f}, waits {episode['voluntary_wait_count']}, "
                  f"return {actual_return:.7f}", flush=True)

    try:
        model = ObservedModel(shape_environment.observation_space, shape_environment.action_space,
                 network_schema=shape_environment.unwrapped.encoder.network_schema,
                 environment_creators=creators, seed=plan["network_seed"], gamma=GAMMA,
                 baseline_mode=BASELINE_MODE, learning_rate=plan["learning_rate"], batch_size=plan["batch_size"],
                 episodes_per_update=plan["episodes_per_update"], device="cuda")
    finally:
        shape_environment.close()
    probes = shared.prepare_probes(model_path, evaluation, env_config, plan["development_seeds"])
    args = SimpleNamespace(algorithm="monte-carlo", output=output, device="cuda", gamma=GAMMA,
            workers=plan["workers"], episodes=budget, train_seeds=plan["train_seeds"],
            baseline_seeds=manifest["baseline"]["seeds"], evaluation_seeds=plan["development_seeds"],
            seed=plan["network_seed"], max_simulation_time=env_config["max_simulation_time"],
            baseline_mode=BASELINE_MODE, voluntary_wait_penalty=rate,
            voluntary_wait_penalty_mode=mode, voluntary_wait_penalty_cap=cap,
            learning_rate=plan["learning_rate"], batch_size=plan["batch_size"],
            episodes_per_update=plan["episodes_per_update"], checkpoint_every=1)
    runtime, training_manifest = write_manifest(args, context, manifest["baseline"], model, plan["workers"])
    training_manifest["experiment"] = {"type": plan["experiment_type"], "arm": arm,
        "development_only": True, "reference_weights_loaded_for_training": False,
        "voluntary_wait_penalty": rate, "voluntary_wait_penalty_mode": mode,
        "voluntary_wait_penalty_cap": cap, **deepcopy(experiment_metadata)}
    shared.write_json(output / "manifest.json", training_manifest)
    save = checkpoint_callback(args, training_manifest)
    started = perf_counter()
    model.save(output / "initial_model.pt")
    initial = {"policy_sha256": shared.state_digest(model.policy.state_dict()),
               "rng_sha256": shared.state_digest(capture_random_state()),
               "baseline_state": dict(model.baseline_state),
               "start_probabilities": shared.start_probabilities(model, probes)}
    shared.write_json(output / "initial_state.json", initial)
    probabilities_before = initial["start_probabilities"]

    def after_collection(current):
        nonlocal probabilities_before
        if (current.algorithm.discounted_return_computation.gamma != GAMMA
                or current.baseline_mode != BASELINE_MODE or dict(current.baseline_state) != EMPTY_BASELINE):
            raise RuntimeError("Effective gamma/baseline changed during the experiment.")
        new_episodes = [e for e in episode_records if e["collection"] == current.collections_completed]
        # learn() first checkpoints the empty initial boundary, before collection 1.
        # Keep missing data an error for every actual completed collection.
        collection_signals = ({"base": [], "augmented": []} if current.collections_completed == 0
                              else signals.pop(current.collections_completed))
        probabilities_after = shared.start_probabilities(current, probes)
        entry = {"collection": current.collections_completed, "gamma": GAMMA, "baseline_mode": BASELINE_MODE,
                 "voluntary_wait_penalty": rate, "voluntary_wait_penalty_mode": mode,
                 "voluntary_wait_penalty_cap": cap, "episodes_collected": current.episodes_collected,
                 "gradient_updates": current.gradient_updates, "loss": current.last_loss,
                 "elapsed_seconds": perf_counter() - started,
                 "policy_sha256": shared.state_digest(current.policy.state_dict()),
                 "training": shared.aggregate_episodes(episode_records), "new_training_episodes": new_episodes,
                 "voluntary_wait_count": sum(e["voluntary_wait_count"] for e in new_episodes),
                 "episode_wait_penalty_units": sum(e["episode_wait_penalty_units"] for e in new_episodes),
                 "episode_wait_penalty_sum": math.fsum(e["episode_wait_penalty"] for e in new_episodes),
                 "base_episode_return": _statistics([e["base_terminal_reward"] for e in new_episodes]),
                 "augmented_episode_return": _statistics([e["training_return"] for e in new_episodes]),
                 "learning_signal": {name + "_reward_to_go": _statistics(values)
                                     for name, values in collection_signals.items()},
                 "start_probabilities_before_collection": probabilities_before,
                 "start_probabilities": probabilities_after}
        collection_records.append(entry)
        with (output / "collection_history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
        probabilities_before = probabilities_after
        save(current)
        print(f"{arm}: collection {current.collections_completed}, loss {current.last_loss}", flush=True)

    model.learn(budget, checkpoint_callback=after_collection)
    model.save(output / "model.pt")
    final_sha = shared.state_digest(model.policy.state_dict())
    development, prefixes = [], []
    if evaluate:
        for seed in plan["development_seeds"]:
            print(f"{arm}: full sampling development seed {seed}", flush=True)
            development.append(shared.complete_sampling_evaluation(
                model, model_path, evaluation, env_config, seed, plan["policy_seed"]))
            shared.write_json(output / "development_sampling.json", {"runs": development})
            for deterministic in (True, False):
                selection = "argmax" if deterministic else "sampling"
                environment = SpineRLEnv(model_path, evaluation, include_debug_info=False, **env_config)
                previous_mode = model.policy.training
                try:
                    model.policy.eval()
                    with shared.preserved_random_state(), (output / f"prefix_{selection}_seed{seed}.jsonl").open(
                            "x", encoding="utf-8") as stream:
                        prefixes.append(trace_prefix(model, environment, seed, deterministic=deterministic,
                            trace_decisions=plan["trace_decisions"], stream=stream, policy_seed=plan["policy_seed"]))
                finally:
                    environment.close()
                    model.policy.train(previous_mode)
    if shared.state_digest(model.policy.state_dict()) != final_sha:
        raise RuntimeError("Evaluation modified policy weights.")
    report = {"status": "finished", "arm": arm, "gamma": GAMMA, "baseline_mode": BASELINE_MODE,
              "voluntary_wait_penalty": rate, "voluntary_wait_penalty_mode": mode,
              "voluntary_wait_penalty_cap": cap, "runtime": runtime, "initial_state": initial,
              "final_policy_sha256": final_sha, "collections": collection_records,
              "training": shared.aggregate_episodes(episode_records), "training_episodes": episode_records,
              "gradient_updates": model.gradient_updates, "elapsed_seconds": perf_counter() - started,
              "final_start_probabilities": shared.start_probabilities(model, probes),
              "development_sampling": development, "start_prefixes": prefixes,
              "limitations": plan["limitations"]}
    shared.write_json(output / "experiment_arm_report.json", report)


def current_source_hashes():
    files = [Path(__file__), SOURCES / "tools/run_gamma_experiment.py", SOURCES / "tools/action_diagnostics.py",
             SOURCES / "tools/monte_carlo_reports.py", SOURCES / "tools/training_checkpoints.py"]
    files.extend((SOURCES / "SpineML/Control/RLPolicy").rglob("*.py"))
    return {str(path.relative_to(ROOT)): shared.sha256(path) for path in sorted(set(files))}


def run_experiment(args):
    plan = experiment_plan(args)
    plan["source_hashes"] = current_source_hashes()
    verify_inputs(plan)
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=False)
    # Exact original metadata is preserved, rather than relabelling A as a fresh run.
    for key, name in (("control_report", "historical_control_report.json"),
                      ("control_manifest", "historical_control_manifest.json"),
                      ("control_original_plan", "historical_control_experiment.json")):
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
                    raise RuntimeError(f"{arm} exited with code {code}; see its log.")
            verify_inputs(plan)
            reports[arm] = _read(output / arm / "experiment_arm_report.json")
            checks[arm] = validate_match(control, reports[arm], zero_penalty=arm == "zero_penalty_check")
            shared.write_json(output / f"{arm}_checks.json", checks[arm])
            # B cannot launch until the historical-equivalence smoke check passed.
        summary = {"status": "finished", "control_reused": True, "control_provenance": {
                       "report": plan["control_report"], "file_hashes": plan["control_file_hashes"],
                       "historical_source_hashes": plan["historical_source_hashes"],
                       "current_source_hashes": plan["source_hashes"]},
                   "fairness_checks": checks, "fresh_training_budget": 14,
                   "historical_control": control, "penalty_B": reports["wait_penalty"],
                   "zero_penalty_check": reports["zero_penalty_check"], "limitations": plan["limitations"]}
        shared.write_json(output / "comparison.json", summary)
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
    arguments = parser().parse_args(argv)
    if arguments.worker_arm:
        run_arm(_read(arguments.output.resolve() / "experiment.json"), arguments.worker_arm)
    else:
        run_experiment(arguments)


if __name__ == "__main__":
    main()
