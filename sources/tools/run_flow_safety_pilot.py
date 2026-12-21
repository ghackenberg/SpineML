"""Begrenzter frischer Pilot nach der gemeinsamen Pufferabsicherung, kein A/B-Test."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

SOURCES = Path(__file__).resolve().parents[1]
ROOT = SOURCES.parent
if str(SOURCES) not in sys.path:
    sys.path.insert(0, str(SOURCES))

EPISODES = 24
CHECKS = (8, 16, 24)
DEVELOPMENT_SEEDS = (41, 42)
RATE, CAP = 0.0001, 10


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def append(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_plan(output):
    output = Path(output).resolve()
    reference = ROOT / "trained_models/monte-carlo/mc_201"
    if output.exists() or ROOT not in output.parents or output == ROOT / "rl_runs":
        raise ValueError("Ein neuer Ausgabeordner innerhalb des Projekts ist erforderlich.")
    if not (ROOT / "rl_runs/experiments") in output.parents:
        raise ValueError("Pilotdaten gehören in einen neuen Ordner unter rl_runs/experiments.")
    manifest = read(reference / "manifest.json")
    final_seeds = manifest["evaluation_seeds"]
    if (not isinstance(final_seeds, list) or not final_seeds
            or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in final_seeds)
            or len(set(final_seeds)) != len(final_seeds)
            or set(final_seeds) & (set(range(1, 41)) | set(DEVELOPMENT_SEEDS))):
        raise ValueError("Endgültige Test-Seeds müssen vollständig vom Pilot getrennt bleiben.")
    factory = SOURCES / "examples/normal/example-5.py"
    if sha(factory) != manifest["artifact_context"]["model_sha256"]:
        raise ValueError("Die Fabrikdatei wurde gegenüber dem bisherigen Modell geändert.")
    return {
        "type": "fresh_flow_safety_development_pilot", "output": str(output),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_file": str(factory), "factory_sha256": sha(factory),
        "episodes": EPISODES, "workers": 2, "episodes_per_update": 2,
        "batch_size": 64, "learning_rate": 0.0001, "gamma": 1.0, "baseline_mode": "none",
        "network_seed": 201, "train_seeds": list(range(1, 31)),
        "baseline_seeds": list(range(31, 41)), "development_seeds": list(DEVELOPMENT_SEEDS),
        "reserved_final_test_seeds": list(final_seeds),
        "global_weights": dict(manifest["artifact_context"]["global_weights"]),
        "limit_safety_factor": 2.0, "check_after_episodes": list(CHECKS),
        "voluntary_wait_penalty": RATE, "voluntary_wait_penalty_mode": "progressive",
        "voluntary_wait_penalty_cap": CAP, "fresh_initialization": True,
        "old_weights_loaded_for_training": False, "automatic_best_checkpoint_selection": False,
        "source_hashes": {str(path.relative_to(ROOT)): sha(path) for path in sorted(SOURCES.rglob("*.py"))},
        "protected_input_hashes": {str(path.relative_to(ROOT)): sha(path) for path in (
            reference / "manifest.json", reference / "model.pt", reference / "training_checkpoint.pt",
            ROOT / "rl_runs/experiments/progressive_wait_20261221_1140/progressive/model.pt")},
        "watchdogs": {"calibration_seconds": 900, "training_including_checks_seconds": 1800,
                      "evaluation_seconds_per_seed": 180, "evaluation_diagnostic_decisions": 2500},
    }


def verify(plan):
    for path, digest in {**plan["source_hashes"], **plan["protected_input_hashes"]}.items():
        if sha(ROOT / path) != digest:
            raise ValueError(f"Eingabe/Quelltext seit Pilotstart geändert: {path}")
    if sha(plan["model_file"]) != plan["factory_sha256"]:
        raise ValueError("Die Fabrikdatei wurde seit Pilotstart geändert.")
    seal = Path(plan["output"]) / "calibration_hashes.json"
    if seal.exists():
        hashes = read(seal)
        if set(hashes) != {"baseline_report.json", "training_context.json"}:
            raise ValueError("Unvollständige Kalibrierungs-Prüfsummen.")
        for name, digest in hashes.items():
            if sha(seal.parent / name) != digest:
                raise ValueError(f"Kalibrierung seit Erstellung geändert: {name}")


def run_child(plan, phase, *, episode_count=None, seed=None, seconds):
    from tools.run_gamma_experiment import stop_owned_process
    output = Path(plan["output"])
    name = phase if episode_count is None else f"{phase}_ep{episode_count:03d}_seed{seed}"
    command = [sys.executable, str(Path(__file__).resolve()), "--output", str(output), "--phase", phase]
    if episode_count is not None:
        command += ["--episode-count", str(episode_count), "--seed", str(seed)]
    with (output / (name + ".log")).open("x", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            append(output / "processes.jsonl", {"phase": name, "pid": process.pid, "event": "started"})
            code = process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            stop_owned_process(process)
            append(output / "processes.jsonl", {"phase": name, "pid": process.pid, "event": "watchdog_timeout"})
            return False
        except BaseException:
            stop_owned_process(process)
            raise
    append(output / "processes.jsonl", {"phase": name, "pid": process.pid, "event": "exited", "exit_code": code})
    if code:
        raise RuntimeError(f"{name} fehlgeschlagen (Exitcode {code}); siehe Log.")
    return True


def calibrate(plan):
    from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationEvaluation, GlobalSimulationWeights
    from SpineML.Control.RLPolicy.Shared.TrainingSetup import build_training_context, calibrate_references
    output = Path(plan["output"])
    evaluation, report = calibrate_references(
        plan["model_file"], plan["baseline_seeds"],
        global_evaluation=GlobalSimulationEvaluation(GlobalSimulationWeights(**plan["global_weights"])),
        progress=lambda seed: print(f"Neue Heuristikkalibrierung, Seed {seed}", flush=True),
        limit_safety_factor=plan["limit_safety_factor"],
    )
    limit = report["limit_calibration"]["max_simulation_time"]
    report["simulation_time_limit"] = {"mode": "automatic", "max_simulation_time": limit,
                                       "requested_max_simulation_time": None}
    context = build_training_context(plan["model_file"], evaluation, {
        "max_simulation_time": limit, "response_timeout": 120.0,
        "voluntary_wait_penalty": RATE, "voluntary_wait_penalty_mode": "progressive",
        "voluntary_wait_penalty_cap": CAP,
    })
    verify(plan)
    write_new(output / "baseline_report.json", report)
    write_new(output / "training_context.json", context)
    write_new(output / "calibration_hashes.json", {name: sha(output / name)
        for name in ("baseline_report.json", "training_context.json")})
    print(f"Neue Zeitgrenze: {limit:g} Simulationsstunden", flush=True)


def evaluate(plan, episode_count, seed):
    import torch
    from SpineML.Control.RLPolicy.MonteCarlo.MonteCarloModel import MonteCarloModel
    from SpineML.Control.RLPolicy.Shared.SpineRLEnv import SpineRLEnv
    from SpineML.Control.RLPolicy.Shared.TrainingSetup import validate_training_context
    from tools.run_gamma_experiment import state_digest
    if episode_count not in CHECKS or seed not in DEVELOPMENT_SEEDS:
        raise ValueError("Nur die vorgesehenen Entwicklungsprüfungen sind erlaubt.")
    output = Path(plan["output"])
    model_path, evaluation, config = validate_training_context(read(output / "training_context.json"))
    checkpoint = output / f"pilot_ep_{episode_count:03d}.pt"
    checkpoint_hash = sha(checkpoint)
    torch.set_num_threads(1)
    model = MonteCarloModel.load(checkpoint, device="cuda", seed=None)
    model.policy.eval()
    model.policy.requires_grad_(False)
    before = state_digest(model.policy.state_dict())
    env = SpineRLEnv(model_path, evaluation, include_debug_info=False, **config)
    started = perf_counter()
    counts, waits, max_streak, streak, total_reward = Counter(), 0, 0, 0, 0.0
    terminated = truncated = False
    name = f"development_ep{episode_count:03d}_seed{seed}"
    try:
        observation, info = env.reset(seed=seed)
        for decisions in range(1, plan["watchdogs"]["evaluation_diagnostic_decisions"] + 1):
            request = env._request
            action, _ = model.predict(observation, deterministic=True)
            index = int(action.item())
            chosen = request.candidates[index]
            action_type = chosen["action_type"]
            counts[action_type] += 1
            voluntary = action_type.startswith("wait_") and any(
                not item["action_type"].startswith("wait_") for item in request.candidates)
            waits += int(voluntary)
            streak = streak + 1 if voluntary else 0
            max_streak = max(streak, max_streak)
            snapshot = request.observation.simulation_configuration_snapshot
            jobs = [state for state in snapshot["simulation_object_states_by_id"].values()
                    if state["object_type"] == "order_job"]
            observed_completed = sum(job["completed_time"] is not None for job in jobs)
            observation, reward, terminated, truncated, info = env.step(index)
            total_reward += float(reward)
            if decisions % 250 == 0:
                append(output / (name + "_progress.jsonl"), {"decisions": decisions,
                    "simulation_time": info["simulation_time"], "observed_completed_jobs": observed_completed,
                    "voluntary_waits": waits, "action_counts": dict(counts)})
                print(f"{name}: {decisions} Entscheidungen, t={info['simulation_time']:.2f}", flush=True)
            if terminated or truncated:
                break
        result = {"development_only": True, "mode": "deterministic", "episodes_trained": episode_count,
            "simulation_seed": seed, "decisions": decisions, "action_counts": dict(counts),
            "voluntary_wait_count": waits, "longest_consecutive_wait_run": max_streak,
            "terminated": bool(terminated), "truncated": bool(truncated),
            "episode_end_observed": bool(terminated or truncated),
            "stop_reason": "episode_ended" if terminated or truncated else "diagnostic_decision_cap",
            "simulation_time": float(info["simulation_time"]),
            "observed_completed_jobs": info.get("metrics", {}).get("completed_jobs", observed_completed),
            "metrics": info.get("metrics") if terminated or truncated else None,
            "global_cost": float(info["global_cost"]) if terminated or truncated else None,
            "cost_valid": bool(terminated and not truncated), "observed_return": total_reward,
            "limit_reason": info.get("truncation_reason") if terminated or truncated else None,
            "elapsed_seconds": perf_counter() - started, "checkpoint_sha256": checkpoint_hash,
            "policy_sha256": before,
        }
    finally:
        env.close()
    if state_digest(model.policy.state_dict()) != before or sha(checkpoint) != checkpoint_hash:
        raise RuntimeError("Eine Auswertung hat Netzgewichte verändert.")
    verify(plan)
    result["weights_preserved"] = True
    write_new(output / (name + ".json"), result)
    print(json.dumps(result), flush=True)


def train(plan):
    import numpy as np
    import torch
    from SpineML.Control.RLPolicy.MonteCarlo.MonteCarloModel import MonteCarloModel
    from SpineML.Control.RLPolicy.Shared.TrainingSetup import EnvironmentCreator
    from SpineML.Control.RLPolicy.Shared.TrainingCheckpoint import capture_random_state
    from tools.monte_carlo_reports import MonteCarloReports, write_manifest
    from tools.training_checkpoints import checkpoint_callback
    from tools.run_gamma_experiment import aggregate_episodes, state_digest
    output = Path(plan["output"])
    context, baseline = read(output / "training_context.json"), read(output / "baseline_report.json")
    torch.set_num_threads(1)
    random.seed(plan["network_seed"])
    np.random.seed(plan["network_seed"])
    creators = tuple(EnvironmentCreator(plan["model_file"], context, context["environment"],
                     tuple(plan["train_seeds"]), number) for number in range(plan["workers"]))
    records, checks = [], []

    class ObservedModel(MonteCarloModel):
        def _record_episode(self, batch):
            super()._record_episode(batch)
            info = json.loads(batch.info.episode_summary[-1])
            actual_return = math.fsum(float(value) for value in batch.rew)
            if not math.isclose(actual_return, info["episode_training_return"], rel_tol=1e-6, abs_tol=1e-7):
                raise RuntimeError("Episodenreturn und gelernte Rewards widersprechen sich.")
            record = {"episode_number": self.episodes_collected, "collection": self.collections_completed + 1,
                "worker_number": info["training_worker_number"], "seed": info["episode_seed"],
                "decision_count": len(batch), "reward_reason": info["reward_reason"],
                "global_cost": float(info["global_cost"]), "training_return": actual_return,
                "base_terminal_reward": float(info["base_reward"]), "metrics": info["metrics"],
                "voluntary_wait_count": info["voluntary_wait_count"],
                "episode_wait_penalty_units": info["episode_wait_penalty_units"],
                "episode_wait_penalty": info["episode_wait_penalty"], "simulation_time": info["simulation_time"]}
            records.append(record)
            append(output / "training_episodes.jsonl", record)
            print(f"Training {self.episodes_collected}/{EPISODES}: Seed {record['seed']}, "
                  f"fertig {info['metrics']['completed_jobs']}/24, freiwilliges Warten {record['voluntary_wait_count']}", flush=True)

    shape_env = creators[0]()
    try:
        model = ObservedModel(shape_env.observation_space, shape_env.action_space,
            network_schema=shape_env.unwrapped.encoder.network_schema, environment_creators=creators,
            seed=plan["network_seed"], learning_rate=plan["learning_rate"], batch_size=plan["batch_size"],
            episodes_per_update=plan["episodes_per_update"], gamma=plan["gamma"], baseline_mode="none", device="cuda")
    finally:
        shape_env.close()
    args = SimpleNamespace(algorithm="monte-carlo", output=output, device="cuda", gamma=1.0, baseline_mode="none",
        workers=2, episodes=EPISODES, train_seeds=plan["train_seeds"], baseline_seeds=plan["baseline_seeds"],
        evaluation_seeds=plan["reserved_final_test_seeds"], seed=plan["network_seed"],
        max_simulation_time=context["environment"]["max_simulation_time"], limit_safety_factor=2.0,
        voluntary_wait_penalty=RATE, voluntary_wait_penalty_mode="progressive", voluntary_wait_penalty_cap=CAP,
        learning_rate=plan["learning_rate"], batch_size=plan["batch_size"], episodes_per_update=2, checkpoint_every=1)
    runtime, manifest = write_manifest(args, context, baseline, model, 2)
    manifest["development_pilot"] = {"development_seeds": list(DEVELOPMENT_SEEDS),
        "checkpoint_episodes": list(CHECKS), "final_test_seeds_not_used": True,
        "flow_safety_source_hashes": plan["source_hashes"], "fresh_initialization": True}
    # Nur die gerade von diesem Aufruf angelegte Manifestdatei ergänzen.
    from tools.monte_carlo_reports import write_json
    write_json(output / "manifest.json", manifest)
    save = checkpoint_callback(args, manifest)
    started = perf_counter()
    reports = MonteCarloReports(args, runtime, baseline, started - baseline["elapsed_seconds"])
    model.save(output / "initial_model.pt")
    initial_sha = state_digest(model.policy.state_dict())
    write_new(output / "initial_state.json", {"fresh_initialization": True, "policy_sha256": initial_sha,
        "rng_sha256": state_digest(capture_random_state()), "old_weights_loaded": False})

    def boundary(current):
        verify(plan)
        save(current)
        append(output / "collection_history.jsonl", {"episodes": current.episodes_collected,
            "collection": current.collections_completed, "loss": current.last_loss,
            "gradient_updates": current.gradient_updates, "elapsed_seconds": perf_counter() - started})
        count = current.episodes_collected
        if count not in CHECKS:
            return
        checkpoint = output / f"pilot_ep_{count:03d}.pt"
        if checkpoint.exists():
            raise FileExistsError(f"Ein bestehender Pilot-Netzstand wird nicht überschrieben: {checkpoint}")
        current.save(checkpoint)
        before_rng = state_digest(capture_random_state())
        before_policy = state_digest(current.policy.state_dict())
        before_mode = current.policy.training
        before_learning = state_digest((current.algorithm.optim.state_dict(), current.episodes_collected,
            current.collections_completed, current.gradient_updates, current.worker_episode_counts))
        for seed in DEVELOPMENT_SEEDS:
            print(f"Deterministische Entwicklungsprüfung nach {count} Episoden: Seed {seed}", flush=True)
            complete = run_child(plan, "evaluate", episode_count=count, seed=seed,
                                 seconds=plan["watchdogs"]["evaluation_seconds_per_seed"])
            path = output / f"development_ep{count:03d}_seed{seed}.json"
            if complete:
                record = read(path)
            else:
                record = {"development_only": True, "episodes_trained": count, "simulation_seed": seed,
                    "stop_reason": "diagnostic_wall_clock_watchdog", "episode_end_observed": False,
                    "terminated": False, "truncated": False, "cost_valid": False,
                    "observed_completed_jobs": None, "metrics": None, "global_cost": None}
                # Auch ein gerade vor dem Timeout geschriebener Kinderbericht bleibt erhalten.
                # Der Supervisor kennzeichnet den Lauf trotzdem als unvollständig.
                write_new(output / f"development_ep{count:03d}_seed{seed}_watchdog.json", record)
                if not path.exists():
                    write_new(path, record)
            checks.append(record)
        if (state_digest(capture_random_state()) != before_rng or current.policy.training != before_mode
                or state_digest(current.policy.state_dict()) != before_policy
                or state_digest((current.algorithm.optim.state_dict(), current.episodes_collected,
                    current.collections_completed, current.gradient_updates, current.worker_episode_counts)) != before_learning):
            raise RuntimeError("Entwicklungsprüfung hat Trainingszustand oder Zufallsfolge verändert.")
        verify(plan)
        append(output / "evaluation_isolation_checks.jsonl", {"episodes": count,
            "training_rng_unchanged": True, "training_mode_unchanged": True, "training_weights_unchanged": True,
            "optimizer_and_training_counters_unchanged": True})

    try:
        model.learn(EPISODES, checkpoint_callback=boundary)
        model.save(output / "model.pt")
        reports.write_report(reports.finished_report(model, False))
    except BaseException as error:
        reports.write_report(reports.failed_report(model, error))
        raise
    write_new(output / "pilot_report.json", {"status": "finished", "development_only": True,
        "training": aggregate_episodes(records), "training_episodes": records, "development_checks": checks,
        "initial_policy_sha256": initial_sha, "final_policy_sha256": state_digest(model.policy.state_dict()),
        "gradient_updates": model.gradient_updates, "elapsed_training_and_check_seconds": perf_counter() - started,
        "reserved_final_test_seeds_used": False, "no_automatic_checkpoint_selection": True})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("calibrate", "train", "evaluate"), help=argparse.SUPPRESS)
    parser.add_argument("--episode-count", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.phase:
        plan = read(args.output / "pilot_plan.json")
        if Path(plan["output"]) != args.output.resolve():
            raise ValueError("Phasenaufruf und Pilotordner widersprechen sich.")
        verify(plan)
        if args.phase == "calibrate":
            calibrate(plan)
        elif args.phase == "train":
            train(plan)
        else:
            evaluate(plan, args.episode_count, args.seed)
        return
    plan = make_plan(args.output)
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "pilot_plan.json", plan)
    try:
        for phase, timeout in (("calibrate", plan["watchdogs"]["calibration_seconds"]),
                               ("train", plan["watchdogs"]["training_including_checks_seconds"])):
            print(f"Pilotphase {phase} gestartet; Log im neuen Pilotordner.", flush=True)
            if not run_child(plan, phase, seconds=timeout):
                raise TimeoutError(f"Pilotphase {phase}: Watchdog; keine automatische Fortsetzung.")
            verify(plan)
        write_new(output / "finished.json", {"status": "finished", "input_hashes_unchanged": True})
    except BaseException as error:
        write_new(output / "failed.json", {"status": "failed", "type": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    main()
