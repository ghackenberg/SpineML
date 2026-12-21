"""Kontrollierter kurzer Gamma-A/B-Versuch, getrennt von bestehenden Trainingsläufen."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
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

from tools.trace_rl_actions import build_plan as trace_plan, sha256


ARMS = {"gamma_1": 1.0, "gamma_0999": 0.999}


def write_json(path, value):
    from SpineML.Control.RLPolicy.Shared.TrainingCheckpoint import atomic_write

    atomic_write(path, lambda temporary: temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def parser():
    result = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    result.add_argument("--reference-run", type=Path, default=ROOT / "trained_models/monte-carlo/mc_201")
    result.add_argument("--model", type=Path, default=SOURCES / "examples/normal/example-5.py")
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--episodes", type=int, default=4,
                        help="Vollständige Trainingsepisoden je Variante; Standard: 4, nur Vorversuch.")
    result.add_argument("--development-seeds", type=int, nargs="+", default=[41, 42])
    result.add_argument("--trace-decisions", type=int, default=200,
                        help="Länge der abschließenden Startdiagnosen, kein Trainingslimit.")
    result.add_argument("--max-arm-seconds", type=int, default=900,
                        help="Betriebliche Laufzeitüberwachung je Prozess; Abbruch ergibt kein Testergebnis.")
    result.add_argument("--worker-arm", choices=tuple(ARMS), help=argparse.SUPPRESS)
    return result


def experiment_plan(args):
    if isinstance(args.episodes, bool) or not isinstance(args.episodes, int) or args.episodes < 2 or args.episodes % 2:
        raise ValueError("Für zwei Worker muss die Episodenzahl positiv, gerade und mindestens 2 sein.")
    if args.max_arm_seconds < 60:
        raise ValueError("Die Prozessüberwachung muss mindestens 60 Sekunden erlauben.")
    plan = trace_plan(args.reference_run, args.output, model=args.model,
                      seeds=args.development_seeds, trace_decisions=args.trace_decisions)
    manifest = plan["manifest"]
    if set(args.development_seeds) & set(manifest.get("evaluation_seeds", ())):
        raise ValueError("Entwicklungs-Seeds dürfen nicht aus den bisherigen Abschlusstests stammen.")
    if float(manifest.get("hyperparameters", {}).get("gamma", 1.0)) != 1.0:
        raise ValueError("Als Referenz wird der ursprüngliche undiskontierte Trainingslauf benötigt.")
    settings = manifest["hyperparameters"]
    return {
        "format_version": 1, "status": "prepared", "experiment_type": "gamma_ab_pilot",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reference_run": str(plan["run_dir"]), "reference_manifest_sha256": plan["manifest_sha256"],
        "reference_checkpoint": str(plan["checkpoint"]),
        "reference_model_sha256": plan["checkpoint_sha256_before"],
        "model_file": str(plan["model"]), "factory_sha256": plan["factory_sha256"],
        "output": str(plan["output_dir"]), "gammas": ARMS,
        "episodes_per_arm": args.episodes, "workers": 2, "episodes_per_update": 2,
        "learning_rate": settings["learning_rate"], "batch_size": settings["batch_size"],
        "network_seed": settings["seed"], "train_seeds": manifest["train_seeds"],
        "development_seeds": args.development_seeds, "policy_seed": 501,
        "trace_decisions": args.trace_decisions, "max_arm_seconds": args.max_arm_seconds,
        "fresh_initialization": True, "reference_weights_loaded_for_training": False,
        "gamma_units": "one external decision, not simulation hours",
        "limitations": ["One network seed and a small episode budget: exploratory, not proof of final quality.",
                        "Start prefixes are not complete episodes and do not provide full episode costs.",
                        "Development seeds are for diagnosis, not a new untouched final test.",
                        "Both positive end rewards and timeout -1 are discounted when gamma < 1."],
    }


def state_digest(value):
    """Kanonischer Vergleich von Tensorwerten/Zufallszuständen, ohne Checkpoint-Zip-Metadaten."""
    import numpy as np
    import torch

    digest = hashlib.sha256()

    def update(item):
        if isinstance(item, dict):
            for name in sorted(item):
                digest.update(str(name).encode())
                update(item[name])
        elif isinstance(item, (list, tuple)):
            digest.update(str(len(item)).encode())
            for child in item:
                update(child)
        elif isinstance(item, torch.Tensor):
            update(item.detach().cpu().contiguous().numpy())
        elif isinstance(item, np.ndarray):
            digest.update(str((item.dtype.str, item.shape)).encode())
            digest.update(item.tobytes())
        else:
            digest.update(repr(item).encode())

    update(value)
    return digest.hexdigest()


@contextmanager
def preserved_random_state():
    from SpineML.Control.RLPolicy.Shared.TrainingCheckpoint import capture_random_state, restore_random_state

    state = capture_random_state()
    try:
        yield
    finally:
        restore_random_state(state)


def prepare_probes(model_path, evaluation, env_config, seeds):
    from SpineML.Control.RLPolicy.Shared.SpineRLEnv import SpineRLEnv
    from tools.action_diagnostics import _observation_fingerprint

    probes = []
    with preserved_random_state():
        for seed in seeds:
            environment = SpineRLEnv(model_path, evaluation, include_debug_info=False, **env_config)
            try:
                observation, _ = environment.reset(seed=seed)
                request = environment._request
                probes.append({"seed": seed, "observation": observation,
                               "candidate_types": [action["action_type"] for action in request.candidates],
                               "initial_observation_sha256": _observation_fingerprint(observation)})
            finally:
                environment.close()
    return probes


def start_probabilities(model, probes):
    import torch

    previous_mode = model.policy.training
    try:
        model.policy.eval()
        with preserved_random_state(), torch.inference_mode():
            results = []
            for probe in probes:
                count = len(probe["candidate_types"])
                logits = model.policy.logits(probe["observation"])[0, :count]
                probabilities = logits.softmax(-1).cpu().tolist()
                top = int(logits.argmax().item())
                results.append({"seed": probe["seed"],
                    "initial_observation_sha256": probe["initial_observation_sha256"],
                    "candidates": [{"action_type": name, "probability": probability}
                                   for name, probability in zip(probe["candidate_types"], probabilities)],
                    "argmax_action_type": probe["candidate_types"][top]})
            return results
    finally:
        model.policy.train(previous_mode)


def aggregate_episodes(episodes):
    complete = [episode for episode in episodes if episode["reward_reason"] == "completed"]
    total = sum(episode["global_cost"] for episode in complete)
    return {"episodes": len(episodes), "completed": len(complete),
            "limits": len(episodes) - len(complete),
            "mean_global_cost": total / len(episodes) if episodes and len(complete) == len(episodes) else None,
            "mean_completed_only_global_cost": total / len(complete) if complete else None}


def complete_sampling_evaluation(model, model_path, evaluation, config, seed, policy_seed):
    import torch
    from SpineML.Control.RLPolicy.Shared.SpineRLEnv import SpineRLEnv

    environment = SpineRLEnv(model_path, evaluation, include_debug_info=False, **config)
    previous_mode = model.policy.training
    try:
        with preserved_random_state():
            torch.cuda.manual_seed(policy_seed)
            observation, _ = environment.reset(seed=seed)
            terminated = truncated = False
            steps, reward_sum = 0, 0.0
            while not (terminated or truncated):
                actions, _ = model.predict(observation, deterministic=False)
                observation, reward, terminated, truncated, info = environment.step(int(actions.item()))
                steps += 1
                reward_sum += float(reward)
            return {"simulation_seed": seed, "policy_seed": policy_seed, "mode": "sampling",
                    "decision_count": steps, "terminated": bool(terminated), "truncated": bool(truncated),
                    "reward": reward_sum, "training_return": reward_sum,
                    "base_terminal_reward": float(info.get("base_reward", reward_sum)),
                    "voluntary_wait_count": int(info.get("voluntary_wait_count", 0)),
                    "episode_wait_penalty": float(info.get("episode_wait_penalty", 0.0)),
                    "episode_wait_penalty_units": int(info.get("episode_wait_penalty_units", info.get("voluntary_wait_count", 0))),
                    "voluntary_wait_penalty_mode": config.get("voluntary_wait_penalty_mode", "constant"),
                    "voluntary_wait_penalty_cap": int(config.get("voluntary_wait_penalty_cap", 10)),
                    "global_cost": float(info["global_cost"]),
                    "reward_reason": info["reward_reason"], "metrics": info["metrics"],
                    "truncation_reason": info.get("truncation_reason")}
    finally:
        environment.close()
        model.policy.train(previous_mode)


def run_arm(plan, arm):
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
    reference = Path(plan["reference_run"])
    if sha256(reference / "manifest.json") != plan["reference_manifest_sha256"]:
        raise ValueError("Das Referenzmanifest wurde seit der Planung verändert.")
    manifest = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    context = dict(manifest["artifact_context"])
    context["model_file"] = plan["model_file"]
    model_path, evaluation, env_config = validate_training_context(context, plan["model_file"])
    gamma = ARMS[arm]
    if plan["gammas"] != ARMS:
        raise ValueError("Unerwartete Gamma-Varianten im Versuchsplan.")
    torch.set_num_threads(1)
    random.seed(plan["network_seed"])
    np.random.seed(plan["network_seed"])
    creators = tuple(EnvironmentCreator(model_path, context, env_config,
                        tuple(plan["train_seeds"]), number) for number in range(plan["workers"]))
    shape_environment = creators[0]()
    episode_records = []

    class ObservedModel(MonteCarloModel):
        def _record_episode(self, batch):
            super()._record_episode(batch)
            info = json.loads(batch.info.episode_summary[-1])
            episode = {"collection": self.collections_completed + 1,
                       "worker_number": info["training_worker_number"], "seed": info["episode_seed"],
                       "decision_count": len(batch), "reward_reason": info["reward_reason"],
                       "global_cost": float(info["global_cost"]), "reward": float(batch.rew[-1]),
                       "action_sha256": state_digest(np.asarray(batch.act)),
                       "simulation_time": info["simulation_time"],
                       "truncation_reason": info.get("truncation_reason")}
            episode_records.append(episode)
            with (output / "episodes.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(episode, allow_nan=False) + "\n")
            print(f"{arm}: Episode {self.episodes_collected}/{plan['episodes_per_arm']}, "
                  f"Seed {episode['seed']}, {episode['reward_reason']}, Kosten {episode['global_cost']:.4f}", flush=True)

    try:
        model = ObservedModel(shape_environment.observation_space, shape_environment.action_space,
                 network_schema=shape_environment.unwrapped.encoder.network_schema,
                 environment_creators=creators, seed=plan["network_seed"], gamma=gamma,
                 learning_rate=plan["learning_rate"], batch_size=plan["batch_size"],
                 episodes_per_update=plan["episodes_per_update"], device="cuda")
    finally:
        shape_environment.close()
    probes = prepare_probes(model_path, evaluation, env_config, plan["development_seeds"])
    args = SimpleNamespace(algorithm="monte-carlo", output=output, device="cuda", gamma=gamma,
            workers=plan["workers"], episodes=plan["episodes_per_arm"],
            train_seeds=plan["train_seeds"], baseline_seeds=manifest["baseline"]["seeds"],
            evaluation_seeds=plan["development_seeds"], seed=plan["network_seed"],
            max_simulation_time=env_config["max_simulation_time"],
            learning_rate=plan["learning_rate"], batch_size=plan["batch_size"],
            episodes_per_update=plan["episodes_per_update"], checkpoint_every=1)
    runtime, training_manifest = write_manifest(args, context, manifest["baseline"], model, plan["workers"])
    training_manifest["experiment"] = {"type": "gamma_ab_pilot", "arm": arm,
        "development_only": True, "reference_weights_loaded_for_training": False}
    write_json(output / "manifest.json", training_manifest)
    save = checkpoint_callback(args, training_manifest)
    started = perf_counter()
    model.save(output / "initial_model.pt")
    initial = {"policy_sha256": state_digest(model.policy.state_dict()),
               "rng_sha256": state_digest(capture_random_state()),
               "start_probabilities": start_probabilities(model, probes)}
    write_json(output / "initial_state.json", initial)

    def after_collection(current):
        actual_gamma = current.algorithm.discounted_return_computation.gamma
        if actual_gamma != gamma:
            raise RuntimeError("REINFORCE verwendet nicht das angeforderte Gamma.")
        entry = {"collection": current.collections_completed, "gamma": gamma,
                 "episodes_collected": current.episodes_collected, "gradient_updates": current.gradient_updates,
                 "loss": current.last_loss, "elapsed_seconds": perf_counter() - started,
                 "training": aggregate_episodes(episode_records),
                 "new_training_episodes": [episode for episode in episode_records
                                           if episode["collection"] == current.collections_completed],
                 "start_probabilities": start_probabilities(current, probes)}
        with (output / "collection_history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
        save(current)
        print(f"{arm}: Lernrunde {current.collections_completed}, "
              f"Startauswahl {entry['start_probabilities'][0]['argmax_action_type']}", flush=True)

    model.learn(plan["episodes_per_arm"], checkpoint_callback=after_collection)
    model.save(output / "model.pt")
    final_sha = state_digest(model.policy.state_dict())
    development = []
    prefixes = []
    for seed in plan["development_seeds"]:
        print(f"{arm}: vollständiger stochastischer Entwicklungslauf, Seed {seed}", flush=True)
        result = complete_sampling_evaluation(model, model_path, evaluation, env_config, seed, plan["policy_seed"])
        development.append(result)
        write_json(output / "development_sampling.json", {"runs": development})
        for deterministic in (True, False):
            mode = "argmax" if deterministic else "sampling"
            environment = SpineRLEnv(model_path, evaluation, include_debug_info=False, **env_config)
            previous_mode = model.policy.training
            try:
                model.policy.eval()
                with preserved_random_state(), (output / f"prefix_{mode}_seed{seed}.jsonl").open("x", encoding="utf-8") as stream:
                    prefixes.append(trace_prefix(model, environment, seed, deterministic=deterministic,
                        trace_decisions=plan["trace_decisions"], stream=stream, policy_seed=plan["policy_seed"]))
            finally:
                environment.close()
                model.policy.train(previous_mode)
    if state_digest(model.policy.state_dict()) != final_sha:
        raise RuntimeError("Die Auswertung hat Netzgewichte verändert.")
    report = {"status": "finished", "arm": arm, "gamma": gamma, "runtime": runtime,
              "initial_state": initial, "final_policy_sha256": final_sha,
              "training": aggregate_episodes(episode_records), "training_episodes": episode_records,
              "gradient_updates": model.gradient_updates, "elapsed_seconds": perf_counter() - started,
              "final_start_probabilities": start_probabilities(model, probes),
              "development_sampling": development, "start_prefixes": prefixes,
              "limitations": plan["limitations"]}
    write_json(output / "experiment_arm_report.json", report)
    print(f"{arm}: fertig nach {report['elapsed_seconds']:.1f} Sekunden", flush=True)


def stop_owned_process(process):
    """Nur den von diesem Aufruf gestarteten, noch lebenden Prozessbaum stoppen."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"),
                        "/PID", str(process.pid), "/T", "/F"], check=False, capture_output=True)
    else:
        process.terminate()
    process.wait(timeout=30)


def validate_pair(left, right):
    if left["initial_state"]["policy_sha256"] != right["initial_state"]["policy_sha256"]:
        raise ValueError("Die Anfangsgewichte sind nicht identisch; kein gültiger A/B-Vergleich.")
    if left["initial_state"]["rng_sha256"] != right["initial_state"]["rng_sha256"]:
        raise ValueError("Die anfänglichen Zufallszustände sind nicht identisch.")
    keys = ("worker_number", "seed", "decision_count", "reward_reason", "reward", "global_cost", "action_sha256")
    def first_collection(report):
        return sorted(tuple(episode[key] for key in keys) for episode in report["training_episodes"]
                      if episode["collection"] == 1)
    first_left, first_right = first_collection(left), first_collection(right)
    if len(first_left) != 2 or len(first_right) != 2:
        raise ValueError("Die erste Sammlung muss zwei vollständig protokollierte Episoden enthalten.")
    if first_left != first_right:
        raise ValueError("Schon vor dem ersten Gewichtsupdate unterscheiden sich die Trainingsepisoden.")
    return {"identical_initial_weights": True, "identical_initial_rng": True,
            "identical_first_collection_before_learning": True}


def run_experiment(args):
    plan = experiment_plan(args)
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=False)
    source_files = [__file__, SOURCES / "SpineML/Control/RLPolicy/MonteCarlo/MonteCarloModel.py",
                    SOURCES / "SpineML/Control/RLPolicy/MonteCarlo/MonteCarloTraining.py"]
    plan["source_hashes"] = {str(Path(path).relative_to(ROOT)): sha256(Path(path)) for path in source_files}
    plan["status"] = "running"
    write_json(output / "experiment.json", plan)
    active = None
    try:
        reports = []
        for arm in ARMS:
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--output", str(output), "--worker-arm", arm]
            with (output / f"{arm}.log").open("x", encoding="utf-8") as stream:
                active = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                began = monotonic()
                print(f"Start {arm}: PID {active.pid}; Protokoll {output / (arm + '.log')}", flush=True)
                while True:
                    try:
                        code = active.wait(timeout=10)
                        break
                    except subprocess.TimeoutExpired:
                        if monotonic() - began > plan["max_arm_seconds"]:
                            stop_owned_process(active)
                            raise TimeoutError(f"Prozesslaufzeit für {arm} überschritten; kein vollständiges Ergebnis.")
                if code:
                    raise RuntimeError(f"{arm} endete mit Code {code}; siehe eigenes Protokoll.")
            reports.append(json.loads((output / arm / "experiment_arm_report.json").read_text(encoding="utf-8")))
            print(f"{arm} abgeschlossen.", flush=True)
        checks = validate_pair(*reports)
        if sha256(Path(plan["reference_checkpoint"])) != plan["reference_model_sha256"]:
            raise RuntimeError("Das ursprüngliche Referenzmodell wurde verändert.")
        summary = {"status": "finished", "fairness_checks": checks,
                   "arms": {report["arm"]: {key: report[key] for key in (
                       "gamma", "training", "gradient_updates", "elapsed_seconds", "final_start_probabilities",
                       "development_sampling", "start_prefixes")} for report in reports},
                   "limitations": plan["limitations"]}
        write_json(output / "comparison.json", summary)
        plan["status"] = "finished"
    except BaseException as error:
        if active is not None:
            stop_owned_process(active)
        plan["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, TimeoutError)) else "failed"
        plan["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        plan["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "experiment.json", plan)


def main(argv=None):
    arguments = parser().parse_args(argv)
    if arguments.worker_arm:
        plan = json.loads((arguments.output.resolve() / "experiment.json").read_text(encoding="utf-8"))
        run_arm(plan, arguments.worker_arm)
    else:
        run_experiment(arguments)


if __name__ == "__main__":
    main()
