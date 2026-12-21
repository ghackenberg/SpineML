"""Kontrollierter frischer A/B-Versuch mit und ohne vergangenheitsbasierte Return-Baseline."""

from __future__ import annotations

import argparse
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


ARMS = {"no_baseline": "none", "past_episode_mean": "past-episode-mean"}
GAMMA = 1.0


def parser():
    result = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    result.add_argument("--reference-run", type=Path, default=ROOT / "trained_models/monte-carlo/mc_201")
    result.add_argument("--model", type=Path, default=SOURCES / "examples/normal/example-5.py")
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--episodes", type=int, default=12,
                        help="Vollständige Trainingsepisoden je Variante; gerade und größer als 4 (Standard: 12).")
    result.add_argument("--development-seeds", type=int, nargs="+", default=[41, 42])
    result.add_argument("--trace-decisions", type=int, default=200,
                        help="Länge abschließender Startdiagnosen, kein Trainingslimit.")
    result.add_argument("--max-arm-seconds", type=int, default=1800,
                        help="Betriebliche Laufzeitüberwachung je Prozess; Abbruch ergibt kein Testergebnis.")
    result.add_argument("--worker-arm", choices=tuple(ARMS), help=argparse.SUPPRESS)
    return result


def experiment_plan(args):
    """Nur lesende Vorabprüfung; keine Runtime-Imports, Verzeichnisse oder Prozesse."""
    if (isinstance(args.episodes, bool) or not isinstance(args.episodes, int)
            or args.episodes <= 4 or args.episodes % 2):
        raise ValueError("Für zwei Worker muss die Episodenzahl gerade und größer als 4 sein.")
    if (isinstance(args.max_arm_seconds, bool) or not isinstance(args.max_arm_seconds, int)
            or args.max_arm_seconds < 60):
        raise ValueError("Die Prozessüberwachung muss mindestens 60 Sekunden erlauben.")
    plan = shared.experiment_plan(args)
    for key, expected in (("learning_rate", 0.0001), ("batch_size", 64), ("network_seed", 201)):
        if isinstance(plan[key], bool) or plan[key] != expected:
            raise ValueError(f"Der kontrollierte Baseline-Versuch benötigt {key}={expected}.")
    plan.pop("gammas")
    plan.pop("gamma_units")
    plan.update({
        "experiment_type": "past_episode_mean_baseline_ab", "baseline_modes": ARMS.copy(),
        "gamma": GAMMA, "arm_execution": "sequential_subprocesses",
        "baseline_definition": {
            "unit": "one equally weighted complete training episode",
            "return": "undiscounted terminal episode reward, including timeout -1",
            "initial_value": 0.0,
            "update_boundary": "after every Adam update of the current collection has finished",
            "data_scope": "completed training collections from this arm only",
            "excluded_data": ["current collection", "development evaluation", "reference run"],
            "return_standardization": False,
        },
        "limitations": [
            "One network seed and a small episode budget: exploratory, not proof of final quality.",
            "After the shared first collection, changed policies may produce different trajectories.",
            "Start prefixes are not complete episodes and do not provide full episode costs.",
            "Development seeds are for diagnosis, not a new untouched final test.",
            "A past-episode baseline can lag behind a changing policy; no variance reduction is guaranteed.",
        ],
    })
    return plan


def terminal_learning_signal(episodes, baseline_used):
    """Exakte Übergangsstatistik für Gamma 1 und ausschließlich terminale Rewards."""
    if not math.isfinite(baseline_used):
        raise ValueError("Die verwendete Baseline muss endlich sein.")
    if not episodes:
        return None
    transitions = sum(episode["decision_count"] for episode in episodes)
    if any(episode["decision_count"] <= 0 or not math.isfinite(episode["reward"]) for episode in episodes):
        raise ValueError("Lernstatistiken benötigen nichtleere Episoden mit endlichen Rewards.")
    rewards = [episode["reward"] for episode in episodes]
    raw_mean = math.fsum(episode["reward"] * episode["decision_count"] for episode in episodes) / transitions
    raw_std = math.sqrt(math.fsum(episode["decision_count"] * (episode["reward"] - raw_mean) ** 2
                                 for episode in episodes) / transitions)
    return {
        "transitions": transitions, "baseline_used": baseline_used,
        "raw_return_mean": raw_mean, "raw_return_min": min(rewards), "raw_return_max": max(rewards),
        "raw_return_std": raw_std,
        "advantage_mean": raw_mean - baseline_used,
        "advantage_min": min(rewards) - baseline_used, "advantage_max": max(rewards) - baseline_used,
        "advantage_std": raw_std,
        "positive": sum(episode["decision_count"] for episode in episodes if episode["reward"] > baseline_used),
        "negative": sum(episode["decision_count"] for episode in episodes if episode["reward"] < baseline_used),
        "zero": sum(episode["decision_count"] for episode in episodes if episode["reward"] == baseline_used),
    }


def collection_signal(model, episodes, baseline_before):
    """Beobachtete Algorithmusdaten für B; A bleibt beim unveränderten REINFORCE."""
    value = baseline_before["value"] if model.baseline_mode == "past-episode-mean" else 0.0
    expected = terminal_learning_signal(episodes, value)
    if expected is None:
        return None
    if model.baseline_mode == "none":
        return {**expected, "source": "terminal_rewards_gamma_one"}
    actual = dict(model.last_learning_signal)
    if actual.get("transitions") != expected["transitions"]:
        raise RuntimeError("Die Lernsignalstatistik enthält nicht alle gesammelten Übergänge.")
    for name in ("baseline_used", "raw_return_mean", "raw_return_min", "raw_return_max", "raw_return_std",
                 "advantage_mean", "advantage_min", "advantage_max", "advantage_std"):
        value = actual.get(name)
        if value is None or not math.isclose(value, expected[name], rel_tol=1e-5, abs_tol=1e-7):
            raise RuntimeError(f"Algorithmus und protokolliertes Lernsignal widersprechen sich: {name}.")
    return {**actual, "source": "algorithm_preprocess"}


def last_minibatch_gradient_norm(model):
    """Nur lesende globale L2-Norm verbliebener Gradienten, kein Mittel aller Minibatches."""
    squared_norms = [float(parameter.grad.detach().double().square().sum().item())
                     for parameter in model.policy.parameters() if parameter.grad is not None]
    if not squared_norms:
        return None
    norm = math.sqrt(math.fsum(squared_norms))
    if not math.isfinite(norm):
        raise RuntimeError("Die beobachtete letzte Minibatch-Gradientennorm ist nicht endlich.")
    return norm


def validate_baseline_commit(mode, before, after, episodes):
    expected_count = before["episode_count"]
    expected_sum = before["return_sum"]
    if mode == "past-episode-mean":
        expected_count += len(episodes)
        expected_sum += math.fsum(episode["reward"] for episode in episodes)
    expected_value = expected_sum / expected_count if expected_count else 0.0
    if (after["episode_count"] != expected_count
            or not math.isclose(after["return_sum"], expected_sum, rel_tol=1e-12, abs_tol=1e-12)
            or not math.isclose(after["value"], expected_value, rel_tol=1e-12, abs_tol=1e-12)):
        raise RuntimeError("Die Baseline muss vollständige Episoden genau einmal und gleichgewichtet übernehmen.")


def validate_pair(left, right):
    checks = shared.validate_pair(left, right)
    for report in (left, right):
        if report["initial_state"]["baseline_state"] != {"episode_count": 0, "return_sum": 0.0, "value": 0.0}:
            raise ValueError("Beide Arme benötigen einen leeren, frischen Baselinezustand.")
    def probe_fingerprints(report):
        probes = report["initial_state"]["start_probabilities"]
        fingerprints = {probe["seed"]: probe["initial_observation_sha256"] for probe in probes}
        if not probes or len(fingerprints) != len(probes):
            raise ValueError("Die gecachten Startbeobachtungen benötigen eindeutige Entwicklungs-Seeds.")
        return fingerprints
    if probe_fingerprints(left) != probe_fingerprints(right):
        raise ValueError("Die gecachten Startbeobachtungen unterscheiden sich zwischen den Armen.")
    def first_update(report):
        entries = [entry for entry in report["collections"] if entry["collection"] == 1]
        if len(entries) != 1:
            raise ValueError("Der erste vollständige Gewichtsupdate muss genau einmal protokolliert sein.")
        return entries[0]["policy_sha256"]
    if first_update(left) != first_update(right):
        raise ValueError("Bei initialer Baseline 0 müssen auch die ersten Gewichtsupdates identisch sein.")
    return {**checks, "identical_empty_initial_baselines": True, "identical_cached_start_observations": True,
            "identical_first_update_weights": True}


def verify_inputs(plan):
    """Referenz und verwendeten Quelltext vor, zwischen und nach den Armen prüfen."""
    checks = ((Path(plan["reference_run"]) / "manifest.json", plan["reference_manifest_sha256"]),
              (Path(plan["reference_checkpoint"]), plan["reference_model_sha256"]),
              (Path(plan["model_file"]), plan["factory_sha256"]))
    for path, expected in checks:
        if shared.sha256(path) != expected:
            raise ValueError(f"Eine unveränderliche Versuchsgrundlage wurde verändert: {path}")
    for name, expected in plan.get("source_hashes", {}).items():
        if shared.sha256(ROOT / name) != expected:
            raise ValueError(f"Der Versuchsquelltext wurde während des Versuchs verändert: {name}")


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

    if plan["baseline_modes"] != ARMS or plan["gamma"] != GAMMA:
        raise ValueError("Unerwartete Baseline-Varianten oder Gamma im Versuchsplan.")
    verify_inputs(plan)
    output = Path(plan["output"]) / arm
    output.mkdir(exist_ok=False)
    manifest = json.loads((Path(plan["reference_run"]) / "manifest.json").read_text(encoding="utf-8"))
    context = dict(manifest["artifact_context"])
    context["model_file"] = plan["model_file"]
    model_path, evaluation, env_config = validate_training_context(context, plan["model_file"])
    mode = ARMS[arm]
    torch.set_num_threads(1)
    random.seed(plan["network_seed"])
    np.random.seed(plan["network_seed"])
    creators = tuple(EnvironmentCreator(model_path, context, env_config, tuple(plan["train_seeds"]), number)
                     for number in range(plan["workers"]))
    shape_environment = creators[0]()
    episode_records, collection_records = [], []

    class ObservedModel(MonteCarloModel):
        def _record_episode(self, batch):
            super()._record_episode(batch)
            if np.any(np.asarray(batch.rew[:-1]) != 0):
                raise RuntimeError("Die terminale Return-Diagnose setzt sonstige Rewards gleich 0 voraus.")
            info = json.loads(batch.info.episode_summary[-1])
            episode = {"collection": self.collections_completed + 1,
                       "worker_number": info["training_worker_number"], "seed": info["episode_seed"],
                       "decision_count": len(batch), "reward_reason": info["reward_reason"],
                       "global_cost": float(info["global_cost"]), "reward": float(batch.rew[-1]),
                       "action_sha256": shared.state_digest(np.asarray(batch.act)),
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
                 environment_creators=creators, seed=plan["network_seed"], gamma=GAMMA,
                 baseline_mode=mode, learning_rate=plan["learning_rate"], batch_size=plan["batch_size"],
                 episodes_per_update=plan["episodes_per_update"], device="cuda")
    finally:
        shape_environment.close()
    probes = shared.prepare_probes(model_path, evaluation, env_config, plan["development_seeds"])
    args = SimpleNamespace(algorithm="monte-carlo", output=output, device="cuda", gamma=GAMMA,
            workers=plan["workers"], episodes=plan["episodes_per_arm"],
            train_seeds=plan["train_seeds"], baseline_seeds=manifest["baseline"]["seeds"],
            evaluation_seeds=plan["development_seeds"], seed=plan["network_seed"],
            max_simulation_time=env_config["max_simulation_time"], baseline_mode=mode,
            learning_rate=plan["learning_rate"], batch_size=plan["batch_size"],
            episodes_per_update=plan["episodes_per_update"], checkpoint_every=1)
    runtime, training_manifest = write_manifest(args, context, manifest["baseline"], model, plan["workers"])
    training_manifest["hyperparameters"]["baseline_mode"] = mode
    training_manifest["training_settings"]["baseline_mode"] = mode
    training_manifest["experiment"] = {"type": plan["experiment_type"], "arm": arm,
        "development_only": True, "reference_weights_loaded_for_training": False,
        "baseline_definition": plan["baseline_definition"]}
    shared.write_json(output / "manifest.json", training_manifest)
    save = checkpoint_callback(args, training_manifest)
    started = perf_counter()
    model.save(output / "initial_model.pt")
    initial = {"policy_sha256": shared.state_digest(model.policy.state_dict()),
               "rng_sha256": shared.state_digest(capture_random_state()),
               "baseline_state": dict(model.baseline_state),
               "start_probabilities": shared.start_probabilities(model, probes)}
    shared.write_json(output / "initial_state.json", initial)
    baseline_before = dict(model.baseline_state)

    def after_collection(current):
        nonlocal baseline_before
        if current.algorithm.discounted_return_computation.gamma != GAMMA or current.baseline_mode != mode:
            raise RuntimeError("REINFORCE verwendet nicht die angeforderten Versuchseinstellungen.")
        new_episodes = [episode for episode in episode_records
                        if episode["collection"] == current.collections_completed]
        signal = collection_signal(current, new_episodes, baseline_before)
        state_after = dict(current.baseline_state)
        validate_baseline_commit(mode, baseline_before, state_after, new_episodes)
        entry = {"collection": current.collections_completed, "gamma": GAMMA, "baseline_mode": mode,
                 "episodes_collected": current.episodes_collected, "gradient_updates": current.gradient_updates,
                 "loss": current.last_loss, "elapsed_seconds": perf_counter() - started,
                 "training": shared.aggregate_episodes(episode_records), "new_training_episodes": new_episodes,
                 "baseline_before_collection": baseline_before, "baseline_after_update": state_after,
                 "policy_sha256": shared.state_digest(current.policy.state_dict()),
                 "last_minibatch_gradient_norm": last_minibatch_gradient_norm(current),
                 "learning_signal": signal, "start_probabilities": shared.start_probabilities(current, probes)}
        collection_records.append(entry)
        with (output / "collection_history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
        baseline_before = state_after
        save(current)
        print(f"{arm}: Lernrunde {current.collections_completed}, Baseline {state_after['value']:.6f}, "
              f"Startauswahl {entry['start_probabilities'][0]['argmax_action_type']}", flush=True)

    model.learn(plan["episodes_per_arm"], checkpoint_callback=after_collection)
    model.save(output / "model.pt")
    final_sha = shared.state_digest(model.policy.state_dict())
    development, prefixes = [], []
    for seed in plan["development_seeds"]:
        print(f"{arm}: vollständiger stochastischer Entwicklungslauf, Seed {seed}", flush=True)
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
        raise RuntimeError("Die Auswertung hat Netzgewichte verändert.")
    if dict(model.baseline_state) != baseline_before:
        raise RuntimeError("Die Auswertung hat den Trainings-Baselinezustand verändert.")
    verify_inputs(plan)
    report = {"status": "finished", "arm": arm, "gamma": GAMMA, "baseline_mode": mode,
              "runtime": runtime, "initial_state": initial, "final_policy_sha256": final_sha,
              "baseline_state": dict(model.baseline_state), "collections": collection_records,
              "training": shared.aggregate_episodes(episode_records), "training_episodes": episode_records,
              "gradient_updates": model.gradient_updates, "elapsed_seconds": perf_counter() - started,
              "final_start_probabilities": shared.start_probabilities(model, probes),
              "development_sampling": development, "start_prefixes": prefixes,
              "limitations": plan["limitations"]}
    shared.write_json(output / "experiment_arm_report.json", report)
    print(f"{arm}: fertig nach {report['elapsed_seconds']:.1f} Sekunden", flush=True)


def run_experiment(args):
    plan = experiment_plan(args)
    output = Path(plan["output"])
    source_files = [Path(__file__), Path(shared.__file__),
                    SOURCES / "SpineML/Control/RLPolicy/MonteCarlo/MonteCarloModel.py",
                    SOURCES / "SpineML/Control/RLPolicy/MonteCarlo/MonteCarloTraining.py"]
    plan["source_hashes"] = {str(path.relative_to(ROOT)): shared.sha256(path) for path in source_files}
    output.mkdir(parents=True, exist_ok=False)
    plan["status"] = "running"
    shared.write_json(output / "experiment.json", plan)
    active = None
    try:
        reports = []
        for arm in ARMS:
            verify_inputs(plan)
            command = [sys.executable, "-u", str(Path(__file__).resolve()),
                       "--output", str(output), "--worker-arm", arm]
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
                            shared.stop_owned_process(active)
                            raise TimeoutError(f"Prozesslaufzeit für {arm} überschritten; kein vollständiges Ergebnis.")
                if code:
                    raise RuntimeError(f"{arm} endete mit Code {code}; siehe eigenes Protokoll.")
            reports.append(json.loads((output / arm / "experiment_arm_report.json").read_text(encoding="utf-8")))
            print(f"{arm} abgeschlossen.", flush=True)
        checks = validate_pair(*reports)
        verify_inputs(plan)
        summary = {"status": "finished", "fairness_checks": checks,
                   "arms": {report["arm"]: {key: report[key] for key in (
                       "gamma", "baseline_mode", "baseline_state", "collections", "training", "gradient_updates",
                       "elapsed_seconds", "final_start_probabilities", "development_sampling", "start_prefixes")}
                       for report in reports}, "limitations": plan["limitations"]}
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
        plan = json.loads((arguments.output.resolve() / "experiment.json").read_text(encoding="utf-8"))
        run_arm(plan, arguments.worker_arm)
    else:
        run_experiment(arguments)


if __name__ == "__main__":
    main()
