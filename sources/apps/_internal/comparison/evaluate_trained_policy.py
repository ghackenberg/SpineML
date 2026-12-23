"""Vergleicht eine Monte-Carlo-Policy auf unbenutzten Test-Seeds."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys
from time import perf_counter

SOURCES_DIRECTORY = Path(__file__).resolve().parents[3]
if sys.path[:1] != [str(SOURCES_DIRECTORY)]:
    sys.path.insert(0, str(SOURCES_DIRECTORY))

from SpineML.GlobalEvaluation.TotalCost import aggregate, total_cost

RL_POLICY = "RL (Tianshou REINFORCE)"
BASELINES = ("Random", "Heuristic (default)")
METRIC_NAMES = ("makespan", "total_tardiness", "total_transport_time", "tool_change_time",
                "rework_rate", "scrap_rate", "downgrade_rate")


def validate_seeds(values, name: str = "Test") -> list[int]:
    """Validate a seed group without loading Torch, a checkpoint or a simulation."""
    if not isinstance(values, list) or not values:
        raise ValueError(f"{name}-Seeds: mindestens ein Seed ist erforderlich.")
    for seed in values:
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
            raise ValueError(f"{name}-Seeds müssen ganze Zahlen zwischen 0 und 2**64-1 sein.")
    if len(set(values)) != len(values):
        raise ValueError(f"{name}-Seeds dürfen keine Duplikate enthalten.")
    return list(values)


def nonnegative_int(value: str) -> int:
    number = int(value)
    if not 0 <= number < 2**64:
        raise argparse.ArgumentTypeError("Seeds müssen zwischen 0 und 2**64-1 sein.")
    return number


def build_evaluation_cases(seeds: list[int], policy_seeds: list[int] | None = None,
                           *, comparison_names=BASELINES) -> list[dict]:
    """Expand NN pairs only; baseline policy streams retain their simulation seed."""
    seeds = validate_seeds(seeds)
    if policy_seeds is not None:
        policy_seeds = validate_seeds(policy_seeds, "Policy")
    cases = []
    for seed in seeds:
        draws = policy_seeds
        if draws is None:
            draws = [seed]
        for policy_seed in draws:
            cases.append({"policy": RL_POLICY, "seed": seed, "policy_seed": policy_seed})
    for name in comparison_names:
        for seed in seeds:
            cases.append({"policy": name, "seed": seed, "policy_seed": seed})
    return cases


def initial_policy_rng_states(policy_seed: int, *, numpy, torch, device):
    """Local generators do not consume the simulation's ambient random streams."""
    return (
        random.Random(policy_seed).getstate(),
        numpy.random.RandomState(numpy.random.SeedSequence(policy_seed).generate_state(4)).get_state(),
        torch.Generator(device=device).manual_seed(policy_seed).get_state(),
    )


def summarize_results(results: list[dict], cases: list[dict], *, execution_ok: bool = True) -> list[dict]:
    """Never publish a mean from only the available subset of a requested matrix."""
    names = []
    seen_names = set()
    for item in cases + results:
        name = item["policy"]
        if name not in seen_names:
            names.append(name)
            seen_names.add(name)
    summary = []

    def key(item):
        # Also recognize records from the legacy, simulation-seed-coupled format.
        return item["policy"], item["seed"], item.get("policy_seed", item["seed"])

    for name in names:
        expected = set()
        for item in cases:
            if item["policy"] == name:
                expected.add(key(item))
        runs = []
        for item in results:
            if item["policy"] == name:
                runs.append(item)
        complete = []
        for item in runs:
            if (item.get("terminated") is True and item.get("truncated") is False
                    and item.get("metrics", {}).get("unfinished_jobs") == 0):
                complete.append(item)
        actual = set()
        for item in runs:
            actual.add(key(item))
        all_complete = (execution_ok and bool(expected) and actual == expected
                        and len(runs) == len(expected) and len(complete) == len(runs))
        if all_complete:
            for item in complete:
                cost = item.get("global_cost")
                if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost):
                    all_complete = False
                    break
        mean_global_cost = None
        mean_metrics = None
        if all_complete:
            from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics

            metrics = []
            costs = []
            for item in complete:
                metrics.append(GlobalSimulationMetrics(**item["metrics"]))
            for item in complete:
                costs.append(item["global_cost"])
            mean_global_cost = mean(costs)
            mean_metrics = {}
            for metric_name in METRIC_NAMES:
                values = []
                for metric in metrics:
                    values.append(getattr(metric, metric_name))
                mean_metrics[metric_name] = mean(values)
        matrix_ok = (execution_ok and bool(expected) and actual == expected and len(runs) == len(expected))
        if matrix_ok:
            for run in runs:
                if bool(run.get("terminated")) == bool(run.get("truncated")):
                    matrix_ok = False
                    break
        aggregate_runs = []
        if matrix_ok:
            aggregate_runs = runs
        row = dict(aggregate(aggregate_runs))
        truncated_count = 0
        for item in runs:
            if item.get("truncated") is True:
                truncated_count += 1
        row.update({
            "policy": name, "runs": len(runs), "completed_runs": len(complete),
            "truncated_runs": truncated_count,
            "expected_runs": len(expected), "missing_runs": len(expected - actual),
            "cost_statistics_valid": all_complete,
            "mean_global_cost": mean_global_cost, "mean_metrics": mean_metrics,
        })
        summary.append(row)
    return summary


def parse_arguments(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Trainingsordner mit manifest.json und gespeichertem Checkpoint.")
    parser.add_argument("--checkpoint", help="Optionaler Checkpoint-Dateiname im Trainingsordner; Standard: checkpoint_file aus dem Manifest, sonst model.pt.")
    parser.add_argument("--model", type=Path, help="Identische Modelldatei an einem anderen Speicherort.")
    parser.add_argument("--seeds", type=nonnegative_int, nargs="+", help="Standard: reservierte Test-Seeds aus manifest.json.")
    parser.add_argument("--output", type=Path, help="Standard: evaluation.json im Trainingsordner.")
    parser.add_argument("--optimized-weights", type=Path, help="Optional: JSON mit HeuristicWeights oder optimization_result.best_weights.")
    parser.add_argument("--skip-comparisons", action="store_true", help="Nur das RL-Modell ausführen, ohne Zufall und Standardheuristik.")
    parser.add_argument("--stochastic", "--explore", dest="explore", action="store_true", help="Aktionen zufällig aus den gelernten Auswahlwahrscheinlichkeiten ziehen; sonst jeweils die wahrscheinlichste gültige Aktion wählen.")
    parser.add_argument("--policy-seeds", type=nonnegative_int, nargs="+", help="Nur mit --stochastic: jeden Test-Seed mit jedem unabhängigen Policy-RNG-Seed ausführen; Baselines weiter nur einmal pro Test-Seed.")
    parser.add_argument("--hierarchical", action="store_true",
                        help="Zuerst Warten oder Arbeiten nach Gesamtwahrscheinlichkeit wählen.")
    parser.add_argument("--wait-threshold", type=float,
                        help="Bei produktiven Alternativen nur oberhalb dieser Wahrscheinlichkeit warten (0 bis 1).")
    parser.add_argument("--mask-wait", action="store_true",
                        help="Warten nur zulassen, wenn keine produktive Aktion gültig ist.")
    args = parser.parse_args(argv)
    if args.mask_wait and (args.hierarchical or args.wait_threshold is not None):
        parser.error("--mask-wait ist nicht mit der Gruppenauswahl kombinierbar.")
    if args.wait_threshold is not None:
        if not 0 <= args.wait_threshold <= 1:
            parser.error("--wait-threshold muss zwischen 0 und 1 liegen.")
        args.hierarchical = True
    if args.hierarchical and args.explore:
        parser.error("--hierarchical und --stochastic schließen sich aus.")
    if args.policy_seeds is not None and not args.explore:
        parser.error("--policy-seeds ist nur mit --stochastic/--explore zulässig.")
    try:
        if args.seeds is not None:
            validate_seeds(args.seeds)
        if args.policy_seeds is not None:
            validate_seeds(args.policy_seeds, "Policy")
    except ValueError as error:
        parser.error(str(error))
    return parser, args


def main(argv: list[str] | None = None) -> None:
    parser, args = parse_arguments(argv)
    directory = args.run_dir.resolve()
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        parser.error(f"Trainingskonfiguration nicht lesbar: {error}")
    if not isinstance(manifest, dict):
        parser.error("Das Manifest muss einen RL-Trainingslauf beschreiben.")
    try:
        from SpineML.Control.RLPolicy.Shared.TrainedPolicy import training_algorithm_classes, training_checkpoint_path

        manifest_checkpoint = training_checkpoint_path(directory, manifest)
        checkpoint = training_checkpoint_path(directory, manifest, checkpoint_file=args.checkpoint)
        algorithm_class, policy_class = training_algorithm_classes(manifest)
    except (ImportError, ValueError) as error:
        extra = "rl-training"
        parser.error(f'{error}\nPakete installieren: python -m pip install -e ".[{extra}]"')
    seeds = args.seeds
    if not seeds:
        seeds = manifest.get("evaluation_seeds", [])
    try:
        seeds = validate_seeds(seeds)
    except ValueError as error:
        parser.error(str(error))
    training_seeds = (set(manifest["train_seeds"]) | set(manifest["baseline"]["seeds"])
                      | set(manifest.get("validation_seeds") or []))
    if set(seeds) & training_seeds:
        parser.error("Für diesen Vergleich sind nur Seeds außerhalb von Training, Baseline und gespeicherten Prüfläufen zulässig.")
    if not checkpoint.is_file():
        parser.error(f"Modell-Checkpoint fehlt: {checkpoint}")
    try:
        import numpy as np
        import torch
        from SpineML.Control.RLPolicy.Shared.SpineRLEnv import SpineRLEnv
        from SpineML.Control.RLPolicy.Shared.TrainingSetup import validate_training_context
        from SpineML.Control.RandomPolicy.RandomPolicy import RandomPolicy
        from SpineML.Control.HeuristicPolicy.HeuristicPolicyFactory import HeuristicPolicyFactory
        from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
        from SpineML.SimulationExecution.FactoryLoader import load_layout_and_scenario
        from SpineML.SimulationExecution.SimulationRunner import SimulationRunner
    except ImportError as error:
        extra = "rl-training"
        parser.error(f'Trainingspakete fehlen. Installieren: python -m pip install -e ".[{extra}]"\n{error}')
    if not torch.cuda.is_available():
        parser.error("NN-Vorhersagen benötigen eine CUDA-GPU und CUDA-PyTorch. Kein CPU-Fallback.")
    device = torch.device("cuda")
    try:
        probe = torch.ones(1, device=device)
        torch.cuda.synchronize(device)
        del probe
    except RuntimeError as error:
        parser.error(f"Die CUDA-GPU ist für NN-Vorhersagen nicht verfügbar. Die Auswertung wurde nicht gestartet.\n{error}")
    gpu_index = torch.cuda.current_device()
    algorithm = manifest["algorithm"]
    policy_name = RL_POLICY
    torch.set_num_threads(1)
    context = manifest["artifact_context"]
    model_path, evaluation, env_config = validate_training_context(context, args.model)
    optimized_weights = None
    optimized_source = None
    if args.optimized_weights:
        try:
            raw_weights = args.optimized_weights.read_bytes()
            values = json.loads(raw_weights)
            if "optimization_result" in values:
                values = values["optimization_result"]["best_weights"]
            elif "best_weights" in values:
                values = values["best_weights"]
            optimized_weights = HeuristicWeights(**values)
            optimized_source = {"file": str(args.optimized_weights.resolve()),
                                "sha256": hashlib.sha256(raw_weights).hexdigest(),
                                "weights": asdict(optimized_weights)}
        except (OSError, ValueError, TypeError, KeyError) as error:
            parser.error(f"Optimierter Gewichtssatz nicht lesbar: {error}")
    if args.output:
        output = args.output
    elif args.hierarchical:
        output = directory / "evaluation_hierarchical.json"
    else:
        output = directory / "evaluation.json"
    output = output.resolve()
    if args.wait_threshold is not None and not args.output:
        output = directory / f"evaluation_wait_{args.wait_threshold}.json"
    if args.mask_wait and not args.output:
        if args.explore:
            output = directory / "evaluation_masked_sampling.json"
        else:
            output = directory / "evaluation_masked.json"
    protected_files = {(directory / "manifest.json").resolve(), checkpoint.resolve(), manifest_checkpoint.resolve()}
    if output in protected_files or output.suffix.lower() in (".zip", ".pt"):
        parser.error("Ein Auswertungsbericht darf weder Manifest noch Modell-Checkpoint ersetzen.")
    output.parent.mkdir(parents=True, exist_ok=True)
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[gpu_index]):
            network = algorithm_class.load(
                checkpoint, device=device, seed=None,
            )
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    if not isinstance(network.policy, policy_class):
        parser.error("Der Checkpoint enthält nicht die im Manifest angegebene Netzklasse.")
    network.policy.set_training_mode(False)
    # Auswertungen benötigen nur Zahlenbeobachtungen und Abschlusskennzahlen;
    # rohe Debug-Snapshots zusätzlich zu kopieren ist hier unnötig.
    environment = SpineRLEnv(model_path, evaluation, include_debug_info=False, **env_config)
    if network.observation_space != environment.observation_space or network.action_space != environment.action_space:
        environment.close()
        parser.error("Beobachtungs- oder Aktionsraum passt nicht zur gespeicherten Konfiguration.")
    if network.network_schema != environment.encoder.network_schema:
        environment.close()
        parser.error("Die gespeicherte Feldzuordnung passt nicht zum aktuellen Encoder.")
    results = []
    started_at = perf_counter()
    if args.skip_comparisons:
        comparison_names = []
    else:
        comparison_names = list(BASELINES)
    if not args.skip_comparisons and optimized_weights is not None:
        comparison_names.append("Heuristic (optimized)")
    cases = build_evaluation_cases(seeds, args.policy_seeds, comparison_names=comparison_names)
    if args.policy_seeds is not None:
        policy_seed_mode = "independent_matrix"
        run_mode = "stochastic_policy_seed_matrix"
    else:
        policy_seed_mode = "simulation_seed"
        if args.explore:
            run_mode = "stochastic"
        elif args.hierarchical:
            run_mode = "hierarchical"
        else:
            run_mode = "deterministic"
    mode = {"deterministic": not args.explore, "policy_seeds": args.policy_seeds,
            "policy_seed_mode": policy_seed_mode,
            "run_mode": run_mode,
            "voluntary_wait_penalty": float(env_config.get("voluntary_wait_penalty", 0.0)),
            "voluntary_wait_penalty_mode": env_config.get("voluntary_wait_penalty_mode", "constant"),
            "voluntary_wait_penalty_cap": int(env_config.get("voluntary_wait_penalty_cap", 10)),
            "reward_semantics": "RL reward/training_return includes optional voluntary-wait deductions; base_terminal_reward does not.",
            "global_cost_semantics": "Common production cost; unchanged by the optional training penalty."}

    if env_config.get("training_wait_weight") is not None:
        mode["training_wait_weight"] = env_config["training_wait_weight"]
        mode["reward_semantics"] = "1/(1+training_cost); total_cost always uses wait weight 1."

    if env_config.get("voluntary_wait_penalty_mode") == "logarithmic":
        mode["reward_semantics"] = "1/(1+training_cost) minus cumulative logarithmic step penalties. Evaluation total_cost includes wait fraction."

    if args.wait_threshold is not None:
        mode["wait_threshold"] = args.wait_threshold

    if args.mask_wait:
        mode["mask_wait"] = True
        mode["run_mode"] = "masked_" + mode["run_mode"]

    def save_progress(status: str = "in_progress", error: BaseException | None = None) -> None:
        # Bei einem späteren Fehler bleiben schon abgeschlossene Läufe als Teilbericht erhalten.
        partial = {"status": status, "algorithm": algorithm, "checkpoint": str(checkpoint),
                   "test_seeds": seeds, "artifact_context": context,
                   **mode, "optimized_weights_source": optimized_source, "runs": results,
                   "summary": summarize_results(results, cases, execution_ok=False),
                   "elapsed_seconds": perf_counter() - started_at}
        if error is not None:
            partial["error"] = {"type": type(error).__name__, "message": str(error)}
        output.write_text(json.dumps(partial, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    save_progress()
    try:
        for case in cases:
            if case["policy"] != policy_name:
                continue
            seed, policy_seed = case["seed"], case["policy_seed"]
            label = f"{policy_name}, Seed {seed}"
            if args.policy_seeds is not None:
                label += f", Policy-Seed {policy_seed}"
            # Nur die Aktionsauswahl erhält diesen Strom; reset behält den Fabrik-Seed.
            policy_python_rng, policy_numpy_rng, policy_cuda_rng = initial_policy_rng_states(
                policy_seed, numpy=np, torch=torch, device=device,
            )
            run_started_at = perf_counter()
            observation, info = environment.reset(seed=seed)
            terminated = False
            truncated = False
            reward_total = 0.0
            longest_wait = 0
            recurrent_state = None
            while not terminated and not truncated:
                python_rng = random.getstate()
                numpy_rng = np.random.get_state()
                try:
                    random.setstate(policy_python_rng)
                    np.random.set_state(policy_numpy_rng)
                    with torch.random.fork_rng(devices=[gpu_index]):
                        torch.cuda.set_rng_state(policy_cuda_rng, gpu_index)
                        options = {}
                        if args.mask_wait:
                            options["mask_wait_candidates"] = environment.unwrapped._request.candidates
                        if args.hierarchical:
                            options["hierarchical_candidates"] = environment.unwrapped._request.candidates
                        if args.wait_threshold is not None:
                            options["wait_threshold"] = args.wait_threshold
                        action, recurrent_state = network.predict(
                            observation, state=recurrent_state, deterministic=not args.explore,
                            **options,
                        )
                        policy_cuda_rng = torch.cuda.get_rng_state(gpu_index)
                    policy_python_rng = random.getstate()
                    policy_numpy_rng = np.random.get_state()
                finally:
                    random.setstate(python_rng)
                    np.random.set_state(numpy_rng)
                observation, reward, terminated, truncated, info = environment.step(int(np.asarray(action).item()))
                reward_total += float(reward)
                longest_wait = max(longest_wait, int(info.get("voluntary_wait_streak", 0)))
                decisions = info.get("decision_count", 0)
                if decisions and decisions % 250 == 0 and not (terminated or truncated):
                    print(
                        f"{label}: {decisions} Entscheidungen, "
                        f"Simulationszeit={info['simulation_time']:.2f} h, "
                        f"Laufzeit={perf_counter() - run_started_at:.1f} s",
                        flush=True,
                    )
            results.append({
                "training_cost": info.get("training_cost"),
                "total_cost": info.get("total_cost"), "cost_complete": bool(terminated),
                **case, "terminated": bool(terminated),
                "truncated": bool(truncated), "reward": reward_total, "training_return": reward_total,
                "longest_voluntary_wait_streak": longest_wait,
                "simulation_end_time": info.get("simulation_time"),
                "base_terminal_reward": float(info.get("base_reward", reward_total)),
                "episode_wait_penalty": float(info.get("episode_wait_penalty", 0.0)),
                "voluntary_wait_count": int(info.get("voluntary_wait_count", 0)),
                "episode_wait_penalty_units": info.get("episode_wait_penalty_units", info.get("voluntary_wait_count", 0)),
                "global_cost": float(info["global_cost"]), "metrics": info["metrics"],
                "decisions": info["decision_count"], "limit_reason": info.get("truncation_reason"),
                "elapsed_seconds": perf_counter() - run_started_at,
            })
            save_progress()
            print(f"{label}: abgeschlossen={terminated}, Reward={reward_total:.5f}, Kosten={info['global_cost']:.5f}", flush=True)
    except BaseException as error:
        save_progress("failed", error)
        raise
    finally:
        environment.close()

    try:
        if not args.skip_comparisons:
            # Erst nach close(): im selben Prozess darf nur eine Simulation aktiv sein.
            layout, scenario = load_layout_and_scenario(model_path)

            class ComparisonRunner(SimulationRunner):
                last_metrics = None

                def collect_global_metrics(self, sim_layout, sim_scenario, simulation_end_time):
                    self.last_metrics = super().collect_global_metrics(sim_layout, sim_scenario, simulation_end_time)
                    return self.last_metrics

            runner = ComparisonRunner(layout, scenario, till=env_config["max_simulation_time"])
            comparisons = [("Random", RandomPolicy), ("Heuristic (default)", HeuristicPolicyFactory())]
            if optimized_weights is not None:
                comparisons.append(("Heuristic (optimized)", HeuristicPolicyFactory(optimized_weights)))
            for name, factory in comparisons:
                for seed in seeds:
                    run_started_at = perf_counter()
                    runner.last_metrics = None
                    try:
                        policy = factory(seed)
                        metrics = runner.run_policy(policy, seed)
                    except RuntimeError:
                        # Nur ein reguläres Zeitlimit mit erfassten unfertigen Jobs ist ein Abbruch.
                        # Andere Simulationsfehler bleiben echte Fehler und werden weitergegeben.
                        if runner.last_metrics is None or runner.last_metrics.unfinished_jobs == 0:
                            raise
                        metrics = runner.last_metrics
                    completed = metrics.unfinished_jobs == 0
                    cost = evaluation.calculate_weighted_sum_of_metrics_relative_to_baseline(metrics)
                    limit_reason = None
                    if not completed:
                        limit_reason = "max_simulation_time"
                    waits = getattr(policy, "voluntary_wait_count", None)
                    decisions = getattr(policy, "decision_count", None)
                    version = env_config.get("cost_version")
                    if waits is not None and version in ('completion_v2', 'production_v3'):
                        score = total_cost(cost, asdict(metrics), completed, waits, decisions, version=version)
                    else:
                        score = None
                    results.append({"policy": name, "seed": seed, "policy_seed": seed,
                                    "decisions": decisions, "voluntary_wait_count": waits, "cost_complete": completed, "total_cost": score,
                                    "terminated": completed, "truncated": not completed,
                                    "limit_reason": limit_reason,
                                    "global_cost": cost, "metrics": asdict(metrics), "elapsed_seconds": perf_counter() - run_started_at})
                    save_progress()
                    print(f"{name}, Seed {seed}: abgeschlossen={completed}, Kosten={cost:.5f}", flush=True)
    except BaseException as error:
        save_progress("failed", error)
        raise

    summary = summarize_results(results, cases)
    report = {"status": "finished", "algorithm": algorithm, "checkpoint": str(checkpoint), "model_sha256": context["model_sha256"],
              "test_seeds": seeds, **mode,
              "artifact_context": context, "optimized_weights_source": optimized_source,
              "summary": summary, "runs": results,
              "elapsed_seconds": perf_counter() - started_at}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("\nVergleich (Mittelwerte nur, wenn sämtliche Test-Seeds abgeschlossen wurden):")
    for item in summary:
        cost = "nicht verfügbar"
        if item["mean_global_cost"] is not None:
            cost = f"{item['mean_global_cost']:.6f}"
        if item.get("mean_total_cost") is not None:
            print(f"{item['policy']}: Gesamtkosten {item['mean_total_cost']:.6f}, Erfolgsquote {item['success_rate']:.1%}")
        print(f"{item['policy']}: {item['completed_runs']}/{item['runs']} abgeschlossen, mittlere Kosten={cost}")
    print(f"Bericht: {output}")


if __name__ == "__main__":
    main()
