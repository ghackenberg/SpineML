"""Sammelt Salabim-Episoden und startet danach die getrennten Dreamer-Lernphasen."""

from __future__ import annotations

import importlib.metadata
from time import perf_counter

from tools.monte_carlo_reports import write_json


def train_dreamer(args, context: dict, baseline_report: dict, started_at: float) -> None:
    import torch
    from SpineML.Control.RLPolicy.Dreamer.CandidateDreamer import CandidateDreamer
    from SpineML.Control.RLPolicy.Shared.TrainingSetup import EnvironmentCreator

    active_workers = min(args.workers, args.episodes)
    environment_creators = []
    for worker_number in range(active_workers):
        environment_creators.append(EnvironmentCreator(
            context["model_file"], context, context["environment"],
            tuple(args.train_seeds), worker_number,
        ))
    environment = environment_creators[0]()
    try:
        model = CandidateDreamer(
            observation_space=environment.observation_space,
            action_space=environment.action_space,
            network_schema=environment.unwrapped.encoder.network_schema,
            environment_creators=environment_creators,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            imagination_horizon=args.imagination_horizon,
            gamma=1.0,
            device=args.device,
            seed=args.seed,
        )
    finally:
        environment.close()

    versions = {}
    for name in ("torch", "torchrl", "tensordict", "stable-baselines3", "gymnasium"):
        versions[name] = importlib.metadata.version(name)
    runtime = {
        "actual_device": str(model.device),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(model.device),
    }
    manifest = {
        "algorithm": "Dreamer",
        "policy_class": "CandidateDreamerPolicy",
        "checkpoint_file": "model.zip",
        "artifact_context": context,
        "baseline": baseline_report,
        "train_seeds": args.train_seeds,
        "evaluation_seeds": args.evaluation_seeds,
        "workers": active_workers,
        "requested_workers": args.workers,
        "requested_episodes": args.episodes,
        "policy_kwargs": model.policy_kwargs,
        "hyperparameters": {
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "sequence_length": args.sequence_length,
            "imagination_horizon": args.imagination_horizon,
            "world_model_updates": args.world_model_updates,
            "imagination_updates": args.imagination_updates,
            "gamma": 1.0,
            "seed": args.seed,
        },
        "package_versions": versions,
        "runtime": runtime,
    }
    write_json(args.output / "manifest.json", manifest)
    print(f"Dreamer: {args.episodes} reale Episoden mit bis zu {active_workers} "
          "Simulationsprozessen sammeln. Danach werden die Worker beendet.", flush=True)
    print("Weltmodell, Actor und Critic werden anschließend auf CUDA trainiert.", flush=True)

    def report_phase(phase, completed, total, metrics):
        print(f"Dreamer {phase}: {completed}/{total}", flush=True)

    training_started_at = perf_counter()
    status = "failed"
    error_message = None
    try:
        try:
            model.learn(
                args.episodes,
                world_model_updates=args.world_model_updates,
                imagination_updates=args.imagination_updates,
                phase_callback=report_phase,
                data_directory=args.output / "world_model_data",
            )
            status = "finished"
        except KeyboardInterrupt:
            status = "interrupted"
            print("Dreamer unterbrochen; aktuellen Netzstand speichern ...", flush=True)
        model.save(args.output / "model.zip")
    except BaseException as error:
        status = "failed"
        error_message = f"{type(error).__name__}: {error}"
        raise
    finally:
        report = {
            "status": status,
            "algorithm": "Dreamer",
            "error": error_message,
            "requested_episodes": args.episodes,
            "episodes_collected": model.episodes_collected,
            "completed_episodes": model.completed_episodes,
            "truncated_episodes": model.truncated_episodes,
            "actual_timesteps": model.num_timesteps,
            "worker_pids": model.worker_pids,
            "world_model_updates": model.world_model_updates_completed,
            "imagination_updates": model.imagination_updates_completed,
            "last_train_metrics": model.last_train_metrics,
            "world_model_validation": model.last_validation_metrics,
            "training_phase": model.training_phase,
            "phase_elapsed_seconds": model.phase_elapsed_seconds,
            "baseline_elapsed_seconds": baseline_report["elapsed_seconds"],
            "training_elapsed_seconds": perf_counter() - training_started_at,
            "total_elapsed_seconds": perf_counter() - started_at,
            "artifact_context": context,
            "runtime": runtime,
        }
        write_json(args.output / "training_report.json", report)
    print(f"Dreamer-Netz und Abschlussbericht gespeichert: {args.output}", flush=True)
    print(f'Prüfen: python sources/tools/evaluate_rl_policy.py --run-dir "{args.output}"', flush=True)
