"""Wechselt zwischen echten Salabim-Erfahrungen und Dreamer-Lernrunden."""

from __future__ import annotations

import importlib.metadata
from time import perf_counter

from tools.monte_carlo_reports import write_json
from tools.training_checkpoints import (
    checkpoint_callback, checkpoint_manifest, checkpoint_path, read_resume_manifest, validate_resumed_model,
)


def train_dreamer(args, context: dict, baseline_report: dict, started_at: float) -> None:
    import torch
    from SpineML.Control.RLPolicy.Dreamer.DreamerModel import DreamerModel
    from SpineML.Control.RLPolicy.Shared.TrainingSetup import EnvironmentCreator

    active_workers = min(args.workers, args.episodes)
    environment_creators = []
    for worker_number in range(active_workers):
        environment_creators.append(EnvironmentCreator(
            context["model_file"], context, context["environment"],
            tuple(args.train_seeds), worker_number,
            use_supplied_seed=True,
        ))
    environment = environment_creators[0]()
    resuming = getattr(args, "resume", None) is not None
    stored_manifest = read_resume_manifest(args.resume) if resuming else None
    try:
        if resuming:
            model = DreamerModel.load_training_checkpoint(
                checkpoint_path(args.output, stored_manifest),
                environment_creators=environment_creators, device=args.device,
            )
            validate_resumed_model(
                model, stored_manifest, environment.observation_space, environment.action_space,
                environment.unwrapped.encoder.network_schema,
            )
        else:
            model = DreamerModel(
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
        "policy_class": "DreamerPolicy",
        "checkpoint_file": "model.zip",
        "artifact_context": context,
        "baseline": baseline_report,
        "train_seeds": args.train_seeds,
        "validation_seeds": args.validation_seeds,
        "evaluation_seeds": args.evaluation_seeds,
        "workers": active_workers,
        "requested_workers": args.workers,
        "requested_episodes": args.episodes,
        "episode_budget": {
            "learning": args.episodes,
            "world_model_validation": len(args.validation_seeds),
            "initial_policy_evaluation": len(args.evaluation_seeds),
            "final_policy_evaluation": len(args.evaluation_seeds),
            "total_without_baseline": args.episodes + len(args.validation_seeds) + 2 * len(args.evaluation_seeds),
        },
        "policy_kwargs": model.policy_kwargs,
        "hyperparameters": {
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "sequence_length": args.sequence_length,
            "imagination_horizon": args.imagination_horizon,
            "episodes_per_round": args.episodes_per_round,
            "world_model_updates": args.world_model_updates,
            "imagination_updates": args.imagination_updates,
            "updates_are_per_round": True,
            "gamma": 1.0,
            "seed": args.seed,
        },
        "package_versions": versions,
        "runtime": runtime,
        **checkpoint_manifest(args, ".zip"),
    }
    if resuming:
        manifest = stored_manifest
    else:
        write_json(args.output / "manifest.json", manifest)
    model.training_run_id = manifest["training_run_id"]
    save_checkpoint = checkpoint_callback(args, manifest, dreamer=True)
    print(f"Dreamer: {args.episodes} Lern-Episoden in Runden mit höchstens {args.episodes_per_round} "
          f"neuen Episoden und bis zu {active_workers} Simulationsprozessen.", flush=True)
    print(f"Zusätzlich: {len(args.validation_seeds)} feste Weltmodell-Prüfepisoden und "
          f"2 × {len(args.evaluation_seeds)} Salabim-Testläufe für Anfangs- und fertigen Actor "
          f"({manifest['episode_budget']['total_without_baseline']} Läufe ohne Baseline).", flush=True)
    print("Nach jeder Sammlung werden die Worker geschlossen, zentral gelernt und neue Worker mit aktualisierten Gewichten gestartet.", flush=True)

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
                train_seeds=args.train_seeds,
                validation_seeds=args.validation_seeds,
                evaluation_seeds=args.evaluation_seeds,
                episodes_per_round=args.episodes_per_round,
                resume=resuming,
                checkpoint_callback=save_checkpoint,
            )
            status = "cancelled" if model.training_phase == "cancelled" else "finished"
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
            "episode_budget": manifest["episode_budget"],
            "train_seeds": args.train_seeds,
            "validation_seeds": args.validation_seeds,
            "evaluation_seeds": args.evaluation_seeds,
            "episodes_collected": model.episodes_collected,
            "completed_episodes": model.completed_episodes,
            "truncated_episodes": model.truncated_episodes,
            "actual_timesteps": model.num_timesteps,
            "worker_pids": model.worker_pids,
            "world_model_updates": model.world_model_updates_completed,
            "imagination_updates": model.imagination_updates_completed,
            "last_train_metrics": model.last_train_metrics,
            "world_model_validation": model.last_validation_metrics,
            "rounds_completed": model.rounds_completed,
            "round_history": model.round_history,
            "validation_episodes_collected": model.validation_episodes_collected,
            "real_policy_evaluation": model.real_policy_evaluation,
            "training_phase": model.training_phase,
            "phase_elapsed_seconds": model.phase_elapsed_seconds,
            "baseline_elapsed_seconds": baseline_report["elapsed_seconds"],
            "training_elapsed_seconds": perf_counter() - training_started_at,
            "total_elapsed_seconds": perf_counter() - started_at,
            "artifact_context": context,
            "runtime": runtime,
            "resumed": resuming,
            "timing_scope": "current_invocation",
        }
        write_json(args.output / "training_report.json", report)
    print(f"Dreamer-Netz und Abschlussbericht gespeichert: {args.output}", flush=True)
    print(f'Prüfen: python sources/tools/evaluate_rl_policy.py --run-dir "{args.output}"', flush=True)
