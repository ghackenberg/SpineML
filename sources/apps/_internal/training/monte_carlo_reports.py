"""Schreibt Manifest und Abschlussbericht des Trainings."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

from apps._internal.training.training_checkpoints import (
    checkpoint_manifest, training_settings, validate_reward_configuration,
)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def reward_metadata(training_wait_weight=None, unfinished_job_weight=20.0, time_limit_penalty=30.0) -> dict:
    """Beschreibt die Endbelohnung und die getrennten Vergleichskosten."""
    if training_wait_weight is not None:
        return dict(reward_mode="terminal_cost", training_wait_weight=training_wait_weight,
                    training_cost_parameters=dict(unfinished_job_weight=unfinished_job_weight,
                                                  time_limit_penalty=time_limit_penalty),
                    reward_semantics=dict(
                        base_terminal_reward="1/(1+training cost excluding waits)",
                        training_reward="zero except terminal 1/(1+training_cost)",
                        training_cost="global_cost + unfinished_job_weight*unfinished fraction + time_limit_penalty*timeout + training_wait_weight*voluntary wait fraction",
                        total_cost="common evaluation only: global_cost + 20*unfinished fraction + 30*timeout + voluntary wait fraction"))
    return {
        "reward_mode": "terminal_global_cost",
        "reward_semantics": {
            "base_terminal_reward": "1/(1+production cost) on success; limit: -0.5 - 0.5 * unfinished fraction for completion_v2 and production_v3",
            "training_reward": "zero except terminal base reward",
            "episode_training_return": "base terminal reward",
            "global_cost": "unchanged formula and weights; excludes wait penalties",
            "total_cost": "production_v3: production cost + 20 * unfinished fraction + voluntary wait fraction + 30 * timeout; evaluation only. completion_v2: 1 - base terminal reward + 0.0001 * voluntary waits",
        },
    }


def write_manifest(args, context: dict, baseline_report: dict, model, active_workers: int) -> tuple[dict, dict]:
    """Hält Konfiguration und Laufzeitumgebung vor der ersten Lernphase fest."""
    import torch

    gamma = float(getattr(args, "gamma", 1.0))
    if float(getattr(model, "gamma", 1.0)) != gamma:
        raise ValueError("Modell und angeforderter Gamma-Wert widersprechen sich.")
    baseline_mode = getattr(args, "baseline_mode", "none")
    if baseline_mode not in ("none", "past-episode-mean", "past-total-return"):
        raise ValueError("Unbekannter Return-Baseline-Modus.")
    if baseline_mode == "past-episode-mean" and gamma != 1.0:
        raise ValueError("Die Return-Baseline past-episode-mean benötigt gamma=1.")
    if getattr(model, "baseline_mode", "none") != baseline_mode:
        raise ValueError("Modell und angeforderter Return-Baseline-Modus widersprechen sich.")
    validate_reward_configuration(training_settings(args), context)
    reward = reward_metadata(getattr(args, "training_wait_weight", None),
                             getattr(args, "unfinished_job_weight", 20.0),
                             getattr(args, "time_limit_penalty", 30.0))
    versions = {}
    for name in ("torch", "tianshou", "gymnasium", "SpineML"):
        versions[name] = importlib.metadata.version(name)
    runtime = {
        "requested_device": args.device,
        "actual_device": str(model.device),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": None,
        "gamma": gamma,
        "baseline_mode": baseline_mode,
        **reward,
    }
    if model.device.type == "cuda":
        runtime["gpu_name"] = torch.cuda.get_device_name(model.device)
    return_estimation = "discounted_return_experiment"
    if gamma == 1.0:
        return_estimation = "undiscounted"
    limit_semantics = "terminal failure according to cost_version; no timeout value bootstrap"
    if getattr(args, "training_wait_weight", None) is not None:
        limit_semantics = "terminal 1/(1+training_cost), includes configured time_limit_penalty and unfinished_job_weight * unfinished fraction"
    manifest = {
        "algorithm": "TianshouREINFORCE",
        "policy_class": "MonteCarloPolicy",
        "checkpoint_file": "model.pt",
        "artifact_context": context,
        "baseline": baseline_report,
        "train_seeds": args.train_seeds,
        "development_seeds": list(getattr(args, "development_seeds", [41, 42])),
        "evaluation_seeds": args.evaluation_seeds,
        "workers": active_workers,
        "requested_workers": args.workers,
        "requested_episodes": args.episodes,
        "policy_kwargs": {"embedding_dim": getattr(args, "embedding_dim", 32),
                          "hidden_dim": getattr(args, "hidden_dim", 64)},
        "hyperparameters": {
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "gamma": gamma,
            "baseline_mode": baseline_mode,
            "episodes_per_update": args.episodes_per_update,
            "buffer_type": "growing",
            "seed": args.seed,
        },
        "trainer": "tianshou.trainer.OnPolicyTrainer",
        "learning_rule": "tianshou.algorithm.modelfree.reinforce.Reinforce",
        "training_mode": "on_policy_complete_episodes",
        "return_estimation": return_estimation,
        "training_limit_semantics": limit_semantics,
        **reward,
        "versions": versions,
        "runtime": runtime,
        **checkpoint_manifest(args, ".pt"),
    }
    write_json(args.output.resolve() / "manifest.json", manifest)
    return runtime, manifest


class MonteCarloReports:
    """Schreibt die abschließenden Modellkennzahlen und Laufzeiten."""

    def __init__(self, args, runtime: dict, baseline_report: dict, started_at: float):
        self.output = args.output.resolve()
        self.requested_episodes = args.episodes
        self.runtime = runtime
        self.baseline_elapsed_seconds = baseline_report["elapsed_seconds"]
        self.started_at = started_at
        self.training_started_at = perf_counter()
        self.resumed = getattr(args, "resume", None) is not None
        self.gamma = float(getattr(args, "gamma", 1.0))
        self.baseline_mode = getattr(args, "baseline_mode", "none")
        self.reward_metadata = reward_metadata(getattr(args, "training_wait_weight", None),
                                               getattr(args, "unfinished_job_weight", 20.0),
                                               getattr(args, "time_limit_penalty", 30.0))

    def finished_report(self, model, interrupted: bool) -> dict:
        mean_cost = None
        if model.completed_episodes:
            mean_cost = model.completed_global_cost_sum / model.completed_episodes
        status = "finished"
        if interrupted:
            status = "interrupted"
        return {
            "status": status,
            "algorithm": "TianshouREINFORCE",
            "requested_episodes": self.requested_episodes,
            "episodes": int(model.episodes_collected),
            "completed_episodes": int(model.completed_episodes),
            "limit_episodes": int(model.episodes_collected - model.completed_episodes),
            "actual_timesteps": int(model.num_timesteps),
            "gradient_updates": int(model.gradient_updates),
            "collections_completed": int(model.collections_completed),
            "last_loss": model.last_loss,
            "worker_pids": sorted(model.worker_pids),
            "mean_completed_global_cost": mean_cost,
            "baseline_state": dict(getattr(model, "baseline_state", {})),
            "last_learning_signal": dict(getattr(model, "last_learning_signal", {})),
        }

    def failed_report(self, model, error: BaseException) -> dict:
        return {
            "status": "failed", "algorithm": "TianshouREINFORCE",
            "error": f"{type(error).__name__}: {error}",
            "requested_episodes": self.requested_episodes,
            "episodes": int(model.episodes_collected),
            "actual_timesteps": int(model.num_timesteps),
            "baseline_state": dict(getattr(model, "baseline_state", {})),
            "last_learning_signal": dict(getattr(model, "last_learning_signal", {})),
        }

    def write_report(self, report: dict) -> None:
        report["gamma"] = self.gamma
        report["baseline_mode"] = self.baseline_mode
        report.update(self.reward_metadata)
        report["return_estimation"] = "discounted_return_experiment"
        if self.gamma == 1.0:
            report["return_estimation"] = "undiscounted"
        report["runtime"] = self.runtime
        report["resumed"] = self.resumed
        report["timing_scope"] = "current_invocation"
        report["baseline_elapsed_seconds"] = self.baseline_elapsed_seconds
        report["training_elapsed_seconds"] = perf_counter() - self.training_started_at
        report["total_elapsed_seconds"] = perf_counter() - self.started_at
        write_json(self.output / "training_report.json", report)
