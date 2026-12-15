"""Schreibt Manifest und Abschlussbericht des Trainings."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

from tools.training_checkpoints import checkpoint_manifest


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_manifest(args, context: dict, baseline_report: dict, model, active_workers: int) -> tuple[dict, dict]:
    """Hält Konfiguration und Laufzeitumgebung vor der ersten Lernphase fest."""
    import torch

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
    }
    if model.device.type == "cuda":
        runtime["gpu_name"] = torch.cuda.get_device_name(model.device)
    manifest = {
        "algorithm": "TianshouREINFORCE",
        "policy_class": "MonteCarloPolicy",
        "checkpoint_file": "model.pt",
        "artifact_context": context,
        "baseline": baseline_report,
        "train_seeds": args.train_seeds,
        "evaluation_seeds": args.evaluation_seeds,
        "workers": active_workers,
        "requested_workers": args.workers,
        "requested_episodes": args.episodes,
        "policy_kwargs": {"embedding_dim": 32, "hidden_dim": 64},
        "hyperparameters": {
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "gamma": 1.0,
            "episodes_per_update": args.episodes_per_update,
            "buffer_type": "growing",
            "seed": args.seed,
        },
        "trainer": "tianshou.trainer.OnPolicyTrainer",
        "learning_rule": "tianshou.algorithm.modelfree.reinforce.Reinforce",
        "training_mode": "on_policy_complete_episodes",
        "training_limit_semantics": "terminal failure (-1); no timeout value bootstrap",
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

    def finished_report(self, model, interrupted: bool) -> dict:
        mean_cost = None
        if model.completed_episodes:
            mean_cost = model.completed_global_cost_sum / model.completed_episodes
        status = "interrupted" if interrupted else "finished"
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
        }

    def failed_report(self, model, error: BaseException) -> dict:
        return {
            "status": "failed", "algorithm": "TianshouREINFORCE",
            "error": f"{type(error).__name__}: {error}",
            "requested_episodes": self.requested_episodes,
            "episodes": int(model.episodes_collected),
            "actual_timesteps": int(model.num_timesteps),
        }

    def write_report(self, report: dict) -> None:
        report["runtime"] = self.runtime
        report["resumed"] = self.resumed
        report["timing_scope"] = "current_invocation"
        report["baseline_elapsed_seconds"] = self.baseline_elapsed_seconds
        report["training_elapsed_seconds"] = perf_counter() - self.training_started_at
        report["total_elapsed_seconds"] = perf_counter() - self.started_at
        write_json(self.output / "training_report.json", report)
