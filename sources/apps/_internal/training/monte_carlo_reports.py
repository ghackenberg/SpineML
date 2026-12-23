"""Schreibt Manifest und Abschlussbericht des Trainings."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

from SpineML.Control.RLPolicy.Shared.VoluntaryWaitPenalty import (
    checked_voluntary_wait_penalty,
    checked_voluntary_wait_penalty_cap,
    checked_voluntary_wait_penalty_mode,
)
from apps._internal.training.training_checkpoints import (
    checkpoint_manifest, training_settings, validate_wait_penalty_configuration,
)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def reward_metadata(voluntary_wait_penalty: float, voluntary_wait_penalty_mode="constant", voluntary_wait_penalty_cap=10, training_wait_weight=None) -> dict:
    """Trennt die unveränderte Endbewertung vom optional erweiterten Lernreward."""
    penalty = checked_voluntary_wait_penalty(voluntary_wait_penalty)
    if voluntary_wait_penalty_mode == "logarithmic":
        cap = checked_voluntary_wait_penalty_cap(voluntary_wait_penalty_cap)
        return dict(reward_mode="terminal_cost_logarithmic_wait", training_wait_weight=0,
                    voluntary_wait_penalty=penalty, voluntary_wait_penalty_mode="logarithmic",
                    voluntary_wait_penalty_cap=cap, reward_semantics=dict(
                        base_terminal_reward="1/(1+training_cost)",
                        training_cost="global_cost + 20*unfinished fraction + 30*timeout",
                        total_cost="training_cost + voluntary wait fraction (evaluation only)",
                        training_reward="terminal reward if terminal, otherwise zero, minus current wait penalty",
                        episode_wait_penalty="sum of rate * min(cap, log2(1 + valid non-wait count)) on wait actions",
                        episode_training_return="base_terminal_reward - episode_wait_penalty"))
    if training_wait_weight is not None:
        return dict(reward_mode="terminal_cost", training_wait_weight=training_wait_weight,
                    voluntary_wait_penalty=0.0, voluntary_wait_penalty_mode=voluntary_wait_penalty_mode,
                    voluntary_wait_penalty_cap=voluntary_wait_penalty_cap,
                    reward_semantics=dict(
                        base_terminal_reward="1/(1+training cost excluding waits)",
                        training_reward="zero except terminal 1/(1+training_cost)",
                        training_cost="global_cost + 20*unfinished fraction + 30*timeout + training_wait_weight*voluntary wait fraction",
                        total_cost="same formula with common wait weight 1",
                        episode_wait_penalty="difference between base and actual reward, no further deduction"))
    mode = checked_voluntary_wait_penalty_mode(voluntary_wait_penalty_mode)
    cap = checked_voluntary_wait_penalty_cap(voluntary_wait_penalty_cap)
    rule = "fixed penalty only when wait is chosen and a non-wait action is valid; otherwise zero"
    units = "one unit per eligible voluntary wait; episode_wait_penalty = rate * voluntary_wait_count"
    reward_mode = "terminal_global_cost"
    if penalty:
        reward_mode = "terminal_plus_voluntary_wait_penalty"
    if mode == "progressive":
        rule = ("per-object consecutive eligible voluntary waits in external network decisions cost rate * min(streak, cap); "
                "other objects do not alter its streak; noneligible choices and episode reset clear its streak")
        units = "sum of capped per-object streak multipliers; episode_wait_penalty = rate * episode_wait_penalty_units"
        if penalty:
            reward_mode = "terminal_plus_progressive_voluntary_wait_penalty"
    return {
        "voluntary_wait_penalty": penalty,
        "voluntary_wait_penalty_mode": mode,
        "voluntary_wait_penalty_cap": cap,
        "reward_mode": reward_mode,
        "reward_semantics": {
            "base_terminal_reward": "unchanged 1/(1+production cost) on success; limit: -0.5 - 0.5 * unfinished fraction for completion_v2 and production_v3, -1 for legacy",
            "training_reward": "base_reward - wait_penalty",
            "episode_training_return": "undiscounted sum of training rewards: base terminal reward - episode_wait_penalty",
            "wait_penalty_rule": rule,
            "wait_penalty_units": units,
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
    if baseline_mode != "none" and gamma != 1.0:
        raise ValueError("Die Return-Baseline past-episode-mean benötigt gamma=1.")
    if getattr(model, "baseline_mode", "none") != baseline_mode:
        raise ValueError("Modell und angeforderter Return-Baseline-Modus widersprechen sich.")
    penalty = validate_wait_penalty_configuration(training_settings(args), context)
    reward = reward_metadata(penalty, getattr(args, "voluntary_wait_penalty_mode", "constant"),
                             getattr(args, "voluntary_wait_penalty_cap", 10), getattr(args, "training_wait_weight", None))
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
        limit_semantics = "terminal 1/(1+training_cost), includes 30 for timeout and 20 * unfinished fraction"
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
            "gamma": gamma,
            "baseline_mode": baseline_mode,
            "voluntary_wait_penalty": penalty,
            "voluntary_wait_penalty_mode": reward["voluntary_wait_penalty_mode"],
            "voluntary_wait_penalty_cap": reward["voluntary_wait_penalty_cap"],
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
        self.reward_metadata = reward_metadata(getattr(args, "voluntary_wait_penalty", 0.0),
                                               getattr(args, "voluntary_wait_penalty_mode", "constant"),
                                               getattr(args, "voluntary_wait_penalty_cap", 10), getattr(args, "training_wait_weight", None))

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
