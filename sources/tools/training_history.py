"""Persist completed collections and evaluate frozen policies between updates."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from SpineML.Control.RLPolicy.Shared.TrainingCheckpoint import atomic_write
from tools.training_checkpoints import checkpoint_path


def dump(path, value):
    atomic_write(path, lambda tmp: tmp.write_text(value, encoding="utf-8"))


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TrainingHistory:
    def __init__(self, args, manifest, save):
        self.root = Path(args.output)
        self.interval = args.development_every
        self.stop_after = getattr(args, 'stop_after', None)
        self.save = save
        self.manifest = manifest
        self.path = checkpoint_path(self.root, manifest)
        self.pending = []
        self.previous = None

    def episode(self, number, info, rewards):
        if self.manifest.get("training_settings", {}).get("mask_wait") and info["voluntary_wait_count"]:
            raise RuntimeError("Freiwilliges Warten trotz aktiver Maske.")
        metrics = info["metrics"]
        complete = info["reward_reason"] == "completed"
        self.pending.append(dict(
            episode=number, worker=info["training_worker_number"], seed=info["episode_seed"],
            status="completed" if complete else "limit" if info.get("truncation_reason") else "error",
            reason=info.get("truncation_reason") or info["reward_reason"],
            completed_jobs=metrics["completed_jobs"], unfinished_jobs=metrics["unfinished_jobs"],
            simulation_end_time=info["simulation_time"], elapsed_seconds=info["episode_elapsed_seconds"],
            decisions=info["decision_count"], metrics=metrics, global_cost=info["global_cost"],
            training_cost=info.get("training_cost"),
            total_cost=info.get("total_cost"), cost_complete=complete, base_terminal_reward=info["base_reward"],
            voluntary_wait_count=info["voluntary_wait_count"],
            wait_penalty_units=info["episode_wait_penalty_units"],
            wait_penalty=info["episode_wait_penalty"], training_return=float(rewards.sum())))

    def history(self, name, count):
        path = self.root / (name + ".jsonl")
        rows = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        # A crash can leave complete log rows ahead of the atomic checkpoint.
        if len(rows) < count or any(json.loads(row)[name[:-1]] != i
                                    for i, row in enumerate(rows[:count], 1)):
            raise ValueError(f"{path} does not match checkpoint")
        return rows[:count]

    def __call__(self, model):
        n = model.episodes_collected
        k = model.collections_completed
        evaluate_now = n > 0 and (n % self.interval == 0 or n == self.stop_after)
        if self.previous is None:
            self.episodes = self.history("episodes", n)
            self.collections = self.history("collections", k)
        else:
            if len(self.episodes) + len(self.pending) != n or len(self.collections) + 1 != k:
                raise ValueError("Incomplete collection")
            self.episodes.extend(map(encode, self.pending))
            self.collections.append(encode(dict(
                collection=k, episodes=n, loss=float(model.last_loss),
                **({"learning_signal": model.last_learning_signal,
                    "baseline_after": model.baseline_state} if getattr(model, "baseline_mode", None)
                   == "past-total-return" else {}),
                adam_steps=model.gradient_updates - self.previous,
                gradient_updates=model.gradient_updates, elapsed_seconds=perf_counter() - self.started,
                checkpoint=self.path.name, archive=self.archive(n).name if evaluate_now else None)))
        for name, rows in (("episodes", self.episodes), ("collections", self.collections)):
            dump(self.root / (name + ".jsonl"), "".join(row + "\n" for row in rows))
        # On resume keep the exact saved bytes, especially at an evaluation boundary.
        if self.previous is not None or not self.path.exists():
            self.save(model)
        if evaluate_now:
            self.evaluate(n)
        self.previous = model.gradient_updates
        self.pending.clear()
        self.started = perf_counter()

    def archive(self, n):
        return self.root / f"checkpoint_{n:04d}.pt"

    def evaluate(self, n):
        frozen = self.archive(n)
        if not frozen.exists():
            atomic_write(frozen, lambda tmp: shutil.copyfile(self.path, tmp))
        sha = digest(frozen)
        if sha != digest(self.path):
            raise ValueError("Archive differs from rolling checkpoint")
        for mode in ("deterministic", "stochastic"):
            target = self.root / f"development_{n:04d}_{mode}.json"
            work = target.with_suffix(".partial.json")
            identity = dict(episodes=n, checkpoint_sha256=sha, training_run_id=self.manifest["training_run_id"])
            if target.exists():
                report = json.loads(target.read_text(encoding="utf-8"))
                if report.get("development") != identity:
                    raise ValueError(f"Unexpected development report {target}")
            else:
                cmd = [sys.executable, "-u", str(Path(__file__).with_name("evaluate_rl_policy.py")),
                       "--run-dir", str(self.root), "--checkpoint", frozen.name,
                       "--model", self.manifest["artifact_context"]["model_file"],
                       "--seeds", "41", "42", "--skip-comparisons", "--output", str(work)]
                if self.manifest.get("training_settings", {}).get("mask_wait"):
                    cmd.append("--mask-wait")
                if mode == "stochastic":
                    cmd.extend(["--stochastic", "--policy-seeds", "501"])
                elif (self.manifest.get("training_settings", {}).get("two_head")
                      or self.manifest.get("voluntary_wait_penalty_mode") == "logarithmic"):
                    cmd.append("--hierarchical")
                print(f"Entwicklungsprüfung {n}: {mode}, SHA-256 {sha}", flush=True)
                subprocess.run(cmd, check=True)
                report = json.loads(work.read_text(encoding="utf-8"))
            stochastic = mode == "stochastic"
            expected = [(s, 501 if stochastic else s) for s in (41, 42)]
            runs = report["runs"]
            if self.manifest.get("training_settings", {}).get("mask_wait") and any(
                    r["voluntary_wait_count"] for r in runs):
                raise ValueError("Freiwilliges Warten trotz aktiver Maske in der Prüfung.")
            if (report["status"] != "finished" or report["deterministic"] != (not stochastic)
                    or [(r["seed"], r["policy_seed"]) for r in runs] != expected
                    or Path(report["checkpoint"]).name != frozen.name or digest(frozen) != sha):
                raise ValueError(f"Incomplete or inconsistent development report {target}")
            if not target.exists():
                report["development"] = identity
                report["limit_fraction"] = sum(r["truncated"] for r in runs) / len(runs)
                dump(target, encode(report) + "\n")
                work.unlink()

