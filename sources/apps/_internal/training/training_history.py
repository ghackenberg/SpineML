"""Persist completed collections and evaluate frozen policies between updates."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from SpineML.Control.RLPolicy.Shared.TrainingStateStorage import atomic_write
from apps._internal.training.training_checkpoints import checkpoint_path


def dump(path, value):
    def write(temporary):
        return temporary.write_text(value, encoding="utf-8")

    atomic_write(path, write)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TrainingHistory:
    def __init__(self, args, manifest, save):
        self.root = Path(args.output)
        self.interval = args.development_every
        self.total_episodes = args.episodes
        self.development_seeds = tuple(getattr(args, "development_seeds", (41, 42)))
        self.stop_file = getattr(args, "stop_request_file", None)
        self.stop_after = getattr(args, 'stop_after', None)
        self.save = save
        self.manifest = manifest
        self.model_file = str(getattr(args, "model", None) or manifest["artifact_context"]["model_file"])
        self.path = checkpoint_path(self.root, manifest)
        self.pending = []
        self.previous = None

    def episode(self, number, info, rewards):
        if self.manifest.get("training_settings", {}).get("mask_wait") and info["voluntary_wait_count"]:
            raise RuntimeError("Freiwilliges Warten trotz aktiver Maske.")
        metrics = info["metrics"]
        complete = info["reward_reason"] == "completed"
        status = "error"
        if complete:
            status = "completed"
        elif info.get("truncation_reason"):
            status = "limit"
        self.pending.append(dict(
            episode=number, worker=info["training_worker_number"], seed=info["episode_seed"],
            status=status,
            reason=info.get("truncation_reason") or info["reward_reason"],
            completed_jobs=metrics["completed_jobs"], unfinished_jobs=metrics["unfinished_jobs"],
            simulation_end_time=info["simulation_time"], elapsed_seconds=info["episode_elapsed_seconds"],
            decisions=info["decision_count"], metrics=metrics, global_cost=info["global_cost"],
            training_cost=info.get("training_cost"),
            total_cost=info.get("total_cost"), cost_complete=complete, base_terminal_reward=info["base_reward"],
            voluntary_wait_count=info["voluntary_wait_count"],
            training_return=float(rewards.sum())))

    def history(self, name, count):
        path = self.root / (name + ".jsonl")
        rows = []
        if path.exists():
            rows = path.read_text(encoding="utf-8").splitlines()
        # A crash can leave complete log rows ahead of the atomic checkpoint.
        if len(rows) < count:
            raise ValueError(f"{path} does not match checkpoint")
        for number, row in enumerate(rows[:count], 1):
            if json.loads(row)[name[:-1]] != number:
                raise ValueError(f"{path} does not match checkpoint")
        return rows[:count]

    def restore(self, model):
        """Entfernt nur Logeinträge hinter dem tatsächlich gesicherten Lernstand."""
        self.episodes = self.history("episodes", model.episodes_collected)
        self.collections = self.history("collections", model.collections_completed)
        self.write_logs()
        self.pending.clear()
        self.previous = model.gradient_updates
        self.started = perf_counter()

    def write_logs(self):
        for name, rows in (("episodes", self.episodes), ("collections", self.collections)):
            lines = []
            for row in rows:
                lines.append(row + "\n")
            dump(self.root / (name + ".jsonl"), "".join(lines))

    def __call__(self, model, *, force=False):
        n = model.episodes_collected
        k = model.collections_completed
        stop_requested = self.stop_file is not None and self.stop_file.is_file()
        if self.previous is None:
            self.episodes = self.history("episodes", n)
            self.collections = self.history("collections", k)
            previous_episodes = 0
            if len(self.collections) > 1:
                previous_episodes = json.loads(self.collections[-2])["episodes"]
        else:
            previous_episodes = len(self.episodes)
            if len(self.episodes) + len(self.pending) != n or len(self.collections) + 1 != k:
                raise ValueError("Incomplete collection")
        # Eine Prüfung beginnt erst an einer vollständigen Sammlungsgrenze.
        # Beispiel: drei Episoden je Sammlung und Intervall 100 -> Prüfung bei 102.
        evaluate_now = n > 0 and not stop_requested and (
            n // self.interval > previous_episodes // self.interval
            or n == self.stop_after or n == self.total_episodes)
        if self.previous is not None:
            for episode in self.pending:
                self.episodes.append(encode(episode))
            collection = dict(collection=k, episodes=n, loss=float(model.last_loss))
            if getattr(model, "baseline_mode", None) == "past-total-return":
                collection["learning_signal"] = model.last_learning_signal
                collection["baseline_after"] = model.baseline_state
            collection["adam_steps"] = model.gradient_updates - self.previous
            collection["gradient_updates"] = model.gradient_updates
            collection["elapsed_seconds"] = perf_counter() - self.started
            collection["checkpoint"] = self.path.name
            collection["archive"] = None
            if evaluate_now:
                collection["archive"] = self.archive(n).name
            self.collections.append(encode(collection))
        self.write_logs()
        # On resume keep the exact saved bytes, especially at an evaluation boundary.
        saved = self.previous is None and self.path.exists()
        if self.previous is not None or not self.path.exists():
            saved = self.save(model, force=force or evaluate_now)
        self.previous = model.gradient_updates
        self.pending.clear()
        if evaluate_now:
            self.evaluate(n)
        self.started = perf_counter()
        return saved

    def archive(self, n):
        return self.root / f"checkpoint_{n:04d}.pt"

    def evaluate(self, n):
        frozen = self.archive(n)
        if not frozen.exists():
            def copy_checkpoint(temporary):
                return shutil.copyfile(self.path, temporary)

            atomic_write(frozen, copy_checkpoint)
        sha = digest(frozen)
        if sha != digest(self.path):
            raise ValueError("Archive differs from rolling checkpoint")
        for mode in ("deterministic", "stochastic"):
            if self.stop_file is not None and self.stop_file.is_file():
                return
            target = self.root / f"development_{n:04d}_{mode}.json"
            work = target.with_suffix(".partial.json")
            identity = dict(episodes=n, checkpoint_sha256=sha, training_run_id=self.manifest["training_run_id"])
            if target.exists():
                report = json.loads(target.read_text(encoding="utf-8"))
                if report.get("development") != identity:
                    raise ValueError(f"Unexpected development report {target}")
            else:
                cmd = [sys.executable, "-u", str(Path(__file__).resolve().parents[1] / "comparison/evaluate_trained_policy.py"),
                       "--run-dir", str(self.root), "--checkpoint", frozen.name,
                       "--model", self.model_file,
                       "--seeds"]
                cmd.extend(str(seed) for seed in self.development_seeds)
                cmd.extend(["--skip-comparisons", "--output", str(work)])
                if self.manifest.get("training_settings", {}).get("mask_wait"):
                    cmd.append("--mask-wait")
                if mode == "stochastic":
                    cmd.extend(["--stochastic", "--policy-seeds", "501"])
                elif self.manifest.get("training_settings", {}).get("two_head"):
                    cmd.append("--hierarchical")
                print(f"Entwicklungsprüfung {n}: {mode}, SHA-256 {sha}", flush=True)
                subprocess.run(cmd, check=True)
                report = json.loads(work.read_text(encoding="utf-8"))
            stochastic = mode == "stochastic"
            expected = []
            for seed in self.development_seeds:
                policy_seed = seed
                if stochastic:
                    policy_seed = 501
                expected.append((seed, policy_seed))
            runs = report["runs"]
            if self.manifest.get("training_settings", {}).get("mask_wait"):
                for run in runs:
                    if run["voluntary_wait_count"]:
                        raise ValueError("Freiwilliges Warten trotz aktiver Maske in der Prüfung.")
            if report["status"] != "finished" or report["deterministic"] != (not stochastic):
                raise ValueError(f"Incomplete or inconsistent development report {target}")
            actual = []
            for run in runs:
                actual.append((run["seed"], run["policy_seed"]))
            if (actual != expected or Path(report["checkpoint"]).name != frozen.name
                    or digest(frozen) != sha):
                raise ValueError(f"Incomplete or inconsistent development report {target}")
            if not target.exists():
                report["development"] = identity
                truncated_count = 0
                for run in runs:
                    truncated_count += run["truncated"]
                report["limit_fraction"] = truncated_count / len(runs)
                dump(target, encode(report) + "\n")
                work.unlink()

