"""Continue a frozen Monte Carlo checkpoint with a baseline from past episode returns."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import subprocess
import sys
import uuid

import torch

from tools.training_checkpoints import read_resume_manifest, training_signature


def prepare(source, target, n):
    manifest = read_resume_manifest(source)
    settings = manifest["training_settings"]
    frozen = source / f"checkpoint_{n:04d}.pt"
    state = torch.load(frozen, map_location="cpu", weights_only=True)
    stats = state["statistics"]
    if (state["training_run_id"] != manifest["training_run_id"]
            or state["training_signature"] != training_signature(manifest)
            or state["baseline_mode"] != "none" or settings["baseline_mode"] != "none"
            or state["gamma"] != 1 or stats["episodes_collected"] != n
            or n <= 0 or n >= stats["total_episodes"]):
        raise ValueError("Expected a matching pre-baseline training checkpoint at the requested boundary.")
    files = {}
    for name, count in (("episodes", n), ("collections", stats["collections_completed"])):
        rows = (source / (name + ".jsonl")).read_text(encoding="utf8").splitlines()[:count]
        if len(rows) != count or any(json.loads(row)[name[:-1]] != i for i, row in enumerate(rows, 1)):
            raise ValueError("Incomplete history: " + name)
        files[name] = rows
    episodes = list(map(json.loads, files["episodes"]))
    last = json.loads(files["collections"][-1])
    if (last["episodes"] != n or last["gradient_updates"] != stats["gradient_updates"]
            or sum(row["decisions"] for row in episodes) != stats["num_timesteps"]):
        raise ValueError("History does not match training checkpoint.")
    total = math.fsum(row["training_return"] for row in episodes)
    if not math.isfinite(total):
        raise ValueError("Non-finite return.")
    mode = "past-total-return"
    settings["development_every"] = n
    manifest["baseline_transition"] = dict(
        after_episode=n, parent_run_id=manifest["training_run_id"], parent_mode="none",
        parent_checkpoint=str(frozen.resolve()),
        parent_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(), initial_value=total/n)
    manifest["training_run_id"] = state["training_run_id"] = uuid.uuid4().hex
    for section in (settings, manifest["hyperparameters"], manifest["runtime"], state):
        section["baseline_mode"] = mode
    state["training_signature"] = training_signature(manifest)
    state["baseline_state"] = dict(episode_count=n, return_sum=total, value=total/n)
    target.mkdir()
    for name, rows in files.items():
        (target / (name + ".jsonl")).write_text("".join(row + "\n" for row in rows), encoding="utf8")
    torch.save(state, target / manifest["training_checkpoint_file"])
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf8")
    read_resume_manifest(target)
    print(f"Baseline ab Episode {n+1}: {total/n:.8f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--after", type=int, required=True)
    args = parser.parse_args()
    prepare(args.source, args.target, args.after)
    subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("train_rl_policy.py")),
                    "--resume", str(args.target)], check=True)
