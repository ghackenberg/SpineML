"""Expliziter CUDA/Salabim-Testhelfer; wird nicht von unittest discover gestartet.

Initial: normaler CLI-Start, kontrolliertes Strg+C nach der ersten sicheren Lerngrenze.
Resume: neuer Prozess, ausschließlich der normale --resume-Aufruf.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("monte-carlo", "dreamer"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
    from tools import train_rl_policy

    if options.resume:
        sys.argv = ["train_rl_policy.py", "--resume", str(options.output)]
    else:
        if options.algorithm == "monte-carlo":
            from tools import monte_carlo_training as training
            extra = ["--episodes-per-update", "1", "--batch-size", "8", "--max-simulation-time", "10"]
        else:
            from tools import dreamer_training as training
            extra = ["--episodes-per-round", "1", "--batch-size", "1", "--sequence-length", "2",
                     "--imagination-horizon", "2", "--world-model-updates", "1", "--imagination-updates", "1",
                     "--max-simulation-time", "0.01", "--validation-seeds", "41", "42"]
        original_factory = training.checkpoint_callback

        def interrupt_after_first_boundary(*args, **kwargs):
            save = original_factory(*args, **kwargs)

            def on_checkpoint(model):
                save(model)
                completed = model.rounds_completed if options.algorithm == "dreamer" else model.collections_completed
                if completed == 1:
                    print("Integration test: intentional interruption after first complete learning phase.", flush=True)
                    raise KeyboardInterrupt

            return on_checkpoint

        training.checkpoint_callback = interrupt_after_first_boundary
        sys.argv = [
            "train_rl_policy.py", "--algorithm", options.algorithm, "--model", "example-5.py",
            "--output", str(options.output), "--episodes", "2", "--workers", "1",
            "--train-seeds", "31", "32", "--baseline-seeds", "1", "--evaluation-seeds", "51", "52",
            "--seed", "17", *extra,
        ]
    train_rl_policy.main()


if __name__ == "__main__":
    main()
