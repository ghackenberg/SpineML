"""Run the two fresh controls sequentially after the original training."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "sources"))
from tools.training_checkpoints import training_run_lock, training_settings
from tools.train_rl_policy import parse_arguments, _configure_seed_groups

RUNS = Path("rl_runs")
A = RUNS / "mc_cost_reward_strong_200"
LOG = RUNS / "logs" / "v3queue"
PLAN = [(A, "1"), (RUNS / "mc_cost_reward_weak_200", "0.1"), (RUNS / "mc_cost_reward_control_200", "0")]
TARGETS = [200, 200, 200]
STATE = RUNS / "comparison.json"


def command(folder, penalty):
    return ["-u", "sources/tools/train_rl_policy.py", "--algorithm", "monte-carlo", "--device", "cuda",
            "--model", "sources/examples/normal/example-5.py", "--output", folder.as_posix(),
            "--episodes", "200", "--workers", "2", "--episodes-per-update", "2",
            "--train-seeds", *map(str, range(1, 31)), "--baseline-seeds", *map(str, range(31, 41)),
            "--evaluation-seeds", *map(str, range(91, 101)), "--seed", "201", "--batch-size", "64",
            "--learning-rate", "0.0001", "--gamma", "1", "--baseline-mode", "past-episode-mean",
            "--training-wait-weight", penalty, "--voluntary-wait-penalty", "0",
            "--voluntary-wait-penalty-cap", "10", "--limit-safety-factor", "2",
            "--checkpoint-every", "1", "--development-every", "100"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify():
    settings = dict(algorithm="monte-carlo", workers=2, seed=201, device="cuda",
                    train_seeds=list(range(1,31)), baseline_seeds=list(range(31,41)),
                    evaluation_seeds=list(range(91,101)), batch_size=64, learning_rate=0.0001,
                    episodes_per_update=2, gamma=1, baseline_mode="past-episode-mean", checkpoint_every=1,
                    development_every=100, voluntary_wait_penalty_mode="constant",
                    voluntary_wait_penalty_cap=10)
    for folder, penalty in PLAN:
        if (folder / "manifest.json").exists():
            continue
        args = command(folder, penalty)
        with patch.object(sys, "argv", args[1:]):
            parser, parsed = parse_arguments()
            _configure_seed_groups(parser, parsed, {})
        expected = dict(settings, episodes=200, voluntary_wait_penalty=0.0, training_wait_weight=float(penalty), max_simulation_time=None)
        if training_settings(parsed) != expected or parsed.resume is not None:
            raise RuntimeError((training_settings(parsed), expected))
        print("Verified", folder, penalty, flush=True)


def finished(folder):
    report = folder / "training_report.json"
    if not report.exists():
        return False
    try:
        with training_run_lock(folder):
            r = read(report)
    except ValueError:
        return False
    target = 200
    return (r["status"] == "finished" and r["episodes"] == target
            and r["completed_episodes"] + r["limit_episodes"] == target
            and all((folder / name).is_file() for name in ("model.pt", "training_checkpoint.pt")))


def status(index, log, state):
    record = dict(index=index, log=log.as_posix(), state=state, pid=os.getpid(),
                  runs=[dict(folder=p.as_posix(), penalty=v, target=n) for (p,v),n in zip(PLAN,TARGETS)])
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(STATE)
    print(time.ctime(), record, flush=True)


def main():
    verify()
    index, log = 0, LOG
    try:
        for index, (folder, penalty) in enumerate(PLAN):
            if finished(folder):
                continue
            log = RUNS / "logs" / (folder.name + time.strftime("_%Y%m%d_%H%M%S"))
            args = command(folder, penalty)
            if (folder / "training_checkpoint.pt").exists():
                config = read(folder / "manifest.json")["artifact_context"]["environment"]
                if config.get("cost_version") != "production_v3" or config.get("training_wait_weight") != float(penalty):
                    raise RuntimeError("Unexpected cost version")
                args = ["-u", "sources/tools/train_rl_policy.py", "--resume", folder.as_posix()]
            log.with_suffix(".command.txt").write_text(" ".join(args))
            with log.with_suffix(".log").open("xb") as out, log.with_suffix(".err").open("xb") as err:
                with subprocess.Popen([sys.executable, *args], stdout=out, stderr=err) as child:
                    log.with_suffix(".pid").write_text(str(child.pid))
                    status(index, log, "running")
                    if child.wait() or not finished(folder):
                        raise RuntimeError(f"Check logs for {folder}")
        status(index, log, "finished")
    except BaseException:
        status(index, log, "stopped")
        raise


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        verify()
    else:
        with training_run_lock(RUNS / "comparison_lock"):
            main()
