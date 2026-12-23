from pathlib import Path
import sys
import json
from unittest.mock import patch
from tools import action_diagnostics as diag
from tools.trace_rl_actions import build_plan, run_trace, _load_runtime

ROOT = Path("rl_runs")
RUNS = {label: ROOT / f"mc_cost_reward_{suffix}_200" for label,suffix in
        zip("ABC", ("strong","weak","control"))}

def main(output):
    plans = {label: build_plan(folder,output/label,seeds=[41,42],policy_seed=501,
                                trace_decisions=480 if label=="A" else 120)
             for label,folder in RUNS.items()}
    models = {}
    for label,plan in plans.items():
        rt = _load_runtime(plan["manifest"])
        rt.torch.set_num_threads(1)
        model = rt.algorithm_class.load(plan["checkpoint"],device=rt.torch.device("cuda"),seed=None)
        model.policy.set_training_mode(False)
        model.policy.requires_grad_(False)
        models[label] = model
    dist, record = diag.distribution,diag.decision_record
    details = {}
    def observe(network, obs):
        details.clear()
        details["input_hash"] = diag._observation_fingerprint(obs)
        details["blocks"] = {k:diag._observation_fingerprint(v) for k,v in obs.items()}
        logits, probs = dist(network, obs)
        if label == "B":
            details["other_probs"] = {key:dist(models[key],obs)[1] for key in ("A","C")}
        return logits,probs
    def capture(*args,**kwargs):
        row = record(*args,**kwargs)
        row.update(details)
        if "other_probs" in row:
            row["other_probs"] = {k:v[:row["candidate_count"]] for k,v in row["other_probs"].items()}
        return row
    with patch.object(diag,"distribution",observe), patch.object(diag,"decision_record",capture):
        for label in "BCA":
            run_trace(plans[label])
    for plan in plans.values():
        from tools.trace_rl_actions import sha256
        assert sha256(plan["checkpoint"])==plan["checkpoint_sha256_before"]

if __name__ == "__main__":
    main(Path(sys.argv[1]))

