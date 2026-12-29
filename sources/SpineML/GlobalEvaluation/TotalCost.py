"""Common evaluation cost. Training uses its own wait rate exactly once."""
from statistics import mean
import math

VERSION = "production_v3"
WAIT_RATE = 0.0001


def terminal_reward(production_cost, completed, unfinished, success):
    if success:
        return 1.0 / (1.0 + production_cost)
    total = completed + unfinished
    missing = 1.0
    if total:
        missing = unfinished / total
    return -0.5 - 0.5 * missing


def total_cost(production_cost, metrics, success, voluntary_waits, decisions=None, *, version=VERSION, wait_weight=1.0,
               unfinished_job_weight=20.0, time_limit_penalty=30.0):
    """Use production units for v3. Count only decisions with a choice."""
    if version == VERSION:
        if decisions is None or not 0 <= voluntary_waits <= decisions:
            raise ValueError("Invalid decision counts")
        unfinished = metrics["unfinished_jobs"]
        jobs = metrics["completed_jobs"] + unfinished
        if jobs <= 0 or not 0 <= unfinished <= jobs or success and unfinished:
            raise ValueError("Invalid job counts")
        wait_fraction = 0.0
        if decisions:
            wait_fraction = voluntary_waits / decisions
        if not math.isfinite(wait_weight) or wait_weight < 0:
            raise ValueError("Invalid training wait weight")
        for value in (unfinished_job_weight, time_limit_penalty):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Training cost weights must be finite and nonnegative")
        unfinished_cost = unfinished_job_weight * unfinished / jobs
        waiting_cost = wait_weight * wait_fraction
        failure_cost = time_limit_penalty * int(not success)
        return production_cost + unfinished_cost + waiting_cost + failure_cost
    if version != "completion_v2":
        raise ValueError("Unknown cost version")
    base = terminal_reward(production_cost, metrics["completed_jobs"],
                           metrics["unfinished_jobs"], success)
    return 1.0 - base + WAIT_RATE * voluntary_waits


def cost_reward(production_cost, metrics, success, voluntary_waits, decisions, weight, *,
                unfinished_job_weight=20.0, time_limit_penalty=30.0):
    cost = total_cost(production_cost, metrics, success, voluntary_waits, decisions, wait_weight=weight,
                      unfinished_job_weight=unfinished_job_weight, time_limit_penalty=time_limit_penalty)
    return cost, 1.0 / (1.0 + cost)


def aggregate(rows):
    if not rows:
        return {"success_rate": None, "mean_total_cost": None}
    for row in rows:
        if row.get("total_cost") is None:
            return {"success_rate": None, "mean_total_cost": None}
    # For v3 the average failure term is 30 * (1 - success_rate).
    completed = []
    costs = []
    for row in rows:
        completed.append(int(row["cost_complete"]))
    for row in rows:
        costs.append(row["total_cost"])
    return {"success_rate": mean(completed), "mean_total_cost": mean(costs)}
