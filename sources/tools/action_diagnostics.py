"""Kleine, unverändernde Aktionsdiagnosen; keine vollständigen Beobachtungsarrays speichern."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from numbers import Integral, Real
import random


def _plain(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        if not math.isfinite(value):
            raise ValueError("Das Aktionsprotokoll benötigt endliche Zahlen.")
        return float(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(child) for child in value]
    if is_dataclass(value):
        return _plain(asdict(value))
    if hasattr(value, "item"):
        return _plain(value.item())
    raise TypeError(f"Nicht unterstützter Protokollwert: {type(value).__name__}")


def distribution(network, observation):
    """Zusätzlicher Vorwärtslauf mit gesicherten Zufallszuständen, ohne Gradienten."""
    import numpy as np
    import torch

    policy = network.policy
    if policy.training:
        raise ValueError("Die Aktionsdiagnose benötigt den Auswertungsmodus.")
    device = torch.device(policy.device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            logits = policy.logits(observation)
            if logits.ndim != 2 or logits.shape[0] != 1:
                raise ValueError("Das Protokoll erwartet genau eine Beobachtung.")
            probabilities = logits.softmax(dim=-1)
            return logits[0].cpu().tolist(), probabilities[0].cpu().tolist()
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def _job_counts(snapshot):
    jobs = [state for state in snapshot["simulation_object_states_by_id"].values()
            if state.get("object_type") == "order_job"]
    return {"observed": len(jobs), "released": sum(bool(job.get("released")) for job in jobs),
            "completed": sum(job.get("completed_time") is not None for job in jobs)}


def decision_record(request, *, mask, logits, probabilities, selected, step, mode):
    """Ordnet gültige Zahlenplätze ihren unveränderten Rohkandidaten zu."""
    candidates = request.candidates
    count = len(candidates)
    if not count or len(mask) != len(logits) or len(mask) != len(probabilities):
        raise ValueError("Kandidaten, Maske und Netzausgaben passen nicht zusammen.")
    if any(value not in (0, 1, False, True) for value in mask):
        raise ValueError("Die Kandidatenmaske muss binär sein.")
    if [index for index, valid in enumerate(mask) if valid] != list(range(count)):
        raise ValueError("Die gültigen Zahlenplätze entsprechen nicht den Rohkandidaten.")
    if isinstance(selected, bool) or not isinstance(selected, Integral) or not 0 <= selected < count:
        raise ValueError("Der gewählte Kandidatenindex ist ungültig.")
    logits = [float(value) for value in logits[:count]]
    probabilities = [float(value) for value in probabilities]
    if (not all(math.isfinite(value) for value in logits)
            or not all(math.isfinite(value) and 0 <= value <= 1 for value in probabilities)
            or not math.isclose(sum(probabilities[:count]), 1.0, rel_tol=1e-5, abs_tol=1e-6)
            or any(value != 0 for value in probabilities[count:])):
        raise ValueError("Ungültige Logits oder Auswahlwahrscheinlichkeiten.")
    rows = []
    for index, source in enumerate(candidates):
        action_type = source["action_type"]
        if not isinstance(action_type, str):
            raise ValueError("Ein Aktionstyp muss ein String sein.")
        rows.append({"index": index, "action_type": action_type, "payload": _plain(source["payload"]),
                     "logit": logits[index], "probability": probabilities[index],
                     "is_wait": action_type.startswith("wait_")})
    top = max(range(count), key=lambda index: logits[index])
    sorted_logits = sorted(logits, reverse=True)
    if mode == "argmax" and selected != top:
        raise ValueError("predict() und die protokollierte argmax-Auswahl stimmen nicht überein.")
    snapshot = request.observation.simulation_configuration_snapshot
    object_id = request.observation.current_object_id
    state = snapshot["simulation_object_states_by_id"][object_id]
    object_keys = ("object_type", "object_id", "is_waiting_for_action", "load_state", "move_state",
                   "current_job_id", "x", "y", "z", "released", "location", "processing_state",
                   "general_state", "selected_operation_id", "selected_machine_id", "completed_time")
    wait_probability = sum(row["probability"] for row in rows if row["is_wait"])
    return {"step": int(step), "mode": mode, "simulation_time": float(snapshot["time"]),
            "state_version": snapshot.get("state_version"), "current_object_id": str(object_id),
            "current_object": _plain({key: state[key] for key in object_keys if key in state}),
            "job_counts": _job_counts(snapshot),
            "pending_actions": _plain(getattr(request, "selected_actions", ())),
            "mask_matches_candidates": True, "candidate_count": count, "candidates": rows,
            "selected_index": int(selected), "selected_action_type": rows[selected]["action_type"],
            "selected_is_wait": rows[selected]["is_wait"],
            "argmax_index": top, "argmax_action_type": rows[top]["action_type"],
            "argmax_is_wait": rows[top]["is_wait"], "top_probability": probabilities[top],
            "top_logit_gap": sorted_logits[0] - sorted_logits[1] if count > 1 else None,
            "exact_top_tie_count": sum(value == sorted_logits[0] for value in logits),
            "wait_probability": wait_probability, "non_wait_probability": 1.0 - wait_probability}


def summarize_trace(records):
    count = len(records)
    waits = sum(record["selected_is_wait"] for record in records)
    return {"decisions": count, "wait_selections": waits, "non_wait_selections": count - waits,
            "action_counts": dict(Counter(record["selected_action_type"] for record in records)),
            "argmax_wait_decisions": sum(record["argmax_is_wait"] for record in records),
            "mean_wait_probability": sum(record["wait_probability"] for record in records) / count if count else None,
            "mean_top_probability": sum(record["top_probability"] for record in records) / count if count else None}


def _observation_fingerprint(observation):
    import numpy as np

    digest = hashlib.sha256()

    def update(value):
        if isinstance(value, Mapping):
            for name in sorted(value):
                digest.update(name.encode("utf-8"))
                update(value[name])
        else:
            array = np.asarray(value)
            digest.update(str((array.dtype.str, array.shape)).encode("ascii"))
            digest.update(array.tobytes(order="C"))

    update(observation)
    return digest.hexdigest()


def trace_prefix(network, environment, seed, *, deterministic, trace_decisions, stream, policy_seed=None, hierarchical=False):
    """Beobachtet nur einen Präfix. Ein Diagnose-Stopp ist kein Episodenlimit."""
    if isinstance(trace_decisions, bool) or not isinstance(trace_decisions, Integral) or trace_decisions < 1:
        raise ValueError("Die Protokolllänge muss eine positive ganze Zahl sein.")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**64:
        raise ValueError("Der Simulations-Seed muss eine ganze Zahl zwischen 0 und 2**64-1 sein.")
    if policy_seed is not None and (isinstance(policy_seed, bool) or not isinstance(policy_seed, Integral)
                                    or not 0 <= policy_seed < 2**64):
        raise ValueError("Der Policy-Seed muss eine ganze Zahl zwischen 0 und 2**64-1 sein.")
    seed = int(seed)
    selection_seed = seed if policy_seed is None else int(policy_seed)
    seed_mode = "simulation_seed" if policy_seed is None else "independent"
    import numpy as np
    import torch

    mode = "hierarchical" if hierarchical else "argmax" if deterministic else "sampling"
    device = torch.device(network.policy.device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    policy_python = random.Random(selection_seed).getstate()
    policy_numpy = np.random.RandomState(np.random.SeedSequence(selection_seed).generate_state(4)).get_state()
    policy_torch = torch.Generator(device=device).manual_seed(selection_seed).get_state()
    observation, info = environment.reset(seed=seed)
    initial_fingerprint = _observation_fingerprint(observation)
    records, recurrent_state = [], None
    terminated = truncated = False
    reward_total = 0.0
    for step in range(1, trace_decisions + 1):
        # Nur lesen: die Simulation wartet hier auf die Antwort dieser Anfrage.
        # Dadurch sind keine zusätzlichen riesigen Roh-Snapshot-Kopien in info nötig.
        request = environment.unwrapped._request
        if request is None:
            raise RuntimeError("Keine aktuelle Entscheidungsanfrage für das Protokoll vorhanden.")
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        try:
            random.setstate(policy_python)
            np.random.set_state(policy_numpy)
            with torch.random.fork_rng(devices=devices):
                if devices:
                    torch.cuda.set_rng_state(policy_torch, devices[0])
                else:
                    torch.set_rng_state(policy_torch)
                logits, probabilities = distribution(network, observation)
                action, recurrent_state = network.predict(
                    observation, state=recurrent_state, deterministic=deterministic,
                    **({"hierarchical_candidates": request.candidates} if hierarchical else {}),
                )
                policy_torch = torch.cuda.get_rng_state(devices[0]) if devices else torch.get_rng_state()
            policy_python, policy_numpy = random.getstate(), np.random.get_state()
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
        values = np.asarray(action)
        if values.size != 1:
            raise ValueError("predict() muss genau einen Kandidatenindex liefern.")
        record = decision_record(request, mask=observation["candidates"]["mask"].tolist(),
                                 logits=logits, probabilities=probabilities,
                                 selected=values.item(), step=step, mode=mode)
        record.update(simulation_seed=seed, policy_seed=selection_seed, policy_seed_mode=seed_mode)
        observation, reward, terminated, truncated, info = environment.step(record["selected_index"])
        reward_total += float(reward)
        record["transition"] = {"next_simulation_time": float(info["simulation_time"]),
                                "terminated": bool(terminated), "truncated": bool(truncated),
                                "reward": float(reward), "base_reward": float(info.get("base_reward", reward)),
                                "wait_penalty": float(info.get("wait_penalty", 0.0)),
                                "episode_wait_penalty": float(info.get("episode_wait_penalty", 0.0)),
                                "voluntary_wait_count": int(info.get("voluntary_wait_count", 0)),
                                "voluntary_wait_streak": int(info.get("voluntary_wait_streak", 0)),
                                "wait_penalty_multiplier": int(info.get("wait_penalty_multiplier", 0)),
                                "episode_wait_penalty_units": info.get("episode_wait_penalty_units", info.get("voluntary_wait_count", 0)),
                                "voluntary_wait_penalty_mode": info.get("voluntary_wait_penalty_mode", "constant"),
                                "voluntary_wait_penalty_cap": int(info.get("voluntary_wait_penalty_cap", 10))}
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        records.append(record)
        if terminated or truncated:
            break
    result = {"seed": seed, "policy_seed": selection_seed, "policy_seed_mode": seed_mode,
              "mode": mode, **summarize_trace(records),
              "initial_observation_sha256": initial_fingerprint,
              "last_simulation_time": float(info["simulation_time"]),
              "observed_training_return": reward_total,
              "observed_wait_penalty": float(info.get("episode_wait_penalty", 0.0)),
              "observed_voluntary_wait_count": int(info.get("voluntary_wait_count", 0)),
              "observed_wait_penalty_units": info.get("episode_wait_penalty_units", info.get("voluntary_wait_count", 0)),
              "max_voluntary_wait_streak": max(row["transition"]["voluntary_wait_streak"] for row in records),
              "max_wait_penalty_multiplier": max(row["transition"]["wait_penalty_multiplier"] for row in records),
              "voluntary_wait_penalty_mode": info.get("voluntary_wait_penalty_mode", "constant"),
              "voluntary_wait_penalty_cap": int(info.get("voluntary_wait_penalty_cap", 10)),
              "stop_reason": "episode_ended" if terminated or truncated else "diagnostic_prefix_complete",
              "episode_end_observed": bool(terminated or truncated),
              "terminated": bool(terminated), "truncated": bool(truncated), "episode_result": None}
    if terminated or truncated:
        result["episode_result"] = {"reward": reward_total, "global_cost": float(info["global_cost"]),
                                    "training_return": reward_total,
                                    "base_terminal_reward": float(info.get("base_reward", reward_total)),
                                    "episode_wait_penalty": float(info.get("episode_wait_penalty", 0.0)),
                                    "voluntary_wait_count": int(info.get("voluntary_wait_count", 0)),
                                    "episode_wait_penalty_units": info.get("episode_wait_penalty_units", info.get("voluntary_wait_count", 0)),
                                    "metrics": _plain(info["metrics"]),
                                    "limit_reason": info.get("truncation_reason")}
    return result
