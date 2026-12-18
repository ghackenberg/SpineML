"""Prüft Episoden und wählt zusammenhängende Lernfenster samt Vorlauf aus."""

import math
from numbers import Real


def validate_episode(episode):
    steps = len(episode["actions"])
    if steps < 1 or len(episode["observations"]) != steps + 1:
        raise ValueError("Eine Dreamer-Episode benötigt T Aktionen und T+1 Beobachtungen.")
    for name in ("rewards", "terminals", "truncations"):
        if len(episode[name]) != steps:
            raise ValueError(f"Das Episodenfeld {name} muss T Einträge enthalten.")
    for index in range(steps):
        if not math.isfinite(episode["rewards"][index]):
            raise ValueError("Belohnungen müssen endlich sein.")
        finished = episode["terminals"][index] or episode["truncations"][index]
        if finished != (index == steps - 1):
            raise ValueError("Nur der letzte Übergang darf und muss eine Episode beenden.")
    if "reward_time_totals" in episode:
        totals = episode["reward_time_totals"]
        if len(totals) != steps + 1:
            raise ValueError("Kumulierte Reward-Zeiten benötigen T+1 Zahlenpaare.")
        previous = None
        for pair in totals:
            try:
                valid_pair = len(pair) == 2 and all(
                    isinstance(value, Real) and not isinstance(value, bool)
                    and math.isfinite(value) and value >= 0 for value in pair
                )
            except (TypeError, ValueError, OverflowError):
                valid_pair = False
            if not valid_pair:
                raise ValueError("Kumulierte Reward-Zeiten müssen zwei endliche nichtnegative Zahlen enthalten.")
            if previous is not None and any(value < old - 1e-8 for value, old in zip(pair, previous)):
                raise ValueError("Kumulierte Reward-Zeiten dürfen nicht abnehmen.")
            previous = pair
    return steps


def sample_window_positions(lengths, batch_size, sequence_length, rng, terminal_window_next):
    """Liefert Episodenindex, Start und Ende jedes Fensters sowie die nächste Endfensterwahl."""
    include_terminal_window = batch_size > 1 or terminal_window_next
    if batch_size == 1:
        # Einzelne Fenster wechseln zwischen Episodenende und zufälligem Anfang.
        terminal_window_next = not terminal_window_next
    positions = []
    transition_count = sum(lengths)
    for window_index in range(batch_size):
        if window_index == 0 and include_terminal_window:
            # Dieses Fenster enthält die seltene Belohnung am Episodenende.
            episode_index = int(rng.integers(len(lengths)))
            start = max(0, lengths[episode_index] - sequence_length)
        else:
            # Jeder gespeicherte Übergang kann der Fensteranfang sein.
            start = int(rng.integers(transition_count))
            for episode_index, steps in enumerate(lengths):
                if start < steps:
                    break
                start -= steps
        stop = min(start + sequence_length, lengths[episode_index])
        positions.append((episode_index, start, stop))
    return positions, terminal_window_next


def episode_window(episode, start, stop):
    # Der Vorlauf ab Reset bleibt erhalten, damit das Netz sein Gedächtnis
    # mit den aktuellen Gewichten rekonstruiert. Gelernt wird erst ab train_start.
    window = {
        "observations": episode["observations"][:stop + 1],
        "actions": episode["actions"][:stop],
        "rewards": episode["rewards"][:stop],
        "terminated": episode["terminals"][:stop],
        "truncated": episode["truncations"][:stop],
        "train_start": start,
    }
    if "state_adapter_context" in episode:
        # Kleine Metadaten/ID-Verzeichnisse, keine Kandidatenlisten als Weltmodellziel.
        window["state_adapter_context"] = episode["state_adapter_context"]
    if "reward_time_totals" in episode:
        window["reward_time_totals"] = episode["reward_time_totals"][:stop + 1]
    return window
