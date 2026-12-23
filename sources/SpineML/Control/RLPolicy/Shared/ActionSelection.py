"""Zweistufige deterministische Auswahl aus einer Actor-Verteilung."""
import math


def hierarchical_index(logits, candidates, mask, *, wait_threshold=0.5):
    """Wait only above the threshold, unless waiting is the only legal choice."""
    if not 0 <= wait_threshold <= 1:
        raise ValueError("Warteschwelle muss zwischen 0 und 1 liegen.")
    valid = [i for i, enabled in enumerate(mask) if enabled]
    if not valid or len(mask) != len(logits) or valid[-1] >= len(candidates):
        raise ValueError("Keine gültige Zuordnung von Maske, Logits und Kandidaten.")
    if not all(math.isfinite(logits[i]) for i in valid):
        raise ValueError("Ungültige Logits für gültige Aktionen.")

    work, wait = [], []
    for i in valid:
        group = wait if candidates[i]["action_type"].startswith("wait_") else work
        group.append(i)

    # Der gemeinsame Softmax-Nenner kürzt sich beim Vergleich heraus.
    peak = max(logits[i] for i in valid)

    def mass(indices):
        return math.fsum(math.exp(logits[i] - peak) for i in indices)

    wait_mass = mass(wait)
    chosen = wait if not work or wait_mass > wait_threshold * (mass(work) + wait_mass) else work
    return max(chosen, key=logits.__getitem__)


def productive_mask(candidates, mask):
    """Keep original action indices and allow waiting only when work is impossible."""
    valid = [bool(value) for value in mask]
    if not any(valid) or any(valid[len(candidates):]):
        raise ValueError("Keine gültige Zuordnung von Maske und Kandidaten.")
    work = [enabled and not candidates[i]["action_type"].startswith("wait_")
            for i, enabled in enumerate(valid)]
    return work if any(work) else valid
