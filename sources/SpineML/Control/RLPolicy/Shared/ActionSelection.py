"""Zweistufige deterministische Auswahl aus einer Actor-Verteilung."""
import math


def hierarchical_index(logits, candidates, mask, *, wait_threshold=0.5):
    """Wait only above the threshold, unless waiting is the only legal choice."""
    if not 0 <= wait_threshold <= 1:
        raise ValueError("Warteschwelle muss zwischen 0 und 1 liegen.")
    valid = []
    for index, enabled in enumerate(mask):
        if enabled:
            valid.append(index)
    if not valid or len(mask) != len(logits) or valid[-1] >= len(candidates):
        raise ValueError("Keine gültige Zuordnung von Maske, Logits und Kandidaten.")
    for index in valid:
        if not math.isfinite(logits[index]):
            raise ValueError("Ungültige Logits für gültige Aktionen.")

    work = []
    wait = []
    for index in valid:
        if candidates[index]["action_type"].startswith("wait_"):
            wait.append(index)
        else:
            work.append(index)

    # Der gemeinsame Softmax-Nenner kürzt sich beim Vergleich heraus.
    valid_logits = []
    for index in valid:
        valid_logits.append(logits[index])
    peak = max(valid_logits)

    def mass(indices):
        terms = []
        for index in indices:
            shifted_logit = logits[index] - peak
            terms.append(math.exp(shifted_logit))
        return math.fsum(terms)

    wait_mass = mass(wait)
    if not work:
        chosen = wait
    else:
        work_mass = mass(work)
        wait_limit = wait_threshold * (work_mass + wait_mass)
        if wait_mass > wait_limit:
            chosen = wait
        else:
            chosen = work

    selected_index = chosen[0]
    selected_logit = logits[selected_index]
    for index in chosen[1:]:
        logit = logits[index]
        if logit > selected_logit:
            selected_index = index
            selected_logit = logit
    return selected_index


def productive_mask(candidates, mask):
    """Keep original action indices and allow waiting only when work is impossible."""
    valid = []
    for value in mask:
        valid.append(bool(value))
    if not any(valid) or any(valid[len(candidates):]):
        raise ValueError("Keine gültige Zuordnung von Maske und Kandidaten.")
    work = []
    for index, enabled in enumerate(valid):
        if enabled:
            productive = not candidates[index]["action_type"].startswith("wait_")
        else:
            productive = False
        work.append(productive)
    if any(work):
        return work
    return valid
