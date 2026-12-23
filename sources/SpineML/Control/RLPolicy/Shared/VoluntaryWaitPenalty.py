"""Leichtgewichtige Validierung der optionalen Trainingsstrafe für freiwilliges Warten."""

import math
from numbers import Integral, Real


def checked_voluntary_wait_penalty(value) -> float:
    """Akzeptiert nur endliche, nichtnegative reelle Zahlen (keine booleschen Werte)."""
    message = "voluntary_wait_penalty muss eine endliche, nichtnegative Zahl sein."
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(message)
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(message) from error
    if not math.isfinite(result) or result < 0:
        raise ValueError(message)
    return result


def checked_voluntary_wait_penalty_mode(value) -> str:
    """Die konstante Altsemantik bleibt der Standard; progressiv ist ausdrücklich opt-in."""
    if not isinstance(value, str) or value not in ("constant", "progressive", "logarithmic"):
        raise ValueError("voluntary_wait_penalty_mode muss 'constant', 'progressive' oder 'logarithmic' sein.")
    return value


def checked_voluntary_wait_penalty_cap(value) -> int:
    """Prüft die positive ganzzahlige Obergrenze des progressiven Multiplikators."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("voluntary_wait_penalty_cap muss eine positive ganze Zahl sein.")
    return int(value)
