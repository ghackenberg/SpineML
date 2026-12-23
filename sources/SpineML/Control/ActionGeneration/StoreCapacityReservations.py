"""Lokale Kapazitätsbuchungen ohne neue Beobachtungsfelder oder Laufzeitabhängigkeiten."""

from collections.abc import Mapping
from copy import deepcopy
from numbers import Integral, Real


_DESTINATION_ACTIONS = frozenset(("place_main_robot", "place_corridor_arm_robot", "process_machine_job"))


def action_destination_store_id(action_type, payload) -> str | None:
    """Nur tatsächliche Place-/Process-Ziele benötigen eine Kapazitätsbuchung."""
    if action_type not in _DESTINATION_ACTIONS:
        return None
    store_id = None
    if isinstance(payload, Mapping):
        store_id = payload.get("target_store_id")
    if not isinstance(store_id, str) or not store_id.strip():
        raise ValueError(f"{action_type} benötigt eine gültige target_store_id.")
    return store_id


def copy_snapshot_for_decision(snapshot):
    """Kopiert dynamische Zustände; Konfigurationsmodell und vorbereitete Routen bleiben identisch."""
    copied = dict(snapshot)
    if "simulation_object_states_by_id" in snapshot:
        copied["simulation_object_states_by_id"] = deepcopy(snapshot["simulation_object_states_by_id"])
    return copied


def _store_views(snapshot):
    # Nur den dynamischen Zustandsbaum besuchen, niemals Modell oder Rest-Routen.
    pending = [snapshot.get("simulation_object_states_by_id", {})]
    seen = set()
    while pending:
        node = pending.pop()
        if not isinstance(node, (dict, list, tuple)) or id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, dict):
            if "store_id" in node and ("available_capacity" in node or "has_capacity" in node):
                yield node
            pending.extend(node.values())
        else:
            pending.extend(node)


def _debit_reservations(snapshot, counts, *, strict=True):
    if not isinstance(counts, Mapping):
        raise ValueError("Store-Reservierungen müssen eine Zuordnung von IDs zu Anzahlen sein.")
    validated = {}
    for store_id, count in counts.items():
        if not isinstance(store_id, str) or not store_id.strip():
            raise ValueError("Eine Store-Reservierung benötigt eine gültige Store-ID.")
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError("Store-Reservierungen müssen nichtnegative ganze Anzahlen sein.")
        if count:
            validated[store_id] = int(count)
    updates = []
    for view in _store_views(snapshot):
        amount = validated.get(view["store_id"], 0)
        if not amount:
            continue
        if strict and view.get("has_capacity") is False:
            raise ValueError(f"Keine freie Kapazität für Store {view['store_id']!r}.")
        if "available_capacity" not in view:
            # Alte unvollständige Snapshots: die Bridge prüft den echten Store.
            continue
        available = view["available_capacity"]
        if (isinstance(available, bool) or not isinstance(available, Real)
                or available != available or available < 0 or (strict and available < amount)):
            raise ValueError(f"Nicht genügend freie Kapazität für Store {view['store_id']!r}.")
        updates.append((view, max(0, available - amount)))
    # Zuerst sämtliche Ansichten prüfen, damit ein Fehler nichts teilweise verändert.
    for view, available in updates:
        view["available_capacity"] = available
        if "has_capacity" in view:
            view["has_capacity"] = available > 0
    return len(updates)


def apply_store_reservations(snapshot, counts) -> None:
    """Zeigt bestehende Zusagen konservativ an: freie Restkapazität mindestens null.

    Neue Buchungen bleiben dagegen strikt. Die Bridge entfernt angekommene
    Lieferungen zuvor, damit physische Belegung nicht nochmals gebucht wird.
    """
    _debit_reservations(snapshot, counts, strict=False)


def reserve_destination_in_snapshot(snapshot, action_type, payload) -> int | None:
    """Bucht eine neue Auswahl kumulativ; Ergebnis ist die Zahl aktualisierter Ansichten.

    None: Aktion ohne Zielbuchung. 0: alter Snapshot ohne quantitative Store-Ansicht.
    Belegung, Gesamtkapazität und Schema bleiben unverändert.
    """
    store_id = action_destination_store_id(action_type, payload)
    if store_id is None:
        return None
    return _debit_reservations(snapshot, {store_id: 1})
