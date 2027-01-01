"""Statische Fabrikvorschau aus Konfigurationsdaten, ohne Simulation oder GPU-Netz.

Die Koordinaten folgen derselben schematischen Anordnung wie ``BrowserScene``:
ein Hauptportal und je belegter Korridorseite eine Maschinenreihe mit Roboter.
Die Vorschau enthält keine simulierten Jobs, Belegungen oder Produktionswerte.
"""

from collections.abc import Mapping
import math


_STATE = "Noch nicht simuliert"
_MAX_CORRIDORS = 32
_MAX_MACHINES = 128


def _rows(config, key, limit):
    value = config.get(key, [])
    if not isinstance(value, list) or not all(isinstance(row, Mapping) for row in value):
        raise ValueError(f"{key}: Eine Liste mit Datensätzen ist erforderlich.")
    if len(value) > limit:
        raise ValueError(f"{key}: Die Vorschau unterstützt höchstens {limit} Einträge.")
    return value


def _name(row, key="name"):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key}: Ein Name ist erforderlich.")
    return value.strip()


def _capacity(row, key):
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key}: Eine positive ganze Kapazität ist erforderlich.")
    if not math.isfinite(value) or value <= 0 or int(value) != value:
        raise ValueError(f"{key}: Eine positive ganze Kapazität ist erforderlich.")
    return int(value)


def preview_scene(config):
    """Liefert eine Three.js-Szene; unvollständige Geometrie ergibt Fehlermeldungen.

    Es werden nur die Layout-, Korridor- und Maschinenangaben benötigt. Produkte
    und Operationen können deshalb unabhängig davon im Formular bearbeitet werden.
    ``errors`` ist bei einer darstellbaren Szene leer. Ungültige Zeilen werden
    nicht stillschweigend übergangen: Dann bleibt die gesamte Vorschau leer.
    """
    try:
        return _preview_scene(config)
    except (ValueError, TypeError, KeyError) as error:
        return {"schema_version": 1, "preview": True, "objects": [],
                "errors": [str(error)], "hidden_objects": 0}


def _preview_scene(config):
    if not isinstance(config, Mapping):
        raise ValueError("Für die Vorschau ist eine Fabrikkonfiguration erforderlich.")
    layout = config.get("layout")
    if not isinstance(layout, Mapping):
        raise ValueError("Die Layoutangaben fehlen.")
    layout_capacity = _capacity(layout, "storage_capacity")
    corridors = _rows(config, "corridors", _MAX_CORRIDORS)
    machines = _rows(config, "machines", _MAX_MACHINES)
    if not corridors:
        raise ValueError("Mindestens ein Korridor ist erforderlich.")
    corridor_names = [_name(row) for row in corridors]
    if len(set(corridor_names)) != len(corridor_names):
        raise ValueError("Korridornamen müssen eindeutig sein.")
    machine_names = [_name(row) for row in machines]
    if len(set(machine_names)) != len(machine_names):
        raise ValueError("Maschinennamen müssen eindeutig sein.")
    grouped = {name: {"left": [], "right": []} for name in corridor_names}
    for machine in machines:
        corridor = _name(machine, "corridor")
        if corridor not in grouped:
            raise ValueError(f"Maschine {_name(machine)}: Korridor {corridor} ist nicht vorhanden.")
        side = machine.get("side")
        if side not in ("left", "right"):
            raise ValueError(f"Maschine {_name(machine)}: Seite muss left oder right sein.")
        _capacity(machine, "input_capacity")
        _capacity(machine, "output_capacity")
        grouped[corridor][side].append(machine)

    objects = []

    def box(identifier, kind, position, size, color, label, detail=None):
        row = {"id": identifier, "kind": kind, "position": position,
               "size": size, "color": color, "label": label, "state": _STATE}
        if detail is not None:
            row["detail"] = detail
        objects.append(row)

    def store(identifier, position, size, color, label, capacity):
        box(identifier, "store", position, size, color, label, {"Kapazität": capacity})

    storage_y = 2 + len(corridors) / 1.15
    store("store:start", [0, -storage_y, 0.5], [3, 1, 1], "#eab308", "Startlager", layout_capacity)
    store("store:end", [0, storage_y, 0.5], [3, 1, 1], "#eab308", "Endlager", layout_capacity)
    box("rail:main", "rail", [0, 0, 2.5], [0.18, 2 * storage_y, 0.18], "#b91c1c", "Hauptportal")
    for side, y in (("start", -storage_y), ("end", storage_y)):
        box("post:" + side, "rail", [0, y, 1.625], [0.18, 0.18, 1.5], "#b91c1c", "Hauptportal")
    box("robot:main", "robot", [0, -storage_y, 2.5], [0.5, 0.5, 0.5], "#dc2626", "Hauptroboter")
    side_robots = 0
    for index, corridor in enumerate(corridors):
        name = corridor_names[index]
        capacity = _capacity(corridor, "storage_capacity")
        y = (index + 0.5 - len(corridors) / 2) * 2
        store(f"store:{index}:main", [0, y, 0.5], [0.85, 0.9, 1], "#f59e0b", name + " · Übergabepuffer", capacity)
        store(f"store:{index}:left", [1, y, 0.5], [0.85, 0.9, 1], "#f59e0b", name + " · Puffer links", capacity)
        store(f"store:{index}:right", [-1, y, 0.5], [0.85, 0.9, 1], "#f59e0b", name + " · Puffer rechts", capacity)
        box(f"post:{index}:main", "rail", [0, y, 1.625], [0.18, 0.18, 1.5], "#b91c1c", name)
        for side, direction, label in (("left", 1, "links"), ("right", -1, "rechts")):
            arm = grouped[name][side]
            if not arm:
                continue
            side_robots += 1
            length = len(arm) * 2 + 0.26
            center = (0.86 + length / 2) * direction
            box(f"rail:{index}:{side}", "rail", [center, y, 2.5], [length, 0.18, 0.18], "#15803d", name + " · " + label)
            box(f"post:{index}:{side}", "rail", [direction, y, 1.625], [0.18, 0.18, 1.5], "#15803d", name + " · " + label)
            box(f"robot:{index}:{side}", "robot", [2 * direction, y, 2.5], [0.5, 0.5, 0.5], "#16a34a", name + " · Seitenroboter " + label)
            for machine_index, machine in enumerate(arm):
                x = (3 + 2 * machine_index) * direction
                identifier = f"machine:{index}:{side}:{machine_index}"
                machine_type = machine.get("machine_type")
                detail = {"Maschinentyp": machine_type} if isinstance(machine_type, str) else None
                box(identifier, "machine", [x, y, 0.7], [0.65, 0.65, 1.4], "#60a5fa", _name(machine), detail)
                store(identifier + ":in", [x, y - 0.43, 0.5], [0.6, 0.32, 1], "#94a3b8", _name(machine) + " · Eingangspuffer", _capacity(machine, "input_capacity"))
                store(identifier + ":out", [x, y + 0.43, 0.5], [0.6, 0.32, 1], "#64748b", _name(machine) + " · Ausgangspuffer", _capacity(machine, "output_capacity"))
    min_x = min(row["position"][0] - row["size"][0] / 2 for row in objects) - 2
    max_x = max(row["position"][0] + row["size"][0] / 2 for row in objects) + 2
    return {"schema_version": 1, "preview": True,
            "bounds": {"min": [min_x, -storage_y - 2, 0], "max": [max_x, storage_y + 2, 3.2]},
            "objects": objects, "hidden_objects": 0, "errors": [],
            "configuration_counts": {"corridors": len(corridors), "machines": len(machines),
                                     "main_robots": 1, "side_robots": side_robots,
                                     "robots": 1 + side_robots}}
