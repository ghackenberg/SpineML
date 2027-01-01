"""Validated, data-only configuration for the supported SpineML factory model."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import math


SCHEMA_VERSION = 1
_RESERVED_NAMES = {"unconfigured", "defect", "scrap"}
_LIMITS = {"corridors": 32, "machines": 128, "machine_types": 64, "tools": 64,
           "products": 100, "operations": 200, "orders": 100}


def _name(value, label):
    if (not isinstance(value, str) or not value.strip() or len(value.strip()) > 100
            or any(ord(char) < 32 for char in value)
            or value.strip() in _RESERVED_NAMES):
        raise ValueError(f"{label}: einen eindeutigen Namen mit höchstens 100 Zeichen angeben.")
    return value.strip()


def _number(value, label, *, minimum=0, maximum=1_000_000, positive=False, integer=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < minimum or value > maximum
            or (positive and value <= 0) or (integer and value != int(value))):
        bound = "positiven ganzzahligen" if integer and positive else "gültigen endlichen"
        raise ValueError(f"{label}: einen {bound} Wert bis {maximum} angeben.")
    return int(value) if integer else float(value)


def _rows(config, key):
    rows = config.get(key)
    if not isinstance(rows, list) or not 1 <= len(rows) <= _LIMITS[key]:
        raise ValueError(f"{key}: zwischen 1 und {_LIMITS[key]} Einträge angeben.")
    names = set()
    result = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{key}: jeder Eintrag muss ein Datensatz sein.")
        name = _name(row.get("name"), key)
        if name in names:
            raise ValueError(f"{key}: der Name {name!r} kommt mehrfach vor.")
        names.add(name)
        result.append({**row, "name": name})
    return result


def validate_config(config):
    """Return a normalized copy; never build a simulation or change the input."""
    if (not isinstance(config, dict) or type(config.get("schema_version", 1)) is not int
            or config.get("schema_version", 1) != SCHEMA_VERSION):
        raise ValueError("Die Fabrikkonfiguration benötigt schema_version=1.")
    name = _name(config.get("name"), "Fabrikname")
    layout = config.get("layout")
    if not isinstance(layout, dict):
        raise ValueError("Die Lagerangaben der Fabrik fehlen.")

    def storage(row, label):
        return {"storage_capacity": _number(row.get("storage_capacity"), f"{label}: Kapazität", positive=True, integer=True, maximum=100000),
                "storage_in_time": _number(row.get("storage_in_time"), f"{label}: Einlagerzeit"),
                "storage_out_time": _number(row.get("storage_out_time"), f"{label}: Auslagerzeit")}

    normalized = {"schema_version": SCHEMA_VERSION, "name": name, "layout": storage(layout, "Hauptlager")}
    rows = {key: _rows(config, key) for key in _LIMITS}
    names = {key: {row["name"] for row in values} for key, values in rows.items()}

    def reference(row, field, collection, label):
        value = row.get(field)
        if not isinstance(value, str) or value not in names[collection]:
            raise ValueError(f"{label}: {field} verweist nicht auf einen vorhandenen Eintrag.")
        return value

    normalized["corridors"] = [{"name": row["name"], **storage(row, row["name"])} for row in rows["corridors"]]
    normalized["machine_types"] = [{"name": row["name"]} for row in rows["machine_types"]]
    normalized["tools"] = [{"name": row["name"],
        "mount_time": _number(row.get("mount_time"), f"{row['name']}: Montagezeit"),
        "unmount_time": _number(row.get("unmount_time"), f"{row['name']}: Demontagezeit"),
        "life_units": _number(row.get("life_units"), f"{row['name']}: Standmenge", positive=True)} for row in rows["tools"]]
    normalized["products"] = []
    for row in rows["products"]:
        if row.get("role") not in ("raw", "intermediate", "end"):
            raise ValueError(f"{row['name']}: role muss raw, intermediate oder end sein.")
        normalized["products"].append({"name": row["name"], "role": row["role"], **{
            field: _number(row.get(field), f"{row['name']}: {field}", positive=True)
            for field in ("length", "width", "depth", "weight")}})
    products = {row["name"]: row for row in normalized["products"]}
    if not any(row["role"] == "raw" for row in products.values()) or not any(row["role"] == "end" for row in products.values()):
        raise ValueError("Mindestens ein Rohprodukt und ein Endprodukt sind erforderlich.")
    normalized["machines"] = []
    for row in rows["machines"]:
        if row.get("side") not in ("left", "right"):
            raise ValueError(f"{row['name']}: Seite muss left oder right sein.")
        tools = row.get("tools")
        if (not isinstance(tools, list) or not tools or not all(isinstance(tool, str) and tool in names["tools"] for tool in tools)
                or len(set(tools)) != len(tools)):
            raise ValueError(f"{row['name']}: vorhandene Werkzeuge ohne Wiederholung auswählen.")
        normalized["machines"].append({"name": row["name"], "side": row["side"],
            "corridor": reference(row, "corridor", "corridors", row["name"]),
            "machine_type": reference(row, "machine_type", "machine_types", row["name"]),
            "tools": list(tools),
            "input_capacity": _number(row.get("input_capacity"), f"{row['name']}: Eingangspuffer", positive=True, integer=True, maximum=100000),
            "output_capacity": _number(row.get("output_capacity"), f"{row['name']}: Ausgangspuffer", positive=True, integer=True, maximum=100000),
            "defect_probability": (_number(row["defect_probability"], f"{row['name']}: Defektwahrscheinlichkeit", maximum=1)
                                   if row.get("defect_probability") is not None else None)})
    normalized["operations"] = []
    tools = {row["name"]: row for row in normalized["tools"]}
    graph = defaultdict(list)
    incoming = defaultdict(list)
    incoming_operations = defaultdict(list)
    compatible_machine_counts = {}
    for row in rows["operations"]:
        operation = {"name": row["name"],
            "input_product": reference(row, "input_product", "products", row["name"]),
            "output_product": reference(row, "output_product", "products", row["name"]),
            "machine_type": reference(row, "machine_type", "machine_types", row["name"]),
            "tool": reference(row, "tool", "tools", row["name"]),
            "duration": _number(row.get("duration"), f"{row['name']}: Bearbeitungsdauer", positive=True),
            "life_units": _number(row.get("life_units"), f"{row['name']}: Werkzeugverbrauch", positive=True)}
        if tools[operation["tool"]]["life_units"] < operation["life_units"]:
            raise ValueError(f"{row['name']}: die Werkzeugstandmenge reicht nicht für eine Bearbeitung.")
        compatible_count = sum(machine["machine_type"] == operation["machine_type"] and operation["tool"] in machine["tools"]
                               for machine in normalized["machines"])
        if not compatible_count:
            raise ValueError(f"{row['name']}: keine passende Maschine mit dem benötigten Werkzeug vorhanden.")
        compatible_machine_counts[operation["name"]] = compatible_count
        if products[operation["output_product"]]["role"] == "raw":
            raise ValueError(f"{row['name']}: ein Rohprodukt darf nicht Ergebnis einer Bearbeitung sein.")
        graph[operation["input_product"]].append(operation["output_product"])
        incoming[operation["output_product"]].append(operation["input_product"])
        incoming_operations[operation["output_product"]].append(operation)
        normalized["operations"].append(operation)
    visiting, visited = set(), set()

    def visit(product):
        if product in visiting:
            raise ValueError("Die normalen Bearbeitungswege enthalten einen Kreislauf.")
        if product not in visited:
            visiting.add(product)
            for target in graph[product]:
                visit(target)
            visiting.remove(product)
            visited.add(product)

    for product in products:
        visit(product)
    reachable = {name for name, row in products.items() if row["role"] == "raw"}
    pending = list(reachable)
    while pending:
        for target in graph[pending.pop()]:
            if target not in reachable:
                reachable.add(target)
                pending.append(target)
    for product, row in products.items():
        if row["role"] != "raw" and (product not in reachable or not incoming[product]):
            raise ValueError(f"{product}: kein vollständiger Herstellungsweg von einem Rohprodukt vorhanden.")
    normalized["orders"] = []
    for row in rows["orders"]:
        product = reference(row, "product", "products", row["name"])
        if products[product]["role"] != "end":
            raise ValueError(f"{row['name']}: der Auftrag muss ein Endprodukt herstellen.")
        release = _number(row.get("release_time"), f"{row['name']}: Freigabezeit")
        deadline = _number(row.get("deadline"), f"{row['name']}: Deadline", minimum=release)
        normalized["orders"].append({"name": row["name"], "product": product,
            "quantity": _number(row.get("quantity"), f"{row['name']}: Stückzahl", positive=True, integer=True, maximum=10000),
            "release_time": release, "deadline": deadline})
    if sum(row["quantity"] for row in normalized["orders"]) > 10000:
        raise ValueError("Die Konfiguration darf insgesamt höchstens 10000 Jobs enthalten.")
    # Der Generator bildet später konkrete Operation-Maschinen-Kombinationen.
    # Hier genügt ein gekappter DAG-Zähler; die Folgen werden nicht aufgezählt.
    route_counts = {}

    def count_routes(product):
        if product not in route_counts:
            count = 1 if products[product]["role"] == "raw" else 0
            for operation in incoming_operations[product]:
                count += count_routes(operation["input_product"]) * compatible_machine_counts[operation["name"]]
                if count > 20000:
                    count = 20001
                    break
            route_counts[product] = count
        return route_counts[product]

    ordered_products = {row["product"] for row in normalized["orders"]}
    total_routes = 0
    for product in ordered_products:
        count = count_routes(product)
        if count > 20000:
            raise ValueError(f"{product}: zu viele alternative Maschinenfolgen (höchstens 20000 je Auftragsprodukt). "
                             "Weniger alternative Bearbeitungen oder passende Maschinen konfigurieren.")
        total_routes += count
    if total_routes > 50000:
        raise ValueError("Zu viele alternative Maschinenfolgen: für alle unterschiedlichen Auftragsprodukte zusammen "
                         "sind höchstens 50000 erlaubt.")
    return deepcopy(normalized)


def build_factory(config):
    """Create configuration objects only; running Salabim remains an explicit action."""
    from . import Corridor, Layout, Machine, MachineType, OperationType, Order, ProductType, Scenario, ToolType

    config = validate_config(config)
    layout = Layout(config["name"], config["layout"]["storage_out_time"],
                    config["layout"]["storage_in_time"], config["layout"]["storage_capacity"])
    scenario = Scenario(config["name"] + " · Aufträge")
    corridors = {row["name"]: Corridor(row["name"], row["storage_capacity"], row["storage_out_time"], row["storage_in_time"], layout)
                 for row in config["corridors"]}
    machine_types = {row["name"]: MachineType(row["name"]) for row in config["machine_types"]}
    tools = {row["name"]: ToolType(row["name"], row["mount_time"], row["unmount_time"], row["life_units"]) for row in config["tools"]}
    products = {row["name"]: ProductType(row["name"], row["length"], row["width"], row["depth"], row["weight"]) for row in config["products"]}
    for row in config["operations"]:
        OperationType(row["name"], row["duration"], row["life_units"], machine_types[row["machine_type"]],
                      tools[row["tool"]], products[row["input_product"]], products[row["output_product"]])
    for row in config["machines"]:
        Machine(row["name"], machine_types[row["machine_type"]], corridors[row["corridor"]], row["side"] == "left",
                row["input_capacity"], row["output_capacity"], tool_types=[tools[name] for name in row["tools"]],
                defect_probability=row["defect_probability"])
    for row in config["orders"]:
        Order(row["name"], row["quantity"], row["release_time"], row["deadline"], products[row["product"]], scenario)
    return layout, scenario
