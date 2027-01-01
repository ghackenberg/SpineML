"""Persist complete factory configurations without overwriting existing examples."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import pprint
import re
import subprocess
import sys
import tempfile
import unicodedata

from SpineML.Configuration.FactoryConfig import build_factory, validate_config


PROJECT_ROOT = Path(__file__).resolve().parents[4]


def new_config(*, corridor_count=2, end_product_count=2, raw_product_count=2, machines_per_side=2):
    """An editable starting graph, not an attempt to automatically optimize a factory."""
    for name, value, maximum in (("Korridore", corridor_count, 32), ("Endprodukte", end_product_count, 12),
                                 ("Rohprodukte", raw_product_count, 12), ("Maschinen je Seite", machines_per_side, 8)):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"{name}: eine ganze Zahl zwischen 1 und {maximum} angeben.")
    if corridor_count * machines_per_side * 2 > 128:
        raise ValueError("Das Grundgerüst darf höchstens 128 Maschinen enthalten.")
    config = {"schema_version": 1, "name": "Eigene Fabrik",
        "layout": {"storage_capacity": 100, "storage_in_time": 1.0, "storage_out_time": 1.0},
        "corridors": [{"name": f"Korridor {index + 1}", "storage_capacity": 6,
                       "storage_in_time": 1.0, "storage_out_time": 1.0} for index in range(corridor_count)],
        "machine_types": [{"name": "Grundbearbeitung"}, {"name": "Endbearbeitung"}],
        "tools": [{"name": "Basiswerkzeug", "mount_time": 1.0, "unmount_time": 1.0, "life_units": 100.0},
                  {"name": "Endwerkzeug", "mount_time": 1.0, "unmount_time": 1.0, "life_units": 100.0}],
        "products": [], "operations": [], "machines": [], "orders": []}
    for index in range(raw_product_count):
        raw = f"Rohprodukt {index + 1}"
        config["products"].append({"name": raw, "role": "raw", "length": 1.0, "width": 1.0, "depth": 1.0, "weight": 1.0})
        config["operations"].append({"name": f"Vorbereiten {index + 1}", "input_product": raw,
            "output_product": "Grundkörper", "machine_type": "Grundbearbeitung", "tool": "Basiswerkzeug",
            "duration": float(3 + index), "life_units": 1.0})
    config["products"].append({"name": "Grundkörper", "role": "intermediate", "length": 1.0, "width": 1.0, "depth": 1.0, "weight": 1.0})
    for index in range(end_product_count):
        product = f"Endprodukt {index + 1}"
        config["products"].append({"name": product, "role": "end", "length": 1.0, "width": 1.0, "depth": 1.0, "weight": 1.0})
        config["operations"].append({"name": f"Fertigstellen {index + 1}", "input_product": "Grundkörper",
            "output_product": product, "machine_type": "Endbearbeitung", "tool": "Endwerkzeug",
            "duration": float(5 + index), "life_units": 1.0})
        config["orders"].append({"name": f"Auftrag {index + 1}", "product": product, "quantity": 3,
                                 "release_time": float(index * 2), "deadline": float(80 + index * 10)})
    counter = 0
    for corridor in config["corridors"]:
        for side in ("left", "right"):
            for index in range(machines_per_side):
                kind = counter % 2
                config["machines"].append({"name": f"{corridor['name']} {side} M{index + 1}",
                    "machine_type": config["machine_types"][kind]["name"], "corridor": corridor["name"], "side": side,
                    "input_capacity": 3, "output_capacity": 3, "tools": [config["tools"][kind]["name"]],
                    "defect_probability": 0.02})
                counter += 1
    return validate_config(config)


def default_config():
    return new_config()


def configuration_summary(config):
    arms = {(machine["corridor"], machine["side"]) for machine in config.get("machines", [])}
    products = config.get("products", [])
    counts = {"corridors": len(config.get("corridors", [])), "machines": len(config.get("machines", [])),
        "side_robots": len(arms), "main_robots": 1, "total_robots": 1 + len(arms),
        "end_products": sum(row.get("role") == "end" for row in products),
        "raw_products": sum(row.get("role") == "raw" for row in products),
        "orders": len(config.get("orders", [])), "jobs": sum(row.get("quantity", 0) for row in config.get("orders", []))}
    def label(key, singular, plural):
        value = counts[key]
        return f"{value} {singular if value == 1 else plural}"
    counts["description"] = (f"{label('corridors', 'Korridor', 'Korridore')}, "
        f"{label('machines', 'Maschine', 'Maschinen')}, {label('side_robots', 'Seitenroboter', 'Seitenroboter')}, "
        f"{label('end_products', 'Endprodukt', 'Endprodukte')} und {label('jobs', 'Job', 'Jobs')}.")
    return counts


def read_config(path):
    """Read only the embedded literal; never execute a Python model for a UI read."""
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "FACTORY_CONFIGURATION" for target in node.targets):
                return validate_config(ast.literal_eval(node.value))
    except (OSError, UnicodeError, SyntaxError, ValueError, TypeError) as error:
        raise ValueError("Die gespeicherte Fabrikkonfiguration ist nicht lesbar.") from error
    return None


def save_factory(config, project_root=None):
    """Publish an immutable embedded-data wrapper atomically; same content reuses it."""
    config = validate_config(config)
    root = Path(project_root or PROJECT_ROOT).resolve()
    directory = root / "factory_configurations"
    if directory.is_symlink():
        raise ValueError("Der Konfigurationsordner darf keine Verknüpfung sein.")
    directory.mkdir(parents=True, exist_ok=True)
    if directory.resolve().parent != root:
        raise ValueError("Der Konfigurationsordner liegt außerhalb des Projekts.")
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    ascii_name = unicodedata.normalize("NFKD", config["name"]).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_")[:48] or "fabrik"
    target = directory / f"{slug}__{digest}.py"
    title = "Eigene Fabrik · " + config["name"]
    description = configuration_summary(config)["description"]
    source = ("# Generated factory configuration; all input data is embedded in this file.\n"
        "from SpineML.Configuration.FactoryConfig import build_factory\n\n"
        f"EXAMPLE_TITLE = {title!r}\nEXAMPLE_DESCRIPTION = {description!r}\n"
        f"FACTORY_CONFIGURATION = {pprint.pformat(config, sort_dicts=True, width=100)}\n\n"
        "_factory = build_factory(FACTORY_CONFIGURATION)\nlayout = _factory[0]\nscenario = _factory[1]\n")
    data = source.encode("utf-8")
    if target.exists():
        if target.is_symlink() or target.read_bytes() != data:
            raise ValueError("Eine andere Datei belegt bereits diesen Konfigurationsnamen.")
        return target.resolve()
    descriptor, temporary_name = tempfile.mkstemp(prefix=".factory_", suffix=".tmp", dir=directory)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            if target.is_symlink() or target.read_bytes() != data:
                raise ValueError("Der Konfigurationsname wurde gleichzeitig anderweitig belegt.")
        return target.resolve()
    finally:
        temporary.unlink(missing_ok=True)


def _export_example(model_file):
    """Only called in an isolated process; importing a template never runs its __main__."""
    from SpineML.SimulationExecution.FactoryLoader import load_layout_and_scenario
    from SpineML.Configuration.Definition.ProductType import PRODUCT_TYPES
    from SpineML.Configuration.Definition.OperationType import OPERATION_TYPES
    from SpineML.Configuration.Definition.ToolType import TOOL_TYPES
    from SpineML.Configuration.Definition.MachineType import MACHINE_TYPES

    layout, scenario = load_layout_and_scenario(model_file)
    end_products = {order.product_type.name for order in scenario.orders}
    produced = {operation.produces_product_type.name for operation in OPERATION_TYPES}
    config = {"schema_version": 1, "name": layout.name,
        "layout": {"storage_capacity": layout.storage_capacity, "storage_in_time": layout.storage_in_time, "storage_out_time": layout.storage_out_time},
        "corridors": [{"name": corridor.name, "storage_capacity": corridor.storage_capacity,
                       "storage_in_time": corridor.storage_in_time, "storage_out_time": corridor.storage_out_time} for corridor in layout.corridors],
        "machine_types": [{"name": kind.name} for kind in MACHINE_TYPES],
        "tools": [{"name": tool.name, "mount_time": tool.mount_time, "unmount_time": tool.unmount_time,
                   "life_units": tool.total_life_units} for tool in TOOL_TYPES],
        "products": [{"name": product.name, "role": "end" if product.name in end_products else "intermediate" if product.name in produced else "raw",
            "length": product.length, "width": product.width, "depth": product.depth, "weight": product.weight} for product in PRODUCT_TYPES],
        "operations": [{"name": operation.name, "input_product": operation.consumes_product_type.name,
            "output_product": operation.produces_product_type.name, "machine_type": operation.machine_type.name,
            "tool": operation.tool_type.name, "duration": operation.duration, "life_units": operation.consumes_life_units} for operation in OPERATION_TYPES],
        "machines": [], "orders": [{"name": order.name, "product": order.product_type.name, "quantity": order.quantity,
            "release_time": order.earliest_start_time, "deadline": order.latest_end_time} for order in scenario.orders]}
    for corridor in layout.corridors:
        for side, machines in (("left", corridor.machines_left), ("right", corridor.machines_right)):
            for machine in machines:
                config["machines"].append({"name": machine.name, "machine_type": machine.machine_type.name,
                    "corridor": corridor.name, "side": side, "input_capacity": machine.input_storage_capacity,
                    "output_capacity": machine.output_storage_capacity, "tools": [tool.name for tool in machine.tool_types],
                    "defect_probability": machine.defect_probability})
    return validate_config(config)


def read_example_config(model_file, project_root=None):
    root = Path(project_root or PROJECT_ROOT).resolve()
    path = Path(model_file).resolve()
    allowed = (root / "sources/simulationexamples", root / "factory_configurations")
    if path.parent not in tuple(directory.resolve() for directory in allowed) or path.suffix != ".py" or path.is_symlink():
        raise ValueError("Die Vorlage muss eine gespeicherte Fabrik oder ein unterstütztes Example sein.")
    embedded = read_config(path)
    if embedded is not None:
        return embedded
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(root / "sources") + os.pathsep + environment.get("PYTHONPATH", "")
    environment["PYTHONIOENCODING"] = "utf-8"
    try:
        process = subprocess.run([sys.executable, "-m", "apps._internal.configuration.factory_config", "--export-example", str(path)],
            cwd=root, env=environment, capture_output=True, text=True, encoding="utf-8", timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("Die Vorlage konnte nicht innerhalb von 30 Sekunden eingelesen werden.") from error
    marker = "SPINEML_FACTORY_CONFIG="
    lines = [line[len(marker):] for line in process.stdout.splitlines() if line.startswith(marker)]
    if process.returncode or not lines:
        detail = process.stderr.strip().splitlines()[-1] if process.stderr.strip() else "unbekanntes Vorlagenformat"
        raise ValueError("Die Vorlage konnte nicht eingelesen werden: " + detail)
    return validate_config(json.loads(lines[-1]))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--export-example":
        raise SystemExit("Nur --export-example DATEI ist für den internen Vorlagenimport vorgesehen.")
    print("SPINEML_FACTORY_CONFIG=" + json.dumps(_export_example(sys.argv[2]), ensure_ascii=False, allow_nan=False))
