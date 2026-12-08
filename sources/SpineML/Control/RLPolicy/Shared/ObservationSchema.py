"""Fachliche Datentypen der vollständigen ID-basierten Policy-Beobachtung.

Die Feldnamen entsprechen den Observern und Aktions-Payloads. Diese Beschreibung
wählt keine Dispatching-Merkmale aus und berechnet keine Ersatzkennzahlen.
"""



# Zahlen und Wahrheitswerte stehen direkt als float beziehungsweise bool im Schema.
# Normale Dictionaries beschreiben feste Felder, Tupel die erlaubten Textwerte.
# id_from nennt das ID-Verzeichnis; items beschreibt die Elemente einer Liste.
# keys_from/values beschreiben ID-zu-Wert-Dictionaries, members_from eine ID-Menge.
# max_length nennt für diese Sammlungen den Schlüssel ihrer gemeinsamen Kapazitätszuordnung.
# value mit allow_none oder allow_missing erlaubt None beziehungsweise fehlende Felder.
# none_means und missing_means erklären weiterhin die fachliche Bedeutung.

# mehrere dicts zusammen mergen
def merge_fields(*groups):
    fields = {}
    for group in groups:
        for name, descriptor in group.items():
            if name in fields and fields[name] != descriptor:
                raise ValueError(f"Widersprüchliche Datentypen für {name!r}.")
            fields[name] = descriptor
    return fields


# Restanzahlen gehören nur zur jeweiligen Route, nicht als zusätzlicher Einzelwert zum Job.
ROUTE_FIELDS = {
    "operation_sequence": {"items": {"id_from": "operations"}, "max_length": "max_route_steps"},
    "machine_sequence": {"items": {"id_from": "machines"}, "max_length": "max_route_steps"},
    "remaining_operation_count": float,
    "remaining_machine_count": float,
}


ROUTE_ROW_FIELDS = merge_fields({"job_id": {"id_from": "objects"}}, ROUTE_FIELDS)


OBJECT_TYPES = ("order_job", "main_robot", "corridor_arm_robot", "machine")


ACTION_TYPES = (
    "release_job", "wait_job", "complete_job", "job_rework_on_alternative_machine",
    "job_rework_on_defect_machine", "job_scrap", "downgrade_product",
    "pick_main_robot", "place_main_robot", "wait_main_robot",
    "pick_corridor_arm_robot", "place_corridor_arm_robot", "wait_corridor_arm_robot",
    "pick_machine_job", "process_machine_job", "wait_machine",
)

GENERAL_STATES = ("intact", "defect", "scrap")
DUE_STATES = ("on-time", "late")
RECOVERY_STRATEGIES = ("rework_on_defect_machine", "rework_on_alternative_machine", "downgrade", "scrap")
ROBOT_MOVE_STATES = ("waiting", "idle", "moving_x", "moving_y", "moving_z")
MACHINE_STATES = ("waiting", "blocked", "unmounting", "mounting", "working", "returning")
TARGET_TYPES = (
    "start_storage", "end_storage", "sim_corridor_store_arm_input",
    "sim_corridor_store_other_arm_input", "sim_corridor_store_main",
    "machine_input_storage", "machine_output_storage",
)
TOOL_SETUP_ACTIONS = (
    "unmount_dummy_tool_and_mount_tool", "unmount_and_mount_tool",
    "replace_tool_same_type", "keep_tool",
)


# Dieselben Felder wie observe_job_summary(), einschließlich der Jobzähler.
JOB_SUMMARY_FIELDS = {
    "job_id": {"id_from": "objects"},
    "order_name": {"id_from": "orders"},
    "number": float,
    "processing_state": {"id_from": "products", "special_values": ("unconfigured", "defect")},
    "processing_product_type_id": {"value": {"id_from": "products"}, "allow_none": True, "none_means": "Noch kein regulärer Produktzustand gesetzt."},
    "general_state": GENERAL_STATES,
    "target_product_type_name": {"id_from": "products"},
    "target_product_weight": float,
    "earliest_start_time": float,
    "latest_end_time": float,
    "released": bool,
    "downgraded": bool,
    "queue_priority": float,
    "defect_count": float,
    "rework_count": float,
    "scrap_count": float,
    "selected_operation_id": {"value": {"id_from": "operations"}, "allow_none": True, "none_means": "Keine nächste Operation ausgewählt."},
    "selected_machine_id": {"value": {"id_from": "machines"}, "allow_none": True, "none_means": "Keine nächste Maschine ausgewählt."},
    "completed_time": {"value": float, "allow_none": True, "none_means": "Job noch nicht abgeschlossen."},
    "due_state": {"value": DUE_STATES, "allow_none": True, "none_means": "Terminstatus noch nicht durch die Abschlussaktion gesetzt."},
}


STORE_FIELDS = {
    "store_id": {"id_from": "stores"},
    "count": float,
    "capacity": float,
    "available_capacity": float,
    "is_empty": bool,
    "has_items": bool,
    "has_capacity": bool,
    "job_summaries": {"items": JOB_SUMMARY_FIELDS, "max_length": "max_jobs"},
    "job_ids": {"items": {"id_from": "objects"}, "max_length": "max_jobs"},
    "job_queue_priorities": {"items": float, "max_length": "max_jobs"},
    "job_processing_states": {"items": {"id_from": "products", "special_values": ("unconfigured", "defect")}, "max_length": "max_jobs"},
    "job_general_states": {"items": GENERAL_STATES, "max_length": "max_jobs"},
    "job_due_states": {"items": {"value": DUE_STATES, "allow_none": True, "none_means": "Terminstatus des Jobs noch nicht gesetzt."}, "max_length": "max_jobs"},
}


COMMON_OBJECT_FIELDS = {
    "object_type": OBJECT_TYPES,
    "object_id": {"id_from": "objects"},
    "time": float,
    "is_waiting_for_action": bool,
}

JOB_FIELDS = merge_fields(COMMON_OBJECT_FIELDS, {
    "job_id": {"id_from": "objects"},
    "number": float,
    "layout_id": {"id_from": "layouts"},
    "scenario_id": {"id_from": "scenarios"},
    "order_id": {"id_from": "orders"},
    "start_store_id": {"id_from": "stores"},
    "target_product_type_id": {"id_from": "products"},
    "target_product_length": float,
    "target_product_width": float,
    "target_product_depth": float,
    "target_product_weight": float,
    "quantity": float,
    "earliest_start_time": float,
    "latest_end_time": float,
    "released": bool,
    "downgraded": bool,
    "downgrade_product_type_id": {"value": {"id_from": "products"}, "allow_none": True, "none_means": "Job wurde nicht herabgestuft."},
    "queue_priority": float,
    "defect_count": float,
    "rework_count": float,
    "scrap_count": float,
    "processing_state": {"id_from": "products", "special_values": ("unconfigured", "defect")},
    "processing_product_type_id": {"value": {"id_from": "products"}, "allow_none": True, "none_means": "Noch kein regulärer Produktzustand gesetzt."},
    "general_state": GENERAL_STATES,
    "due_state": {"value": DUE_STATES, "allow_none": True, "none_means": "Terminstatus noch nicht durch die Abschlussaktion gesetzt."},
    "defect_detected_time": {"value": float, "allow_none": True, "none_means": "Kein Defekt registriert."},
    "defect_operation_id": {"value": {"id_from": "operations"}, "allow_none": True, "none_means": "Keine defektverursachende Operation registriert."},
    "defect_operation_duration": {"value": float, "allow_none": True, "none_means": "Keine defektverursachende Operation registriert."},
    "defect_operation_consumed_life_units": {"value": float, "allow_none": True, "none_means": "Keine defektverursachende Operation registriert."},
    "defect_machine_id": {"value": {"id_from": "machines"}, "allow_none": True, "none_means": "Keine defektverursachende Maschine registriert."},
    "defect_product_state_before": {"value": {"id_from": "products"}, "allow_none": True, "none_means": "Kein Eingangsprodukt eines Defekts registriert."},
    "defect_product_state_target": {"value": {"id_from": "products"}, "allow_none": True, "none_means": "Kein Zielprodukt eines Defekts registriert."},
    "defect_severity": {"value": float, "allow_none": True, "none_means": "Kein Defektschweregrad registriert."},
    "defect_recovery_strategy": {"value": RECOVERY_STRATEGIES, "allow_none": True, "none_means": "Noch keine Defektstrategie ausgewählt."},
    "recovery_in_progress": bool,
    "completed_time": {"value": float, "allow_none": True, "none_means": "Job noch nicht abgeschlossen."},
    "location": {"id_from": "locations"},
    "selected_operation_id": {"value": {"id_from": "operations"}, "allow_none": True, "none_means": "Keine nächste Operation ausgewählt."},
    "selected_machine_id": {"value": {"id_from": "machines"}, "allow_none": True, "none_means": "Keine nächste Maschine ausgewählt."},
})

POSITION_FIELDS = {"x": float, "y": float, "z": float}
CURRENT_JOB_FIELDS = {
    "current_job_summary": {"value": JOB_SUMMARY_FIELDS, "allow_none": True, "none_means": "Objekt hat aktuell keinen Job."},
    "current_job_id": {"value": {"id_from": "objects"}, "allow_none": True, "none_means": "Objekt hat aktuell keinen Job."},
    "current_job_queue_priority": {"value": float, "allow_none": True, "none_means": "Objekt hat aktuell keinen Job."},
    "current_job_processing_state": {"value": {"id_from": "products", "special_values": ("unconfigured", "defect")}, "allow_none": True, "none_means": "Objekt hat aktuell keinen Job."},
    "current_job_general_state": {"value": GENERAL_STATES, "allow_none": True, "none_means": "Objekt hat aktuell keinen Job."},
    "next_operation_id": {"value": {"id_from": "operations"}, "allow_none": True, "none_means": "Keine nächste Operation für den aktuellen Job ausgewählt."},
    "next_machine_id": {"value": {"id_from": "machines"}, "allow_none": True, "none_means": "Keine nächste Maschine für den aktuellen Job ausgewählt."},
}


ROBOT_FIELDS = merge_fields(COMMON_OBJECT_FIELDS, POSITION_FIELDS, CURRENT_JOB_FIELDS, {
    "storage_in_time": float,
    "storage_out_time": float,
    "move_state": ROBOT_MOVE_STATES,
    "load_state": ("empty", "loaded"),
    "is_loaded": bool,
    "is_empty": bool,
    "is_moving": bool,
    "movement_speed": float,
    "movement_speed_multiplier": float,
    "effective_movement_speed": float,
    "current_job_defect_operation_id": {"value": {"id_from": "operations"}, "allow_none": True, "none_means": "Kein Job oder keine defektverursachende Operation registriert."},
    "current_job_defect_machine_id": {"value": {"id_from": "machines"}, "allow_none": True, "none_means": "Kein Job oder keine defektverursachende Maschine registriert."},
    "current_job_selected_operation_id": {"value": {"id_from": "operations"}, "allow_none": True, "none_means": "Kein Job oder keine nächste Operation ausgewählt."},
    "current_job_selected_machine_id": {"value": {"id_from": "machines"}, "allow_none": True, "none_means": "Kein Job oder keine nächste Maschine ausgewählt."},
    "store_positions_by_id": {"keys_from": "stores", "values": POSITION_FIELDS, "max_length": "max_stores"},
})

# Die verschachtelte Store-Beobachtung verweist auf denselben kanonischen Store.
# Seine vollständigen 13 Felder werden in der Store-Tabelle kodiert.
CORRIDOR_STORAGE_FIELDS = {
    "corridor_index": float,
    "corridor_id": {"id_from": "corridors"},
    "main": {"id_from": "stores"},
    "left": {"id_from": "stores"},
    "right": {"id_from": "stores"},
}
MAIN_ROBOT_FIELDS = merge_fields(ROBOT_FIELDS, {
    "layout_id": {"id_from": "layouts"},
    "scenario_id": {"id_from": "scenarios"},
    "next_corridor_index": {"value": float, "allow_none": True, "none_means": "Keine nächste Maschine mit Zielkorridor ausgewählt."},
    "next_corridor_id": {"value": {"id_from": "corridors"}, "allow_none": True, "none_means": "Keine nächste Maschine mit Zielkorridor ausgewählt."},
    "next_machine_side": {"value": ("left", "right"), "allow_none": True, "none_means": "Keine nächste Maschine mit Korridorseite ausgewählt."},
    "start_store_id": {"id_from": "stores"},
    "end_store_id": {"id_from": "stores"},
    "start_storage": {"id_from": "stores"},
    "end_storage": {"id_from": "stores"},
    "corridor_storages": {"items": CORRIDOR_STORAGE_FIELDS, "max_length": "max_corridors"},
})
MACHINE_STORAGE_FIELDS = {
    "machine_index": float,
    "machine_name": {"id_from": "machines"},
    "sim_machine_id": {"id_from": "objects"},
    "input": {"id_from": "stores"},
    "output": {"id_from": "stores"},
}
CORRIDOR_ROBOT_FIELDS = merge_fields(ROBOT_FIELDS, {
    "robot_name": {"id_from": "robot_names"},
    "corridor_id": {"id_from": "corridors"},
    "direction": ("left", "right"),
    "machine_names": {"items": {"id_from": "machines"}, "max_length": "max_config_machines"},
    "next_machine_index": {"value": float, "allow_none": True, "none_means": "Keine nächste Maschine im eigenen Korridorarm ausgewählt."},
    "next_machine_in_arm_side": bool,
    "next_machine_same_corridor": bool,
    "store_in_id": {"id_from": "stores"},
    "store_other_arm_input_id": {"id_from": "stores"},
    "store_main_id": {"id_from": "stores"},
    "sim_corridor_store_arm_input": {"id_from": "stores"},
    "sim_corridor_store_other_arm_input": {"id_from": "stores"},
    "sim_corridor_store_main": {"id_from": "stores"},
    "machine_storages": {"items": MACHINE_STORAGE_FIELDS, "max_length": "max_config_machines"},
})
MACHINE_FIELDS = merge_fields(COMMON_OBJECT_FIELDS, CURRENT_JOB_FIELDS, {
    "machine_name": {"id_from": "machines"},
    "machine_type_id": {"id_from": "machine_types"},
    "corridor_id": {"id_from": "corridors"},
    "left": bool,
    "state": MACHINE_STATES,
    "processing_speed_factor": float,
    "processing_variation": float,
    "defect_probability": float,
    "is_idle": bool,
    "has_current_job": bool,
    "can_process_current_job": bool,
    "mounted_tool_type_id": {"value": {"id_from": "tools"}, "allow_none": True, "none_means": "Kein reguläres Werkzeug montiert."},
    "dummy_tool_mounted": bool,
    "tool_type_names": {"items": {"id_from": "tools"}, "max_length": "max_tools"},
    "remaining_life_units_by_tool": {"keys_from": "tools", "values": float, "max_length": "max_tools"},
    "next_machine_is_this_machine": {"value": bool, "allow_none": True, "none_means": "Keine nächste Maschine für den aktuellen Job ausgewählt."},
    "required_tool_type_id": {"value": {"id_from": "tools"}, "allow_none": True, "none_means": "Keine nächste Operation ausgewählt; kein Werkzeugbedarf bestimmt."},
    "required_tool_mount_time": {"value": float, "allow_none": True, "none_means": "Kein Werkzeugbedarf für eine nächste Operation bestimmt."},
    "required_tool_unmount_time": {"value": float, "allow_none": True, "none_means": "Kein Werkzeugbedarf für eine nächste Operation bestimmt."},
    "consumed_life_units": {"value": float, "allow_none": True, "none_means": "Keine nächste Operation ausgewählt; kein Werkzeugverbrauch bestimmt."},
    "remaining_life_units_before_operation": {"value": float, "allow_none": True, "none_means": "Kein Werkzeugbedarf für eine nächste Operation bestimmt."},
    "required_tool_total_life_units": {"value": float, "allow_none": True, "none_means": "Kein Werkzeugbedarf für eine nächste Operation bestimmt."},
    "has_enough_tool_life": {"value": bool, "allow_none": True, "none_means": "Kein Werkzeugbedarf für eine nächste Operation bestimmt."},
    "needs_tool_change": {"value": bool, "allow_none": True, "none_means": "Kein Werkzeugbedarf für eine nächste Operation bestimmt."},
    "input_storage": {"id_from": "stores"},
    "output_storage": {"id_from": "stores"},
})
OBJECT_FIELDS_BY_TYPE = {
    "order_job": JOB_FIELDS,
    "main_robot": MAIN_ROBOT_FIELDS,
    "corridor_arm_robot": CORRIDOR_ROBOT_FIELDS,
    "machine": MACHINE_FIELDS,
}
# Die gemeinsame Tabelle enthält auch Felder anderer Objekttypen. Die zum
# tatsächlichen Typ gehörenden Pflichtfelder prüft OBJECT_FIELDS_BY_TYPE.
OBJECT_FIELDS = {}
for name, descriptor in merge_fields(JOB_FIELDS, MAIN_ROBOT_FIELDS, CORRIDOR_ROBOT_FIELDS, MACHINE_FIELDS).items():
    OBJECT_FIELDS[name] = {
        "value": descriptor,
        "allow_missing": True,
        "missing_means": "Feld gehört nicht zum Typ dieser Objektzeile.",
    }


CONFIGURATION_MAXIMA_FIELDS = {}
for name, descriptor in {
    "operation_duration": float,
    "operation_tool_consumption": float,
    "product_weight": float,
    "product_volume": float,
}.items():
    CONFIGURATION_MAXIMA_FIELDS[name] = {
        "value": descriptor,
        "allow_missing": True,
        "missing_means": "Für diese Maximalwertbildung sind keine Produkte beziehungsweise Operationen konfiguriert.",
    }




PRODUCT_FIELDS = {
    "product_type_id": {"id_from": "products"},
    "length": float, "width": float, "depth": float, "weight": float,
}
OPERATION_FIELDS = {
    "operation_id": {"id_from": "operations"},
    "duration": float,
    "consumed_life_units": float,
    "machine_type_id": {"id_from": "machine_types"},
    "tool_type_id": {"id_from": "tools"},
    "consumes_product_type_id": {"id_from": "products"},
    "produces_product_type_id": {"id_from": "products"},
}
CONFIGURED_MACHINE_FIELDS = {
    "machine_id": {"id_from": "machines"},
    "machine_type_id": {"id_from": "machine_types"},
    "corridor_id": {"id_from": "corridors"},
    "layout_id": {"id_from": "layouts"},
    "left": bool,
    "input_storage_capacity": float,
    "output_storage_capacity": float,
    "defect_probability": {"value": float, "allow_none": True, "none_means": "Wahrscheinlichkeit wird pro Maschine und Simulations-Seed automatisch bestimmt."},
    "dummy_tool_mount_time": float,
    "dummy_tool_unmount_time": float,
    "tool_type_ids": {"items": {"id_from": "tools"}, "max_length": "max_tools"},
}
TOOL_FIELDS = {
    "tool_type_id": {"id_from": "tools"},
    "mount_time": float, "unmount_time": float, "total_life_units": float,
}
CORRIDOR_FIELDS = {
    "corridor_id": {"id_from": "corridors"},
    "layout_id": {"id_from": "layouts"},
    "storage_capacity": float,
    "storage_out_time": float,
    "storage_in_time": float,
    "machine_ids": {"items": {"id_from": "machines"}, "max_length": "max_config_machines"},
}
LAYOUT_FIELDS = {
    "layout_id": {"id_from": "layouts"},
    "storage_capacity": float,
    "storage_out_time": float,
    "storage_in_time": float,
    "corridor_ids": {"items": {"id_from": "corridors"}, "max_length": "max_corridors"},
}
ORDER_FIELDS = {
    "order_id": {"id_from": "orders"},
    "scenario_id": {"id_from": "scenarios"},
    "product_type_id": {"id_from": "products"},
    "quantity": float,
    "earliest_start_time": float,
    "latest_end_time": float,
}
SCENARIO_FIELDS = {
    "scenario_id": {"id_from": "scenarios"},
    "order_ids": {"items": {"id_from": "orders"}, "max_length": "max_orders"},
}





CONFIGURATION_TABLES = {
    "products": {"source": "product_types_by_id", "id_field": "product_type_id", "capacity": "max_products", "fields": PRODUCT_FIELDS},
    "operations": {"source": "operations_by_id", "id_field": "operation_id", "capacity": "max_operations", "fields": OPERATION_FIELDS},
    "machines": {"source": "machines_by_id", "id_field": "machine_id", "capacity": "max_config_machines", "fields": CONFIGURED_MACHINE_FIELDS},
    "tools": {"source": "tools_by_id", "id_field": "tool_type_id", "capacity": "max_tools", "fields": TOOL_FIELDS},
    "corridors": {"source": "corridors_by_id", "id_field": "corridor_id", "capacity": "max_corridors", "fields": CORRIDOR_FIELDS},
    "layouts": {"source": "layouts_by_id", "id_field": "layout_id", "capacity": "max_layouts", "fields": LAYOUT_FIELDS},
    "orders": {"source": "orders_by_id", "id_field": "order_id", "capacity": "max_orders", "fields": ORDER_FIELDS},
    "scenarios": {"source": "scenarios_by_id", "id_field": "scenario_id", "capacity": "max_scenarios", "fields": SCENARIO_FIELDS},
}

# Verbindet die Maschinenkonfiguration in machines mit dem aktuellen Zustand in objects.
# Die Konfiguration bleibt während eines Laufs gleich; der Zustand kann sich verändern.
# Beispiel aus Example 5, vor der Zahlenkodierung; jeweils nur einige Felder einer Zeile:
# Konfigurationszeile in machines:
# {
#     "machine_id": "Near basic",
#     "input_storage_capacity": 2,
#     "output_storage_capacity": 2,
# }
# Zugehörige Zustandszeile in objects, hier beispielhaft wartend und ohne Job:
# {
#     "machine_name": "Near basic",
#     "state": "waiting",
#     "current_job_id": None,
# }
# machines.machine_id und objects.machine_name enthalten beide "Near basic".
# Die gleiche Maschinenkennung verbindet beide Datensätze derselben Maschine.
# Der Alias ergänzt dafür die Fundstelle objects.machine_name; er bezeichnet keine Route.
REFERENCE_ALIASES = {
    "machines": [{"table": "objects", "field": "machine_name"}],
}


# Vereinigungsmenge der tatsächlich erzeugten Payload-Felder. Fehlend bleibt
# von einem ausdrücklich vorhandenen None oder False unterscheidbar.
RAW_PAYLOAD_FIELDS = {
    "target_type": TARGET_TYPES,
    "target_store_id": {"id_from": "stores"},
    "selected_job_id": {"id_from": "objects"},
    "queue_priority": float,
    "storage_in_time": float,
    "storage_out_time": float,
    "selected_operation_id": {"value": {"id_from": "operations"}, "allow_none": True, "none_means": "Ausschuss oder Herabstufung löscht die bisherige Operation."},
    "selected_machine_id": {"value": {"id_from": "machines"}, "allow_none": True, "none_means": "Ausschuss oder Herabstufung löscht die bisherige Maschine."},
    "processing_state": {"id_from": "products", "special_values": ("unconfigured", "defect")},
    "defect_recovery_strategy": RECOVERY_STRATEGIES,
    "general_state": GENERAL_STATES,
    "downgraded": bool,
    "downgrade_product_type_id": {"id_from": "products"},
    "due_state": DUE_STATES,
    "finish_process": bool,
    "release_time": float,
    "released": bool,
    "sim_corridor_id": {"id_from": "corridors"},
    "corridor_index": float,
    "sim_machine_id": {"id_from": "objects"},
    "machine_index": float,
    "operation_id": {"id_from": "operations"},
    "planned_machine_id": {"id_from": "machines"},
    "tool_type_id": {"id_from": "tools"},
    "total_life_units": float,
    "consumed_life_units": float,
    "remaining_life_units_before_operation": float,
    "tool_setup_action": TOOL_SETUP_ACTIONS,
}
PAYLOAD_FIELDS = {}
for name, descriptor in RAW_PAYLOAD_FIELDS.items():
    PAYLOAD_FIELDS[name] = {
        "value": descriptor,
        "allow_missing": True,
        "missing_means": "Dieses Payload-Feld wird für diese Aktion nicht verwendet.",
    }
ACTION_FIELDS = {
    "action_type": ACTION_TYPES,
    "payload": PAYLOAD_FIELDS,
}
# Pflichtfelder hängen von der tatsächlich angebotenen Aktion ab. Eine
# Warteaktion benötigt keine Payload-Werte; eine Freigabe dagegen schon.
ACTION_REQUIRED_PAYLOAD_FIELDS = {
    "release_job": ("processing_state", "release_time", "target_store_id", "released"),
    "complete_job": ("due_state", "finish_process"),
    "job_rework_on_alternative_machine": (
        "selected_operation_id", "selected_machine_id", "processing_state", "defect_recovery_strategy",
    ),
    "job_rework_on_defect_machine": (
        "selected_operation_id", "selected_machine_id", "processing_state", "defect_recovery_strategy",
    ),
    "job_scrap": ("selected_operation_id", "selected_machine_id", "general_state", "defect_recovery_strategy"),
    "downgrade_product": (
        "selected_operation_id", "selected_machine_id", "processing_state", "general_state",
        "downgraded", "downgrade_product_type_id", "defect_recovery_strategy",
    ),
    "pick_main_robot": ("target_type", "target_store_id", "selected_job_id", "queue_priority", "storage_out_time"),
    "pick_corridor_arm_robot": ("target_type", "target_store_id", "selected_job_id", "queue_priority"),
    "pick_machine_job": ("target_store_id", "selected_job_id", "queue_priority"),
    "place_main_robot": ("target_type", "target_store_id", "storage_in_time"),
    "place_corridor_arm_robot": ("target_type", "target_store_id"),
    "process_machine_job": (
        "operation_id", "planned_machine_id", "tool_type_id", "total_life_units",
        "consumed_life_units", "remaining_life_units_before_operation", "tool_setup_action", "target_store_id",
    ),
    "wait_job": (), "wait_main_robot": (), "wait_corridor_arm_robot": (), "wait_machine": (),
}
# Zusätzliche Pflichtfelder hängen bei Transportaktionen vom konkreten Ziel ab.
ACTION_REQUIRED_TARGET_PAYLOAD_FIELDS = {
    "pick_main_robot": {
        "sim_corridor_store_main": ("sim_corridor_id", "corridor_index"),
    },
    "pick_corridor_arm_robot": {
        "sim_corridor_store_arm_input": ("storage_out_time",),
        "machine_output_storage": ("sim_machine_id", "machine_index"),
    },
    "place_main_robot": {
        "sim_corridor_store_arm_input": (
            "selected_operation_id", "selected_machine_id", "sim_corridor_id",
        ),
    },
    "place_corridor_arm_robot": {
        "machine_input_storage": (
            "selected_operation_id", "selected_machine_id", "sim_machine_id",
        ),
        "sim_corridor_store_other_arm_input": (
            "selected_operation_id", "selected_machine_id", "storage_in_time",
        ),
        # Fertige, herabgestufte und Ausschussjobs brauchen hier keine nächste Route.
        "sim_corridor_store_main": ("storage_in_time",),
    },
}
SELECTED_ACTION_FIELDS = merge_fields({"target_id": {"id_from": "objects"}}, ACTION_FIELDS)
CONTEXT_FIELDS = {
    "time": float,
    "current_object_id": {"value": {"id_from": "objects"}, "allow_none": True, "none_means": "Reiner Snapshot ohne aktuelle Aktionsentscheidung."},
    # Welche Objekte den Snapshot ausgelöst haben; mehrfach gemeldete
    # technische Ereignisse desselben Absenders sind keine weiteren Objekte.
    "policy_trigger_sender_ids": {"value": {"members_from": "objects", "max_length": "max_entities"}, "allow_missing": True, "missing_means": "Für diesen Snapshot wurden keine auslösenden Objekte mitgeliefert."},
}

# Diese Felder steuern Versionierung/Zustellung, nicht die Produktion. Nur
# diese ausdrücklich benannten technischen Snapshot-Felder werden ausgelassen.
TECHNICAL_SNAPSHOT_FIELDS = {
    "state_version": "Gültigkeitsprüfung einer Entscheidung durch die Bridge",
    "policy_trigger_event_ids": "Fortlaufende technische Ereigniskennungen",
}
SNAPSHOT_FIELD_NAMES = (
    "time", "state_version", "simulation_object_states_by_id", "configuration_model",
    "policy_trigger_event_ids", "policy_trigger_sender_ids", "remaining_routes_by_job_id",
)
