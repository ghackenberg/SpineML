"""Bildet die fachliche PolicyObservation nach ihrem Quellschema als Zahlen ab."""

from collections.abc import Mapping
from numbers import Integral

from gymnasium import spaces
import numpy as np

from ....Configuration import (
    OPERATION_TYPES, PRODUCT_TYPES, TOOL_TYPES, MACHINES, CORRIDORS, LAYOUTS, ORDERS, SCENARIOS,
)
from ....SimulationInterface.PolicyInterface import ConfigurationObjectObserver, PolicyObservation
from ...ActionGeneration.SpineActionGenerator import SpineActionGenerator
from .FieldEncoder import FieldEncoder
from .ObservationSchema import (
    ACTION_FIELDS, SELECTED_ACTION_FIELDS, ACTION_REQUIRED_PAYLOAD_FIELDS,
    ACTION_REQUIRED_TARGET_PAYLOAD_FIELDS,
    CONTEXT_FIELDS, OBJECT_FIELDS, OBJECT_FIELDS_BY_TYPE, STORE_FIELDS,
    CONFIGURATION_TABLES, CONFIGURATION_MAXIMA_FIELDS,
    SNAPSHOT_FIELD_NAMES, REFERENCE_ALIASES, ROUTE_FIELDS, ROUTE_ROW_FIELDS,
)
from .RLSimulationPolicy import DecisionRequest


CAPACITY_NAMES = (
    "max_actions", "max_entities", "max_stores", "max_operations", "max_products",
    "max_tools", "max_config_machines", "max_corridors", "max_layouts",
    "max_orders", "max_scenarios", "max_jobs", "max_routes", "max_route_steps",
)


def _configuration_count(items):
    names = set()
    for item in items:
        names.add(item.name)
    return len(names)


def _route_capacities(layout, scenario):

    model = ConfigurationObjectObserver.build_policy_configuration_model(
        PRODUCT_TYPES, OPERATION_TYPES, MACHINES, TOOL_TYPES, CORRIDORS, LAYOUTS, ORDERS, SCENARIOS,
    )

    generator = SpineActionGenerator()
    machine_choices = {}

    for operation_id, operation in model["operations_by_id"].items():
        choices = 0
        for machine in model["machines_by_id"].values():
            if (machine["layout_id"] == layout.name
                    and machine["machine_type_id"] == operation["machine_type_id"]
                    and operation["tool_type_id"] in machine["tool_type_ids"]):
                choices += 1
        machine_choices[operation_id] = choices


    capacity = 0
    longest = 0
    maxima_by_target = {}


    for order in scenario.orders:

        if order.quantity == 0:
            continue

        target = order.product_type.name

        if target not in maxima_by_target:


            maximum = 0

            # Vor der Freigabe werden alle technisch möglichen Startprodukte
            # gemeinsam gezeigt, nicht nur die Folgen eines einzelnen Starts.
            initial_routes = 0
            for start_product in generator.release_start_products(target, layout.name, model):
                for sequence in generator.calculate_operation_sequences_between(start_product, target, model):
                    combinations = 1
                    for operation_id in sequence:
                        combinations *= machine_choices[operation_id]
                    if sequence:
                        initial_routes += combinations
                        if combinations:
                            longest = max(longest, len(sequence))
            maximum = max(maximum, initial_routes)


            for product_id in model["product_types_by_id"]:
                sequences = generator.calculate_operation_sequences_between(product_id, target, model)
                route_count = 0

                for operation_sequence in sequences:
                    if not operation_sequence:
                        continue
                    combinations = 1
                    for operation_id in operation_sequence:

                        combinations *= machine_choices[operation_id]

                    route_count += combinations


                    if combinations:
                        longest = max(longest, len(operation_sequence))


                maximum = max(maximum, route_count)


            for operation_id, operation in model["operations_by_id"].items():
                first_choices = machine_choices[operation_id]

                if not first_choices:
                    continue


                suffixes = generator.calculate_operation_sequences_between(
                    operation["produces_product_type_id"], target, model,
                )


                route_count = 0

                for suffix in suffixes:
                    combinations = first_choices
                    for suffix_operation in suffix:
                        combinations *= machine_choices[suffix_operation]
                    route_count += combinations
                    if combinations:
                        longest = max(longest, len(suffix) + 1)


                maximum = max(maximum, route_count)


            maxima_by_target[target] = maximum

        capacity += order.quantity * maxima_by_target[target]


    return capacity, longest


def _action_capacity(job_count, route_pairs, machine_count, start_product_count=1):

    action_limits = {


        "release_job": max(1, start_product_count),
        "wait_job": 1,
        "complete_job": 1,


        "job_rework_on_alternative_machine": max(0, machine_count - 1),
        "job_rework_on_defect_machine": min(1, machine_count),


        "job_scrap": 1,
        "downgrade_product": 1,
        "pick_main_robot": job_count,
        "place_main_robot": max(1, route_pairs),
        "wait_main_robot": 1,
        "pick_corridor_arm_robot": job_count,
        "place_corridor_arm_robot": max(1, route_pairs),
        "wait_corridor_arm_robot": 1,
        "pick_machine_job": job_count,
        "process_machine_job": 1,
        "wait_machine": 1,
    }

    action_groups = (
        ("release_job", "wait_job"),
        ("wait_job",),
        ("complete_job",),
        ("job_scrap",),
        (
            "job_rework_on_alternative_machine", "job_rework_on_defect_machine",
            "downgrade_product", "wait_job",
        ),
        ("pick_main_robot", "wait_main_robot"),
        ("place_main_robot", "wait_main_robot"),
        ("pick_corridor_arm_robot", "wait_corridor_arm_robot"),
        ("place_corridor_arm_robot", "wait_corridor_arm_robot"),
        ("pick_machine_job", "wait_machine"),
        ("process_machine_job",),
        ("wait_machine",),
    )


    maximum = 0
    for group in action_groups:
        candidate_count = 0
        for action_type in group:
            candidate_count += action_limits[action_type]
        maximum = max(maximum, candidate_count)
    return maximum


def observation_capacities(layout, scenario):

    job_count = 0

    for order in scenario.orders:
        job_count += order.quantity


    machines = []
    robot_count = 1

    for corridor in layout.corridors:
        machines.extend(corridor.machines_left)
        machines.extend(corridor.machines_right)


        robot_count += bool(corridor.machines_left) + bool(corridor.machines_right)


    operations = {}
    for operation in OPERATION_TYPES:
        operations[operation.name] = operation


    route_pairs = 0

    for machine in machines:

        allowed_tools = set()

        for tool in machine.tool_types:
            allowed_tools.add(tool.name)

        for operation in operations.values():
            if operation.machine_type.name == machine.machine_type.name and operation.tool_type.name in allowed_tools:
                route_pairs += 1


    max_routes, max_route_steps = _route_capacities(layout, scenario)

    model = ConfigurationObjectObserver.build_policy_configuration_model(
        PRODUCT_TYPES, OPERATION_TYPES, MACHINES, TOOL_TYPES, CORRIDORS, LAYOUTS, ORDERS, SCENARIOS,
    )
    generator = SpineActionGenerator()
    start_product_count = max((len(generator.release_start_products(order.product_type.name, layout.name, model))
                               for order in scenario.orders if order.quantity > 0), default=1)


    return {
        "max_actions": _action_capacity(job_count, route_pairs, len(machines), start_product_count),

        "max_entities": job_count + len(machines) + robot_count,

        "max_jobs": job_count,

        "max_routes": max_routes,

        "max_route_steps": max_route_steps,

        "max_stores": 2 + 3 * len(layout.corridors) + 2 * len(machines),

        "max_operations": len(operations),
        "max_products": _configuration_count(PRODUCT_TYPES),
        "max_tools": _configuration_count(TOOL_TYPES),
        "max_config_machines": _configuration_count(MACHINES),
        "max_corridors": _configuration_count(CORRIDORS),
        "max_layouts": _configuration_count(LAYOUTS),
        "max_orders": _configuration_count(ORDERS),
        "max_scenarios": _configuration_count(SCENARIOS),
    }


def _schema_for_storage(value):
    """Macht die Feldbeschreibung speicherbar: float/bool als Text, Tupel als Listen."""
    if value is float:
        return "float"
    if value is bool:
        return "bool"
    if isinstance(value, dict):
        result = {}
        for name, child in value.items():
            result[name] = _schema_for_storage(child)
        return result
    if isinstance(value, (list, tuple)):
        result = []
        for child in value:
            result.append(_schema_for_storage(child))
        return result
    return value


def observation_schema():
    tables = {
        "objects": OBJECT_FIELDS,
        "stores": STORE_FIELDS,
    }
    for name, description in CONFIGURATION_TABLES.items():
        tables[name] = description["fields"]
    tables["configuration_maxima"] = CONFIGURATION_MAXIMA_FIELDS
    tables["selected_actions"] = SELECTED_ACTION_FIELDS
    tables["routes"] = ROUTE_ROW_FIELDS

    entities = {}
    for name, fields in tables.items():
        entities[name] = fields
        entities[name + "_mask"] = bool

    return _schema_for_storage({
        "context": CONTEXT_FIELDS,
        "entities": entities,
        "candidates": {"features": ACTION_FIELDS, "mask": bool},
    })


class RLObservationEncoder:
    def __init__(
        self, max_actions, max_entities, *, max_stores, max_operations, max_products,
        max_tools, max_config_machines, max_corridors, max_layouts=1,
        max_orders, max_scenarios=1, max_jobs, max_routes, max_route_steps,
    ):
        capacities = {


            "max_actions": max_actions,

            "max_entities": max_entities,

            "max_stores": max_stores, "max_operations": max_operations,
            "max_products": max_products, "max_tools": max_tools,
            "max_config_machines": max_config_machines, "max_corridors": max_corridors,
            "max_layouts": max_layouts, "max_orders": max_orders,
            "max_scenarios": max_scenarios, "max_jobs": max_jobs,


            "max_routes": max_routes, "max_route_steps": max_route_steps,
        }


        for name, value in capacities.items():


            if name == 'max_actions':
                minimum = 1
            else:
                minimum = 0
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} muss eine ganze Zahl ab {minimum} sein.")


        self.capacities = capacities
        self.max_actions = int(max_actions)
        self.max_entities = int(max_entities)


        # Dictionary mit Tabellenbeschreibungen, noch ohne tatsächliche Zustandsdaten.
        # Schematisches Beispiel mit frei gewählten Kapazitäten:
        # self.tables = {
        #     "objects": {
        #         "capacity": 43,
        #         "id_field": "object_id",
        #         "fields": OBJECT_FIELDS,
        #     },
        #     "stores": {
        #         "capacity": 35,
        #         "id_field": "store_id",
        #         "fields": {
        #             "store_id": {"id_from": "stores"},
        #             "count": float,
        #             "capacity": float,
        #             "available_capacity": float,
        #             "is_empty": bool,
        #             "has_items": bool,
        #             "has_capacity": bool,
        #             "job_summaries": {"items": JOB_SUMMARY_FIELDS, "max_length": "max_jobs"},
        #             "job_ids": {"items": {"id_from": "objects"}, "max_length": "max_jobs"},
        #             "job_queue_priorities": {"items": float, "max_length": "max_jobs"},
        #             "job_processing_states": {
        #                 "items": {"id_from": "products", "special_values": ("unconfigured", "defect")},
        #                 "max_length": "max_jobs",
        #             },
        #             "job_general_states": {"items": GENERAL_STATES, "max_length": "max_jobs"},
        #             "job_due_states": {
        #                 "items": {
        #                     "value": DUE_STATES,
        #                     "allow_none": True,
        #                     "none_means": "Terminstatus des Jobs noch nicht gesetzt.",
        #                 },
        #                 "max_length": "max_jobs",
        #             },
        #         },
        #     },
        #     # Weitere Tabellenbeschreibungen ...
        # }
        self.tables = {

            "objects": {"capacity": max_entities, "id_field": "object_id", "fields": OBJECT_FIELDS},


            "stores": {"capacity": max_stores, "id_field": "store_id", "fields": STORE_FIELDS},
        }


        for name, description in CONFIGURATION_TABLES.items():
            self.tables[name] = {


                "capacity": capacities[description["capacity"]],
                "id_field": description["id_field"], "fields": description["fields"],
            }


        self.tables["configuration_maxima"] = {


            "capacity": 1, "id_field": None, "fields": CONFIGURATION_MAXIMA_FIELDS,
        }


        self.tables["selected_actions"] = {
            "capacity": max_entities, "id_field": None, "fields": SELECTED_ACTION_FIELDS,
        }


        self.tables["routes"] = {
            "capacity": max_routes, "id_field": None, "fields": ROUTE_ROW_FIELDS,
        }


        # Erstellt ein FieldEncoder-Objekt und speichert es in self.fields; es merkt sich capacities und kodiert später einzelne Feldwerte.
        self.fields = FieldEncoder(capacities)


        self.context_schema = CONTEXT_FIELDS

        self.candidate_schema = ACTION_FIELDS


        self.field_names = {
            "context": self.fields.columns(self.context_schema),
            "candidates": self.fields.columns(self.candidate_schema),
        }

        for name, table in self.tables.items():
            self.field_names[name] = self.fields.columns(table["fields"])


        self.context_size = len(self.field_names["context"])

        self.candidate_feature_size = len(self.field_names["candidates"])

        self.entity_feature_size = len(self.field_names["objects"])
        self.network_schema = self._network_schema()


    # Beschreibt für das Netz, welche Maske zu jeder Tabelle gehört und welche Kennungsfelder
    # im Kontext oder in Kandidaten auf welche Kennungsspalten der Entitätstabellen verweisen.
    # Enthält Namen und Spaltenpositionen, keine tatsächlichen Objektkennungen oder Zustandswerte.
    # Schematische Rückgabe, gekürzt; Spaltenpositionen beginnen bei 0:
    # result = {
    #     "tables": {
    #         "objects": {"mask": "objects_mask"},
    #         "stores": {"mask": "stores_mask"},
    #         "machines": {"mask": "machines_mask"},
    #         # Weitere Tabellen ...
    #     },
    #     "context_references": [
    #         {
    #             "column": 9,
    #             "table": "objects",
    #             "target_column": 10,
    #         },
    #         # Weitere Verbindungen ...
    #     ],
    #     "candidate_references": [
    #         {
    #             "column": 57,
    #             "table": "machines",
    #             "target_column": 4,
    #         },
    #         # Weitere Verbindungen ...
    #     ],
    # }
    # Beispiel: Kontextplatz 9 enthält current_object_id.value; objects-Spalte 10 enthält object_id.value.
    # Das zurückgegebene Dictionary wird im Konstruktor als self.network_schema gespeichert.
    def _network_schema(self):


        targets = {}
        tables = {}


        for name, table in self.tables.items():

            tables[name] = {"mask": name + "_mask"}


            if table["id_field"] is not None:
                column = self.field_names[name].index(table["id_field"] + ".value")
                targets[name] = [(name, column)]


        for registry, aliases in REFERENCE_ALIASES.items():
            for alias in aliases:
                table = alias["table"]
                column = self.field_names[table].index(alias["field"] + ".value")
                targets[registry].append((table, column))


        result = {"tables": tables}


        for name, schema in (("context", self.context_schema), ("candidate", self.candidate_schema)):
            references = []
            if name == "context":
                table_name = "context"
            else:
                table_name = "candidates"
            columns = self.field_names[table_name]
            for field_name, registry in self.fields.references(schema):
                for target_table, target_column in targets.get(registry, ()):
                    references.append({
                        "column": columns.index(field_name), "table": target_table,
                        "target_column": target_column,
                    })
            result[name + "_references"] = references

        return result

    def empty_observation(self):
        entities = {}
        for name, table in self.tables.items():

            entities[name] = np.zeros((table["capacity"], len(self.field_names[name])), np.float32)

            entities[name + "_mask"] = np.zeros(table["capacity"], np.int8)
        return {
            "context": np.zeros(self.context_size, np.float32),
            "entities": entities,
            "candidates": {
                "features": np.zeros((self.max_actions, self.candidate_feature_size), np.float32),
                "mask": np.zeros(self.max_actions, np.int8),
            },
        }

    def observation_space(self):
        entities = {}
        for name, table in self.tables.items():
            capacity = int(table["capacity"])


            # Speichert die Beschreibung einer 2D-Matrix, noch keine tatsächlichen Zustandsdaten.
            # Zeilenanzahl: capacity; Spaltenanzahl: len(self.field_names[name]).
            # Jeder Wert darf zwischen -1 und 1 einschließlich der Grenzen liegen; Datentyp: np.float32.


            entities[name] = spaces.Box(
                -1.0, 1.0, (capacity, len(self.field_names[name])), np.float32,
            )


            if capacity == 0:


                entities[name + "_mask"] = spaces.Box(0, 1, (0,), np.int8)
            else:


                entities[name + "_mask"] = spaces.MultiBinary((capacity,))


        return spaces.Dict({
            "context": spaces.Box(-1.0, 1.0, (self.context_size,), np.float32),

            "entities": spaces.Dict(entities),


            "candidates": spaces.Dict({
                "features": spaces.Box(
                    -1.0, 1.0, (self.max_actions, self.candidate_feature_size), np.float32,
                ),


                "mask": spaces.MultiBinary((self.max_actions,)),
            }),
        })

    def _collect_stores(self, value, stores):
        if isinstance(value, Mapping):
            if "store_id" in value:
                self.fields.check_fields(value, STORE_FIELDS, "store")
                store_id = value["store_id"]
                if store_id in stores and stores[store_id] != value:
                    raise ValueError(f"Widersprüchliche Beobachtungen für Store {store_id!r}.")
                stores[store_id] = value
            for child in value.values():
                self._collect_stores(child, stores)
        elif isinstance(value, (list, tuple)):
            for child in value:
                self._collect_stores(child, stores)


    def _initialize_registries(self, rows):
        registries = {}


        for name, table in self.tables.items():
            if table["id_field"] is not None:
                registries[name] = set(rows[name])


        registries["machine_types"] = set()
        for table_name in ("machines", "operations"):
            for item in rows[table_name].values():
                registries["machine_types"].add(item["machine_type_id"])


        registries["robot_names"] = set()
        for object_id, state in rows["objects"].items():
            if state["object_type"] == "main_robot":
                registries["robot_names"].add(object_id)
            elif state["object_type"] == "corridor_arm_robot":
                registries["robot_names"].add(state["robot_name"])


        registries["locations"] = set(rows["stores"])
        registries["locations"].add("start_storage")
        for name in registries["robot_names"] | registries["machines"]:
            registries["locations"].add(name + ":loaded")
        for state in rows["objects"].values():
            if state.get("location") is not None:
                registries["locations"].add(state["location"])


        for name, values in registries.items():
            catalog = {}
            for index, value in enumerate(sorted(values)):
                catalog[str(value)] = (index + 1) / (len(values) + 1)
            self.fields.registries[name] = catalog


    def _check_object_states(self, objects):
        job_ids = set()


        for object_id, state in objects.items():
            kind = state["object_type"]
            if kind not in OBJECT_FIELDS_BY_TYPE:
                raise ValueError(f"Unbekannter Objekttyp {kind!r}.")
            self.fields.check_fields(state, OBJECT_FIELDS_BY_TYPE[kind], f"objects[{object_id!r}]")
            if kind == "order_job":
                job_ids.add(object_id)
            if kind == "order_job" and state["general_state"] == "defect":
                for name in (
                    "defect_detected_time", "defect_operation_id", "defect_machine_id",
                    "defect_product_state_before", "defect_product_state_target", "defect_severity",
                ):
                    if state[name] is None:
                        raise ValueError(f"Defekter Job {object_id!r} benötigt {name!r}.")
            if kind != "order_job" and state["current_job_id"] is not None:
                for name in (
                    "current_job_summary", "current_job_queue_priority",
                    "current_job_processing_state", "current_job_general_state",
                ):
                    if state[name] is None:
                        raise ValueError(f"Objekt {object_id!r} hat einen Job, aber {name!r} fehlt.")
        return job_ids


    def _remaining_route_rows(self, snapshot, job_ids):
        if "remaining_routes_by_job_id" not in snapshot:
            raise ValueError("Pflichtfeld snapshot.remaining_routes_by_job_id fehlt.")
        routes_by_job = snapshot["remaining_routes_by_job_id"]
        self.fields.check_fields(routes_by_job, job_ids, "remaining_routes_by_job_id")
        if set(routes_by_job) != job_ids:
            raise ValueError("Die Restfolgen müssen für jeden registrierten Job bereitgestellt werden.")
        rows = {}
        for job_id in sorted(routes_by_job):
            routes = routes_by_job[job_id]
            if not isinstance(routes, (list, tuple)):
                raise TypeError(f"Restfolgen für {job_id!r} müssen eine Liste sein.")
            for route in routes:
                self.fields.check_fields(route, ROUTE_FIELDS, f"remaining_routes_by_job_id[{job_id!r}]")
                if (route["remaining_operation_count"] != len(route["operation_sequence"])
                        or route["remaining_machine_count"] != len(route["machine_sequence"])
                        or len(route["operation_sequence"]) != len(route["machine_sequence"])):
                    raise ValueError(f"Unstimmige Restanzahlen oder Folgen für Job {job_id!r}.")
                row = {"job_id": job_id}
                row.update(route)
                rows[len(rows)] = row
        return rows


    def _source_rows(self, request):
        self.fields.check_fields(vars(request), ("observation", "candidates", "selected_actions"), "DecisionRequest")
        self.fields.check_fields(
            vars(request.observation), ("simulation_configuration_snapshot", "current_object_id"), "PolicyObservation",
        )
        snapshot = request.observation.simulation_configuration_snapshot
        self.fields.check_fields(snapshot, SNAPSHOT_FIELD_NAMES, "snapshot")


        model = snapshot["configuration_model"]
        model_fields = {"configuration_maxima"}


        for description in CONFIGURATION_TABLES.values():
            model_fields.add(description["source"])
        self.fields.check_fields(model, model_fields, "configuration_model")
        rows = {"objects": snapshot["simulation_object_states_by_id"], "stores": {}}
        job_ids = self._check_object_states(rows["objects"])
        self._collect_stores(rows["objects"], rows["stores"])
        rows["routes"] = self._remaining_route_rows(snapshot, job_ids)
        for name, description in CONFIGURATION_TABLES.items():
            rows[name] = model[description["source"]]
        rows["configuration_maxima"] = {"configuration": model["configuration_maxima"]}
        rows["selected_actions"] = {}
        for index, action in enumerate(request.selected_actions):
            self.fields.check_fields(vars(action), SELECTED_ACTION_FIELDS, "SelectedObjectAction")
            rows["selected_actions"][index] = {
                "target_id": action.target_id, "action_type": action.action_type, "payload": action.payload,
            }
            self._check_action(rows["selected_actions"][index], f"selected_actions[{index}]", selected=True)
        for index, action in enumerate(request.candidates):
            self._check_action(action, f"candidates[{index}]")
        for name, table in self.tables.items():
            if len(rows[name]) > table["capacity"]:
                raise ValueError(f"Zu viele Zeilen für entities.{name}; nichts wurde abgeschnitten.")
        if not self.fields.registries:
            self._initialize_registries(rows)
        return snapshot, rows


    def _check_action(self, action, field_name, *, selected=False):
        if selected:
            fields = SELECTED_ACTION_FIELDS
        else:
            fields = ACTION_FIELDS
        self.fields.check_fields(action, fields, field_name)
        action_type = action["action_type"]
        if action_type not in ACTION_REQUIRED_PAYLOAD_FIELDS:
            raise ValueError(f"Unbekannter Aktionstyp {action_type!r} in {field_name}.")
        payload = action["payload"]
        self.fields.check_fields(payload, self.candidate_schema["payload"], field_name + ".payload")
        required_fields = ACTION_REQUIRED_PAYLOAD_FIELDS[action_type]
        target_fields = ACTION_REQUIRED_TARGET_PAYLOAD_FIELDS.get(action_type, {})
        required_fields += target_fields.get(payload.get("target_type"), ())
        for name in required_fields:
            if name not in payload:
                raise ValueError(f"Pflichtfeld {name!r} fehlt in {field_name}.payload für {action_type!r}.")
        for name in ("selected_operation_id", "selected_machine_id"):
            if action_type in ("job_scrap", "downgrade_product"):
                if payload[name] is not None:
                    raise ValueError(f"{field_name}.payload.{name} muss bei Ausschuss oder Herabstufung None sein.")
            elif name in payload and payload[name] is None:
                raise ValueError(f"{field_name}.payload.{name} darf nur bei Ausschuss oder Herabstufung None sein.")

    def encode(self, request):
        return self._encode(request, allow_empty_candidates=False)

    def encode_snapshot(self, snapshot):
        return self._encode(DecisionRequest(PolicyObservation(snapshot, None), ()), allow_empty_candidates=True)


    def _encode(self, request, *, allow_empty_candidates):
        if not request.candidates and not allow_empty_candidates:
            raise ValueError("Eine laufende Entscheidung benötigt mindestens einen Kandidaten.")

        if len(request.candidates) > self.max_actions:
            raise ValueError("Zu viele Aktionskandidaten für das gespeicherte Format.")
        if not allow_empty_candidates and request.observation.current_object_id is None:
            raise ValueError("Eine Aktionsentscheidung benötigt die ID des aktuellen Objekts.")

        snapshot, rows = self._source_rows(request)
        result = self.empty_observation()
        context = {"time": snapshot["time"], "current_object_id": request.observation.current_object_id}
        if "policy_trigger_sender_ids" in snapshot:
            context["policy_trigger_sender_ids"] = snapshot["policy_trigger_sender_ids"]


        result["context"] = self.fields.encode(self.context_schema, context, "context")


        for name, table in self.tables.items():
            for index, key in enumerate(sorted(rows[name])):
                source = rows[name][key]
                if table["id_field"] is not None and str(source[table["id_field"]]) != str(key):
                    raise ValueError(f"Dictionary-Schlüssel und ID stimmen in {name} nicht überein.")
                result["entities"][name][index] = self.fields.encode(table["fields"], source, name)
                result["entities"][name + "_mask"][index] = 1


        for index, action in enumerate(request.candidates):
            result["candidates"]["features"][index] = self.fields.encode(self.candidate_schema, action, "candidate")
            result["candidates"]["mask"][index] = 1


        return result
