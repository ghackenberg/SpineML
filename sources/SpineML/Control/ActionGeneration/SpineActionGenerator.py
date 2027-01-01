import math

from ...SimulationInterface.PolicyInterface import ActionGenerator, PolicyObservation

SCORE_MAX = 1.0
EDD_AT_DEADLINE = 0.5


class SpineActionGenerator(ActionGenerator):
    """Erzeugt technisch mögliche Aktionen einschließlich ihrer Pick-Priorität."""

    MIN_REWORK_DEFECT_SEVERITY = 0.001
    MAX_REWORK_DEFECT_SEVERITY = 0.6

    @staticmethod
    def calculate_edd_priority(latest_end_time: float, current_time: float) -> float:
        """Berechnet die gemeinsame EDD-Priorität aus Deadline und aktueller Zeit."""
        if math.isnan(latest_end_time) or math.isnan(current_time):
            raise ValueError("Deadline und aktuelle Zeit dürfen nicht NaN sein.")
        time_until_deadline = latest_end_time - current_time
        if math.isnan(time_until_deadline):
            raise ValueError("Deadline und aktuelle Zeit ergeben keine eindeutige Restzeit.")
        if time_until_deadline >= 0:
            return EDD_AT_DEADLINE * (1.0 / (1.0 + float(time_until_deadline)))
        overdue_time = float(-time_until_deadline)
        if math.isinf(overdue_time):
            return SCORE_MAX
        return EDD_AT_DEADLINE + (
            SCORE_MAX - EDD_AT_DEADLINE
        ) * (overdue_time / (1.0 + overdue_time))

    def _operation_machine_routes(
        self, start_product, target_product, layout_id, model, *, first_operation_id=None,
    ) -> list[dict]:
        """Berechnet eine gemeinsame Routenabfrage höchstens einmal je vorbereitetem Snapshot."""
        key = (start_product, target_product, layout_id, first_operation_id)
        prepared = getattr(self, "_prepared_route_model", None) is model
        if prepared and key in self._prepared_route_queries:
            return self._prepared_route_queries[key]

        if first_operation_id is None:
            operation_sequences = self.calculate_operation_sequences_between(
                start_product, target_product, model,
            )
        else:
            # Nacharbeit beginnt mit der Wiederholung und nicht mit einem zweiten
            # normalen Weg zum Eingangsprodukt der fehlgeschlagenen Operation.
            operation = model["operations_by_id"][first_operation_id]
            remaining_sequences = self.calculate_operation_sequences_between(
                operation["produces_product_type_id"], target_product, model,
            )
            operation_sequences = []
            for remaining_sequence in remaining_sequences:
                operation_sequences.append([first_operation_id] + remaining_sequence)

        routes = []
        for operation_sequence in operation_sequences:
            if not operation_sequence:
                continue
            machine_sequences = self.calculate_machine_sequences_from_operation_sequence(
                list(operation_sequence), layout_id, model,
            )
            for machine_sequence in machine_sequences:
                routes.append({
                    "operation_sequence": list(operation_sequence),
                    "machine_sequence": list(machine_sequence),
                    "next_operation_id": operation_sequence[0],
                    "next_machine_id": machine_sequence[0],
                })
        if prepared:
            self._prepared_route_queries[key] = routes
        return routes

    @staticmethod
    def _copy_route_options(routes):
        # Aufrufer erhalten eigene Listen, damit sie den gemeinsamen Bestand nicht verändern.
        copies = []
        for route in routes:
            copied = dict(route)
            copied["operation_sequence"] = list(route["operation_sequence"])
            copied["machine_sequence"] = list(route["machine_sequence"])
            copies.append(copied)
        return copies

    def release_operation_sequences(self, start_product, target_product, layout_id, model):
        """Complete feasible operations for one raw-material choice, without duplicate machine variants."""
        if start_product == target_product:
            return [[]]
        if "machines_by_id" in model and layout_id is not None:
            sequences = (route["operation_sequence"] for route in
                         self._operation_machine_routes(start_product, target_product, layout_id, model))
        else:
            # Small standalone numerical examples may omit the machine model.
            # Real simulation snapshots always contain it and take the strict branch.
            sequences = self.calculate_operation_sequences_between(start_product, target_product, model)
        result, seen = [], set()
        for sequence in sequences:
            key = tuple(sequence)
            if key not in seen:
                seen.add(key)
                result.append(list(sequence))
        return result

    def release_start_products(self, target_product, layout_id, model):
        """All raw products with a complete manufacturable path to this target."""
        operations = model["operations_by_id"]
        products = model.get("product_types_by_id")
        if products is not None and target_product not in products:
            raise ValueError(f"Unbekanntes Auftragsprodukt: {target_product!r}.")
        produced = {operation["produces_product_type_id"] for operation in operations.values()}
        if target_product not in produced:
            # An order may directly request an existing raw product without machining.
            return [target_product]
        possible = list(products or {})
        for operation in operations.values():
            product = operation["consumes_product_type_id"]
            if product not in possible:
                possible.append(product)
        return [product for product in possible if product not in produced
                and self.release_operation_sequences(product, target_product, layout_id, model)]

    def remaining_routes_for_job(self, job: dict, model: dict) -> list[dict]:
        """Liefert vollständige technisch mögliche Restfolgen, ohne eine davon auszuwählen."""
        target_product = job.get("target_product_type_id", job.get("target_product_type_name"))
        current_product = job["processing_state"]
        if (
            job.get("completed_time") is not None
            or job["general_state"] == "scrap"
            or job["downgraded"]
            or (current_product == target_product and job["general_state"] != "defect")
        ):
            return []

        selected_operation = job.get("selected_operation_id")
        selected_machine = job.get("selected_machine_id")
        fixed_operation = None
        fixed_machine = None
        rework_operation = None
        release_starts = None

        if job["general_state"] == "defect":
            if not self.rework_is_technically_possible(job):
                return []
            fixed_operation = job["defect_operation_id"]
            operation = model["operations_by_id"][fixed_operation]
            current_product = operation["consumes_product_type_id"]
            rework_operation = fixed_operation
            if job.get("defect_recovery_strategy") in (
                "rework_on_defect_machine", "rework_on_alternative_machine",
            ):
                fixed_operation = selected_operation
                fixed_machine = selected_machine
                rework_operation = selected_operation
        elif current_product == "unconfigured":
            # Vor der Freigabe bleiben sämtliche möglichen Rohproduktwahlen offen.
            release_starts = self.release_start_products(target_product, job["layout_id"], model)
            if not release_starts:
                raise ValueError(f"Für {target_product!r} gibt es keinen ausführbaren Herstellungsweg.")

        if current_product == target_product and rework_operation is None:
            return []

        # Eine bereits zugeordnete, noch nicht ausgeführte Operation bleibt die erste.
        # Eine abgeschlossene Auswahl darf dagegen keine frühere Route festhalten.
        if fixed_operation is None and selected_operation is not None:
            operation = model["operations_by_id"][selected_operation]
            if operation["consumes_product_type_id"] == current_product:
                fixed_operation = selected_operation
                fixed_machine = selected_machine

        if release_starts is None:
            route_options = self._operation_machine_routes(
                current_product, target_product, job["layout_id"], model,
                first_operation_id=rework_operation,
            )
        else:
            route_options = []
            for start_product in release_starts:
                route_options.extend(self._operation_machine_routes(start_product, target_product, job["layout_id"], model))
        routes = []
        seen_routes = set()
        for route in route_options:
            if fixed_operation is not None and route["next_operation_id"] != fixed_operation:
                continue
            if fixed_machine is not None and route["next_machine_id"] != fixed_machine:
                continue
            key = (tuple(route["operation_sequence"]), tuple(route["machine_sequence"]))
            if key in seen_routes:
                continue
            seen_routes.add(key)
            routes.append({
                "operation_sequence": list(route["operation_sequence"]),
                "machine_sequence": list(route["machine_sequence"]),
                "remaining_operation_count": len(route["operation_sequence"]),
                # Maschineneinsätze zählen: dieselbe Maschine kann mehrmals vorkommen.
                "remaining_machine_count": len(route["machine_sequence"]),
            })
        return routes

    def prepare_remaining_routes(self, snapshot: dict) -> None:
        """Ergänzt gemeinsame Routeninformationen für jede Policy, nicht nur die Heuristik."""
        model = snapshot["configuration_model"]
        # Nur Abfragen dieses Snapshots teilen Ergebnisse. Der nächste Snapshot
        # beginnt neu; es wird weder eine Route festgelegt noch dauerhaft gespeichert.
        self._prepared_route_model = model
        self._prepared_route_queries = {}
        routes_by_job_id = {}
        prepared = {}
        for state in snapshot["simulation_object_states_by_id"].values():
            if state["object_type"] != "order_job":
                continue
            job_id = state["job_id"]
            # Gleichartige Jobs benötigen innerhalb dieses Snapshots dieselbe Berechnung.
            key = (
                state["layout_id"], state["target_product_type_id"], state["processing_state"],
                state["general_state"], state["downgraded"], state["completed_time"] is not None,
                state["selected_operation_id"], state["selected_machine_id"],
                state["defect_operation_id"], state["defect_severity"], state["defect_recovery_strategy"],
            )
            if key not in prepared:
                prepared[key] = self.remaining_routes_for_job(state, model)
            routes_by_job_id[job_id] = prepared[key]

        # Restanzahlen gehören zur jeweiligen Route, nicht zur Jobzusammenfassung.
        snapshot["remaining_routes_by_job_id"] = routes_by_job_id


    # Erzeugt technisch mögliche Aktionskandidaten und verhindert doppelte Einträge.
    def generate_actions(self, observation: PolicyObservation) -> list[dict]:
        """Erzeugt technisch mögliche Aktionen und entfernt identische Duplikate."""
        actions = self._generate_actions(observation)
        unique_actions = []
        seen = set()
        for action in actions:
            # Vergleichsschlüssel aus Aktionstyp und Payload zum Erkennen von Duplikaten.
            action_type = action.get("action_type")
            payload = action.get("payload", {})
            payload_items = payload.items()
            sorted_payload_items = sorted(payload_items)
            payload_key = repr(sorted_payload_items)
            key = (action_type, payload_key)
            if key not in seen:
                seen.add(key)
                unique_actions.append(action)
        return unique_actions

    # Erzeugt Aktionskandidaten passend zum beobachteten Objektzustand.
    # Beispiel: Ein Maschinenzustand ohne aktuellen Job erzeugt Pick-Kandidaten.
    def _generate_actions(self, observation: PolicyObservation) -> list[dict]:
        """Erzeugt technisch mögliche Aktionen je nach Typ und Zustand des Objekts."""
        current_state = self.current_state(observation)
        if current_state["object_type"] == "main_robot":
            if current_state["current_job_id"] is None:
                return self.create_main_robot_pick_actions(observation)
            return self.create_main_robot_place_actions(observation)

        if current_state["object_type"] == "corridor_arm_robot":
            if current_state["current_job_id"] is None:
                return self.create_corridor_arm_robot_pick_actions(observation)
            return self.create_corridor_arm_robot_place_actions(observation)

        if current_state["object_type"] == "machine":
            if current_state["current_job_id"] is None:
                return self.create_machine_pick_actions(observation)
            return self.create_machine_process_actions(observation)


        actions = []
        # Ein fertiger Job erhält einmalig die Aktion zum Setzen seines Terminstatus.
        if current_state["completed_time"] is not None and current_state["due_state"] is None:
            return self.create_completion_actions_for_job(observation)

        # Ein defective Job erhält die möglichen Aktionen für Rework oder Scrap.
        if current_state["general_state"] == "defect":
            return self.create_defect_actions_for_job(observation)

        # Jedes ausführbare Rohprodukt erhält einen eigenen Freigabekandidaten.
        if not current_state["released"]:
            actions.extend(self.create_release_job_actions(observation))

        # Für den Job wird zusätzlich eine Warteaktion angeboten.
        actions.extend(self.create_wait_actions_for_job(observation))
        return actions


    # Gibt den Zustands-Datensatz des aktuell beobachteten Objekts zurück.
    # Beispiel: current_object_id="job_1" liefert den Zustand von "job_1".
    def current_state(self, observation: PolicyObservation) -> dict[str, object]:
        states_by_id = observation.simulation_configuration_snapshot[
            "simulation_object_states_by_id"
        ]
        return states_by_id[observation.current_object_id]

    # Filtert die Zustands-Datensätze nach dem gewünschten Objekttyp.
    # Beispiel: object_type="machine" liefert nur Maschinenzustände.
    def states_of_type(self, snapshot: dict, object_type: str) -> list[dict]:
        states_by_id = snapshot.get("simulation_object_states_by_id", {})
        matching_states = []
        for state in states_by_id.values():
            if state.get("object_type") == object_type:
                matching_states.append(state)
        return matching_states

    # Gibt das Konfigurationsmodell aus der Beobachtung zurück.
    # Beispiel: model(observation) liefert snapshot["configuration_model"].
    def model(self, observation: PolicyObservation) -> dict:
        return observation.simulation_configuration_snapshot["configuration_model"]

    # Gibt die Konfigurationsdaten eines Produkttyps anhand seiner ID zurück.
    # Beispiel: product_type(observation, "p1") liefert die Daten von Produkttyp "p1".
    def product_type(self, observation: PolicyObservation, product_type_id: str) -> dict:
        return self.model(observation)["product_types_by_id"][product_type_id]


    # Gibt die Konfigurationsdaten einer Operation anhand ihrer ID zurück.
    # Beispiel: operation(observation, "op1") liefert die Daten der Operation "op1".
    def operation(self, observation: PolicyObservation, operation_id: str) -> dict:
        return self.model(observation)["operations_by_id"][operation_id]


    # Gibt die Konfigurationsdaten einer Maschine anhand ihrer ID zurück.
    # Beispiel: machine(observation, "m1") liefert die Daten der Maschine "m1".
    def machine(self, observation: PolicyObservation, machine_id: str) -> dict:
        return self.model(observation)["machines_by_id"][machine_id]


    # Prüft, ob der Store mindestens einen Job enthält.
    # Beispiel: store={"has_items": True} ergibt True.
    def store_has_items(self, store: dict) -> bool:
        return store["has_items"]

    # Prüft, ob der Store noch freie Kapazität besitzt.
    # Beispiel: store={"has_capacity": False} ergibt False.
    def store_has_free_capacity(self, store: dict) -> bool:
        return store["has_capacity"]
    # Gibt die im Store beobachteten Job-Zusammenfassungen als Liste zurück.
    # Beispiel: store={"job_summaries": [job_a, job_b]} liefert [job_a, job_b].
    def store_jobs(self, store: dict) -> list[dict]:
        return list(store["job_summaries"])

    # Gibt die ID eines Jobs als String zurück.
    # Beispiel: job={"job_id": 7} liefert "7".
    def job_id(self, job: dict) -> str:
        return str(job["job_id"])

    # Erzeugt für jeden Job im Store eine Pick-Aktion.
    # Beispiel: Ein Store mit J1 und J2 erzeugt zwei Pick-Aktionen.
    def create_pick_actions_for_store(
        self,
        action_type: str,
        target_type: str,
        target_store: dict,
        extra_payload: dict | None = None,
        *,
        current_time: float,
        observation: PolicyObservation | None = None,
    ) -> list[dict]:
        actions = []
        if extra_payload is None:
            extra_payload = {}
        for job in self.store_jobs(target_store):
            payload = {
                "target_type": target_type,
                "target_store_id": target_store["store_id"],
                "selected_job_id": self.job_id(job),
                "queue_priority": self.calculate_edd_priority(
                    float(job["latest_end_time"]), current_time
                ),
            }
            payload.update(extra_payload)
            action = {
                "action_type": action_type,
                "payload": payload,
            }
            if observation is None or self._robot_pick_has_current_unload(observation, job):
                actions.append(action)
        return actions

    def _robot_pick_has_current_unload(self, observation: PolicyObservation, job: dict) -> bool:
        """Nimmt nur Jobs auf, für die das geladene Objekt jetzt ein reguläres Ablageziel hätte.

        Die vorhandene Place-Erzeugung bleibt allein für Route und Kapazität zuständig.
        Diese Prüfung reserviert kein künftiges Ziel und garantiert keine Deadlockfreiheit.
        """
        snapshot = observation.simulation_configuration_snapshot
        current_state = self.current_state(observation)
        object_type = current_state["object_type"]
        if object_type not in ("main_robot", "corridor_arm_robot"):
            return True
        job_id = self.job_id(job)
        full_job = snapshot["simulation_object_states_by_id"].get(job_id, {})
        loaded_job = dict(full_job)
        loaded_job.update(job)
        loaded_state = dict(current_state)
        loaded_state.update({
            "current_job_id": job_id,
            "current_job_summary": loaded_job,
            "current_job_processing_state": loaded_job.get("processing_state"),
            "current_job_general_state": loaded_job.get("general_state"),
            "current_job_selected_operation_id": loaded_job.get("selected_operation_id"),
            "current_job_selected_machine_id": loaded_job.get("selected_machine_id"),
            "current_job_defect_operation_id": loaded_job.get("defect_operation_id"),
            "current_job_defect_machine_id": loaded_job.get("defect_machine_id"),
            "load_state": "loaded", "is_loaded": True, "is_empty": False,
        })
        hypothetical = dict(snapshot)
        hypothetical_states = dict(snapshot["simulation_object_states_by_id"])
        hypothetical_states[observation.current_object_id] = loaded_state
        hypothetical["simulation_object_states_by_id"] = hypothetical_states
        loaded_observation = PolicyObservation(hypothetical, observation.current_object_id)
        if object_type == "main_robot":
            place_actions = self.create_main_robot_place_actions(loaded_observation)
        else:
            place_actions = self.create_corridor_arm_robot_place_actions(loaded_observation)
        for action in place_actions:
            if not action["action_type"].startswith("wait_"):
                return True
        return False


    # Prüft, ob die Maschine frei ist und beide Puffer Platz haben.
    # Beispiel: Wartende Maschine ohne Job und mit Platz in beiden Puffern ergibt True.
    def machine_available_for_rework(self, machine_observation: dict) -> bool:
        if machine_observation["current_job_id"] is not None:
            return False
        if machine_observation["state"] != "waiting":
            return False
        if machine_observation["input_storage"]["available_capacity"] <= 0:
            return False
        if machine_observation["output_storage"]["available_capacity"] <= 0:
            return False
        return True

    # Sucht den Zustands-Datensatz der Maschine, die den Defect verursacht hat.
    # Beispiel: defect_machine_id="m1" liefert den beobachteten Zustand von "m1".
    def defect_machine_observation(self, current_state: dict, snapshot: dict) -> dict:
        # Liest aus dem defective Job die ID der Maschine, die den Defect verursacht hat.
        defect_machine_id = current_state["defect_machine_id"]

        machine_observations_by_id = {}
        machine_observations = self.states_of_type(snapshot, "machine")

        for machine_observation in machine_observations:
            machine_id = machine_observation["machine_name"]
            machine_observations_by_id[machine_id] = machine_observation

        return machine_observations_by_id[defect_machine_id]

    # Findet Nacharbeitsrouten mit einer anderen Maschine.
    # Beispiel: Defect auf m1 lässt nur Routen zu, die mit einer anderen Maschine beginnen.
    def find_rework_routes_with_alternative_machine(self, observation: PolicyObservation) -> list[dict]:
        current_state = self.current_state(observation)
        model = self.model(observation)
        # Liest aus dem Job die ID der Operation, bei der der Defect entstanden ist.
        defect_operation_id = current_state["defect_operation_id"]
        # Liest aus dem Job die ID der Maschine, auf der der Defect entstanden ist.
        defect_machine_id = current_state["defect_machine_id"]
        return self.find_alternative_rework_routes(
            defect_operation_id,
            defect_machine_id,
            current_state["target_product_type_id"],
            current_state["layout_id"],
            model,
        )

    # Ermittelt alternative Maschinen für die Wiederholung der defect operation.
    # Beispiel: Eine defect operation auf m1 kann als nächste Route m2 statt m1 liefern.
    def find_alternative_rework_routes(
        self,
        defect_operation_id: str | None,
        defect_machine_id: str | None,
        target_product_type_id: str | None,
        layout_id: str,
        model: dict,
    ) -> list[dict]:

        # Prüft, ob alle IDs für die Berechnung einer alternativen Route vorhanden sind.
        if not defect_operation_id or not defect_machine_id or not target_product_type_id:
            return []

        # Prüft, ob die fehlerhafte Operation im Konfigurationsmodell existiert.
        defect_operation = model["operations_by_id"].get(defect_operation_id)
        if defect_operation is None:
            return []

        # Dieselben vollständigen Nacharbeitsrouten wie bei der Beobachtungsaufbereitung.
        prepared_routes = self._operation_machine_routes(
            defect_operation["consumes_product_type_id"], target_product_type_id,
            layout_id, model, first_operation_id=defect_operation_id,
        )
        route_options = []
        for route in prepared_routes:
            # Die Alternative darf nicht erneut auf der Defektmaschine beginnen.
            if route["next_machine_id"] != defect_machine_id:
                route_options.append(route)
        return self._copy_route_options(route_options)


    # Prüft, ob ein Job die normale Produktionsroute nicht verwenden darf.
    # Normaler Job:
    # general_state == "intact"
    # downgraded == False
    # processing_state != "unconfigured"
    # processing_state != "defect"
    def job_cannot_use_normal_production_route(self, job: dict) -> bool:
        if job["general_state"] == "defect":
            return True

        if job["general_state"] == "scrap":
            return True

        if job["downgraded"]:
            return True

        if job["processing_state"] == "unconfigured":
            return True

        if job["processing_state"] == "defect":
            return True

        return False

    # Liefert mögliche Produktions- oder Nacharbeitsrouten für den Job.
    # Bei ausgewählter Nacharbeit wird nur die festgelegte einzelne Route geliefert.
    # Bei normaler Produktion werden alle technisch möglichen Routen zurückgegeben.
    def selectable_routes_for_job(self, job: dict, layout_id: str, model: dict) -> list[dict]:

        # Prüft, ob für den defekten Job bereits eine Nacharbeitsstrategie
        # mit konkreter Operation und Maschine ausgewählt wurde.
        if (
            job.get("defect_recovery_strategy") in {
                "rework_on_defect_machine",
                "rework_on_alternative_machine",
            }
            and job.get("selected_operation_id") is not None
            and job.get("selected_machine_id") is not None
        ):
            # Gibt nur die bereits ausgewählte Nacharbeitsoperation und -maschine zurück.
            return [
                {
                    # Enthält nur die bereits ausgewählte Nacharbeitsoperation.
                    "operation_sequence": [job["selected_operation_id"]],
                    # Enthält nur die bereits ausgewählte Nacharbeitsmaschine.
                    "machine_sequence": [job["selected_machine_id"]],
                    # Gibt die als Nächstes auszuführende Nacharbeitsoperation an.
                    "next_operation_id": job["selected_operation_id"],
                    # Gibt die für diese Operation ausgewählte Maschine an.
                    "next_machine_id": job["selected_machine_id"],
                }
            ]

        # Defekte, ausgeschusterte, herabgestufte oder noch nicht konfigurierte
        # Jobs dürfen keine normale Produktionsroute verwenden.
        if self.job_cannot_use_normal_production_route(job):
            return []

        # Liest den aktuellen Produktzustand und den Zielproduktzustand des Jobs.
        current_product_type_id = job["processing_state"]
        target_product_type_id = job["target_product_type_name"]
        # Wenn das Zielprodukt bereits erreicht ist, ist keine weitere Route nötig.
        if current_product_type_id == target_product_type_id:
            return []

        # Place-Kandidaten verwenden dieselbe Basisabfrage wie die Rest-Routen.
        # Die spätere Prüfung von Zielpuffern und Verfügbarkeit bleibt unverändert.
        routes = self._operation_machine_routes(
            current_product_type_id, target_product_type_id, layout_id, model,
        )
        return self._copy_route_options(routes)


    # Prüft, ob der defect severity im technisch reworkbaren Bereich liegt.
    # Bereich: 0.001 <= defect_severity < 0.6; Beispiel: 0.2 ergibt True.
    def rework_is_technically_possible(self, current_state: dict) -> bool:
        defect_severity = current_state["defect_severity"]
        return (
            self.MIN_REWORK_DEFECT_SEVERITY
            <= defect_severity
            < self.MAX_REWORK_DEFECT_SEVERITY
        )

    # Erzeugt je nach Zustand mögliche Recovery-Aktionen; die Policy wählt später eine davon aus.
    # Beispiel: Reworkbarkeit bietet Rework, Downgrade und Warten; sonst wird Scrap angeboten.
    def create_defect_actions_for_job(self, observation: PolicyObservation) -> list[dict]:
        current_state = self.current_state(observation)
        snapshot = observation.simulation_configuration_snapshot


        # True bedeutet: Recovery läuft noch; False prüft neue Defectaktionen.
        if current_state.get("recovery_in_progress"):
            return self.create_wait_actions_for_job(observation)
        product_state_before_defect = current_state["defect_product_state_before"]

        # Ohne technisch möglichen defect severity wird nur die Scrapaktion angeboten.
        if not self.rework_is_technically_possible(current_state):
            return self.create_scrap_actions_for_job(observation)


        # Sammelt Rework, Downgrade und Warten gemeinsam;
        actions = []

        alternative_routes = self.find_rework_routes_with_alternative_machine(
            observation,
        )
        for alternative_route in alternative_routes:
            actions.append({
                "action_type": "job_rework_on_alternative_machine",
                "payload": {
                    "selected_operation_id": alternative_route["next_operation_id"],
                    "selected_machine_id": alternative_route["next_machine_id"],
                    "processing_state": product_state_before_defect,
                    "defect_recovery_strategy": "rework_on_alternative_machine",
                },
            })


        defect_machine_is_available = self.machine_available_for_rework(
            self.defect_machine_observation(current_state, snapshot)
        )
        if defect_machine_is_available:
            actions.append({
                "action_type": "job_rework_on_defect_machine",
                "payload": {
                    "selected_operation_id": current_state["defect_operation_id"],
                    "selected_machine_id": current_state["defect_machine_id"],
                    "processing_state": product_state_before_defect,
                    "defect_recovery_strategy": "rework_on_defect_machine",
                },
            })

        # Liest den erwarteten Produkttyp der fehlerhaften Operation für die Herabstufung.
        downgraded_product_type_id = current_state["defect_product_state_target"]
        actions.append({
            "action_type": "downgrade_product",
            "payload": {
                "selected_operation_id": None,
                "selected_machine_id": None,
                "processing_state": downgraded_product_type_id,
                "general_state": "intact",
                "downgraded": True,
                "downgrade_product_type_id": downgraded_product_type_id,
                "defect_recovery_strategy": "downgrade",
            },
        })

        actions.append({
            "action_type": "wait_job",
            "payload": {},
        })

        return actions

    # Erzeugt die Scrapaktion für einen Job.
    # Beispiel: Das Ergebnis ist eine job_scrap-Aktion mit general_state="scrap".
    def create_scrap_actions_for_job(self, observation: PolicyObservation) -> list[dict]:
        current_state = self.current_state(observation)
        return [
            {
                "action_type": "job_scrap",
                "payload": {
                    "selected_operation_id": None,
                    "selected_machine_id": None,
                    "general_state": "scrap",
                    "defect_recovery_strategy": "scrap",
                },
            }
        ]

    # Erzeugt die Abschlussaktion und bestimmt den Terminstatus des Jobs.
    # Beispiel: completed_time=12 und latest_end_time=10 ergeben due_state="late".
    def create_completion_actions_for_job(self, observation: PolicyObservation) -> list[dict]:
        current_state = self.current_state(observation)


        # Vergleicht den Abschlusszeitpunkt des Jobs mit der Deadline seines Auftrags.
        if current_state["completed_time"] > current_state["latest_end_time"]:
            due_state = "late"
        else:
            due_state = "on-time"

        return [
            {
                "action_type": "complete_job",
                "payload": {
                    "due_state": due_state,
                    "finish_process": True,
                },
            }
        ]

    # Erzeugt je ausführbarem Rohprodukt eine Freigabe mit demselben Payloadformat.
    def create_release_job_actions(self, observation: PolicyObservation) -> list[dict]:
        current_state = self.current_state(observation)
        model = self.model(observation)
        target_product = current_state["target_product_type_id"]
        starts = self.release_start_products(target_product, current_state.get("layout_id"), model)
        if not starts:
            raise ValueError(f"Für {target_product!r} gibt es keinen ausführbaren Herstellungsweg.")
        release_time = max(
            current_state["time"],
            current_state["earliest_start_time"],
        )
        return [{
            "action_type": "release_job",
            "payload": {
                "processing_state": processing_state,
                "release_time": release_time,
                "target_store_id": current_state["start_store_id"],
                "released": True,
            },
        } for processing_state in starts]

    def create_release_job_action(self, observation: PolicyObservation) -> dict:
        """Compatibility entry point; normal policy selection uses all candidates."""
        return self.create_release_job_actions(observation)[0]

    # Erzeugt die Warteaktion für einen Job.
    # Beispiel: Das Ergebnis ist {"action_type": "wait_job", "payload": {}}.
    def create_wait_actions_for_job(self, observation: PolicyObservation) -> list[dict]:
        return [
            {
                "action_type": "wait_job",
                "payload": {},
            }
        ]


    # Erzeugt Pick-Aktionen für Start- und Korridorstores sowie eine Warteaktion.
    # Beispiel: Jobs in Start- oder Korridorstores werden zu pick_main_robot-Aktionen.
    def create_main_robot_pick_actions(self, observation: PolicyObservation) -> list[dict]:

        current_state = self.current_state(observation)
        current_time = float(observation.simulation_configuration_snapshot["time"])
        actions = []

        actions.extend(self.create_pick_actions_for_store(
            "pick_main_robot",
            "start_storage",
            current_state["start_storage"],
            {
                "storage_out_time": current_state["storage_out_time"],
            },
            current_time=current_time,
            observation=observation,
        ))

        for corridor_index, corridor_storage in enumerate(current_state["corridor_storages"]):
            actions.extend(self.create_pick_actions_for_store(
                "pick_main_robot",
                "sim_corridor_store_main",
                corridor_storage["main"],
                {
                    "sim_corridor_id": corridor_storage["corridor_id"],
                    "corridor_index": corridor_index,
                    "storage_out_time": self.model(observation)["corridors_by_id"][corridor_storage["corridor_id"]]["storage_out_time"],
                },
                current_time=current_time,
                observation=observation,
            ))

        actions.extend(self.create_main_robot_wait_actions(observation))
        return actions

    # Erzeugt Place-Aktionen für den transportierten Job und eine Wartealternative.
    # Beispiel: Ein geladener Job erhält mögliche Zielstores und zusätzlich wait_main_robot.
    def create_main_robot_place_actions(self, observation: PolicyObservation) -> list[dict]:
        current_state = self.current_state(observation)
        job = current_state["current_job_summary"]
        layout_id = current_state["layout_id"]
        model = self.model(observation)
        actions = []

        if job["general_state"] == "defect":
            # Sammelt für einen defective Job die defect machine und mögliche alternative rework machinen.
            defect_machine_id = job.get("defect_machine_id")
            if not defect_machine_id:
                defect_machine_id = current_state.get("current_job_defect_machine_id")
            # Historische ID der Operation, in der der Defect entstanden wurde.
            defect_operation_id = job.get("defect_operation_id")
            if not defect_operation_id:
                defect_operation_id = current_state.get("current_job_defect_operation_id")
            # Liest die zuvor festgelegte rework strategy und die ausgewählten IDs.
            recovery_strategy = job.get("defect_recovery_strategy")
            # ID der als Nächstes ausgewählten Operation; sie kann bei Rework der defect operation entsprechen.
            selected_operation_id = job.get("selected_operation_id")
            selected_machine_id = job.get("selected_machine_id")


            # Definiert die beiden erlaubten Arten der Rework.
            recovery_strategies = {
                "rework_on_defect_machine",
                "rework_on_alternative_machine",
            }

            repair_targets = []


            # Beide IDs bedeuten: Die Policy hat bereits die rework route ausgewählt.
            if selected_operation_id and selected_machine_id:

                # Prüft, ob die gespeicherte Strategie eine erlaubte rework strategy ist.
                if recovery_strategy not in recovery_strategies:
                    if selected_machine_id == defect_machine_id:
                        recovery_strategy = "rework_on_defect_machine"
                    else:
                        recovery_strategy = "rework_on_alternative_machine"
                # Verwendet die bereits durch die Policy festgelegte rework operation und -maschine.
                repair_targets.append((
                    selected_operation_id,
                    selected_machine_id,
                    recovery_strategy,
                ))
            # Ohne ausgewählte Route werden defect operation und defect machine als Ausgangspunkt verwendet.
            elif defect_machine_id and defect_operation_id:
                # Ohne vorherige Festlegung werden die defect machine und Alternativen als Kandidaten erzeugt.
                repair_targets.append((
                    defect_operation_id,
                    defect_machine_id,
                    "rework_on_defect_machine",
                ))
                target_product_type_id = job.get("target_product_type_name")
                for route in self.find_alternative_rework_routes(
                    defect_operation_id,
                    defect_machine_id,
                    target_product_type_id,
                    layout_id,
                    model,
                ):
                    repair_targets.append((
                        route["next_operation_id"],
                        route["next_machine_id"],
                        "rework_on_alternative_machine",
                    ))

            added_targets = set()
            for operation_id, machine_id, strategy in repair_targets:
                target_key = (operation_id, machine_id)
                if target_key in added_targets:
                    continue
                added_targets.add(target_key)

                target_machine = model["machines_by_id"].get(machine_id)
                if target_machine is None:
                    continue
                corridor_ids = model["layouts_by_id"][layout_id]["corridor_ids"]
                if target_machine["corridor_id"] not in corridor_ids:
                    continue
                corridor_index = corridor_ids.index(target_machine["corridor_id"])
                corridor_storage = current_state["corridor_storages"][corridor_index]
                if target_machine["left"]:
                    target_store = corridor_storage["left"]
                else:
                    target_store = corridor_storage["right"]
                if self.store_has_free_capacity(target_store):
                    actions.append({
                        "action_type": "place_main_robot",
                        "payload": {
                            "target_type": "sim_corridor_store_arm_input",
                            "selected_operation_id": operation_id,
                            "selected_machine_id": machine_id,
                            "defect_recovery_strategy": strategy,
                            "sim_corridor_id": corridor_storage["corridor_id"],
                            "target_store_id": target_store["store_id"],
                            "storage_in_time": model["corridors_by_id"][target_machine["corridor_id"]]["storage_in_time"],
                        },
                    })
            actions.extend(self.create_main_robot_wait_actions(observation))
            return actions

        if job["general_state"] == "scrap" or job["downgraded"] or job["processing_state"] == job["target_product_type_name"]:
            target_store = current_state["end_storage"]
            payload = {
                "target_type": "end_storage",
                "target_store_id": target_store["store_id"],
                "storage_in_time": current_state["storage_in_time"],
            }
            if self.store_has_free_capacity(target_store):
                actions.append({
                    "action_type": "place_main_robot",
                    "payload": payload,
                })
            actions.extend(self.create_main_robot_wait_actions(observation))
            return actions

        # Prüft für intakte Jobs alle möglichen nächsten Routen.
        for route_option in self.selectable_routes_for_job(job, layout_id, model):
            next_operation_id = route_option["next_operation_id"]
            next_machine_id = route_option["next_machine_id"]
            next_machine = model["machines_by_id"][next_machine_id]

            corridor_ids = model["layouts_by_id"][layout_id]["corridor_ids"]

            corridor_index = corridor_ids.index(next_machine["corridor_id"])

            corridor_storage = current_state["corridor_storages"][corridor_index]

            if next_machine["left"]:
                target_store = corridor_storage["left"]
            else:
                target_store = corridor_storage["right"]

            if self.store_has_free_capacity(target_store):
                actions.append({
                    "action_type": "place_main_robot",
                    "payload": {
                        "target_type": "sim_corridor_store_arm_input",
                        "selected_operation_id": next_operation_id,
                        "selected_machine_id": next_machine_id,
                        "sim_corridor_id": corridor_storage["corridor_id"],
                        "target_store_id": target_store["store_id"],
                        "storage_in_time": model["corridors_by_id"][next_machine["corridor_id"]]["storage_in_time"],
                    },
                })

        actions.extend(self.create_main_robot_wait_actions(observation))
        return actions

    # Erzeugt die Warteaktion für den Main-Roboter.
    # Beispiel: Das Ergebnis ist {"action_type": "wait_main_robot", "payload": {}}.
    def create_main_robot_wait_actions(self, observation: PolicyObservation) -> list[dict]:
        return [
            {
                "action_type": "wait_main_robot",
                "payload": {},
            }
        ]


    # Erzeugt Pick-Aktionen für Korridorstores und Maschinenausgangspuffer sowie eine Warteaktion.
    # Beispiel: Jobs in diesen Puffern werden zu pick_corridor_arm_robot-Aktionen.
    def create_corridor_arm_robot_pick_actions(self, observation: PolicyObservation) -> list[dict]:
        current_state = self.current_state(observation)
        current_time = float(observation.simulation_configuration_snapshot["time"])
        actions = []

        actions.extend(self.create_pick_actions_for_store(
            "pick_corridor_arm_robot",
            "sim_corridor_store_arm_input",
            current_state["sim_corridor_store_arm_input"],
            {
                "storage_out_time": current_state["storage_out_time"],
            },
            current_time=current_time,
            observation=observation,
        ))

        for machine_index, machine_storage in enumerate(current_state["machine_storages"]):
            actions.extend(self.create_pick_actions_for_store(
                "pick_corridor_arm_robot",
                "machine_output_storage",
                machine_storage["output"],
                {
                    "sim_machine_id": machine_storage["sim_machine_id"],
                    "machine_index": machine_index,
                },
                current_time=current_time,
                observation=observation,
            ))

        actions.extend(self.create_corridor_arm_robot_wait_actions(observation))
        return actions

    # Erzeugt Place-Aktionen für den transportierten Job und eine Warteaktion des Korridorarms.
    # Beispiel: Ein geladener Korridorarm platziert in einen Maschinen- oder Korridorstore.
    def create_corridor_arm_robot_place_actions(self, observation: PolicyObservation) -> list[dict]:
        current_state = self.current_state(observation)
        job = current_state["current_job_summary"]
        corridor_id = current_state["corridor_id"]
        model = self.model(observation)
        actions = []

        if (
            job["general_state"] == "scrap"
            or job["downgraded"]
            or job["processing_state"] == job["target_product_type_name"]
        ):
            target_store = current_state["sim_corridor_store_main"]
            if self.store_has_free_capacity(target_store):
                actions.append({
                    "action_type": "place_corridor_arm_robot",
                    "payload": {
                        "target_type": "sim_corridor_store_main",
                        "target_store_id": target_store["store_id"],
                        "storage_in_time": current_state["storage_in_time"],
                    },
                })
            actions.extend(self.create_corridor_arm_robot_wait_actions(observation))
            return actions

        if job["general_state"] != "scrap" and not job["downgraded"] and job["processing_state"] != job["target_product_type_name"]:
            layout_id = model["corridors_by_id"][corridor_id]["layout_id"]

            # Liest die von der Policy bereits gespeicherte nächste Operation und Maschine.
            selected_operation_id = job.get("selected_operation_id")
            selected_machine_id = job.get("selected_machine_id")
            # Wenn beide IDs vorhanden sind, wird nur diese vorab ausgewählte Route verwendet.
            if selected_operation_id is not None and selected_machine_id is not None:
                route_options = [{
                    "next_operation_id": selected_operation_id,
                    "next_machine_id": selected_machine_id,
                }]
            else:
                # Ohne Policy-Auswahl werden keine Defect-IDs als Ersatzroute verwendet.
                route_options = self.selectable_routes_for_job(job, layout_id, model)

            for route_option in route_options:
                next_operation_id = route_option["next_operation_id"]
                next_machine_id = route_option["next_machine_id"]
                next_machine = model["machines_by_id"][next_machine_id]

                # Zielmaschine liegt im aktuellen Korridor; direkt ihren Eingangspuffer verwenden.
                if next_machine_id in current_state["machine_names"]:
                    machine_index = current_state["machine_names"].index(next_machine_id)
                    machine_storage = current_state["machine_storages"][machine_index]
                    target_store = machine_storage["input"]
                    payload = {
                        "target_type": "machine_input_storage",
                        "selected_operation_id": next_operation_id,
                        "selected_machine_id": next_machine_id,
                        "sim_machine_id": machine_storage["sim_machine_id"],
                        "target_store_id": target_store["store_id"],
                    }
                # Zielmaschine liegt im selben Korridor, wird aber vom anderen Korridorarm bedient.
                elif next_machine["corridor_id"] == corridor_id:
                    target_store = current_state["sim_corridor_store_other_arm_input"]
                    payload = {
                        "target_type": "sim_corridor_store_other_arm_input",
                        "selected_operation_id": next_operation_id,
                        "selected_machine_id": next_machine_id,
                        "target_store_id": target_store["store_id"],
                        "storage_in_time": current_state["storage_in_time"],
                    }
                # Zielmaschine liegt in einem anderen Korridor; zuerst in den Main-Store dieses Korridors legen.
                else:
                    target_store = current_state["sim_corridor_store_main"]
                    payload = {
                        "target_type": "sim_corridor_store_main",
                        "selected_operation_id": next_operation_id,
                        "selected_machine_id": next_machine_id,
                        "target_store_id": target_store["store_id"],
                        "storage_in_time": current_state["storage_in_time"],
                    }

                if self.store_has_free_capacity(target_store):
                    actions.append({
                        "action_type": "place_corridor_arm_robot",
                        "payload": payload,
                    })
        # Ausschuss, herabgestufte und fertige Jobs brauchen keine weitere Maschine.
        # Der Korridorarm legt sie deshalb in den Main-Store für den Weitertransport.
        else:
            target_store = current_state["sim_corridor_store_main"]
            if self.store_has_free_capacity(target_store):
                actions.append({
                    "action_type": "place_corridor_arm_robot",
                    "payload": {
                        "target_type": "sim_corridor_store_main",
                        "target_store_id": target_store["store_id"],
                        "storage_in_time": current_state["storage_in_time"],
                    },
                })

        actions.extend(self.create_corridor_arm_robot_wait_actions(observation))
        return actions

    # Erzeugt die Warteaktion für den Korridorarmroboter.
    # Beispiel: Das Ergebnis ist {"action_type": "wait_corridor_arm_robot", "payload": {}}.
    def create_corridor_arm_robot_wait_actions(self, observation: PolicyObservation) -> list[dict]:
        return [
            {
                "action_type": "wait_corridor_arm_robot",
                "payload": {},
            }
        ]


    # Erzeugt Pick-Aktionen für Jobs im Maschineneingangspuffer und eine Warteaktion.
    # Beispiel: Jobs im Eingangspuffer werden zu pick_machine_job-Aktionen.
    def create_machine_pick_actions(self, observation: PolicyObservation) -> list[dict]:
        current_state = self.current_state(observation)
        current_time = float(observation.simulation_configuration_snapshot["time"])
        actions = []
        input_storage = current_state["input_storage"]
        for job in self.store_jobs(input_storage):
            actions.append({
                "action_type": "pick_machine_job",
                "payload": {
                    "target_store_id": input_storage["store_id"],
                    "selected_job_id": self.job_id(job),
                    "queue_priority": self.calculate_edd_priority(
                        float(job["latest_end_time"]), current_time
                    ),
                },
            })
        actions.extend(self.create_machine_wait_actions(observation))
        return actions

    # Erzeugt eine Bearbeitungsaktion oder bei vollem Ausgangspuffer eine Warteaktion.
    # Beispiel: Freier Ausgangspuffer ergibt process_machine_job, voller Puffer ergibt wait_machine.
    def create_machine_process_actions(self, observation: PolicyObservation) -> list[dict]:
        current_state = self.current_state(observation)
        operation_id = current_state["next_operation_id"]
        planned_machine_id = current_state["next_machine_id"]
        tool_type_id = current_state["required_tool_type_id"]
        consumed_life_units = current_state["consumed_life_units"]
        remaining_life_units_before_operation = current_state[
            "remaining_life_units_before_operation"
        ]

        if current_state["needs_tool_change"]:
            if current_state["mounted_tool_type_id"] is None:
                tool_setup_action = "unmount_dummy_tool_and_mount_tool"
            else:
                tool_setup_action = "unmount_and_mount_tool"
        elif not current_state["has_enough_tool_life"]:
            tool_setup_action = "replace_tool_same_type"
        else:
            tool_setup_action = "keep_tool"

        actions = []
        if self.store_has_free_capacity(current_state["output_storage"]):
            actions.append({
                "action_type": "process_machine_job",
                "payload": {
                    "operation_id": operation_id,
                    "planned_machine_id": planned_machine_id,
                    "tool_type_id": tool_type_id,
                    "total_life_units": current_state["required_tool_total_life_units"],
                    "consumed_life_units": consumed_life_units,
                    "remaining_life_units_before_operation": remaining_life_units_before_operation,
                    "tool_setup_action": tool_setup_action,
                    "target_store_id": current_state["output_storage"]["store_id"],
                },
            })
        else:
            actions.extend(self.create_machine_wait_actions(observation))
        return actions

    # Erzeugt die Warteaktion für die Maschine.
    # Beispiel: Das Ergebnis ist {"action_type": "wait_machine", "payload": {}}.
    def create_machine_wait_actions(self, observation: PolicyObservation) -> list[dict]:
        return [
            {
                "action_type": "wait_machine",
                "payload": {},
            }
        ]


    # Berechnet alle technisch möglichen Maschinenfolgen für eine Operationsfolge.
    # Beispiel: Die Operation [op1] kann beispielsweise die Maschinenfolge [m1] liefern.
    def calculate_machine_sequences_from_operation_sequence(
        self,
        operation_sequence: list[str],
        layout_id: str,
        model: dict,
    ) -> list[list[str]]:
        if len(operation_sequence) == 0:
            return [[]]

        result: list[list[str]] = []
        operation_id = operation_sequence[0]
        remaining_operation_sequence = operation_sequence[1:]
        operation = model["operations_by_id"][operation_id]

        for machine_id, machine in model["machines_by_id"].items():
            if machine["machine_type_id"] != operation["machine_type_id"]:
                continue

            if machine["layout_id"] != layout_id:
                continue

            machine_tool_type_ids = machine.get("tool_type_ids")
            if machine_tool_type_ids is not None:
                required_tool_type_id = operation["tool_type_id"]
                if required_tool_type_id not in machine_tool_type_ids:
                    continue

            machine_routes = self.calculate_machine_sequences_from_operation_sequence(
                remaining_operation_sequence,
                layout_id,
                model,
            )
            for machine_route in machine_routes:
                machine_route.insert(0, machine_id)
                result.append(machine_route)

        return result

    # Berechnet alle Maschinenfolgen für Operationsfolgen eines Produkttyps in einem Layout.
    # Beispiel: product_type_id="p2" liefert alle passenden Operations- und Maschinenfolgen.
    def calculate_machine_sequences(self, product_type_id: str, layout_id: str, model: dict) -> list[list[str]]:
        result: list[list[str]] = []
        operation_sequences = self.calculate_operation_sequences(product_type_id, model)
        for operation_sequence in operation_sequences:
            machine_routes = self.calculate_machine_sequences_from_operation_sequence(operation_sequence, layout_id, model)
            for machine_route in machine_routes:
                exists = False
                for other_machine_route in result:
                    same_route = True
                    for machine_id, other_machine_id in zip(machine_route, other_machine_route):
                        if machine_id != other_machine_id:
                            same_route = False
                            break
                    if same_route:
                        exists = True
                        break
                if not exists:
                    result.append(machine_route)
        return result

    # Ermittelt rekursiv alle Operationsfolgen vom Startprodukttyp zum Zielprodukttyp.
    # Beispiel: Von p1 nach p3 kann das Ergebnis [[op1, op2]] sein.
    def calculate_operation_sequences_between(
        self,
        start_product_type_id: str,
        target_product_type_id: str,
        model: dict,
        visited_product_types: set[str] | None = None,
    ) -> list[list[str]]:
        if start_product_type_id == target_product_type_id:
            return [[]]

        visited = set(visited_product_types or ())
        if start_product_type_id in visited:
            return []
        visited.add(start_product_type_id)

        result: list[list[str]] = []
        for operation_id, operation in model["operations_by_id"].items():
            if operation["consumes_product_type_id"] != start_product_type_id:
                continue
            remaining_operation_sequences_until_target = self.calculate_operation_sequences_between(
                operation["produces_product_type_id"],
                target_product_type_id,
                model,
                visited,
            )

            for remaining_operation_sequence_until_target in remaining_operation_sequences_until_target:
                result.append([operation_id] + remaining_operation_sequence_until_target)
        return result

    # Ermittelt rekursiv alle Operationsfolgen, die den Produkttyp herstellen.
    # Beispiel: Für p3 kann das Ergebnis [[op1, op2]] sein.
    def calculate_operation_sequences(
        self,
        product_type_id: str,
        model: dict,
        visited_product_types: set[str] | None = None,
    ) -> list[list[str]]:
        if visited_product_types is None:
            visited = set()
        else:
            visited = set(visited_product_types)
        if product_type_id in visited:
            return []
        visited.add(product_type_id)

        result: list[list[str]] = []
        for operation_id, operation in model["operations_by_id"].items():
            if operation["produces_product_type_id"] != product_type_id:
                continue
            previous_operation_sequences = self.calculate_operation_sequences(
                operation["consumes_product_type_id"],
                model,
                visited,
            )

            if not previous_operation_sequences:
                result.append([operation_id])
            else:
                for previous_operation_sequence in previous_operation_sequences:
                    result.append(previous_operation_sequence + [operation_id])
        return result
