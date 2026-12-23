from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import salabim as sim

from ..Configuration import (
    CORRIDORS,
    LAYOUTS,
    MACHINES,
    OPERATION_TYPES,
    ORDERS,
    PRODUCT_TYPES,
    SCENARIOS,
    TOOL_TYPES,
)
from .PolicyInterface import (
    ConfigurationObjectObserver,
    Policy,
    PolicyObservation,
    PolicyTrigger,
    SimulationAction,
    SimulationObjectObserver,
    policy_payload_id_mappings,
)


@dataclass(frozen=True)
class _DestinationReservation:
    store_id: str
    expected_job: object
    expected_job_id: str


class SimulationBridge(sim.Component):

    # Initialisiert die Bridge, die Policy, die Trigger-Warteschlange und alle Zuordnungen.
    def __init__(self, policy: Policy | None = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if policy is None:
            # Die Standardheuristik erst laden, wenn keine Policy übergeben wurde.
            from ..Control.HeuristicPolicy.HeuristicPolicy import HeuristicPolicy

            self.policy = HeuristicPolicy()
        else:
            self.policy = policy

        # Zentrale Warteschlange für Trigger, die der Policy neue Zustandsänderungen melden.
        self.policy_trigger_store = sim.Store(
            "simulation bridge triggers for policy",
            env=self.env,
        )

        # Ordnet jeder Simulationskomponente ihren persönlichen Aktions-Store zu.
        self.sim_action_stores: dict[sim.Component, sim.Store] = {}

        # Ordnet eine für die Policy sichtbare ID der echten Simulationskomponente zu.
        self.policy_object_id_to_simulation_object: dict[
            str,
            sim.Component,
        ] = {}

        # Gegenrichtung: Ordnet eine Simulationskomponente ihrer Policy-ID zu.
        self.simulation_object_to_policy_object_id: dict[
            sim.Component,
            str,
        ] = {}

        # Ordnet eine für die Policy sichtbare Store-ID dem echten Salabim-Store zu.
        self.policy_store_id_to_simulation_store: dict[str, sim.Store] = {}

        # Konfigurationsobjekte, die über ihre IDs aufgelöst werden können.
        self.operations_by_id: dict[str, object] = {}
        self.machines_by_id: dict[str, object] = {}
        self.product_types_by_id: dict[str, object] = {}
        self.tool_types_by_id: dict[str, object] = {}

        # Simulationskomponenten, die auf eine Aktion der Policy warten.
        self.sim_objects_waiting_for_action: set[sim.Component] = set()

        # A committed place/process owns one future destination slot until its
        # job physically arrives or its sender requests its next action.
        self._destination_reservations: dict[sim.Component, _DestinationReservation] = {}

        # Zuletzt erstellter Snapshot für die Policy.
        self.current_simulation_snapshot: dict[str, object] = {}

        # ID-basiertes Konfigurationsmodell der Fabrik; anfangs noch nicht erstellt.
        self.policy_model: dict[str, object] | None = None

        # Laufende Nummer für erzeugte Policy-Trigger.
        self._policy_trigger_event_number = 0
        # Laufende Nummer für erzeugte Simulationsaktionen.
        self._action_event_number = 0
        # Versionsnummer des aktuellen Simulationszustands.
        self._simulation_state_version = 0


    # Registriert ein Simulationsobjekt, seine Policy-ID und seinen persönlichen Aktions-Store.
    def register(
        self,
        policy_object_id: str,
        simulation_object: sim.Component,
        stores: list[sim.Store] | None = None,
    ):
        registration_is_allowed = self.can_register_policy_object(
            policy_object_id,
            simulation_object,
        )
        if registration_is_allowed is False:
            return
        self.policy_object_id_to_simulation_object[
            policy_object_id
        ] = simulation_object

        self.simulation_object_to_policy_object_id[
            simulation_object
        ] = policy_object_id

        self.sim_action_stores[simulation_object] = sim.Store(
            f"{simulation_object.name()} simulation actions",
            env=self.env,
        )

        if stores is not None:
            for store in stores:
                self.register_store(store)

    # Registriert einen Korridor und seine Stores nur für die ID-Auflösung.
    def register_corridor(
        self,
        policy_object_id: str,
        simulation_corridor: sim.Component,
        stores: list[sim.Store] | None = None,
    ):
        """Registriert einen Korridor ohne eigenen Aktions-Store."""
        registration_is_allowed = self.can_register_policy_object(
            policy_object_id,
            simulation_corridor,
        )
        if registration_is_allowed is False:
            return
        self.policy_object_id_to_simulation_object[
            policy_object_id
        ] = simulation_corridor
        if stores is not None:
            for store in stores:
                self.register_store(store)

    # Ordnet den Namen eines Salabim-Stores seiner sichtbaren Store-ID zu.
    def register_store(self, store: sim.Store):
        policy_store_id = store.name()
        registered_store = self.policy_store_id_to_simulation_store.get(
            policy_store_id
        )
        if registered_store is not None:
            return
        self.policy_store_id_to_simulation_store[policy_store_id] = store

    # Prüft, ob weder die Policy-ID noch das Simulationsobjekt bereits registriert sind.
    def can_register_policy_object(
        self,
        policy_object_id: str,
        simulation_object: sim.Component,
    ) -> bool:
        policy_object_id_is_registered = (
            policy_object_id in self.policy_object_id_to_simulation_object
        )
        simulation_object_is_registered = (
            simulation_object in self.simulation_object_to_policy_object_id
        )

        if policy_object_id_is_registered:
            return False
        if simulation_object_is_registered:
            return False
        return True


    # Markiert ein Objekt als auf eine Aktion wartend und erzeugt einen Policy-Trigger.
    def request_action(self, sender: sim.Component):
        self._destination_reservations.pop(sender, None)
        self.sim_objects_waiting_for_action.add(sender)
        return self.notify_state_change(sender)

    def _active_destination_reservations(self):
        """Read-only view excluding completed insertions, including before sender resumes."""
        active = {}
        for sender, reservation in self._destination_reservations.items():
            store = self.policy_store_id_to_simulation_store[reservation.store_id]
            job_has_arrived = False
            for item in store.as_list():
                if item is reservation.expected_job:
                    job_has_arrived = True
                    break
            if not job_has_arrived:
                active[sender] = reservation
        return active

    def _validated_destination_reservations(self, decision):
        """Stage a whole decision atomically; never book slots or change counters on failure."""
        from ..Control.ActionGeneration.StoreCapacityReservations import action_destination_store_id

        active = self._active_destination_reservations()
        counts = Counter()
        for reservation in active.values():
            counts[reservation.store_id] += 1
        seen_senders = set()
        seen_jobs = set()
        for reservation in active.values():
            seen_jobs.add(id(reservation.expected_job))
        proposed = {}
        for action in decision.actions:
            sender = self.policy_object_id_to_simulation_object.get(action.target_id)
            if sender is None or sender not in self.sim_action_stores:
                raise ValueError(f"Unknown action sender {action.target_id!r}; no actions were dispatched.")
            if sender in seen_senders:
                raise ValueError(f"Duplicate actions for sender {action.target_id!r}; no actions were dispatched.")
            seen_senders.add(sender)
            if sender not in self.sim_objects_waiting_for_action:
                raise ValueError(f"Action sender {action.target_id!r} is not waiting for an action.")
            if sender in active:
                raise ValueError(f"Action sender {action.target_id!r} still has an in-flight destination reservation.")
            store_id = action_destination_store_id(action.action_type, action.payload)
            if store_id is None:
                continue
            store = self.policy_store_id_to_simulation_store.get(store_id)
            if store is None:
                raise ValueError(f"Unknown destination store {store_id!r}; no actions were dispatched.")
            job = getattr(sender, "current_job", None)
            if job is None:
                raise ValueError(f"Destination action {action.action_type!r} has no held job on {action.target_id!r}.")
            if id(job) in seen_jobs:
                raise ValueError("A held job cannot own multiple destination reservations in one decision.")
            seen_jobs.add(id(job))
            counts[store_id] += 1
            if counts[store_id] > store.available_quantity():
                raise ValueError(f"Destination store {store_id!r} has insufficient unreserved capacity; "
                                 "no actions were dispatched.")
            job_id = self.simulation_object_to_policy_object_id.get(job, str(getattr(job, "number", "unregistered")))
            proposed[sender] = _DestinationReservation(store_id, job, job_id)
        reservations = dict(active)
        reservations.update(proposed)
        return reservations

    # Legt einen Trigger im zentralen Store ab,
    # damit die Policy den aktuellen Snapshot bewertet.
    def notify_state_change(self, sender: sim.Component):
        self._simulation_state_version += 1
        policy_trigger = PolicyTrigger(
            self.next_policy_trigger_event_id(),
            self.simulation_object_to_policy_object_id.get(sender, sender.name()),
            self._simulation_state_version,
            sender.env.now(),
            env=self.env,
        )
        return sender.to_store(
            self.policy_trigger_store,
            policy_trigger,
        )


    # Erstellt das ID-basierte Konfigurationsmodell der Fabrik für die Policy.
    def build_policy_configuration_model(self) -> dict[str, object]:
        """Erstellt eine ID-basierte Beschreibung der konfigurierten Fabrik."""
        self.product_types_by_id = {}
        for product_type in PRODUCT_TYPES:
            self.product_types_by_id[product_type.name] = product_type

        self.operations_by_id = {}
        for operation in OPERATION_TYPES:
            self.operations_by_id[operation.name] = operation

        self.machines_by_id = {}
        for machine in MACHINES:
            self.machines_by_id[machine.name] = machine

        self.tool_types_by_id = {}
        for tool_type in TOOL_TYPES:
            self.tool_types_by_id[tool_type.name] = tool_type
        return ConfigurationObjectObserver.build_policy_configuration_model(
            PRODUCT_TYPES,
            OPERATION_TYPES,
            MACHINES,
            TOOL_TYPES,
            CORRIDORS,
            LAYOUTS,
            ORDERS,
            SCENARIOS,
        )

    # Sammelt die Zustände aller registrierten Simulationsobjekte und fügt
    # das ID-basierte Konfigurationsmodell in den Policy-Snapshot ein.
    def build_policy_simulation_snapshot(self) -> dict[str, object]:
        from ..Control.ActionGeneration.StoreCapacityReservations import apply_store_reservations

        # Count a completed insertion physically OR as a reservation, never both.
        self._destination_reservations = self._active_destination_reservations()
        if self.policy_model is None:
            self.policy_model = self.build_policy_configuration_model()

        snapshot = {
            "time": self.env.now(),
            "state_version": self._simulation_state_version,
            "simulation_object_states_by_id": {},
            "configuration_model": self.policy_model,
        }

        for sim_object in self.sim_action_stores:
            observation = SimulationObjectObserver.observe_simulation_object(
                sim_object,
                self.env.now(),
            )
            object_id = str(observation["object_id"])
            observation["is_waiting_for_action"] = (
                sim_object in self.sim_objects_waiting_for_action
            )
            snapshot["simulation_object_states_by_id"][object_id] = observation

        reserved_slots = Counter()
        for reservation in self._destination_reservations.values():
            reserved_slots[reservation.store_id] += 1
        apply_store_reservations(snapshot, reserved_slots)

        # Der gemeinsame Generator bereitet Restfolgen vor, bevor irgendeine Policy bewertet.
        from ..Control.ActionGeneration.SpineActionGenerator import SpineActionGenerator

        generator = getattr(self.policy, "action_generator", None)
        if not isinstance(generator, SpineActionGenerator):
            generator = SpineActionGenerator()
        generator.prepare_remaining_routes(snapshot)
        self.current_simulation_snapshot = snapshot
        return snapshot

    # Erstellt aus dem aktuellen Snapshot und den auslösenden Triggern eine Beobachtung.
    def create_policy_observation(
        self,
        policy_triggers: list[PolicyTrigger] | None = None,
    ) -> PolicyObservation:
        snapshot = self.build_policy_simulation_snapshot()
        if policy_triggers is not None:
            # Sammelt die IDs der auslösenden Trigger und ihrer Absender.
            snapshot["policy_trigger_event_ids"] = []
            for trigger in policy_triggers:
                snapshot["policy_trigger_event_ids"].append(trigger.event_id)
            snapshot["policy_trigger_sender_ids"] = []
            for trigger in policy_triggers:
                snapshot["policy_trigger_sender_ids"].append(trigger.sender_id)
        return PolicyObservation(
            simulation_configuration_snapshot=snapshot,
        )


    # Wandelt die ID-basierte Policy-Entscheidung in ausführbare SimulationActions um.
    def create_simulation_actions(
        self,
        decision,
        source_policy_trigger_id: str,
    ) -> list[SimulationAction]:
        """Löst IDs im Payload auf und erstellt ausführbare Simulationsaktionen."""
        # Capacity/ownership validation covers the ENTIRE batch before any
        # SimulationAction exists, including proposals from custom policies.
        reservations = self._validated_destination_reservations(decision)
        prepared_actions = []

        # Erstellt die Zuordnung, mit der Policy-IDs in echte
        # Simulationsobjekte für den Aktions-Payload umgewandelt werden.
        payload_id_mappings = policy_payload_id_mappings(self)

        # Durchläuft alle von der Policy ausgewählten Aktionen.
        for action in decision.actions:
            payload = dict(action.payload)

            # Durchläuft alle bekannten ID-zu-Objekt-Zuordnungen.
            for policy_id_key, mapping in payload_id_mappings.items():
                # Enthält der Payload diese ID nicht, wird nur das nächste Mapping geprüft.
                if policy_id_key not in payload:
                    continue

                # Liest den neuen Feldnamen aus, unter dem das echte Objekt
                # gespeichert wird, zum Beispiel "selected_job".
                simulation_object_key = mapping[0]
                # Liest das Register mit der Zuordnung ID -> echtes Objekt.
                simulation_object_registry = mapping[1]
                # Entnimmt die ID, zum Beispiel "job_1", aus dem Policy-Payload.
                policy_id_value = payload.pop(policy_id_key)

                # Schreibt None oder das anhand der ID gefundene echte Objekt in den Payload.
                if policy_id_value is None:
                    payload[simulation_object_key] = None
                else:
                    payload[simulation_object_key] = (
                        simulation_object_registry[policy_id_value]
                    )

            prepared_actions.append((action, payload))

        # Resolve every payload first as well: an unknown later ID must not leave
        # earlier bookings or event counters behind. Book before the first yield
        # in process(), so same-time triggers see all in-flight destinations.
        simulation_actions = []
        previous_event_number = self._action_event_number
        try:
            for action, payload in prepared_actions:
                simulation_actions.append(SimulationAction(
                    self.next_action_event_id(),
                    self.simulation_object_for_policy_object_id(action.target_id),
                    source_policy_trigger_id,
                    action.action_type,
                    self.env.now(),
                    payload,
                    env=self.env,
                ))
        except BaseException:
            self._action_event_number = previous_event_number
            raise
        self._destination_reservations = reservations
        return simulation_actions


    # Das Zielobjekt entnimmt seine nächste von der Policy ausgewählte Aktion
    # aus seinem persönlichen Aktions-Store.
    def action(self, target: sim.Component):
        return target.from_store(self.sim_action_stores[target])


    # Löst eine sichtbare Policy-ID in das zugehörige Simulationsobjekt auf.
    def simulation_object_for_policy_object_id(
        self,
        policy_object_id: str,
    ) -> sim.Component:
        return self.policy_object_id_to_simulation_object[policy_object_id]

    # Erzeugt die nächste fortlaufende ID für eine SimulationAction.
    def next_action_event_id(self) -> str:
        self._action_event_number += 1
        return f"action_{self._action_event_number}"

    # Erzeugt die nächste fortlaufende ID für einen PolicyTrigger.
    def next_policy_trigger_event_id(self) -> str:
        self._policy_trigger_event_number += 1
        return f"policy_trigger_{self._policy_trigger_event_number}"


    # Verarbeitet Trigger, erstellt Beobachtungen, ruft die Policy auf und verteilt Aktionen.
    def process(self):

        # Wartet dauerhaft auf neue Zustands- (notify_state) oder Aktionsanforderungs-Trigger.
        while True:
            # Entnimmt den ersten wartenden Trigger aus dem zentralen Trigger-Store.
            first_policy_trigger = yield self.from_store(self.policy_trigger_store)

            # Gibt anderen gleichzeitigen Salabim-Ereignissen eine Ausführungsmöglichkeit.
            yield self.hold(0)

            # Beginnt die Trigger-Gruppe mit dem zuerst entnommenen Trigger.
            policy_triggers = [first_policy_trigger]

            # Die Zustandsänderungen werden gemeinsam in einen Snapshot aufgenommen.
            #Die Policy entscheidet einmal für diesen gemeinsamen Zustand.
            while self.policy_trigger_store.as_list():

                next_policy_trigger = self.policy_trigger_store.as_list()[0]

                # Beendet die Gruppe, sobald der nächste Trigger eine andere Zeit hat.
                if next_policy_trigger.time != first_policy_trigger.time:
                    break

                # Entnimmt den gleichzeitigen Trigger aus dem zentralen Store.
                collected_trigger = yield self.from_store(
                    self.policy_trigger_store
                )
                # Fügt den entnommenen Trigger zur aktuellen Gruppe hinzu.
                policy_triggers.append(collected_trigger)

            # Wiederholt Observation und Entscheidung, falls sich der Zustand inzwischen änderte.
            while True:
                # Erstellt einen Snapshot für alle gesammelten Trigger.
                policy_snapshot = self.create_policy_observation(policy_triggers)

                # Übergibt die Beobachtung an die Policy und erhält eine
                # Entscheidung mit den ausgewählten Aktionen zurück.
                selected_action_policy = self.policy.make_decision(policy_snapshot)
                # Liest die Zustandsversion, die im verwendeten Snapshot gespeichert ist.
                snapshot_state_version = (
                    policy_snapshot.simulation_configuration_snapshot[
                        "state_version"
                    ]
                )
                # Akzeptiert die Entscheidung nur, wenn der Snapshot noch aktuell ist.
                if snapshot_state_version == self._simulation_state_version:
                    break

            # Ignoriert eine Entscheidung ohne Aktionen und wartet auf den nächsten Trigger.
            if len(selected_action_policy.actions) == 0:
                continue

            # Wandelt die Policy-Auswahl in ausführbare SimulationActions um.
            simulation_actions = self.create_simulation_actions(
                selected_action_policy,
                first_policy_trigger.event_id,
            )
            # Verteilt jede ausführbare Aktion an den persönlichen Store ihres Zielobjekts.
            for simulation_action in simulation_actions:
                # Entfernt das Ziel aus der Liste der Objekte, die noch auf eine Aktion warten.
                self.sim_objects_waiting_for_action.remove(simulation_action.target)
                # Legt die Aktion im Aktions-Store des Zielobjekts ab.
                yield self.to_store(
                    self.sim_action_stores[simulation_action.target],
                    simulation_action,
                )
