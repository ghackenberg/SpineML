from ..ActionGeneration.SpineActionGenerator import SpineActionGenerator
from ..ActionGeneration.StoreCapacityReservations import copy_snapshot_for_decision, reserve_destination_in_snapshot
from .HeuristicActionSelector import HeuristicActionSelector
from ...SimulationInterface.PolicyInterface import (
    ActionEvaluator,
    ActionGenerator,
    ActionSelector,
    Policy,
    PolicyObservation,
    PolicyDecision,
    SelectedObjectAction,
)


class HeuristicPolicy(Policy):
    # Verbindet Aktionserzeugung, Bewertung und Auswahl.

    def __init__(
        self,
        action_selector: ActionSelector | None = None,
        action_generator: ActionGenerator | None = None,
        action_evaluator: ActionEvaluator | None = None,
    ):
        if action_selector is None:
            action_selector = HeuristicActionSelector()
        self.voluntary_wait_count = 0
        self.decision_count = 0
        self.action_selector = action_selector
        if action_generator is None:
            action_generator = SpineActionGenerator()
        self.action_generator = action_generator
        if action_evaluator is None:
            action_evaluator = self._create_default_action_evaluator()
        self.action_evaluator = action_evaluator

    def _create_default_action_evaluator(self) -> ActionEvaluator:
        # Der Import erfolgt erst bei der Policy-Erzeugung, damit die
        # Standardbewertung erst nach dem Laden der Policy aufgelöst wird.
        from .HeuristicWeights import HeuristicWeights
        from .LocalHeuristicActionEvaluator import (
            LocalHeuristicActionEvaluator,
        )

        weights = HeuristicWeights()
        evaluator = LocalHeuristicActionEvaluator(
            weights,
            action_generator=self.action_generator,
        )
        return evaluator

    def make_decision(self, observation: PolicyObservation) -> PolicyDecision:
        # Übernimmt den von der SimulationBridge erzeugten Snapshot aus der Observation.
        snapshot = copy_snapshot_for_decision(observation.simulation_configuration_snapshot)
        selected_actions: list[SelectedObjectAction] = []

        for object_id, object_state in snapshot[
            "simulation_object_states_by_id"
        ].items():
            if not object_state["is_waiting_for_action"]:
                continue

            # Erstellt aus dem globalen Snapshot die Observation für dieses wartende Objekt.
            object_observation = PolicyObservation(
                simulation_configuration_snapshot=snapshot,
                current_object_id=object_id,
            )


            # Wählt die beste verfügbare Aktion für dieses einzelne Objekt aus.
            object_decision = self.select_single_action(object_observation)
            for selected_action in object_decision.actions:
                reserve_destination_in_snapshot(snapshot, selected_action.action_type, selected_action.payload)
                selected_actions.append(selected_action)

        valid_selected_actions: list[SelectedObjectAction] = []
        selected_job_ids: set[str] = set()

        for selected_action in selected_actions:
            if selected_action.action_type.startswith("pick_"):
                selected_job_id = selected_action.payload["selected_job_id"]

                # Verwirft einen weiteren Pick für einen Job, der bereits ausgewählt wurde.
                if selected_job_id in selected_job_ids:
                    continue

                selected_job_ids.add(selected_job_id)

            valid_selected_actions.append(selected_action)

        return PolicyDecision(valid_selected_actions)

    # Wählt ein passendes Objekt oder eine passende Aktion aus.
    def select_single_action(self, observation: PolicyObservation) -> PolicyDecision:
        actions = self.action_generator.generate_actions(observation)
        decision = self.action_selector.select_action(
            actions,
            evaluator=self.action_evaluator,
            observation=observation,
            target_id=observation.current_object_id,
        )
        if len(actions) > 1 and decision.actions:
            self.decision_count += 1

        selected_wait_action = False
        for selected_action in decision.actions:
            if selected_action.action_type.startswith("wait_"):
                selected_wait_action = True
                break

        # Warten ist nur freiwillig, wenn auch eine produktive Aktion möglich war.
        if selected_wait_action:
            productive_action_available = False
            for action in actions:
                if not action["action_type"].startswith("wait_"):
                    productive_action_available = True
                    break
            if productive_action_available:
                self.voluntary_wait_count += 1
        return decision
