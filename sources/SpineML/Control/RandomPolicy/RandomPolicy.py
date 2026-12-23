from __future__ import annotations

import random

from ..ActionGeneration.SpineActionGenerator import SpineActionGenerator
from ..ActionGeneration.StoreCapacityReservations import copy_snapshot_for_decision, reserve_destination_in_snapshot
from ...SimulationInterface.PolicyInterface import (
    ActionGenerator,
    Policy,
    PolicyDecision,
    PolicyObservation,
    SelectedObjectAction,
    is_wait_action,
)


__all__ = ["RandomPolicy"]


class RandomPolicy(Policy):
    """Wählt zufällig unter Nicht-Warteaktionen; wartet nur als Fallback."""

    def __init__(
        self,
        seed: int | None = None,
        action_generator: ActionGenerator | None = None,
    ):
        # Always selects a productive candidate when one is available.
        self.voluntary_wait_count = 0
        self.decision_count = 0
        self.random = random.Random(seed)
        if action_generator is None:
            action_generator = SpineActionGenerator()
        self.action_generator = action_generator

    def make_decision(self, observation: PolicyObservation) -> PolicyDecision:
        snapshot = copy_snapshot_for_decision(observation.simulation_configuration_snapshot)
        selected_actions: list[SelectedObjectAction] = []
        selected_job_ids: set[str] = set()

        for object_id, object_state in snapshot["simulation_object_states_by_id"].items():
            if not object_state["is_waiting_for_action"]:
                continue

            object_observation = PolicyObservation(snapshot, object_id)
            actions = self.action_generator.generate_actions(object_observation)


            available_actions = []
            for action in actions:
                # Ein bereits zugeteilter Job darf nicht nochmals aufgenommen werden.
                if action["action_type"].startswith("pick_"):
                    if action["payload"]["selected_job_id"] in selected_job_ids:
                        continue
                available_actions.append(action)


            productive_actions = []
            for action in available_actions:
                if not is_wait_action(action["action_type"]):
                    productive_actions.append(action)


            if productive_actions:
                candidates = productive_actions
            else:

                # available_actions enthält auch Warteaktionen
                candidates = available_actions

            if not candidates:
                continue

            # Jeder verbleibende Kandidat hat dieselbe Auswahlwahrscheinlichkeit.
            self.decision_count += int(len(available_actions) > 1)
            action = self.random.choice(candidates)
            payload = dict(action["payload"])
            if action["action_type"].startswith("pick_"):
                # Neutrale Store-Priorität statt einer EDD-Dispatchingregel.
                payload["queue_priority"] = 0.0
                selected_job_ids.add(payload["selected_job_id"])

            reserve_destination_in_snapshot(snapshot, action["action_type"], payload)
            selected_actions.append(
                SelectedObjectAction(object_id, action["action_type"], payload)
            )

        return PolicyDecision(selected_actions)
