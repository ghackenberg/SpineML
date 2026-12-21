"""Pure policy-batch checks: local slot bookings never mutate the bridge snapshot."""

from copy import deepcopy
import unittest

from SpineML.Control.HeuristicPolicy.HeuristicPolicy import HeuristicPolicy
from SpineML.Control.RandomPolicy.RandomPolicy import RandomPolicy
from SpineML.Control.RLPolicy.Shared.RLSimulationPolicy import RLSimulationPolicy
from SpineML.SimulationInterface.InterfaceTypes import PolicyDecision, PolicyObservation, SelectedObjectAction


def store():
    return {"store_id": "shared", "available_capacity": 1, "has_capacity": True,
            "capacity": 1, "count": 0, "job_ids": []}


def snapshot():
    first, second = store(), store()
    return {
        "time": 0.0, "state_version": 7,
        "configuration_model": {"unchanged": ["configuration"]},
        "simulation_object_states_by_id": {
            "first": {"object_id": "first", "is_waiting_for_action": True,
                      "destination": first, "duplicate_view": first},
            "second": {"object_id": "second", "is_waiting_for_action": True,
                       "destination": second, "duplicate_view": deepcopy(second)},
        },
    }


class DestinationGenerator:
    def __init__(self, action_type):
        self.action_type = action_type
        self.calls = []

    def generate_actions(self, observation):
        view = observation.simulation_configuration_snapshot["simulation_object_states_by_id"][
            observation.current_object_id]["destination"]
        self.calls.append((observation.current_object_id, view["available_capacity"], view["has_capacity"]))
        actions = []
        if view["has_capacity"]:
            actions.append({"action_type": self.action_type, "payload": {"target_store_id": "shared"}})
        return actions + [{"action_type": "wait_main_robot", "payload": {}}]


class FirstSelector:
    def select_action(self, actions, *, evaluator, observation, target_id):
        action = actions[0]
        return PolicyDecision([SelectedObjectAction(target_id, action["action_type"], action["payload"])])


class PolicyStoreReservationTests(unittest.TestCase):
    def policy(self, kind, generator, requests):
        if kind == "rl":
            def choose(request):
                requests.append(request)
                return 0
            return RLSimulationPolicy(choose, generator, ask_rl_when_only_one_candidate=True)
        if kind == "random":
            return RandomPolicy(seed=17, action_generator=generator)
        return HeuristicPolicy(action_selector=FirstSelector(), action_generator=generator, action_evaluator=object())

    def test_all_three_policies_book_place_and_process_before_next_object(self):
        for kind in ("rl", "random", "heuristic"):
            for action_type in ("place_main_robot", "place_corridor_arm_robot", "process_machine_job"):
                with self.subTest(kind=kind, action_type=action_type):
                    original = snapshot()
                    before = deepcopy(original)
                    requests = []
                    generator = DestinationGenerator(action_type)
                    policy = self.policy(kind, generator, requests)
                    decision = policy.make_decision(PolicyObservation(original))
                    self.assertEqual([action.action_type for action in decision.actions],
                                     [action_type, "wait_main_robot"])
                    self.assertEqual(generator.calls, [("first", 1, True), ("second", 0, False)])
                    self.assertEqual(original, before)
                    self.assertEqual(original["simulation_object_states_by_id"]["first"]["destination"]["count"], 0)
                    if kind == "rl":
                        self.assertEqual(len(requests), 2)
                        for state in requests[0].observation.simulation_configuration_snapshot[
                                "simulation_object_states_by_id"].values():
                            self.assertEqual(state["destination"]["available_capacity"], 1)
                            self.assertEqual(state["duplicate_view"]["available_capacity"], 1)
                        for state in requests[1].observation.simulation_configuration_snapshot[
                                "simulation_object_states_by_id"].values():
                            self.assertEqual(state["destination"]["available_capacity"], 0)
                            self.assertEqual(state["duplicate_view"]["available_capacity"], 0)
                            self.assertFalse(state["destination"]["has_capacity"])
                        self.assertEqual(requests[0].selected_actions, ())
                        self.assertEqual(len(requests[1].selected_actions), 1)
                        self.assertEqual(requests[1].selected_actions[0].action_type, action_type)

    def test_next_policy_call_uses_a_fresh_local_capacity_copy(self):
        for kind in ("rl", "random", "heuristic"):
            with self.subTest(kind=kind):
                original = snapshot()
                before = deepcopy(original)
                generator = DestinationGenerator("place_main_robot")
                policy = self.policy(kind, generator, [])
                first = policy.make_decision(PolicyObservation(original))
                second = policy.make_decision(PolicyObservation(original))
                self.assertEqual(first, second)
                self.assertEqual(generator.calls, [("first", 1, True), ("second", 0, False)] * 2)
                self.assertEqual(original, before)

    def test_wait_actions_do_not_consume_a_slot(self):
        class WaitGenerator:
            def generate_actions(self, observation):
                return [{"action_type": "wait_main_robot", "payload": {}}]

        for kind in ("rl", "random", "heuristic"):
            with self.subTest(kind=kind):
                original = snapshot()
                before = deepcopy(original)
                decision = self.policy(kind, WaitGenerator(), []).make_decision(PolicyObservation(original))
                self.assertEqual([action.action_type for action in decision.actions], ["wait_main_robot"] * 2)
                self.assertEqual(original, before)

    def test_existing_pick_duplicate_and_random_priority_behavior_is_preserved(self):
        class PickGenerator:
            def generate_actions(self, observation):
                return [{"action_type": "pick_main_robot",
                         "payload": {"selected_job_id": "job", "queue_priority": 99}},
                        {"action_type": "wait_main_robot", "payload": {}}]

        for kind in ("rl", "random", "heuristic"):
            with self.subTest(kind=kind):
                original = snapshot()
                before = deepcopy(original)
                decision = self.policy(kind, PickGenerator(), []).make_decision(PolicyObservation(original))
                picks = [action for action in decision.actions if action.action_type.startswith("pick_")]
                self.assertEqual(len(picks), 1)
                self.assertEqual(picks[0].payload["queue_priority"], 0 if kind == "random" else 99)
                self.assertEqual(original, before)


if __name__ == "__main__":
    unittest.main()
