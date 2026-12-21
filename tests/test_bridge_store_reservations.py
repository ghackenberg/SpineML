"""CPU-only bridge reservation tests, including small real Salabim stores/events."""

from collections import Counter
from copy import deepcopy
import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import salabim as sim

from SpineML.SimulationInterface.InterfaceTypes import PolicyDecision, SelectedObjectAction

bridge_module = importlib.import_module("SpineML.SimulationInterface.SimulationBridge")
generator_module = importlib.import_module("SpineML.Control.ActionGeneration.ActionGenerator")


class FakeJob:
    def __init__(self, number):
        self.number = number


class FakeSender:
    def __init__(self, name, job=None):
        self.label, self.current_job = name, job


class FakeStore:
    def __init__(self, name="shared", capacity=1, items=()):
        self.identifier, self.limit, self.items = name, capacity, list(items)

    def name(self):
        return self.identifier

    def available_quantity(self):
        return self.limit - len(self.items)

    def as_list(self):
        return list(self.items)


def action(sender, store="shared", action_type="place_main_robot", **payload):
    return SelectedObjectAction(sender, action_type, {"target_store_id": store, **payload})


def inert_bridge(*, capacity=1):
    bridge = object.__new__(bridge_module.SimulationBridge)
    bridge.env = SimpleNamespace(now=lambda: 1.0)
    bridge.policy = SimpleNamespace()
    bridge.policy_model = {"fixture": True}
    bridge._simulation_state_version = 0
    bridge._action_event_number = 0
    bridge._policy_trigger_event_number = 0
    bridge._destination_reservations = {}
    bridge.sim_action_stores = {}
    bridge.policy_object_id_to_simulation_object = {}
    bridge.simulation_object_to_policy_object_id = {}
    bridge.policy_store_id_to_simulation_store = {"shared": FakeStore(capacity=capacity)}
    bridge.sim_objects_waiting_for_action = set()
    bridge.operations_by_id, bridge.machines_by_id = {}, {}
    bridge.product_types_by_id, bridge.tool_types_by_id = {}, {}
    bridge.current_simulation_snapshot = {}
    for number, name in enumerate(("arm", "main", "machine")):
        job = FakeJob(number)
        sender = FakeSender(name, job)
        bridge.policy_object_id_to_simulation_object[name] = sender
        bridge.simulation_object_to_policy_object_id[sender] = name
        bridge.simulation_object_to_policy_object_id[job] = f"job{number}"
        bridge.sim_action_stores[sender] = object()
        bridge.sim_objects_waiting_for_action.add(sender)
    return bridge


def observer_for(bridge):
    def observe(sender, now):
        store = bridge.policy_store_id_to_simulation_store["shared"]
        view = {"store_id": "shared", "count": len(store.as_list()), "capacity": store.limit,
                "available_capacity": store.available_quantity(), "has_capacity": store.available_quantity() > 0}
        return {"object_id": bridge.simulation_object_to_policy_object_id[sender], "object_type": "fixture",
                "storage": view, "second_view": deepcopy(view)}
    return observe


class BridgeReservationTests(unittest.TestCase):
    def setUp(self):
        self.bridge = inert_bridge()
        self.construct = patch.object(bridge_module, "SimulationAction", side_effect=lambda *a, **k: SimpleNamespace(
            event_id=a[0], target=a[1], action_type=a[3], payload=a[5])).start()
        self.addCleanup(patch.stopall)

    def create(self, *actions):
        return self.bridge.create_simulation_actions(PolicyDecision(list(actions)), "trigger1")

    def snapshot(self):
        with (patch.object(bridge_module.SimulationObjectObserver, "observe_simulation_object", side_effect=observer_for(self.bridge)),
              patch.object(generator_module.SpineActionGenerator, "prepare_remaining_routes")):
            return self.bridge.build_policy_simulation_snapshot()

    def test_inflight_last_slot_blocks_later_sender_before_any_second_action_exists(self):
        self.create(action("arm", action_type="place_corridor_arm_robot"))
        store = self.bridge.policy_store_id_to_simulation_store["shared"]
        self.assertEqual(store.available_quantity(), 1)  # Carrier has not physically arrived.
        before, counter = dict(self.bridge._destination_reservations), self.bridge._action_event_number
        with self.assertRaisesRegex(ValueError, "unreserved capacity"):
            self.create(action("main"))
        self.assertEqual(self.bridge._destination_reservations, before)
        self.assertEqual(self.bridge._action_event_number, counter)
        self.assertEqual(self.construct.call_count, 1)

    def test_same_batch_overbooking_and_duplicates_are_atomic(self):
        for actions, message in (([action("arm"), action("main")], "unreserved capacity"),
                                 ([action("arm"), action("arm")], "Duplicate actions")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.create(*actions)
            self.assertEqual(self.bridge._destination_reservations, {})
            self.assertEqual(self.bridge._action_event_number, 0)
            self.construct.assert_not_called()

    def test_all_batch_reservations_are_committed_before_dispatch_can_start(self):
        self.bridge = inert_bridge(capacity=3)
        actions = self.create(action("arm", action_type="place_corridor_arm_robot"), action("main"),
                              action("machine", action_type="process_machine_job"))
        self.assertEqual(len(actions), 3)
        self.assertEqual(Counter(r.store_id for r in self.bridge._destination_reservations.values()), {"shared": 3})
        self.assertEqual(self.bridge._action_event_number, 3)

    def test_projection_changes_only_existing_free_capacity_aliases_before_route_preparation(self):
        self.create(action("arm"))
        original_observation = observer_for(self.bridge)(self.bridge.policy_object_id_to_simulation_object["arm"], 1)
        observed_preparation = []
        def prepare(snapshot):
            observed_preparation.append(snapshot["simulation_object_states_by_id"]["arm"]["storage"]["available_capacity"])
        with (patch.object(bridge_module.SimulationObjectObserver, "observe_simulation_object", return_value=deepcopy(original_observation)),
              patch.object(generator_module.SpineActionGenerator, "prepare_remaining_routes", side_effect=prepare)):
            snapshot = self.bridge.build_policy_simulation_snapshot()
        for state in snapshot["simulation_object_states_by_id"].values():
            for name in ("storage", "second_view"):
                self.assertEqual(set(state[name]), set(original_observation[name]))
                self.assertEqual(state[name]["count"], 0)
                self.assertEqual(state[name]["capacity"], 1)
                self.assertEqual(state[name]["available_capacity"], 0)
                self.assertFalse(state[name]["has_capacity"])
        self.assertEqual(observed_preparation, [0])
        self.assertEqual(original_observation["storage"]["available_capacity"], 1)

    def test_physical_arrival_retires_reservation_without_double_count_before_sender_resumes(self):
        self.bridge = inert_bridge(capacity=2)
        self.create(action("arm"))
        sender = self.bridge.policy_object_id_to_simulation_object["arm"]
        store = self.bridge.policy_store_id_to_simulation_store["shared"]
        store.items.append(sender.current_job)
        snapshot = self.snapshot()
        self.assertIsNotNone(sender.current_job)  # Deliberately model the post-insertion/pre-resume gap.
        self.assertEqual(self.bridge._destination_reservations, {})
        self.assertEqual(snapshot["simulation_object_states_by_id"]["arm"]["storage"]["available_capacity"], 1)
        self.create(action("main"))  # The remaining REAL slot is available exactly once.

    def test_new_request_releases_stale_owner_reservation_but_notification_does_not(self):
        self.create(action("arm"))
        sender = self.bridge.policy_object_id_to_simulation_object["arm"]
        with patch.object(self.bridge, "notify_state_change", return_value="trigger") as notify:
            self.bridge.notify_state_change(sender)
            self.assertIn(sender, self.bridge._destination_reservations)
            result = self.bridge.request_action(sender)
        self.assertEqual(result, "trigger")
        self.assertEqual(notify.call_count, 2)
        self.assertNotIn(sender, self.bridge._destination_reservations)
        self.create(action("main"))

    def test_release_wait_and_pick_actions_never_reserve_future_routes(self):
        self.bridge.policy_store_id_to_simulation_store["shared"].limit = 0
        self.create(action("arm", action_type="release_job"), action("main", action_type="pick_main_robot"),
                    SelectedObjectAction("machine", "wait_machine", {}))
        self.assertEqual(self.bridge._destination_reservations, {})

    def test_invalid_later_payload_id_rolls_back_before_creating_actions_and_does_not_mutate_input(self):
        self.bridge = inert_bridge(capacity=2)
        decision = PolicyDecision([action("arm"), action("main", selected_machine_id="unknown")])
        original = deepcopy(decision)
        with self.assertRaises(KeyError):
            self.bridge.create_simulation_actions(decision, "trigger")
        self.assertEqual(decision, original)
        self.assertEqual(self.bridge._destination_reservations, {})
        self.assertEqual(self.bridge._action_event_number, 0)
        self.construct.assert_not_called()

    def test_unknown_store_unloaded_sender_not_waiting_and_same_job_are_rejected(self):
        for change, proposal in (
                (lambda: None, action("main", "unknown")),
                (lambda: setattr(self.bridge.policy_object_id_to_simulation_object["main"], "current_job", None), action("main")),
                (lambda: self.bridge.sim_objects_waiting_for_action.remove(self.bridge.policy_object_id_to_simulation_object["main"]), action("main"))):
            self.bridge = inert_bridge()
            change()
            with self.assertRaises(ValueError):
                self.create(proposal)
            self.assertEqual(self.bridge._destination_reservations, {})
            self.assertEqual(self.bridge._action_event_number, 0)
        self.bridge = inert_bridge(capacity=2)
        self.bridge.policy_object_id_to_simulation_object["main"].current_job = self.bridge.policy_object_id_to_simulation_object["arm"].current_job
        with self.assertRaisesRegex(ValueError, "multiple destination"):
            self.create(action("arm"), action("main"))

    def test_constructor_failure_restores_bridge_event_counter_and_bookings(self):
        self.bridge = inert_bridge(capacity=2)
        self.construct.side_effect = [object(), RuntimeError("inert constructor failure")]
        with self.assertRaisesRegex(RuntimeError, "constructor failure"):
            self.create(action("arm"), action("main"))
        self.assertEqual(self.bridge._action_event_number, 0)
        self.assertEqual(self.bridge._destination_reservations, {})


class RealSalabimReservationTests(unittest.TestCase):
    def setUp(self):
        sim.yieldless(False)
        self.env = sim.Environment(trace=False, time_unit="hours", random_seed=42)
        self.bridge = bridge_module.SimulationBridge(SimpleNamespace(make_decision=lambda observation: PolicyDecision([])), env=self.env)
        self.store = sim.Store("Near corridor left", capacity=6, env=self.env)
        self.bridge.register_store(self.store)
        self.occupants = [sim.Component(name=f"existing{i}", env=self.env) for i in range(5)]
        for job in self.occupants:
            job.enter(self.store)

    def sender(self, name):
        class Sender(sim.Component):
            def process(self):
                yield self.passivate()
        sender = Sender(name=name, env=self.env)
        sender.current_job = sim.Component(name=name + " job", env=self.env)
        self.bridge.register(name, sender)
        self.bridge.simulation_object_to_policy_object_id[sender.current_job] = name + " job"
        self.bridge.sim_objects_waiting_for_action.add(sender)
        return sender

    def test_real_store_fifth_occupant_plus_inflight135_blocks_later137_then_arrival_retires(self):
        arm, main = self.sender("arm"), self.sender("main")
        self.bridge.create_simulation_actions(PolicyDecision([action("arm", self.store.name(), "place_corridor_arm_robot")]), "135")
        self.assertEqual(self.store.available_quantity(), 1)
        self.env.run(till=2)  # Later decision137 occurs while the arm is still travelling.
        with self.assertRaisesRegex(ValueError, "unreserved capacity"):
            self.bridge.create_simulation_actions(PolicyDecision([action("main", self.store.name())]), "137")
        self.assertEqual(self.bridge._action_event_number, 1)
        self.assertEqual(len(self.bridge._destination_reservations), 1)
        arriving_job = arm.current_job
        destination = self.store
        class Inserter(sim.Component):
            def process(self):
                yield self.hold(1)
                yield self.to_store(destination, arriving_job)
        Inserter(env=self.env)
        self.env.run(till=4)
        self.assertIn(arriving_job, self.store.as_list())
        self.assertIs(arm.current_job, arriving_job)
        self.assertEqual(self.bridge._active_destination_reservations(), {})
        self.assertEqual(self.store.available_quantity(), 0)

    def test_real_request_action_release_changes_state_version_without_early_notify_release(self):
        sender = self.sender("main")
        self.bridge.create_simulation_actions(PolicyDecision([action("main", self.store.name())]), "first")
        self.bridge.notify_state_change(sender)
        self.assertIn(sender, self.bridge._destination_reservations)
        version = self.bridge._simulation_state_version
        self.bridge.request_action(sender)
        self.assertNotIn(sender, self.bridge._destination_reservations)
        self.assertEqual(self.bridge._simulation_state_version, version + 1)


if __name__ == "__main__":
    unittest.main()
