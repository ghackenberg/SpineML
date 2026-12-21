"""CPU-only checks of effective-capacity views; no simulation or training."""

from copy import deepcopy
import math
import unittest

from SpineML.Control.ActionGeneration.FlowSafety import (
    action_destination_store_id,
    apply_store_reservations,
    copy_snapshot_for_decision,
    reserve_destination_in_snapshot,
)


def store(store_id="buffer", free=3):
    return {"store_id": store_id, "count": 1, "capacity": 4,
            "available_capacity": free, "has_capacity": free > 0, "job_ids": ["J"]}


class FlowSafetyTests(unittest.TestCase):
    def snapshot(self):
        first = store()
        second = deepcopy(first)
        model = {"immutable_configuration": store()}
        routes = {"J": [{"machine_sequence": ["M"]}]}
        return {"configuration_model": model, "remaining_routes_by_job_id": routes,
                "simulation_object_states_by_id": {"robot": {"view": first, "alias": first},
                                                   "machine": {"nested": [second]}}}

    def views(self, snapshot):
        states = snapshot["simulation_object_states_by_id"]
        return states["robot"]["view"], states["machine"]["nested"][0]

    def test_only_three_actual_destination_types_are_reserved(self):
        for action_type in ("place_main_robot", "place_corridor_arm_robot", "process_machine_job"):
            self.assertEqual(action_destination_store_id(action_type, {"target_store_id": "buffer"}), "buffer")
            for payload in ({}, {"target_store_id": None}, {"target_store_id": 1}, {"target_store_id": " "}, None):
                with self.subTest(action_type=action_type, payload=payload), self.assertRaises(ValueError):
                    action_destination_store_id(action_type, payload)
        for action_type in ("pick_main_robot", "pick_corridor_arm_robot", "pick_machine_job", "wait_machine", "release_job"):
            self.assertIsNone(action_destination_store_id(action_type, {"target_store_id": "buffer"}))

    def test_decision_copy_preserves_model_routes_and_state_aliases_without_mutating_original(self):
        original = self.snapshot()
        copied = copy_snapshot_for_decision(original)
        self.assertIsNot(copied, original)
        self.assertIs(copied["configuration_model"], original["configuration_model"])
        self.assertIs(copied["remaining_routes_by_job_id"], original["remaining_routes_by_job_id"])
        states = copied["simulation_object_states_by_id"]
        self.assertIs(states["robot"]["view"], states["robot"]["alias"])
        reserve_destination_in_snapshot(copied, "place_main_robot", {"target_store_id": "buffer"})
        self.assertEqual([view["available_capacity"] for view in self.views(original)], [3, 3])
        self.assertEqual(original["configuration_model"]["immutable_configuration"]["available_capacity"], 3)

    def test_all_views_debit_once_per_alias_and_never_recalculate_from_count(self):
        snapshot = self.snapshot()
        before = deepcopy(snapshot)
        apply_store_reservations(snapshot, {"buffer": 1})
        self.assertEqual([view["available_capacity"] for view in self.views(snapshot)], [2, 2])
        self.assertEqual(reserve_destination_in_snapshot(snapshot, "place_main_robot", {"target_store_id": "buffer"}), 2)
        reserve_destination_in_snapshot(snapshot, "process_machine_job", {"target_store_id": "buffer"})
        for view in self.views(snapshot):
            self.assertEqual(view["available_capacity"], 0)
            self.assertFalse(view["has_capacity"])
            self.assertEqual((view["count"], view["capacity"], view["job_ids"]), (1, 4, ["J"]))
            self.assertEqual(set(view), set(before["simulation_object_states_by_id"]["robot"]["view"]))
        self.assertEqual(snapshot["configuration_model"], before["configuration_model"])
        stable = deepcopy(snapshot)
        with self.assertRaises(ValueError):
            reserve_destination_in_snapshot(snapshot, "place_corridor_arm_robot", {"target_store_id": "buffer"})
        self.assertEqual(snapshot, stable)

    def test_conflicting_full_view_is_atomic_for_all_views_and_all_destinations(self):
        snapshot = self.snapshot()
        snapshot["simulation_object_states_by_id"]["machine"]["nested"][0].update(available_capacity=0, has_capacity=False)
        before = deepcopy(snapshot)
        with self.assertRaises(ValueError):
            reserve_destination_in_snapshot(snapshot, "place_main_robot", {"target_store_id": "buffer"})
        self.assertEqual(snapshot, before)
        snapshot["simulation_object_states_by_id"]["extra"] = store("other", 0)
        before = deepcopy(snapshot)
        with self.assertRaises(ValueError):
            reserve_destination_in_snapshot(snapshot, "place_main_robot", {"target_store_id": "buffer"})
        self.assertEqual(snapshot, before)

    def test_existing_bookings_clamp_at_zero_but_new_bookings_remain_strict(self):
        snapshot = self.snapshot()
        apply_store_reservations(snapshot, {"buffer": 5})
        for view in self.views(snapshot):
            self.assertEqual(view["available_capacity"], 0)
            self.assertFalse(view["has_capacity"])
        apply_store_reservations(snapshot, {"buffer": 1})
        before = deepcopy(snapshot)
        with self.assertRaises(ValueError):
            reserve_destination_in_snapshot(snapshot, "place_main_robot", {"target_store_id": "buffer"})
        self.assertEqual(snapshot, before)

    def test_legacy_missing_views_and_non_destination_actions_are_noops(self):
        snapshot = {"configuration_model": {"store": store()}, "simulation_object_states_by_id": {}}
        before = deepcopy(snapshot)
        self.assertEqual(reserve_destination_in_snapshot(snapshot, "place_main_robot", {"target_store_id": "buffer"}), 0)
        self.assertIsNone(reserve_destination_in_snapshot(snapshot, "wait_main_robot", {}))
        apply_store_reservations(snapshot, {"buffer": 3})
        self.assertEqual(snapshot, before)
        self.assertEqual(copy_snapshot_for_decision({"configuration_model": {}}), {"configuration_model": {}})

    def test_invalid_counts_and_availability_are_rejected_without_writes(self):
        for count in (True, 1.0, -1, "1", None):
            snapshot = self.snapshot()
            before = deepcopy(snapshot)
            with self.subTest(count=count), self.assertRaises(ValueError):
                apply_store_reservations(snapshot, {"buffer": count})
            self.assertEqual(snapshot, before)
        for available in (True, -1, math.nan, "2"):
            snapshot = self.snapshot()
            self.views(snapshot)[0]["available_capacity"] = available
            with self.subTest(available=available), self.assertRaises(ValueError):
                apply_store_reservations(snapshot, {"buffer": 1})

    def test_infinite_capacity_and_zero_reservations_remain_safe(self):
        snapshot = {"simulation_object_states_by_id": {"x": store(free=math.inf)}}
        apply_store_reservations(snapshot, {"buffer": 100, "unknown": 0})
        self.assertEqual(snapshot["simulation_object_states_by_id"]["x"]["available_capacity"], math.inf)
        self.assertTrue(snapshot["simulation_object_states_by_id"]["x"]["has_capacity"])


if __name__ == "__main__":
    unittest.main()
