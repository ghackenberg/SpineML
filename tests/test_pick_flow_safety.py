"""Small CPU-only equivalents of the captured step133 capacity trap."""

from copy import deepcopy
import unittest

from SpineML.Control.ActionGeneration.ActionGenerator import SpineActionGenerator
from SpineML.Control.ActionGeneration.FlowSafety import apply_store_reservations, copy_snapshot_for_decision
from SpineML.SimulationInterface.InterfaceTypes import PolicyObservation


def job(job_id, *, selected=None, routes=(), finished=False):
    return {"job_id": job_id, "processing_state": "Finished" if finished else "Intermediate",
            "target_product_type_name": "Finished", "general_state": "intact", "downgraded": False,
            "latest_end_time": 150.0, "selected_operation_id": "finish" if selected else None,
            "selected_machine_id": selected, "routes": list(routes)}


def store(name, capacity, jobs=(), free=None):
    jobs = list(jobs)
    available = capacity - len(jobs) if free is None else free
    return {"store_id": name, "capacity": capacity, "count": len(jobs), "available_capacity": available,
            "has_capacity": available > 0, "has_items": bool(jobs), "job_summaries": jobs}


class FixtureGenerator(SpineActionGenerator):
    def selectable_routes_for_job(self, item, layout_id, model):
        # Tiny route fixture; actual loaded Place methods and fixed-route branch are unchanged.
        return [dict(route) for route in item.get("routes", ())]


def snapshot():
    unsafe = job("Bracket B:2", selected="precision")
    output_a = job("Housing A:0", routes=[{"next_operation_id": "finish", "next_machine_id": "finishing"}])
    output_b = job("Housing A:1", routes=[{"next_operation_id": "mill", "next_machine_id": "basic"}])
    own = store("Near left", 6, [unsafe], free=0)
    other = store("Near right", 6)
    main = store("Near main", 6, free=0)
    basic_in = store("basic in", 2)
    precision_in = store("precision in", 3, free=0)
    basic_out = store("basic out", 2)
    precision_out = store("precision out", 2, [output_a, output_b])
    arm = {"object_type": "corridor_arm_robot", "object_id": "arm", "current_job_id": None,
           "current_job_summary": None, "corridor_id": "Near", "storage_in_time": 3,
           "storage_out_time": 2, "machine_names": ["basic", "precision"],
           "sim_corridor_store_arm_input": own, "sim_corridor_store_other_arm_input": other,
           "sim_corridor_store_main": main,
           "machine_storages": [{"machine_index": 0, "machine_name": "basic", "sim_machine_id": "basic-runtime",
                                 "input": basic_in, "output": basic_out},
                                {"machine_index": 1, "machine_name": "precision", "sim_machine_id": "precision-runtime",
                                 "input": precision_in, "output": precision_out}]}
    model = {"machines_by_id": {"basic": {"corridor_id": "Near", "left": True},
                                 "precision": {"corridor_id": "Near", "left": True},
                                 "finishing": {"corridor_id": "Near", "left": False}},
             "corridors_by_id": {"Near": {"layout_id": "L", "storage_in_time": 3, "storage_out_time": 2}},
             "layouts_by_id": {"L": {"corridor_ids": ["Near"]}}}
    main_robot = {"object_type": "main_robot", "object_id": "main", "current_job_id": None,
                  "current_job_summary": None, "layout_id": "L", "storage_in_time": 2, "storage_out_time": 3,
                  "start_storage": store("start", 500), "end_storage": store("end", 500),
                  "corridor_storages": [{"corridor_id": "Near", "main": main, "left": own, "right": other}]}
    return {"time": 224.59879024162692, "configuration_model": model,
            "remaining_routes_by_job_id": {}, "simulation_object_states_by_id": {"arm": arm, "main": main_robot}}


class PickFlowSafetyTests(unittest.TestCase):
    def setUp(self):
        self.generator = FixtureGenerator()
        self.snapshot = snapshot()

    def observation(self, object_id="arm"):
        return PolicyObservation(self.snapshot, object_id)

    def selected_jobs(self, actions):
        return [action["payload"]["selected_job_id"] for action in actions if action["action_type"].startswith("pick_")]

    def test_captured_step133_trap_drops_fixed_route_input_but_keeps_output_drains(self):
        before = deepcopy(self.snapshot)
        actions = self.generator.generate_actions(self.observation())
        self.assertEqual(self.selected_jobs(actions), ["Housing A:0", "Housing A:1"])
        self.assertEqual(actions[-1], {"action_type": "wait_corridor_arm_robot", "payload": {}})
        self.assertEqual(self.snapshot, before)
        # Fixed selection to full precision input is not silently rerouted to the free basic input.
        self.assertNotIn("Bracket B:2", self.selected_jobs(actions))

    def test_order_and_original_pick_payloads_priorities_are_unchanged(self):
        arm = self.snapshot["simulation_object_states_by_id"]["arm"]
        unfiltered = self.generator.create_pick_actions_for_store(
            "pick_corridor_arm_robot", "machine_output_storage", arm["machine_storages"][1]["output"],
            {"sim_machine_id": "precision-runtime", "machine_index": 1}, current_time=self.snapshot["time"])
        actual = self.generator.create_corridor_arm_robot_pick_actions(self.observation())
        self.assertEqual(actual[:-1], unfiltered)
        self.assertIn("queue_priority", actual[0]["payload"])

    def test_free_fixed_target_restores_input_pick_without_any_route_changes(self):
        arm = self.snapshot["simulation_object_states_by_id"]["arm"]
        arm["machine_storages"][1]["input"].update(available_capacity=1, has_capacity=True)
        actions = self.generator.generate_actions(self.observation())
        self.assertEqual(self.selected_jobs(actions), ["Bracket B:2", "Housing A:0", "Housing A:1"])
        self.assertEqual(arm["sim_corridor_store_arm_input"]["job_summaries"][0]["selected_machine_id"], "precision")

    def test_if_every_unload_target_is_full_wait_remains_selectable(self):
        arm = self.snapshot["simulation_object_states_by_id"]["arm"]
        arm["sim_corridor_store_other_arm_input"].update(available_capacity=0, has_capacity=False)
        arm["machine_storages"][0]["input"].update(available_capacity=0, has_capacity=False)
        self.assertEqual(self.generator.generate_actions(self.observation()),
                         [{"action_type": "wait_corridor_arm_robot", "payload": {}}])

    def test_existing_effective_reservations_are_honored_by_pick_guard(self):
        local = copy_snapshot_for_decision(self.snapshot)
        apply_store_reservations(local, {"Near right": 6})
        actions = self.generator.generate_actions(PolicyObservation(local, "arm"))
        self.assertEqual(self.selected_jobs(actions), ["Housing A:1"])
        self.assertEqual(self.snapshot["simulation_object_states_by_id"]["arm"]["sim_corridor_store_other_arm_input"]["available_capacity"], 6)

    def test_main_robot_rejects_pick_without_current_place_and_keeps_finished_job_if_end_free(self):
        main = self.snapshot["simulation_object_states_by_id"]["main"]
        incoming = job("new", routes=[{"next_operation_id": "mill", "next_machine_id": "precision"}])
        completed = job("finished", finished=True)
        main["start_storage"] = store("start", 500, [incoming])
        main["corridor_storages"][0]["main"] = store("Near main", 6, [completed])
        actions = self.generator.generate_actions(self.observation("main"))
        self.assertEqual(self.selected_jobs(actions), ["finished"])
        self.assertEqual(actions[-1]["action_type"], "wait_main_robot")
        main["end_storage"].update(available_capacity=0, has_capacity=False)
        self.assertEqual(self.generator.generate_actions(self.observation("main")),
                         [{"action_type": "wait_main_robot", "payload": {}}])

    def test_finished_arm_job_requires_main_capacity(self):
        arm = self.snapshot["simulation_object_states_by_id"]["arm"]
        arm["machine_storages"][1]["output"] = store("precision out", 2, [job("done", finished=True)])
        self.assertEqual(self.selected_jobs(self.generator.generate_actions(self.observation())), [])
        arm["sim_corridor_store_main"].update(available_capacity=1, has_capacity=True)
        self.assertEqual(self.selected_jobs(self.generator.generate_actions(self.observation())), ["done"])


if __name__ == "__main__":
    unittest.main()
