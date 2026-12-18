"""Deterministic Dreamer scoring uses the same production metrics and RLReward."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


class DreamerFixedRewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if any(importlib.util.find_spec(name) is None for name in ("gymnasium", "salabim")):
            raise unittest.SkipTest("Optional simulation dependencies missing")
        from SpineML.Control.RLPolicy.Dreamer.DreamerStateAdapter import (
            DreamerStateAdapter, InvalidImaginedState,
        )
        from SpineML.Control.RLPolicy.Shared.SpineRLEnv import SpineRLEnv
        from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import (
            GlobalSimulationEvaluation, GlobalSimulationWeights,
        )
        cls.adapter_class = DreamerStateAdapter
        cls.invalid = InvalidImaginedState
        cls.evaluation = GlobalSimulationEvaluation(
            GlobalSimulationWeights(
                makespan=1.0, total_tardiness=2.0, total_transport_time=3.0,
                tool_change_time=4.0, rework_job_penalty=5.0,
                scrap_job_penalty=6.0, downgrade_job_penalty=7.0,
            ),
            baseline_reference_values={
                "makespan": 11.0, "total_tardiness": 12.0,
                "total_transport_time": 13.0, "tool_change_time": 14.0,
            },
        )
        model = Path(__file__).resolve().parents[1] / "sources/examples/normal/example-5.py"
        environment = SpineRLEnv(model, cls.evaluation, response_timeout=30.0, include_debug_info=False)
        try:
            observation, _ = environment.reset(seed=17)
            cls.initial_state = deepcopy({name: observation[name] for name in ("context", "entities")})
            cls.metadata = DreamerStateAdapter.capture(environment.encoder, environment._request)
            cls.metadata["reward_context"] = {
                "global_weights": asdict(cls.evaluation.weights),
                "reference_values": dict(cls.evaluation.baseline_reference_values),
                "max_simulation_time": 100.0,
            }
        finally:
            environment.close()

    def setUp(self):
        self.adapter = self.adapter_class(self.metadata)
        self.state = deepcopy(self.initial_state)

    def _context(self, time, current=None):
        from SpineML.Control.RLPolicy.Shared.ObservationSchema import CONTEXT_FIELDS
        self.state["context"] = self.adapter.encoder.fields.encode(CONTEXT_FIELDS, {
            "time": float(time), "current_object_id": current,
            "policy_trigger_sender_ids": [],
        })

    def _job_rows(self):
        templates = self.metadata["snapshot"]["simulation_object_states_by_id"]
        return [(index, key) for index, key in enumerate(self.metadata["row_keys"]["objects"])
                if templates[key]["object_type"] == "order_job"]

    def _set_job(self, index, field, value):
        from SpineML.Control.RLPolicy.Shared.ObservationSchema import OBJECT_FIELDS
        _, descriptor, offset = next(item for item in self.adapter._column_offsets(OBJECT_FIELDS)
                                     if item[0] == field)
        encoded = self.adapter.encoder.fields.encode(descriptor, value)
        self.state["entities"]["objects"][index, offset:offset + len(encoded)] = encoded

    def _finish_jobs(self, time=10.0, *, due=True):
        templates = self.metadata["snapshot"]["simulation_object_states_by_id"]
        for index, key in self._job_rows():
            self._set_job(index, "completed_time", float(time))
            self._set_job(index, "due_state", ("late" if time > templates[key]["latest_end_time"] else "on-time") if due else None)

    def _runner_metrics(self, observation, times):
        from SpineML.SimulationExecution.SimulationRunner import SimulationRunner
        jobs = []
        states = observation.simulation_configuration_snapshot["simulation_object_states_by_id"]
        for state in states.values():
            if state["object_type"] != "order_job":
                continue
            jobs.append(SimpleNamespace(
                completed_time=state["completed_time"], defect_count=state["defect_count"],
                rework_count=state["rework_count"], downgraded=state["downgraded"],
                general_state=SimpleNamespace(get=lambda value=state["general_state"]: value),
                order=SimpleNamespace(earliest_start_time=state["earliest_start_time"],
                                      latest_end_time=state["latest_end_time"]),
            ))
        robot = SimpleNamespace(state_move=SimpleNamespace(value=SimpleNamespace(
            value_duration=lambda name: times[0] if name == "moving_x" else 0.0,
        )))
        machine = SimpleNamespace(state=SimpleNamespace(value=SimpleNamespace(
            value_duration=lambda name: times[1] if name == "mounting" else 0.0,
        )))
        layout = SimpleNamespace(sim_main_robot=robot, sim_corridors=[], simMachines=lambda: [machine])
        scenario = SimpleNamespace(sim_orders=[SimpleNamespace(sim_jobs=jobs)])
        return SimulationRunner(None, None).collect_global_metrics(
            layout, scenario, observation.simulation_configuration_snapshot["time"],
        )

    def test_intermediate_reward_is_zero_without_calling_end_evaluator(self):
        self._context(2.0)
        from SpineML.Control.RLPolicy.Shared.RLReward import RLReward
        with patch.object(RLReward, "evaluate", side_effect=AssertionError("Not an episode end")):
            result = self.adapter.evaluate_reward(self.state, [1.5, 0.2])
        self.assertEqual(result["reward"], 0.0)
        self.assertEqual(result["continuation"], 1.0)
        self.assertFalse(result["terminated"] or result["truncated"])

    def test_successful_final_state_uses_real_metrics_and_reward(self):
        self._context(12.0)
        self._finish_jobs(10.0)
        job_rows = self._job_rows()
        self._set_job(job_rows[0][0], "rework_count", 2.0)
        self._set_job(job_rows[0][0], "defect_count", 3.0)
        self._set_job(job_rows[1][0], "general_state", "scrap")
        self._set_job(job_rows[2][0], "downgraded", True)
        result = self.adapter.evaluate_reward(self.state, [4.5, 0.75])
        observation, _, _ = self.adapter.decode(self.state, require_decision=False)
        expected = self._runner_metrics(observation, [4.5, 0.75])
        self.assertEqual(asdict(result["metrics"]), asdict(expected))
        from SpineML.Control.RLPolicy.Shared.RLReward import RLReward
        expected_reward, expected_info = RLReward(self.evaluation).evaluate(
            expected, terminated=True, truncated=False,
        )
        self.assertEqual(result["reward"], expected_reward)
        self.assertEqual(result["info"], expected_info)
        self.assertTrue(result["terminated"])
        self.assertFalse(result["truncated"])
        self.assertEqual(result["continuation"], 0.0)

    def test_unfinished_time_limit_is_minus_one(self):
        self._context(100.0)
        result = self.adapter.evaluate_reward(self.state, [5.0, 0.5])
        self.assertEqual(result["reward"], -1.0)
        self.assertFalse(result["terminated"])
        self.assertTrue(result["truncated"])
        observation, _, _ = self.adapter.decode(self.state, require_decision=False)
        self.assertEqual(asdict(result["metrics"]), asdict(self._runner_metrics(observation, [5.0, 0.5])))

    def test_encoded_time_limit_roundoff_is_not_mistaken_for_ongoing(self):
        for limit in (0.001, 1.1, 100.0, 10000.0):
            metadata = deepcopy(self.metadata)
            metadata["reward_context"]["max_simulation_time"] = limit
            self.adapter = self.adapter_class(metadata)
            self._context(limit)
            result = self.adapter.evaluate_reward(self.state, [0.0, 0.0])
            with self.subTest(limit=limit):
                self.assertTrue(result["truncated"])
                self.assertEqual(result["reward"], -1.0)

    def test_before_limit_does_not_finish_at_an_imagination_window_boundary(self):
        self._context(15.0)
        result = self.adapter.evaluate_reward(self.state, [0.0, 0.0])
        self.assertFalse(result["terminated"] or result["truncated"])
        self.assertEqual(result["reward"], 0.0)

    def test_state_beyond_configured_time_limit_is_rejected_even_if_jobs_finished(self):
        self._context(101.0)
        self._finish_jobs(10.0)
        with self.assertRaisesRegex(self.invalid, "simulation-time limit"):
            self.adapter.evaluate_reward(self.state, [0.0, 0.0])

    def test_completion_at_exact_time_limit_keeps_real_environment_priority(self):
        self._context(100.0)
        self._finish_jobs(10.0)
        result = self.adapter.evaluate_reward(self.state, [0.0, 0.0])
        self.assertTrue(result["terminated"])
        self.assertFalse(result["truncated"])
        self.assertGreater(result["reward"], 0.0)

    def test_completion_timestamp_without_completion_action_is_not_terminal(self):
        self._context(12.0)
        self._finish_jobs(10.0, due=False)
        result = self.adapter.evaluate_reward(self.state, [0.0, 0.0])
        self.assertFalse(result["terminated"])
        self.assertEqual(result["reward"], 0.0)

    def test_real_request_before_completion_watcher_stop_is_not_terminal(self):
        current = self.metadata["snapshot"]["simulation_object_states_by_id"]
        self._context(12.0, current=next(iter(current)))
        self._finish_jobs(10.0)
        result = self.adapter.evaluate_reward(self.state, [0.0, 0.0])
        self.assertFalse(result["terminated"])
        self.assertEqual(result["reward"], 0.0)

    def test_default_candidate_generation_still_requires_a_requester(self):
        self._context(12.0)
        self._finish_jobs(10.0)
        with self.assertRaises(self.invalid):
            self.adapter.generate(self.state)

    def test_missing_fixed_evaluator_configuration_is_a_data_error(self):
        metadata = deepcopy(self.metadata)
        metadata.pop("reward_context")
        adapter = self.adapter_class(metadata)
        with self.assertRaisesRegex(ValueError, "reward_context") as error:
            adapter.evaluate_reward(self.state, [0.0, 0.0])
        self.assertNotIsInstance(error.exception, self.invalid)

    def test_invalid_metric_values_are_rejected(self):
        for values in ([-1.0, 0.0], [math.inf, 0.0], [0.0, math.nan], [0.0]):
            with self.subTest(values=values), self.assertRaises(self.invalid):
                self.adapter.evaluate_reward(self.state, values)

    def test_invalid_completion_times_are_rejected(self):
        self._context(2.0)
        first = self._job_rows()[0][0]
        for value in (-1.0, 3.0, math.inf):
            self._set_job(first, "completed_time", value)
            with self.subTest(completed_time=value), self.assertRaises(self.invalid):
                self.adapter.evaluate_reward(self.state, [0.0, 0.0])

    def test_invalid_counter_is_rejected(self):
        self._set_job(self._job_rows()[0][0], "rework_count", 0.5)
        with self.assertRaises(self.invalid):
            self.adapter.evaluate_reward(self.state, [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
