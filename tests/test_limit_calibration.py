"""Heuristic-derived limits use absolute completed-run endpoints, never mean makespan."""

from copy import deepcopy
from dataclasses import asdict
import math
import unittest
from unittest.mock import Mock, patch

from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
from SpineML.Control.RLPolicy.Shared.TrainingSetup import (
    calibrated_simulation_time_limit, calibrate_references,
)
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import (
    GlobalSimulationEvaluation, GlobalSimulationMetrics, GlobalSimulationWeights,
)


class LimitCalibrationTests(unittest.TestCase):
    def records(self):
        return [
            {"seed": 31, "simulation_end_time": 150.25, "elapsed_seconds": 1.0,
             "completed": True, "unfinished_jobs": 0},
            {"seed": 32, "simulation_end_time": 200.25, "elapsed_seconds": 2.0,
             "completed": True, "unfinished_jobs": 0},
        ]

    def test_limit_is_ceiling_of_maximum_endpoint_times_reserve_not_mean(self):
        records = self.records()
        before = deepcopy(records)
        result = calibrated_simulation_time_limit(records)
        self.assertEqual(result["max_simulation_time"], 401.0)
        self.assertEqual(result["safety_factor"], 2.0)
        self.assertEqual(result["observed_max_simulation_end_time"], 200.25)
        self.assertEqual(result["observed_min_simulation_end_time"], 150.25)
        self.assertEqual(result["sample_count"], 2)
        self.assertEqual(result["seeds"], [31, 32])
        self.assertEqual(records, before)
        result["run_statistics"][0]["simulation_end_time"] = 0
        self.assertEqual(records, before)

    def test_nonzero_scenario_start_is_not_subtracted_from_absolute_limit(self):
        records = self.records()
        for record in records:
            record.update(makespan=10.0, simulation_end_time=1010.5)
        self.assertEqual(calibrated_simulation_time_limit(records)["max_simulation_time"], 2021.0)

    def test_custom_reserve_is_explicit(self):
        self.assertEqual(calibrated_simulation_time_limit(self.records(), safety_factor=1.5)
                         ["max_simulation_time"], 301.0)

    def test_requires_multiple_distinct_successful_seeds(self):
        records = self.records()
        for values in ([], records[:1], [records[0], records[0]]):
            with self.subTest(records=values), self.assertRaises(ValueError):
                calibrated_simulation_time_limit(values)
        for update in ({"completed": False}, {"unfinished_jobs": 1}, {"unfinished_jobs": True},
                       {"seed": True}, {"seed": -1}):
            values = deepcopy(records)
            values[1].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                calibrated_simulation_time_limit(values)

    def test_rejects_nonfinite_missing_or_invalid_measurements_and_factors(self):
        for factor in (None, True, 0, 1, -2, math.inf, math.nan, "2"):
            with self.subTest(factor=factor), self.assertRaises(ValueError):
                calibrated_simulation_time_limit(self.records(), safety_factor=factor)
        for key in ("simulation_end_time", "elapsed_seconds"):
            for value in (None, True, -1, math.inf, math.nan, "10"):
                records = self.records()
                records[1][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    calibrated_simulation_time_limit(records)
        for end_time in (0, 1e308):
            records = self.records()
            for record in records:
                record["simulation_end_time"] = end_time
            with self.subTest(end_time=end_time), self.assertRaises(ValueError):
                calibrated_simulation_time_limit(records)

    def test_reference_calculation_collects_same_runs_and_does_not_change_metrics(self):
        weights = GlobalSimulationWeights(5, 4, 1, 1, 3, 4, 3)
        initial = GlobalSimulationEvaluation(weights)
        runner = Mock()
        metrics = GlobalSimulationMetrics(10.0, 4.0, 3.0, 2.0, total_jobs=1, completed_jobs=1)

        def run(policy, seed):
            runner.last_run_statistics = next(record for record in self.records() if record["seed"] == seed)
            return metrics

        runner.run_policy.side_effect = run
        factory = Mock(weights=HeuristicWeights())
        with patch("SpineML.SimulationExecution.ModelLoader.load_layout_and_scenario", return_value=(None, None)), \
                patch("SpineML.SimulationExecution.SimulationRunner.SimulationRunner", return_value=runner), \
                patch("SpineML.Control.HeuristicPolicy.HeuristicPolicyFactory.HeuristicPolicyFactory", return_value=factory):
            evaluation, report = calibrate_references("fixture.py", (31, 32), global_evaluation=initial)
        self.assertEqual(runner.run_policy.call_count, 2)
        self.assertEqual(report["reference_values"]["makespan"], 10.0)
        self.assertEqual(report["limit_calibration"]["max_simulation_time"], 401.0)
        self.assertEqual(report["metrics_by_seed"][0]["metrics"], asdict(metrics))
        self.assertEqual(evaluation.weights, weights)
        self.assertIsNone(initial.baseline_reference_values)

    def test_invalid_calibration_is_rejected_before_loading_or_running_factory(self):
        with patch("SpineML.SimulationExecution.ModelLoader.load_layout_and_scenario") as load:
            for seeds, factor in (((31,), 2), ((31, 31), 2), ((31, 32), 1)):
                with self.subTest(seeds=seeds, factor=factor), self.assertRaises(ValueError):
                    calibrate_references("fixture.py", seeds, limit_safety_factor=factor)
            load.assert_not_called()

    def test_explicit_limit_can_keep_a_single_reference_seed_without_calibration(self):
        weights = GlobalSimulationWeights(5, 4, 1, 1, 3, 4, 3)
        metrics = GlobalSimulationMetrics(10.0, 4.0, 3.0, 2.0, total_jobs=1, completed_jobs=1)
        runner = Mock(last_run_statistics=self.records()[0])
        runner.run_policy.return_value = metrics
        with patch("SpineML.SimulationExecution.ModelLoader.load_layout_and_scenario", return_value=(None, None)), \
                patch("SpineML.SimulationExecution.SimulationRunner.SimulationRunner", return_value=runner), \
                patch("SpineML.Control.HeuristicPolicy.HeuristicPolicyFactory.HeuristicPolicyFactory",
                      return_value=Mock(weights=HeuristicWeights())):
            _, report = calibrate_references("fixture.py", (31,),
                                             global_evaluation=GlobalSimulationEvaluation(weights),
                                             limit_safety_factor=None)
        self.assertNotIn("limit_calibration", report)
        self.assertEqual(report["seeds"], [31])


if __name__ == "__main__":
    unittest.main()
