"""Runner timing telemetry with a mocked Salabim pipeline; no live training."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics


runner_module = importlib.import_module("SpineML.SimulationExecution.SimulationRunner")


class SimulationRunStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.environment = Mock()
        self.environment.now.return_value = 17.0
        self.policy = Mock()
        self.layout = object()
        self.scenario = object()
        self.job = SimpleNamespace(
            order=SimpleNamespace(earliest_start_time=10.0, latest_end_time=12.0),
            completed_time=15.0,
            defect_count=0,
            rework_count=0,
            general_state=SimpleNamespace(get=lambda: "intact"),
            downgraded=False,
        )
        self.sim_layout = SimpleNamespace(
            store_start=object(),
            sim_main_robot=SimpleNamespace(
                state_move=SimpleNamespace(
                    value=SimpleNamespace(value_duration=lambda state: 0.0)
                )
            ),
            sim_corridors=[],
            simMachines=lambda: [],
        )
        self.sim_scenario = SimpleNamespace(
            sim_orders=[SimpleNamespace(sim_jobs=[self.job])]
        )
        self.yieldless = self.patch(runner_module.sim, "yieldless")
        self.make_environment = self.patch(
            runner_module.sim, "Environment", return_value=self.environment
        )
        self.make_bridge = self.patch(runner_module, "SimulationBridge")
        self.make_layout = self.patch(
            runner_module, "SimLayout", return_value=self.sim_layout
        )
        self.make_scenario = self.patch(
            runner_module, "SimScenario", return_value=self.sim_scenario
        )
        self.seed_random = self.patch(runner_module.random, "seed")
        self.patch(runner_module.SimMachine, "QUALITY_SEED")
        self.timer = self.patch(
            runner_module, "perf_counter", side_effect=[100.0, 100.25]
        )
        self.runner = runner_module.SimulationRunner(
            self.layout, self.scenario, till=80.0
        )

    def patch(self, target, attribute, **options):
        patcher = patch.object(target, attribute, **options)
        result = patcher.start()
        self.addCleanup(patcher.stop)
        return result

    def test_absolute_endpoint_is_not_makespan_with_nonzero_release_time(self):
        self.assertIsNone(self.runner.last_run_statistics)

        metrics = self.runner.run_policy(self.policy, seed=27)

        self.assertIsInstance(metrics, GlobalSimulationMetrics)
        self.assertEqual(metrics.makespan, 5.0)
        self.assertEqual(metrics.completed_jobs, 1)
        self.assertEqual(
            self.runner.last_run_statistics,
            {
                "seed": 27,
                "simulation_end_time": 17.0,
                "elapsed_seconds": 0.25,
                "completed": True,
                "unfinished_jobs": 0,
            },
        )
        self.yieldless.assert_called_once_with(False)
        self.seed_random.assert_called_once_with(27)
        self.assertEqual(runner_module.SimMachine.QUALITY_SEED, 27)
        self.make_environment.assert_called_once_with(
            time_unit="hours", random_seed=27
        )
        # The original policy is passed through, with no counting proxy or cap.
        self.make_bridge.assert_called_once_with(self.policy, env=self.environment)
        self.make_layout.assert_called_once_with(
            self.layout,
            self.scenario,
            self.make_bridge.return_value,
            env=self.environment,
        )
        self.make_scenario.assert_called_once_with(
            self.layout,
            self.scenario,
            self.sim_layout.store_start,
            self.make_bridge.return_value,
            env=self.environment,
        )
        self.environment.run.assert_called_once_with(till=80.0)

    def test_existing_metrics_return_value_is_not_wrapped_or_changed(self):
        expected = GlobalSimulationMetrics(makespan=5.0, total_tardiness=3.0)
        with patch.object(
            self.runner, "collect_global_metrics", return_value=expected
        ) as collect:
            actual = self.runner.run_policy(self.policy, seed=27)

        self.assertIs(actual, expected)
        collect.assert_called_once_with(self.sim_layout, self.sim_scenario, 17.0)
        self.assertTrue(self.runner.last_run_statistics["completed"])

    def test_controlled_completion_stop_still_records_success(self):
        self.environment.run.side_effect = runner_module.sim.SimulationStopped

        metrics = self.runner.run_policy(self.policy, seed=27)

        self.assertEqual(metrics.unfinished_jobs, 0)
        self.assertTrue(self.runner.last_run_statistics["completed"])
        self.assertEqual(self.runner.last_run_statistics["simulation_end_time"], 17.0)

    def test_unfinished_run_preserves_rejection_and_records_job_count(self):
        self.job.completed_time = None

        with self.assertRaisesRegex(RuntimeError, "1 job\\(s\\).*unfinished"):
            self.runner.run_policy(self.policy, seed=27)

        self.assertFalse(self.runner.last_run_statistics["completed"])
        self.assertEqual(self.runner.last_run_statistics["unfinished_jobs"], 1)
        self.assertEqual(self.runner.last_run_statistics["simulation_end_time"], 17.0)
        self.assertEqual(self.runner.last_run_statistics["elapsed_seconds"], 0.25)

    def test_runtime_failure_resets_prior_success_and_retains_latest_endpoint(self):
        self.timer.side_effect = [100.0, 100.25, 200.0, 200.75]
        self.runner.run_policy(self.policy, seed=27)
        previous = self.runner.last_run_statistics
        self.environment.now.return_value = 31.0
        self.environment.run.side_effect = RuntimeError("fixture run failure")

        with self.assertRaisesRegex(RuntimeError, "fixture run failure"):
            self.runner.run_policy(self.policy, seed=28)

        self.assertIsNot(self.runner.last_run_statistics, previous)
        self.assertTrue(previous["completed"])
        self.assertEqual(previous["seed"], 27)
        self.assertEqual(
            self.runner.last_run_statistics,
            {
                "seed": 28,
                "simulation_end_time": 31.0,
                "elapsed_seconds": 0.75,
                "completed": False,
                "unfinished_jobs": None,
            },
        )

    def test_environment_setup_failure_clears_previous_endpoint_and_job_count(self):
        self.timer.side_effect = [100.0, 100.25, 200.0, 200.5]
        self.runner.run_policy(self.policy, seed=27)
        self.make_environment.side_effect = RuntimeError("fixture setup failure")

        with self.assertRaisesRegex(RuntimeError, "fixture setup failure"):
            self.runner.run_policy(self.policy, seed=28)

        self.assertEqual(
            self.runner.last_run_statistics,
            {
                "seed": 28,
                "simulation_end_time": None,
                "elapsed_seconds": 0.5,
                "completed": False,
                "unfinished_jobs": None,
            },
        )

    def test_metric_collection_failure_is_not_reported_as_completed(self):
        with patch.object(
            self.runner,
            "collect_global_metrics",
            side_effect=ValueError("fixture metrics failure"),
        ):
            with self.assertRaisesRegex(ValueError, "fixture metrics failure"):
                self.runner.run_policy(self.policy, seed=27)

        self.assertFalse(self.runner.last_run_statistics["completed"])
        self.assertIsNone(self.runner.last_run_statistics["unfinished_jobs"])
        self.assertEqual(self.runner.last_run_statistics["simulation_end_time"], 17.0)
        self.assertEqual(self.runner.last_run_statistics["elapsed_seconds"], 0.25)

    def test_unavailable_endpoint_does_not_replace_original_runtime_failure(self):
        self.environment.run.side_effect = RuntimeError("fixture original failure")
        self.environment.now.side_effect = ValueError("unavailable clock")

        with self.assertRaisesRegex(RuntimeError, "fixture original failure"):
            self.runner.run_policy(self.policy, seed=27)

        self.assertFalse(self.runner.last_run_statistics["completed"])
        self.assertIsNone(self.runner.last_run_statistics["simulation_end_time"])
        self.assertEqual(self.runner.last_run_statistics["elapsed_seconds"], 0.25)


if __name__ == "__main__":
    unittest.main()
