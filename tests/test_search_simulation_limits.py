"""Finite search runs, using fake Salabim components and no worker processes."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock


SOURCES = Path(__file__).resolve().parents[1] / "sources" / "SpineML"


class FakeSimulationStopped(Exception):
    pass


class FakeEnvironment:
    def __init__(self, *, stop_time=25.0, orders=(), run_error=None):
        self.stop_time = stop_time
        self.orders = orders
        self.run_error = run_error
        self.time = 0.0
        self.run_calls = []

    def run(self, *, till):
        self.run_calls.append(till)
        self.time = min(till, self.stop_time)
        if self.run_error is not None:
            raise self.run_error

    def now(self):
        return self.time


class StubComponent:
    def __init__(self, *args, env, **kwargs):
        self.store_start = object()
        self.sim_orders = env.orders
        self.sim_corridors = []
        durations = {"moving_x": 2.0, "moving_y": 3.0, "moving_z": 1.0}
        self.sim_main_robot = SimpleNamespace(
            state_move=SimpleNamespace(value=SimpleNamespace(value_duration=durations.get)),
        )

    def simMachines(self):
        return []


def make_job(completed_time, *, defects=0, reworks=0):
    return SimpleNamespace(
        completed_time=completed_time,
        defect_count=defects,
        rework_count=reworks,
        general_state=SimpleNamespace(get=lambda: "intact"),
        downgraded=False,
        order=SimpleNamespace(earliest_start_time=0.0, latest_end_time=3.0),
    )


def load_modules():
    """Import only the modules under test, never SpineML's eager package tree."""
    prefix = "_search_simulation_limits_fixture"
    modules = {}
    for suffix in ("", ".Configuration", ".Simulation", ".SimulationInterface",
                   ".SimulationExecution", ".GlobalEvaluation"):
        package = ModuleType(prefix + suffix)
        package.__path__ = []
        modules[package.__name__] = package
    for suffix in (".Simulation.SimMachine", ".SimulationInterface.PolicyInterface",
                   ".SimulationInterface.SimulationBridge", ".SimulationExecution.FactoryLoader"):
        module = ModuleType(prefix + suffix)
        modules[module.__name__] = module
    modules[prefix + ".Configuration"].Layout = object
    modules[prefix + ".Configuration"].Scenario = object
    modules[prefix + ".Simulation"].SimLayout = StubComponent
    modules[prefix + ".Simulation"].SimScenario = StubComponent
    modules[prefix + ".Simulation.SimMachine"].SimMachine = type("StubMachine", (), {})
    modules[prefix + ".SimulationInterface.PolicyInterface"].Policy = object
    modules[prefix + ".SimulationInterface.SimulationBridge"].SimulationBridge = StubComponent
    loader = modules[prefix + ".SimulationExecution.FactoryLoader"]
    loader._resolve_model_path = Path
    loader.load_layout_and_scenario = lambda path: (object(), object())
    fake_sim = ModuleType("salabim")
    fake_sim.inf = float("inf")
    fake_sim.yieldless = lambda value: None
    fake_sim.Environment = FakeEnvironment
    fake_sim.SimulationStopped = FakeSimulationStopped
    modules["salabim"] = fake_sim

    def load(suffix, relative_path):
        name = prefix + suffix
        spec = importlib.util.spec_from_file_location(name, SOURCES / relative_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    with mock.patch.dict(sys.modules, modules):
        metrics = load(".GlobalEvaluation.GlobalSimulationEvaluation",
                       "GlobalEvaluation/GlobalSimulationEvaluation.py")
        runner = load(".SimulationExecution.SimulationRunner", "SimulationExecution/SimulationRunner.py")
        parallel = load(".SimulationExecution.ParallelSimulationRunner",
                        "SimulationExecution/ParallelSimulationRunner.py")
    return runner, parallel, metrics


RUNNER, PARALLEL, METRICS = load_modules()


class RequestValidationTests(unittest.TestCase):
    def test_legacy_defaults_and_positive_finite_limits(self):
        factory = lambda seed: object()
        request = PARALLEL.SimulationRunRequest(factory, 7)
        self.assertIs(request.policy_factory, factory)
        self.assertEqual(request.seed, 7)
        self.assertIsNone(request.max_simulation_time)
        self.assertIs(request.allow_incomplete, False)
        for limit in (0.25, 1, 25.0):
            with self.subTest(limit=limit):
                request = PARALLEL.SimulationRunRequest(factory, 7, limit, True)
                self.assertEqual(request.max_simulation_time, limit)
                self.assertIs(request.allow_incomplete, True)

    def test_invalid_limits_raise(self):
        for limit in (0, -1.0, float("nan"), float("inf"), -float("inf"),
                      True, False, "25", object()):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                PARALLEL.SimulationRunRequest(lambda seed: object(), 7,
                                             max_simulation_time=limit)

    def test_allow_incomplete_requires_a_bool(self):
        for value in (0, 1, None, "false", [], object()):
            with self.subTest(value=value), self.assertRaises(ValueError):
                PARALLEL.SimulationRunRequest(lambda seed: object(), 7,
                                             allow_incomplete=value)


class SimulationRunnerTests(unittest.TestCase):
    def setUp(self):
        self.orders = [SimpleNamespace(sim_jobs=[
            make_job(4.0, defects=1, reworks=1),
            make_job(None, defects=2, reworks=1),
        ])]
        self.environment = FakeEnvironment(orders=self.orders)
        self.runner = RUNNER.SimulationRunner(object(), object(), till=12.5)
        self.environment_factory = mock.patch.object(
            RUNNER.sim, "Environment", return_value=self.environment,
        ).start()
        self.addCleanup(mock.patch.stopall)

    def test_allowed_incomplete_run_returns_actual_metrics_and_statistics(self):
        result = self.runner.run_policy(object(), 7, allow_incomplete=True)
        self.assertIsInstance(result, METRICS.GlobalSimulationMetrics)
        self.assertEqual(self.environment.run_calls, [12.5])
        self.assertEqual(result.total_jobs, 2)
        self.assertEqual(result.completed_jobs, 1)
        self.assertEqual(result.unfinished_jobs, 1)
        self.assertEqual(result.intact_jobs, 1)
        self.assertEqual(result.makespan, 4.0)
        self.assertEqual(result.total_tardiness, 1.0)
        self.assertEqual(result.total_transport_time, 6.0)
        self.assertEqual(result.total_defect_count, 3)
        self.assertEqual(result.total_rework_count, 2)
        statistics = self.runner.last_run_statistics
        self.assertEqual(statistics["seed"], 7)
        self.assertEqual(statistics["simulation_end_time"], 12.5)
        self.assertEqual(statistics["unfinished_jobs"], 1)
        self.assertIs(statistics["completed"], False)
        self.assertGreaterEqual(statistics["elapsed_seconds"], 0.0)

    def test_default_still_rejects_unfinished_jobs(self):
        with self.assertRaisesRegex(RuntimeError, "1 job.*unfinished"):
            self.runner.run_policy(object(), 7)
        self.assertEqual(self.environment.run_calls, [12.5])
        self.assertIs(self.runner.last_run_statistics["completed"], False)
        self.assertEqual(self.runner.last_run_statistics["unfinished_jobs"], 1)
        self.assertEqual(self.runner.last_run_statistics["simulation_end_time"], 12.5)

    def test_completed_runs_remain_completed_in_both_modes(self):
        self.orders[0].sim_jobs.pop()
        for allow in (False, True):
            with self.subTest(allow=allow):
                result = self.runner.run_policy(object(), 7, allow_incomplete=allow)
                self.assertEqual(result.unfinished_jobs, 0)
                self.assertIs(self.runner.last_run_statistics["completed"], True)

    def test_no_completed_jobs_uses_actual_end_time_not_fabricated_completion(self):
        self.orders[0].sim_jobs = [make_job(None, defects=2)]
        result = self.runner.run_policy(object(), 7, allow_incomplete=True)
        self.assertEqual(result.makespan, 12.5)
        self.assertEqual(result.completed_jobs, 0)
        self.assertEqual(result.unfinished_jobs, 1)
        self.assertEqual(result.total_defect_count, 2)
        self.assertIs(self.runner.last_run_statistics["completed"], False)

    def test_non_bool_option_is_rejected_before_environment_creation(self):
        for value in (0, 1, None, "true"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.runner.run_policy(object(), 7, allow_incomplete=value)
        self.environment_factory.assert_not_called()

    def test_technical_environment_error_is_not_an_incomplete_result(self):
        error = ValueError("broken event")
        self.environment.run_error = error
        with self.assertRaises(ValueError) as raised:
            self.runner.run_policy(object(), 7, allow_incomplete=True)
        self.assertIs(raised.exception, error)
        self.assertIs(self.runner.last_run_statistics["completed"], False)
        self.assertIsNone(self.runner.last_run_statistics["unfinished_jobs"])
        self.assertEqual(self.runner.last_run_statistics["simulation_end_time"], 12.5)
        self.assertGreaterEqual(self.runner.last_run_statistics["elapsed_seconds"], 0.0)

    def test_metric_collection_error_remains_an_exception(self):
        error = RuntimeError("broken metric collector")
        with mock.patch.object(self.runner, "collect_global_metrics", side_effect=error):
            with self.assertRaises(RuntimeError) as raised:
                self.runner.run_policy(object(), 7, allow_incomplete=True)
        self.assertIs(raised.exception, error)
        self.assertIs(self.runner.last_run_statistics["completed"], False)
        self.assertIsNone(self.runner.last_run_statistics["unfinished_jobs"])

    def test_controlled_completion_stop_still_collects_metrics(self):
        self.orders[0].sim_jobs.pop()
        self.environment.run_error = FakeSimulationStopped()
        result = self.runner.run_policy(object(), 7)
        self.assertEqual(result.completed_jobs, 1)
        self.assertIs(self.runner.last_run_statistics["completed"], True)


class WorkerRequestTests(unittest.TestCase):
    def setUp(self):
        self.metrics = METRICS.GlobalSimulationMetrics(4.0, 1.0, unfinished_jobs=1)
        self.calls = []
        self.worker = SimpleNamespace(till=float("inf"))

        def run_policy(policy, seed, *, allow_incomplete=False):
            self.calls.append((policy, seed, allow_incomplete, self.worker.till))
            return self.metrics

        self.worker.run_policy = mock.Mock(side_effect=run_policy)
        self.worker_patch = mock.patch.object(PARALLEL, "_worker_runner", self.worker)
        self.worker_patch.start()
        self.addCleanup(self.worker_patch.stop)
        self.policy = object()
        self.factory = mock.Mock(return_value=self.policy)

    def test_limit_is_request_local_and_legacy_request_uses_original_default(self):
        request = PARALLEL.SimulationRunRequest(self.factory, 7, 12.5, True)
        result = PARALLEL._execute_simulation_request(request)
        self.assertIs(result.metrics, self.metrics)
        self.assertEqual(self.calls, [(self.policy, 7, True, 12.5)])
        self.assertEqual(self.worker.till, float("inf"))
        self.assertGreaterEqual(result.elapsed_seconds, 0.0)
        self.assertGreater(result.worker_pid, 0)
        PARALLEL._execute_simulation_request(PARALLEL.SimulationRunRequest(self.factory, 8))
        self.assertEqual(self.calls[-1], (self.policy, 8, False, float("inf")))
        self.assertEqual(self.worker.till, float("inf"))

    def test_previous_nondefault_limit_is_restored_after_runner_failure(self):
        self.worker.till = 99.0
        error = RuntimeError("broken simulation")
        self.worker.run_policy.side_effect = error
        with self.assertRaises(RuntimeError) as raised:
            PARALLEL._execute_simulation_request(
                PARALLEL.SimulationRunRequest(self.factory, 7, 12.5, True),
            )
        self.assertIs(raised.exception, error)
        self.assertEqual(self.worker.till, 99.0)

    def test_limit_is_restored_after_factory_failure(self):
        error = ValueError("broken factory")
        self.factory.side_effect = error
        with self.assertRaises(ValueError) as raised:
            PARALLEL._execute_simulation_request(
                PARALLEL.SimulationRunRequest(self.factory, 7, 12.5, True),
            )
        self.assertIs(raised.exception, error)
        self.assertEqual(self.worker.till, float("inf"))
        self.worker.run_policy.assert_not_called()

    def test_worker_limit_reaches_environment_run_and_returns_unfinished_metrics(self):
        environment = FakeEnvironment(orders=[SimpleNamespace(sim_jobs=[make_job(None)])])
        runner = RUNNER.SimulationRunner(object(), object())
        with mock.patch.object(PARALLEL, "_worker_runner", runner):
            with mock.patch.object(RUNNER.sim, "Environment", return_value=environment):
                result = PARALLEL._execute_simulation_request(
                    PARALLEL.SimulationRunRequest(self.factory, 7, 12.5, True),
                )
        self.assertEqual(environment.run_calls, [12.5])
        self.assertEqual(result.metrics.unfinished_jobs, 1)
        self.assertEqual(result.metrics.makespan, 12.5)
        self.assertIs(runner.last_run_statistics["completed"], False)
        self.assertEqual(runner.till, float("inf"))

    def test_uninitialized_worker_remains_an_error(self):
        with mock.patch.object(PARALLEL, "_worker_runner", None):
            with self.assertRaisesRegex(RuntimeError, "nicht initialisiert"):
                PARALLEL._execute_simulation_request(
                    PARALLEL.SimulationRunRequest(self.factory, 7, 12.5, True),
                )


if __name__ == "__main__":
    unittest.main()
