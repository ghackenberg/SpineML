"""Neutral comparison references: fake futures only, no simulator or GPU."""

from concurrent.futures import Future
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import queue
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from apps._internal.comparison import parallel_control_comparison as comparison
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics


WEIGHTS = {"makespan": 5.0, "total_tardiness": 4.0, "total_transport_time": 1.0,
           "tool_change_time": 1.0, "rework_job_penalty": 3.0,
           "scrap_job_penalty": 4.0, "downgrade_job_penalty": 3.0}


def metrics(seed=1):
    return asdict(GlobalSimulationMetrics(makespan=8.0+2*seed, total_tardiness=2.0*seed,
        total_transport_time=1.0+2*seed, tool_change_time=2.0*seed-1,
        total_jobs=2, completed_jobs=2, intact_jobs=2))


class FakeQueue(queue.Queue):
    def close(self):
        pass

    def cancel_join_thread(self):
        pass


class ImmediateExecutor:
    instances = []

    def __init__(self, **options):
        self.options = options
        self.shutdown_calls = []
        self.submissions = []
        self.instances.append(self)

    def submit(self, function, *args):
        self.submissions.append((function, deepcopy(args)))
        future = Future()
        try:
            future.set_result(function(*args))
        except BaseException as error:
            future.set_exception(error)
        return future

    def shutdown(self, **options):
        self.shutdown_calls.append(options)


class ReferencePreparationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.factory = self.root / "factory.py"
        self.factory.write_text("raise AssertionError('The factory must not be imported by planning/tests')\n", encoding="utf-8")
        self.digest = hashlib.sha256(self.factory.read_bytes()).hexdigest()
        self.stop = False
        self.events = []
        ImmediateExecutor.instances = []
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(comparison, "_stop_requested", side_effect=lambda plan: self.stop).start()
        mock.patch.object(comparison.multiprocessing, "get_context",
                          return_value=SimpleNamespace(Queue=lambda **options: FakeQueue())).start()
        mock.patch("builtins.print").start()

    def plan(self, directory="first"):
        output = self.root / directory
        output.mkdir()
        return {"format_version": 2, "model_file": str(self.factory),
            "artifact_context": {"model_file": str(self.factory), "model_sha256": self.digest,
                "global_weights": dict(WEIGHTS), "baseline_reference_values": None,
                "environment": {"max_simulation_time": 10000.0, "response_timeout": 120,
                                "cost_version": "production_v3"}},
            "reference_source": "calibration",
            "reference_preparation": {"seeds": [1, 2], "max_simulation_time": 10000.0},
            "test_seeds": [91, 92], "policy_seeds": None,
            "controllers": [{"id": "random", "kind": "random", "label": "Random"},
                            {"id": "standard", "kind": "heuristic", "label": "Standard"}],
            "report_file": str(output / "evaluation.json"),
            "progress_file": str(output / "progress.json"),
            "cpu_workers": 1, "gpu_workers": 0}

    def reference(self, job):
        self.events.append(("reference", job["seed"]))
        return {"seed": job["seed"], "metrics": metrics(job["seed"]),
                "statistics": {"completed": True, "simulation_end_time": 20.0}}

    def case(self, job):
        self.events.append(("case", job["case"]["seed"]))
        self.assertEqual(job["artifact_context"]["baseline_reference_values"],
                         {"makespan": 11.0, "total_tardiness": 3.0,
                          "total_transport_time": 4.0, "tool_change_time": 2.0})
        return {**job["case"], "terminated": True, "truncated": False,
                "metrics": metrics(), "global_cost": 10.0, "total_cost": 10.0,
                "cost_complete": True, "elapsed_seconds": .1, "worker_pid": 123,
                "decisions": 5, "voluntary_wait_count": 0, "simulation_end_time": 20.0}

    def run_plan(self, plan, reference=None):
        return comparison.run_comparison(plan, executor_factory=ImmediateExecutor,
            reference_function=reference or self.reference, case_function=self.case)

    def test_validation_is_read_only_and_pending_values_are_not_fabricated(self):
        plan = self.plan()
        loaded_before = set(sys.modules)
        result = comparison.validate_plan(plan)
        self.assertIsNone(result["artifact_context"]["baseline_reference_values"])
        self.assertEqual(ImmediateExecutor.instances, [])
        self.assertFalse(Path(plan["report_file"]).exists())
        self.assertNotIn("torch", set(sys.modules) - loaded_before)

    def test_pending_references_require_valid_preparation_and_same_factory(self):
        original = self.plan()
        changes = [
            lambda value: value.pop("reference_preparation"),
            lambda value: value["reference_preparation"].update(seeds=[1, 91]),
            lambda value: value["reference_preparation"].update(max_simulation_time=5),
            lambda value: value["artifact_context"].update(model_sha256="0"*64),
            lambda value: value["controllers"].append({"id": "nn", "kind": "monte_carlo", "deterministic": True}),
        ]
        for change in changes:
            plan = deepcopy(original)
            change(plan)
            with self.subTest(change=change), self.assertRaises(ValueError):
                comparison.validate_plan(plan)

    def test_references_finish_before_tests_and_never_become_test_rows(self):
        plan = self.plan()
        original = deepcopy(plan)
        report = self.run_plan(plan)
        self.assertEqual(plan, original)
        self.assertEqual(report["status"], "finished")
        self.assertEqual(self.events[:2], [("reference", 1), ("reference", 2)])
        self.assertTrue(all(kind == "case" for kind, seed in self.events[2:]))
        self.assertEqual(len(report["runs"]), 4)
        self.assertEqual({row["seed"] for row in report["runs"]}, {91, 92})
        self.assertEqual(report["reference_calibration"], {"status": "finished", "completed_runs": 2, "expected_runs": 2})
        self.assertEqual(report["phase"], "comparison")
        self.assertEqual(len(ImmediateExecutor.instances), 1)
        self.assertEqual(report["gpu_workers"], 0)
        self.assertTrue(report["cleanup_confirmed"])
        checkpoint = json.loads(Path(plan["report_file"]).with_name("reference_calibration.json").read_text(encoding="utf-8"))
        self.assertEqual(checkpoint["model_sha256"], self.digest)
        self.assertEqual(set(checkpoint["metrics_by_seed"]), {"1", "2"})

    def test_stop_during_preparation_keeps_seed_and_schedules_no_test(self):
        plan = self.plan()
        def reference(job):
            result = self.reference(job)
            self.stop = True
            return result
        report = self.run_plan(plan, reference)
        self.assertEqual(self.events, [("reference", 1)])
        self.assertEqual(report["runs"], [])
        self.assertTrue(report["interrupted"])
        self.assertTrue(report["cleanup_confirmed"])
        self.assertIsNone(report["artifact_context"]["baseline_reference_values"])
        checkpoint = json.loads(Path(plan["report_file"]).with_name("reference_calibration.json").read_text(encoding="utf-8"))
        self.assertEqual(set(checkpoint["metrics_by_seed"]), {"1"})
        self.assertEqual(checkpoint["status"], "interrupted")
        self.assertEqual(ImmediateExecutor.instances[0].shutdown_calls,
                         [{"wait": False, "cancel_futures": True}])

        self.stop = False
        self.events.clear()
        resumed = self.plan("resumed")
        resumed["resume_reference_metrics"] = checkpoint["metrics_by_seed"]
        report = self.run_plan(resumed)
        self.assertEqual(self.events[0], ("reference", 2))
        self.assertNotIn(("reference", 1), self.events)
        self.assertEqual(report["reference_calibration"]["completed_runs"], 2)
        self.assertEqual(report["status"], "finished")

    def test_preexisting_stop_starts_no_executor_or_reference(self):
        self.stop = True
        report = self.run_plan(self.plan())
        self.assertTrue(report["interrupted"])
        self.assertEqual(ImmediateExecutor.instances, [])
        self.assertEqual(self.events, [])

    def test_technical_or_unfinished_reference_fails_without_fake_test_result(self):
        for index, mode in enumerate(("technical", "unfinished", "nan", "zero")):
            plan = self.plan(str(index))
            def reference(job):
                if mode == "technical":
                    raise RuntimeError("reference worker broke")
                result = self.reference(job)
                if mode == "unfinished":
                    result["metrics"].update(unfinished_jobs=1, completed_jobs=1)
                elif mode == "nan":
                    result["metrics"]["makespan"] = float("nan")
                else:
                    result["metrics"]["total_tardiness"] = 0
                return result
            with self.subTest(mode=mode), self.assertRaises((ValueError, RuntimeError)):
                self.run_plan(plan, reference)
            report = json.loads(Path(plan["report_file"]).read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["runs"], [])
            self.assertTrue(report["cleanup_confirmed"])
            self.assertIsNone(report["artifact_context"]["baseline_reference_values"])

    def test_foreign_reference_checkpoint_is_rejected(self):
        plan = self.plan()
        path = Path(plan["report_file"]).with_name("reference_calibration.json")
        path.write_text(json.dumps({"format_version": 1, "model_sha256": "0"*64,
            "global_weights": WEIGHTS, "seeds": [1, 2], "max_simulation_time": 10000,
            "metrics_by_seed": {"1": metrics()}}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "anderen Fabrik"):
            self.run_plan(plan)
        self.assertEqual(self.events, [])
        self.assertEqual(ImmediateExecutor.instances, [])

    def test_finished_reference_context_resumes_without_calibration(self):
        completed = self.run_plan(self.plan())
        self.events.clear()
        plan = self.plan("final-resume")
        plan["artifact_context"] = completed["artifact_context"]
        def forbidden(job):
            raise AssertionError("must not recalibrate")
        report = self.run_plan(plan, forbidden)
        self.assertEqual(report["status"], "finished")
        self.assertTrue(all(kind == "case" for kind, seed in self.events))

    def test_force_stop_can_preserve_only_measured_final_context(self):
        plan = self.plan()
        completed = self.run_plan(plan)
        preserved = comparison.preserve_interrupted_report(plan)
        self.assertTrue(preserved["interrupted"])
        self.assertEqual(preserved["artifact_context"], completed["artifact_context"])
        altered = deepcopy(completed)
        altered["artifact_context"]["baseline_reference_values"]["makespan"] += 1
        Path(plan["report_file"]).write_text(json.dumps(altered), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Bewertungsbedingungen"):
            comparison.preserve_interrupted_report(plan)


if __name__ == "__main__":
    unittest.main()
