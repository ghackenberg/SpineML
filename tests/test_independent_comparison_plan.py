"""Network-free planning and reference reuse; factories must never be executed."""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from apps._internal.comparison import comparison_context, comparison_jobs
from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics


class IndependentComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.factory = self.root / "sources/simulationexamples/example_2.py"
        self.factory.parent.mkdir(parents=True)
        self.factory.write_text("raise AssertionError('Do not execute factory 2')\n", encoding="utf-8")
        self.other_factory = self.factory.with_name("example_5.py")
        self.other_factory.write_text("raise AssertionError('Do not execute factory 5')\n", encoding="utf-8")
        evaluator = self.root / "sources/apps/_internal/comparison/parallel_control_comparison.py"
        evaluator.parent.mkdir(parents=True)
        evaluator.write_text("\n".join("def " + name + "():\n    pass\n" for name in
            ("_common_score", "_cpu_case", "_network_for", "_nn_case", "run_case",
             "_reference_case", "_checked_reference_metrics", "_prepare_references")), encoding="utf-8")
        self.evaluator = evaluator
        evaluator.with_name("evaluate_trained_policy.py").write_text("# never executed\n", encoding="utf-8")
        self.weights = {"makespan": 5.0, "total_tardiness": 4.0, "total_transport_time": 1.0,
                        "tool_change_time": 1.0, "rework_job_penalty": 3.0,
                        "scrap_job_penalty": 4.0, "downgrade_job_penalty": 3.0}
        self.references = {"makespan": 10.0, "total_tardiness": 2.0,
                           "total_transport_time": 3.0, "tool_change_time": 1.0}
        self.defaults = {"global_weights": self.weights, "reference_seeds": [1, 2],
                         "test_seeds": [101, 102], "max_simulation_time": 10000.0}
        self.defaults_patch = mock.patch.object(comparison_context, "default_comparison_settings",
                                                return_value=deepcopy(self.defaults)).start()
        self.addCleanup(mock.patch.stopall)

    def json_file(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
        return path

    def optimize(self, name="saved", *, factory=None, seeds=None, references=None):
        factory = factory or self.factory
        provenance = {"status": "finished", "configuration": {
            "model_file": str(factory), "model_sha256": hashlib.sha256(factory.read_bytes()).hexdigest(),
            "global_weights": deepcopy(self.weights), "seeds": seeds or [1, 2],
            "test_seeds": [101, 102], "max_simulation_time": 4321.0},
            "baseline_reference_values": deepcopy(references or self.references)}
        return self.json_file(self.root / "rl_runs/optimization" / name / "optimization_report.json",
            {"provenance": provenance, "optimization_result": {"best_weights": asdict(HeuristicWeights())}})

    def network(self, name="network", *, factory=None, evaluation_seeds=None, references=None):
        factory = factory or self.factory
        context = {"schema_version": 6, "model_file": str(factory),
                   "model_sha256": hashlib.sha256(factory.read_bytes()).hexdigest(),
                   "global_weights": deepcopy(self.weights),
                   "baseline_reference_values": deepcopy(references or self.references),
                   "environment": {"max_simulation_time": 1570.0, "response_timeout": 120.0,
                                   "cost_version": "production_v3"}}
        directory = self.root / "trained_models/monte-carlo" / name
        self.json_file(directory / "manifest.json", {"algorithm": "TianshouREINFORCE",
            "policy_class": "MonteCarloPolicy", "checkpoint_file": "model.pt", "artifact_context": context,
            "evaluation_seeds": evaluation_seeds or [91, 92], "train_seeds": [1, 2],
            "baseline": {"seeds": [31, 32]}, "validation_seeds": [41, 42]})
        (directory / "model.pt").write_bytes(b"not a real neural checkpoint; never loaded")
        return directory

    def build(self, networks=(), **options):
        values = {"project_root": self.root, "model_file": self.factory,
                  "base_controllers": ["random", "heuristic_default"], "cpu_workers": 1}
        values.update(options)
        return comparison_jobs.build_comparison_plan(list(networks), **values)

    def test_two_base_controls_can_plan_without_network_or_reference_import(self):
        with mock.patch.object(comparison_jobs, "build_evaluation_plan", side_effect=AssertionError("No NN")):
            with mock.patch.object(comparison_jobs.subprocess, "Popen", side_effect=AssertionError("No process")):
                plan = self.build()
        self.assertIsNone(plan["artifact_context"]["baseline_reference_values"])
        self.assertEqual(plan["reference_source"], "calibration")
        self.assertEqual(plan["reference_preparation"], {"seeds": [1, 2], "max_simulation_time": 10000})
        self.assertEqual(plan["test_seeds"], [101, 102])
        self.assertEqual(plan["expected_runs"], 4)
        self.assertEqual(plan["gpu_workers"], 0)
        self.assertNotIn("schema_version", plan["artifact_context"])
        self.assertIn(str(self.factory), plan["input_hashes"])

    def test_random_and_optimized_heuristic_use_its_own_saved_context(self):
        report = self.optimize()
        with mock.patch.object(comparison_jobs, "build_evaluation_plan", side_effect=AssertionError("No NN")):
            plan = self.build(base_controllers=["random"], optimized_runs=[report])
        self.assertEqual(len(plan["controllers"]), 2)
        self.assertEqual(plan["reference_source"], "optimization")
        self.assertEqual(plan["reference_file"], str(report))
        self.assertIsNone(plan["reference_preparation"])
        self.assertEqual(plan["artifact_context"]["baseline_reference_values"], self.references)
        self.assertEqual(plan["simulated_time_limit_hours"], 4321)

    def test_two_optimized_variants_share_one_common_basis_without_any_base(self):
        first = self.optimize("a")
        second = self.optimize("b", references={name: value*2 for name, value in self.references.items()})
        plan = self.build(base_controllers=[], optimized_runs=[second, first])
        self.assertEqual(plan["reference_file"], str(first))
        self.assertEqual(plan["artifact_context"]["baseline_reference_values"], self.references)
        self.assertEqual(plan["expected_runs"], 4)
        self.assertTrue(plan["warnings"])

    def test_other_factory_optimization_is_not_a_reference_or_participant(self):
        wrong = self.optimize("wrong", factory=self.other_factory)
        with self.assertRaisesRegex(ValueError, "anderen Fabrik"):
            self.build(base_controllers=["random"], optimized_runs=[wrong])
        correct = self.optimize("a")
        with self.assertRaisesRegex(ValueError, "anderen Fabrik"):
            self.build(base_controllers=[], optimized_runs=[correct, wrong])

    def test_test_seeds_must_be_disjoint_from_every_search_and_reference(self):
        first = self.optimize("a")
        second = self.optimize("b", seeds=[101])
        with self.assertRaisesRegex(ValueError, "überschneiden"):
            self.build(base_controllers=[], optimized_runs=[first, second])
        with self.assertRaisesRegex(ValueError, "referenzläufen"):
            self.build(test_seeds=[1, 101])

    def test_minimum_two_is_checked_before_missing_context(self):
        with self.assertRaisesRegex(ValueError, "Mindestens zwei"):
            self.build(base_controllers=["random"], model_file=self.root / "missing.py")
        with self.assertRaisesRegex(ValueError, "Mindestens zwei"):
            self.build(base_controllers=[])

    def test_invalid_saved_references_limit_and_goals_are_rejected(self):
        for field in ("baseline_reference_values", "environment", "global_weights"):
            with self.subTest(field=field):
                context = self.build()["artifact_context"]
                if field == "baseline_reference_values":
                    context[field] = {**self.references, "makespan": 0}
                elif field == "environment":
                    context[field]["max_simulation_time"] = float("inf")
                else:
                    context[field]["makespan"] = -1
                with self.assertRaises(ValueError):
                    self.build(comparison_context=context, reference_source="calibration",
                               reference_preparation={"seeds": [1, 2], "max_simulation_time": 10000},
                               test_seeds=[101, 102])

    def test_frozen_plan_rebuild_never_reads_changed_defaults(self):
        original = self.build()
        with mock.patch.object(comparison_context, "default_comparison_settings", side_effect=AssertionError("Frozen")):
            rebuilt = self.build(test_seeds=original["test_seeds"], **comparison_jobs._context_options(original))
        self.assertEqual(original, rebuilt)

    def test_neutral_context_cannot_be_reused_for_another_factory(self):
        plan = self.build()
        with self.assertRaisesRegex(ValueError, "anderen Fabrik"):
            self.build(model_file=self.other_factory, test_seeds=plan["test_seeds"],
                       **comparison_jobs._context_options(plan))

    def test_missing_optimization_test_seeds_use_web_defaults_not_any_network(self):
        report = self.optimize()
        data = json.loads(report.read_text(encoding="utf-8"))
        del data["provenance"]["configuration"]["test_seeds"]
        self.json_file(report, data)
        plan = self.build(optimized_runs=[report])
        self.assertEqual(plan["test_seeds"], [101, 102])

    def test_selected_network_keeps_its_context_and_no_cpu_calibration(self):
        network = self.network()
        plan = self.build([network], base_controllers=["random"])
        self.assertEqual(plan["test_seeds"], [91, 92])
        self.assertEqual(plan["gpu_workers"], 1)
        self.assertEqual(plan["simulated_time_limit_hours"], 1570)
        self.assertEqual(plan["artifact_context"]["baseline_reference_values"], self.references)
        self.assertNotIn("reference_preparation", plan)
        self.assertNotIn("reference_implementation_hashes", plan)
        with self.assertRaisesRegex(ValueError, "lokale Fabrikdatei"):
            self.build([self.network("other", factory=self.other_factory)], base_controllers=["random"])

    def test_network_intersection_and_compatible_conditions_remain_enforced(self):
        first = self.network("a", evaluation_seeds=[91, 92])
        second = self.network("b", evaluation_seeds=[92, 93])
        plan = self.build([second, first], base_controllers=[])
        self.assertEqual(plan["test_seeds"], [92])
        wrong = self.network("c", references={name: value*2 for name, value in self.references.items()})
        with self.assertRaisesRegex(ValueError, "unterschiedliche Bewertungsgewichte oder Zeitreferenzen"):
            self.build([first, wrong], base_controllers=[])

    def test_two_modes_of_one_network_remain_two_comparison_variants(self):
        network = self.network()
        plan = self.build([network], base_controllers=[], modes=["deterministic", "stochastic"])
        self.assertEqual(len(plan["controllers"]), 2)
        self.assertEqual(plan["expected_runs"], 8)

    def test_explicit_legacy_reference_remains_compatible(self):
        reference = self.network()
        plan = self.build(reference_run_dir=reference)
        self.assertEqual(plan["reference_run_dir"], str(reference))
        self.assertNotIn("reference_source", plan)
        self.assertEqual(plan["gpu_workers"], 0)

    def partial_report(self, *, ready=False):
        plan = self.build()
        directory = self.root / "rl_runs/comparison/test"
        plan.update(report_file=str(directory / "evaluation.json"), progress_file=str(directory / "progress.json"))
        metric = asdict(GlobalSimulationMetrics(makespan=10, total_tardiness=2,
            total_transport_time=3, tool_change_time=1, total_jobs=2, completed_jobs=2))
        record = {"model_sha256": plan["artifact_context"]["model_sha256"],
                  "global_weights": self.weights, **plan["reference_preparation"],
                  "status": "in_progress", "metrics_by_seed": {"1": metric}}
        report = {"format_version": 2, "controllers": plan["controllers"], "cases": plan["cases"],
                  "artifact_context": deepcopy(plan["artifact_context"]), "test_seeds": plan["test_seeds"],
                  "policy_seeds": plan["policy_seeds"], "runs": [], "elapsed_seconds": 5,
                  "reference_preparation": deepcopy(record)}
        if ready:
            report["artifact_context"]["baseline_reference_values"] = self.references
            record.update(status="finished", metrics_by_seed={"1": metric, "2": metric})
            report["reference_preparation"] = deepcopy(record)
        self.json_file(directory / "plan.json", plan)
        self.json_file(directory / "reference_calibration.json", record)
        source = self.json_file(directory / "evaluation.json", report)
        return plan, report, record, source

    def resume(self, source):
        with mock.patch("apps._internal.comparison.comparison_run_safety._assert_inactive"):
            with mock.patch("apps._internal.comparison.comparison_report.build_comparison_view"):
                return comparison_jobs._comparison_resume_plan(source, self.root)

    def test_partial_reference_metrics_are_migrated_without_loading_factory(self):
        plan, _, record, source = self.partial_report()
        resumed = self.resume(source)
        self.assertEqual(resumed["resume_reference_metrics"], record["metrics_by_seed"])
        self.assertIsNone(resumed["artifact_context"]["baseline_reference_values"])
        self.assertEqual(resumed["test_seeds"], plan["test_seeds"])

    def test_stop_before_reference_preparation_is_resumable_without_measurements(self):
        plan, report, _, source = self.partial_report()
        report["reference_preparation"] = deepcopy(plan["reference_preparation"])
        self.json_file(source, report)
        source.with_name("reference_calibration.json").unlink()
        resumed = self.resume(source)
        self.assertEqual(resumed["resume_reference_metrics"], {})
        self.assertIsNone(resumed["artifact_context"]["baseline_reference_values"])

    def test_changed_reference_implementation_rejects_partial_and_ready_measurements(self):
        original = self.evaluator.read_text(encoding="utf-8")
        for ready in (False, True):
            with self.subTest(ready=ready):
                self.evaluator.write_text(original, encoding="utf-8")
                _, _, _, source = self.partial_report(ready=ready)
                self.evaluator.write_text(original.replace("def _reference_case():\n    pass",
                    "def _reference_case():\n    return 'different measurement'"), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Berechnung der gespeicherten Vergleichsreferenzen"):
                    self.resume(source)

    def test_orchestration_change_without_reference_change_keeps_measurements_usable(self):
        _, _, record, source = self.partial_report()
        code = self.evaluator.read_text(encoding="utf-8")
        self.evaluator.write_text(code + "\ndef orchestration_only():\n    return 'display'\n", encoding="utf-8")
        resumed = self.resume(source)
        self.assertEqual(resumed["resume_reference_metrics"], record["metrics_by_seed"])

    def test_ready_reference_context_is_preserved_in_resume(self):
        _, _, record, source = self.partial_report(ready=True)
        resumed = self.resume(source)
        self.assertEqual(resumed["artifact_context"]["baseline_reference_values"], self.references)
        self.assertEqual(resumed["comparison_context"], resumed["artifact_context"])
        self.assertEqual(resumed["resume_reference_metrics"], record["metrics_by_seed"])

    def test_second_resume_keeps_ready_context_without_new_calibration_record(self):
        _, _, record, source = self.partial_report(ready=True)
        first_resume = self.resume(source)
        second_directory = self.root / "rl_runs/comparison/second"
        first_resume.update(report_file=str(second_directory / "evaluation.json"),
                            progress_file=str(second_directory / "progress.json"))
        report = {"format_version": 2, "controllers": first_resume["controllers"],
                  "cases": first_resume["cases"], "artifact_context": first_resume["artifact_context"],
                  "test_seeds": first_resume["test_seeds"], "policy_seeds": first_resume["policy_seeds"],
                  "runs": [], "elapsed_seconds": 6,
                  "reference_preparation": deepcopy(first_resume["reference_preparation"])}
        self.json_file(second_directory / "plan.json", first_resume)
        second_source = self.json_file(second_directory / "evaluation.json", report)
        second_resume = self.resume(second_source)
        self.assertEqual(second_resume["artifact_context"]["baseline_reference_values"], self.references)
        self.assertEqual(second_resume["resume_reference_metrics"], record["metrics_by_seed"])

    def test_resume_rejects_reference_cache_from_another_factory(self):
        _, _, record, source = self.partial_report()
        record["model_sha256"] = hashlib.sha256(self.other_factory.read_bytes()).hexdigest()
        self.json_file(source.with_name("reference_calibration.json"), record)
        with self.assertRaisesRegex(ValueError, "nicht zu dieser Fabrik"):
            self.resume(source)

    def test_resume_rejects_changed_environment_even_when_refs_are_valid(self):
        _, report, _, source = self.partial_report(ready=True)
        report["artifact_context"]["environment"]["max_simulation_time"] = 9999
        self.json_file(source, report)
        with self.assertRaisesRegex(ValueError, "anderen Fabrik- oder Bewertungsbedingungen"):
            self.resume(source)

    def test_resume_recomputes_ready_references_from_all_seed_measurements(self):
        _, report, _, source = self.partial_report(ready=True)
        report["artifact_context"]["baseline_reference_values"]["makespan"] = 11
        self.json_file(source, report)
        with self.assertRaisesRegex(ValueError, "Messwerten"):
            self.resume(source)
        _, report, record, source = self.partial_report(ready=True)
        del report["reference_preparation"]["metrics_by_seed"]["2"]
        del record["metrics_by_seed"]["2"]
        self.json_file(source, report)
        self.json_file(source.with_name("reference_calibration.json"), record)
        with self.assertRaisesRegex(ValueError, "sämtliche"):
            self.resume(source)

    def test_reference_job_counters_are_integers_not_floats(self):
        _, _, record, source = self.partial_report()
        record["metrics_by_seed"]["1"]["completed_jobs"] = 2.0
        self.json_file(source.with_name("reference_calibration.json"), record)
        with self.assertRaisesRegex(ValueError, "ganze Anzahl"):
            self.resume(source)

    def test_resume_rejects_conflicting_or_unfinished_reference_data(self):
        for change in ("unfinished", "conflict"):
            with self.subTest(change=change):
                _, _, record, source = self.partial_report()
                metric = record["metrics_by_seed"]["1"]
                if change == "unfinished":
                    metric.update(unfinished_jobs=1, completed_jobs=1)
                else:
                    metric["makespan"] = 11
                self.json_file(source.with_name("reference_calibration.json"), record)
                with self.assertRaises(ValueError):
                    self.resume(source)


if __name__ == "__main__":
    unittest.main()
