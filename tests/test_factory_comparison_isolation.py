"""Saved variants stay with their factory; catalog reads never run a model."""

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
from apps._internal import factory_catalog
from apps._internal.comparison import comparison_report
from apps._internal.optimization import optimization_export
from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
from SpineML.Control.RLPolicy.Shared import TrainingSetup
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import (
    GlobalSimulationEvaluation, GlobalSimulationWeights,
)
from SpineML.SimulationExecution import FactoryLoader


class FactoryCatalogIsolationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        directory = self.root / "sources/simulationexamples"
        directory.mkdir(parents=True)
        self.factory2 = directory / "example_2.py"
        self.factory5 = directory / "example_5.py"
        self.factory2.write_text("raise AssertionError('Example 2 must not run')\n", encoding="utf-8")
        self.factory5.write_text("raise AssertionError('Example 5 must not run')\n", encoding="utf-8")
        evaluator = self.root / "sources/apps/_internal/comparison/evaluate_trained_policy.py"
        evaluator.parent.mkdir(parents=True)
        evaluator.write_text("raise AssertionError('Evaluation must not start')\n", encoding="utf-8")
        self.loader = mock.patch.object(FactoryLoader, "load_layout_and_scenario",
                                       side_effect=AssertionError("No factory may be imported")).start()
        self.addCleanup(mock.patch.stopall)
        self.global_weights = asdict(GlobalSimulationWeights(5, 4, 1, 1, 3, 4, 3))
        self.references = {"makespan": 10.0, "total_tardiness": 2.0,
                           "total_transport_time": 3.0, "tool_change_time": 1.0}
        self.local_weights = asdict(HeuristicWeights())

    def write_json(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")

    def digest(self, path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def context(self, factory):
        evaluation = GlobalSimulationEvaluation(GlobalSimulationWeights(**self.global_weights), self.references)
        capacities = {name: 0 for name in TrainingSetup.CAPACITY_NAMES}
        capacities["max_actions"] = 1
        return TrainingSetup.build_training_context(factory, evaluation, {
            **capacities, "max_simulation_time": 1000.0, "response_timeout": 120.0,
            "cost_version": "production_v3", "training_wait_weight": 0.0,
        })

    def saved_network(self, name, factory, *, report_status="finished", episodes=1000,
                      requested=1000, execution_status="finished"):
        folder = self.root / "trained_models/monte-carlo" / name
        manifest = {"algorithm": "TianshouREINFORCE", "policy_class": "MonteCarloPolicy",
                    "checkpoint_file": "model.pt", "artifact_context": self.context(factory),
                    "requested_episodes": requested, "evaluation_seeds": [91, 92],
                    "train_seeds": [1, 2], "baseline": {"seeds": [31, 32]},
                    "validation_seeds": [41, 42]}
        self.write_json(folder / "manifest.json", manifest)
        self.write_json(folder / "training_report.json", {
            "status": report_status, "episodes": episodes, "requested_episodes": requested,
        })
        # This is deliberately not a PyTorch checkpoint. Catalog success proves
        # that selecting/listing a network does not deserialize its weights.
        (folder / "model.pt").write_bytes(b"not a neural checkpoint")
        self.write_json(self.root / "rl_runs/training_jobs" / name / "execution.json", {
            "controller": "web_training", "status": execution_status,
            "inputs_unchanged": True, "output_dir": str(folder),
        })
        return folder

    def saved_optimization(self, name, factory, *, status="finished", weights=None):
        folder = self.root / "rl_runs/optimization" / name
        configuration = {"algorithm": "one_plus_one_es", "model_file": str(factory),
                         "model_sha256": self.digest(factory), "global_weights": deepcopy(self.global_weights),
                         "seeds": [1, 2], "test_seeds": [101, 102], "iterations": 50,
                         "max_workers": 2, "max_simulation_time": 10000.0}
        provenance = {"status": status, "configuration": configuration,
                      "baseline_reference_values": deepcopy(self.references)}
        result = {"best_weights": deepcopy(weights or self.local_weights), "best_mean_global_cost": 12.0}
        self.write_json(folder / "optimization_report.json", {
            "format_version": 1, "artifact_type": "heuristic_optimization", "provenance": provenance,
            "run_report": {"status": status, "configuration": configuration,
                           "results": {"optimization_result": result,
                                       "baseline_reference_values": deepcopy(self.references)}},
            "optimization_result": result,
        })
        self.write_json(folder / "heuristic_weights.json", {
            "format_version": 1, "artifact_type": "heuristic_weights", "provenance": provenance,
            "best_weights": result["best_weights"],
        })
        return folder

    def saved_comparison(self, name, factory):
        folder = self.root / "rl_runs/comparison" / name
        controllers = [{"id": "random", "kind": "random", "label": "Zufallssteuerung"},
                       {"id": "default", "kind": "heuristic", "label": "Standardheuristik"}]
        report = {"format_version": 2, "status": "in_progress", "test_seeds": [91, 92],
                  "policy_seeds": None, "controllers": controllers,
                  "artifact_context": {"model_file": str(factory), "model_sha256": self.digest(factory),
                                       "environment": {"cost_version": "production_v3"}},
                  "cases": [{"policy": item["id"], "seed": seed, "policy_seed": seed}
                            for item in controllers for seed in [91, 92]],
                  "runs": [], "failed_cases": [], "elapsed_seconds": 0.0,
                  "summary": [{"policy": item["id"]} for item in controllers]}
        self.write_json(folder / "evaluation.json", report)
        return folder

    def networks(self, factory):
        return factory_catalog.list_trained_models(factory, project_root=self.root,
                                                   global_weights=self.global_weights)

    def test_completed_example5_network_is_never_an_example2_option(self):
        finished5 = self.saved_network("finished_example5", self.factory5)
        unfinished2 = self.root / "trained_models/monte-carlo/example2_interrupted"
        unfinished2.mkdir()
        self.write_json(self.root / "rl_runs/training_jobs/example2_interrupted/execution.json", {
            "status": "interrupted", "output_dir": str(unfinished2),
        })
        self.assertEqual(self.networks(self.factory5), [finished5])
        self.assertEqual(self.networks(self.factory2), [])
        self.loader.assert_not_called()

    def test_completed_networks_are_listed_only_for_their_own_factory(self):
        finished2 = self.saved_network("finished_example2", self.factory2)
        finished5 = self.saved_network("finished_example5", self.factory5)
        self.assertEqual(self.networks(self.factory2), [finished2])
        self.assertEqual(self.networks(self.factory5), [finished5])

    def test_incomplete_or_unconfirmed_training_is_not_a_ready_network(self):
        for name, changes in {
            "partial_episodes": {"episodes": 999},
            "interrupted_report": {"report_status": "interrupted"},
            "interrupted_job": {"execution_status": "interrupted"},
            "running_job": {"execution_status": "running"},
        }.items():
            self.saved_network(name, self.factory2, **changes)
        changed = self.saved_network("changed_inputs", self.factory2)
        job = self.root / "rl_runs/training_jobs" / changed.name / "execution.json"
        saved = json.loads(job.read_text(encoding="utf-8"))
        saved["inputs_unchanged"] = False
        self.write_json(job, saved)
        wrong_output = self.saved_network("wrong_output", self.factory2)
        job = self.root / "rl_runs/training_jobs" / wrong_output.name / "execution.json"
        saved = json.loads(job.read_text(encoding="utf-8"))
        saved["output_dir"] = str(changed)
        self.write_json(job, saved)
        self.assertEqual(self.networks(self.factory2), [])

    def test_network_filters_global_goals_and_optimization_factory_provenance(self):
        ready = self.saved_network("ready", self.factory5)
        self.assertEqual(self.networks(self.factory5), [ready])
        different_goals = {**self.global_weights, "makespan": 99.0}
        self.assertEqual(factory_catalog.list_trained_models(self.factory5, project_root=self.root,
                                                            global_weights=different_goals), [])
        wrong_factory = {"configuration": {"model_sha256": self.digest(self.factory2)}}
        self.assertEqual(factory_catalog.list_trained_models(self.factory5, project_root=self.root,
                            global_weights=self.global_weights, optimization_provenance=wrong_factory), [])

    def test_same_filename_does_not_override_factory_content(self):
        ready = self.saved_network("ready", self.factory5)
        another_directory = self.root / "another_factory"
        another_directory.mkdir()
        same_name = another_directory / self.factory5.name
        same_name.write_bytes(self.factory2.read_bytes())
        self.assertEqual(self.networks(same_name), [])
        same_name.write_bytes(self.factory5.read_bytes())
        self.assertEqual(self.networks(same_name), [ready])

    def test_missing_and_empty_network_checkpoints_are_not_ready(self):
        missing = self.saved_network("missing", self.factory2)
        (missing / "model.pt").unlink()
        empty = self.saved_network("empty", self.factory2)
        (empty / "model.pt").write_bytes(b"")
        self.assertEqual(self.networks(self.factory2), [])

    def test_optimization_results_and_loaded_weights_stay_with_their_factory(self):
        weights2 = {**self.local_weights, "queue_priority_weight": 0.2}
        weights5 = {**self.local_weights, "queue_priority_weight": 0.8}
        saved2 = self.saved_optimization("optimized_example2", self.factory2, weights=weights2)
        saved5 = self.saved_optimization("optimized_example5", self.factory5, weights=weights5)
        for factory, folder, expected in ((self.factory2, saved2, weights2), (self.factory5, saved5, weights5)):
            with self.subTest(factory=factory.name):
                rows = optimization_export.list_optimization_results(factory, project_root=self.root,
                                                                      global_weights=self.global_weights)
                self.assertEqual([row["id"] for row in rows], [folder.name])
                payload, filename = factory_catalog.reuse_saved_weights(factory, project_root=self.root,
                                                                         global_weights=self.global_weights)
                self.assertEqual(filename, folder / "heuristic_weights.json")
                self.assertEqual(payload["best_weights"], expected)
        self.loader.assert_not_called()

    def test_optimization_goals_and_completion_status_are_respected(self):
        self.saved_optimization("paused", self.factory2, status="paused")
        self.assertEqual(factory_catalog.reuse_saved_weights(self.factory2, project_root=self.root,
                                                             global_weights=self.global_weights), (None, None))
        self.saved_optimization("finished", self.factory2)
        changed_goals = {**self.global_weights, "makespan": 99.0}
        self.assertEqual(optimization_export.list_optimization_results(self.factory2, project_root=self.root,
                                                                       global_weights=changed_goals), [])
        self.assertEqual(factory_catalog.reuse_saved_weights(self.factory2, project_root=self.root,
                                                             global_weights=changed_goals), (None, None))

    def test_saved_comparisons_are_listed_only_for_their_factory(self):
        saved2 = self.saved_comparison("comparison_example2", self.factory2)
        saved5 = self.saved_comparison("comparison_example5", self.factory5)
        self.assertEqual([row["id"] for row in comparison_report.list_comparison_results(
            self.factory2, project_root=self.root)], [saved2.name])
        self.assertEqual([row["id"] for row in comparison_report.list_comparison_results(
            self.factory5, project_root=self.root)], [saved5.name])
        self.loader.assert_not_called()

    def test_listing_variants_and_reports_is_read_only(self):
        self.saved_network("network", self.factory5)
        self.saved_optimization("optimization", self.factory5)
        self.saved_comparison("comparison", self.factory5)
        before = {path.relative_to(self.root): path.read_bytes()
                  for path in self.root.rglob("*") if path.is_file()}
        self.networks(self.factory5)
        self.networks(self.factory2)
        optimization_export.list_optimization_results(self.factory5, project_root=self.root)
        factory_catalog.reuse_saved_weights(self.factory5, project_root=self.root)
        comparison_report.list_comparison_results(self.factory5, project_root=self.root)
        after = {path.relative_to(self.root): path.read_bytes()
                 for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(before, after)
        self.loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
