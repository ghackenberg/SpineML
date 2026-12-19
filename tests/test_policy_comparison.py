"""CPU-only orchestration checks: temporary artifacts and mocked evaluator processes."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "sources" / "tools" / "compare_rl_policies.py"
SPEC = importlib.util.spec_from_file_location("compare_rl_policies", SCRIPT)
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


class PolicyComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="policy-comparison-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / "factory.py"
        self.model.write_text("# fixed factory fixture\n", encoding="utf-8")
        self.output = self.root / "results"
        self.context = {
            "schema_version": 6, "model_file": "old-machine/factory.py",
            "model_sha256": comparison.sha256(self.model),
            "global_weights": {"makespan": 5.0},
            "baseline_reference_values": {"makespan": 100.0},
            "environment": {"max_actions": 37, "max_entities": 43,
                            "max_simulation_time": 10000.0, "response_timeout": 120.0},
            "observation_schema": {"context": {"time": "float", "flag": "bool"}},
        }
        self.directories = []
        for seed in (101, 102):
            directory = self.root / f"mc_{seed}"
            directory.mkdir()
            (directory / "model.pt").write_bytes(f"fixture-{seed}".encode())
            manifest = {"algorithm": "TianshouREINFORCE", "policy_class": "MonteCarloPolicy",
                        "checkpoint_file": "model.pt", "artifact_context": deepcopy(self.context),
                        "train_seeds": [1, 2], "baseline": {"seeds": [31, 32]},
                        "validation_seeds": [41, 42], "hyperparameters": {"seed": seed}}
            self.write_manifest(directory, manifest)
            self.directories.append(directory)

    def write_manifest(self, directory, manifest):
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def mutate(self, index, function):
        directory = self.directories[index]
        manifest = comparison.read_json(directory / "manifest.json")
        function(manifest)
        self.write_manifest(directory, manifest)

    def plan(self, **options):
        values = {"run_dirs": self.directories, "model": self.model, "seeds": [61, 62],
                  "output_dir": self.output, **options}
        return comparison.build_plan(**values)

    def report(self, command, *, truncate=False, partial=False):
        seeds_index = command.index("--seeds") + 1
        seeds_end = command.index("--output")
        seeds = [int(value) for value in command[seeds_index:seeds_end]]
        policies = [comparison.RL_POLICY]
        if "--skip-comparisons" not in command:
            policies.extend(comparison.BASELINES)
            if "--optimized-weights" in command:
                policies.append("Heuristic (optimized)")
        runs = []
        for policy in policies:
            for index, seed in enumerate(seeds):
                truncated = truncate and policy == comparison.RL_POLICY and index == 1
                runs.append({"policy": policy, "seed": seed, "terminated": not truncated,
                             "truncated": truncated, "global_cost": 10.0 + index * 2,
                             "metrics": {"unfinished_jobs": 1 if truncated else 0},
                             "limit_reason": "max_simulation_time" if truncated else None,
                             "elapsed_seconds": 0.1})
        if partial:
            runs = runs[:1]
        report = {"status": "in_progress" if partial else "finished", "test_seeds": seeds,
                  "deterministic": True, "runs": runs}
        output = Path(command[command.index("--output") + 1])
        output.write_text(json.dumps(report), encoding="utf-8")

    def successful_process(self, command, **options):
        self.assertEqual(command[0], sys.executable)
        self.assertNotIn("--stochastic", command)
        self.assertNotIn("--explore", command)
        self.assertEqual(options["cwd"], comparison.PROJECT_DIRECTORY)
        options["stdout"].write("mock evaluator stdout\n")
        options["stderr"].write("mock evaluator stderr\n")
        self.report(command)
        return SimpleNamespace(returncode=0)

    def execute(self, plan=None, process=None):
        with patch.object(comparison, "runtime_metadata", return_value={"python": "fixture"}), \
                patch.object(comparison, "run_evaluator", side_effect=process or self.successful_process) as run:
            summary = comparison.run_comparison(plan or self.plan())
        return summary, run

    def test_preflight_is_read_only_and_allows_only_model_path_difference(self):
        self.mutate(1, lambda manifest: manifest["artifact_context"].update(model_file="elsewhere/factory.py"))
        before = {path: path.read_bytes() for directory in self.directories for path in directory.iterdir()}
        plan = self.plan()
        self.assertFalse(self.output.exists())
        self.assertEqual(plan["test_seeds"], [61, 62])
        self.assertEqual([run["label"] for run in plan["runs"]], ["mc_101", "mc_102"])
        self.assertEqual([run["train_seed"] for run in plan["runs"]], [101, 102])
        self.assertEqual(plan["artifact_context"]["model_file"], str(self.model.resolve()))
        self.assertEqual(before, {path: path.read_bytes() for path in before})

    def test_rejects_context_differences_including_schema_field_order(self):
        changes = {
            "global_weights": {"makespan": 6.0},
            "baseline_reference_values": {"makespan": 101.0},
            "environment": {**self.context["environment"], "max_actions": 38},
            "observation_schema": {"context": {"flag": "bool", "time": "float"}},
        }
        for key, value in changes.items():
            with self.subTest(key=key):
                self.mutate(1, lambda manifest: manifest.update(artifact_context=deepcopy(self.context)))
                self.mutate(1, lambda manifest: manifest["artifact_context"].update({key: value}))
                with self.assertRaisesRegex(ValueError, "artifact_context"):
                    self.plan()

    def test_rejects_changed_actual_factory(self):
        self.model.write_text("# changed fixture\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.plan()

    def test_rejects_seed_duplicates_range_and_leakage_across_all_models(self):
        for seeds in ([61, 61], [True], [-1], [2**64], [1], [31], [41]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                self.plan(seeds=seeds)
        self.mutate(1, lambda manifest: manifest.update(validation_seeds=[61]))
        with self.assertRaisesRegex(ValueError, "überlappen"):
            self.plan()

    def test_rejects_duplicates_and_overlap_within_saved_seed_groups(self):
        self.mutate(0, lambda manifest: manifest.update(train_seeds=[1, 1]))
        with self.assertRaisesRegex(ValueError, "doppelte"):
            self.plan()
        self.mutate(0, lambda manifest: manifest.update(train_seeds=[1, 31]))
        with self.assertRaisesRegex(ValueError, "überlappen"):
            self.plan()

    def test_rejects_missing_unsafe_or_non_pt_checkpoint(self):
        for name in ("../model.pt", "sub\\model.pt", "C:model.pt", "model.zip", "missing.pt"):
            with self.subTest(name=name):
                self.mutate(0, lambda manifest: manifest.update(checkpoint_file=name))
                with self.assertRaises(ValueError):
                    self.plan()

    def test_rejects_missing_manifest_and_non_mc_algorithm(self):
        self.mutate(0, lambda manifest: manifest.update(algorithm="different-algorithm"))
        with self.assertRaisesRegex(ValueError, "Monte-Carlo"):
            self.plan()
        (self.directories[0] / "manifest.json").unlink()
        with self.assertRaises(OSError):
            self.plan()

    def test_rejects_nonempty_or_protected_output_and_duplicate_inputs(self):
        self.output.mkdir()
        sentinel = self.output / "do-not-overwrite.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "neu oder leer"):
            self.plan()
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
        with self.assertRaises(ValueError):
            self.plan(output_dir=self.directories[0] / "new-results")
        with self.assertRaises(ValueError):
            self.plan(output_dir=comparison.PROJECT_DIRECTORY / "trained_models" / "new-results")
        with self.assertRaises(ValueError):
            self.plan(run_dirs=[self.directories[0], self.directories[0]], output_dir=self.root / "new")

    def test_comparison_uses_each_model_and_baselines_exactly_once(self):
        before = {path: comparison.sha256(path) for directory in self.directories for path in directory.iterdir()}
        summary, run = self.execute()
        self.assertEqual(summary["status"], "finished")
        self.assertEqual(run.call_count, 2)
        self.assertNotIn("--skip-comparisons", run.call_args_list[0].args[0])
        self.assertIn("--skip-comparisons", run.call_args_list[1].args[0])
        self.assertEqual(len(summary["policies"]), 4)
        self.assertEqual([item["label"] for item in summary["policies"]],
                         ["mc_101", "Random", "Heuristic (default)", "mc_102"])
        for item in summary["policies"]:
            self.assertEqual(item["actual_test_runs"], 2)
            self.assertEqual(item["completion_rate"], 1.0)
            self.assertEqual(item["mean_global_cost"], 11.0)
            self.assertAlmostEqual(item["std_global_cost"], 2**0.5)
        self.assertEqual(summary["phase"], "pilot")
        self.assertTrue(summary["deterministic"])
        self.assertTrue(summary["inputs_unchanged"])
        self.assertEqual(before, {path: comparison.sha256(path) for path in before})
        for name in ("summary.json", "summary.csv", "summary.md", "mc_101/evaluation.json",
                     "mc_102/stdout.log", "mc_102/stderr.log"):
            self.assertTrue((self.output / name).is_file(), name)
        self.assertIn("kein finales Ranking", (self.output / "summary.md").read_text(encoding="utf-8"))

    def test_final_phase_keeps_explicit_test_count_and_single_seed_std_is_null(self):
        summary, _ = self.execute(self.plan(seeds=[61], phase="final"))
        self.assertEqual(summary["test_seeds"], [61])
        self.assertEqual(summary["phase"], "final")
        self.assertTrue(all(item["expected_test_runs"] == 1 for item in summary["policies"]))
        self.assertTrue(all(item["std_global_cost"] is None for item in summary["policies"]))

    def test_truncation_retains_completion_rate_but_never_cost_mean(self):
        def process(command, **options):
            self.report(command, truncate=True)
            return SimpleNamespace(returncode=0)

        summary, _ = self.execute(process=process)
        self.assertEqual(summary["status"], "incomplete")
        item = summary["policies"][0]
        self.assertEqual(item["actual_test_runs"], 2)
        self.assertEqual(item["completed_runs"], 1)
        self.assertEqual(item["truncated_runs"], 1)
        self.assertEqual(item["completion_rate"], 0.5)
        self.assertIsNone(item["mean_global_cost"])
        self.assertIsNone(item["std_global_cost"])
        self.assertEqual(summary["policies"][1]["mean_global_cost"], 11.0)

    def test_failed_process_preserves_partial_artifact_and_continues_other_model(self):
        def process(command, **options):
            if "--skip-comparisons" not in command:
                self.report(command, partial=True)
                options["stderr"].write("fixture failure details\n")
                return SimpleNamespace(returncode=7)
            return self.successful_process(command, **options)

        summary, run = self.execute(process=process)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["executions"][0]["returncode"], 7)
        self.assertEqual(summary["policies"][0]["actual_test_runs"], 1)
        self.assertEqual(summary["policies"][0]["completion_rate"], 0.5)
        self.assertIsNone(summary["policies"][0]["mean_global_cost"])
        self.assertEqual(summary["policies"][1]["actual_test_runs"], 0)
        self.assertEqual(summary["policies"][-1]["mean_global_cost"], 11.0)
        self.assertIn("fixture failure details", (self.output / "mc_101/stderr.log").read_text(encoding="utf-8"))
        self.assertTrue((self.output / "mc_101/evaluation.json").is_file())

    def test_failed_process_with_complete_report_still_has_no_mean(self):
        def process(command, **options):
            self.report(command)
            return SimpleNamespace(returncode=4)

        summary, _ = self.execute(process=process)
        self.assertTrue(all(item["completion_rate"] == 1.0 for item in summary["policies"]))
        self.assertTrue(all(item["mean_global_cost"] is None for item in summary["policies"]))
        self.assertEqual(summary["status"], "failed")

    def test_timeout_keeps_partial_report_and_records_wall_limit(self):
        def process(command, **options):
            self.assertEqual(options["timeout"], 9.0)
            self.report(command, partial=True)
            raise subprocess.TimeoutExpired(command, options["timeout"])

        summary, _ = self.execute(self.plan(wall_timeout_seconds=9.0), process)
        self.assertEqual(summary["wall_timeout_seconds"], 9.0)
        self.assertEqual(summary["artifact_context"]["environment"]["max_simulation_time"], 10000.0)
        self.assertEqual(summary["policies"][0]["actual_test_runs"], 1)
        self.assertIsNone(summary["policies"][0]["mean_global_cost"])
        self.assertTrue(any("Prozesszeitlimit" in error for error in summary["errors"]))

    def test_invalid_or_missing_report_does_not_fabricate_results(self):
        def process(command, **options):
            return SimpleNamespace(returncode=0)

        summary, _ = self.execute(process=process)
        self.assertEqual(summary["status"], "failed")
        self.assertTrue(all(item["actual_test_runs"] == 0 for item in summary["policies"]))
        self.assertTrue(all(item["mean_global_cost"] is None for item in summary["policies"]))

    def test_uncertain_process_cleanup_preserves_partial_report_and_stops_scheduling(self):
        def process(command, **options):
            self.report(command, partial=True)
            raise comparison.EvaluationCleanupError(SimpleNamespace(pid=123456), command, "fixture failure")

        summary, run = self.execute(process=process)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(len(summary["executions"]), 1)
        self.assertEqual(summary["status"], "failed")
        self.assertTrue(summary["executions"][0]["cleanup_uncertain"])
        self.assertEqual(summary["policies"][0]["actual_test_runs"], 1)
        self.assertTrue((self.output / "mc_101/evaluation.json").is_file())
        self.assertFalse((self.output / "mc_102").exists())

    def test_missing_or_invalid_job_counts_cannot_confirm_success(self):
        report_path = self.root / "invalid-metrics.json"
        base = {"status": "finished", "test_seeds": [61, 62], "deterministic": True,
                "runs": [{"policy": comparison.RL_POLICY, "seed": 61, "terminated": True,
                          "truncated": False, "global_cost": 10.0}]}
        for metrics in (None, {}, {"unfinished_jobs": True}, {"unfinished_jobs": -1},
                        {"unfinished_jobs": 1}):
            with self.subTest(metrics=metrics):
                value = deepcopy(base)
                value["runs"][0]["metrics"] = metrics
                report_path.write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaises(ValueError):
                    comparison.checked_report(report_path, [61, 62], [comparison.RL_POLICY])

    def test_rejects_duplicate_and_unexpected_report_seeds_and_exploration(self):
        report_path = self.root / "evaluation.json"
        base = {"status": "finished", "test_seeds": [61, 62], "deterministic": True,
                "runs": [{"policy": comparison.RL_POLICY, "seed": 61, "terminated": True,
                          "truncated": False, "global_cost": 10.0}]}
        for mutation in (lambda value: value["runs"].append(deepcopy(value["runs"][0])),
                         lambda value: value["runs"][0].update(seed=999),
                         lambda value: value.update(deterministic=False)):
            value = deepcopy(base)
            mutation(value)
            report_path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(ValueError):
                comparison.checked_report(report_path, [61, 62], [comparison.RL_POLICY])

    def test_optional_optimized_weights_are_passed_only_to_first_evaluator(self):
        weights_path = self.root / "optimized.json"
        weights_path.write_text('{"best_weights": {"wait_action_weight": 0.4}}', encoding="utf-8")
        weights = {"file": str(weights_path.resolve()), "sha256": comparison.sha256(weights_path),
                   "weights": {"wait_action_weight": 0.4}}
        with patch.object(comparison, "optimized_weights_source", return_value=weights):
            plan = self.plan(optimized_weights=weights_path)
        summary, run = self.execute(plan)
        self.assertIn("--optimized-weights", run.call_args_list[0].args[0])
        self.assertNotIn("--optimized-weights", run.call_args_list[1].args[0])
        self.assertEqual(sum(item["label"] == "Heuristic (optimized)" for item in summary["policies"]), 1)
        self.assertEqual(summary["optimized_weights_source"], weights)

    def test_detects_input_mutation_without_overwriting_training_artifacts(self):
        def process(command, **options):
            result = self.successful_process(command, **options)
            if "--skip-comparisons" in command:
                (self.directories[0] / "model.pt").write_bytes(b"externally modified fixture")
            return result

        summary, _ = self.execute(process=process)
        self.assertFalse(summary["inputs_unchanged"])
        self.assertEqual(summary["status"], "failed")
        self.assertTrue(all(item["mean_global_cost"] is None for item in summary["policies"]))
        self.assertTrue(any("verändert" in error for error in summary["errors"]))

    def test_cli_preflight_failure_never_launches_evaluator(self):
        with patch.object(comparison, "run_evaluator") as run, \
                self.assertRaises(SystemExit) as stopped:
            comparison.main(["--run-dirs", *map(str, self.directories), "--model", str(self.model),
                             "--seeds", "61", "61", "--output-dir", str(self.output)])
        self.assertEqual(stopped.exception.code, 2)
        run.assert_not_called()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
