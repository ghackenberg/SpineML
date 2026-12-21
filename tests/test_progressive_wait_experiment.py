"""CPU-only progressive-pilot protocol, provenance, arithmetic and orchestration tests."""

import builtins
from copy import deepcopy
import json
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_progressive_wait_experiment as experiment
from test_wait_penalty_experiment import WaitExperimentFixture, matching_report


class ProgressiveFixture(WaitExperimentFixture):
    def setUp(self):
        super().setUp()
        self.control = matching_report()
        self.control.update(arm="wait_penalty", voluntary_wait_penalty=0.0001)
        self.control["collections"].insert(0, {"collection": 0, "policy_sha256": "initial-weights"})
        for row in self.control["development_sampling"]:
            row.update(decision_count=100, voluntary_wait_count=4, episode_wait_penalty=0.0004,
                       base_terminal_reward=0.5, training_return=0.4996, reward=0.4996)
        self.control_manifest["hyperparameters"]["voluntary_wait_penalty"] = 0.0001
        self.control_manifest["artifact_context"]["environment"]["voluntary_wait_penalty"] = 0.0001
        self.original_comparison = {"status": "finished", "penalty_B": deepcopy(self.control), "fairness_checks": {
            "zero_penalty_check": {"first_update_weights_identical": True},
            "wait_penalty": {key: True for key in ("identical_initial_weights", "identical_initial_rng",
                "identical_cached_start_observations", "identical_first_collection_base_trajectory",
                "reward_arithmetic_validated")}}}
        self.write_progressive_control()

    def arguments(self, **overrides):
        overrides.setdefault("voluntary_wait_penalty_mode", "progressive")
        overrides.setdefault("voluntary_wait_penalty_cap", 10)
        return super().arguments(**overrides)

    def write_progressive_control(self):
        self.write_control()
        self.write(self.control_dir.parent / "comparison.json", self.original_comparison)

    def report(self, *, constant_check):
        result = deepcopy(self.control)
        mode = "constant" if constant_check else "progressive"
        result.update(arm="constant_check" if constant_check else "progressive",
                      voluntary_wait_penalty_mode=mode, voluntary_wait_penalty_cap=10)
        if constant_check:
            result["training_episodes"] = result["training_episodes"][:2]
            result["collections"] = result["collections"][:2]
            result["training"]["episodes"] = 2
            result["development_sampling"], result["start_prefixes"] = [], []
        else:
            result["collections"][1]["policy_sha256"] = "progressive-first-update"
        for row in result["training_episodes"] + result["development_sampling"]:
            units = row["voluntary_wait_count"] * (1 if constant_check else 2)
            row.update(episode_wait_penalty_units=units, voluntary_wait_penalty_mode=mode,
                       voluntary_wait_penalty_cap=10, episode_wait_penalty=0.0001 * units,
                       training_return=row["base_terminal_reward"] - 0.0001 * units,
                       reward=row["base_terminal_reward"] - 0.0001 * units)
        return result


class ProgressivePlanTests(ProgressiveFixture):
    def test_defaults_and_preflight_are_explicit_fresh_and_read_only(self):
        args = experiment.parser().parse_args(["--output", str(self.output)])
        self.assertEqual(args.voluntary_wait_penalty, 0.0001)
        self.assertEqual(args.voluntary_wait_penalty_mode, "progressive")
        self.assertEqual(args.voluntary_wait_penalty_cap, 10)
        self.assertEqual(args.episodes, 12)
        before = {str(p): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        original_import = builtins.__import__

        def standard_only(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "numpy", "tianshou", "gymnasium", "SpineML"}:
                raise AssertionError(f"Unexpected runtime import: {name}")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=standard_only), patch.object(experiment.subprocess, "Popen") as launch:
            plan = experiment.experiment_plan(self.arguments())
        launch.assert_not_called()
        self.assertEqual(plan["arms"], {"constant_check": {"rate": 0.0001, "episodes": 2, "mode": "constant", "cap": 10},
                                        "progressive": {"rate": 0.0001, "episodes": 12, "mode": "progressive", "cap": 10}})
        self.assertEqual(plan["fresh_training_budget"], 14)
        self.assertTrue(plan["control_reused"])
        self.assertTrue(plan["fresh_initialization"])
        self.assertFalse(plan["reference_weights_loaded_for_training"])
        self.assertFalse(self.output.exists())
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
        experiment.verify_inputs(plan)

    def test_only_predeclared_progressive_base_cap_budget_and_gamma_none_are_allowed(self):
        for field, value in (("episodes", 50), ("gamma", 0.999), ("baseline_mode", "past-episode-mean"),
                             ("voluntary_wait_penalty", 0.001), ("voluntary_wait_penalty_mode", "constant"),
                             ("voluntary_wait_penalty_cap", 20), ("voluntary_wait_penalty_cap", True),
                             ("trace_decisions", 100), ("development_seeds", [42, 41]), ("max_arm_seconds", 7200)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments(**{field: value}))
        self.assertFalse(self.output.exists())

    def test_historical_control_protocol_and_equivalence_provenance_are_required(self):
        original = deepcopy((self.control, self.control_manifest, self.original_plan, self.original_comparison))
        changes = [lambda: self.control.update(status="running"), lambda: self.control.update(arm="no_baseline"),
                   lambda: self.control.update(voluntary_wait_penalty=0.001),
                   lambda: self.control.update(voluntary_wait_penalty_mode="progressive"),
                   lambda: self.original_plan.update(status="running"), lambda: self.original_plan.update(network_seed=202),
                   lambda: self.original_plan.update(reference_weights_loaded_for_training=True),
                   lambda: self.original_comparison["fairness_checks"]["zero_penalty_check"].update(first_update_weights_identical=False),
                   lambda: self.original_comparison["fairness_checks"]["wait_penalty"].update(identical_initial_rng=False),
                   lambda: self.control_manifest["hyperparameters"].update(learning_rate=0.001),
                   lambda: self.control_manifest["artifact_context"]["environment"].update(response_timeout=999),
                   lambda: self.control["training_episodes"].pop()]
        for change in changes:
            self.control, self.control_manifest, self.original_plan, self.original_comparison = deepcopy(original)
            change()
            self.write_progressive_control()
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments())

    def test_all_historical_files_and_reference_inputs_are_hash_guarded(self):
        plan = experiment.experiment_plan(self.arguments())
        for name in plan["control_file_hashes"]:
            from pathlib import Path
            path = Path(name)
            original = path.read_bytes()
            path.write_bytes(original + b" changed")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "changed"):
                experiment.verify_inputs(plan)
            path.write_bytes(original)

    def test_outputs_cannot_be_inside_historical_experiment_or_references(self):
        for output in (self.control_dir.parent / "new", self.control_dir / "new", self.reference / "new"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments(output=output))


class ProgressiveComparisonTests(ProgressiveFixture):
    def test_constant_check_reproduces_update_progressive_changes_units_and_return(self):
        check = experiment.validate_match(self.control, self.report(constant_check=True), constant_check=True)
        self.assertTrue(check["first_update_weights_identical"])
        self.assertTrue(check["first_update_weights_equality_required"])
        self.assertFalse(check["first_collection_penalty_units_differ"])
        result = experiment.validate_match(self.control, self.report(constant_check=False), constant_check=False)
        self.assertFalse(result["first_update_weights_identical"])
        self.assertFalse(result["first_update_weights_equality_required"])
        self.assertTrue(result["first_collection_penalty_units_differ"])
        self.assertTrue(result["first_collection_augmented_returns_differ"])

    def test_initial_rng_weights_first_base_actions_and_cost_must_match(self):
        mutations = [lambda r: r["initial_state"].update(policy_sha256="bad"),
                     lambda r: r["initial_state"].update(rng_sha256="bad"),
                     lambda r: r["initial_state"]["start_probabilities"][0].update(initial_observation_sha256="bad"),
                     lambda r: r["training_episodes"][0].update(action_sha256="bad"),
                     lambda r: r["training_episodes"][0].update(global_cost=99),
                     lambda r: r["training_episodes"][0].update(base_terminal_reward=0.9)]
        for mutate in mutations:
            report = self.report(constant_check=False)
            mutate(report)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                experiment.validate_match(self.control, report, constant_check=False)

    def test_constant_smoke_wrong_update_fails_and_incomplete_progressive_evaluation_fails(self):
        report = self.report(constant_check=True)
        report["collections"][1]["policy_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "first-update"):
            experiment.validate_match(self.control, report, constant_check=True)
        for field in ("training_episodes", "collections", "development_sampling", "start_prefixes"):
            report = self.report(constant_check=False)
            report[field].pop()
            with self.subTest(field=field), self.assertRaises(ValueError):
                experiment.validate_match(self.control, report, constant_check=False)

    def test_progressive_requires_observed_units_and_uses_rate_times_units_not_count(self):
        for mutation in (lambda r: r["training_episodes"][0].pop("episode_wait_penalty_units"),
                         lambda r: r["training_episodes"][0].update(episode_wait_penalty=0.0001),
                         lambda r: r["development_sampling"][0].update(training_return=0.4996)):
            report = self.report(constant_check=False)
            mutation(report)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                experiment.validate_match(self.control, report, constant_check=False)

    def test_progressive_prefix_limit_is_maximum200_and_early_end_must_be_observed(self):
        report = self.report(constant_check=False)
        report["start_prefixes"][0].update(decisions=123, episode_end_observed=True, terminated=True, truncated=False)
        experiment.validate_match(self.control, report, constant_check=False)
        report["start_prefixes"][0].update(terminated=False, truncated=True)
        experiment.validate_match(self.control, report, constant_check=False)
        for values in ({"episode_end_observed": False}, {"terminated": False, "truncated": False},
                       {"decisions": 0}, {"decisions": 201}, {"decisions": True}):
            broken = deepcopy(report)
            broken["start_prefixes"][0].update(**values)
            with self.subTest(values=values), self.assertRaises(ValueError):
                experiment.validate_match(self.control, broken, constant_check=False)
        historical = deepcopy(self.control)
        historical["start_prefixes"][0].update(decisions=123, episode_end_observed=True, terminated=True)
        with self.assertRaisesRegex(ValueError, "historical constant control"):
            experiment.validate_report(historical, "constant", 12)


class ProgressiveOrchestrationTests(ProgressiveFixture):
    def launcher(self, *, bad_smoke=False):
        events = []

        def launch(command, **kwargs):
            arm = command[-1]
            events.append(("launch", arm))
            report = self.report(constant_check=arm == "constant_check")
            if bad_smoke:
                report["collections"][1]["policy_sha256"] = "bad-smoke"
            destination = self.output / arm
            destination.mkdir()
            self.write(destination / "experiment_arm_report.json", report)

            def wait(**kwargs):
                events.append(("finished", arm))
                return 0

            return SimpleNamespace(pid=123, wait=wait, poll=lambda: 0)
        return events, launch

    def test_two_then_twelve_sequential_subprocesses_preserve_historical_artifacts(self):
        before = {str(p): p.read_bytes() for p in self.control_dir.parent.rglob("*") if p.is_file()}
        events, launch = self.launcher()
        with (patch.object(experiment.subprocess, "Popen", side_effect=launch),
              patch.object(experiment.shared, "write_json", side_effect=self.write),
              patch.object(experiment.training, "current_source_hashes", return_value={})):
            experiment.run_experiment(self.arguments())
        self.assertEqual(events, [("launch", "constant_check"), ("finished", "constant_check"),
                                  ("launch", "progressive"), ("finished", "progressive")])
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.control_dir.parent.rglob("*") if p.is_file()})
        comparison = json.loads((self.output / "comparison.json").read_text())
        self.assertEqual(comparison["fresh_training_budget"], 14)
        self.assertTrue(comparison["control_reused"])
        self.assertEqual(json.loads((self.output / "experiment.json").read_text())["status"], "finished")

    def test_failed_constant_check_never_launches_progressive_or_produces_comparison(self):
        events, launch = self.launcher(bad_smoke=True)
        with (patch.object(experiment.subprocess, "Popen", side_effect=launch),
              patch.object(experiment.shared, "write_json", side_effect=self.write),
              patch.object(experiment.training, "current_source_hashes", return_value={}), self.assertRaises(ValueError)):
            experiment.run_experiment(self.arguments())
        self.assertEqual(len(events), 2)
        self.assertFalse((self.output / "progressive").exists())
        self.assertFalse((self.output / "comparison.json").exists())

    def test_worker_injects_explicit_modes_caps_without_global_mutation_or_loading_reference_weights(self):
        plan = experiment.experiment_plan(self.arguments())
        before = deepcopy(experiment.training.ARMS)
        with patch.object(experiment.training, "_run_training_arm") as run:
            experiment.run_arm(plan, "progressive")
        run.assert_called_once()
        self.assertEqual(run.call_args.kwargs["protocol"], {"rate": 0.0001, "episodes": 12, "mode": "progressive", "cap": 10})
        self.assertTrue(run.call_args.kwargs["evaluate"])
        self.assertEqual(experiment.training.ARMS, before)
        self.assertEqual(run.call_args.kwargs["source_manifest"], plan["control_manifest"])

    def test_watchdog_only_stops_owned_process_and_blocks_progressive(self):
        process = SimpleNamespace(pid=123, poll=lambda: None)
        process.wait = lambda **kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired("owned", 10))
        with (patch.object(experiment.subprocess, "Popen", return_value=process) as launch,
              patch.object(experiment.shared, "stop_owned_process") as stop,
              patch.object(experiment.shared, "write_json", side_effect=self.write),
              patch.object(experiment.training, "current_source_hashes", return_value={}),
              patch.object(experiment, "monotonic", side_effect=[0, 1801]), self.assertRaises(TimeoutError)):
            experiment.run_experiment(self.arguments())
        launch.assert_called_once()
        stop.assert_called_with(process)
        self.assertFalse((self.output / "comparison.json").exists())
        self.assertEqual(json.loads((self.output / "experiment.json").read_text())["status"], "interrupted")


if __name__ == "__main__":
    unittest.main()
