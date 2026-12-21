"""CPU-only baseline experiment preflight, logging and orchestration checks; no training."""

from __future__ import annotations

import builtins
from copy import deepcopy
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_baseline_experiment as experiment


EMPTY_BASELINE = {"episode_count": 0, "return_sum": 0.0, "value": 0.0}


class BaselineExperimentFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="baseline-plan-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.run = self.root / "frozen_run"
        self.run.mkdir()
        self.output = self.root / "new_experiment"
        self.factory = self.root / "factory.py"
        self.factory.write_text("# CPU fixture: never executed\n", encoding="utf-8")
        self.checkpoint = self.run / "model.pt"
        self.checkpoint.write_bytes(b"not a model; this test must never load it")
        self.manifest = {
            "algorithm": "TianshouREINFORCE", "policy_class": "MonteCarloPolicy",
            "checkpoint_file": "model.pt", "train_seeds": [1, 2],
            "baseline": {"seeds": [31, 32]}, "validation_seeds": [61], "evaluation_seeds": [81, 82],
            "hyperparameters": {"gamma": 1.0, "learning_rate": 0.0001, "batch_size": 64, "seed": 201},
            "artifact_context": {
                "schema_version": 6, "model_file": str(self.factory),
                "model_sha256": experiment.shared.sha256(self.factory),
                "global_weights": {"makespan": 1}, "baseline_reference_values": {"makespan": 1},
                "environment": {"max_simulation_time": 100, "response_timeout": 5, "max_actions": 4},
                "observation_schema": {"fixture": True},
            },
        }
        self.write_manifest()

    def write_manifest(self):
        (self.run / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def arguments(self, **overrides):
        values = {"reference_run": self.run, "model": self.factory, "output": self.output,
                  "episodes": 12, "development_seeds": [41, 42], "trace_decisions": 200,
                  "max_arm_seconds": 1800}
        values.update(overrides)
        return SimpleNamespace(**values)


class BaselineExperimentPlanTests(BaselineExperimentFixture):
    def test_parser_defaults_match_controlled_budget(self):
        args = experiment.parser().parse_args(["--output", str(self.output)])
        self.assertEqual(args.episodes, 12)
        self.assertEqual(args.development_seeds, [41, 42])
        self.assertEqual(args.trace_decisions, 200)
        self.assertEqual(args.max_arm_seconds, 1800)
        self.assertEqual(args.reference_run.name, "mc_201")

    def test_plan_is_read_only_fresh_and_has_one_controlled_difference(self):
        before = {path.name: path.read_bytes() for path in self.run.iterdir()}
        plan = experiment.experiment_plan(self.arguments())
        self.assertEqual(plan["baseline_modes"], {"no_baseline": "none", "past_episode_mean": "past-episode-mean"})
        self.assertEqual(plan["gamma"], 1.0)
        self.assertNotIn("gammas", plan)
        for name, value in (("episodes_per_arm", 12), ("workers", 2), ("episodes_per_update", 2),
                            ("network_seed", 201), ("learning_rate", 0.0001), ("batch_size", 64),
                            ("policy_seed", 501), ("trace_decisions", 200), ("max_arm_seconds", 1800)):
            self.assertEqual(plan[name], value)
        self.assertEqual(plan["train_seeds"], [1, 2])
        self.assertEqual(plan["development_seeds"], [41, 42])
        self.assertEqual(plan["arm_execution"], "sequential_subprocesses")
        self.assertTrue(plan["fresh_initialization"])
        self.assertFalse(plan["reference_weights_loaded_for_training"])
        self.assertEqual(plan["baseline_definition"]["initial_value"], 0.0)
        self.assertEqual(plan["baseline_definition"]["data_scope"], "completed training collections from this arm only")
        self.assertIn("current collection", plan["baseline_definition"]["excluded_data"])
        self.assertFalse(self.output.exists())
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.run.iterdir()})

    def test_preflight_has_no_runtime_imports_or_processes(self):
        original_import = builtins.__import__

        def standard_library_only(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "numpy", "tianshou", "SpineML"}:
                raise AssertionError(f"Unexpected runtime import: {name}")
            return original_import(name, *args, **kwargs)

        with (patch("builtins.__import__", side_effect=standard_library_only),
              patch.object(experiment.subprocess, "Popen") as launch):
            experiment.experiment_plan(self.arguments())
        launch.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_budget_is_even_and_strictly_greater_than_previous_four_episode_pilot(self):
        for episodes in (True, False, -2, 0, 1, 2, 3, 4, 5, 7, 12.0):
            with self.subTest(episodes=episodes), self.assertRaisesRegex(ValueError, "größer als 4"):
                experiment.experiment_plan(self.arguments(episodes=episodes))
        for episodes in (6, 12, 14):
            self.assertEqual(experiment.experiment_plan(self.arguments(episodes=episodes))["episodes_per_arm"], episodes)

    def test_reference_settings_cannot_silently_change_controlled_protocol(self):
        for field, value in (("learning_rate", 0.001), ("batch_size", 32), ("seed", 202)):
            original = self.manifest["hyperparameters"][field]
            self.manifest["hyperparameters"][field] = value
            self.write_manifest()
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "benötigt"):
                experiment.experiment_plan(self.arguments())
            self.manifest["hyperparameters"][field] = original
        self.manifest["hyperparameters"]["gamma"] = 0.999
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "undiskontiert"):
            experiment.experiment_plan(self.arguments())

    def test_legacy_gamma_one_default_is_allowed(self):
        del self.manifest["hyperparameters"]["gamma"]
        self.write_manifest()
        self.assertEqual(experiment.experiment_plan(self.arguments())["gamma"], 1.0)

    def test_shared_preflight_protects_outputs_seeds_and_reference_factory(self):
        for output in (self.run / "child", self.root / "trained_models" / "new", self.root / "new.pt"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments(output=output))
            self.assertFalse(output.exists())
        for seeds in ([1], [31], [61], [81], [41, 41], [True], [-1], [2**64], []):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments(development_seeds=seeds))
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "neu"):
            experiment.experiment_plan(self.arguments())

    def test_watchdog_and_prefix_limits_reject_invalid_values_without_output(self):
        for seconds in (True, 0, 59, float("nan"), 1800.0):
            with self.subTest(seconds=seconds), self.assertRaisesRegex(ValueError, "60"):
                experiment.experiment_plan(self.arguments(max_arm_seconds=seconds))
        for decisions in (True, 0, -1):
            with self.subTest(decisions=decisions), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments(trace_decisions=decisions))
        self.assertFalse(self.output.exists())

    def test_input_fingerprints_are_read_only_and_detect_reference_mutations(self):
        plan = experiment.experiment_plan(self.arguments())
        experiment.verify_inputs(plan)
        for path in (self.checkpoint, self.run / "manifest.json", self.factory):
            before = path.read_bytes()
            path.write_bytes(before + b" changed")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "verändert"):
                experiment.verify_inputs(plan)
            path.write_bytes(before)
        self.assertFalse(self.output.exists())


class BaselineSignalTests(unittest.TestCase):
    def episodes(self):
        return [{"decision_count": 2, "reward": 0.8}, {"decision_count": 6, "reward": -1.0}]

    def test_gamma_one_raw_and_advantage_statistics_are_transition_weighted(self):
        signal = experiment.terminal_learning_signal(self.episodes(), 0.2)
        self.assertEqual(signal["transitions"], 8)
        self.assertAlmostEqual(signal["raw_return_mean"], -0.55)
        self.assertEqual(signal["raw_return_min"], -1.0)
        self.assertEqual(signal["raw_return_max"], 0.8)
        self.assertAlmostEqual(signal["raw_return_std"], (0.25 * 0.75 * 1.8 ** 2) ** 0.5)
        self.assertEqual(signal["raw_return_std"], signal["advantage_std"])
        self.assertAlmostEqual(signal["advantage_mean"], -0.75)
        self.assertAlmostEqual(signal["advantage_min"], -1.2)
        self.assertAlmostEqual(signal["advantage_max"], 0.6)
        self.assertEqual((signal["positive"], signal["negative"], signal["zero"]), (2, 6, 0))
        equal = experiment.terminal_learning_signal(self.episodes(), 0.8)
        self.assertEqual((equal["positive"], equal["negative"], equal["zero"]), (0, 6, 2))

    def test_signal_none_at_initial_boundary_and_invalid_values_fail(self):
        self.assertIsNone(experiment.terminal_learning_signal([], 0.0))
        for episodes, baseline in ((self.episodes(), float("nan")),
                                   ([{"decision_count": 0, "reward": 1.0}], 0.0),
                                   ([{"decision_count": 2, "reward": float("inf")}], 0.0)):
            with self.subTest(episodes=episodes), self.assertRaises(ValueError):
                experiment.terminal_learning_signal(episodes, baseline)

    def test_no_baseline_signal_is_derived_without_algorithm_changes(self):
        model = SimpleNamespace(baseline_mode="none")
        result = experiment.collection_signal(model, self.episodes(), {"value": 0.9})
        self.assertEqual(result["source"], "terminal_rewards_gamma_one")
        self.assertEqual(result["baseline_used"], 0.0)
        self.assertEqual(result["raw_return_mean"], result["advantage_mean"])

    def test_baseline_signal_uses_actual_algorithm_data_and_previous_collection_only(self):
        actual = experiment.terminal_learning_signal(self.episodes(), 0.2)
        model = SimpleNamespace(baseline_mode="past-episode-mean", last_learning_signal=actual)
        result = experiment.collection_signal(model, self.episodes(), {"value": 0.2})
        self.assertEqual(result, {**actual, "source": "algorithm_preprocess"})
        for field, value in (("baseline_used", -0.1), ("transitions", 7), ("raw_return_mean", 0.5),
                             ("advantage_mean", 0.5), ("advantage_min", float("nan"))):
            model.last_learning_signal = {**actual, field: value}
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                experiment.collection_signal(model, self.episodes(), {"value": 0.2})

    def test_baseline_commit_is_episode_weighted_includes_timeouts_and_never_uses_lengths(self):
        after = {"episode_count": 2, "return_sum": -0.2, "value": -0.1}
        experiment.validate_baseline_commit("past-episode-mean", EMPTY_BASELINE, after, self.episodes())
        # A transition-weighted mean (-0.55) is not an allowed baseline value.
        with self.assertRaisesRegex(RuntimeError, "gleichgewichtet"):
            experiment.validate_baseline_commit("past-episode-mean", EMPTY_BASELINE,
                                                {**after, "value": -0.55}, self.episodes())
        experiment.validate_baseline_commit("none", EMPTY_BASELINE, EMPTY_BASELINE, self.episodes())
        with self.assertRaises(RuntimeError):
            experiment.validate_baseline_commit("none", EMPTY_BASELINE, after, self.episodes())


def matching_reports():
    episodes = [
        {"collection": 1, "worker_number": 0, "seed": 1, "decision_count": 3,
         "reward_reason": "completed", "reward": 0.8, "global_cost": 0.25, "action_sha256": "acts-a"},
        {"collection": 1, "worker_number": 1, "seed": 2, "decision_count": 4,
         "reward_reason": "completed", "reward": 0.5, "global_cost": 1.0, "action_sha256": "acts-b"},
    ]
    report = {"initial_state": {"policy_sha256": "weights", "rng_sha256": "rng",
                                "baseline_state": deepcopy(EMPTY_BASELINE),
                                "start_probabilities": [{"seed": 41, "initial_observation_sha256": "observation-a"},
                                                        {"seed": 42, "initial_observation_sha256": "observation-b"}]},
              "training_episodes": episodes, "collections": [{"collection": 1, "policy_sha256": "first-update"}]}
    return deepcopy(report), deepcopy(report)


class BaselineFairnessTests(unittest.TestCase):
    def test_shared_fairness_and_zero_baseline_first_update_are_required(self):
        left, right = matching_reports()
        checks = experiment.validate_pair(left, right)
        self.assertTrue(all(checks.values()))
        self.assertEqual(len(checks), 6)
        for field, value in (("policy_sha256", "different"), ("rng_sha256", "different"),
                             ("baseline_state", {"episode_count": 2, "return_sum": 1.0, "value": 0.5})):
            left, right = matching_reports()
            right["initial_state"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                experiment.validate_pair(left, right)

    def test_different_first_actions_or_first_update_fail(self):
        left, right = matching_reports()
        right["training_episodes"][0]["action_sha256"] = "different-actions"
        with self.assertRaises(ValueError):
            experiment.validate_pair(left, right)
        left, right = matching_reports()
        right["collections"][0]["policy_sha256"] = "different-update"
        with self.assertRaisesRegex(ValueError, "Gewichtsupdates"):
            experiment.validate_pair(left, right)
        right["collections"] = []
        with self.assertRaisesRegex(ValueError, "genau einmal"):
            experiment.validate_pair(left, right)

    def test_start_observation_fingerprints_match_even_when_probe_order_differs(self):
        left, right = matching_reports()
        right["initial_state"]["start_probabilities"].reverse()
        experiment.validate_pair(left, right)
        right["initial_state"]["start_probabilities"][0]["initial_observation_sha256"] = "different-observation"
        with self.assertRaisesRegex(ValueError, "Startbeobachtungen"):
            experiment.validate_pair(left, right)


class BaselineGradientObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("torch") is None:
            raise unittest.SkipTest("Optional CPU dependency torch is missing")
        cls.torch = importlib.import_module("torch")

    def test_last_minibatch_gradient_norm_reads_cpu_gradients_without_mutation(self):
        policy = self.torch.nn.Linear(2, 1)
        model = SimpleNamespace(policy=policy)
        self.assertIsNone(experiment.last_minibatch_gradient_norm(model))
        policy.weight.grad = self.torch.tensor([[3.0, 4.0]])
        policy.bias.grad = self.torch.tensor([12.0])
        before = [(parameter.detach().clone(), parameter.grad.clone()) for parameter in policy.parameters()]
        with patch.object(self.torch.cuda, "is_available", side_effect=AssertionError("No CUDA inspection")):
            self.assertEqual(experiment.last_minibatch_gradient_norm(model), 13.0)
        for parameter, (weight, gradient) in zip(policy.parameters(), before):
            self.assertTrue(self.torch.equal(parameter, weight))
            self.assertTrue(self.torch.equal(parameter.grad, gradient))
        policy.bias.grad.fill_(float("nan"))
        with self.assertRaisesRegex(RuntimeError, "nicht endlich"):
            experiment.last_minibatch_gradient_norm(model)


class BaselineOrchestrationTests(BaselineExperimentFixture):
    @staticmethod
    def cpu_write_json(path, value):
        path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")

    def test_arms_are_sequential_subprocesses_and_summary_requires_both(self):
        events = []
        left, right = matching_reports()

        def fake_launch(command, **kwargs):
            arm = command[-1]
            events.append(("launch", arm))
            self.assertEqual(kwargs["cwd"], experiment.ROOT)
            destination = self.output / arm
            destination.mkdir()
            report = deepcopy(left if arm == "no_baseline" else right)
            report.update({"arm": arm, "gamma": 1.0, "baseline_mode": experiment.ARMS[arm],
                           "baseline_state": deepcopy(EMPTY_BASELINE), "training": {}, "gradient_updates": 1,
                           "elapsed_seconds": 1.0, "final_start_probabilities": [],
                           "development_sampling": [], "start_prefixes": []})
            self.cpu_write_json(destination / "experiment_arm_report.json", report)

            def wait(**wait_kwargs):
                events.append(("finished", arm))
                return 0

            return SimpleNamespace(pid=123, wait=wait, poll=lambda: 0)

        with (patch.object(experiment.subprocess, "Popen", side_effect=fake_launch),
              patch.object(experiment.shared, "write_json", side_effect=self.cpu_write_json)):
            experiment.run_experiment(self.arguments())
        self.assertEqual(events, [("launch", "no_baseline"), ("finished", "no_baseline"),
                                  ("launch", "past_episode_mean"), ("finished", "past_episode_mean")])
        plan = json.loads((self.output / "experiment.json").read_text(encoding="utf-8"))
        summary = json.loads((self.output / "comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["status"], "finished")
        self.assertEqual(summary["status"], "finished")
        self.assertEqual(set(summary["arms"]), set(experiment.ARMS))
        self.assertTrue(all(summary["fairness_checks"].values()))

    def test_failed_arm_does_not_launch_second_or_publish_comparison(self):
        process = SimpleNamespace(pid=123, wait=lambda **kwargs: 1, poll=lambda: 1)
        with (patch.object(experiment.subprocess, "Popen", return_value=process) as launch,
              patch.object(experiment.shared, "write_json", side_effect=self.cpu_write_json),
              self.assertRaisesRegex(RuntimeError, "Code 1")):
            experiment.run_experiment(self.arguments())
        self.assertEqual(launch.call_count, 1)
        plan = json.loads((self.output / "experiment.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["status"], "failed")
        self.assertFalse((self.output / "comparison.json").exists())

    def test_watchdog_stops_only_owned_process_and_marks_incomplete(self):
        def timeout(**kwargs):
            raise subprocess.TimeoutExpired("fake-child", kwargs["timeout"])

        process = SimpleNamespace(pid=123, wait=timeout)
        with (patch.object(experiment.subprocess, "Popen", return_value=process) as launch,
              patch.object(experiment.shared, "write_json", side_effect=self.cpu_write_json),
              patch.object(experiment.shared, "stop_owned_process") as stop,
              patch.object(experiment, "monotonic", side_effect=[0.0, 1801.0]),
              self.assertRaises(TimeoutError)):
            experiment.run_experiment(self.arguments())
        self.assertEqual(launch.call_count, 1)
        self.assertTrue(all(call.args == (process,) for call in stop.call_args_list))
        self.assertGreaterEqual(stop.call_count, 1)
        plan = json.loads((self.output / "experiment.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["status"], "interrupted")
        self.assertFalse((self.output / "comparison.json").exists())


if __name__ == "__main__":
    unittest.main()
