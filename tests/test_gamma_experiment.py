"""CPU-only checks for the Gamma A/B preflight and comparison helpers; no runs."""

from __future__ import annotations

import builtins
from copy import deepcopy
import importlib
import importlib.util
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_gamma_experiment as experiment


class GammaExperimentPlanTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="gamma-plan-")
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
            "baseline": {"seeds": [31, 32]}, "validation_seeds": [61],
            "evaluation_seeds": [81, 82],
            "hyperparameters": {"gamma": 1.0, "learning_rate": 0.0001,
                                "batch_size": 64, "seed": 201},
            "artifact_context": {
                "schema_version": 6, "model_file": str(self.factory),
                "model_sha256": experiment.sha256(self.factory),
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
                  "episodes": 4, "development_seeds": [41, 42], "trace_decisions": 200,
                  "max_arm_seconds": 900}
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_plan_is_read_only_and_preserves_reference_configuration(self):
        before = {path.name: path.read_bytes() for path in self.run.iterdir()}
        plan = experiment.experiment_plan(self.arguments())
        self.assertEqual(plan["gammas"], {"gamma_1": 1.0, "gamma_0999": 0.999})
        self.assertEqual(plan["episodes_per_arm"], 4)
        self.assertEqual(plan["workers"], 2)
        self.assertEqual(plan["episodes_per_update"], 2)
        self.assertEqual(plan["network_seed"], 201)
        self.assertEqual(plan["train_seeds"], [1, 2])
        self.assertEqual(plan["development_seeds"], [41, 42])
        self.assertEqual(plan["learning_rate"], 0.0001)
        self.assertEqual(plan["batch_size"], 64)
        self.assertEqual(plan["reference_model_sha256"], experiment.sha256(self.checkpoint))
        self.assertTrue(plan["fresh_initialization"])
        self.assertFalse(plan["reference_weights_loaded_for_training"])
        self.assertFalse(self.output.exists())
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.run.iterdir()})

    def test_preflight_does_not_import_runtime_or_start_processes(self):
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

    def test_output_must_be_new_even_when_empty(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "neu"):
            experiment.experiment_plan(self.arguments())
        sentinel = self.output / "existing.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaises(ValueError):
            experiment.experiment_plan(self.arguments())
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_output_cannot_be_reference_child_trained_models_or_checkpoint(self):
        for output in (self.run / "child", self.root / "trained_models" / "new",
                       self.root / "new.pt"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments(output=output))
            self.assertFalse(output.exists())

    def test_protected_training_baseline_validation_and_final_seeds_are_rejected(self):
        for seed in (1, 31, 61, 81):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments(development_seeds=[seed]))
        self.assertFalse(self.output.exists())

    def test_duplicate_invalid_or_empty_development_seeds_are_rejected(self):
        for seeds in ([41, 41], [True], [-1], [2**64], []):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments(development_seeds=seeds))

    def test_reference_must_have_gamma_one_with_legacy_default(self):
        for gamma in (0.999, 0.5, 0.0, float("nan"), float("inf")):
            self.manifest["hyperparameters"]["gamma"] = gamma
            self.write_manifest()
            with self.subTest(gamma=gamma), self.assertRaisesRegex(ValueError, "undiskontiert"):
                experiment.experiment_plan(self.arguments())
        del self.manifest["hyperparameters"]["gamma"]
        self.write_manifest()
        self.assertEqual(experiment.experiment_plan(self.arguments())["gammas"]["gamma_1"], 1.0)

    def test_two_worker_budget_requires_even_positive_episode_count(self):
        for episodes in (True, False, -2, 0, 1, 3, 5):
            with self.subTest(episodes=episodes), self.assertRaisesRegex(ValueError, "gerade"):
                experiment.experiment_plan(self.arguments(episodes=episodes))
        for episodes in (2, 4, 10):
            with self.subTest(episodes=episodes):
                self.assertEqual(experiment.experiment_plan(self.arguments(episodes=episodes))["episodes_per_arm"],
                                 episodes)

    def test_watchdog_and_prefix_limits_are_validated_without_output(self):
        with self.assertRaisesRegex(ValueError, "60"):
            experiment.experiment_plan(self.arguments(max_arm_seconds=59))
        self.assertEqual(experiment.experiment_plan(self.arguments(max_arm_seconds=60))["max_arm_seconds"], 60)
        for decisions in (0, -1, True):
            with self.subTest(decisions=decisions), self.assertRaises(ValueError):
                experiment.experiment_plan(self.arguments(trace_decisions=decisions))
        self.assertFalse(self.output.exists())

    def test_factory_fingerprint_must_match_reference(self):
        self.factory.write_text("# changed fixture\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            experiment.experiment_plan(self.arguments())


class GammaExperimentComparisonTests(unittest.TestCase):
    def reports(self):
        episodes = [
            {"collection": 1, "worker_number": 0, "seed": 1, "decision_count": 3,
             "reward_reason": "completed", "reward": 0.8, "global_cost": 0.25,
             "action_sha256": "indices-0-1-2"},
            {"collection": 1, "worker_number": 1, "seed": 2, "decision_count": 4,
             "reward_reason": "completed", "reward": 0.5, "global_cost": 1.0,
             "action_sha256": "indices-1-1-0-2"},
            {"collection": 2, "worker_number": 0, "seed": 2, "decision_count": 9,
             "reward_reason": "completed", "reward": 0.1, "global_cost": 9.0,
             "action_sha256": "later-indices"},
        ]
        report = {"initial_state": {"policy_sha256": "same-weights", "rng_sha256": "same-rng"},
                  "training_episodes": episodes}
        return deepcopy(report), deepcopy(report)

    def test_identical_first_collection_allows_order_and_later_learning_differences(self):
        left, right = self.reports()
        right["training_episodes"].reverse()
        right["training_episodes"][0]["action_sha256"] = "different-after-learning"
        checks = experiment.validate_pair(left, right)
        self.assertEqual(checks, {"identical_initial_weights": True, "identical_initial_rng": True,
                                  "identical_first_collection_before_learning": True})

    def test_different_initial_weights_or_rng_fail_pair_validation(self):
        for field in ("policy_sha256", "rng_sha256"):
            left, right = self.reports()
            right["initial_state"][field] = "different"
            with self.subTest(field=field), self.assertRaises(ValueError):
                experiment.validate_pair(left, right)

    def test_first_collection_checks_indices_and_episode_identity_not_just_reward(self):
        replacements = {"worker_number": 7, "seed": 99, "decision_count": 100,
                        "reward_reason": "truncated", "reward": -1.0, "global_cost": 2.0,
                        "action_sha256": "same-length-different-index-order"}
        for field, value in replacements.items():
            left, right = self.reports()
            right["training_episodes"][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "ersten Gewichtsupdate"):
                experiment.validate_pair(left, right)

    def test_missing_first_collection_episode_fails_pair_validation(self):
        left, right = self.reports()
        right["training_episodes"].pop(0)
        with self.assertRaises(ValueError):
            experiment.validate_pair(left, right)

    def test_complete_episode_cost_mean_and_timeout_count(self):
        summary = experiment.aggregate_episodes([
            {"reward_reason": "completed", "global_cost": 2.0},
            {"reward_reason": "completed", "global_cost": 6.0},
        ])
        self.assertEqual(summary, {"episodes": 2, "completed": 2, "limits": 0,
                                   "mean_global_cost": 4.0, "mean_completed_only_global_cost": 4.0})

    def test_partial_timeout_cost_never_enters_fair_cost_mean(self):
        summary = experiment.aggregate_episodes([
            {"reward_reason": "completed", "global_cost": 6.0},
            {"reward_reason": "truncated", "global_cost": 0.001},
        ])
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["limits"], 1)
        self.assertIsNone(summary["mean_global_cost"])
        self.assertEqual(summary["mean_completed_only_global_cost"], 6.0)
        for episodes in ([], [{"reward_reason": "truncated", "global_cost": 0.0}]):
            with self.subTest(episodes=episodes):
                result = experiment.aggregate_episodes(episodes)
                self.assertIsNone(result["mean_global_cost"])
                self.assertIsNone(result["mean_completed_only_global_cost"])


class GammaExperimentCpuStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [name for name in ("torch", "numpy") if importlib.util.find_spec(name) is None]
        if missing:
            raise unittest.SkipTest("Optional CPU dependencies missing: " + ", ".join(missing))
        cls.torch = importlib.import_module("torch")
        cls.np = importlib.import_module("numpy")
        cls.checkpoint = importlib.import_module("SpineML.Control.RLPolicy.Shared.TrainingCheckpoint")

    def setUp(self):
        # capture_random_state must never initialize or read a CUDA device here.
        availability = patch.object(self.torch.cuda, "is_available", return_value=False)
        availability.start()
        self.addCleanup(availability.stop)
        self.original_rng = self.checkpoint.capture_random_state()
        self.addCleanup(self.checkpoint.restore_random_state, self.original_rng)

    def rng_digest(self):
        return experiment.state_digest(self.checkpoint.capture_random_state())

    def test_state_digest_is_stable_for_copies_key_order_and_equal_tensor_values(self):
        value = {"weights": self.torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                 "rng": [self.np.array([1, 2, 3], dtype=self.np.uint32), (1, 2)]}
        reordered = {"rng": deepcopy(value["rng"]), "weights": value["weights"].clone()}
        self.assertEqual(experiment.state_digest(value), experiment.state_digest(reordered))
        reordered["weights"][0, 0] += 1
        self.assertNotEqual(experiment.state_digest(value), experiment.state_digest(reordered))

    def test_state_digest_detects_action_order_shape_and_dtype_changes(self):
        values = self.np.array([0, 1, 2], dtype=self.np.int64)
        expected = experiment.state_digest(values)
        for changed in (values[::-1], values.reshape(1, 3), values.astype(self.np.int32)):
            with self.subTest(shape=changed.shape, dtype=changed.dtype):
                self.assertNotEqual(expected, experiment.state_digest(changed))

    def test_preserved_random_state_restores_all_cpu_streams_on_success_and_error(self):
        for fail in (False, True):
            before = self.rng_digest()
            try:
                with experiment.preserved_random_state():
                    random.random()
                    self.np.random.random(3)
                    self.torch.rand(3)
                    self.assertNotEqual(before, self.rng_digest())
                    if fail:
                        raise RuntimeError("fixture failure")
            except RuntimeError as error:
                self.assertTrue(fail)
                self.assertEqual(str(error), "fixture failure")
            self.assertEqual(before, self.rng_digest())

    def policy(self, *, fail=False):
        torch, np = self.torch, self.np

        class FakePolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("fixed_weights", torch.tensor([1.0, 2.0]))
                self.seen_modes = []

            def logits(self, observation):
                self.seen_modes.append((self.training, torch.is_inference_mode_enabled()))
                random.random()
                np.random.random()
                torch.rand(1)
                if fail:
                    raise RuntimeError("inference fixture failure")
                return torch.tensor([[0.0, 1.0, 100.0]])

        return FakePolicy()

    def test_start_probabilities_restores_mode_rng_and_weights_and_ignores_padding(self):
        probe = {"seed": 41, "candidate_types": ["release_job", "wait_job"],
                 "observation": {"fixture": True}, "initial_observation_sha256": "observation-hash"}
        for training in (True, False):
            policy = self.policy()
            policy.train(training)
            before_rng, before_weights = self.rng_digest(), experiment.state_digest(policy.state_dict())
            result = experiment.start_probabilities(SimpleNamespace(policy=policy), [probe])
            with self.subTest(training=training):
                self.assertEqual(policy.training, training)
                self.assertEqual(policy.seen_modes, [(False, True)])
                self.assertEqual(self.rng_digest(), before_rng)
                self.assertEqual(experiment.state_digest(policy.state_dict()), before_weights)
                self.assertEqual(result[0]["seed"], 41)
                self.assertEqual(result[0]["initial_observation_sha256"], "observation-hash")
                self.assertEqual(result[0]["argmax_action_type"], "wait_job")
                probabilities = [candidate["probability"] for candidate in result[0]["candidates"]]
                self.assertEqual(len(probabilities), 2)
                self.assertAlmostEqual(sum(probabilities), 1.0)
                self.assertAlmostEqual(probabilities[1], 0.7310586)

    def test_start_probabilities_restores_mode_and_rng_after_failed_inference(self):
        policy = self.policy(fail=True)
        before = self.rng_digest()
        with self.assertRaisesRegex(RuntimeError, "inference fixture"):
            experiment.start_probabilities(SimpleNamespace(policy=policy), [{
                "seed": 41, "candidate_types": ["release_job", "wait_job"],
                "observation": {}, "initial_observation_sha256": "fixture",
            }])
        self.assertTrue(policy.training)
        self.assertEqual(before, self.rng_digest())


if __name__ == "__main__":
    unittest.main()
