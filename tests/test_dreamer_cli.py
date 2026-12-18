"""CLI round/seed checks; no CUDA network or Salabim simulation is started."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import dreamer_training, train_rl_policy
from SpineML.Control.RLPolicy.Dreamer.DreamerArchitecture import DREAMER_ARCHITECTURE_VERSION


class DreamerCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="dreamer-cli-")
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "new-run"

    def _parse(self, *arguments, algorithm="dreamer"):
        argv = ["train_rl_policy.py", "--algorithm", algorithm,
                "--output", str(self.output), *arguments]
        with patch("sys.argv", argv), patch.object(train_rl_policy.os, "cpu_count", return_value=8):
            return train_rl_policy.parse_arguments()

    def _args(self, **overrides):
        values = {
            "algorithm": "dreamer", "train_seeds": [1, 2],
            "baseline_seeds": None, "evaluation_seeds": None,
            "validation_seeds": None,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    def _configure(self, args):
        train_rl_policy._configure_seed_groups(
            argparse.ArgumentParser(), args,
            {"baseline_seeds": [0, 3], "test_seeds": [4, 5]},
        )

    def test_round_default_uses_workers_and_allows_at_least_two_rounds(self):
        _, args = self._parse("--workers", "8", "--episodes", "10")
        self.assertEqual(args.episodes_per_round, 5)
        _, args = self._parse("--workers", "8", "--episodes", "2")
        self.assertEqual(args.episodes_per_round, 1)
        self.assertFalse(self.output.exists())

    def test_explicit_round_size_is_preserved(self):
        parser, args = self._parse("--episodes", "7", "--episodes-per-round", "3")
        self.assertEqual(args.episodes_per_round, 3)
        self.assertIn("10 Updates pro Runde", " ".join(parser.format_help().split()))

    def test_single_episode_or_single_full_collection_is_rejected(self):
        for arguments in (("--episodes", "1"),
                          ("--episodes", "4", "--episodes-per-round", "4"),
                          ("--episodes", "4", "--episodes-per-round", "5")):
            with self.subTest(arguments=arguments), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self._parse(*arguments)
                self.assertEqual(error.exception.code, 2)

    def test_validation_seed_defaults_are_free_deterministic_and_separate(self):
        args = self._args()
        self._configure(args)
        self.assertEqual(args.validation_seeds, [6, 7, 8])
        self.assertEqual(args.baseline_seeds, [0, 3])
        self.assertEqual(args.evaluation_seeds, [4, 5])
        other = self._args()
        self._configure(other)
        self.assertEqual(other.validation_seeds, args.validation_seeds)

    def test_explicit_validation_seeds_are_preserved(self):
        args = self._args(validation_seeds=[20, 21])
        self._configure(args)
        self.assertEqual(args.validation_seeds, [20, 21])

    def test_validation_seeds_cannot_overlap_other_seed_groups(self):
        for collision in (1, 0, 4):
            with self.subTest(collision=collision), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    self._configure(self._args(validation_seeds=[collision, 99]))

    def test_dreamer_requires_multiple_distinct_validation_and_test_seeds(self):
        for overrides in ({"validation_seeds": [20]},
                          {"validation_seeds": [20, 20]},
                          {"evaluation_seeds": [4]},
                          {"evaluation_seeds": [4, 4]}):
            with self.subTest(overrides=overrides), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    self._configure(self._args(**overrides))

    def test_seed_ranges_and_test_separation_are_checked(self):
        for overrides in ({"validation_seeds": [20, 2**64]},
                          {"train_seeds": [1, -1]},
                          {"baseline_seeds": [False]},
                          {"evaluation_seeds": [1, 20]}):
            with self.subTest(overrides=overrides), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    self._configure(self._args(**overrides))

    def test_monte_carlo_arguments_and_single_test_seed_stay_supported(self):
        _, args = self._parse("--episodes", "2", "--workers", "8", algorithm="monte-carlo")
        self.assertEqual(args.episodes_per_update, 2)
        self.assertFalse(hasattr(args, "episodes_per_round"))
        self.assertFalse(hasattr(args, "validation_seeds"))
        args = self._args(algorithm="monte-carlo", evaluation_seeds=[4])
        self._configure(args)
        self.assertEqual(args.evaluation_seeds, [4])
        self.assertIsNone(args.validation_seeds)

    def test_dreamer_flags_are_not_accepted_for_monte_carlo(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self._parse("--validation-seeds", "20", "21", algorithm="monte-carlo")

    def _training_report(self, training_phase="finished", actor_updates=12):
        args = SimpleNamespace(
            workers=2, episodes=5, episodes_per_round=2,
            train_seeds=[1, 2], validation_seeds=[10, 11], evaluation_seeds=[20, 21],
            learning_rate=0.0003, batch_size=1, sequence_length=2,
            imagination_horizon=2, world_model_updates=3, imagination_updates=4,
            device="cuda", seed=7, output=self.output,
        )
        context = {"model_file": "factory.json", "environment": {}}
        environment = SimpleNamespace(
            observation_space="observation", action_space="action", close=Mock(),
            unwrapped=SimpleNamespace(encoder=SimpleNamespace(network_schema={})),
        )
        creators = Mock(side_effect=lambda *args, **kwargs: Mock(return_value=environment))
        model = SimpleNamespace(
            device="cuda", policy_kwargs={}, learn=Mock(), save=Mock(),
            episodes_collected=5, completed_episodes=5, truncated_episodes=0,
            num_timesteps=50, worker_pids=[123], world_model_updates_completed=9,
            imagination_updates_completed=actor_updates,
            imagination_update_attempts=12, imagination_updates_skipped=12 - actor_updates,
            last_train_metrics={"loss": 0.1},
            last_validation_metrics={"error": 0.2}, rounds_completed=3,
            round_history=[{"round": 1}], validation_episodes_collected=2,
            real_policy_evaluation={"initial": [], "final": [], "comparison": {}},
            training_phase=training_phase, phase_elapsed_seconds={},
        )
        model_class = Mock(return_value=model)
        model_module = ModuleType("SpineML.Control.RLPolicy.Dreamer.DreamerModel")
        model_module.DreamerModel = model_class
        setup_module = ModuleType("SpineML.Control.RLPolicy.Shared.TrainingSetup")
        setup_module.EnvironmentCreator = creators
        torch_module = ModuleType("torch")
        torch_module.__version__ = "test"
        torch_module.version = SimpleNamespace(cuda="test")
        torch_module.cuda = SimpleNamespace(get_device_name=lambda device: "test GPU")
        writes = {}
        with (
            patch.dict("sys.modules", {
                "torch": torch_module,
                model_module.__name__: model_module,
                setup_module.__name__: setup_module,
            }),
            patch.object(dreamer_training.importlib.metadata, "version", return_value="test"),
            patch.object(dreamer_training, "write_json", side_effect=lambda path, value: writes.update({path.name: value})),
            redirect_stdout(StringIO()),
        ):
            dreamer_training.train_dreamer(args, context, {"elapsed_seconds": 0.1}, 0.0)
        return model, environment, creators, writes

    def test_training_passes_round_configuration_and_reports_all_episode_budgets(self):
        model, environment, creators, writes = self._training_report()
        environment.close.assert_called_once_with()
        self.assertTrue(all(call.kwargs["use_supplied_seed"] for call in creators.call_args_list))
        arguments = model.learn.call_args.kwargs
        self.assertEqual(arguments["episodes_per_round"], 2)
        self.assertEqual(arguments["train_seeds"], [1, 2])
        self.assertEqual(arguments["validation_seeds"], [10, 11])
        self.assertEqual(arguments["evaluation_seeds"], [20, 21])
        manifest = writes["manifest.json"]
        self.assertEqual(manifest["dreamer_architecture_version"], DREAMER_ARCHITECTURE_VERSION)
        self.assertEqual(manifest["world_model"]["input_groups"], ["context", "entities"])
        self.assertFalse(manifest["world_model"]["predicts_candidates"])
        self.assertFalse(manifest["world_model"]["predicts_candidate_mask"])
        self.assertFalse(manifest["world_model"]["predicts_reward"])
        self.assertFalse(manifest["world_model"]["predicts_continuation"])
        self.assertEqual(manifest["world_model"]["reward_source"], "RLReward")
        self.assertEqual(manifest["world_model"]["predicted_time_totals"],
                         ["total_transport_time", "tool_change_time"])
        self.assertEqual(manifest["world_model"]["imagination_candidate_source"], "SpineActionGenerator")
        self.assertEqual(manifest["episode_budget"]["total_without_baseline"], 11)
        self.assertTrue(manifest["hyperparameters"]["updates_are_per_round"])
        report = writes["training_report.json"]
        self.assertEqual(report["world_model"], manifest["world_model"])
        self.assertEqual(report["status"], "finished")
        self.assertEqual(report["round_history"], model.round_history)
        self.assertEqual(report["real_policy_evaluation"], model.real_policy_evaluation)
        self.assertEqual(report["validation_episodes_collected"], 2)

    def test_callback_cancellation_is_not_reported_as_finished(self):
        model, _, _, writes = self._training_report(training_phase="cancelled")
        report = writes["training_report.json"]
        self.assertEqual(report["status"], "cancelled")
        self.assertEqual(report["training_phase"], "cancelled")
        model.save.assert_called_once_with(self.output / "model.zip")

    def test_no_actor_updates_are_explicitly_reported_instead_of_trained_success(self):
        _, _, _, writes = self._training_report(actor_updates=0)
        report = writes["training_report.json"]
        self.assertEqual(report["status"], "finished_with_no_actor_updates")
        self.assertEqual(report["actor_training_status"], "no_actor_updates")
        self.assertIn("Kein Actor-/Critic-Gewichtsupdate", report["actor_training_warning"])
        self.assertEqual(report["imagination_updates"], 0)
        self.assertEqual(report["imagination_update_attempts"], 12)
        self.assertEqual(report["imagination_updates_skipped"], 12)


if __name__ == "__main__":
    unittest.main()
