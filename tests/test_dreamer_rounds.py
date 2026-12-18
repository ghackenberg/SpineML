"""Repeated Dreamer collection and validation checks with no real GPU or simulator."""

from __future__ import annotations

from copy import deepcopy
import importlib
import importlib.util
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import Mock, patch


_DREAMER_PACKAGE = "SpineML.Control.RLPolicy.Dreamer"
_SEEDS = {"train_seeds": (1, 2, 3), "validation_seeds": (11, 12), "evaluation_seeds": (21, 22)}


def _episode(seed, version, actor_revision, steps=6):
    cost = 4.0 / (actor_revision + 1)
    return {
        "observations": [{"seed": seed, "step": step} for step in range(steps + 1)],
        "actions": [0] * steps,
        "rewards": [0.0] * (steps - 1) + [1.0 / (1.0 + cost)],
        "terminals": [False] * (steps - 1) + [True],
        "truncations": [False] * steps,
        "terminated": True,
        "truncated": False,
        "seed": seed,
        "policy_version": version,
        "worker_id": 0,
        "worker_pid": 123,
        "elapsed_seconds": 0.1,
        "info": {"global_cost": cost, "metrics": {"makespan": cost}, "decision_count": steps},
    }


class _Policy:
    def __init__(self):
        self.actor_revision = 0
        self.world_revision = 0
        self.validation_inputs = []
        self.worsening_predictions = False

    def inference_kwargs(self):
        return {}

    def inference_state_dict(self):
        return {"actor_revision": self.actor_revision, "world_revision": self.world_revision}

    def validate_sequences(self, windows):
        self.validation_inputs.append(deepcopy(windows))
        error = self.world_revision + 1.0 if self.worsening_predictions else 1.0 / (self.world_revision + 1)
        return {
            "one_step_observation_mse": error,
            "open_loop_reward_mae": error,
            "one_step_mask_precision": 1.0 - error / 10.0,
        }


class _Runner:
    """Results arrive in reverse ticket order to expose ordering dependencies."""

    def __init__(self, instances):
        self.instances = instances
        self.instances.append(self)
        self.closed = False
        self.episodes = []
        self.index = 0

    def start(self, parameters, version=0, *, total_episodes, episode_seeds, deterministic=False,
              episode_directory=None):
        self.parameters = deepcopy(parameters)
        self.version = version
        self.seeds = tuple(episode_seeds)
        self.deterministic = deterministic
        if total_episodes != len(self.seeds):
            raise AssertionError("Requested episode budget and explicit seeds disagree.")
        for ticket_index, seed in reversed(list(enumerate(self.seeds))):
            episode = _episode(seed, version, parameters["actor_revision"])
            episode["collection_ticket"] = total_episodes - ticket_index
            self.episodes.append(episode)

    @property
    def finished(self):
        return self.index == len(self.episodes)

    def get_completed(self):
        episode = self.episodes[self.index]
        self.index += 1
        return episode

    def close(self):
        self.closed = True


class DreamerRoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        required = ("torch", "torchrl", "tensordict", "stable_baselines3", "gymnasium")
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        if missing:
            raise unittest.SkipTest("Optional Dreamer dependencies missing: " + ", ".join(missing))
        cls.model_module = importlib.import_module(f"{_DREAMER_PACKAGE}.DreamerModel")
        cls.model_class = cls.model_module.DreamerModel
        cls.file_store_class = importlib.import_module(f"{_DREAMER_PACKAGE}.EpisodeFileDataset").EpisodeFileDataset

    def _model_without_networks(self):
        model = object.__new__(self.model_class)
        model.environment_creators = (Mock(), Mock())
        model.observation_space = object()
        model.action_space = object()
        model.policy = _Policy()
        model.seed = 13
        model.policy_version = 0
        model.num_timesteps = 0
        model.collected_transitions = 0
        model.episodes_collected = 0
        model.completed_episodes = 0
        model.truncated_episodes = 0
        model.validation_episodes_collected = 0
        model.evaluation_episodes_collected = 0
        model.rounds_completed = 0
        model.round_history = []
        model.real_policy_evaluation = {}
        model._episode_num = 0
        model.worker_pids = []
        model.phase_elapsed_seconds = {}
        model.training_phase = "not_started"
        model.last_validation_metrics = {}
        model.batch_size = 1
        model.sequence_length = 2
        model.imagination_horizon = 3
        model._update_info_buffer = Mock()
        callback = Mock()
        callback.on_step.return_value = True
        model._prepare_training = Mock(return_value=callback)
        return model, callback

    def _learn_with_fake_workers(self, model, directory, *, callback=None, updates=None):
        instances = []
        learning_events = []

        def update(phase, count, phase_callback):
            self.assertTrue(all(runner.closed for runner in instances), "Workers must close before learning.")
            learning_events.append((phase, count, len(model.replay_buffer)))
            if phase == "world_model":
                model.policy.world_revision += 1
            else:
                model.policy.actor_revision += 1
            if updates is not None:
                updates(phase)

        model._learn_offline_updates = Mock(side_effect=update)
        with (
            patch.object(self.model_module, "DreamerEpisodeRunner", side_effect=lambda *args: _Runner(instances)),
            patch.object(self.model_module, "EpisodeFileDataset", wraps=self.file_store_class) as dataset,
        ):
            result = model.learn(
                5, callback=callback, data_directory=directory, episodes_per_round=2,
                world_model_updates=2, imagination_updates=3, **_SEEDS,
            )
        return result, instances, learning_events, dataset

    def test_rounds_reuse_weights_and_append_data_with_new_actor_snapshots(self):
        model, callback = self._model_without_networks()
        original_policy = model.policy
        with tempfile.TemporaryDirectory(prefix="dreamer-rounds-") as temporary:
            directory = Path(temporary) / "world_model_data"
            result, instances, events, dataset = self._learn_with_fake_workers(model, directory)
            dataset.assert_called_once_with(directory)
            self.assertEqual(len(model.replay_buffer), 5)
            learning_seeds = []
            for path in directory.glob("episode_*.pkl"):
                with path.open("rb") as stream:
                    learning_seeds.append(pickle.load(stream)["seed"])
            self.assertEqual(len(learning_seeds), 5)
            self.assertTrue(set(learning_seeds).issubset(_SEEDS["train_seeds"]))
            self.assertEqual(len(list(directory.glob("validation_*.pkl"))), 2)

        self.assertIs(result, model)
        self.assertIs(model.policy, original_policy)
        training_runners = [runner for runner in instances if not runner.deterministic]
        self.assertEqual([runner.seeds for runner in training_runners], [(1, 2), (3, 1), (2,)])
        self.assertEqual([runner.version for runner in training_runners], [0, 1, 2])
        self.assertEqual([runner.parameters["actor_revision"] for runner in training_runners], [0, 1, 2])
        self.assertEqual(model.policy.actor_revision, 3)
        self.assertEqual(model.policy.world_revision, 3)
        self.assertEqual(model.episodes_collected, 5)
        self.assertEqual(model.rounds_completed, 3)
        self.assertEqual(model.policy_version, 3)
        self.assertEqual(events, [
            ("world_model", 2, 2), ("imagination", 3, 2),
            ("world_model", 2, 4), ("imagination", 3, 4),
            ("world_model", 2, 5), ("imagination", 3, 5),
        ])
        self.assertTrue(all(runner.closed for runner in instances))
        callback.on_training_end.assert_called_once_with()

    def test_validation_uses_the_same_multiple_held_out_episodes_before_and_after(self):
        model, _ = self._model_without_networks()
        with tempfile.TemporaryDirectory(prefix="dreamer-validation-rounds-") as directory:
            self._learn_with_fake_workers(model, directory)
        inputs = model.policy.validation_inputs
        self.assertEqual(len(inputs), 4)
        for windows in inputs:
            self.assertEqual(windows, inputs[0])
            self.assertEqual({window["observations"][0]["seed"] for window in windows}, {11, 12})
            for seed in (11, 12):
                starts = {window["train_start"] for window in windows if window["observations"][0]["seed"] == seed}
                self.assertIn(0, starts)
                self.assertIn(3, starts)
                self.assertGreaterEqual(len(starts), 3)
            for window in windows:
                self.assertLessEqual(len(window["actions"]) - window["train_start"], 3)
        history = model.round_history
        self.assertEqual(len(history), 3)
        for index, record in enumerate(history):
            self.assertEqual(record["round"], index + 1)
            self.assertLess(record["validation_delta"]["one_step_observation_mse"], 0)
            self.assertGreater(record["validation_delta"]["one_step_mask_precision"], 0)
            if index:
                self.assertEqual(record["validation_before"], history[index - 1]["validation_after"])

    def test_worsening_world_model_errors_are_reported_as_worsening(self):
        model, _ = self._model_without_networks()
        model.policy.worsening_predictions = True
        with tempfile.TemporaryDirectory(prefix="dreamer-worse-model-") as directory:
            self._learn_with_fake_workers(model, directory)
        for record in model.round_history:
            self.assertGreater(record["validation_delta"]["one_step_observation_mse"], 0)
            self.assertGreater(record["validation_after"]["one_step_observation_mse"], record["validation_before"]["one_step_observation_mse"])

    def test_reward_mae_appearing_after_first_valid_state_has_no_fake_delta(self):
        model, _ = self._model_without_networks()

        def validate(windows):
            result = {
                "one_step_observation_mse": 1.0 / (model.policy.world_revision + 1),
                "one_step_reward_evaluation_coverage": float(model.policy.world_revision > 0),
            }
            if model.policy.world_revision > 0:
                result["one_step_reward_mae"] = .2 / model.policy.world_revision
            return result

        model.policy.validate_sequences = Mock(side_effect=validate)
        with tempfile.TemporaryDirectory(prefix="dreamer-new-validation-coverage-") as directory:
            self._learn_with_fake_workers(model, directory)
        first = model.round_history[0]
        self.assertNotIn("one_step_reward_mae", first["validation_before"])
        self.assertIn("one_step_reward_mae", first["validation_after"])
        self.assertNotIn("one_step_reward_mae", first["validation_delta"])
        self.assertEqual(first["validation_delta"]["one_step_reward_evaluation_coverage"], 1)
        self.assertIn("one_step_reward_mae", model.round_history[1]["validation_delta"])

    def test_final_real_evaluation_reuses_initial_test_seeds_without_learning(self):
        model, _ = self._model_without_networks()
        with tempfile.TemporaryDirectory(prefix="dreamer-real-evaluation-") as directory:
            _, instances, _, _ = self._learn_with_fake_workers(model, directory)
        evaluation_runners = [runner for runner in instances if runner.seeds == _SEEDS["evaluation_seeds"]]
        self.assertEqual(len(evaluation_runners), 2)
        self.assertTrue(all(runner.deterministic for runner in evaluation_runners))
        self.assertEqual([runner.parameters["actor_revision"] for runner in evaluation_runners], [0, 3])
        self.assertEqual({run["seed"] for run in model.real_policy_evaluation["initial"]}, {21, 22})
        self.assertEqual({run["seed"] for run in model.real_policy_evaluation["final"]}, {21, 22})
        self.assertIn("comparison", model.real_policy_evaluation)
        self.assertEqual(model.episodes_collected, 5)

    def test_seed_groups_and_round_budget_are_validated_before_preparation(self):
        invalid = [
            {"validation_seeds": (11,)},
            {"validation_seeds": (11, 11)},
            {"evaluation_seeds": (21,)},
            {"evaluation_seeds": (21, 21)},
            {"train_seeds": ()},
            {"validation_seeds": (1, 12)},
            {"evaluation_seeds": (3, 22)},
            {"evaluation_seeds": (11, 22)},
            {"validation_seeds": (True, 12)},
            {"evaluation_seeds": (-1, 22)},
            {"evaluation_seeds": (2**64, 22)},
            {"episodes_per_round": 0},
            {"episodes_per_round": 5},
        ]
        for override in invalid:
            with self.subTest(override=override), tempfile.TemporaryDirectory(prefix="dreamer-invalid-seeds-") as directory:
                model, _ = self._model_without_networks()
                options = {**_SEEDS, "episodes_per_round": 2, **override}
                with patch.object(self.model_module, "DreamerEpisodeRunner") as runner:
                    with self.assertRaises((ValueError, TypeError)):
                        model.learn(5, data_directory=directory, **options)
                model._prepare_training.assert_not_called()
                runner.assert_not_called()

    def test_automatic_round_size_keeps_at_least_two_rounds_for_a_small_budget(self):
        model, _ = self._model_without_networks()
        model.environment_creators = (Mock(), Mock(), Mock(), Mock())
        model._learn_offline_updates = Mock()
        instances = []
        with tempfile.TemporaryDirectory(prefix="dreamer-auto-round-size-") as directory:
            with patch.object(self.model_module, "DreamerEpisodeRunner", side_effect=lambda *args: _Runner(instances)):
                model.learn(2, data_directory=directory, **_SEEDS)
        learning_runners = [runner for runner in instances if not runner.deterministic]
        self.assertEqual([runner.seeds for runner in learning_runners], [(1,), (2,)])
        self.assertEqual(model.rounds_completed, 2)
        self.assertEqual(model.episodes_collected, 2)

    def test_cancelled_collection_closes_workers_and_does_not_train(self):
        model, callback = self._model_without_networks()
        callback.on_step.return_value = False
        with tempfile.TemporaryDirectory(prefix="dreamer-cancelled-round-") as directory:
            result, instances, events, _ = self._learn_with_fake_workers(model, directory)
        self.assertIs(result, model)
        self.assertEqual(model.training_phase, "cancelled")
        self.assertEqual(model.episodes_collected, 1)
        self.assertEqual(model.rounds_completed, 0)
        self.assertEqual(events, [])
        self.assertTrue(all(runner.closed for runner in instances))
        callback.on_training_end.assert_called_once_with()

    def test_learning_failure_still_ends_callback_and_has_no_live_workers(self):
        model, callback = self._model_without_networks()
        instances = []
        model._learn_offline_updates = Mock(side_effect=RuntimeError("learning failed"))
        with tempfile.TemporaryDirectory(prefix="dreamer-failed-learning-") as directory:
            with patch.object(self.model_module, "DreamerEpisodeRunner", side_effect=lambda *args: _Runner(instances)):
                with self.assertRaisesRegex(RuntimeError, "learning failed"):
                    model.learn(5, data_directory=directory, episodes_per_round=2, **_SEEDS)
        self.assertTrue(all(runner.closed for runner in instances))
        callback.on_training_end.assert_called_once_with()

    def test_policy_comparison_does_not_reward_incomplete_low_cost_runs(self):
        initial = [{"seed": 21, "reward": 0.5, "global_cost": 1.0, "terminated": True}]
        final = [{"seed": 21, "reward": -1.0, "global_cost": 0.01, "terminated": False}]
        comparison = self.model_class._compare_policy_runs(initial, final)
        self.assertEqual(comparison["initial_completed_runs"], 1)
        self.assertEqual(comparison["final_completed_runs"], 0)
        self.assertIsNone(comparison["per_seed"][0]["cost_delta"])
        self.assertIsNone(comparison["final_mean_cost"])
        self.assertIsNone(comparison["mean_cost_delta"])
        self.assertLess(comparison["mean_reward_delta"], 0)

    def test_policy_comparison_requires_matching_test_seeds(self):
        initial = [{"seed": 21, "reward": 0.5, "global_cost": 1.0, "terminated": True}]
        final = [{"seed": 22, "reward": 0.6, "global_cost": 0.8, "terminated": True}]
        with self.assertRaisesRegex(ValueError, "Test-Seeds"):
            self.model_class._compare_policy_runs(initial, final)


if __name__ == "__main__":
    unittest.main()
