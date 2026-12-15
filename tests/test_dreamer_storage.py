"""Dreamer storage checks without starting CUDA networks or Salabim workers."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import Mock, patch


_DREAMER_PACKAGE = "SpineML.Control.RLPolicy.Dreamer"


def _episode(label: str, seed: int) -> dict:
    return {
        "observations": [{"episode": label, "step": step} for step in range(3)],
        "actions": [0, 1],
        "rewards": [0.0, 0.8],
        "terminals": [False, True],
        "truncations": [False, False],
        "collection_ticket": 1,
        "info": {},
        "truncated": False,
        "policy_version": 0,
        "worker_id": 0,
        "worker_pid": 123,
        "elapsed_seconds": 0.1,
        "seed": seed,
    }


class _CompletedEpisodeRunner:
    def __init__(self, episodes):
        self.episodes = list(episodes)
        self.index = 0
        self.closed = False
        self.start = Mock(side_effect=self._start)

    def _start(self, parameters, version=0, *, total_episodes, episode_seeds, deterministic=False,
               episode_directory=None):
        for episode in self.episodes:
            episode["collection_ticket"] = total_episodes - tuple(episode_seeds).index(episode["seed"])

    @property
    def finished(self):
        return self.index == len(self.episodes)

    def get_completed(self):
        episode = self.episodes[self.index]
        self.index += 1
        return episode

    def close(self):
        self.closed = True


class DreamerStorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        required = ("torch", "torchrl", "tensordict", "stable_baselines3", "gymnasium")
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        if missing:
            raise unittest.SkipTest("Optional Dreamer dependencies missing: " + ", ".join(missing))
        cls.model_module = importlib.import_module(f"{_DREAMER_PACKAGE}.DreamerModel")
        cls.model_class = cls.model_module.DreamerModel
        cls.file_store_class = importlib.import_module(
            f"{_DREAMER_PACKAGE}.EpisodeFileDataset"
        ).EpisodeFileDataset
        cls.memory_store_class = importlib.import_module(
            f"{_DREAMER_PACKAGE}.EpisodeReplayBuffer"
        ).EpisodeReplayBuffer

    def _model_without_networks(self):
        model = object.__new__(self.model_class)
        model.environment_creators = (Mock(),)
        model.observation_space = object()
        model.action_space = object()
        model.policy = Mock()
        model.policy.inference_kwargs.return_value = {}
        model.seed = 13
        model.policy_version = 0
        model.num_timesteps = 0
        model.collected_transitions = 0
        model.episodes_collected = 0
        model.completed_episodes = 0
        model.truncated_episodes = 0
        model._episode_num = 0
        model.worker_pids = []
        model.phase_elapsed_seconds = {}
        model.training_phase = "not_started"
        model.validation_episodes_collected = 0
        model.evaluation_episodes_collected = 0
        model._update_info_buffer = Mock()
        temporary = tempfile.TemporaryDirectory(prefix="dreamer-worker-files-")
        self.addCleanup(temporary.cleanup)
        model.replay_buffer = self.file_store_class(temporary.name)
        return model

    @staticmethod
    def _seeds():
        return {"train_seeds": (1, 2), "validation_seeds": (11, 12), "evaluation_seeds": (21, 22)}

    def test_data_directory_is_a_required_keyword_argument(self):
        parameter = inspect.signature(self.model_class.learn).parameters["data_directory"]
        self.assertEqual(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(parameter.default, inspect.Parameter.empty)

        model = self._model_without_networks()
        model._prepare_training = Mock()
        with self.assertRaisesRegex(TypeError, "data_directory"):
            model.learn(2, **self._seeds())
        model._prepare_training.assert_not_called()

    def test_none_directory_is_rejected_before_training_preparation(self):
        model = self._model_without_networks()
        model._prepare_training = Mock()
        with patch.object(self.model_module, "DreamerEpisodeRunner") as runner:
            with self.assertRaisesRegex(ValueError, "data_directory"):
                model.learn(2, data_directory=None, **self._seeds())
        model._prepare_training.assert_not_called()
        runner.assert_not_called()

    def test_learning_round_appends_to_the_existing_file_dataset(self):
        episodes = [_episode("learning-b", 2), _episode("learning-a", 1)]
        runner = _CompletedEpisodeRunner(episodes)
        model = self._model_without_networks()
        callback = Mock()
        callback.on_step.return_value = True

        with tempfile.TemporaryDirectory(prefix="dreamer-disk-only-") as temporary:
            directory = Path(temporary) / "episodes"
            model.replay_buffer = self.file_store_class(directory)
            earlier_episode = _episode("earlier-round", 1)
            model.replay_buffer.add(earlier_episode)
            original_dataset = model.replay_buffer
            with patch.object(self.model_module, "DreamerEpisodeRunner", return_value=runner):
                model._collect_episodes((1, 2), callback, None)

            self.assertIs(model.replay_buffer, original_dataset)
            self.assertIsInstance(model.replay_buffer, self.file_store_class)
            self.assertEqual(len(model.replay_buffer), 3)
            self.assertEqual(model.replay_buffer.transition_count, 6)
            self.assertEqual(model.episodes_collected, 2)
            for entry in model.replay_buffer.episodes:
                self.assertEqual(set(entry), {"path", "steps"})
            saved_learning = []
            for path in sorted(directory.glob("episode_*.pkl")):
                with path.open("rb") as stream:
                    saved_learning.append(pickle.load(stream))
            self.assertEqual(saved_learning, [earlier_episode, *episodes])
            self.assertEqual(list(directory.glob("validation_*.pkl")), [])

        self.assertTrue(runner.closed)
        self.assertIsNone(model._episode_runner)
        callback.on_rollout_start.assert_called_once_with()
        callback.on_rollout_end.assert_called_once_with()

    def test_validation_episodes_are_separate_from_learning_files(self):
        episodes = [_episode("validation-b", 12), _episode("validation-a", 11)]
        model = self._model_without_networks()
        runner = _CompletedEpisodeRunner(episodes)
        with tempfile.TemporaryDirectory(prefix="dreamer-held-out-") as temporary:
            directory = Path(temporary) / "episodes"
            model.replay_buffer = self.file_store_class(directory)
            with patch.object(self.model_module, "DreamerEpisodeRunner", return_value=runner):
                validation = model._collect_validation_episodes((11, 12), None)
            self.assertIsInstance(validation, self.memory_store_class)
            self.assertEqual(len(validation), 2)
            self.assertEqual({episode["seed"] for episode in validation.episodes}, {11, 12})
            self.assertEqual(len(model.replay_buffer), 0)
            self.assertEqual(model.episodes_collected, 0)
            self.assertEqual(list(directory.glob("episode_*.pkl")), [])
            saved_validation = []
            for path in directory.glob("validation_*.pkl"):
                with path.open("rb") as stream:
                    saved_validation.append(pickle.load(stream))
            self.assertEqual({item["seed"] for item in saved_validation}, {11, 12})
        self.assertTrue(runner.closed)

    def test_existing_episode_directory_fails_before_runner_creation(self):
        model = self._model_without_networks()
        model._prepare_training = Mock(return_value=Mock())
        with tempfile.TemporaryDirectory(prefix="dreamer-nonempty-") as temporary:
            directory = Path(temporary)
            (directory / "keep-existing-file").touch()
            with patch.object(self.model_module, "DreamerEpisodeRunner") as runner:
                with self.assertRaisesRegex(ValueError, "neu oder leer"):
                    model.learn(2, data_directory=directory, **self._seeds())
            runner.assert_not_called()
            self.assertTrue((directory / "keep-existing-file").exists())

    def test_runner_is_closed_when_collection_fails(self):
        model = self._model_without_networks()
        runner = _CompletedEpisodeRunner([_episode("unused", 2)])
        runner.get_completed = Mock(side_effect=RuntimeError("worker failed"))
        with tempfile.TemporaryDirectory(prefix="dreamer-failed-worker-") as directory:
            with patch.object(self.model_module, "DreamerEpisodeRunner", return_value=runner):
                with self.assertRaisesRegex(RuntimeError, "worker failed"):
                    model._run_episodes((1, 2), "collection", Mock(), None)
        self.assertTrue(runner.closed)
        self.assertIsNone(model._episode_runner)

    def test_receiver_cancellation_closes_the_runner(self):
        model = self._model_without_networks()
        runner = _CompletedEpisodeRunner([_episode("first", 1), _episode("unused", 2)])
        receive = Mock(return_value=False)
        with patch.object(self.model_module, "DreamerEpisodeRunner", return_value=runner):
            model._run_episodes((1, 2), "collection", receive, None)
        receive.assert_called_once()
        self.assertEqual(model.training_phase, "cancelled")
        self.assertEqual(runner.index, 1)
        self.assertTrue(runner.closed)
        self.assertIsNone(model._episode_runner)

    def test_incomplete_worker_budget_is_an_error_and_closes_the_runner(self):
        model = self._model_without_networks()
        runner = _CompletedEpisodeRunner([_episode("first", 1)])
        with patch.object(self.model_module, "DreamerEpisodeRunner", return_value=runner):
            with self.assertRaisesRegex(RuntimeError, "Episodenbudget"):
                model._run_episodes((1, 2), "collection", Mock(), None)
        self.assertTrue(runner.closed)
        self.assertIsNone(model._episode_runner)

    def test_duplicate_worker_ticket_is_an_error_and_closes_the_runner(self):
        model = self._model_without_networks()
        runner = _CompletedEpisodeRunner([_episode("first", 1), _episode("second", 2)])

        def duplicate_ticket(*args, **kwargs):
            runner._start(*args, **kwargs)
            runner.episodes[1]["collection_ticket"] = runner.episodes[0]["collection_ticket"]

        runner.start.side_effect = duplicate_ticket
        with patch.object(self.model_module, "DreamerEpisodeRunner", return_value=runner):
            with self.assertRaisesRegex(ValueError, "Episodennummer"):
                model._run_episodes((1, 2), "collection", Mock(), None)
        self.assertTrue(runner.closed)

    def test_wrong_seed_from_worker_is_rejected(self):
        model = self._model_without_networks()
        runner = _CompletedEpisodeRunner([_episode("first", 1)])

        def wrong_seed(*args, **kwargs):
            runner._start(*args, **kwargs)
            runner.episodes[0]["seed"] = 999

        runner.start.side_effect = wrong_seed
        with patch.object(self.model_module, "DreamerEpisodeRunner", return_value=runner):
            with self.assertRaisesRegex(ValueError, "Simulations-Seed"):
                model._run_episodes((1,), "collection", Mock(), None)
        self.assertTrue(runner.closed)


if __name__ == "__main__":
    unittest.main()
