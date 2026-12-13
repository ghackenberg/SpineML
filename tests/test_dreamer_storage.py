"""Dreamer storage checks without starting CUDA networks or Salabim workers."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


_DREAMER_PACKAGE = "SpineML.Control.RLPolicy.Dreamer"


def _episode(label: str, ticket: int) -> dict:
    return {
        "observations": [{"episode": label, "step": step} for step in range(3)],
        "actions": [0, 1],
        "rewards": [0.0, 0.8],
        "terminals": [False, True],
        "truncations": [False, False],
        "collection_ticket": ticket,
        "info": {},
        "truncated": False,
        "policy_version": 0,
        "worker_id": 0,
        "worker_pid": 123,
        "elapsed_seconds": 0.1,
        "seed": 42,
    }


class _CompletedEpisodeRunner:
    def __init__(self, episodes):
        self.episodes = list(episodes)
        self.index = 0
        self.closed = False
        self.start = Mock()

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
        model._update_info_buffer = Mock()
        return model

    def test_data_directory_is_a_required_keyword_argument(self):
        parameter = inspect.signature(self.model_class.learn).parameters["data_directory"]
        self.assertEqual(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(parameter.default, inspect.Parameter.empty)

        model = self._model_without_networks()
        model._prepare_training = Mock()
        with self.assertRaisesRegex(TypeError, "data_directory"):
            model.learn(2)
        model._prepare_training.assert_not_called()

    def test_none_directory_is_rejected_before_training_preparation(self):
        model = self._model_without_networks()
        model._prepare_training = Mock()
        with patch.object(self.model_module, "DreamerEpisodeRunner") as runner:
            with self.assertRaisesRegex(ValueError, "data_directory"):
                model.learn(2, data_directory=None)
        model._prepare_training.assert_not_called()
        runner.assert_not_called()

    def test_collection_writes_learning_episodes_and_keeps_only_validation_in_ram(self):
        # The validation ticket arrives second, not first or last.
        episodes = [_episode("learning-a", 2), _episode("validation", 3), _episode("learning-b", 1)]
        runner = _CompletedEpisodeRunner(episodes)
        model = self._model_without_networks()
        callback = Mock()
        callback.on_step.return_value = True

        with tempfile.TemporaryDirectory(prefix="dreamer-disk-only-") as temporary:
            directory = Path(temporary) / "episodes"
            with (
                patch.object(self.model_module, "DreamerEpisodeRunner", return_value=runner),
                patch.object(
                    self.model_module, "EpisodeReplayBuffer", wraps=self.memory_store_class,
                ) as memory_store,
            ):
                validation = model._collect_episodes(3, callback, None, directory)

            memory_store.assert_called_once_with(1, sys.maxsize)
            self.assertIsInstance(validation, self.memory_store_class)
            self.assertEqual(list(validation.episodes), [episodes[1]])
            self.assertIsInstance(model.replay_buffer, self.file_store_class)
            self.assertEqual(len(model.replay_buffer), 2)
            self.assertEqual(model.replay_buffer.transition_count, 4)
            self.assertEqual(model.episodes_collected, 3)
            for entry in model.replay_buffer.episodes:
                self.assertEqual(set(entry), {"path", "steps"})
            saved_learning = []
            for path in sorted(directory.glob("episode_*.pkl")):
                with path.open("rb") as stream:
                    saved_learning.append(pickle.load(stream))
            self.assertEqual(saved_learning, [episodes[0], episodes[2]])
            with (directory / "validation_episode.pkl").open("rb") as stream:
                self.assertEqual(pickle.load(stream), episodes[1])

        self.assertTrue(runner.closed)
        self.assertIsNone(model._episode_runner)
        callback.on_rollout_start.assert_called_once_with()
        callback.on_rollout_end.assert_called_once_with()

    def test_existing_episode_directory_fails_before_runner_creation(self):
        model = self._model_without_networks()
        with tempfile.TemporaryDirectory(prefix="dreamer-nonempty-") as temporary:
            directory = Path(temporary)
            (directory / "keep-existing-file").touch()
            with patch.object(self.model_module, "DreamerEpisodeRunner") as runner:
                with self.assertRaisesRegex(ValueError, "neu oder leer"):
                    model._collect_episodes(2, Mock(), None, directory)
            runner.assert_not_called()
            self.assertTrue((directory / "keep-existing-file").exists())

    def test_runner_is_closed_when_collection_fails(self):
        model = self._model_without_networks()
        runner = _CompletedEpisodeRunner([_episode("unused", 2)])
        runner.get_completed = Mock(side_effect=RuntimeError("worker failed"))
        with tempfile.TemporaryDirectory(prefix="dreamer-failed-worker-") as directory:
            with patch.object(self.model_module, "DreamerEpisodeRunner", return_value=runner):
                with self.assertRaisesRegex(RuntimeError, "worker failed"):
                    model._collect_episodes(2, Mock(), None, directory)
        self.assertTrue(runner.closed)
        self.assertIsNone(model._episode_runner)

    def test_learn_passes_the_required_directory_to_collection(self):
        model = self._model_without_networks()
        callback = Mock()
        validation = object()
        model._prepare_training = Mock(return_value=callback)
        model._collect_episodes = Mock(return_value=validation)
        model._learn_offline_updates = Mock()
        model._validate_world_model = Mock()
        model._report_phase = Mock()
        with tempfile.TemporaryDirectory(prefix="dreamer-required-directory-") as temporary:
            directory = Path(temporary)
            result = model.learn(2, data_directory=directory)
            model._collect_episodes.assert_called_once_with(2, callback, None, directory)
        self.assertIs(result, model)
        model._validate_world_model.assert_called_once_with(validation, None)
        self.assertEqual(model._learn_offline_updates.call_count, 2)
        callback.on_training_end.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
