"""Dreamer-Wiederaufnahme: echte ZIP-/Episodendateien, kleine CPU-Netze, keine Simulation."""

from __future__ import annotations

from copy import deepcopy
import importlib
from pathlib import Path
import pickle
import random
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.save_util import load_from_zip_file

from SpineML.Control.RLPolicy.Dreamer.EpisodeFileDataset import EpisodeFileDataset
from SpineML.Control.RLPolicy.Dreamer.EpisodeStorage import DiskEpisode, EpisodeWriter, open_episode
from SpineML.Control.RLPolicy.Shared.TrainingCheckpoint import atomic_write


def _episode(seed=1, version=0, steps=4):
    return {
        "observations": [{"seed": seed, "step": index} for index in range(steps + 1)],
        "actions": [0] * steps, "rewards": [0.0] * (steps - 1) + [0.8],
        "terminals": [False] * (steps - 1) + [True], "truncations": [False] * steps,
        "terminated": True, "truncated": False, "seed": seed, "policy_version": version,
        "worker_id": 0, "worker_pid": 123, "elapsed_seconds": 0.1,
        "collection_ticket": 1,
        "info": {"global_cost": 0.25, "metrics": {}, "decision_count": steps},
    }


class _TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.world = torch.nn.Parameter(torch.zeros(1))
        self.actor = torch.nn.Parameter(torch.zeros(1))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=0.01)

    def inference_kwargs(self):
        return {}

    def inference_state_dict(self):
        return {"actor": self.actor.detach().clone()}

    def set_training_mode(self, mode):
        self.train(mode)

    def _update(self, windows, parameter):
        target = (torch.rand(()) + np.random.random() + random.random()
                  + sum(window["observations"][0]["seed"] for window in windows) / 100.0)
        loss = (parameter - target).square().mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return {"loss": loss.item()}

    def train_world_model(self, windows):
        return self._update(windows, self.world)

    def train_imagination(self, windows):
        return self._update(windows, self.actor)

    def validate_sequences(self, windows):
        return {"one_step_observation_mse": float(1.0 / (1.0 + self.world.detach().abs().item()))}


class _Runner:
    instances = []

    def __init__(self, *args):
        self.instances.append(self)
        self.pending = []
        self.closed = False

    def start(self, parameters, version=0, *, total_episodes, episode_seeds, deterministic=False,
              episode_directory=None):
        self.seeds = tuple(episode_seeds)
        self.deterministic = deterministic
        for index, seed in reversed(list(enumerate(episode_seeds))):
            episode = _episode(seed, version)
            episode["collection_ticket"] = total_episodes - index
            self.pending.append(episode)

    @property
    def finished(self):
        return not self.pending

    def get_completed(self):
        return self.pending.pop(0)

    def close(self):
        self.closed = True


class _StreamingRunner(_Runner):
    def start(self, *args, episode_directory, **kwargs):
        self.directory = episode_directory
        super().start(*args, **kwargs)

    def get_completed(self):
        episode = super().get_completed()
        writer = EpisodeWriter(self.directory)
        try:
            writer.start(episode["observations"][0])
            for index, action in enumerate(episode["actions"]):
                writer.append(action, episode["rewards"][index], episode["terminals"][index],
                              episode["truncations"][index], episode["observations"][index + 1])
            fields = {"observations", "actions", "rewards", "terminals", "truncations"}
            return open_episode(writer.finish({key: value for key, value in episode.items() if key not in fields}))
        finally:
            writer.close()


class DreamerFileCheckpointTests(unittest.TestCase):
    def test_only_committed_files_are_restored_and_orphans_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = EpisodeFileDataset(temporary)
            dataset.add(_episode(1))
            state = dataset.state_dict()
            dataset.add(_episode(2))
            orphan = Path(temporary) / "episode_000002.pkl"
            orphan_bytes = orphan.read_bytes()
            restored = EpisodeFileDataset.from_state(temporary, state)
            self.assertEqual(len(restored), 1)
            restored.add(_episode(3))
            self.assertEqual(restored.episodes[-1]["path"].name, "episode_000003.pkl")
            self.assertEqual(orphan.read_bytes(), orphan_bytes)
            self.assertEqual(restored.transition_count, 8)

    def test_sampling_toggle_and_rng_position_can_be_restored(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = EpisodeFileDataset(temporary)
            dataset.add(_episode(1, steps=8))
            dataset.add(_episode(2, steps=9))
            rng = np.random.default_rng(23)
            dataset.sample_sequences(2, 2, rng)
            state = dataset.state_dict()
            position = deepcopy(rng.bit_generator.state)
            expected = dataset.sample_sequences(3, 2, rng)
            restored = EpisodeFileDataset.from_state(temporary, state)
            other_rng = np.random.default_rng()
            other_rng.bit_generator.state = position
            self.assertEqual(restored.sample_sequences(3, 2, other_rng), expected)

    def test_bad_missing_and_truncated_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = EpisodeFileDataset(temporary)
            dataset.add(_episode())
            original = dataset.state_dict()
            for name in ("../episode_000001.pkl", "validation_000001.pkl", "episode_000002.pkl"):
                state = deepcopy(original)
                state["episodes"][0]["file"] = name
                with self.subTest(name=name), self.assertRaises(ValueError):
                    EpisodeFileDataset.from_state(temporary, state)
            path = dataset.episodes[0]["path"]
            with path.open("r+b") as stream:
                stream.truncate(3)
            with self.assertRaisesRegex(ValueError, "verändert"):
                EpisodeFileDataset.from_state(temporary, original)


class DreamerResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = importlib.import_module("SpineML.Control.RLPolicy.Dreamer.DreamerModel")
        cls.model_class = cls.module.DreamerModel

    def setUp(self):
        _Runner.instances = []
        self.runner_patch = patch.object(self.module, "DreamerEpisodeRunner", _Runner)
        self.runner_patch.start()
        self.addCleanup(self.runner_patch.stop)
        self.cuda_patch = patch.object(torch.cuda, "is_available", return_value=False)
        self.cuda_patch.start()
        self.addCleanup(self.cuda_patch.stop)
        random.seed(13)
        np.random.seed(13)
        torch.manual_seed(13)

    def _model(self):
        model = object.__new__(self.model_class)
        model.environment_creators = (object(),)
        model.observation_space = spaces.Dict({"context": spaces.Box(-1.0, 1.0, (1,), np.float32)})
        model.action_space = spaces.Discrete(2)
        model.policy = _TinyPolicy()
        model.policy_class = _TinyPolicy
        model.policy_kwargs = {}
        model.learning_rate = 0.01
        model.lr_schedule = lambda progress: 0.01
        model.device = torch.device("cpu")
        model.seed = 13
        model.policy_version = 0
        model.batch_size = 1
        model.sequence_length = 2
        model.imagination_horizon = 2
        model.env = None
        model.use_sde = False
        model.verbose = 0
        model.tensorboard_log = None
        model._stats_window_size = 10
        model._custom_logger = True
        model._logger = Mock()
        model._n_updates = 0
        model._episode_runner = None
        model._replay_rng = np.random.default_rng(13)
        model.training_phase = "not_started"
        model.last_train_metrics = {}
        model.last_loss = None
        model.training_run_id = "test-dreamer-run"
        model.network_schema = {}
        return model

    @staticmethod
    def _options(directory):
        return {
            "data_directory": directory, "train_seeds": (1, 2, 3),
            "validation_seeds": (11, 12), "evaluation_seeds": (21, 22),
            "episodes_per_round": 2, "world_model_updates": 1, "imagination_updates": 1,
        }

    def _fake_load(self, path, *, device):
        data, parameters, _ = load_from_zip_file(path, device="cpu")
        model = object.__new__(self.model_class)
        model.__dict__.update(data)
        model.policy = _TinyPolicy()
        model.policy.load_state_dict(parameters["policy"])
        model.policy.optimizer.load_state_dict(parameters["policy.optimizer"])
        model._logger = Mock()
        model._custom_logger = True
        # A real SB3 load also consumes/reseeds RNG while rebuilding the policy.
        random.seed(999)
        np.random.seed(999)
        torch.manual_seed(999)
        return model

    def _load(self, path):
        with patch.object(self.model_class, "load", side_effect=self._fake_load):
            return self.model_class.load_training_checkpoint(path, environment_creators=(object(),), device="cuda")

    def test_resume_matches_uninterrupted_weights_adam_rng_and_seed_progress(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            uninterrupted = self._model()
            uninterrupted.learn(5, **self._options(root / "reference"))
            expected_parameters = deepcopy(uninterrupted.policy.state_dict())
            expected_optimizer = deepcopy(uninterrupted.policy.optimizer.state_dict())
            expected_random = (random.random(), np.random.random(), torch.rand(()).item())

            random.seed(13)
            np.random.seed(13)
            torch.manual_seed(13)
            interrupted = self._model()
            checkpoint = root / "checkpoint.zip"
            checkpoint_counts = []

            def save_and_stop(model):
                checkpoint_counts.append(model.episodes_collected)
                atomic_write(checkpoint, model.save_training_checkpoint)
                if model.rounds_completed == 1:
                    raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                interrupted.learn(5, checkpoint_callback=save_and_stop, **self._options(root / "data"))
            self.assertEqual(checkpoint_counts, [0, 2])
            self.assertTrue(all(runner.closed for runner in _Runner.instances))
            # A crash may leave an entire extra episode on disk. It is not part of the checkpoint.
            interrupted.replay_buffer.add(_episode(999))
            orphan = interrupted.replay_buffer.episodes[-1]["path"]
            orphan_bytes = orphan.read_bytes()
            restored = self._load(checkpoint)
            self.assertEqual(restored.episodes_collected, 2)
            self.assertEqual(restored.training_run_id, "test-dreamer-run")
            self.assertEqual(len(restored.replay_buffer), 2)
            runners_before = len(_Runner.instances)
            restored.learn(5, resume=True, **self._options(root / "data"))
            runners = _Runner.instances[runners_before:]
            self.assertEqual([runner.seeds for runner in runners], [(3, 1), (2,), (21, 22)])
            self.assertEqual(restored.rounds_completed, 3)
            self.assertEqual(restored.world_model_updates_completed, 3)
            self.assertEqual(restored.imagination_updates_completed, 3)
            self.assertEqual(len(restored.replay_buffer), 5)
            self.assertEqual(orphan.read_bytes(), orphan_bytes)
            self.assertEqual(restored.real_policy_evaluation["initial"], uninterrupted.real_policy_evaluation["initial"])
            for name, value in restored.policy.state_dict().items():
                self.assertTrue(torch.equal(value, expected_parameters[name]), name)
            actual_optimizer = restored.policy.optimizer.state_dict()
            self.assertEqual(actual_optimizer["param_groups"], expected_optimizer["param_groups"])
            for index, state in expected_optimizer["state"].items():
                for name, value in state.items():
                    self.assertTrue(torch.equal(actual_optimizer["state"][index][name], value))
            self.assertEqual((random.random(), np.random.random(), torch.rand(()).item()), expected_random)

    def test_streamed_episodes_resume_with_identical_weights_adam_and_rng(self):
        with patch.object(self.module, "DreamerEpisodeRunner", _StreamingRunner):
            self.test_resume_matches_uninterrupted_weights_adam_rng_and_seed_progress()

    def test_streaming_changes_storage_but_not_training_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = self._model()
            reference.learn(3, **self._options(root / "reference"))
            expected_parameters = deepcopy(reference.policy.state_dict())
            expected_optimizer = deepcopy(reference.policy.optimizer.state_dict())
            expected_random = (random.random(), np.random.random(), torch.rand(()).item())
            random.seed(13)
            np.random.seed(13)
            torch.manual_seed(13)
            streamed = self._model()
            with patch.object(self.module, "DreamerEpisodeRunner", _StreamingRunner):
                streamed.learn(3, **self._options(root / "streamed"))
            for name, value in streamed.policy.state_dict().items():
                self.assertTrue(torch.equal(value, expected_parameters[name]), name)
            actual_optimizer = streamed.policy.optimizer.state_dict()
            self.assertEqual(actual_optimizer["param_groups"], expected_optimizer["param_groups"])
            for index, state in expected_optimizer["state"].items():
                for name, value in state.items():
                    self.assertTrue(torch.equal(actual_optimizer["state"][index][name], value))
            self.assertEqual((random.random(), np.random.random(), torch.rand(()).item()), expected_random)
            self.assertEqual(streamed.real_policy_evaluation, reference.real_policy_evaluation)
            self.assertEqual(streamed.round_history, reference.round_history)

    def test_streamed_validation_and_learning_keep_only_lazy_observations(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = self._model()
            with patch.object(self.module, "DreamerEpisodeRunner", _StreamingRunner):
                model.learn(2, **{**self._options(root / "data"), "episodes_per_round": 1})
            validation = model._load_validation_replay()
            self.assertEqual(len(validation), 2)
            self.assertTrue(all(isinstance(episode, DiskEpisode) for episode in validation.episodes))
            self.assertTrue(all(not isinstance(episode["observations"], list) for episode in validation.episodes))
            self.assertEqual(len(model.replay_buffer), 2)
            windows = model.replay_buffer.sample_sequences(1, 2, np.random.default_rng(7))
            self.assertNotIsInstance(windows[0]["observations"], list)
            self.assertEqual(len(list((root / "data").glob("*.episode"))), 8)
            self.assertEqual(list((root / "data").glob("*.pkl")), [])
            self.assertEqual(list((root / "data").glob("*.partial")), [])

    def test_only_consistent_boundaries_can_be_saved(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = self._model()
            with self.assertRaisesRegex(RuntimeError, "Rundengrenze"):
                model.save_training_checkpoint(Path(temporary) / "checkpoint.zip")

    def test_resume_refuses_changed_seeds_and_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = self._model()
            checkpoint = root / "checkpoint.zip"

            def save(model):
                atomic_write(checkpoint, model.save_training_checkpoint)
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                model.learn(5, checkpoint_callback=save, **self._options(root / "data"))
            for options, total in (({"train_seeds": (1, 2)}, 5), ({}, 4), ({"data_directory": root / "other"}, 5)):
                restored = self._load(checkpoint)
                with self.subTest(options=options), self.assertRaises(ValueError):
                    restored.learn(total, resume=True, **{**self._options(root / "data"), **options})

    def test_failed_partial_round_keeps_last_checkpoint_and_does_not_commit_its_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint.zip"
            model = self._model()
            counts = []

            def save(model):
                counts.append(model.episodes_collected)
                atomic_write(checkpoint, model.save_training_checkpoint)

            original = model.policy.train_world_model
            calls = 0

            def fail_second(windows):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("crash during round")
                return original(windows)

            with patch.object(model.policy, "train_world_model", side_effect=fail_second):
                with self.assertRaisesRegex(RuntimeError, "crash during round"):
                    model.learn(5, checkpoint_callback=save, **self._options(root / "data"))
            self.assertEqual(counts, [0, 2])
            self.assertEqual(model.episodes_collected, 4)
            self.assertFalse(model._checkpoint_boundary)
            with self.assertRaises(RuntimeError):
                model.save_training_checkpoint(root / "unsafe.zip")
            restored = self._load(checkpoint)
            self.assertEqual(restored.episodes_collected, 2)
            self.assertEqual(len(restored.replay_buffer), 2)
            self.assertEqual(len(list((root / "data").glob("episode_*.pkl"))), 4)

    def test_finished_checkpoint_does_not_repeat_tests_or_extend_tested_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint.zip"
            model = self._model()
            model.learn(5, checkpoint_callback=lambda current: atomic_write(checkpoint, current.save_training_checkpoint),
                        **self._options(root / "data"))
            restored = self._load(checkpoint)
            runner_count = len(_Runner.instances)
            restored.learn(5, resume=True, **self._options(root / "data"))
            self.assertEqual(len(_Runner.instances), runner_count)
            self.assertEqual(restored.training_phase, "finished")
            with self.assertRaisesRegex(ValueError, "abschließend"):
                self._load(checkpoint).learn(6, resume=True, **self._options(root / "data"))

    def test_inference_archive_cannot_silently_be_used_as_training_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = self._model()
            model.learn(2, **{**self._options(root / "data"), "episodes_per_round": 1})
            model.save(root / "model.zip")
            with self.assertRaisesRegex(ValueError, "fortsetzbaren"):
                self._load(root / "model.zip")

    def test_validation_seed_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint.zip"
            model = self._model()

            def save_and_stop(current):
                atomic_write(checkpoint, current.save_training_checkpoint)
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                model.learn(5, checkpoint_callback=save_and_stop, **self._options(root / "data"))
            path = next((root / "data").glob("validation_*.pkl"))
            with path.open("rb") as stream:
                episode = pickle.load(stream)
            episode["seed"] = 99
            with path.open("wb") as stream:
                pickle.dump(episode, stream, protocol=pickle.HIGHEST_PROTOCOL)
            with self.assertRaises(ValueError):
                self._load(checkpoint)


if __name__ == "__main__":
    unittest.main()
