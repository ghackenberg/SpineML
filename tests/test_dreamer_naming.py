"""Regression checks for the Dreamer module names; no factory run is started.

Run with the project's RL environment:
    python -m unittest discover -s tests -p test_dreamer_naming.py -v
"""

from __future__ import annotations

import base64
from contextlib import contextmanager
import importlib
import importlib.util
import json
from pathlib import Path
import pickle
import tempfile
import unittest
import zipfile

import numpy as np


_DREAMER_PACKAGE = "SpineML.Control.RLPolicy.Dreamer"


@contextmanager
def _legacy_class_reference(cls, module: str, name: str):
    original = (cls.__module__, cls.__name__, cls.__qualname__)
    try:
        cls.__module__, cls.__name__, cls.__qualname__ = module, name, name
        yield
    finally:
        cls.__module__, cls.__name__, cls.__qualname__ = original


def _episode(label: str, steps: int = 5) -> dict:
    return {
        "observations": [{"episode": label, "step": i} for i in range(steps + 1)],
        "actions": list(range(steps)),
        "rewards": [0.0] * (steps - 1) + [0.8],
        "terminals": [False] * (steps - 1) + [True],
        "truncations": [False] * steps,
    }


class EpisodeStorageNamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.file_store_class = importlib.import_module(
            f"{_DREAMER_PACKAGE}.EpisodeFileDataset"
        ).EpisodeFileDataset
        cls.memory_store_class = importlib.import_module(
            f"{_DREAMER_PACKAGE}.EpisodeReplayBuffer"
        ).EpisodeReplayBuffer
        cls.sampling = importlib.import_module(f"{_DREAMER_PACKAGE}.EpisodeWindowSampling")

    def test_window_keeps_prefix_but_marks_the_learning_start(self):
        episode = _episode("first", steps=6)
        window = self.sampling.episode_window(episode, start=2, stop=5)

        self.assertEqual(window["train_start"], 2)
        self.assertEqual(window["actions"], episode["actions"][:5])
        self.assertEqual(window["observations"], episode["observations"][:6])
        self.assertEqual(len(window["actions"]) - window["train_start"], 3)
        self.assertEqual(len(window["observations"]), len(window["actions"]) + 1)

    def test_terminal_window_is_included_in_a_multiwindow_batch(self):
        lengths = [5, 9]
        positions, _ = self.sampling.sample_window_positions(
            lengths, batch_size=4, sequence_length=3,
            rng=np.random.default_rng(42), terminal_window_next=True,
        )

        self.assertEqual(len(positions), 4)
        episode_index, start, stop = positions[0]
        self.assertEqual(stop, lengths[episode_index])
        for episode_index, start, stop in positions:
            self.assertLessEqual(stop - start, 3)
            self.assertGreater(stop, start)
            self.assertLessEqual(stop, lengths[episode_index])

    def test_file_and_memory_stores_sample_the_same_episode_windows(self):
        episodes = [_episode("first", 5), _episode("second", 8)]
        memory_store = self.memory_store_class(max_episodes=2, max_transitions=20)
        with tempfile.TemporaryDirectory(prefix="dreamer-storage-test-") as directory:
            file_store = self.file_store_class(directory)
            for episode in episodes:
                memory_store.add(episode)
                file_store.add(episode)

            self.assertEqual(len(file_store), 2)
            self.assertEqual(len(list(Path(directory).glob("episode_*.pkl"))), 2)
            self.assertEqual(file_store.transition_count, 13)
            memory_windows = memory_store.sample_sequences(4, 3, np.random.default_rng(17))
            file_windows = file_store.sample_sequences(4, 3, np.random.default_rng(17))
            self.assertEqual(file_windows, memory_windows)
            for window in file_windows:
                self.assertEqual(len(window["observations"]), len(window["actions"]) + 1)
                labels = {item["episode"] for item in window["observations"]}
                self.assertEqual(len(labels), 1)
                self.assertLessEqual(len(window["actions"]) - window["train_start"], 3)

    def test_memory_store_evicts_old_episodes_without_cutting_the_last_one(self):
        memory_store = self.memory_store_class(max_episodes=1, max_transitions=2)
        memory_store.add(_episode("old", 2))
        memory_store.add(_episode("new", 7))

        self.assertEqual(len(memory_store), 1)
        self.assertEqual(memory_store.transition_count, 7)
        self.assertEqual(memory_store.episodes[0]["observations"][0]["episode"], "new")
        self.assertEqual(len(memory_store.episodes[0]["observations"]), 8)

    def test_legacy_replay_pickle_loads_as_the_canonical_buffer(self):
        legacy_module = importlib.import_module(f"{_DREAMER_PACKAGE}.SequenceReplay")
        self.assertIs(legacy_module.SequenceReplay, self.memory_store_class)
        class_reference = (
            b"cSpineML.Control.RLPolicy.Dreamer.SequenceReplay\nSequenceReplay\n."
        )
        self.assertIs(pickle.loads(class_reference), self.memory_store_class)

        memory_store = self.memory_store_class(max_episodes=2, max_transitions=20)
        episode = _episode("legacy-replay")
        memory_store.add(episode)
        with _legacy_class_reference(
            self.memory_store_class, legacy_module.__name__, "SequenceReplay"
        ):
            saved_replay = pickle.dumps(memory_store)
        restored = pickle.loads(saved_replay)
        self.assertIsInstance(restored, self.memory_store_class)
        self.assertEqual(restored.transition_count, len(episode["actions"]))
        self.assertEqual(list(restored.episodes), [episode])

    def test_episode_validation_rejects_missing_next_observation(self):
        episode = _episode("invalid")
        episode["observations"].pop()
        with self.assertRaises(ValueError):
            self.sampling.validate_episode(episode)

    def test_episode_validation_rejects_an_early_terminal_or_nonfinite_reward(self):
        episode = _episode("early-terminal")
        episode["terminals"][0] = True
        with self.assertRaises(ValueError):
            self.sampling.validate_episode(episode)

        episode = _episode("nonfinite-reward")
        episode["rewards"][0] = float("nan")
        with self.assertRaises(ValueError):
            self.sampling.validate_episode(episode)


class DreamerModelNamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        required = ("torch", "torchrl", "tensordict", "stable_baselines3", "gymnasium")
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        if missing:
            raise unittest.SkipTest("Optional Dreamer dependencies missing: " + ", ".join(missing))
        cls.model_class = importlib.import_module(f"{_DREAMER_PACKAGE}.DreamerModel").DreamerModel
        cls.networks = importlib.import_module(f"{_DREAMER_PACKAGE}.DreamerNetworks")
        cls.dispatch = staticmethod(importlib.import_module(
            "SpineML.Control.RLPolicy.Shared.TrainedPolicy"
        ).training_algorithm_classes)

    def test_legacy_policy_name_resolves_to_the_canonical_policy(self):
        self.assertIs(self.networks.CandidateDreamerPolicy, self.networks.DreamerPolicy)
        legacy_reference = base64.b64decode(
            "gAWVTwAAAAAAAACMMFNwaW5lTUwuQ29udHJvbC5STFBvbGljeS5EcmVhbWVyLkRyZWFtZXJOZXR3b3Jrc5SMFkNhbmRpZGF0ZURyZWFtZXJQb2xpY3mUk5Qu"
        )
        self.assertIs(pickle.loads(legacy_reference), self.networks.DreamerPolicy)

    def test_new_and_legacy_manifests_dispatch_to_the_same_classes(self):
        for name in ("DreamerPolicy", "CandidateDreamerPolicy"):
            with self.subTest(policy_class=name):
                model_class, policy_class = self.dispatch({
                    "algorithm": "Dreamer", "policy_class": name,
                })
                self.assertIs(model_class, self.model_class)
                self.assertIs(policy_class, self.networks.DreamerPolicy)

    def test_legacy_policy_checkpoint_loads_and_predicts_without_a_simulation(self):
        import torch
        from gymnasium import spaces

        if not torch.cuda.is_available():
            self.skipTest("The project requires CUDA for Dreamer model loading.")
        torch.set_num_threads(1)
        observation_space = spaces.Dict({
            "context": spaces.Box(-1.0, 1.0, (2,), dtype=np.float32),
            "entities": spaces.Dict({
                "objects": spaces.Box(-1.0, 1.0, (1, 2), dtype=np.float32),
                "objects_mask": spaces.MultiBinary(1),
            }),
            "candidates": spaces.Dict({
                "features": spaces.Box(-1.0, 1.0, (2, 3), dtype=np.float32),
                "mask": spaces.MultiBinary(2),
            }),
        })
        model = self.model_class(
            observation_space=observation_space,
            action_space=spaces.Discrete(2),
            network_schema={},
            policy_kwargs={"hidden_dim": 16, "stochastic_variables": 2, "stochastic_classes": 2},
            imagination_horizon=2,
            seed=13,
            device="cuda",
        )
        observation = {
            "context": np.zeros(2, dtype=np.float32),
            "entities": {
                "objects": np.zeros((1, 2), dtype=np.float32),
                "objects_mask": np.ones(1, dtype=np.int8),
            },
            "candidates": {
                "features": np.zeros((2, 3), dtype=np.float32),
                "mask": np.asarray([0, 1], dtype=np.int8),
            },
        }
        policy_class = self.networks.DreamerPolicy
        with tempfile.TemporaryDirectory(prefix="dreamer-checkpoint-test-") as directory:
            checkpoint = Path(directory) / "legacy_policy.zip"
            # Reproduce the old import reference written by SB3/cloudpickle.
            with _legacy_class_reference(
                policy_class, policy_class.__module__, "CandidateDreamerPolicy"
            ):
                model.save(checkpoint)
            with zipfile.ZipFile(checkpoint) as saved_model:
                data = json.loads(saved_model.read("data"))
            saved_policy = base64.b64decode(data["policy_class"][":serialized:"])
            self.assertIn(b"CandidateDreamerPolicy", saved_policy)

            loaded = self.model_class.load(checkpoint, device="cuda", seed=None)
            action, recurrent_state = loaded.predict(observation, deterministic=True)
            self.assertEqual(int(np.asarray(action).item()), 1)
            self.assertEqual(len(recurrent_state), 3)


if __name__ == "__main__":
    unittest.main()
