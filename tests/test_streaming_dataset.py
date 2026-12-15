"""Dateibasierte Dreamer-Lernfenster lesen keine vollständigen Beobachtungsfolgen ein."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from SpineML.Control.RLPolicy.Dreamer.EpisodeFileDataset import EpisodeFileDataset
from SpineML.Control.RLPolicy.Dreamer.EpisodeStorage import EpisodeWriter, open_episode


def _write_episode(directory, seed=1, steps=8):
    writer = EpisodeWriter(directory)
    writer.start({"step": np.array([0], dtype=np.float32), "seed": seed})
    for index in range(steps):
        writer.append(
            index % 2, 0.75 if index == steps - 1 else 0.0,
            index == steps - 1, False,
            {"step": np.array([index + 1], dtype=np.float32), "seed": seed},
        )
    return open_episode(writer.finish({"seed": seed, "terminated": True, "truncated": False, "info": {}}))


class StreamingDatasetTests(unittest.TestCase):
    def test_registration_does_not_copy_the_completed_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = EpisodeFileDataset(temporary)
            episode = _write_episode(temporary)
            before = {path.name: path.stat().st_size for path in Path(temporary).iterdir()}
            dataset.add(episode)
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset.transition_count, 8)
            self.assertEqual(dataset.episodes[0]["path"], episode.path)
            self.assertEqual({path.name: path.stat().st_size for path in Path(temporary).iterdir()}, before)
            with self.assertRaisesRegex(ValueError, "bereits"):
                dataset.add(episode)

    def test_sampling_and_checkpoint_restore_do_not_read_any_observation(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = EpisodeFileDataset(temporary)
            episode = _write_episode(temporary, steps=20)
            dataset.add(episode)
            sequence_type = type(episode["observations"])
            get_item = sequence_type.__getitem__

            def reject_observation_read(sequence, key):
                if not isinstance(key, slice):
                    raise AssertionError("Sampling must not load a dense observation.")
                return get_item(sequence, key)

            with patch.object(sequence_type, "__getitem__", new=reject_observation_read):
                state = dataset.state_dict()
                restored = EpisodeFileDataset.from_state(temporary, state)
                windows = restored.sample_sequences(3, 4, np.random.default_rng(23))
                self.assertEqual(len(windows), 3)
                self.assertTrue(all(not isinstance(window["observations"], list) for window in windows))
                self.assertTrue(all(len(window["observations"]) == len(window["actions"]) + 1 for window in windows))
            for window in windows:
                for index, observation in enumerate(window["observations"]):
                    np.testing.assert_array_equal(observation["step"], [index])
                    self.assertEqual(observation["seed"], 1)
                self.assertEqual(window["actions"], [index % 2 for index in range(len(window["actions"]))])

    def test_streamed_sampling_preserves_rng_and_terminal_window_toggle(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = EpisodeFileDataset(temporary)
            dataset.add(_write_episode(temporary, seed=1, steps=8))
            dataset.add(_write_episode(temporary, seed=2, steps=11))
            rng = np.random.default_rng(7)
            dataset.sample_sequences(1, 3, rng)
            state = dataset.state_dict()
            random_state = deepcopy(rng.bit_generator.state)
            expected = dataset.sample_sequences(3, 3, rng)
            restored = EpisodeFileDataset.from_state(temporary, state)
            restored_rng = np.random.default_rng()
            restored_rng.bit_generator.state = random_state
            actual = restored.sample_sequences(3, 3, restored_rng)
            for reference, resumed in zip(expected, actual):
                self.assertEqual(reference["train_start"], resumed["train_start"])
                for name in ("actions", "rewards", "terminated", "truncated"):
                    self.assertEqual(reference[name], resumed[name])
                for first, second in zip(reference["observations"], resumed["observations"]):
                    self.assertEqual(first["seed"], second["seed"])
                    np.testing.assert_array_equal(first["step"], second["step"])

    def test_restore_keeps_but_does_not_register_uncommitted_episodes(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = EpisodeFileDataset(temporary)
            dataset.add(_write_episode(temporary, seed=1))
            state = dataset.state_dict()
            orphan = _write_episode(temporary, seed=2)
            orphan_bytes = orphan.path.read_bytes()
            restored = EpisodeFileDataset.from_state(temporary, state)
            self.assertEqual(len(restored), 1)
            restored.add(_write_episode(temporary, seed=3))
            self.assertEqual(len(restored), 2)
            self.assertEqual(orphan.path.read_bytes(), orphan_bytes)
            self.assertNotIn(orphan.path, [entry["path"] for entry in restored.episodes])

    def test_foreign_files_and_modified_checkpoint_sizes_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary, tempfile.TemporaryDirectory() as outside:
            dataset = EpisodeFileDataset(temporary)
            with self.assertRaisesRegex(ValueError, "eigenen Datenordner"):
                dataset.add(_write_episode(outside))
            dataset.add(_write_episode(temporary))
            state = dataset.state_dict()
            for name in ("../rollout_" + "a" * 32 + ".episode", "rollout_invalid.episode", "validation_000001.pkl"):
                modified = deepcopy(state)
                modified["episodes"][0]["file"] = name
                with self.subTest(name=name), self.assertRaises(ValueError):
                    EpisodeFileDataset.from_state(temporary, modified)
            modified = deepcopy(state)
            modified["episodes"][0]["bytes"] += 1
            with self.assertRaisesRegex(ValueError, "verändert"):
                EpisodeFileDataset.from_state(temporary, modified)
            modified = deepcopy(state)
            modified["episodes"][0]["steps"] += 1
            with self.assertRaisesRegex(ValueError, "Dateiindex"):
                EpisodeFileDataset.from_state(temporary, modified)


if __name__ == "__main__":
    unittest.main()
