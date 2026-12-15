"""Inkrementelle Dreamer-Dateien: exakte Werte, spätes Lesen und sichere Veröffentlichung."""

from pathlib import Path
import pickle
import struct
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np

from SpineML.Control.RLPolicy.Dreamer.EpisodeStorage import (
    DiskEpisode, EpisodeWriter, ObservationSequence, is_disk_episode, open_episode,
)
from SpineML.Control.RLPolicy.Dreamer.EpisodeWindowSampling import episode_window, validate_episode


def _observation(index):
    return {"context": np.asarray([index, -index], np.float32),
            "candidates": {"features": np.full((2, 4), index, np.float32),
                           "mask": np.asarray([1, index % 2], np.int8)}}


class EpisodeStorageTests(unittest.TestCase):
    def _write(self, directory, steps=5):
        with EpisodeWriter(directory) as writer:
            writer.start(_observation(0))
            for index in range(steps):
                writer.append(index % 2, 0.8 if index == steps - 1 else 0.0,
                              index == steps - 1, False, _observation(index + 1))
            return writer.finish({"seed": 31, "info": {"global_cost": 0.25},
                                  "terminated": True, "truncated": False})

    def test_lossless_round_trip_and_t_plus_one(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = self._write(temporary)
            episode = open_episode(path)
            self.assertIsInstance(episode, DiskEpisode)
            self.assertTrue(is_disk_episode(episode))
            self.assertEqual(validate_episode(episode), 5)
            self.assertEqual(episode["actions"], [0, 1, 0, 1, 0])
            self.assertEqual(episode["rewards"], [0.0] * 4 + [0.8])
            self.assertEqual(episode["seed"], 31)
            self.assertEqual(episode.path, path)
            for index, value in enumerate(episode["observations"]):
                expected = _observation(index)
                np.testing.assert_array_equal(value["context"], expected["context"])
                np.testing.assert_array_equal(value["candidates"]["features"], expected["candidates"]["features"])
                np.testing.assert_array_equal(value["candidates"]["mask"], expected["candidates"]["mask"])
            self.assertEqual([entry.suffix for entry in Path(temporary).iterdir()], [".episode"])

    def test_open_validation_and_slices_do_not_read_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = self._write(temporary)
            with patch("SpineML.Control.RLPolicy.Dreamer.EpisodeStorage._ObservationReader.read",
                       side_effect=AssertionError("array loaded")):
                episode = open_episode(path)
                self.assertEqual(validate_episode(episode), 5)
                window = episode_window(episode, 2, 4)
                self.assertIsInstance(window["observations"], ObservationSequence)
                self.assertEqual(len(window["observations"]), 5)
                self.assertEqual(len(episode["observations"][::-2]), 3)
                self.assertEqual(window["train_start"], 2)

    def test_slices_share_cache_and_cache_never_exceeds_two(self):
        with tempfile.TemporaryDirectory() as temporary:
            episode = open_episode(self._write(temporary, 20))
            observations = episode["observations"]
            view = observations[2:10:2]
            self.assertIs(view._reader, observations._reader)
            for index in range(21):
                np.testing.assert_array_equal(observations[index]["context"], _observation(index)["context"])
                self.assertLessEqual(len(observations._reader.cache), 2)
            np.testing.assert_array_equal(view[-1]["context"], _observation(8)["context"])
            with self.assertRaises(IndexError):
                observations[21]

    def test_writer_keeps_no_observations_and_abort_preserves_other_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            existing = self._write(temporary)
            original = existing.read_bytes()
            writer = EpisodeWriter(temporary)
            writer.start(_observation(0))
            for index in range(50):
                writer.append(0, 0.0, False, False, _observation(index + 1))
            self.assertEqual(set(writer._fields), {"actions", "rewards", "terminals", "truncations"})
            self.assertEqual(len(writer._offsets), 51)
            writer.abort()
            writer.abort()
            self.assertEqual(existing.read_bytes(), original)
            self.assertEqual([path.resolve() for path in Path(temporary).iterdir()], [existing])

    def test_incomplete_episode_cannot_be_published(self):
        with tempfile.TemporaryDirectory() as temporary:
            with EpisodeWriter(temporary) as writer:
                writer.start(_observation(0))
                writer.append(0, 0.0, False, False, _observation(1))
                with self.assertRaises(ValueError):
                    writer.finish({"seed": 1})
                self.assertFalse(writer.path.exists())
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_extra_transition_and_metadata_override_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            with EpisodeWriter(temporary) as writer:
                writer.start(_observation(0))
                writer.append(0, -1.0, False, True, _observation(1))
                with self.assertRaises(ValueError):
                    writer.append(0, 0.0, False, False, _observation(2))
                with self.assertRaises(ValueError):
                    writer.finish({"actions": [2]})
                with self.assertRaises(ValueError):
                    writer.finish({"terminated": True})
                episode = open_episode(writer.finish({"terminated": False, "truncated": True}))
                self.assertTrue(episode["truncated"])

    def test_fsync_failure_does_not_publish_or_damage_previous_episode(self):
        with tempfile.TemporaryDirectory() as temporary:
            old_path = self._write(temporary)
            original = old_path.read_bytes()
            with EpisodeWriter(temporary) as writer:
                writer.start(_observation(0))
                writer.append(0, 0.8, True, False, _observation(1))
                with patch("SpineML.Control.RLPolicy.Dreamer.EpisodeStorage.os.fsync", side_effect=OSError("disk")):
                    with self.assertRaises(OSError):
                        writer.finish({})
                self.assertFalse(writer.path.exists())
            self.assertEqual(old_path.read_bytes(), original)
            self.assertEqual([path.resolve() for path in Path(temporary).iterdir()], [old_path])

    def test_many_large_observations_do_not_accumulate_in_writer_ram(self):
        with tempfile.TemporaryDirectory() as temporary:
            tracemalloc.start()
            try:
                with EpisodeWriter(temporary) as writer:
                    writer.start(np.zeros(256 * 1024, np.float32))
                    for index in range(100):
                        writer.append(0, 0.0, index == 99, False,
                                      np.full(256 * 1024, index, np.float32))
                    path = writer.finish({})
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            # 101 MiB of arrays were written, but only the current array/serialization is held.
            self.assertLess(peak, 12 * 1024 * 1024)
            episode = open_episode(path)
            self.assertEqual(len(episode["observations"]), 101)
            np.testing.assert_array_equal(episode["observations"][-1], np.full(256 * 1024, 99, np.float32))

    def test_existing_destination_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            existing = self._write(temporary)
            original = existing.read_bytes()
            with EpisodeWriter(temporary) as writer:
                writer.path = existing
                writer.start(_observation(0))
                writer.append(0, 0.8, True, False, _observation(1))
                with self.assertRaises(FileExistsError):
                    writer.finish({})
            self.assertEqual(existing.read_bytes(), original)

    def test_bad_header_trailer_and_truncation_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = self._write(temporary)
            original = path.read_bytes()
            for value in (b"", b"broken", b"bad-head" + original[8:], original[:-1],
                          original[:-16] + struct.pack("<Q8s", 2**63, b"SPINEEND")):
                with self.subTest(length=len(value)):
                    with path.open("wb") as stream:
                        stream.write(value)
                    with self.assertRaises(ValueError):
                        open_episode(path)

    def test_corrupted_observation_is_detected_lazily(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = self._write(temporary)
            episode = open_episode(path)
            with path.open("r+b") as stream:
                stream.seek(episode["observations"]._reader.offsets[0] + 8)
                stream.write(b"not zlib")
            reopened = open_episode(path)
            with self.assertRaises(ValueError):
                reopened["observations"][0]

    def test_footer_offsets_cannot_point_outside_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = self._write(temporary)
            with path.open("r+b") as stream:
                stream.seek(-16, 2)
                footer_position, _ = struct.unpack("<Q8s", stream.read(16))
                stream.seek(footer_position)
                footer = pickle.load(stream)
                footer["offsets"][0] = -1
                stream.seek(footer_position)
                pickle.dump(footer, stream, protocol=pickle.HIGHEST_PROTOCOL)
                stream.write(struct.pack("<Q8s", footer_position, b"SPINEEND"))
                stream.truncate()
            with self.assertRaises(ValueError):
                open_episode(path)


if __name__ == "__main__":
    unittest.main()
