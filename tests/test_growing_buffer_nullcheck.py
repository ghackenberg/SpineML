"""Small CPU-only regressions for bounded replay-buffer null checks."""

from __future__ import annotations

from copy import deepcopy
import importlib
import importlib.util
import random
import unittest
from unittest.mock import patch


class GrowingBufferNullCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [name for name in ("torch", "numpy", "gymnasium", "tianshou")
                   if importlib.util.find_spec(name) is None]
        if missing:
            raise unittest.SkipTest("Optional training dependencies missing: " + ", ".join(missing))
        cls.np = importlib.import_module("numpy")
        cls.torch = importlib.import_module("torch")
        data = importlib.import_module("tianshou.data")
        cls.Batch = data.Batch
        cls.ReplayBuffer = data.ReplayBuffer
        module = importlib.import_module("SpineML.Control.RLPolicy.MonteCarlo.GrowingReplayBuffer")
        cls.buffer_class = module.GrowingVectorReplayBuffer

    def _add_step(self, buffer, step):
        np = self.np
        values = np.array([step, step + 100], dtype=np.float32)
        observation = self.Batch(
            context=np.stack((values, values + 1), axis=-1),
            entities={
                "objects": np.broadcast_to(values[:, None, None], (2, 1, 3)).copy(),
                "objects_mask": np.ones((2, 1), dtype=bool),
            },
            candidates={
                "features": np.broadcast_to(values[:, None, None], (2, 2, 2)).copy(),
                "mask": np.ones((2, 2), dtype=bool),
            },
        )
        buffer.add(self.Batch(
            obs=observation,
            # The buffer intentionally ignores this and derives obs_next from obs.
            obs_next={"context": np.full((2, 2), np.nan, dtype=np.float32)},
            act=np.array([0, 1]),
            rew=np.array([1.0, 2.0]),
            terminated=np.array([step % 5 == 4, step % 7 == 6]),
            truncated=np.zeros(2, dtype=bool),
            info={"label": np.array(["first", "second"], dtype=object)},
            policy={"timestamp": np.array([np.datetime64("2025-01-01")] * 2, dtype=object)},
        ))

    def _filled_buffer(self):
        buffer = self.buffer_class(2)
        for step in range(21):
            self._add_step(buffer, step)
        self.assertEqual(len(buffer), 42)
        return buffer

    def _assert_nested_equal(self, actual, expected):
        if isinstance(expected, self.Batch):
            self.assertEqual(set(actual.get_keys()), set(expected.get_keys()))
            for key in expected.get_keys():
                with self.subTest(key=key):
                    self._assert_nested_equal(actual[key], expected[key])
        elif isinstance(expected, self.np.ndarray):
            self.np.testing.assert_array_equal(actual, expected)
        elif isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for actual_item, expected_item in zip(actual, expected):
                self._assert_nested_equal(actual_item, expected_item)
        else:
            self.assertEqual(actual, expected)

    def _assert_library_result(self, buffer, expected):
        reference = self.ReplayBuffer.hasnull(buffer)
        self.assertEqual(reference, expected)
        self.assertEqual(buffer.hasnull(), reference)

    def test_valid_nested_observations_and_derived_obs_next_match_tianshou(self):
        buffer = self._filled_buffer()
        indices = buffer.sample_indices(0)
        selected = buffer[indices]
        self.assertFalse(buffer._save_obs_next)
        self.assertNotIn("obs_next", buffer._meta.get_keys())
        self._assert_nested_equal(selected.obs_next, buffer.obs[buffer.next(indices)])
        self.assertFalse(selected.obs_next.hasnull())
        self._assert_library_result(buffer, False)

    def test_detects_nan_in_a_later_nested_observation_block(self):
        buffer = self._filled_buffer()
        indices = buffer.sample_indices(0)
        buffer._meta.obs.candidates.features[indices[35], 1, 1] = self.np.nan
        self.assertFalse(buffer[indices[:16]].hasnull())
        self.assertFalse(buffer[indices[16:32]].hasnull())
        self._assert_library_result(buffer, True)

    def test_none_in_info_and_nat_in_optional_policy_field_match_tianshou(self):
        for field in ("info", "policy"):
            with self.subTest(field=field):
                buffer = self._filled_buffer()
                index = buffer.sample_indices(0)[-1]
                if field == "info":
                    buffer._meta.info.label[index] = None
                else:
                    buffer._meta.policy.timestamp[index] = self.np.datetime64("NaT", "D")
                self._assert_library_result(buffer, True)

    def test_reset_ignores_nan_in_inactive_padding(self):
        buffer = self._filled_buffer()
        buffer.reset()
        self._add_step(buffer, 50)
        indices = buffer.sample_indices(0)
        padding = self.np.setdiff1d(self.np.arange(buffer.maxsize), indices)
        self.assertGreater(len(padding), 16)
        buffer._meta.obs.context[padding] = self.np.nan
        self.assertTrue(self.np.isnan(buffer._meta.obs.context[padding]).all())
        self._assert_library_result(buffer, False)

    def test_empty_buffers_do_not_extract_rows(self):
        initialized = self._filled_buffer()
        initialized.reset()
        for buffer in (self.buffer_class(2), initialized):
            with self.subTest(initialized=bool(buffer._meta.get_keys())):
                with patch.object(self.ReplayBuffer, "__getitem__") as getitem:
                    self.assertFalse(buffer.hasnull())
                getitem.assert_not_called()

    def test_all_active_rows_are_selected_in_blocks_of_at_most_sixteen(self):
        buffer = self._filled_buffer()
        active = buffer.sample_indices(0)
        original_getitem = self.ReplayBuffer.__getitem__
        selections = []

        def checked_getitem(instance, index):
            self.assertIs(instance, buffer)
            self.assertNotIsInstance(index, slice, "Null checks must not extract buffer[:]")
            selection = self.np.asarray(index)
            self.assertEqual(selection.ndim, 1)
            self.assertGreater(len(selection), 0)
            self.assertLessEqual(len(selection), 16)
            selections.append(selection.copy())
            return original_getitem(instance, index)

        with (patch.object(self.ReplayBuffer, "__getitem__", new=checked_getitem),
              patch.object(buffer, "sample_indices", wraps=buffer.sample_indices) as sample):
            self.assertFalse(buffer.hasnull())
        sample.assert_called_once_with(0)
        self.assertGreater(len(selections), 1)
        self.np.testing.assert_array_equal(self.np.concatenate(selections), active)

    def test_null_check_preserves_data_and_all_cpu_rng_states(self):
        buffer = self._filled_buffer()
        metadata = deepcopy(buffer._meta)
        children_metadata = [deepcopy(child._meta) for child in buffer.buffers]
        active = buffer.sample_indices(0).copy()
        last_index = buffer.last_index.copy()
        lengths = buffer._lengths.copy()
        buffer_rng_states = [deepcopy(item._random_state.get_state())
                             for item in (buffer, *buffer.buffers)]
        python_rng = random.getstate()
        numpy_rng = self.np.random.get_state()
        torch_rng = self.torch.get_rng_state().clone()
        self.addCleanup(random.setstate, python_rng)
        self.addCleanup(self.np.random.set_state, numpy_rng)
        self.addCleanup(self.torch.set_rng_state, torch_rng)

        self.assertFalse(buffer.hasnull())

        self._assert_nested_equal(buffer._meta, metadata)
        for child, before in zip(buffer.buffers, children_metadata):
            self._assert_nested_equal(child._meta, before)
        self.np.testing.assert_array_equal(buffer.sample_indices(0), active)
        self.np.testing.assert_array_equal(buffer.last_index, last_index)
        self.np.testing.assert_array_equal(buffer._lengths, lengths)
        for item, before in zip((buffer, *buffer.buffers), buffer_rng_states):
            self._assert_nested_equal(item._random_state.get_state(), before)
        self.assertEqual(random.getstate(), python_rng)
        self._assert_nested_equal(self.np.random.get_state(), numpy_rng)
        self.assertTrue(self.torch.equal(self.torch.get_rng_state(), torch_rng))


if __name__ == "__main__":
    unittest.main()
