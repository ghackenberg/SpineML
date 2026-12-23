import math
import unittest

from SpineML.Control.RLPolicy.Shared.ActionSelection import hierarchical_index, productive_mask


class HierarchicalSelectionTest(unittest.TestCase):
    def choose(self, types, weights, mask=None):
        return hierarchical_index([math.log(w) for w in weights],
                                  [{"action_type": t} for t in types.split()],
                                  mask if mask is not None else [True] * len(weights))

    def test_fragmented_work_beats_individual_wait(self):
        self.assertEqual(self.choose("pickup pickup pickup wait_job", [2467, 2466, 2466, 2601]), 0)

    def test_combined_wait_and_best_wait(self):
        self.assertEqual(self.choose("wait_job pickup wait_robot", [25, 40, 35]), 2)

    def test_tie_prefers_work_then_first(self):
        self.assertEqual(self.choose("wait_job pickup pickup", [2, 1, 1]), 1)

    def test_forced_wait_and_padding(self):
        self.assertEqual(self.choose("wait_job", [1, 100], [True, False]), 0)

    def test_only_work(self):
        self.assertEqual(self.choose("pickup drop", [1, 2]), 1)

    def test_wait_threshold_and_forced_wait(self):
        actions = [{"action_type": "wait_job"}, {"action_type": "release_job"}]
        for threshold, expected in [(0.05, 0), (0.5, 0), (0.95, 1)]:
            self.assertEqual(hierarchical_index([.1, 0], actions, [1, 1],
                                                wait_threshold=threshold), expected)
        self.assertEqual(hierarchical_index([0, 0], actions, [1, 0], wait_threshold=1), 0)
        with self.assertRaises(ValueError):
            hierarchical_index([0, 0], actions, [1, 1], wait_threshold=-.1)

    def test_mask_preserves_indices_and_forced_wait(self):
        actions = [{"action_type": t} for t in ("wait_job", "release_job", "pickup", "wait_machine")]
        self.assertEqual(productive_mask(actions, [1, 0, 1, 1, 0]), [False, False, True, False, False])
        self.assertEqual(productive_mask(actions, [1, 0, 0, 1, 0]), [True, False, False, True, False])
        with self.assertRaises(ValueError):
            productive_mask(actions, [0, 0, 0, 0, 0])

    def test_empty_mask(self):
        with self.assertRaises(ValueError):
            self.choose("pickup", [1], [False])
