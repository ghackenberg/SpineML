"""Disabling unused debug copies must not change actual observations/actions."""

from pathlib import Path
import unittest

import numpy as np

from SpineML.Control.RLPolicy.Shared.SpineRLEnv import SpineRLEnv
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationEvaluation, GlobalSimulationWeights


class EvaluationDebugInfoTests(unittest.TestCase):
    def _sample(self, debug):
        evaluation = GlobalSimulationEvaluation(
            GlobalSimulationWeights(5.0, 4.0, 1.0, 1.0, 3.0, 4.0, 3.0),
            baseline_reference_values={name: 1.0 for name in (
                "makespan", "total_tardiness", "total_transport_time", "tool_change_time",
            )},
        )
        model = Path(__file__).resolve().parents[1] / "sources/examples/normal/example-5.py"
        environment = SpineRLEnv(model, evaluation, include_debug_info=debug, response_timeout=30)
        samples = []
        try:
            observation, info = environment.reset(seed=17)
            samples.append((observation, 0.0, False, False, info))
            for _ in range(3):
                selected = int(np.flatnonzero(observation["candidates"]["mask"])[0])
                transition = environment.step(selected)
                samples.append(transition)
                observation, _, terminated, truncated, _ = transition
                if terminated or truncated:
                    break
        finally:
            environment.close()
        return samples

    def _equal_observation(self, left, right):
        self.assertEqual(set(left), set(right))
        for key in left:
            if isinstance(left[key], dict):
                self._equal_observation(left[key], right[key])
            else:
                np.testing.assert_array_equal(left[key], right[key])

    def test_debug_copies_do_not_change_real_transition_data(self):
        verbose = self._sample(True)
        compact = self._sample(False)
        self.assertEqual(len(verbose), len(compact))
        debug_fields = {"candidates", "policy_observation", "pending_actions"}
        for left, right in zip(verbose, compact):
            self._equal_observation(left[0], right[0])
            self.assertEqual(left[1:4], right[1:4])
            self.assertEqual({key: value for key, value in left[4].items() if key not in debug_fields}, right[4])
        self.assertIn("policy_observation", verbose[0][4])
        self.assertNotIn("policy_observation", compact[0][4])


if __name__ == "__main__":
    unittest.main()
