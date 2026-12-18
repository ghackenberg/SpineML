"""Exercise fixed reward boundaries through the actual TorchRL imagination loss.

Controlled states isolate the rollout wiring. Real metric/RLReward parity is
covered separately by test_dreamer_fixed_reward.py.
"""

from __future__ import annotations

import importlib
import importlib.util
import unittest

import numpy as np


class DreamerFixedRewardRolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = ("torch", "torchrl", "tensordict", "stable_baselines3", "gymnasium")
        if any(importlib.util.find_spec(name) is None for name in names):
            raise unittest.SkipTest("Optional Dreamer dependencies missing")
        import torch
        from gymnasium import spaces
        from tensordict import TensorDict

        torch.set_num_threads(1)
        cls.torch = torch
        cls.spaces = spaces
        cls.TensorDict = TensorDict
        cls.networks = importlib.import_module("SpineML.Control.RLPolicy.Dreamer.DreamerNetworks")

    def _rollout(self, *, end_at=2, terminal_reward=0.75, truncated=False, horizon=4):
        torch, spaces = self.torch, self.spaces
        torch.manual_seed(7)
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
        policy = self.networks.DreamerPolicy(
            observation_space, spaces.Discrete(2), lambda _: 0.0003,
            hidden_dim=8, stochastic_variables=2, stochastic_classes=2,
            imagination_horizon=horizon, network_schema={},
        )
        context_start = policy.observation_slices["context"].start
        observation_size = policy.observation_size

        class Prior(torch.nn.Module):
            def forward(self, state, belief, action_features):
                return None, state + 1, belief + 1

        class Decoder(torch.nn.Module):
            def forward(self, state, belief):
                result = state.new_zeros(*state.shape[:-1], observation_size)
                result[..., context_start] = state[..., 0]
                return result

        class Times(torch.nn.Module):
            def forward(self, state, belief):
                return state.new_zeros(*state.shape[:-1], 2)

        class Adapter:
            generated_steps = []

            def evaluate_reward(self, observation, cumulative_times):
                ended = float(observation["context"][0]) >= end_at
                return {
                    "reward": terminal_reward if ended else 0.0,
                    "continuation": 0.0 if ended else 1.0,
                    "terminated": ended and not truncated,
                    "truncated": ended and truncated,
                }

            def generate(self, observation):
                step = float(observation["context"][0])
                if step >= end_at:
                    raise AssertionError("A terminal state must not request real factory actions")
                self.generated_steps.append(step)
                return {
                    "features": np.asarray([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], np.float32),
                    "mask": np.ones(2, np.int8),
                }

        source = policy.candidate_source
        source.decoder = Decoder()
        source.time_head = Times()
        source.adapter = Adapter()
        for module in policy.imagination_env.modules():
            if isinstance(module, self.networks._ImaginedTransition):
                module.prior = Prior()
        inputs = self.TensorDict({
            "state": torch.zeros(1, policy.state_size),
            "belief": torch.zeros(1, policy.hidden_dim),
        }, [1])
        losses, imagined = policy.actor_loss(inputs)
        self.assertTrue(all(bool(torch.isfinite(value).all()) for value in losses.values()))
        self.assertTrue(source.adapter.generated_steps)
        return imagined

    def test_completed_episode_reward_occurs_once_then_state_is_absorbing(self):
        imagined = self._rollout()
        self.assertEqual(imagined["state"][..., 0].tolist(), [[0.0, 1.0, 2.0, 2.0]])
        self.assertEqual(imagined["next", "state"][..., 0].tolist(), [[1.0, 2.0, 2.0, 2.0]])
        self.assertEqual(imagined["next", "reward"].squeeze(-1).tolist(), [[0.0, 0.75, 0.0, 0.0]])
        self.assertEqual(imagined["next", "continuation"].squeeze(-1).tolist(), [[1.0, 0.0, 0.0, 0.0]])
        self.assertEqual(imagined["discount_weight"].squeeze(-1).tolist(), [[1.0, 1.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(imagined["lambda_target"][0, 1].item()), 0.75)
        self.assertEqual(imagined["lambda_target"][0, 2:].squeeze(-1).tolist(), [0.0, 0.0])

    def test_truncation_penalty_occurs_once_and_stops_future_credit(self):
        imagined = self._rollout(truncated=True, terminal_reward=-1.0)
        self.assertEqual(imagined["next", "reward"].squeeze(-1).tolist(), [[0.0, -1.0, 0.0, 0.0]])
        self.assertEqual(imagined["next", "continuation"].squeeze(-1).tolist(), [[1.0, 0.0, 0.0, 0.0]])
        self.assertEqual(imagined["discount_weight"].squeeze(-1).tolist(), [[1.0, 1.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(imagined["lambda_target"][0, 1].item()), -1.0)

    def test_fifteen_step_horizon_is_not_an_episode_end(self):
        imagined = self._rollout(end_at=1000, horizon=15)
        self.assertEqual(imagined["next", "state"][..., 0].tolist(), [list(map(float, range(1, 16)))])
        self.assertEqual(imagined["next", "reward"].squeeze(-1).tolist(), [[0.0] * 15])
        self.assertEqual(imagined["next", "continuation"].squeeze(-1).tolist(), [[1.0] * 15])
        self.assertEqual(imagined["discount_weight"].squeeze(-1).tolist(), [[1.0] * 15])


if __name__ == "__main__":
    unittest.main()
