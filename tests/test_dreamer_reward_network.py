"""Fixed-reward imagination boundaries and state-only training objectives."""

from copy import deepcopy
import importlib
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np


class DreamerFixedRewardNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if any(importlib.util.find_spec(name) is None for name in
               ("torch", "torchrl", "tensordict", "stable_baselines3", "gymnasium")):
            raise unittest.SkipTest("Optional Dreamer dependencies missing")
        import torch
        from gymnasium import spaces
        cls.torch, cls.spaces = torch, spaces
        torch.set_num_threads(1)
        cls.networks = importlib.import_module("SpineML.Control.RLPolicy.Dreamer.DreamerNetworks")

    def _policy(self):
        s = self.spaces
        observation_space = s.Dict({
            "context": s.Box(-1.0, 1.0, (2,), dtype=np.float32),
            "entities": s.Dict({
                "objects": s.Box(-1.0, 1.0, (1, 2), dtype=np.float32),
                "objects_mask": s.MultiBinary(1),
            }),
            "candidates": s.Dict({
                "features": s.Box(-1.0, 1.0, (2, 3), dtype=np.float32),
                "mask": s.MultiBinary(2),
            }),
        })
        self.torch.manual_seed(7)
        return self.networks.DreamerPolicy(
            observation_space, s.Discrete(2), lambda _: 0.0003,
            hidden_dim=8, stochastic_variables=2, stochastic_classes=2,
            imagination_horizon=15, network_schema={},
        )

    def _source(self, *, decreasing_times=False):
        policy = self._policy()
        torch = self.torch

        class Decoder(torch.nn.Module):
            def forward(self, state, belief):
                value = state[..., 0]
                return torch.stack((value, value * 0, value * 0 + .3,
                                    value * 0 + .4, value * 0 + 1), -1)

        class Times(torch.nn.Module):
            def forward(self, state, belief):
                value = (1 - state[..., :1]).clamp_min(0) if decreasing_times else state[..., :1] * 0
                return value.expand(*state.shape[:-1], 2)

        class Adapter:
            def __init__(self, metadata):
                pass

            def evaluate_reward(self, observation, times):
                ended = bool(observation["context"][0] >= .5)
                return {"terminated": ended, "truncated": False,
                        "reward": .25 if ended else 0.0,
                        "continuation": 0.0 if ended else 1.0}

            def generate(self, observation):
                if observation["context"][0] >= .5:
                    raise AssertionError("Never ask the factory generator for an ended episode")
                return {"features": np.ones((2, 3), np.float32), "mask": np.ones(2, bool)}

        policy.candidate_source.decoder = Decoder()
        policy.candidate_source.time_head = Times()
        return policy.candidate_source, Adapter

    def test_end_reward_once_and_absorbing_state(self):
        torch, networks = self.torch, self.networks
        source, adapter = self._source()

        class Prior(torch.nn.Module):
            def forward(self, state, belief, action):
                return None, state + 1, belief + 1

        transition = networks._ImaginedTransition(Prior(), source)
        reward = networks._FixedReward(source)
        continuation = networks._Continuation(source)
        state, belief = torch.zeros(1, 4), torch.zeros(1, 8)
        action = torch.tensor([[1.0, 0.0]])
        with patch.object(networks, "DreamerStateAdapter", adapter), source.using({}):
            ended_state, ended_belief, was_terminal = transition(state, belief, action)
            self.assertEqual(reward(ended_state, ended_belief, was_terminal).item(), .25)
            self.assertEqual(continuation(ended_state, ended_belief).item(), 0)
            features, mask = source.generate(ended_state, ended_belief)
            self.assertEqual(mask.tolist(), [[True, False]])
            self.assertEqual(features.count_nonzero().item(), 0)
            later_state, later_belief, was_terminal = transition(ended_state, ended_belief, action)
            torch.testing.assert_close(later_state, ended_state)
            torch.testing.assert_close(later_belief, ended_belief)
            self.assertEqual(reward(later_state, later_belief, was_terminal).item(), 0)

    def test_fifteen_steps_without_real_end_stay_zero_and_bootstrap(self):
        torch, networks = self.torch, self.networks
        source, adapter = self._source()

        class Prior(torch.nn.Module):
            def forward(self, state, belief, action):
                return None, state, belief

        transition = networks._ImaginedTransition(Prior(), source)
        reward = networks._FixedReward(source)
        continuation = networks._Continuation(source)
        state, belief = torch.zeros(1, 4), torch.zeros(1, 8)
        with patch.object(networks, "DreamerStateAdapter", adapter), source.using({}):
            for _ in range(15):
                state, belief, was_terminal = transition(state, belief, torch.tensor([[1.0, 0.0]]))
                self.assertEqual(reward(state, belief, was_terminal).item(), 0)
                self.assertEqual(continuation(state, belief).item(), 1)

    def test_cumulative_times_cannot_run_backwards(self):
        torch, networks = self.torch, self.networks
        source, adapter = self._source(decreasing_times=True)

        class Prior(torch.nn.Module):
            def forward(self, state, belief, action):
                return None, state + 1, belief

        transition = networks._ImaginedTransition(Prior(), source)
        with patch.object(networks, "DreamerStateAdapter", adapter), source.using({}), \
                self.assertRaisesRegex(networks.InvalidImaginedState, "nicht sinken"):
            transition(torch.zeros(1, 4), torch.zeros(1, 8), torch.tensor([[1.0, 0.0]]))

    def test_recorded_rewards_do_not_train_an_implicit_reward_predictor(self):
        from test_dreamer_world_model_boundary import _window

        left, right = self._policy(), self._policy()
        original = _window()
        changed = deepcopy(original)
        changed["rewards"] = [-1.0, .99]
        self.torch.manual_seed(77)
        left_metrics = left.train_world_model([original])
        self.torch.manual_seed(77)
        right_metrics = right.train_world_model([changed])
        self.assertEqual(left_metrics, right_metrics)
        for expected, actual in zip(left.parameters(), right.parameters()):
            self.torch.testing.assert_close(expected, actual, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
