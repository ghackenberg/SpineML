"""State-only Dreamer model and external candidate wiring; no Salabim run."""

from copy import deepcopy
import importlib
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np


_PACKAGE = "SpineML.Control.RLPolicy.Dreamer"


def _observation(offset=0.0):
    return {
        "context": np.asarray([0.1 + offset, 0.2], np.float32),
        "entities": {
            "objects": np.asarray([[0.3, 0.4]], np.float32),
            "objects_mask": np.ones(1, np.int8),
        },
        "candidates": {
            "features": np.asarray([[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]], np.float32),
            "mask": np.ones(2, np.int8),
        },
    }


def _window():
    return {
        "observations": [_observation(), _observation(0.01), _observation(0.02)],
        "actions": [0, 0], "rewards": [0.0, 0.5],
        "terminated": [False, True], "truncated": [False, False],
        "train_start": 0, "state_adapter_context": {"test_context": True},
        "reward_time_totals": [[0.0, 0.0], [0.1, 0.0], [0.2, 0.1]],
    }


class _ValidTestAdapter:
    calls = 0

    def __init__(self, metadata):
        if metadata != {"test_context": True}:
            raise ValueError("unexpected metadata")

    def generate(self, observation):
        # A deterministic external provider, not a learned candidate decoder.
        type(self).calls += 1
        value = float(observation["context"][0])
        return {"features": np.asarray([[value, 0.2, 0.3], [0.3, 0.4, value]], np.float32),
                "mask": np.ones(2, np.int8)}

    def evaluate_reward(self, observation, cumulative_times):
        # Network wiring fixture only; real RLReward parity has separate tests.
        return {"reward": 0.0, "continuation": 1.0, "terminated": False, "truncated": False}


class DreamerWorldModelBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        required = ("torch", "torchrl", "tensordict", "stable_baselines3", "gymnasium")
        if any(importlib.util.find_spec(name) is None for name in required):
            raise unittest.SkipTest("Optional Dreamer dependencies missing")
        import torch
        from gymnasium import spaces

        torch.set_num_threads(1)
        cls.torch = torch
        cls.spaces = spaces
        cls.networks = importlib.import_module(f"{_PACKAGE}.DreamerNetworks")
        cls.inference = importlib.import_module(f"{_PACKAGE}.DreamerInference")
        cls.adapter_module = importlib.import_module(f"{_PACKAGE}.DreamerStateAdapter")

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
        policy = self.networks.DreamerPolicy(
            observation_space, s.Discrete(2), lambda _: 0.0003,
            hidden_dim=16, stochastic_variables=2, stochastic_classes=2,
            imagination_horizon=2, network_schema={},
        )

        class FixedTimes(self.torch.nn.Module):
            def forward(self, state, belief):
                return state.new_zeros(*state.shape[:-1], 2)

        # Only the imagined source is controlled. The real time-prediction head
        # remains trainable and is tested through the world-model loss.
        policy.candidate_source.time_head = FixedTimes()
        return policy

    def test_world_model_layout_and_weights_have_no_candidate_output(self):
        policy = self._policy()
        self.assertEqual(policy.observation_size, 5)
        self.assertEqual({path[0] for path, _ in policy.observation_fields}, {"context", "entities"})
        self.assertNotIn("candidates", policy.observation_slices)
        self.assertFalse(hasattr(policy, "mask_head"))
        self.assertFalse(any("mask_head" in name for name in policy.state_dict()))
        self.assertFalse(hasattr(policy, "reward_head"))
        self.assertFalse(hasattr(policy, "continue_head"))
        self.assertFalse(any("reward_head" in name or "continue_head" in name
                             for name in policy.state_dict()))
        state = self.torch.zeros(1, policy.state_size)
        belief = self.torch.zeros(1, policy.hidden_dim)
        self.assertEqual(tuple(policy.decoder(state, belief).shape), (1, 5))

    def test_current_candidate_rows_and_mask_do_not_enter_encoder(self):
        policy = self._policy()
        observation = _observation()
        changed = deepcopy(observation)
        changed["candidates"]["features"][:] = 0.99
        changed["candidates"]["mask"][:] = (0, 1)
        self.torch.testing.assert_close(policy._flat_observation(observation),
                                        policy._flat_observation(changed))
        restored = policy._state_observation(policy._flat_observation(observation).numpy())
        self.assertEqual(set(restored), {"context", "entities"})
        np.testing.assert_array_equal(restored["context"], observation["context"])

    def test_real_prediction_still_uses_external_mask(self):
        policy = self._policy()
        observation = _observation()
        observation["candidates"]["mask"][:] = (0, 1)
        action, _ = policy.predict(observation, deterministic=True)
        self.assertEqual(int(action), 1)

    def test_world_model_training_and_validation_have_no_candidate_targets(self):
        policy = self._policy()
        window = _window()
        sample = policy._window_tensordict(window)
        self.assertEqual(sample["next", "observation"].shape[-1], 5)
        self.assertNotIn("action_mask", sample["next"].keys())
        metrics = policy.train_world_model([window])
        self.assertTrue(np.isfinite(metrics["loss"]))
        self.assertFalse(any("mask" in key or "candidate" in key for key in metrics))
        self.assertNotIn("loss_model_reward", metrics)
        self.assertNotIn("loss_model_continue", metrics)
        self.assertIn("loss_model_time_totals", metrics)
        with patch.object(self.networks, "DreamerStateAdapter", _ValidTestAdapter):
            validation = policy.validate_sequences([window])
        changed = deepcopy(window)
        for observation in changed["observations"]:
            observation["candidates"]["features"][1] = -0.9
            observation["candidates"]["mask"][1] = 0
        with patch.object(self.networks, "DreamerStateAdapter", _ValidTestAdapter):
            self.assertEqual(validation, policy.validate_sequences([changed]))
        self.assertFalse(any("mask" in key or "candidate" in key for key in validation))

    def test_imagination_uses_external_provider_and_freezes_world_model(self):
        policy = self._policy()
        before_world = [parameter.detach().clone()
                        for parameter in policy.model_loss.world_model.parameters()]
        before_actor = [parameter.detach().clone() for parameter in policy.actor_network.scorer.parameters()]
        _ValidTestAdapter.calls = 0
        with patch.object(self.networks, "DreamerStateAdapter", _ValidTestAdapter):
            metrics = policy.train_imagination([_window()])
        self.assertGreater(_ValidTestAdapter.calls, 0)
        self.assertEqual(metrics["valid_imagination_windows"], 1)
        self.assertEqual(metrics["invalid_imagination_windows"], 0)
        for before, parameter in zip(before_world, policy.model_loss.world_model.parameters()):
            self.torch.testing.assert_close(before, parameter, rtol=0, atol=0)
        self.assertTrue(any(not self.torch.equal(before, parameter)
                            for before, parameter in zip(before_actor, policy.actor_network.scorer.parameters())))
        self.assertIsNone(policy.candidate_source.adapter)

    def test_invalid_imagined_state_never_fabricates_action_or_updates_weights(self):
        policy = self._policy()
        error_class = self.adapter_module.InvalidImaginedState

        class InvalidAdapter(_ValidTestAdapter):
            def generate(self, observation):
                raise error_class("invalid predicted store")

        before = {name: parameter.detach().clone() for name, parameter in policy.named_parameters()}
        with patch.object(self.networks, "DreamerStateAdapter", InvalidAdapter), \
                patch.object(policy.optimizer, "step") as step:
            metrics = policy.train_imagination([_window()])
        step.assert_not_called()
        self.assertEqual(metrics["optimizer_step_performed"], 0)
        self.assertEqual(metrics["imagination_update_skipped"], 1)
        self.assertNotIn("loss", metrics)
        self.assertTrue(policy.last_imagination_rejections)
        for name, parameter in policy.named_parameters():
            self.torch.testing.assert_close(before[name], parameter, rtol=0, atol=0)
        self.assertIsNone(policy.candidate_source.adapter)

    def test_rejected_window_does_not_dilute_valid_gradient(self):
        reference = self._policy()
        mixed = self._policy()
        error_class = self.adapter_module.InvalidImaginedState

        class MixedAdapter(_ValidTestAdapter):
            def __init__(self, metadata):
                self.invalid = metadata.get("invalid", False)

            def generate(self, observation):
                if self.invalid:
                    raise error_class("invalid predicted store")
                return super().generate(observation)

        rejected = deepcopy(_window())
        rejected["state_adapter_context"]["invalid"] = True
        with patch.object(self.networks, "DreamerStateAdapter", MixedAdapter):
            self.torch.manual_seed(211)
            reference.train_imagination([_window()])
            self.torch.manual_seed(211)
            metrics = mixed.train_imagination([_window(), rejected])
        self.assertEqual(metrics["valid_imagination_windows"], 1)
        self.assertEqual(metrics["invalid_imagination_windows"], 1)
        for expected, actual in zip(reference.parameters(), mixed.parameters()):
            self.torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_old_episode_without_generator_context_fails_clearly(self):
        policy = self._policy()
        window = _window()
        del window["state_adapter_context"]
        with self.assertRaisesRegex(ValueError, "neu gesammelt"):
            policy.train_imagination([window])

    def test_invalid_predictions_have_no_fabricated_zero_reward_error(self):
        policy = self._policy()
        error_class = self.adapter_module.InvalidImaginedState

        class InvalidRewardAdapter(_ValidTestAdapter):
            def evaluate_reward(self, observation, cumulative_times):
                raise error_class("invalid decoded job completion")

        with patch.object(self.networks, "DreamerStateAdapter", InvalidRewardAdapter):
            metrics = policy.validate_sequences([_window()])
        for prefix in ("one_step", "open_loop"):
            self.assertEqual(metrics[prefix + "_valid_states"], 0)
            self.assertEqual(metrics[prefix + "_invalid_states"], 2)
            self.assertEqual(metrics[prefix + "_reward_evaluation_coverage"], 0)
            self.assertNotIn(prefix + "_reward_mae", metrics)
            self.assertNotIn(prefix + "_terminal_reward_mae", metrics)
        self.assertTrue(policy.last_validation_rejections)
        self.assertIsNone(policy.candidate_source.adapter)

    def test_window_keeps_generator_metadata_without_candidates_as_targets(self):
        module = importlib.import_module(f"{_PACKAGE}.EpisodeWindowSampling")
        episode = _window()
        episode["terminals"] = episode.pop("terminated")
        episode["truncations"] = episode.pop("truncated")
        window = module.episode_window(episode, 0, 2)
        self.assertIs(window["state_adapter_context"], episode["state_adapter_context"])
        self.assertIn("candidates", window["observations"][0])


if __name__ == "__main__":
    unittest.main()
