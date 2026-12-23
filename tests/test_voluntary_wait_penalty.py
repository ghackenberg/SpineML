"""CPU-only reward-shaping checks using fake requests and queues, never a simulation."""

from __future__ import annotations

from copy import deepcopy
import importlib
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from gymnasium import spaces

from SpineML.Control.RLPolicy.Shared.RLSimulationPolicy import DecisionRequest
from SpineML.Control.RLPolicy.Shared.SpineRLEnv import SpineRLEnv, _Episode
from SpineML.Control.RLPolicy.Shared.VoluntaryWaitPenalty import checked_voluntary_wait_penalty


env_module = importlib.import_module("SpineML.Control.RLPolicy.Shared.SpineRLEnv")


class FakeEncoder:
    max_actions = 6

    def empty_observation(self):
        return {"candidates": {"mask": np.zeros(self.max_actions, dtype=bool)}}

    def encode(self, request):
        observation = self.empty_observation()
        observation["candidates"]["mask"][:len(request.candidates)] = True
        return observation

    def encode_snapshot(self, snapshot):
        return self.empty_observation()

    def observation_space(self):
        return spaces.Dict({})


def request(*action_types):
    return DecisionRequest(
        observation=SimpleNamespace(
            simulation_configuration_snapshot={"time": 1.0}, current_object_id="robot",
        ),
        candidates=tuple({"action_type": name, "payload": {}} for name in action_types),
    )


class VoluntaryWaitValidationTests(unittest.TestCase):
    def test_numeric_zero_and_positive_values(self):
        for value in (0, 0.0, -0.0, 0.125, 3, np.float64(0.25), np.int64(1)):
            with self.subTest(value=value):
                result = checked_voluntary_wait_penalty(value)
                self.assertIsInstance(result, float)
                self.assertEqual(result, value)

    def test_invalid_values_rejected(self):
        for value in (True, False, np.bool_(True), -0.1, math.inf, -math.inf, math.nan,
                      "0.1", None, [], {}, 1j, 10**1000):
            with self.subTest(value=repr(value)), self.assertRaisesRegex(ValueError, "voluntary_wait_penalty"):
                checked_voluntary_wait_penalty(value)

    def test_constructor_rejects_bad_rate_before_loading_any_model(self):
        with patch.object(env_module, "_resolve_model_path") as resolve:
            for value in (True, "0", -0.1, math.nan, math.inf, None):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "voluntary_wait_penalty"):
                    SpineRLEnv("not-loaded.py", object(), voluntary_wait_penalty=value)
            resolve.assert_not_called()

    def test_default_and_opt_in_constructor_ranges_and_initial_counters(self):
        encoder = FakeEncoder()
        with (patch.object(env_module, "_resolve_model_path", return_value=Path("fake.py")),
              patch.object(env_module, "load_layout_and_scenario", return_value=(object(), object())),
              patch.object(env_module, "observation_capacities", return_value={}),
              patch.object(env_module, "RLReward"),
              patch.object(env_module, "RLObservationEncoder", return_value=encoder)):
            default = SpineRLEnv("fake.py", object())
            shaped = SpineRLEnv("fake.py", object(), voluntary_wait_penalty=0.25)
        self.assertEqual(default.voluntary_wait_penalty, 0.0)
        self.assertEqual(default.reward_range, (-1.0, 1.0))
        self.assertEqual(shaped.reward_range, (-1.25, 1.0))
        self.assertEqual(shaped.voluntary_wait_count, 0)
        self.assertEqual(shaped.episode_wait_penalty, 0.0)
        self.assertEqual(shaped.episode_training_return, 0.0)


class VoluntaryWaitTransitionTests(unittest.TestCase):
    def environment(self, current_request, penalty=0.125, mask=None):
        # Bypass constructor/model loading: only the real step/queue transition logic is tested.
        environment = object.__new__(SpineRLEnv)
        environment.encoder = FakeEncoder()
        environment.action_space = spaces.Discrete(environment.encoder.max_actions)
        environment.response_timeout = 0.001
        environment.include_debug_info = False
        environment.voluntary_wait_penalty = checked_voluntary_wait_penalty(penalty)
        environment.voluntary_wait_penalty_mode = "constant"
        environment.voluntary_wait_penalty_cap = 10
        environment.reward_range = (-1.0 - penalty, 1.0)
        environment._closed = False
        environment._finished = False
        environment._episode = _Episode(11)
        environment._request = current_request
        environment._observation = environment.encoder.encode(current_request)
        if mask is not None:
            environment._observation["candidates"]["mask"][:] = mask
        environment._steps = 0
        environment._reset_training_reward_tracking()
        return environment

    def next_decision(self, environment, next_request=None):
        environment._episode.messages.put(("decision", next_request or request("release_job", "wait_job")))

    def finish(self, environment, reward, *, terminated=True):
        environment._episode.messages.put(("done", {
            "reward": reward, "terminated": terminated, "truncated": not terminated,
            "snapshot": {"fixture": True},
            "info": {"global_cost": 2.0, "reward_reason": "completed" if terminated else "truncated",
                     "metrics": {"makespan": 3.0}},
        }))

    def test_logarithmic_mask_forced_work_and_cap(self):
        for count, index, cap, expected in [(0, 0, 3, 0), (1, 0, 3, 1),
                (2, 0, 3, math.log2(3)), (3, 0, 3, 2), (4, 0, 2, 2), (2, 1, 3, 0)]:
            env = self.environment(request("wait_job", *(["release_job"] * 5)),
                                   penalty=1e-5, mask=[True] * (count+1) + [False] * (5-count))
            env.voluntary_wait_penalty_mode = "logarithmic"
            env.voluntary_wait_penalty_cap = cap
            self.next_decision(env)
            _, reward, _, _, info = env.step(index)
            self.assertAlmostEqual(reward, -1e-5 * expected)
            self.assertAlmostEqual(info["episode_wait_penalty_units"], expected)

    def test_logarithmic_terminal_wait_counted_once(self):
        env = self.environment(request("wait_job", "release_job"), penalty=1e-5)
        env.voluntary_wait_penalty_mode = "logarithmic"
        env.training_wait_weight = 0
        env.cost_version = "production_v3"
        self.next_decision(env, request("wait_job", "release_job", "release_job"))
        env.step(0)
        env._episode.messages.put(("done", dict(reward=0, terminated=True, truncated=False,
            snapshot={}, info=dict(global_cost=2., reward_reason="completed",
                metrics=dict(completed_jobs=24, unfinished_jobs=0)))))
        _, reward, _, _, info = env.step(0)
        self.assertAlmostEqual(reward, 1/3 - 1e-5 * math.log2(3))
        self.assertAlmostEqual(info["episode_training_return"], reward - 1e-5)
        self.assertEqual(info["training_cost"], 2.)
        self.assertEqual(info["total_cost"], 3.)

    def test_wait_with_valid_non_wait_alternative_is_penalized(self):
        old_request = request("pick_main_robot", "wait_main_robot")
        environment = self.environment(old_request)
        before_candidates = deepcopy(old_request.candidates)
        before_mask = environment.action_masks()
        self.next_decision(environment, old_request)
        observation, reward, terminated, truncated, info = environment.step(1)
        self.assertEqual(reward, -0.125)
        self.assertFalse(terminated or truncated)
        self.assertEqual(info["base_reward"], 0.0)
        self.assertEqual(info["wait_penalty"], 0.125)
        self.assertIs(info["voluntary_wait_chosen"], True)
        self.assertEqual(info["voluntary_wait_count"], 1)
        self.assertEqual(info["episode_wait_penalty"], 0.125)
        self.assertEqual(info["episode_training_return"], -0.125)
        self.assertEqual(environment._episode.answers.get_nowait(), 1)
        self.assertEqual(old_request.candidates, before_candidates)
        np.testing.assert_array_equal(observation["candidates"]["mask"], before_mask)

    def test_non_wait_selection_sole_wait_and_multiple_waits_are_not_penalized(self):
        cases = ((request("wait_job"), 0),
                 (request("wait_main_robot", "wait_machine"), 1),
                 (request("wait_job", "release_job"), 1),
                 (request("wait", "release_job"), 0))
        for current_request, selected in cases:
            with self.subTest(actions=current_request.candidates, selected=selected):
                environment = self.environment(current_request)
                self.next_decision(environment)
                _, reward, _, _, info = environment.step(selected)
                self.assertEqual(reward, 0.0)
                self.assertFalse(info["voluntary_wait_chosen"])
                self.assertEqual(info["wait_penalty"], 0.0)
                self.assertEqual(info["voluntary_wait_count"], 0)

    def test_masked_non_wait_alternative_does_not_make_wait_voluntary(self):
        old_request = request("wait_job", "release_job")
        environment = self.environment(old_request, mask=[True, False, False, False, False, False])
        old_mask = environment.action_masks()
        self.next_decision(environment)
        _, reward, _, _, info = environment.step(0)
        self.assertEqual(reward, 0.0)
        self.assertFalse(info["voluntary_wait_chosen"])
        self.assertEqual(old_request.candidates[1]["action_type"], "release_job")
        np.testing.assert_array_equal(old_mask, [True, False, False, False, False, False])

    def test_zero_rate_preserves_base_reward_exactly_but_counts_eligible_wait(self):
        for base_reward in (0.0, -0.0, 0.72, -1.0):
            with self.subTest(base_reward=base_reward):
                environment = self.environment(request("release_job", "wait_job"), penalty=0.0)
                if base_reward == 0.0:
                    environment._next_transition = Mock(return_value=({"fixture": True}, base_reward, False, False, {}))
                else:
                    self.finish(environment, base_reward, terminated=base_reward > 0)
                _, reward, _, _, info = environment.step(1)
                self.assertIs(reward, base_reward)
                self.assertEqual(math.copysign(1, reward), math.copysign(1, base_reward))
                self.assertEqual(info["base_reward"], base_reward)
                self.assertTrue(info["voluntary_wait_chosen"])
                self.assertEqual(info["voluntary_wait_count"], 1)
                self.assertEqual(info["episode_wait_penalty"], 0.0)
                self.assertEqual(info["episode_training_return"], base_reward)

    def test_intermediate_and_terminal_waits_accumulate_without_changing_base_metrics(self):
        environment = self.environment(request("wait_job", "release_job"))
        self.next_decision(environment, request("release_job", "wait_job"))
        first = environment.step(0)
        self.finish(environment, 0.5)
        _, reward, terminated, truncated, info = environment.step(1)
        self.assertEqual(first[1], -0.125)
        self.assertEqual(reward, 0.375)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["base_reward"], 0.5)
        self.assertEqual(info["global_cost"], 2.0)
        self.assertEqual(info["metrics"], {"makespan": 3.0})
        self.assertEqual(info["voluntary_wait_count"], 2)
        self.assertEqual(info["episode_wait_penalty"], 0.25)
        self.assertEqual(info["episode_training_return"], 0.25)

    def test_terminal_limit_base_minus_one_can_be_further_penalized(self):
        environment = self.environment(request("wait_job", "release_job"))
        self.finish(environment, -1.0, terminated=False)
        _, reward, terminated, truncated, info = environment.step(0)
        self.assertEqual(reward, -1.125)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["base_reward"], -1.0)
        self.assertEqual(info["wait_penalty"], 0.125)
        self.assertEqual(info["episode_training_return"], -1.125)

    def test_later_non_wait_terminal_reward_retains_prior_cumulative_penalties(self):
        environment = self.environment(request("wait_job", "release_job"))
        self.next_decision(environment)
        environment.step(0)
        self.finish(environment, 0.5)
        _, reward, _, _, info = environment.step(0)
        self.assertEqual(reward, 0.5)
        self.assertFalse(info["voluntary_wait_chosen"])
        self.assertEqual(info["wait_penalty"], 0.0)
        self.assertEqual(info["voluntary_wait_count"], 1)
        self.assertEqual(info["episode_wait_penalty"], 0.125)
        self.assertEqual(info["episode_training_return"], 0.375)

    def test_invalid_actions_preserve_request_mask_candidates_and_counters(self):
        environment = self.environment(request("wait_job", "release_job"),
                                       mask=[True, False, False, False, False, False])
        old_request, old_mask = environment._request, environment.action_masks()
        old_candidates = deepcopy(old_request.candidates)
        for action in (True, np.bool_(True), 0.0, -1, 1, 5, 6):
            with self.subTest(action=action), self.assertRaises(ValueError):
                environment.step(action)
            self.assertIs(environment._request, old_request)
            self.assertEqual(old_request.candidates, old_candidates)
            np.testing.assert_array_equal(environment.action_masks(), old_mask)
            self.assertEqual(environment._steps, 0)
            self.assertEqual(environment.voluntary_wait_count, 0)
            self.assertEqual(environment.episode_wait_penalty, 0.0)
            self.assertEqual(environment.episode_training_return, 0.0)
            self.assertTrue(environment._episode.answers.empty())

    def test_error_or_no_response_does_not_count_or_apply_a_penalty(self):
        for mode in ("error", "timeout"):
            with self.subTest(mode=mode):
                environment = self.environment(request("wait_job", "release_job"))
                if mode == "error":
                    environment._episode.messages.put(("error", "fixture failure"))
                    exception = RuntimeError
                else:
                    exception = TimeoutError
                with patch.dict("os.environ", {"SPINEML_WAIT_SECONDS": "0.001"}):
                    with self.assertRaises(exception):
                        environment.step(0)
                self.assertEqual(environment.voluntary_wait_count, 0)
                self.assertEqual(environment.episode_wait_penalty, 0.0)
                self.assertEqual(environment.episode_training_return, 0.0)

    def test_reset_clears_cumulative_fields_and_returns_zero_info_without_starting_simulation(self):
        environment = self.environment(request("wait_job", "release_job"))
        self.next_decision(environment)
        environment.step(0)
        environment._stop_episode = Mock()
        first_observation = environment.encoder.empty_observation()
        environment._next_transition = Mock(return_value=(first_observation, 0.0, False, False, {}))
        fake_thread = Mock()
        with (patch.object(env_module, "_ACTIVE_SIMULATION") as active,
              patch.object(env_module.threading, "Thread", return_value=fake_thread)):
            active.acquire.return_value = True
            observation, info = environment.reset(seed=17)
        fake_thread.start.assert_called_once_with()
        environment._stop_episode.assert_called_once_with("reset")
        self.assertIs(observation, first_observation)
        self.assertEqual(info, {
            "base_reward": 0.0, "wait_penalty": 0.0, "voluntary_wait_chosen": False,
            "voluntary_wait_count": 0, "episode_wait_penalty": 0.0, "episode_training_return": 0.0,
            "voluntary_wait_streak": 0, "wait_penalty_multiplier": 0, "episode_wait_penalty_units": 0,
            "voluntary_wait_penalty_mode": "constant", "voluntary_wait_penalty_cap": 10,
        })
        self.assertEqual(environment._steps, 0)
        self.assertEqual(environment.voluntary_wait_count, 0)
        self.assertEqual(environment.episode_wait_penalty, 0.0)
        self.assertEqual(environment.episode_training_return, 0.0)


if __name__ == "__main__":
    unittest.main()
