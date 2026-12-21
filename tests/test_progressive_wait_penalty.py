"""CPU-only per-object progressive wait checks; no CUDA, simulation or training."""

from copy import deepcopy
import math
from pathlib import Path
from unittest.mock import Mock, patch
import unittest

import numpy as np

from SpineML.Control.RLPolicy.Shared.SpineRLEnv import SpineRLEnv
from SpineML.Control.RLPolicy.Shared.VoluntaryWaitPenalty import (
    checked_voluntary_wait_penalty_cap,
    checked_voluntary_wait_penalty_mode,
)
import test_voluntary_wait_penalty as fixtures


env_module = fixtures.env_module


def object_request(object_id="robot", *types):
    result = fixtures.request(*(types or ("wait_main_robot", "pick_main_robot")))
    result.observation.current_object_id = object_id
    return result


class ProgressiveWaitValidationTests(unittest.TestCase):
    def test_strict_modes_and_caps(self):
        for value in ("constant", "progressive"):
            self.assertEqual(checked_voluntary_wait_penalty_mode(value), value)
        for value in (None, True, 0, "", "Progressive", "progressive ", [], {}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "mode"):
                checked_voluntary_wait_penalty_mode(value)
        for value in (1, 10, np.int64(3)):
            self.assertEqual(checked_voluntary_wait_penalty_cap(value), int(value))
        for value in (True, False, np.bool_(True), 0, -1, 1.0, "10", None, math.inf, math.nan):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "cap"):
                checked_voluntary_wait_penalty_cap(value)

    def test_constructor_checks_modes_caps_and_derived_amount_before_model_load(self):
        with patch.object(env_module, "_resolve_model_path") as resolve:
            for arguments in ({"voluntary_wait_penalty_mode": "unknown"},
                              {"voluntary_wait_penalty_mode": True},
                              {"voluntary_wait_penalty_cap": True},
                              {"voluntary_wait_penalty_cap": 0},
                              {"voluntary_wait_penalty_cap": 10.0},
                              {"voluntary_wait_penalty": 1e308, "voluntary_wait_penalty_mode": "progressive"}):
                with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                    SpineRLEnv("not-loaded.py", object(), **arguments)
            resolve.assert_not_called()

    def test_constructor_ranges_and_defaults(self):
        with (patch.object(env_module, "_resolve_model_path", return_value=Path("fake.py")),
              patch.object(env_module, "load_layout_and_scenario", return_value=(object(), object())),
              patch.object(env_module, "observation_capacities", return_value={}),
              patch.object(env_module, "RLReward"),
              patch.object(env_module, "RLObservationEncoder", return_value=fixtures.FakeEncoder())):
            default = SpineRLEnv("fake.py", object())
            constant = SpineRLEnv("fake.py", object(), voluntary_wait_penalty=0.125)
            progressive = SpineRLEnv("fake.py", object(), voluntary_wait_penalty=0.125,
                                    voluntary_wait_penalty_mode="progressive")
            capped_one = SpineRLEnv("fake.py", object(), voluntary_wait_penalty=0.125,
                                   voluntary_wait_penalty_mode="progressive", voluntary_wait_penalty_cap=1)
        self.assertEqual((default.voluntary_wait_penalty, default.voluntary_wait_penalty_mode,
                          default.voluntary_wait_penalty_cap), (0.0, "constant", 10))
        self.assertEqual(default.reward_range, (-1.0, 1.0))
        self.assertEqual(constant.reward_range, (-1.125, 1.0))
        self.assertEqual(progressive.reward_range, (-2.25, 1.0))
        self.assertEqual(capped_one.reward_range, constant.reward_range)


class ProgressiveWaitTransitionTests(unittest.TestCase):
    def environment(self, current_request=None, *, rate=0.0001, cap=10, mode="progressive"):
        environment = fixtures.VoluntaryWaitTransitionTests.environment(self, current_request or object_request(), rate)
        environment.voluntary_wait_penalty_mode = mode
        environment.voluntary_wait_penalty_cap = cap
        return environment

    def next_decision(self, environment, next_request=None):
        environment._episode.messages.put(("decision", next_request or object_request()))

    def wait(self, environment, next_request=None):
        self.next_decision(environment, next_request)
        return environment.step(0)

    def finish(self, environment, reward, *, terminated=True):
        fixtures.VoluntaryWaitTransitionTests.finish(self, environment, reward, terminated=terminated)

    def tracking(self, environment):
        return (deepcopy(environment._voluntary_wait_streaks), environment.voluntary_wait_count,
                environment.episode_wait_penalty_units, environment.episode_wait_penalty,
                environment.episode_training_return)

    def test_cap_ten_actual_streak_continues_and_units_accumulate(self):
        environment = self.environment()
        for streak in range(1, 13):
            _, reward, _, _, info = self.wait(environment)
            self.assertEqual(info["voluntary_wait_streak"], streak)
            self.assertEqual(info["wait_penalty_multiplier"], min(streak, 10))
            self.assertEqual(reward, -0.0001 * min(streak, 10))
            self.assertEqual(info["voluntary_wait_count"], streak)
        self.assertEqual(environment._voluntary_wait_streaks, {"robot": 12})
        self.assertEqual(info["episode_wait_penalty_units"], 75)
        self.assertAlmostEqual(info["episode_wait_penalty"], 0.0075)
        self.assertAlmostEqual(info["episode_training_return"], -0.0075)

    def test_cap_one_has_exact_constant_rewards_and_old_info(self):
        flat = self.environment(mode="constant", cap=10)
        progressive = self.environment(cap=1)
        old_fields = ("base_reward", "wait_penalty", "voluntary_wait_chosen", "voluntary_wait_count",
                      "episode_wait_penalty", "episode_training_return")
        for _ in range(12):
            left, right = self.wait(flat), self.wait(progressive)
            self.assertEqual(left[1:4], right[1:4])
            self.assertEqual({name: left[4][name] for name in old_fields},
                             {name: right[4][name] for name in old_fields})
            self.assertEqual(left[4]["wait_penalty_multiplier"], 1)

    def test_productive_choice_resets_only_current_object(self):
        environment = self.environment(object_request("A"))
        self.wait(environment, object_request("A"))
        self.wait(environment, object_request("A"))
        self.next_decision(environment, object_request("A"))
        _, reward, _, _, productive_info = environment.step(1)
        self.assertEqual(reward, 0.0)
        self.assertEqual(productive_info["voluntary_wait_streak"], 0)
        self.assertEqual(productive_info["wait_penalty_multiplier"], 0)
        self.assertNotIn("A", environment._voluntary_wait_streaks)
        _, _, _, _, resumed = self.wait(environment)
        self.assertEqual(resumed["voluntary_wait_streak"], 1)
        self.assertEqual(resumed["wait_penalty_multiplier"], 1)
        self.assertEqual(resumed["episode_wait_penalty_units"], 4)

    def test_other_object_waits_and_productive_actions_do_not_reset_a_streak(self):
        environment = self.environment(object_request("A"))
        self.assertEqual(self.wait(environment, object_request("B"))[4]["voluntary_wait_streak"], 1)
        self.assertEqual(self.wait(environment, object_request("A"))[4]["voluntary_wait_streak"], 1)
        self.assertEqual(self.wait(environment, object_request("B"))[4]["voluntary_wait_streak"], 2)
        self.next_decision(environment, object_request("A"))
        environment.step(1)  # Only B's sequence resets.
        self.assertEqual(environment._voluntary_wait_streaks, {"A": 2})
        final = self.wait(environment)[4]
        self.assertEqual(final["voluntary_wait_streak"], 3)
        self.assertEqual(final["episode_wait_penalty_units"], 7)

    def test_external_forced_wait_or_all_wait_offer_resets_streak(self):
        for types in (("wait_main_robot",), ("wait_main_robot", "wait_machine")):
            with self.subTest(types=types):
                environment = self.environment()
                self.wait(environment, object_request("robot", *types))
                forced = self.wait(environment, object_request())[4]
                self.assertFalse(forced["voluntary_wait_chosen"])
                self.assertEqual(forced["voluntary_wait_streak"], 0)
                self.assertEqual(forced["wait_penalty_multiplier"], 0)
                self.assertEqual(forced["episode_wait_penalty_units"], 1)
                resumed = self.wait(environment)[4]
                self.assertEqual(resumed["voluntary_wait_streak"], 1)

    def test_masked_alternative_is_ineligible_and_does_not_change_masks_or_candidates(self):
        environment = self.environment()
        self.wait(environment)
        environment._observation["candidates"]["mask"][1] = False
        old_request, old_mask = environment._request, environment.action_masks()
        old_candidates = deepcopy(old_request.candidates)
        info = self.wait(environment)[4]
        self.assertFalse(info["voluntary_wait_chosen"])
        self.assertEqual(info["voluntary_wait_streak"], 0)
        self.assertEqual(environment._voluntary_wait_streaks, {})
        self.assertEqual(old_request.candidates, old_candidates)
        np.testing.assert_array_equal(old_mask, [True, False, False, False, False, False])

    def test_zero_rate_keeps_signed_base_rewards_but_tracks_progressive_diagnostics(self):
        environment = self.environment(rate=0.0)
        for streak in range(1, 13):
            base_reward = -0.0
            environment._request = object_request()
            environment._next_transition = Mock(return_value=({}, base_reward, False, False, {}))
            _, reward, _, _, info = environment.step(0)
            self.assertIs(reward, base_reward)
            self.assertEqual(math.copysign(1, reward), -1)
            self.assertEqual(info["wait_penalty"], 0.0)
            self.assertEqual(info["voluntary_wait_streak"], streak)
        self.assertEqual(info["episode_wait_penalty_units"], 75)
        self.assertEqual(info["voluntary_wait_count"], 12)
        self.assertEqual(info["episode_wait_penalty"], 0.0)

    def test_invalid_actions_and_nonstring_id_leave_new_state_and_answer_queue_untouched(self):
        environment = self.environment()
        self.wait(environment)
        environment._episode.answers.get_nowait()
        before = self.tracking(environment)
        for action in (True, np.bool_(True), 0.1, -1, 5, 6):
            with self.subTest(action=action), self.assertRaises(ValueError):
                environment.step(action)
            self.assertEqual(self.tracking(environment), before)
            self.assertTrue(environment._episode.answers.empty())
        environment._request.observation.current_object_id = 123
        with self.assertRaisesRegex(ValueError, "current_object_id"):
            environment.step(0)
        self.assertEqual(self.tracking(environment), before)
        self.assertTrue(environment._episode.answers.empty())

    def test_nonfinite_prospective_penalty_fails_before_queue_or_counter_mutations(self):
        environment = self.environment(rate=1e308)
        environment._voluntary_wait_streaks["robot"] = 1
        before = self.tracking(environment)
        old_request = environment._request
        with self.assertRaisesRegex(ValueError, "endlich"):
            environment.step(0)
        self.assertEqual(self.tracking(environment), before)
        self.assertEqual(environment._steps, 0)
        self.assertIs(environment._request, old_request)
        self.assertTrue(environment._episode.answers.empty())

    def test_failed_or_missing_transition_does_not_commit_next_streak_or_units(self):
        for kind in ("error", "timeout"):
            with self.subTest(kind=kind):
                environment = self.environment()
                self.wait(environment)
                before = self.tracking(environment)
                if kind == "error":
                    environment._episode.messages.put(("error", "fixture failure"))
                    exception = RuntimeError
                else:
                    exception = TimeoutError
                with patch.dict("os.environ", {"SPINEML_WAIT_SECONDS": "0.001"}):
                    with self.assertRaises(exception):
                        environment.step(0)
                self.assertEqual(self.tracking(environment), before)

    def test_terminal_success_and_limit_include_last_wait_multiplier_and_unchanged_base_cost(self):
        for base_reward, terminated in ((0.5, True), (-1.0, False)):
            with self.subTest(terminated=terminated):
                environment = self.environment()
                self.wait(environment)
                self.finish(environment, base_reward, terminated=terminated)
                _, reward, ended, truncated, info = environment.step(0)
                self.assertEqual(reward, base_reward - 0.0002)
                self.assertEqual((ended, truncated), (terminated, not terminated))
                self.assertEqual(info["base_reward"], base_reward)
                self.assertEqual(info["global_cost"], 2.0)
                self.assertEqual(info["voluntary_wait_streak"], 2)
                self.assertEqual(info["wait_penalty_multiplier"], 2)
                self.assertEqual(info["episode_wait_penalty_units"], 3)
                self.assertAlmostEqual(info["episode_wait_penalty"], 0.0003)
                self.assertAlmostEqual(info["episode_training_return"], base_reward - 0.0003)

    def test_reset_clears_all_object_streaks_and_charged_units(self):
        environment = self.environment(object_request("A"))
        self.wait(environment, object_request("B"))
        self.wait(environment)
        self.assertEqual(environment._voluntary_wait_streaks, {"A": 1, "B": 1})
        environment._stop_episode = Mock()
        environment._next_transition = Mock(return_value=({}, 0.0, False, False, {}))
        with (patch.object(env_module, "_ACTIVE_SIMULATION") as active,
              patch.object(env_module.threading, "Thread", return_value=Mock())):
            active.acquire.return_value = True
            _, info = environment.reset(seed=17)
        self.assertEqual(environment._voluntary_wait_streaks, {})
        for field in ("voluntary_wait_streak", "wait_penalty_multiplier", "episode_wait_penalty_units",
                      "voluntary_wait_count", "episode_wait_penalty", "episode_training_return"):
            self.assertEqual(info[field], 0)
        self.assertEqual(info["voluntary_wait_penalty_mode"], "progressive")
        self.assertEqual(info["voluntary_wait_penalty_cap"], 10)


if __name__ == "__main__":
    unittest.main()
