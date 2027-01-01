"""Wait masking and 1-EDD scores without an extra deadline deduction.

These tests build only small observations and call the existing evaluator and
selector. They never import a factory, run a simulation, or load a neural model.
"""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from SpineML.Control.HeuristicPolicy.HeuristicActionSelector import HeuristicActionSelector
from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
from SpineML.Control.HeuristicPolicy.LocalHeuristicActionEvaluator import LocalHeuristicActionEvaluator
from SpineML.SimulationInterface.PolicyInterface import PolicyObservation


class RouteStub:
    def calculate_operation_sequences(self, target_product, model):
        return [("rough", "finish"), ("direct",)]


def observation(*, current_time=0.0, deadline=18.0, object_type="order_job", defect=False,
                include_deadline=True, with_carried_job=True):
    state = {"object_type": object_type, "general_state": "defect" if defect else "intact",
             "time": current_time, "target_product_type_id": "finished A"}
    if object_type == "order_job":
        if include_deadline:
            state["latest_end_time"] = deadline
    elif with_carried_job:
        state["current_job_summary"] = {"latest_end_time": deadline} if include_deadline else {}
    snapshot = {
        "time": current_time,
        "simulation_object_states_by_id": {"current": state},
        "configuration_model": {"operations_by_id": {
            "rough": {"duration": 4.0}, "finish": {"duration": 4.0},
            "direct": {"duration": 14.0},
        }},
    }
    return PolicyObservation(snapshot, "current")


WAIT_JOB = {"action_type": "wait_job", "payload": {}}
RELEASE_JOB = {"action_type": "release_job", "payload": {"released": True, "release_time": 0.0}}
WAIT_TYPES = ("wait_job", "wait_main_robot", "wait_corridor_arm_robot", "wait_machine")


def fixed_rng(draw=0.99):
    rng = mock.Mock()
    rng.random.return_value = draw
    rng.choice.side_effect = lambda choices: choices[0]
    return rng


def scored_action(action_type, score, label):
    return {"action_type": action_type, "payload": {"score": score, "label": label}}


def score_evaluator():
    evaluator = mock.Mock()
    evaluator.evaluate_action.side_effect = lambda action, obs: action["payload"]["score"]
    return evaluator


class WaitMaskTests(unittest.TestCase):
    def select(self, actions, *, evaluator=None, draw=0.99, obs=None):
        rng = fixed_rng(draw)
        evaluator = score_evaluator() if evaluator is None else evaluator
        decision = HeuristicActionSelector(rng=rng).select_action(
            actions, evaluator=evaluator,
            observation=observation() if obs is None else obs, target_id="current")
        return decision, evaluator, rng

    def test_all_wait_types_are_masked_in_both_selection_branches(self):
        # A tie, a much larger wait score, and a negative productive score
        # must all behave identically: eligibility is not decided by the score.
        for wait_type in WAIT_TYPES:
            for wait_score, productive_score in ((0.8, 0.8), (100.0, 0.1), (0.0, -0.5)):
                for draw in (0.99, 0.0):
                    with self.subTest(wait_type=wait_type, scores=(wait_score, productive_score), draw=draw):
                        wait = scored_action(wait_type, wait_score, "wait")
                        productive = scored_action("release_job", productive_score, "productive")
                        decision, evaluator, _ = self.select([wait, productive], draw=draw)
                        self.assertEqual(decision.actions[0].action_type, "release_job")
                        self.assertIs(decision.actions[0].payload, productive["payload"])
                        self.assertEqual(evaluator.evaluate_action.call_count, 1)
                        self.assertIs(evaluator.evaluate_action.call_args.args[0], productive)

    def test_masked_wait_is_never_evaluated(self):
        evaluator = mock.Mock()

        def productive_only(action, obs):
            if action["action_type"].startswith("wait_"):
                raise AssertionError("Masked wait must not reach the evaluator")
            return -1.0

        evaluator.evaluate_action.side_effect = productive_only
        actions = [scored_action(kind, 100, kind) for kind in WAIT_TYPES]
        actions.insert(2, RELEASE_JOB)
        decision, _, _ = self.select(actions, evaluator=evaluator)
        self.assertEqual(decision.actions[0].action_type, "release_job")
        evaluator.evaluate_action.assert_called_once()

    def test_only_wait_actions_remain_available_and_keep_their_scores(self):
        for wait_type in WAIT_TYPES:
            for draw in (0.99, 0.0):
                with self.subTest(wait_type=wait_type, draw=draw):
                    wait = scored_action(wait_type, 0.7, wait_type)
                    decision, evaluator, _ = self.select([wait], draw=draw)
                    self.assertEqual(decision.actions[0].action_type, wait_type)
                    self.assertIs(decision.actions[0].payload, wait["payload"])
                    evaluator.evaluate_action.assert_called_once()
        first = scored_action("wait_job", 0.3, "first")
        best = scored_action("wait_job", 0.7, "best")
        decision, evaluator, _ = self.select([first, best])
        self.assertIs(decision.actions[0].payload, best["payload"])
        self.assertEqual(evaluator.evaluate_action.call_count, 2)

    def test_empty_list_returns_empty_decision_without_evaluation_or_randomness(self):
        decision, evaluator, rng = self.select([])
        self.assertEqual(decision.actions, [])
        evaluator.evaluate_action.assert_not_called()
        rng.random.assert_not_called()
        rng.choice.assert_not_called()

    def test_original_action_list_order_and_payloads_are_unchanged(self):
        first = scored_action("pick_main_robot_job", 0.2, "first")
        second = scored_action("place_main_robot_job", 0.8, "second")
        actions = [scored_action("wait_main_robot", 1, "wait1"), first,
                   scored_action("wait_main_robot", 1, "wait2"), second]
        before = deepcopy(actions)
        action_ids = [id(action) for action in actions]
        payload_ids = [id(action["payload"]) for action in actions]
        decision, evaluator, _ = self.select(actions)
        self.assertEqual(actions, before)
        self.assertEqual([id(action) for action in actions], action_ids)
        self.assertEqual([id(action["payload"]) for action in actions], payload_ids)
        self.assertIs(decision.actions[0].payload, second["payload"])
        self.assertEqual([call.args[0] for call in evaluator.evaluate_action.call_args_list], [first, second])

    def test_non_wait_ranking_and_tie_choices_are_unchanged(self):
        low = scored_action("pick_main_robot_job", -0.4, "low")
        best1 = scored_action("place_main_robot_job", 0.7, "best1")
        best2 = scored_action("complete_job", 0.7, "best2")
        actions = [low, best1, best2]
        decision, evaluator, rng = self.select(actions)
        self.assertIs(decision.actions[0].payload, best1["payload"])
        self.assertEqual([call.args[0] for call in evaluator.evaluate_action.call_args_list], actions)
        self.assertEqual(rng.choice.call_args.args[0], [best1, best2])

    def test_near_best_productive_exploration_still_works(self):
        best = scored_action("pick_main_robot_job", 0.80, "best")
        near = scored_action("place_main_robot_job", 0.77, "near")
        low = scored_action("complete_job", 0.70, "low")
        for with_wait in (False, True):
            with self.subTest(with_wait=with_wait):
                actions = [best, near, low]
                if with_wait:
                    actions.insert(0, scored_action("wait_main_robot", 1.0, "wait"))
                decision, _, rng = self.select(actions, draw=0.0)
                self.assertIs(decision.actions[0].payload, near["payload"])
                self.assertEqual(rng.choice.call_args.args[0], [near])

    def test_defect_wait_is_masked_when_recovery_action_exists(self):
        evaluator = LocalHeuristicActionEvaluator(HeuristicWeights())
        obs = observation(defect=True)
        alternative = {"action_type": "downgrade_product", "payload": {}}
        self.assertGreater(evaluator.evaluate_action(WAIT_JOB, obs),
                           evaluator.evaluate_action(alternative, obs))
        for draw in (0.99, 0.0):
            with self.subTest(draw=draw):
                decision, _, _ = self.select([WAIT_JOB, alternative], evaluator=evaluator, draw=draw, obs=obs)
                self.assertEqual(decision.actions[0].action_type, "downgrade_product")


class OrdinaryWaitScoreTests(unittest.TestCase):
    def setUp(self):
        self.weights = HeuristicWeights()
        self.evaluator = LocalHeuristicActionEvaluator(self.weights, RouteStub())

    def test_example2_release_is_selected_even_though_its_score_is_below_wait(self):
        # Example 2's A routes have configured durations 8 and 14: mean 11.
        # At time 0 / deadline 18, 1-EDD still gives waiting about 0.974,
        # exceeding every positive weighted average of EDD and 1/(1+11).
        for release_weights in ((0.7, 0.3), (0.1676387626586635, 0.3982812927262505)):
            with self.subTest(release_weights=release_weights):
                weights = replace(self.weights, release_edd_weight=release_weights[0],
                                  release_average_route_duration_weight=release_weights[1])
                evaluator = LocalHeuristicActionEvaluator(weights, RouteStub())
                obs = observation()
                edd = 0.5 / 19
                expected_release = (release_weights[0] * edd + release_weights[1] / 12) / sum(release_weights)
                release = evaluator.evaluate_action(RELEASE_JOB, obs)
                waiting = evaluator.evaluate_action(WAIT_JOB, obs)
                self.assertAlmostEqual(release, expected_release)
                self.assertAlmostEqual(waiting, 1 - edd)
                self.assertLess(release, waiting)
                for draw in (0.99, 0.0):
                    selector = HeuristicActionSelector(rng=fixed_rng(draw))
                    decision = selector.select_action([WAIT_JOB, RELEASE_JOB], evaluator=evaluator,
                        observation=obs, target_id="current")
                    self.assertEqual(decision.actions[0].action_type, "release_job")

    def test_ordinary_wait_keeps_one_minus_edd_for_all_object_types_and_deadlines(self):
        types = (("order_job", "wait_job"), ("main_robot", "wait_main_robot"),
                 ("corridor_arm_robot", "wait_corridor_arm_robot"), ("machine", "wait_machine"))
        for object_type, action_type in types:
            for deadline in (18.0, 0.0, -18.0, float("inf"), float("-inf")):
                with self.subTest(object_type=object_type, deadline=deadline):
                    obs = observation(object_type=object_type, deadline=deadline)
                    action = {"action_type": action_type, "payload": {}}
                    expected = 1 - self.evaluator.calculate_edd_priority(deadline, 0)
                    self.assertAlmostEqual(self.evaluator.evaluate_action(action, obs), expected)

    def test_absent_job_and_absent_deadline_keep_default_wait_score(self):
        for object_type in ("order_job", "main_robot", "corridor_arm_robot", "machine"):
            for with_job in (False, True):
                with self.subTest(object_type=object_type, with_job=with_job):
                    obs = observation(object_type=object_type, include_deadline=False,
                                      with_carried_job=with_job)
                    self.assertAlmostEqual(self.evaluator.evaluate_wait_action(obs), 0.01)

    def test_explicit_none_deadline_keeps_default_wait_score(self):
        for object_type in ("order_job", "main_robot", "corridor_arm_robot", "machine"):
            with self.subTest(object_type=object_type):
                obs = observation(object_type=object_type, deadline=None)
                self.assertAlmostEqual(self.evaluator.evaluate_wait_action(obs), 0.01)

    def test_single_term_weights_do_not_change_wait_or_complete_scores(self):
        obs = observation()
        for weight in (1e-6, 0.1, 1.0):
            with self.subTest(weight=weight):
                evaluator = LocalHeuristicActionEvaluator(replace(self.weights,
                    wait_action_weight=weight, complete_job_weight=weight), RouteStub())
                self.assertAlmostEqual(evaluator.evaluate_action(WAIT_JOB, obs),
                                       1 - evaluator.calculate_edd_priority(18, 0))
                self.assertEqual(evaluator.evaluate_action({"action_type": "complete_job", "payload": {}}, obs), 1.0)

class DefectWaitScoreTests(unittest.TestCase):
    def test_defect_wait_is_one_minus_edd_without_deadline_deduction(self):
        weights = HeuristicWeights()
        evaluator = LocalHeuristicActionEvaluator(weights)
        # Explicit expected values make an additional hidden penalty fail,
        # both exactly at the deadline and after it.
        for now, expected in ((0.0, 1 - 0.5 / 19), (18.0, 0.5),
                              (19.0, 0.25), (100.0, 0.5 / 83)):
            with self.subTest(now=now):
                obs = observation(current_time=now, defect=True)
                edd = evaluator.calculate_edd_priority(18.0, now)
                self.assertAlmostEqual(expected, 1 - edd)
                self.assertAlmostEqual(evaluator.evaluate_action(WAIT_JOB, obs), expected)
                self.assertGreaterEqual(expected, 0)

    def test_defect_wait_has_no_extra_score_jump_at_deadline(self):
        evaluator = LocalHeuristicActionEvaluator(HeuristicWeights())
        immediately_before = evaluator.evaluate_action(
            WAIT_JOB, observation(current_time=17.999, defect=True))
        at_deadline = evaluator.evaluate_action(
            WAIT_JOB, observation(current_time=18.0, defect=True))
        self.assertAlmostEqual(at_deadline, 0.5)
        self.assertLess(immediately_before - at_deadline, 0.001)

    def test_defect_single_term_weight_still_cancels_after_deadline(self):
        for weight in (1e-6, 0.2, 1.0):
            with self.subTest(weight=weight):
                weights = replace(HeuristicWeights(), wait_defect_job_weight=weight)
                evaluator = LocalHeuristicActionEvaluator(weights)
                obs = observation(current_time=20.0, defect=True)
                expected = 1 - evaluator.calculate_edd_priority(18, 20)
                self.assertAlmostEqual(evaluator.evaluate_action(WAIT_JOB, obs), expected)


if __name__ == "__main__":
    unittest.main()
