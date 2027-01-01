"""(1+1)-ES contract tests: fake metrics only, never a simulation run."""

from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
from SpineML.Control.HeuristicPolicy.WeightOptimization.LocalHeuristicWeightOptimizer import (
    LocalHeuristicWeightOptimizer,
)
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import (
    GlobalSimulationEvaluation, GlobalSimulationMetrics, GlobalSimulationWeights,
)


def evaluation():
    return GlobalSimulationEvaluation(
        GlobalSimulationWeights(1, 0, 0, 0, 0, 0),
        {name: 1.0 for name in ("makespan", "total_tardiness", "total_transport_time", "tool_change_time")},
    )


def metrics(cost=1.0, unfinished=0):
    return GlobalSimulationMetrics(makespan=cost, total_tardiness=0,
        unfinished_jobs=unfinished, total_jobs=10, completed_jobs=10 - unfinished)


class FakeRunner:
    def __init__(self, measure=None, *, report_callbacks=True):
        self.measure = measure or (lambda weights, seed, batch:
            metrics(sum(getattr(weights, name) ** 2 for name in LocalHeuristicWeightOptimizer.ACTIVE_WEIGHT_NAMES)
                    + seed / 1000))
        self.report_callbacks = report_callbacks
        self.requests = []
        self.batches = []

    def run_many(self, requests, on_completed=None):
        requests = tuple(requests)
        self.batches.append(requests)
        results = []
        for index, request in enumerate(requests):
            self.requests.append(request)
            result = SimpleNamespace(metrics=self.measure(request.policy_factory.weights,
                request.seed, len(self.batches) - 1))
            results.append(result)
            if self.report_callbacks and on_completed is not None:
                on_completed(index, result)
        return tuple(results)


class Paused(RuntimeError):
    pass


class EvolutionStrategyTests(unittest.TestCase):
    def run_search(self, runner=None, **options):
        runner = runner or FakeRunner()
        checkpoints = []
        optimizer = LocalHeuristicWeightOptimizer(runner, evaluation())
        options.setdefault("iterations", 8)
        options.setdefault("restart_after_no_improvement", 20)
        result = optimizer.optimize_iteratively(HeuristicWeights(), [2, 5],
            checkpoint_callback=lambda state: checkpoints.append(deepcopy(state)), **options)
        return result, checkpoints[-1], runner, checkpoints

    def test_seeded_search_is_reproducible_and_incumbent_is_not_reevaluated(self):
        left, state_left, runner, _ = self.run_search(search_seed=91)
        right, state_right, _, _ = self.run_search(search_seed=91)
        self.assertEqual(left, right)
        self.assertEqual(state_left, state_right)
        self.assertEqual(len(runner.batches), 8)
        self.assertEqual(len(runner.requests), 16)
        self.assertTrue(all(len(batch) == 2 for batch in runner.batches))
        self.assertTrue(all(request.allow_incomplete and request.max_simulation_time == 10000
                            for request in runner.requests))
        self.assertEqual(state_left["iteration"], 9)
        self.assertEqual(state_left["stop_reason"], "budget_exhausted")
        self.assertEqual(state_left["format_version"], 2)
        self.assertEqual(state_left["algorithm"], "one_plus_one_es")

    def test_budget_includes_initial_and_restarts(self):
        _, state, runner, checkpoints = self.run_search(FakeRunner(lambda *args: metrics()),
            iterations=5, restart_after_no_improvement=1, max_restarts=2)
        self.assertEqual(len(runner.batches), 5)
        self.assertEqual(state["restart_count"], 2)
        self.assertEqual(len(state["history"]), 5)
        self.assertEqual(state["no_improvement_count"], 0)
        self.assertEqual(state["step"], 0.1)
        open_kinds = [item["candidate_kind"] for item in checkpoints
                      if item["candidates"] and all(value is None for value in item["seed_metrics"][0])]
        self.assertEqual(open_kinds, ["initial", "mutation", "restart", "mutation", "restart"])

    def test_no_restart_stops_at_stagnation(self):
        _, state, runner, _ = self.run_search(FakeRunner(lambda *args: metrics()),
            iterations=30, restart_after_no_improvement=2, max_restarts=0)
        self.assertEqual(len(runner.batches), 3)
        self.assertEqual(state["stop_reason"], "no_improvement")
        self.assertEqual(state["restart_count"], 0)

    def test_global_best_survives_worse_restart_and_new_parent_can_improve(self):
        costs = [1, 2, 10, 5]
        best, state, runner, _ = self.run_search(
            FakeRunner(lambda weights, seed, batch: metrics(costs[batch])),
            iterations=4, restart_after_no_improvement=1, max_restarts=1)
        self.assertEqual(best.best_mean_global_cost, 1)
        self.assertEqual(state["current_evaluation"]["mean_global_cost"], 5)
        self.assertEqual(state["best_evaluation"]["mean_global_cost"], 1)
        self.assertEqual(state["current_weights"], asdict(runner.batches[3][0].policy_factory.weights))
        self.assertNotEqual(state["current_weights"], state["best_evaluation"]["weights"])
        self.assertAlmostEqual(state["step"], 0.15)
        self.assertEqual(len(best.evaluations), 1)

    def test_sigma_rule_does_not_count_initial_or_restart(self):
        costs = [3, 2, 4, 9]
        _, _, _, checkpoints = self.run_search(FakeRunner(lambda w, s, batch: metrics(costs[batch])),
            iterations=4, restart_after_no_improvement=1, max_restarts=1)
        completed = [item for item in checkpoints if not item["candidates"]]
        self.assertEqual(completed[0]["step"], 0.1)
        self.assertAlmostEqual(completed[1]["step"], 0.1 * 1.5)
        self.assertAlmostEqual(completed[2]["step"], 0.1 * 1.5 * 1.5 ** (-0.25))
        self.assertEqual(completed[3]["step"], 0.1)

    def test_all_21_active_fields_mutate_with_gaussian_and_three_stay_fixed(self):
        initial = replace(HeuristicWeights(), complete_job_weight=0.73,
            wait_action_weight=0.09, wait_defect_job_weight=0.13)
        runner, checkpoints = FakeRunner(lambda *args: metrics()), []
        optimizer = LocalHeuristicWeightOptimizer(runner, evaluation())
        optimizer.optimize_iteratively(initial, [1], iterations=6, initial_local_weight_step_fraction=1,
            restart_after_no_improvement=1, max_restarts=3, search_seed=5,
            checkpoint_callback=lambda state: checkpoints.append(deepcopy(state)))
        self.assertEqual(len(optimizer.ACTIVE_WEIGHT_NAMES), 21)
        self.assertEqual(len(optimizer.FIXED_WEIGHT_NAMES), 3)
        self.assertEqual(len(asdict(initial)), 24)
        self.assertNotIn("deadline_missed_wait_penalty_weight", asdict(initial))
        self.assertNotIn("deadline_missed_wait_penalty_weight", optimizer.ACTIVE_WEIGHT_NAMES)
        rng = random.Random(5)
        expected = asdict(initial)
        expected.update({name: min(1, max(1e-6, expected[name] + rng.gauss(0, 1)))
                         for name in optimizer.ACTIVE_WEIGHT_NAMES})
        self.assertEqual(asdict(runner.batches[1][0].policy_factory.weights), expected)
        for request in runner.requests:
            values = asdict(request.policy_factory.weights)
            self.assertTrue(all(1e-6 <= value <= 1 for value in values.values()))
            for name in optimizer.FIXED_WEIGHT_NAMES:
                self.assertEqual(values[name], getattr(initial, name))
        self.assertTrue(all(1e-6 <= state["step"] <= 1 for state in checkpoints))

    def test_resume_rejects_changes_to_all_three_fixed_weights_at_every_saved_location(self):
        _, _, _, checkpoints = self.run_search(iterations=2)
        template = next(state for state in checkpoints if state["iteration"] == 2 and state["candidates"])
        locations = (("current_weights",), ("candidates", 0), ("current_evaluation", "weights"),
                     ("best_evaluation", "weights"), ("best_memory", 0, "weights"),
                     ("history", 0, "evaluation", "weights"))
        for field in LocalHeuristicWeightOptimizer.FIXED_WEIGHT_NAMES:
            for path in locations:
                with self.subTest(field=field, path=path):
                    saved = json.loads(json.dumps(template))
                    values = saved
                    for part in path:
                        values = values[part]
                    values[field] = 0.99 if values[field] == 1 else values[field] + 0.01
                    runner = FakeRunner()
                    with self.assertRaisesRegex(ValueError, "festes lokales Gewicht"):
                        self.run_search(runner, iterations=2, resume_state=saved)
                    self.assertEqual(runner.requests, [])

    def test_resume_rejects_search_space_with_removed_wait_penalty_without_migration(self):
        _, _, _, checkpoints = self.run_search(iterations=2)
        saved = deepcopy(checkpoints[0])
        saved["settings"]["active_weight_names"].append("deadline_missed_wait_penalty_weight")
        runner = FakeRunner()
        with self.assertRaisesRegex(ValueError, "anderen Suche"):
            self.run_search(runner, iterations=2, resume_state=saved)
        self.assertEqual(runner.requests, [])

    def test_resume_rejects_removed_or_missing_weight_fields_at_every_saved_location(self):
        _, _, _, checkpoints = self.run_search(iterations=2)
        template = next(state for state in checkpoints if state["iteration"] == 2 and state["candidates"])
        locations = (("current_weights",), ("candidates", 0), ("current_evaluation", "weights"),
                     ("best_evaluation", "weights"), ("best_memory", 0, "weights"),
                     ("history", 0, "evaluation", "weights"))
        for change in ("removed_field_present", "current_field_missing"):
            for path in locations:
                with self.subTest(change=change, path=path):
                    saved = json.loads(json.dumps(template))
                    values = saved
                    for part in path:
                        values = values[part]
                    if change == "removed_field_present":
                        values["deadline_missed_wait_penalty_weight"] = 0.2
                    else:
                        values.pop("wait_action_weight")
                    runner = FakeRunner()
                    with self.assertRaises(ValueError):
                        self.run_search(runner, iterations=2, resume_state=saved)
                    self.assertEqual(runner.requests, [])

    def test_resume_partial_seeds_preserves_candidate_rng_and_seed_positions(self):
        options = dict(iterations=10, search_seed=123, restart_after_no_improvement=2, max_restarts=2)
        full_runner, full_checkpoints = FakeRunner(), []
        full = LocalHeuristicWeightOptimizer(full_runner, evaluation()).optimize_iteratively(
            HeuristicWeights(), [3, 5, 7], checkpoint_callback=lambda state: full_checkpoints.append(deepcopy(state)),
            **options)
        partial_runner, saved = FakeRunner(), []

        def pause(state):
            saved.append(json.loads(json.dumps(state, allow_nan=False)))
            if state["iteration"] == 3 and state["seed_metrics"] and sum(
                value is not None for value in state["seed_metrics"][0]) == 1:
                raise Paused()

        with self.assertRaises(Paused):
            LocalHeuristicWeightOptimizer(partial_runner, evaluation()).optimize_iteratively(
                HeuristicWeights(), [3, 5, 7], checkpoint_callback=pause, **options)
        resume_runner, resumed_checkpoints = FakeRunner(), []
        resumed = LocalHeuristicWeightOptimizer(resume_runner, evaluation()).optimize_iteratively(
            HeuristicWeights(), [3, 5, 7], resume_state=saved[-1],
            checkpoint_callback=lambda state: resumed_checkpoints.append(deepcopy(state)), **options)
        self.assertEqual(full, resumed)
        self.assertEqual(full_checkpoints[-1]["history"], resumed_checkpoints[-1]["history"])
        self.assertEqual(full_checkpoints[-1]["rng_state"], resumed_checkpoints[-1]["rng_state"])
        self.assertEqual(len(partial_runner.requests) + len(resume_runner.requests), len(full_runner.requests))
        self.assertEqual([request.seed for request in resume_runner.batches[0]], [5, 7])

    def test_resume_larger_budget_keeps_parent_and_best(self):
        _, saved, _, _ = self.run_search(iterations=3, search_seed=44)
        _, full_state, _, _ = self.run_search(iterations=7, search_seed=44)
        _, resumed, runner, _ = self.run_search(resume_state=saved, iterations=7, search_seed=44)
        self.assertEqual(len(runner.batches), 4)
        self.assertEqual(full_state, resumed)

    def test_every_open_and_completed_checkpoint_resumes_identically_including_restarts(self):
        options = dict(iterations=7, search_seed=29, restart_after_no_improvement=1, max_restarts=3)
        result, final_state, _, checkpoints = self.run_search(FakeRunner(lambda *args: metrics()), **options)
        for saved in checkpoints:
            if saved["finished"]:
                continue
            with self.subTest(iteration=saved["iteration"], candidate_kind=saved["candidate_kind"],
                              pending=saved["seed_metrics"]):
                resumed, state, _, _ = self.run_search(FakeRunner(lambda *args: metrics()),
                    resume_state=saved, **options)
                self.assertEqual(result, resumed)
                self.assertEqual(final_state, state)

    def test_corrupt_rng_checkpoint_is_a_validation_error(self):
        _, _, _, checkpoints = self.run_search(iterations=2)
        saved = deepcopy(checkpoints[0])
        saved["rng_state"] = []
        with self.assertRaisesRegex(ValueError, "Zufallszustand"):
            self.run_search(iterations=2, resume_state=saved)

    def test_progress_has_exactly_one_candidate_each_iteration(self):
        events = []
        self.run_search(iterations=3, progress_callback=lambda *args: events.append(args))
        self.assertEqual(len(events), 6)
        for index in range(3):
            self.assertEqual(events[2 * index], (index + 1, None, 0, 1))
            self.assertEqual(events[2 * index + 1][0::2], (index + 1, 1))
            self.assertEqual(events[2 * index + 1][3], 1)

    def test_unfinished_seed_invalidates_candidate_without_losing_real_metrics(self):
        runner = FakeRunner(lambda weights, seed, batch: metrics(10 + seed, int(batch == 0 and seed == 5)))
        best, state, _, _ = self.run_search(runner, iterations=2, max_restarts=1)
        first = state["history"][0]["evaluation"]
        self.assertFalse(first["valid"])
        self.assertIsNone(first["mean_global_cost"])
        self.assertEqual(first["objective_values"], [12.0, None])
        self.assertEqual(first["metrics_by_seed"][1]["makespan"], 15)
        self.assertEqual(first["metrics_by_seed"][1]["unfinished_jobs"], 1)
        self.assertEqual(first["failure_reason"], "unfinished_jobs")
        self.assertTrue(best.best_evaluation.valid)
        self.assertEqual(state["restart_count"], 1)
        self.assertEqual(state["no_improvement_count"], 0)

    def test_all_invalid_raises_only_after_final_checkpoint_and_consumes_restarts(self):
        runner, saved = FakeRunner(lambda *args: metrics(7, 2)), []
        with self.assertRaisesRegex(ValueError, "Kein gültiger"):
            LocalHeuristicWeightOptimizer(runner, evaluation()).optimize_iteratively(
                HeuristicWeights(), [1], iterations=10, max_restarts=2,
                checkpoint_callback=lambda state: saved.append(deepcopy(state)))
        self.assertEqual(len(runner.batches), 3)
        self.assertTrue(saved[-1]["finished"])
        self.assertEqual(saved[-1]["stop_reason"], "no_valid_parent")
        self.assertEqual(saved[-1]["restart_count"], 2)
        self.assertIsNone(saved[-1]["best_evaluation"])
        self.assertTrue(all(not item["evaluation"]["valid"] for item in saved[-1]["history"]))
        json.dumps(saved[-1], allow_nan=False)

    def test_technical_error_is_not_an_invalid_candidate(self):
        failure = RuntimeError("actual runner failure")

        def fail(*args):
            raise failure

        saved = []
        with self.assertRaises(RuntimeError) as raised:
            LocalHeuristicWeightOptimizer(FakeRunner(fail), evaluation()).optimize_iteratively(
                HeuristicWeights(), [1], checkpoint_callback=lambda state: saved.append(deepcopy(state)))
        self.assertIs(raised.exception, failure)
        self.assertEqual(saved[-1]["history"], [])
        self.assertEqual(saved[-1]["seed_metrics"], [[None]])

    def test_nan_metrics_and_nan_objectives_are_technical_validation_errors(self):
        with self.assertRaisesRegex(ValueError, "endliche"):
            self.run_search(FakeRunner(lambda *args: metrics(math.nan)))
        bad_evaluation = evaluation()
        bad_evaluation.calculate_weighted_sum_of_metrics_relative_to_baseline = lambda metrics: math.nan
        with self.assertRaisesRegex(ValueError, "endliche"):
            LocalHeuristicWeightOptimizer(FakeRunner(), bad_evaluation).optimize_iteratively(
                HeuristicWeights(), [1], iterations=1)

    def test_invalid_inputs_and_old_or_tampered_checkpoint_are_rejected(self):
        optimizer = LocalHeuristicWeightOptimizer(FakeRunner(), evaluation())
        for options in ({"iterations": 0}, {"iterations": True}, {"initial_local_weight_step_fraction": math.nan},
            {"initial_local_weight_step_fraction": 0}, {"restart_after_no_improvement": 0},
            {"max_restarts": -1}, {"max_simulation_time": math.inf}, {"max_simulation_time": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                optimizer.optimize_iteratively(HeuristicWeights(), [1], **options)
        with self.assertRaisesRegex(ValueError, "Format 1"):
            optimizer.optimize_iteratively(HeuristicWeights(), [1], resume_state={"format_version": 1})
        _, saved, _, _ = self.run_search(iterations=2)
        saved["best_evaluation"]["mean_global_cost"] = math.nan
        with self.assertRaisesRegex(ValueError, "endliches JSON"):
            self.run_search(iterations=4, resume_state=saved)

    def test_seeds_must_be_unique_nonempty_nonbool_uint32_integers(self):
        optimizer = LocalHeuristicWeightOptimizer(FakeRunner(), evaluation())
        for seeds in ([], [1, 1], [True], [False], [-1], [2**32], [1.5], ["1"]):
            with self.subTest(seeds=seeds), self.assertRaisesRegex(ValueError, "Seed"):
                optimizer.optimize_iteratively(HeuristicWeights(), seeds, iterations=1)
        optimizer.optimize_iteratively(HeuristicWeights(), [0, 2**32 - 1], iterations=1)

    def test_helpers_choose_only_valid_results_and_support_runners_without_callbacks(self):
        runner = FakeRunner(lambda weights, seed, batch: metrics(1, int(batch == 0)), report_callbacks=False)
        optimizer = LocalHeuristicWeightOptimizer(runner, evaluation())
        initial, other = HeuristicWeights(), replace(HeuristicWeights(), queue_priority_weight=0.2)
        result = optimizer.select_best_local_weight_set_across_seeds([initial, other], [1, 2])
        self.assertEqual(result.best_weights, other)
        self.assertFalse(result.evaluations[0].valid)
        self.assertEqual(len(result.evaluations[0].metrics_by_seed), 2)

    def test_sequential_fallback_sets_and_restores_till_on_success_and_error(self):
        class SequentialRunner:
            till = math.inf

            def __init__(self, failure=None):
                self.failure, self.calls = failure, []

            def run_policy(self, policy, seed, *, allow_incomplete=False):
                self.calls.append((self.till, allow_incomplete, policy.action_evaluator.weights))
                if self.failure:
                    raise self.failure
                return metrics()

        runner = SequentialRunner()
        self.run_search(runner, iterations=2, max_simulation_time=37)
        self.assertEqual(len(runner.calls), 4)
        self.assertTrue(all(till == 37 and allowed for till, allowed, weights in runner.calls))
        self.assertEqual(runner.till, math.inf)
        failure = RuntimeError("sequential failure")
        runner = SequentialRunner(failure)
        with self.assertRaises(RuntimeError) as raised:
            self.run_search(runner, iterations=2)
        self.assertIs(raised.exception, failure)
        self.assertEqual(runner.till, math.inf)


if __name__ == "__main__":
    unittest.main()
