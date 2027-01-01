"""Web settings, baseline and ES persistence without starting a simulation."""

from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from apps import web_app
from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
from SpineML.Control.HeuristicPolicy.WeightOptimization.LocalHeuristicWeightOptimizer import WeightEvaluation
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics


def metrics(*, unfinished=0):
    return GlobalSimulationMetrics(
        makespan=10.0, total_tardiness=2.0, total_transport_time=3.0,
        tool_change_time=1.0, total_jobs=2, completed_jobs=2-unfinished,
        unfinished_jobs=unfinished,
    )


class WebSettingsTests(unittest.TestCase):
    def test_defaults_are_independent_and_use_candidate_budget(self):
        settings = web_app.default_optimization_settings()
        self.assertEqual(settings["iterations"], 50)
        self.assertEqual(settings["max_restarts"], 3)
        self.assertEqual(settings["max_simulation_time"], 10000)
        self.assertNotIn("exploration_candidates", settings)
        self.assertNotIn("stop_after_no_improvement", settings)
        settings["seeds"].append(99)
        self.assertEqual(web_app.default_optimization_settings()["seeds"], [1, 2])

    def test_invalid_settings_are_rejected_before_start(self):
        invalid = [
            {"iterations": 0}, {"iterations": True}, {"max_restarts": -1},
            {"max_restarts": True}, {"restart_after_no_improvement": 0},
            {"initial_weight_step": 1e-7}, {"initial_weight_step": float("nan")},
            {"initial_weight_step": 1.1}, {"max_simulation_time": float("inf")},
            {"max_simulation_time": 0}, {"max_simulation_time": True},
            {"seeds": []}, {"seeds": [1, 1]}, {"search_seed": -1},
            {"exploration_candidates": 3},
        ]
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                web_app.validate_optimization_settings(values)
        values = web_app.validate_optimization_settings({"max_restarts": 0, "initial_weight_step": 1e-6})
        self.assertEqual(values["max_restarts"], 0)
        self.assertEqual(values["initial_weight_step"], 1e-6)


class WebPersistenceTests(unittest.TestCase):
    def state(self):
        state = web_app._empty_optimization_state()
        state.update(settings=web_app.default_optimization_settings(),
                     configuration={"algorithm": "one_plus_one_es"},
                     started_at=0, started_at_utc="test", running=True)
        return state

    def test_pending_last_seed_is_counted_even_before_history_update(self):
        completed = {"evaluation": {"metrics_by_seed": [{}, {}]}}
        self.assertEqual(web_app._saved_search_runs(None), 0)
        for row, expected in (([None, None], 2), ([{}, None], 3), ([{}, {}], 4)):
            state = {"history": [completed], "seed_metrics": [row]}
            self.assertEqual(web_app._saved_search_runs(state), expected)

    def test_all_invalid_report_has_null_cost_and_no_best_weights(self):
        state = self.state()
        evaluation = WeightEvaluation(HeuristicWeights(), (None,), None,
            (metrics(unfinished=1),), False, "unfinished")
        state["candidate_evaluations"] = [{"iteration": 1, "candidate": 1, "evaluation": evaluation}]
        with tempfile.TemporaryDirectory() as folder:
            state["artifact_directory"] = folder
            with mock.patch.object(web_app.time, "perf_counter", return_value=3):
                web_app._save_optimization_progress(state)
            report = json.loads((Path(folder) / "optimization_report.json").read_text(encoding="utf-8"))
            self.assertIsNone(report["optimization_result"])
            history = report["run_report"]["results"]["candidate_evaluations"]
            self.assertIsNone(history[0]["evaluation"]["mean_global_cost"])
            self.assertFalse((Path(folder) / "heuristic_weights.json").exists())
            checkpoint = json.loads((Path(folder) / "optimization_checkpoint.json").read_text(encoding="utf-8"))
            self.assertEqual(checkpoint["format_version"], 2)
            self.assertEqual(report["run_report"]["simulation_count"], 1)

    def test_partial_report_best_ignores_invalid_and_merges_checkpoint_history(self):
        state = self.state()
        valid = WeightEvaluation(HeuristicWeights(), (5.0, 7.0), 6.0, (metrics(), metrics()))
        invalid = WeightEvaluation(HeuristicWeights(), (None, None), None,
                                  (metrics(unfinished=1), metrics()), False, "unfinished")
        state["search_state"] = {
            "history": [
                {"iteration": 1, "candidate": 1, "evaluation": asdict(valid)},
                {"iteration": 2, "candidate": 1, "evaluation": asdict(invalid)},
            ],
            "seed_metrics": [[asdict(metrics()), None]],
        }
        state["candidate_evaluations"] = [{"iteration": 2, "candidate": 1, "evaluation": invalid}]
        # Checkpoint history must be preserved while older display rows are
        # still being restored. A repeated display row must not be duplicated.
        with mock.patch.object(web_app.time, "perf_counter", return_value=2):
            web_app._save_optimization_progress(state)
        report = state["run_report"]
        self.assertEqual(report["results"]["optimization_result"]["best_mean_global_cost"], 6)
        self.assertEqual(len(report["results"]["candidate_evaluations"]), 2)
        self.assertEqual(report["simulation_count"], 5)
        json.dumps(report, allow_nan=False)

    def test_baseline_requests_have_finite_limit_and_require_completion(self):
        state = self.state()
        requests_seen = []

        def run_many(requests, on_completed):
            requests_seen.extend(requests)
            results = [SimpleNamespace(metrics=metrics()) for _ in requests]
            for index, result in enumerate(results):
                on_completed(index, result)
            return results

        optimizer = SimpleNamespace(simulation_runner=SimpleNamespace(run_many=run_many),
                                    global_evaluation=web_app._global_evaluation())
        with mock.patch.object(web_app, "_save_optimization_progress"):
            web_app._collect_baseline_metrics(state, optimizer, seeds=[1, 2])
        self.assertEqual([request.seed for request in requests_seen], [1, 2])
        self.assertTrue(all(request.max_simulation_time == 10000 and not request.allow_incomplete
                            for request in requests_seen))
        self.assertEqual(state["baseline_reference_values"]["makespan"], 10)

        state = self.state()
        def incomplete(requests, on_completed):
            on_completed(0, SimpleNamespace(metrics=metrics(unfinished=1)))
        optimizer.simulation_runner.run_many = incomplete
        with mock.patch.object(web_app, "_save_optimization_progress"), self.assertRaises(RuntimeError):
            web_app._collect_baseline_metrics(state, optimizer, seeds=[1])
        self.assertEqual(state["baseline_seed_metrics"], {})
        self.assertEqual(state["baseline_reference_values"], {})

    def test_chart_keeps_invalid_gap_and_best_so_far(self):
        target = mock.Mock()
        web_app.global_costs_per_candidate([12.0, None, 10.0, 11.0], container=target)
        spec = target.altair_chart.call_args.args[0].to_dict()
        rows = [row for dataset in spec["datasets"].values() for row in dataset]
        costs = [row["Cost"] for row in rows if row["Curve"] == "Mean global cost"]
        best = [row["Cost"] for row in rows if row["Curve"] == "Best so far"]
        self.assertEqual(costs, [12, None, 10, 11])
        self.assertEqual(best, [12, 12, 10, 10])
        json.dumps(spec, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
