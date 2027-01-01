"""Saved ES state and reports are read without importing a factory or simulating."""

from copy import deepcopy
from dataclasses import asdict, fields
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from apps._internal.optimization import optimization_export, optimization_resume
from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics


class SavedEsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.model = self.root / "factory.py"
        # Executing/importing this factory would make every test fail.
        self.model.write_text("raise AssertionError('Do not instantiate a factory')\n", encoding="utf-8")
        source = self.root / "sources/SpineML/evaluation.py"
        source.parent.mkdir(parents=True)
        source.write_text("EVALUATION_VERSION = 1\n", encoding="utf-8")
        self.source = source
        self.path = self.root / "rl_runs/optimization/saved/optimization_report.json"
        self.path.parent.mkdir(parents=True)
        self.settings = {"max_workers": 2, "seeds": [7, 11], "iterations": 3,
                         "initial_weight_step": 0.1, "restart_after_no_improvement": 2,
                         "max_restarts": 1, "max_simulation_time": 10000.0, "search_seed": 4}
        self.weights = asdict(HeuristicWeights())
        self.references = {"makespan": 10.0, "total_tardiness": 2.0,
                           "total_transport_time": 3.0, "tool_change_time": 1.0}
        self.metrics = asdict(GlobalSimulationMetrics(makespan=10.0, total_tardiness=2.0,
                              total_transport_time=3.0, tool_change_time=1.0,
                              total_jobs=10, completed_jobs=10, intact_jobs=9, scrap_job_count=1))
        self.configuration = {**deepcopy(self.settings), "algorithm": "one_plus_one_es",
                              "model_sha256": hashlib.sha256(self.model.read_bytes()).hexdigest(),
                              "initial_weights": deepcopy(self.weights), "global_weights": {"makespan": 1.0},
                              "evaluation_source_version": 1,
                              "evaluation_source_hashes": optimization_resume.simulation_evaluation_hashes(self.root)}
        evaluation = self.evaluation()
        fixed = {"seeds": self.settings["seeds"], "initial_weights": self.weights,
                 "initial_step": 0.1, "restart_after_no_improvement": 2,
                 "max_restarts": 1, "max_simulation_time": 10000.0, "search_seed": 4,
                 "global_weights": self.configuration["global_weights"],
                 "baseline_reference_values": self.references,
                 "active_weight_names": [item.name for item in fields(HeuristicWeights)
                                         if item.name not in {"complete_job_weight", "wait_action_weight",
                                                              "wait_defect_job_weight"}]}
        self.state = {"format_version": 2, "algorithm": "one_plus_one_es", "settings": fixed,
                      "iteration": 2, "target_iterations": 3, "current_weights": self.weights,
                      "current_evaluation": evaluation, "step": 0.1, "best_evaluation": evaluation,
                      "best_memory": [evaluation], "restart_count": 0, "no_improvement_count": 0,
                      "candidates": [self.weights], "seed_metrics": [[self.metrics, None]],
                      "history": [{"iteration": 1, "candidate": 1, "evaluation": evaluation}],
                      "rng_state": random.Random(4).getstate(), "finished": False,
                      "stop_reason": None, "candidate_kind": "mutation"}
        self.result = {"best_weights": self.weights, "best_mean_global_cost": 1.5,
                       "best_evaluation": evaluation, "evaluations": [evaluation]}
        self.report = {"status": "paused", "configuration": deepcopy(self.configuration),
                       "max_workers": 2, "execution_mode": "parallel", "elapsed_seconds": 4.0,
                       "phase_seconds": {"search": 3.0}, "simulation_count": 5,
                       "results": {"baseline_metrics": [self.metrics, self.metrics],
                                   "baseline_reference_values": self.references,
                                   "candidate_evaluations": self.state["history"],
                                   "optimization_result": self.result}}
        self.payload = {"format_version": 1, "artifact_type": "heuristic_optimization",
                        "provenance": {"configuration": deepcopy(self.configuration)},
                        "run_report": self.report, "optimization_result": self.result}
        self.checkpoint = {"format_version": 2, "configuration": deepcopy(self.configuration),
                           "settings": deepcopy(self.settings), "baseline_metrics": [self.metrics, self.metrics],
                           "baseline_seed_metrics": {"7": self.metrics, "11": self.metrics},
                           "baseline_reference_values": self.references, "search_state": self.state,
                           "started_at_utc": "2027-01-01T10:00:00+00:00", "elapsed_seconds": 4.0}
        self.write_saved()

    def evaluation(self, valid=True):
        return {"weights": deepcopy(self.weights), "objective_values": [1.0, 2.0] if valid else None,
                "mean_global_cost": 1.5 if valid else None,
                "metrics_by_seed": [deepcopy(self.metrics), deepcopy(self.metrics)],
                "valid": valid, "failure_reason": None if valid else "unfinished_jobs"}

    def write_saved(self):
        self.path.write_text(json.dumps(self.payload, allow_nan=False), encoding="utf-8")
        self.path.with_name("optimization_checkpoint.json").write_text(
            json.dumps(self.checkpoint, allow_nan=False), encoding="utf-8")

    def read(self, **kwargs):
        return optimization_resume.read_optimization_resume(self.path, self.model, project_root=self.root,
                    global_weights=self.configuration["global_weights"], **kwargs)

    def status(self, **kwargs):
        return optimization_resume.optimization_resume_status(self.path, self.model,
                                                              project_root=self.root, **kwargs)

    def test_partial_seed_resume_preserves_exact_state_and_optional_extra_budget(self):
        before = self.path.with_name("optimization_checkpoint.json").read_bytes()
        resumed = self.read(additional_iterations=0)
        self.assertEqual(resumed["mode"], "resume")
        self.assertEqual(resumed["resume_state"], json.loads(json.dumps(self.state)))
        self.assertEqual(resumed["history"], self.state["history"])
        self.assertEqual(resumed["settings"]["iterations"], 3)
        extended = self.read(additional_iterations=5)
        self.assertEqual(extended["settings"]["iterations"], 8)
        self.assertEqual(extended["resume_state"]["iteration"], 2)
        self.assertEqual(before, self.path.with_name("optimization_checkpoint.json").read_bytes())

    def test_budget_exhaustion_needs_explicit_positive_extra_evaluations(self):
        self.state.update(iteration=4, candidates=[], seed_metrics=[], finished=True,
                          stop_reason="budget_exhausted")
        self.state["history"] = [{"iteration": number, "candidate": 1, "evaluation": self.evaluation()}
                                 for number in range(1, 4)]
        self.write_saved()
        self.assertFalse(self.status()["can_resume"])
        self.assertIn("Kandidatenbewertungen", self.status()["reason"])
        resumed = self.read(additional_iterations=2)
        self.assertEqual(resumed["settings"]["iterations"], 5)
        self.assertEqual(resumed["resume_state"]["iteration"], 4)
        self.assertTrue(resumed["resume_state"]["finished"])

    def test_terminal_stagnation_never_silently_starts_new_rounds(self):
        for reason in ("no_improvement", "no_valid_parent", "stagnation"):
            with self.subTest(reason=reason):
                self.state.update(finished=True, stop_reason=reason)
                self.write_saved()
                status = self.status(additional_iterations=10)
                self.assertFalse(status["can_resume"])
                self.assertIn("Neustartgrenze", status["reason"])

    def test_new_preparation_checkpoint_can_reuse_recorded_baseline_seeds(self):
        self.checkpoint["search_state"] = None
        self.checkpoint["baseline_metrics"] = []
        self.report["results"]["baseline_metrics"] = []
        self.write_saved()
        resumed = self.read(additional_iterations=2)
        self.assertEqual(resumed["mode"], "preparation")
        self.assertIsNone(resumed["resume_state"])
        self.assertEqual(resumed["settings"]["iterations"], 5)
        self.assertEqual(resumed["baseline_seed_metrics"], {"7": self.metrics, "11": self.metrics})

    def test_legacy_checkpoint_is_not_reinterpreted_as_es_but_result_is_listed(self):
        self.checkpoint["format_version"] = 1
        self.configuration.pop("algorithm")
        self.report["configuration"].pop("algorithm")
        self.payload["provenance"]["configuration"].pop("algorithm")
        self.write_saved()
        status = self.status(additional_iterations=10)
        self.assertFalse(status["can_resume"])
        self.assertIn("Format 2", status["reason"])
        rows = optimization_export.list_optimization_results(self.model, project_root=self.root)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["result"]["best_weights"], self.weights)
        self.assertEqual(rows[0]["costs"], [1.5])
        exported = optimization_export.weights_export({"result": self.result})
        self.assertEqual(exported["best_weights"], self.weights)

    def test_state_version_algorithm_settings_reference_and_budget_mismatches_are_rejected(self):
        original = deepcopy(self.state)
        changes = [lambda: self.state.update(format_version=1),
                   lambda: self.state.update(algorithm="coordinate_search"),
                   lambda: self.state["settings"].update(initial_step=0.2),
                   lambda: self.state["settings"].update(max_simulation_time=20000),
                   lambda: self.state["settings"].update(active_weight_names=[]),
                   lambda: self.state["settings"].update(baseline_reference_values={"makespan": 100}),
                   lambda: self.state.update(iteration=99),
                   lambda: self.state.update(history=[]),
                   lambda: self.state.update(rng_state=[]),
                   lambda: self.state.update(seed_metrics=[[None]]),
                   lambda: self.state.update(restart_count=2),
                   lambda: self.state.update(current_weights={"complete_job_weight": 1.0})]
        for change in changes:
            self.state.clear()
            self.state.update(deepcopy(original))
            change()
            self.write_saved()
            self.assertFalse(self.status()["can_resume"])

    def test_resume_uses_24_saved_fields_21_search_fields_and_three_fixed_weights(self):
        self.assertEqual(len(self.weights), 24)
        self.assertNotIn("deadline_missed_wait_penalty_weight", self.weights)
        self.assertEqual(len(self.state["settings"]["active_weight_names"]), 21)
        self.assertEqual(optimization_resume._FIXED_WEIGHT_NAMES,
                         {"complete_job_weight", "wait_action_weight", "wait_defect_job_weight"})
        self.assertTrue(self.status()["can_resume"])
        self.state["settings"]["active_weight_names"].append("deadline_missed_wait_penalty_weight")
        self.write_saved()
        self.assertFalse(self.status()["can_resume"])

    def test_resume_rejects_fixed_weight_changes_in_parent_candidate_and_all_evaluations(self):
        template = json.loads(json.dumps(self.state))
        locations = (("current_weights",), ("candidates", 0), ("current_evaluation", "weights"),
                     ("best_evaluation", "weights"), ("best_memory", 0, "weights"),
                     ("history", 0, "evaluation", "weights"))
        for field in optimization_resume._FIXED_WEIGHT_NAMES:
            for path in locations:
                with self.subTest(field=field, path=path):
                    # The JSON round trip intentionally removes the fixture's
                    # shared references, so only this one location is altered.
                    self.state = json.loads(json.dumps(template))
                    self.checkpoint["search_state"] = self.state
                    values = self.state
                    for part in path:
                        values = values[part]
                    values[field] = 0.99 if values[field] == 1 else values[field] + 0.01
                    self.write_saved()
                    status = self.status()
                    self.assertFalse(status["can_resume"])
                    self.assertIn("festes lokales Gewicht", status["reason"])

    def test_resume_rejects_removed_or_missing_weight_fields_at_every_saved_location(self):
        template = json.loads(json.dumps(self.state))
        locations = (("current_weights",), ("candidates", 0), ("current_evaluation", "weights"),
                     ("best_evaluation", "weights"), ("best_memory", 0, "weights"),
                     ("history", 0, "evaluation", "weights"))
        for change in ("removed_field_present", "current_field_missing"):
            for path in locations:
                with self.subTest(change=change, path=path):
                    self.state = json.loads(json.dumps(template))
                    self.checkpoint["search_state"] = self.state
                    values = self.state
                    for part in path:
                        values = values[part]
                    if change == "removed_field_present":
                        values["deadline_missed_wait_penalty_weight"] = 0.2
                    else:
                        values.pop("wait_action_weight")
                    self.write_saved()
                    status = self.status()
                    self.assertFalse(status["can_resume"])
                    self.assertIn("gültigen ES-Gewichtssatz", status["reason"])

    def test_factory_global_weights_and_source_fingerprints_are_strict(self):
        self.assertFalse(self.status(global_weights={"makespan": 2.0})["can_resume"])
        self.source.write_text("EVALUATION_VERSION = 2\n", encoding="utf-8")
        self.assertIn("Bewertungslogik", self.status()["reason"])
        self.model.write_text("raise AssertionError('A changed factory')\n", encoding="utf-8")
        self.assertIn("Fabrik", self.status()["reason"])

    def test_best_memory_must_end_at_best_and_contain_only_strict_valid_improvements(self):
        best = self.evaluation()
        invalid = self.evaluation(valid=False)
        higher = {**deepcopy(best), "mean_global_cost": 2.0}
        lower = {**deepcopy(best), "mean_global_cost": 1.0}
        cases = [("missing", [], best),
                 ("wrong_end", [higher], best),
                 ("equal_cost", [deepcopy(best), deepcopy(best)], best),
                 ("increasing_cost", [lower, best], best),
                 ("invalid", [invalid], invalid)]
        for label, memory, saved_best in cases:
            with self.subTest(label=label):
                self.state["best_memory"] = memory
                self.state["best_evaluation"] = saved_best
                self.write_saved()
                status = self.status()
                self.assertFalse(status["can_resume"])
                self.assertIn("Memory", status["reason"])
        self.state["best_memory"] = [higher, best]
        self.state["best_evaluation"] = best
        self.write_saved()
        self.assertTrue(self.status()["can_resume"])

    def test_parent_evaluation_must_belong_to_current_weights(self):
        changed = deepcopy(self.state["current_weights"])
        changed["queue_priority_weight"] = 0.9
        self.state["current_weights"] = changed
        self.write_saved()
        status = self.status()
        self.assertFalse(status["can_resume"])
        self.assertIn("Parent", status["reason"])

    def test_mutation_requires_present_valid_parent_but_restart_can_follow_invalid_parent(self):
        for parent in (None, self.evaluation(valid=False)):
            with self.subTest(parent=parent):
                self.state["current_evaluation"] = parent
                self.write_saved()
                status = self.status()
                self.assertFalse(status["can_resume"])
                self.assertIn("gültigen gespeicherten Parent", status["reason"])
        invalid = self.evaluation(valid=False)
        self.state.update(current_evaluation=invalid, candidate_kind="restart",
                          best_evaluation=None, best_memory=[],
                          history=[{"iteration": 1, "candidate": 1, "evaluation": invalid}])
        self.write_saved()
        self.assertTrue(self.status()["can_resume"])

    def test_evaluation_reader_preserves_invalid_null_costs_and_actual_metrics(self):
        saved = self.evaluation(valid=False)
        restored = optimization_resume.evaluation_from_dict(saved)
        self.assertFalse(restored.valid)
        self.assertIsNone(restored.mean_global_cost)
        self.assertIsNone(restored.objective_values)
        self.assertEqual(restored.failure_reason, "unfinished_jobs")
        self.assertEqual(asdict(restored)["metrics_by_seed"], tuple(saved["metrics_by_seed"]))
        saved["objective_values"] = [1.0, None]
        self.assertEqual(optimization_resume.evaluation_from_dict(saved).objective_values, (1.0, None))
        old = self.evaluation()
        old.pop("valid")
        old.pop("failure_reason")
        self.assertTrue(optimization_resume.evaluation_from_dict(old).valid)

    def test_invalid_history_has_gaps_without_false_production_means_or_fallback(self):
        invalid = self.evaluation(valid=False)
        # Even a finite saved partial-run cost must not be presented as valid.
        invalid["mean_global_cost"] = 0.01
        records = [{"iteration": 1, "candidate": 1, "evaluation": invalid},
                   {"iteration": 2, "candidate": 1, "evaluation": self.evaluation()}]
        results = {"candidate_evaluations": records, "costs": [0, 0],
                   "metrics": [{"Candidate": 1, "Makespan": 999}]}
        costs, metrics, warning = optimization_export._saved_history({}, results)
        self.assertEqual(costs, [None, 1.5])
        self.assertEqual([row["Candidate"] for row in metrics], [2])
        self.assertEqual(metrics[0]["Makespan"], 10.0)
        self.assertIn("Ungültige Kandidaten", warning)

    def test_older_valid_history_keeps_direct_recorded_metrics_when_seed_metrics_are_absent(self):
        old = self.evaluation()
        old.pop("metrics_by_seed")
        costs, metrics, _ = optimization_export._saved_history(
            {"metrics": [{"Candidate": 1, "Makespan": 10.0}]},
            {"candidate_evaluations": [{"iteration": 1, "candidate": 1, "evaluation": old}]})
        self.assertEqual(costs, [1.5])
        self.assertEqual(metrics[0]["Makespan"], 10.0)

    def test_all_invalid_history_does_not_use_preassembled_fallback_graphs(self):
        costs, metrics, _ = optimization_export._saved_history(
            {"costs": [0], "metrics": [{"Candidate": 1, "Makespan": 999}]},
            {"candidate_evaluations": [{"iteration": 1, "candidate": 1,
                                         "evaluation": self.evaluation(valid=False)}]})
        self.assertEqual(costs, [None])
        self.assertEqual(metrics, [])

    def test_all_invalid_run_remains_listable_and_report_exportable_without_weights(self):
        invalid = self.evaluation(valid=False)
        self.report["status"] = "finished"
        self.report["results"]["candidate_evaluations"] = [
            {"iteration": 1, "candidate": 1, "evaluation": invalid}]
        self.report["results"]["optimization_result"] = None
        self.payload["optimization_result"] = None
        self.write_saved()
        rows = optimization_export.list_optimization_results(self.model, project_root=self.root)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["costs"], [None])
        self.assertEqual(rows[0]["metrics"], [])
        self.assertTrue(rows[0]["history_available"])
        self.assertIsNone(rows[0]["result"])
        exported = optimization_export.build_optimization_export({"run_report": self.report})
        self.assertIsNone(exported["optimization_result"])
        self.assertEqual(exported["provenance"]["status"], "finished")
        self.assertEqual(exported["run_report"]["results"]["candidate_evaluations"][0]["evaluation"], invalid)
        with self.assertRaisesRegex(ValueError, "keinen optimierten Gewichtssatz"):
            optimization_export.weights_export({"run_report": self.report})
        self.assertEqual(json.loads(json.dumps(exported, allow_nan=False)), exported)

    def test_invalid_best_cannot_be_exported_as_usable_weights(self):
        self.result["best_evaluation"] = self.evaluation(valid=False)
        with self.assertRaisesRegex(ValueError, "ungültiger Kandidat"):
            optimization_export.weights_export({"result": self.result})

    def test_report_export_preserves_recorded_status_even_without_valid_best(self):
        for invalid in (False, True):
            for status in ("paused", "stopping", "cleanup_uncertain", "failed", "in_progress",
                           "finished", "partial", "interrupted"):
                with self.subTest(invalid=invalid, status=status):
                    report = deepcopy(self.report)
                    report["status"] = status
                    if invalid:
                        report["results"]["optimization_result"] = None
                        report["results"]["candidate_evaluations"] = [
                            {"iteration": 1, "candidate": 1, "evaluation": self.evaluation(valid=False)}]
                    exported = optimization_export.build_optimization_export({"run_report": report})
                    self.assertEqual(exported["provenance"]["status"], status)
                    self.assertEqual(exported["run_report"]["status"], status)
                    self.assertEqual(exported["optimization_result"] is None, invalid)

    def test_export_status_preserves_current_stop_and_uncertain_cleanup(self):
        exported = optimization_export.build_optimization_export(
            {"run_report": self.report, "running": True, "stop_requested": True})
        self.assertEqual(exported["provenance"]["status"], "stopping")
        report = deepcopy(self.report)
        report["status"] = "cleanup_uncertain"
        report["error"] = "Worker cleanup unconfirmed"
        exported = optimization_export.build_optimization_export(
            {"run_report": report, "error": report["error"]})
        self.assertEqual(exported["provenance"]["status"], "cleanup_uncertain")


if __name__ == "__main__":
    unittest.main()
