"""Saved heuristic rule snapshots protect application, not historical reads."""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from apps._internal import factory_catalog
from apps._internal.comparison import comparison_jobs
from apps._internal.optimization import optimization_export, optimization_resume
from apps._internal.visualization import visual_simulation_jobs
from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationMetrics


SCORE_FILE = "SpineML/Control/HeuristicPolicy/LocalHeuristicActionEvaluator.py"
SELECTOR_FILE = "SpineML/Control/HeuristicPolicy/HeuristicActionSelector.py"


class ScoreCompatibilityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.model = self.root / "factory.py"
        self.model.write_text("raise AssertionError('Do not execute factory')\n", encoding="utf-8")
        self.score = self.root / "sources" / SCORE_FILE
        self.score.parent.mkdir(parents=True)
        self.score.write_text("DEFAULT_WAIT_SCORE = 0.01\n", encoding="utf-8")
        self.current_hash = optimization_resume._code_hash(self.score.read_text(encoding="utf-8"))
        self.stale_hash = optimization_resume._code_hash("DEFAULT_WAIT_SCORE = 0.02\n")
        self.selector = self.root / "sources" / SELECTOR_FILE
        self.selector.write_text("EXCLUDE_VOLUNTARY_WAIT = True\n", encoding="utf-8")
        self.selector_hash = optimization_resume._code_hash(self.selector.read_text(encoding="utf-8"))
        self.stale_selector_hash = optimization_resume._code_hash("EXCLUDE_VOLUNTARY_WAIT = False\n")
        self.weights = asdict(HeuristicWeights())
        self.goals = {"makespan": 5.0}
        self.references = {"makespan": 10.0, "total_tardiness": 2.0,
                           "total_transport_time": 3.0, "tool_change_time": 1.0}
        self.metrics = asdict(GlobalSimulationMetrics(makespan=10.0, total_tardiness=2.0,
                             total_transport_time=3.0, tool_change_time=1.0,
                             total_jobs=2, completed_jobs=2, intact_jobs=2))
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(optimization_export, "_PROJECT_ROOT", self.root).start()

    def payload(self, score_hash=None, selector_hash=None):
        configuration = {"model_file": str(self.model),
            "model_sha256": hashlib.sha256(self.model.read_bytes()).hexdigest(),
            "global_weights": deepcopy(self.goals), "seeds": [1, 2]}
        snapshots = {}
        if score_hash is not None:
            snapshots[SCORE_FILE] = score_hash
        if selector_hash is not None:
            snapshots[SELECTOR_FILE] = selector_hash
        if snapshots:
            configuration.update(evaluation_source_version=1,
                                 evaluation_source_hashes=snapshots)
        evaluation = {"weights": deepcopy(self.weights), "objective_values": [11.0],
            "mean_global_cost": 11.0, "metrics_by_seed": [deepcopy(self.metrics)], "valid": True}
        result = {"best_weights": deepcopy(self.weights), "best_mean_global_cost": 11.0,
                  "best_evaluation": evaluation, "evaluations": [evaluation]}
        return {"format_version": 1, "artifact_type": "heuristic_optimization",
            "provenance": {"status": "finished", "configuration": deepcopy(configuration),
                           "baseline_reference_values": deepcopy(self.references)},
            "optimization_result": result,
            "run_report": {"status": "finished", "configuration": deepcopy(configuration),
                "results": {"optimization_result": deepcopy(result),
                            "baseline_reference_values": deepcopy(self.references),
                            "candidate_evaluations": [{"iteration": 1, "candidate": 1,
                                                       "evaluation": evaluation}]}}}

    def saved(self, name, payload):
        path = self.root / "rl_runs/optimization" / name / "optimization_report.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        path.with_name("heuristic_weights.json").write_text(json.dumps({
            "best_weights": payload["optimization_result"]["best_weights"],
            "provenance": payload["provenance"]}), encoding="utf-8")
        return path

    def test_legacy_payload_without_snapshot_stays_usable(self):
        payload = self.payload()
        optimization_export.assert_heuristic_score_compatibility(payload)
        copied, weights = comparison_jobs._optimized_payload(payload)
        self.assertEqual(weights, self.weights)
        self.assertEqual(copied, payload)

    def test_current_snapshot_passes_without_mutating_the_payload(self):
        payload = self.payload(self.current_hash, self.selector_hash)
        before = deepcopy(payload)
        copied, weights = comparison_jobs._optimized_payload(payload)
        self.assertEqual(payload, before)
        self.assertEqual(copied, before)
        self.assertEqual(weights, self.weights)

    def test_changed_score_snapshot_is_rejected_with_actionable_message(self):
        with self.assertRaisesRegex(ValueError, "Bewertungsregeln.*geändert.*neu optimiert"):
            comparison_jobs._optimized_payload(self.payload(self.stale_hash, self.selector_hash))

    def test_changed_selector_is_rejected_even_when_score_snapshot_matches(self):
        with self.assertRaisesRegex(ValueError, "Auswahl- oder Bewertungsregeln.*geändert.*neu optimiert"):
            comparison_jobs._optimized_payload(self.payload(self.current_hash, self.stale_selector_hash))

    def test_partially_recorded_legacy_snapshots_stay_usable(self):
        for payload in (self.payload(self.current_hash), self.payload(selector_hash=self.selector_hash)):
            with self.subTest(payload=payload):
                comparison_jobs._optimized_payload(payload)

    def test_comments_and_line_endings_do_not_invalidate_semantics(self):
        self.score.write_bytes(b"# explanatory comment\r\nDEFAULT_WAIT_SCORE = 0.01\r\n")
        self.selector.write_bytes(b"# selection explanation\r\nEXCLUDE_VOLUNTARY_WAIT = True\r\n")
        comparison_jobs._optimized_payload(self.payload(self.current_hash, self.selector_hash))

    def test_unrelated_snapshot_does_not_invent_a_score_proof(self):
        payload = self.payload()
        payload["provenance"]["configuration"]["evaluation_source_hashes"] = {"SpineML/other.py": "old"}
        comparison_jobs._optimized_payload(payload)

    def test_stale_report_history_remains_readable_and_unchanged(self):
        path = self.saved("stale", self.payload(self.current_hash, self.stale_selector_hash))
        before = path.read_bytes()
        rows = optimization_export.list_optimization_results(self.model, project_root=self.root,
                                                             global_weights=self.goals)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["costs"], [11.0])
        self.assertEqual(rows[0]["metrics"][0]["Makespan"], 10.0)
        self.assertEqual(path.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "neu optimiert"):
            comparison_jobs._optimized_payload(path)

    def test_automatic_reuse_skips_stale_weights_but_keeps_current_weights(self):
        self.saved("stale", self.payload(self.current_hash, self.stale_selector_hash))
        result, path = factory_catalog.reuse_saved_weights(self.model, project_root=self.root,
                                                          global_weights=self.goals)
        self.assertIsNone(result)
        self.assertIsNone(path)
        current = self.saved("current", self.payload(self.current_hash, self.selector_hash))
        result, path = factory_catalog.reuse_saved_weights(self.model, project_root=self.root,
                                                          global_weights=self.goals)
        self.assertEqual(result["best_weights"], self.weights)
        self.assertEqual(path, current.with_name("heuristic_weights.json"))

    def test_visualization_offers_only_applicable_optimized_weights(self):
        stale = self.saved("stale", self.payload(self.current_hash, self.stale_selector_hash))
        current = self.saved("current", self.payload(self.current_hash, self.selector_hash))
        with mock.patch.object(factory_catalog, "discover_examples", return_value=[{"path": self.model}]):
            with mock.patch.object(factory_catalog, "list_trained_models", return_value=[]):
                controls = visual_simulation_jobs.available_controls(self.model, project_root=self.root,
                                                                     global_weights=self.goals)
        optimized = [item for item in controls if item["policy_kind"] == "optimized_heuristic"]
        self.assertEqual([item["weights_file"] for item in optimized], [str(current)])
        self.assertNotIn(str(stale), [item.get("weights_file") for item in controls])


if __name__ == "__main__":
    unittest.main()
