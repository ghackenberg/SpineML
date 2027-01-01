"""Comparison controls are factory-scoped and do not require a neural model."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from apps._internal import factory_catalog
from apps._internal.comparison import comparison_jobs, training_and_comparison_ui as ui
from apps._internal.optimization import optimization_export
from apps._internal.training import training_jobs


class FakeUi:
    def __init__(self):
        self.session_state = {}
        self.buttons = []
        self.captions = []
        self.messages = []
        self.progress_values = []

    def multiselect(self, label, options, *, key, **kwargs):
        values = list(self.session_state.get(key, []))
        if any(value not in options for value in values):
            raise AssertionError("Selection contains another factory's unavailable option")
        return values

    def number_input(self, label, **kwargs):
        return kwargs.get("value") or 4

    def button(self, label, **kwargs):
        self.buttons.append((label, kwargs.get("disabled", False)))
        return False

    def caption(self, text):
        self.captions.append(text)

    def info(self, text):
        self.messages.append(text)

    warning = info
    error = info
    subheader = info
    json = info

    def progress(self, value, **kwargs):
        self.progress_values.append((value, kwargs))


class ComparisonControlsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.sources = self.root / "sources"
        self.sources.mkdir()
        self.factory = self.sources / "example_2.py"
        self.factory.write_text("raise AssertionError('Do not execute factory')", encoding="utf-8")
        self.ui = FakeUi()
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(ui, "SOURCES_DIRECTORY", self.sources).start()
        mock.patch.object(ui, "_visualization_busy", return_value=False).start()
        mock.patch.object(comparison_jobs, "running_evaluations", return_value=[]).start()
        self.trainings = mock.patch.object(training_jobs, "running_trainings", return_value=[]).start()

    def render(self, selection, *, source="optimization"):
        plan = {"test_seeds": [101, 102], "expected_runs": 4,
                "reference_source": source,
                "reference_preparation": {"seeds": [1, 2], "max_simulation_time": 10000}}
        with mock.patch.object(comparison_jobs, "build_comparison_plan", return_value=plan) as build:
            with mock.patch.object(comparison_jobs, "start_comparison") as start:
                ui._render_start_controls(self.ui, model_file=self.factory, selection=selection)
        start.assert_not_called()
        return build

    def test_two_cpu_controllers_enable_start_without_a_neural_model(self):
        build = self.render({"run_dirs": [], "base_controllers": ["random"],
                             "optimized_runs": ["saved/optimization_report.json"]})
        self.assertIn(("Vergleich starten", False), self.ui.buttons)
        self.assertEqual(build.call_args.args[0], [])
        self.assertTrue(any("Heuristikergebnis dieser Fabrik" in text for text in self.ui.captions))

    def test_two_base_controllers_enable_start_and_explain_preparation(self):
        self.render({"run_dirs": [], "base_controllers": ["random", "heuristic_default"],
                     "optimized_runs": []}, source="calibration")
        self.assertIn(("Vergleich starten", False), self.ui.buttons)
        self.assertTrue(any("2 Standardheuristik-Referenzläufe" in text for text in self.ui.captions))

    def test_one_participant_stays_disabled_and_does_not_prepare(self):
        build = self.render({"run_dirs": [], "base_controllers": ["random"], "optimized_runs": []})
        self.assertIn(("Vergleich starten", True), self.ui.buttons)
        build.assert_not_called()

    def test_an_active_job_still_blocks_even_with_two_participants(self):
        self.trainings.return_value = [{"status": "running"}]
        build = self.render({"run_dirs": [], "base_controllers": ["random", "heuristic_default"],
                             "optimized_runs": []})
        self.assertIn(("Vergleich starten", True), self.ui.buttons)
        build.assert_not_called()

    def test_factory_switch_does_not_carry_models_or_heuristics_to_other_example(self):
        other_factory = self.sources / "example_5.py"
        other_factory.write_text("raise AssertionError('Do not execute factory')", encoding="utf-8")
        model = self.root / "trained_models/example_5_net"
        heuristic = self.root / "optimization/example_5/optimization_report.json"
        def models(factory, **kwargs):
            return [model] if Path(factory) == other_factory else []
        def heuristics(factory, **kwargs):
            if Path(factory) == other_factory:
                return [{"status": "finished", "payload": {}, "report_file": str(heuristic)}]
            return []
        with mock.patch.object(factory_catalog, "list_trained_models", side_effect=models):
            with mock.patch.object(optimization_export, "list_optimization_results", side_effect=heuristics):
                with mock.patch.object(comparison_jobs, "_optimized_payload", return_value=({}, {})):
                    first = ui._comparison_selection(self.ui, other_factory, None, {})
                    second = ui._comparison_selection(self.ui, self.factory, None, {})
        self.assertEqual(first["run_dirs"], [str(model)])
        self.assertEqual(first["optimized_runs"], [str(heuristic)])
        self.assertEqual(second["run_dirs"], [])
        self.assertEqual(second["optimized_runs"], [])
        self.assertIsNone(first["reference_run_dir"])
        self.assertIsNone(second["reference_run_dir"])

    def test_preparation_view_has_no_fabricated_ranking_or_test_results(self):
        report_file = self.root / "evaluation.json"
        report = {"phase": "reference_calibration", "runs": [],
                  "reference_calibration": {"completed_runs": 1, "expected_runs": 2}}
        report_file.write_text(json.dumps(report), encoding="utf-8")
        with mock.patch.object(ui, "build_comparison_view", return_value={}):
            ui._render_report(report_file, self.ui, None)
        self.assertEqual(self.ui.progress_values[0][0], 0.5)
        self.assertIn("Referenzläufe zählen nicht als Vergleichsergebnisse.", self.ui.captions)


if __name__ == "__main__":
    unittest.main()
