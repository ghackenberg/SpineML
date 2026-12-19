"""CPU-only CLI checks with a mocked reference API; no networks or training."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[1] / "sources" / "tools" / "calibrate_rl_limits.py"
SPEC = importlib.util.spec_from_file_location("calibrate_rl_limits", SCRIPT)
calibration_tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(calibration_tool)


class CalibrationToolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="calibration-tool-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.factory = self.directory / "factory.py"
        self.factory.write_text("# CPU fixture: never executed\n", encoding="utf-8")
        self.output = self.directory / "reports" / "calibration.json"
        self.baseline = {
            "seeds": [31, 32],
            "reference_values": {"makespan": 10.0, "total_tardiness": 2.0},
            "global_weights": {"makespan": 5.0},
            "heuristic_weights": {"fixture_weight": 1.0},
            "metrics_by_seed": [{"seed": 31, "metrics": {"makespan": 10.0}}],
            "limit_calibration": {
                "safety_factor": 2.0,
                "max_simulation_time": 24.0,
                "seeds": [31, 32],
                "run_statistics": [
                    {"seed": 31, "simulation_end_time": 10.0},
                    {"seed": 32, "simulation_end_time": 11.6},
                ],
            },
        }
        self.calibrate = Mock(side_effect=self._calibrate)
        self.configuration = Mock(return_value={"model_file": "configured-factory.py"})
        self.resolve_model = Mock(return_value=self.factory.resolve())
        self.api = patch.object(
            calibration_tool, "_load_calibration_api",
            return_value=(self.calibrate, self.configuration, self.resolve_model),
        ).start()
        self.addCleanup(patch.stopall)

    def _calibrate(self, model_file, seeds, **options):
        for seed in seeds:
            options["progress"](seed)
        return object(), deepcopy(self.baseline)

    def run_tool(self, *arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            calibration_tool.main(list(arguments))
        return stdout.getvalue(), stderr.getvalue()

    def assert_rejected_before_work(self, *arguments):
        with self.assertRaises(SystemExit) as caught:
            self.run_tool(*arguments)
        self.assertEqual(caught.exception.code, 2)
        self.api.assert_not_called()
        self.calibrate.assert_not_called()

    def test_default_seeds_factor_and_full_report_without_training(self):
        stdout, stderr = self.run_tool("--output", str(self.output))
        self.configuration.assert_called_once_with()
        self.resolve_model.assert_called_once_with("configured-factory.py")
        self.calibrate.assert_called_once()
        args, kwargs = self.calibrate.call_args
        self.assertEqual(args, (self.factory.resolve(), list(range(31, 41))))
        self.assertEqual(kwargs["limit_safety_factor"], 2.0)
        self.assertTrue(callable(kwargs["progress"]))
        report = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "finished")
        self.assertEqual(report["model_file"], str(self.factory.resolve()))
        self.assertEqual(report["model_sha256"], hashlib.sha256(self.factory.read_bytes()).hexdigest())
        self.assertEqual(report["baseline"], self.baseline)
        self.assertEqual(report["provenance"]["command"], [sys.executable, str(SCRIPT.resolve()), "--output", str(self.output)])
        self.assertIn("created_at_utc", report["provenance"])
        self.assertGreaterEqual(report["elapsed_seconds"], 0)
        for seed in range(31, 41):
            self.assertIn(f"Baseline-Seed {seed}", stdout)
        self.assertIn("24 h", stdout)
        self.assertEqual(stderr, "")

    def test_explicit_factory_seeds_and_factor_are_forwarded(self):
        self.run_tool("--model", str(self.factory), "--baseline-seeds", "81", "82",
                      "--limit-safety-factor", "1.5", "--output", str(self.output))
        self.configuration.assert_not_called()
        self.resolve_model.assert_called_once_with(self.factory)
        args, kwargs = self.calibrate.call_args
        self.assertEqual(args[1], [81, 82])
        self.assertEqual(kwargs["limit_safety_factor"], 1.5)

    def test_invalid_factors_fail_before_configuration_or_simulation(self):
        for value in ("nan", "NaN", "inf", "-inf", "1e309", "1", "0", "-2", "bad"):
            with self.subTest(value=value):
                self.assert_rejected_before_work("--limit-safety-factor", value, "--output", str(self.output))
        self.assertFalse(self.output.exists())

    def test_invalid_seed_groups_fail_before_work(self):
        for values in (("31",), ("31", "31"), ("31", "31", "32"), ("-1", "32"),
                       (str(2**64), "32"), ("1.5", "32")):
            with self.subTest(values=values):
                self.assert_rejected_before_work("--output", str(self.output), "--baseline-seeds", *values)
        self.assertFalse(self.output.exists())

    def test_output_is_required(self):
        self.assert_rejected_before_work()

    def test_existing_file_manifest_checkpoint_and_directory_remain_unchanged(self):
        for name in ("report.json", "manifest.json", "model.pt", "weights.zip"):
            path = self.directory / name
            path.write_bytes(b"existing artifact\n")
            with self.subTest(name=name):
                self.assert_rejected_before_work("--output", str(path))
                self.assertEqual(path.read_bytes(), b"existing artifact\n")
        directory = self.directory / "directory.json"
        directory.mkdir()
        self.assert_rejected_before_work("--output", str(directory))
        self.assertTrue(directory.is_dir())

    def test_only_new_json_outside_published_models_is_allowed(self):
        for path in (self.directory / "new.pt", self.directory / "new.zip", self.directory / "new.txt",
                     calibration_tool.PROTECTED_MODEL_DIRECTORY / "calibration-new.json"):
            with self.subTest(path=path):
                self.assert_rejected_before_work("--output", str(path))
                self.assertFalse(path.exists())

    def test_racing_output_creation_is_not_overwritten(self):
        def finish_after_other_writer(*args, **kwargs):
            self.output.parent.mkdir()
            self.output.write_bytes(b"other writer\n")
            return object(), deepcopy(self.baseline)

        self.calibrate.side_effect = finish_after_other_writer
        with self.assertRaises(SystemExit):
            self.run_tool("--output", str(self.output))
        self.assertEqual(self.output.read_bytes(), b"other writer\n")

    def test_failed_or_nonfinite_calibration_leaves_no_report(self):
        for error in (ValueError("invalid statistic"), RuntimeError("unfinished reference")):
            self.calibrate.side_effect = error
            with self.subTest(error=error), self.assertRaises(SystemExit):
                self.run_tool("--output", str(self.output))
            self.assertFalse(self.output.exists())
        self.calibrate.side_effect = self._calibrate
        for value in (float("nan"), float("inf"), -1.0, 0.0, True, None):
            self.baseline["limit_calibration"]["max_simulation_time"] = value
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.run_tool("--output", str(self.output))
            self.assertFalse(self.output.exists())

    def test_nonfinite_other_report_value_is_rejected_before_file_creation(self):
        self.baseline["reference_values"]["makespan"] = float("nan")
        with self.assertRaises(SystemExit):
            self.run_tool("--output", str(self.output))
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.parent.exists())

    def test_changed_factory_during_simulation_is_not_reported_as_provenance(self):
        def mutate_factory(*args, **kwargs):
            self.factory.write_text("# changed during reference runs\n", encoding="utf-8")
            return object(), deepcopy(self.baseline)

        self.calibrate.side_effect = mutate_factory
        with self.assertRaises(SystemExit):
            self.run_tool("--output", str(self.output))
        self.assertFalse(self.output.exists())

    def test_invalid_or_unreadable_factory_does_not_start_simulation(self):
        self.resolve_model.side_effect = FileNotFoundError("missing factory")
        with self.assertRaises(SystemExit):
            self.run_tool("--output", str(self.output))
        self.calibrate.assert_not_called()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
