"""CLI-Zeitkalibrierung ohne CUDA, Referenzsimulation oder Training ausführen."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import train_rl_policy
from tools.training_checkpoints import checkpoint_manifest, checkpoint_path, training_settings, training_signature


class CalibratedLimitCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "run"

    def _parse(self, *arguments):
        with patch("sys.argv", ["train_rl_policy.py", "--output", str(self.output), *arguments]):
            return train_rl_policy.parse_arguments()

    @staticmethod
    def _configuration():
        return {"model_file": "factory.py", "baseline_seeds": [1, 2], "test_seeds": [101, 102]}

    def _mock_modules(self, baseline_report=None):
        evaluation = object()

        def build_context(model_file, supplied_evaluation, env_config):
            self.assertIs(supplied_evaluation, evaluation)
            return {"model_file": str(model_file), "environment": {**env_config, "max_actions": 1}}

        setup = SimpleNamespace(
            build_training_context=Mock(side_effect=build_context),
            calibrate_references=Mock(return_value=(evaluation, baseline_report)),
            load_app_configuration=Mock(return_value=self._configuration()),
            validate_training_context=Mock(),
        )
        torch = SimpleNamespace(
            ones=Mock(), set_num_threads=Mock(),
            cuda=SimpleNamespace(is_available=Mock(return_value=True), synchronize=Mock()),
        )
        train = Mock()
        modules = {
            "torch": torch, "tianshou": SimpleNamespace(__version__="unit-test"),
            "SpineML.Control.RLPolicy.Shared.TrainingSetup": setup,
            "SpineML.Control.RLPolicy.Shared.RLObservationEncoder": SimpleNamespace(CAPACITY_NAMES=("max_actions",)),
            "tools.monte_carlo_training": SimpleNamespace(train_monte_carlo=train),
        }
        return setup, train, modules

    def test_new_default_is_automatic_with_twofold_empirical_reserve(self):
        parser, args = self._parse()
        self.assertIsNone(args.max_simulation_time)
        self.assertEqual(args.limit_safety_factor, 2.0)
        train_rl_policy._configure_seed_groups(parser, args, self._configuration())
        self.assertEqual(args.baseline_seeds, list(range(31, 41)))
        self.assertFalse(set(args.baseline_seeds) & set(args.train_seeds))
        self.assertFalse(set(args.baseline_seeds) & set(args.evaluation_seeds))
        self.assertNotIn("limit_safety_factor", training_settings(args))

    def test_invalid_factors_are_rejected(self):
        for value in ("0", "1", "-2", "nan", "inf", "-inf"):
            with self.subTest(value=value), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self._parse("--limit-safety-factor", value)

    def test_positive_explicit_override_preserves_single_reference_seed(self):
        parser, args = self._parse("--max-simulation-time", "123.5", "--baseline-seeds", "30")
        train_rl_policy._configure_seed_groups(parser, args, self._configuration())
        self.assertEqual(args.max_simulation_time, 123.5)
        self.assertIsNone(args.limit_safety_factor)

    def test_manual_limit_and_automatic_factor_cannot_be_combined(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self._parse("--max-simulation-time", "100", "--limit-safety-factor", "3")

    def test_automatic_calibration_requires_several_distinct_seeds(self):
        for seeds in (("30",), ("30", "30")):
            parser, args = self._parse("--baseline-seeds", *seeds)
            with self.subTest(seeds=seeds), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                train_rl_policy._configure_seed_groups(parser, args, self._configuration())

    def test_new_baseline_seeds_must_be_separate_from_training(self):
        parser, args = self._parse("--baseline-seeds", "1", "31")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            train_rl_policy._configure_seed_groups(parser, args, self._configuration())

    def test_automatic_limit_is_resolved_before_environment_and_manifest_settings(self):
        parser, args = self._parse("--limit-safety-factor", "3")
        report = {"limit_calibration": {"max_simulation_time": 600.0, "safety_factor": 3.0}}
        setup, train, modules = self._mock_modules(report)
        with patch.dict("sys.modules", modules), redirect_stdout(StringIO()):
            train_rl_policy._run_training(parser, args)
        self.assertEqual(args.max_simulation_time, 600.0)
        self.assertEqual(setup.calibrate_references.call_args.kwargs["limit_safety_factor"], 3.0)
        self.assertEqual(setup.calibrate_references.call_args.args[1], list(range(31, 41)))
        self.assertEqual(setup.build_training_context.call_args.args[2], {
            "cost_version": "production_v3",
            "max_simulation_time": 600.0, "response_timeout": 120.0,
            "voluntary_wait_penalty": 0.0,
            "voluntary_wait_penalty_mode": "constant",
            "voluntary_wait_penalty_cap": 10,
        })
        train.assert_called_once()
        trained_args, context, baseline, _ = train.call_args.args
        self.assertEqual(context["environment"]["max_simulation_time"], 600.0)
        self.assertEqual(checkpoint_manifest(trained_args, ".pt")["training_settings"]["max_simulation_time"], 600.0)
        self.assertEqual(baseline["simulation_time_limit"], {
            "mode": "automatic", "max_simulation_time": 600.0, "requested_max_simulation_time": None,
        })

    def test_manual_limit_is_not_replaced_by_calibration(self):
        parser, args = self._parse("--max-simulation-time", "12.5", "--baseline-seeds", "30")
        setup, train, modules = self._mock_modules({"seeds": [30]})
        with patch.dict("sys.modules", modules), redirect_stdout(StringIO()):
            train_rl_policy._run_training(parser, args)
        self.assertIsNone(setup.calibrate_references.call_args.kwargs["limit_safety_factor"])
        self.assertEqual(setup.build_training_context.call_args.args[2]["max_simulation_time"], 12.5)
        self.assertEqual(train.call_args.args[2]["simulation_time_limit"], {
            "mode": "manual", "max_simulation_time": 12.5, "requested_max_simulation_time": 12.5,
        })

    def _write_manifest(self, *, factor=None):
        # Früher erlaubte Überlappungen und ein einzelner Baseline-Seed bleiben bei --resume gültig.
        _, args = self._parse("--max-simulation-time", "10000", "--baseline-seeds", "1",
                              "--evaluation-seeds", "101", "102")
        baseline = {"seeds": [1], "elapsed_seconds": 0.1}
        if factor is not None:
            baseline["limit_calibration"] = {"safety_factor": factor, "max_simulation_time": 10000.0}
        manifest = {
            "algorithm": "TianshouREINFORCE",
            "artifact_context": {"model_file": str(self.output.parent / "factory.py"),
                                 "environment": {"max_simulation_time": 10000.0}},
            "baseline": baseline,
            **checkpoint_manifest(args, ".pt"),
        }
        self.output.mkdir()
        (self.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        checkpoint_path(self.output, manifest).write_bytes(b"not-loaded-in-unit-test")
        return manifest

    def test_legacy_resume_preserves_limits_settings_and_manifest_without_new_baseline(self):
        manifest = self._write_manifest()
        before = (self.output / "manifest.json").read_bytes()
        signature = training_signature(manifest)
        parser, args = self._parse("--resume", str(self.output))
        self.assertEqual(training_settings(args), manifest["training_settings"])
        self.assertEqual(args.max_simulation_time, 10000.0)
        self.assertIsNone(args.limit_safety_factor)
        setup, train, modules = self._mock_modules()
        with patch.dict("sys.modules", modules), redirect_stdout(StringIO()):
            train_rl_policy._run_training(parser, args)
        setup.calibrate_references.assert_not_called()
        setup.build_training_context.assert_not_called()
        setup.load_app_configuration.assert_not_called()
        self.assertEqual(train.call_args.args[1], manifest["artifact_context"])
        self.assertEqual(train.call_args.args[2], manifest["baseline"])
        self.assertEqual((self.output / "manifest.json").read_bytes(), before)
        self.assertEqual(training_signature(json.loads(before)), signature)

    def test_resume_rejects_adding_factor_to_legacy_run(self):
        self._write_manifest()
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self._parse("--resume", str(self.output), "--limit-safety-factor", "2")

    def test_resume_restores_saved_factor_and_rejects_a_change(self):
        manifest = self._write_manifest(factor=3.0)
        _, args = self._parse("--resume", str(self.output))
        self.assertEqual(args.limit_safety_factor, 3.0)
        self.assertEqual(training_settings(args), manifest["training_settings"])
        _, args = self._parse("--resume", str(self.output), "--limit-safety-factor", "3")
        self.assertEqual(args.limit_safety_factor, 3.0)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self._parse("--resume", str(self.output), "--limit-safety-factor", "2")


if __name__ == "__main__":
    unittest.main()
