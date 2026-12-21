"""Return-Baseline-CLI und Laufmetadaten ohne GPU oder Fabriksimulation."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, Mock, patch

from tools import monte_carlo_reports, monte_carlo_training, train_rl_policy
from tools.training_checkpoints import (
    checkpoint_manifest, checkpoint_path, read_resume_manifest, training_settings,
    training_signature, validate_resumed_model,
)


class BaselineCliMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "run"

    def _parse(self, *arguments):
        with patch("sys.argv", ["train_rl_policy.py", "--output", str(self.output), *arguments]):
            return train_rl_policy.parse_arguments()

    def _manifest(self, *, mode="none", gamma=1.0, legacy=False):
        _, args = self._parse("--baseline-mode", mode, "--gamma", str(gamma))
        manifest = {
            "algorithm": "TianshouREINFORCE",
            "artifact_context": {"model_file": str(self.output.parent / "factory.py")},
            "baseline": {"elapsed_seconds": 0.1},
            "hyperparameters": {"baseline_mode": mode, "gamma": gamma},
            "runtime": {"baseline_mode": mode, "torch_version": "test"},
            **checkpoint_manifest(args, ".pt"),
        }
        if legacy:
            for metadata in (manifest["training_settings"], manifest["hyperparameters"], manifest["runtime"]):
                metadata.pop("baseline_mode", None)
            manifest["training_settings"].pop("gamma", None)
        self.output.mkdir()
        self._write_manifest(manifest)
        checkpoint_path(self.output, manifest).write_bytes(b"not-loaded-in-this-test")
        return manifest

    def _write_manifest(self, manifest):
        (self.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    @staticmethod
    def _fake_torch():
        return SimpleNamespace(
            __version__="test", version=SimpleNamespace(cuda=None),
            cuda=SimpleNamespace(is_available=Mock(return_value=False), get_device_name=Mock(return_value="mock-gpu")),
        )

    def test_default_and_explicit_modes_are_training_settings(self):
        _, args = self._parse()
        self.assertEqual(args.baseline_mode, "none")
        self.assertEqual(training_settings(args)["baseline_mode"], "none")
        _, args = self._parse("--baseline-mode", "past-episode-mean")
        self.assertEqual(args.baseline_mode, "past-episode-mean")
        self.assertEqual(checkpoint_manifest(args, ".pt")["training_settings"]["baseline_mode"], "past-episode-mean")
        del args.baseline_mode
        self.assertEqual(training_settings(args)["baseline_mode"], "none")

    def test_unknown_mode_is_rejected(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self._parse("--baseline-mode", "current-batch-mean")

    def test_enabled_mode_requires_undiscounted_gamma(self):
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit):
            self._parse("--baseline-mode", "past-episode-mean", "--gamma", "0.999")
        self.assertIn("--gamma 1", stderr.getvalue())
        _, args = self._parse("--baseline-mode", "none", "--gamma", "0.999")
        self.assertEqual(args.gamma, 0.999)

    def test_model_constructor_receives_explicit_mode(self):
        _, args = self._parse("--baseline-mode", "past-episode-mean", "--workers", "1", "--episodes-per-update", "1")
        environment = SimpleNamespace(
            observation_space="observation", action_space="actions",
            unwrapped=SimpleNamespace(encoder=SimpleNamespace(network_schema="schema")), close=Mock(),
        )
        model = SimpleNamespace(
            gamma=1.0, baseline_mode="past-episode-mean", device="cuda", episodes_collected=0,
            learn=Mock(), save=Mock(),
        )
        model_class = Mock(return_value=model)
        creator = Mock(return_value=Mock(return_value=environment))
        reports = Mock()
        context = {"model_file": "factory.py", "environment": {}}
        with (
            patch.dict("sys.modules", {
                "SpineML.Control.RLPolicy.MonteCarlo.MonteCarloModel": SimpleNamespace(MonteCarloModel=model_class),
                "SpineML.Control.RLPolicy.Shared.TrainingSetup": SimpleNamespace(EnvironmentCreator=creator),
            }),
            patch.object(monte_carlo_training, "write_manifest", return_value=(
                {"torch_version": "test"}, {"training_run_id": "new-baseline-test"},
            )),
            patch.object(monte_carlo_training, "checkpoint_callback", return_value=Mock()),
            patch.object(monte_carlo_training, "MonteCarloReports", return_value=reports),
            redirect_stdout(StringIO()),
        ):
            monte_carlo_training.train_monte_carlo(args, context, {"elapsed_seconds": 0}, 0)
        self.assertEqual(model_class.call_args.kwargs["baseline_mode"], "past-episode-mean")
        environment.close.assert_called_once()
        model.learn.assert_called_once()

    def test_new_manifest_and_report_explicitly_label_both_modes(self):
        for mode in ("none", "past-episode-mean"):
            with self.subTest(mode=mode):
                self.output = self.output.parent / f"run-{mode}"
                _, args = self._parse("--baseline-mode", mode)
                self.output.mkdir()
                model = SimpleNamespace(gamma=1.0, baseline_mode=mode, device=SimpleNamespace(type="cpu"))
                baseline = {"elapsed_seconds": 0.1}
                with (
                    patch.dict("sys.modules", {"torch": self._fake_torch()}),
                    patch.object(monte_carlo_reports.importlib.metadata, "version", return_value="test"),
                ):
                    runtime, manifest = monte_carlo_reports.write_manifest(args, {}, baseline, model, 1)
                self.assertEqual(manifest["hyperparameters"]["baseline_mode"], mode)
                self.assertEqual(manifest["training_settings"]["baseline_mode"], mode)
                self.assertEqual(runtime["baseline_mode"], mode)
                self.assertEqual(manifest["baseline"], baseline)
                reports = monte_carlo_reports.MonteCarloReports(args, runtime, baseline, 0)
                for status in ("finished", "failed", "interrupted"):
                    reports.write_report({"status": status})
                    written = json.loads((self.output / "training_report.json").read_text(encoding="utf-8"))
                    self.assertEqual(written["baseline_mode"], mode)
                    self.assertEqual(written["runtime"]["baseline_mode"], mode)

    def test_manifest_cannot_claim_mode_different_from_model(self):
        _, args = self._parse("--baseline-mode", "past-episode-mean")
        with patch.dict("sys.modules", {"torch": SimpleNamespace()}):
            with self.assertRaisesRegex(ValueError, "Return-Baseline-Modus"):
                monte_carlo_reports.write_manifest(args, {}, {}, SimpleNamespace(gamma=1.0), 1)

    def test_finished_interrupted_and_failed_reports_include_diagnostic_snapshots(self):
        _, args = self._parse("--baseline-mode", "past-episode-mean")
        reports = monte_carlo_reports.MonteCarloReports(args, {}, {"elapsed_seconds": 0}, 0)
        model = SimpleNamespace(
            episodes_collected=2, completed_episodes=1, completed_global_cost_sum=4.0,
            num_timesteps=8, gradient_updates=1, collections_completed=1,
            last_loss=0.25, worker_pids={123},
            baseline_state={"episode_count": 2, "return_sum": -0.5, "value": -0.25},
            last_learning_signal={"baseline_used": 0.0, "transitions": 8, "positive": 4, "negative": 4},
        )
        for report in (
            reports.finished_report(model, False), reports.finished_report(model, True),
            reports.failed_report(model, RuntimeError("test failure")),
        ):
            with self.subTest(status=report["status"]):
                self.assertEqual(report["baseline_state"], model.baseline_state)
                self.assertEqual(report["last_learning_signal"], model.last_learning_signal)
                self.assertIsNot(report["baseline_state"], model.baseline_state)
                self.assertIsNot(report["last_learning_signal"], model.last_learning_signal)
        del model.baseline_state, model.last_learning_signal
        for report in (reports.finished_report(model, False), reports.failed_report(model, RuntimeError("test failure"))):
            self.assertEqual(report["baseline_state"], {})
            self.assertEqual(report["last_learning_signal"], {})

    def test_manifest_rejects_enabled_mode_with_discounted_gamma(self):
        _, args = self._parse("--baseline-mode", "past-episode-mean")
        args.gamma = 0.999
        with patch.dict("sys.modules", {"torch": SimpleNamespace()}):
            with self.assertRaisesRegex(ValueError, "gamma=1"):
                monte_carlo_reports.write_manifest(args, {}, {}, SimpleNamespace(gamma=0.999), 1)

    def test_mode_is_part_of_new_training_signature(self):
        manifest = self._manifest(mode="past-episode-mean")
        changed = deepcopy(manifest)
        changed["training_settings"]["baseline_mode"] = "none"
        self.assertNotEqual(training_signature(manifest), training_signature(changed))

    def test_resume_restores_mode_and_rejects_changing_it(self):
        self._manifest(mode="past-episode-mean")
        _, args = self._parse("--resume", str(self.output))
        self.assertEqual(args.baseline_mode, "past-episode-mean")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self._parse("--resume", str(self.output), "--baseline-mode", "none")

    def test_legacy_missing_mode_is_none_without_manifest_or_signature_mutation(self):
        manifest = self._manifest(legacy=True)
        original_bytes = (self.output / "manifest.json").read_bytes()
        original_signature = training_signature(manifest)
        _, args = self._parse("--resume", str(self.output))
        self.assertEqual(args.baseline_mode, "none")
        self.assertEqual(args.gamma, 1.0)
        restored = read_resume_manifest(self.output)
        self.assertNotIn("baseline_mode", restored["training_settings"])
        self.assertEqual(training_signature(restored), original_signature)
        self.assertEqual((self.output / "manifest.json").read_bytes(), original_bytes)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self._parse("--resume", str(self.output), "--baseline-mode", "past-episode-mean")

    def test_resume_runtime_records_loaded_mode_without_rewriting_manifest(self):
        manifest = self._manifest(mode="past-episode-mean")
        _, args = self._parse("--resume", str(self.output))
        before = (self.output / "manifest.json").read_bytes()
        environment = SimpleNamespace(
            observation_space="observation", action_space="actions",
            unwrapped=SimpleNamespace(encoder=SimpleNamespace(network_schema="schema")), close=Mock(),
        )
        model = SimpleNamespace(
            training_run_id=manifest["training_run_id"], training_signature=training_signature(manifest),
            observation_space="observation", action_space="actions", network_schema="schema",
            gamma=1.0, baseline_mode="past-episode-mean", device="cuda", episodes_collected=0,
            learn=Mock(), save=Mock(),
        )
        model_class = Mock()
        model_class.load_training_checkpoint.return_value = model
        creator = Mock(return_value=Mock(return_value=environment))
        reports = Mock()
        context = {"model_file": "factory.py", "environment": {}}
        with (
            patch.dict("sys.modules", {
                "torch": self._fake_torch(),
                "SpineML.Control.RLPolicy.MonteCarlo.MonteCarloModel": SimpleNamespace(MonteCarloModel=model_class),
                "SpineML.Control.RLPolicy.Shared.TrainingSetup": SimpleNamespace(EnvironmentCreator=creator),
            }),
            patch.object(monte_carlo_training, "write_manifest") as write_manifest,
            patch.object(monte_carlo_training, "checkpoint_callback", return_value=Mock()),
            patch.object(monte_carlo_training, "MonteCarloReports", return_value=reports) as reports_class,
            redirect_stdout(StringIO()),
        ):
            monte_carlo_training.train_monte_carlo(args, context, {"elapsed_seconds": 0}, 0)
        self.assertEqual(reports_class.call_args.args[1]["baseline_mode"], "past-episode-mean")
        self.assertEqual((self.output / "manifest.json").read_bytes(), before)
        write_manifest.assert_not_called()
        model_class.assert_not_called()
        model_class.load_training_checkpoint.assert_called_once()
        model.learn.assert_called_once_with(args.episodes, resume=True, checkpoint_callback=ANY)
        environment.close.assert_called_once()

    def test_model_mode_must_match_manifest_including_legacy_default(self):
        manifest = self._manifest(legacy=True)
        model = SimpleNamespace(
            training_run_id=manifest["training_run_id"], training_signature=training_signature(manifest),
            observation_space=None, action_space=None, network_schema=None,
        )
        validate_resumed_model(model, manifest, None, None, None)
        model.baseline_mode = "past-episode-mean"
        with self.assertRaisesRegex(ValueError, "baseline_mode"):
            validate_resumed_model(model, manifest, None, None, None)

    def test_enabled_manifest_requires_enabled_model(self):
        manifest = self._manifest(mode="past-episode-mean")
        model = SimpleNamespace(
            training_run_id=manifest["training_run_id"], training_signature=training_signature(manifest),
            observation_space=None, action_space=None, network_schema=None,
        )
        with self.assertRaisesRegex(ValueError, "baseline_mode"):
            validate_resumed_model(model, manifest, None, None, None)
        model.baseline_mode = "past-episode-mean"
        validate_resumed_model(model, manifest, None, None, None)

    def test_contradictory_mode_metadata_is_rejected(self):
        original = self._manifest(mode="past-episode-mean")
        for section in ("hyperparameters", "runtime"):
            manifest = deepcopy(original)
            manifest[section]["baseline_mode"] = "none"
            self._write_manifest(manifest)
            with self.subTest(section=section), self.assertRaisesRegex(ValueError, "widersprechen"):
                read_resume_manifest(self.output)

    def test_invalid_stored_mode_is_rejected(self):
        original = self._manifest()
        for mode in (None, True, 0, "current-batch-mean", []):
            manifest = deepcopy(original)
            manifest["training_settings"]["baseline_mode"] = mode
            self._write_manifest(manifest)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "nicht unterstützt"):
                read_resume_manifest(self.output)

    def test_stored_enabled_mode_requires_gamma_one(self):
        manifest = self._manifest(mode="past-episode-mean")
        manifest["training_settings"]["gamma"] = 0.999
        manifest["hyperparameters"]["gamma"] = 0.999
        self._write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "gamma=1"):
            read_resume_manifest(self.output)


if __name__ == "__main__":
    unittest.main()
