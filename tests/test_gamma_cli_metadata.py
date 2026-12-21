"""Gamma-CLI und Laufmetadaten ohne CUDA, Modellladung oder Fabriksimulation."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import monte_carlo_reports, monte_carlo_training, train_rl_policy
from tools.training_checkpoints import (
    checkpoint_manifest, checkpoint_path, read_resume_manifest, training_settings,
    training_signature, validate_resumed_model,
)


class GammaCliMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "run"

    def _parse(self, *arguments):
        with patch("sys.argv", ["train_rl_policy.py", "--output", str(self.output), *arguments]):
            return train_rl_policy.parse_arguments()

    def _manifest(self, *, gamma=1.0, legacy=False):
        _, args = self._parse("--gamma", str(gamma))
        manifest = {
            "algorithm": "TianshouREINFORCE",
            "artifact_context": {"model_file": str(self.output.parent / "factory.py")},
            "baseline": {"elapsed_seconds": 0.1},
            "hyperparameters": {"gamma": gamma},
            "runtime": {"torch_version": "test"},
            **checkpoint_manifest(args, ".pt"),
        }
        if legacy:
            del manifest["training_settings"]["gamma"]
        self.output.mkdir()
        (self.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        checkpoint_path(self.output, manifest).write_bytes(b"not-loaded-in-this-test")
        return manifest

    def test_default_and_explicit_gamma_are_training_settings(self):
        _, args = self._parse()
        self.assertEqual(args.gamma, 1.0)
        self.assertEqual(training_settings(args)["gamma"], 1.0)
        _, args = self._parse("--gamma", "0.999")
        self.assertEqual(args.gamma, 0.999)
        self.assertEqual(checkpoint_manifest(args, ".pt")["training_settings"]["gamma"], 0.999)

    def test_gamma_must_be_finite_positive_and_at_most_one(self):
        for value in ("0", "-1", "1.001", "nan", "inf", "-inf"):
            with self.subTest(value=value), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self._parse("--gamma", value)

    def test_model_constructor_receives_explicit_gamma(self):
        _, args = self._parse("--gamma", "0.999", "--workers", "1", "--episodes-per-update", "1")
        environment = SimpleNamespace(
            observation_space="observation", action_space="actions",
            unwrapped=SimpleNamespace(encoder=SimpleNamespace(network_schema="schema")), close=Mock(),
        )
        model = SimpleNamespace(
            gamma=0.999, device="cuda", episodes_collected=0, learn=Mock(), save=Mock(),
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
                {"torch_version": "test", "gamma": 0.999}, {"training_run_id": "new-gamma-test"},
            )),
            patch.object(monte_carlo_training, "checkpoint_callback", return_value=Mock()),
            patch.object(monte_carlo_training, "MonteCarloReports", return_value=reports),
            redirect_stdout(StringIO()),
        ):
            monte_carlo_training.train_monte_carlo(args, context, {"elapsed_seconds": 0}, 0)
        self.assertEqual(model_class.call_args.kwargs["gamma"], 0.999)
        environment.close.assert_called_once()
        model.learn.assert_called_once()

    def test_new_manifest_and_report_label_discounted_experiment(self):
        _, args = self._parse("--gamma", "0.999")
        self.output.mkdir()
        fake_torch = SimpleNamespace(
            __version__="test", version=SimpleNamespace(cuda=None),
            cuda=SimpleNamespace(is_available=Mock(return_value=False)),
        )
        model = SimpleNamespace(gamma=0.999, device=SimpleNamespace(type="cpu"))
        baseline = {"elapsed_seconds": 0.1}
        with (
            patch.dict("sys.modules", {"torch": fake_torch}),
            patch.object(monte_carlo_reports.importlib.metadata, "version", return_value="test"),
        ):
            runtime, manifest = monte_carlo_reports.write_manifest(args, {}, baseline, model, 1)
        self.assertEqual(manifest["hyperparameters"]["gamma"], 0.999)
        self.assertEqual(manifest["training_settings"]["gamma"], 0.999)
        self.assertEqual(runtime["gamma"], 0.999)
        self.assertEqual(manifest["return_estimation"], "discounted_return_experiment")
        reports = monte_carlo_reports.MonteCarloReports(args, runtime, baseline, 0)
        reports.write_report({"status": "finished"})
        written = json.loads((self.output / "training_report.json").read_text(encoding="utf-8"))
        self.assertEqual(written["gamma"], 0.999)
        self.assertEqual(written["runtime"]["gamma"], 0.999)
        self.assertEqual(written["return_estimation"], "discounted_return_experiment")

    def test_manifest_cannot_claim_gamma_different_from_model(self):
        _, args = self._parse("--gamma", "0.999")
        with patch.dict("sys.modules", {"torch": SimpleNamespace()}):
            with self.assertRaisesRegex(ValueError, "Gamma-Wert"):
                monte_carlo_reports.write_manifest(args, {}, {}, SimpleNamespace(gamma=1.0), 1)

    def test_gamma_is_part_of_new_training_signature(self):
        manifest = self._manifest(gamma=0.999)
        changed = deepcopy(manifest)
        changed["training_settings"]["gamma"] = 1.0
        self.assertNotEqual(training_signature(manifest), training_signature(changed))

    def test_resume_restores_gamma_and_rejects_changing_it(self):
        self._manifest(gamma=0.999)
        _, args = self._parse("--resume", str(self.output))
        self.assertEqual(args.gamma, 0.999)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self._parse("--resume", str(self.output), "--gamma", "1")

    def test_legacy_missing_gamma_remains_one_without_manifest_mutation(self):
        manifest = self._manifest(legacy=True)
        original_bytes = (self.output / "manifest.json").read_bytes()
        original_signature = training_signature(manifest)
        _, args = self._parse("--resume", str(self.output))
        self.assertEqual(args.gamma, 1.0)
        restored = read_resume_manifest(self.output)
        self.assertNotIn("gamma", restored["training_settings"])
        self.assertEqual(training_signature(restored), original_signature)
        self.assertEqual((self.output / "manifest.json").read_bytes(), original_bytes)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self._parse("--resume", str(self.output), "--gamma", "0.999")

    def test_model_gamma_must_match_manifest_including_legacy_default(self):
        manifest = self._manifest(legacy=True)
        model = SimpleNamespace(
            training_run_id=manifest["training_run_id"], training_signature=training_signature(manifest),
            observation_space=None, action_space=None, network_schema=None,
        )
        validate_resumed_model(model, manifest, None, None, None)
        model.gamma = 0.999
        with self.assertRaisesRegex(ValueError, "gamma"):
            validate_resumed_model(model, manifest, None, None, None)

    def test_contradictory_gamma_metadata_is_rejected(self):
        manifest = self._manifest(gamma=0.999)
        manifest["hyperparameters"]["gamma"] = 1.0
        (self.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "widersprechen"):
            read_resume_manifest(self.output)


if __name__ == "__main__":
    unittest.main()
