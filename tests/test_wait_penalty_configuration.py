"""Wait-penalty configuration/metadata checks without GPU work or simulation."""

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

from SpineML.Control.RLPolicy.Shared.RLObservationEncoder import CAPACITY_NAMES
from SpineML.Control.RLPolicy.Shared.TrainingSetup import build_training_context, validate_training_context
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationEvaluation, GlobalSimulationWeights
from tools import monte_carlo_reports, monte_carlo_training, train_rl_policy
from tools.training_checkpoints import (
    checkpoint_manifest, checkpoint_path, read_resume_manifest, training_settings,
    training_signature, validate_resumed_model, validate_wait_penalty_configuration,
)


class WaitPenaltyConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "run"
        self.factory = self.root / "factory.py"
        self.factory.write_text("# Fixture; must never be executed\n", encoding="utf-8")

    def _parse(self, *arguments):
        with patch("sys.argv", ["train_rl_policy.py", "--output", str(self.output), *arguments]):
            return train_rl_policy.parse_arguments()

    def _context(self, penalty=0.0):
        evaluation = GlobalSimulationEvaluation(
            GlobalSimulationWeights(5.0, 4.0, 1.0, 1.0, 3.0, 4.0, 3.0),
            baseline_reference_values={name: 1.0 for name in (
                "makespan", "total_tardiness", "total_transport_time", "tool_change_time",
            )},
        )
        config = {name: 0 for name in CAPACITY_NAMES}
        config.update(max_actions=1, voluntary_wait_penalty=penalty)
        return build_training_context(self.factory, evaluation, config)

    def _manifest(self, *, penalty=0.0, legacy=False):
        _, args = self._parse("--voluntary-wait-penalty", str(penalty))
        manifest = {
            "algorithm": "TianshouREINFORCE",
            "artifact_context": self._context(penalty),
            "baseline": {"elapsed_seconds": 0.1},
            "hyperparameters": {"voluntary_wait_penalty": penalty},
            "runtime": {"torch_version": "test", "voluntary_wait_penalty": penalty},
            **checkpoint_manifest(args, ".pt"),
        }
        if legacy:
            for section in (manifest["training_settings"], manifest["hyperparameters"],
                            manifest["runtime"], manifest["artifact_context"]["environment"]):
                section.pop("voluntary_wait_penalty")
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

    def test_cli_default_is_zero_and_explicit_nonnegative_floats_are_signed(self):
        _, args = self._parse()
        self.assertEqual(args.voluntary_wait_penalty, 0.0)
        self.assertEqual(args.gamma, 1.0)
        self.assertEqual(args.baseline_mode, "none")
        del args.voluntary_wait_penalty
        self.assertEqual(training_settings(args)["voluntary_wait_penalty"], 0.0)
        for value in ("0", "0.0001", "1.5"):
            with self.subTest(value=value):
                _, args = self._parse("--voluntary-wait-penalty", value)
                self.assertEqual(args.voluntary_wait_penalty, float(value))
                self.assertEqual(checkpoint_manifest(args, ".pt")["training_settings"]["voluntary_wait_penalty"], float(value))

    def test_cli_rejects_negative_nonfinite_and_non_numeric_rates(self):
        for value in ("-1", "nan", "inf", "-inf", "true", "bad"):
            with self.subTest(value=value), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self._parse("--voluntary-wait-penalty", value)

    def test_nonzero_penalty_rejects_terminal_only_baseline(self):
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit):
            self._parse("--baseline-mode", "past-episode-mean", "--voluntary-wait-penalty", "0.0001")
        self.assertIn("Zwischenrewards", stderr.getvalue())
        _, args = self._parse("--baseline-mode", "past-episode-mean", "--voluntary-wait-penalty", "0")
        self.assertEqual(args.baseline_mode, "past-episode-mean")

    def test_context_contains_rate_without_changing_schema_or_cost_weights(self):
        plain, shaped = self._context(), self._context(0.0001)
        self.assertEqual(shaped["environment"]["voluntary_wait_penalty"], 0.0001)
        self.assertEqual(plain["schema_version"], shaped["schema_version"])
        self.assertEqual(plain["observation_schema"], shaped["observation_schema"])
        self.assertEqual(plain["global_weights"], shaped["global_weights"])
        self.assertEqual(plain["baseline_reference_values"], shaped["baseline_reference_values"])
        _, _, config = validate_training_context(shaped)
        self.assertEqual(config["voluntary_wait_penalty"], 0.0001)

    def test_legacy_context_defaults_only_local_copy_and_remains_strict(self):
        context = self._context()
        del context["environment"]["voluntary_wait_penalty"]
        original = deepcopy(context)
        _, _, config = validate_training_context(context)
        self.assertEqual(config["voluntary_wait_penalty"], 0.0)
        self.assertEqual(context, original)
        for missing in ("response_timeout", "max_actions"):
            changed = deepcopy(context)
            del changed["environment"][missing]
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, "alle Environment"):
                validate_training_context(changed)
        changed = deepcopy(context)
        changed["environment"]["unknown_setting"] = 0
        with self.assertRaisesRegex(ValueError, "alle Environment"):
            validate_training_context(changed)

    def test_context_rate_cannot_be_overridden_on_load(self):
        for stored, requested in ((0.0, 0.0001), (0.0001, 0.0)):
            with self.subTest(stored=stored), self.assertRaisesRegex(ValueError, "angeforderten Environment"):
                validate_training_context(self._context(stored), env_config={"voluntary_wait_penalty": requested})

    def test_context_rejects_invalid_rate(self):
        original = self._context()
        for value in (True, False, None, "0.1", -1, float("nan"), float("inf")):
            context = deepcopy(original)
            context["environment"]["voluntary_wait_penalty"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "voluntary_wait_penalty"):
                validate_training_context(context)

    def test_normal_training_passes_rate_into_environment_configuration(self):
        parser, args = self._parse("--voluntary-wait-penalty", "0.0001", "--max-simulation-time", "10")
        evaluation = object()
        setup = SimpleNamespace(
            build_training_context=Mock(return_value={"environment": {}, "model_file": str(self.factory)}),
            calibrate_references=Mock(return_value=(evaluation, {})),
            load_app_configuration=Mock(return_value={"model_file": str(self.factory), "test_seeds": [101]}),
            validate_training_context=Mock(),
        )
        torch = SimpleNamespace(ones=Mock(), set_num_threads=Mock(),
                                cuda=SimpleNamespace(is_available=Mock(return_value=True), synchronize=Mock()))
        train = Mock()
        with (
            patch.dict("sys.modules", {
                "torch": torch, "tianshou": SimpleNamespace(__version__="test"),
                "SpineML.Control.RLPolicy.Shared.TrainingSetup": setup,
                "SpineML.Control.RLPolicy.Shared.RLObservationEncoder": SimpleNamespace(CAPACITY_NAMES=()),
                "tools.monte_carlo_training": SimpleNamespace(train_monte_carlo=train),
            }), redirect_stdout(StringIO()),
        ):
            train_rl_policy._run_training(parser, args)
        self.assertEqual(setup.build_training_context.call_args.args[2]["voluntary_wait_penalty"], 0.0001)
        train.assert_called_once()

    def test_legacy_resume_preserves_raw_manifest_and_signature(self):
        manifest = self._manifest(legacy=True)
        before = (self.output / "manifest.json").read_bytes()
        signature = training_signature(manifest)
        _, args = self._parse("--resume", str(self.output))
        self.assertEqual(args.voluntary_wait_penalty, 0.0)
        restored = read_resume_manifest(self.output)
        self.assertNotIn("voluntary_wait_penalty", restored["training_settings"])
        self.assertNotIn("voluntary_wait_penalty", restored["artifact_context"]["environment"])
        validate_training_context(restored["artifact_context"])
        self.assertEqual(training_signature(restored), signature)
        self.assertEqual((self.output / "manifest.json").read_bytes(), before)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self._parse("--resume", str(self.output), "--voluntary-wait-penalty", "0.0001")

    def test_resume_restores_penalty_and_cannot_change_it(self):
        self._manifest(penalty=0.0001)
        _, args = self._parse("--resume", str(self.output))
        self.assertEqual(args.voluntary_wait_penalty, 0.0001)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self._parse("--resume", str(self.output), "--voluntary-wait-penalty", "0")

    def test_rate_in_context_and_settings_is_signature_bound(self):
        manifest = self._manifest(penalty=0.0001)
        model = SimpleNamespace(training_run_id=manifest["training_run_id"], training_signature=training_signature(manifest),
                                observation_space=None, action_space=None, network_schema=None)
        validate_resumed_model(model, manifest, None, None, None)
        for section in ("environment", "training_settings"):
            changed = deepcopy(manifest)
            target = changed["artifact_context"][section] if section == "environment" else changed[section]
            target["voluntary_wait_penalty"] = 0.0
            self.assertNotEqual(training_signature(changed), training_signature(manifest))
            with self.subTest(section=section), self.assertRaisesRegex(ValueError, "verändert"):
                validate_resumed_model(model, changed, None, None, None)

    def test_resume_rejects_invalid_rate_and_contradictory_metadata(self):
        original = self._manifest(penalty=0.0001)
        for value in (True, -1, None, "0.0001", float("nan"), float("inf")):
            changed = deepcopy(original)
            changed["training_settings"]["voluntary_wait_penalty"] = value
            self._write_manifest(changed)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "voluntary_wait_penalty"):
                read_resume_manifest(self.output)
        for section in ("environment", "hyperparameters", "runtime"):
            changed = deepcopy(original)
            target = changed["artifact_context"][section] if section == "environment" else changed[section]
            target["voluntary_wait_penalty"] = 0.0
            self._write_manifest(changed)
            with self.subTest(section=section), self.assertRaisesRegex(ValueError, "widersprechen"):
                read_resume_manifest(self.output)

    def test_resume_rejects_nonzero_penalty_with_terminal_baseline(self):
        manifest = self._manifest(penalty=0.0001)
        manifest["training_settings"]["baseline_mode"] = "past-episode-mean"
        self._write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "Zwischenrewards"):
            read_resume_manifest(self.output)

    def test_new_manifest_runtime_and_reports_label_base_and_training_rewards(self):
        for penalty in (0.0, 0.0001):
            with self.subTest(penalty=penalty):
                self.output = self.root / ("plain" if penalty == 0 else "penalized")
                _, args = self._parse("--voluntary-wait-penalty", str(penalty))
                self.output.mkdir()
                model = SimpleNamespace(gamma=1.0, baseline_mode="none", device=SimpleNamespace(type="cpu"))
                baseline = {"elapsed_seconds": 0.1}
                context = self._context(penalty)
                with (patch.dict("sys.modules", {"torch": self._fake_torch()}),
                      patch.object(monte_carlo_reports.importlib.metadata, "version", return_value="test")):
                    runtime, manifest = monte_carlo_reports.write_manifest(args, context, baseline, model, 1)
                mode = "terminal_plus_voluntary_wait_penalty" if penalty else "terminal_global_cost"
                self.assertEqual(manifest["training_settings"]["voluntary_wait_penalty"], penalty)
                self.assertEqual(manifest["hyperparameters"]["voluntary_wait_penalty"], penalty)
                self.assertEqual(manifest["artifact_context"], context)
                self.assertEqual(manifest["baseline"], baseline)
                for metadata in (runtime, manifest):
                    self.assertEqual(metadata["voluntary_wait_penalty"], penalty)
                    self.assertEqual(metadata["reward_mode"], mode)
                    self.assertIn("unchanged", metadata["reward_semantics"]["base_terminal_reward"])
                    self.assertIn("episode_wait_penalty", metadata["reward_semantics"]["episode_training_return"])
                reports = monte_carlo_reports.MonteCarloReports(args, runtime, baseline, 0)
                for status in ("finished", "failed", "interrupted"):
                    reports.write_report({"status": status})
                    written = json.loads((self.output / "training_report.json").read_text(encoding="utf-8"))
                    self.assertEqual(written["voluntary_wait_penalty"], penalty)
                    self.assertEqual(written["reward_mode"], mode)
                    self.assertEqual(written["runtime"]["reward_mode"], mode)
                    self.assertEqual(written["reward_semantics"], manifest["reward_semantics"])

    def test_manifest_and_training_entrypoint_reject_context_mismatch_before_model_creation(self):
        _, args = self._parse("--voluntary-wait-penalty", "0.0001")
        context = self._context()
        with patch.dict("sys.modules", {"torch": SimpleNamespace()}):
            with self.assertRaisesRegex(ValueError, "widersprechen"):
                monte_carlo_reports.write_manifest(args, context, {}, SimpleNamespace(gamma=1.0), 1)
        with self.assertRaisesRegex(ValueError, "widersprechen"):
            monte_carlo_training.train_monte_carlo(args, context, {}, 0)
        with self.assertRaisesRegex(ValueError, "Zwischenrewards"):
            validate_wait_penalty_configuration({"voluntary_wait_penalty": 0.0001, "baseline_mode": "past-episode-mean"},
                                                self._context(0.0001))

    def test_resume_runtime_uses_saved_rate_without_rewriting_manifest(self):
        manifest = self._manifest(penalty=0.0001)
        _, args = self._parse("--resume", str(self.output))
        before = (self.output / "manifest.json").read_bytes()
        environment = SimpleNamespace(observation_space="observation", action_space="actions",
                                      unwrapped=SimpleNamespace(encoder=SimpleNamespace(network_schema="schema")), close=Mock())
        model = SimpleNamespace(
            training_run_id=manifest["training_run_id"], training_signature=training_signature(manifest),
            observation_space="observation", action_space="actions", network_schema="schema",
            gamma=1.0, baseline_mode="none", device="cuda", episodes_collected=0, learn=Mock(), save=Mock(),
        )
        model_class = Mock()
        model_class.load_training_checkpoint.return_value = model
        reports = Mock()
        with (
            patch.dict("sys.modules", {
                "torch": self._fake_torch(),
                "SpineML.Control.RLPolicy.MonteCarlo.MonteCarloModel": SimpleNamespace(MonteCarloModel=model_class),
                "SpineML.Control.RLPolicy.Shared.TrainingSetup": SimpleNamespace(EnvironmentCreator=Mock(return_value=Mock(return_value=environment))),
            }),
            patch.object(monte_carlo_training, "write_manifest") as writer,
            patch.object(monte_carlo_training, "checkpoint_callback", return_value=Mock()),
            patch.object(monte_carlo_training, "MonteCarloReports", return_value=reports) as reports_class,
            redirect_stdout(StringIO()),
        ):
            monte_carlo_training.train_monte_carlo(args, manifest["artifact_context"], manifest["baseline"], 0)
        runtime = reports_class.call_args.args[1]
        self.assertEqual(runtime["voluntary_wait_penalty"], 0.0001)
        self.assertEqual(runtime["reward_mode"], "terminal_plus_voluntary_wait_penalty")
        self.assertEqual((self.output / "manifest.json").read_bytes(), before)
        writer.assert_not_called()
        model.learn.assert_called_once_with(args.episodes, resume=True, checkpoint_callback=ANY)
        environment.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
