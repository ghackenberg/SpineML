"""Progressive wait configuration/metadata tests: no CUDA work or real simulation."""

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
from SpineML.Control.RLPolicy.Shared.TrainingSetup import (
    _environment_config, build_training_context, validate_training_context,
)
from SpineML.GlobalEvaluation.GlobalSimulationEvaluation import (
    GlobalSimulationEvaluation, GlobalSimulationWeights,
)
from tools import monte_carlo_reports, monte_carlo_training, train_rl_policy
from tools.training_checkpoints import (
    checkpoint_manifest, checkpoint_path, read_resume_manifest, training_settings,
    training_signature, validate_resumed_model, validate_wait_penalty_configuration,
)


class ProgressiveWaitConfigurationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "run"
        self.factory = self.root / "factory.py"
        self.factory.write_text("# Not executed in these tests\n", encoding="utf-8")

    def parse(self, *arguments):
        with patch("sys.argv", ["train_rl_policy.py", "--output", str(self.output), *arguments]):
            return train_rl_policy.parse_arguments()

    @staticmethod
    def evaluation():
        return GlobalSimulationEvaluation(
            GlobalSimulationWeights(5.0, 4.0, 1.0, 1.0, 3.0, 4.0, 3.0),
            baseline_reference_values={name: 1.0 for name in (
                "makespan", "total_tardiness", "total_transport_time", "tool_change_time")},
        )

    def context(self, mode="constant", cap=10, rate=0.0001):
        config = {name: 0 for name in CAPACITY_NAMES}
        config.update(max_actions=1, voluntary_wait_penalty=rate,
                      voluntary_wait_penalty_mode=mode, voluntary_wait_penalty_cap=cap)
        return build_training_context(self.factory, self.evaluation(), config)

    def write_manifest(self, manifest):
        (self.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def manifest(self, *, mode="progressive", cap=10, legacy=False):
        _, args = self.parse("--voluntary-wait-penalty", "0.0001", "--voluntary-wait-penalty-mode", mode,
                             "--voluntary-wait-penalty-cap", str(cap))
        manifest = {
            "algorithm": "TianshouREINFORCE", "artifact_context": self.context(mode, cap),
            "baseline": {"elapsed_seconds": 0.1},
            "hyperparameters": {"voluntary_wait_penalty": 0.0001,
                                "voluntary_wait_penalty_mode": mode, "voluntary_wait_penalty_cap": cap},
            "runtime": {"torch_version": "test", "voluntary_wait_penalty_mode": mode,
                        "voluntary_wait_penalty_cap": cap},
            **checkpoint_manifest(args, ".pt"),
        }
        if legacy:
            for section in (manifest["training_settings"], manifest["hyperparameters"],
                            manifest["runtime"], manifest["artifact_context"]["environment"]):
                section.pop("voluntary_wait_penalty_mode", None)
                section.pop("voluntary_wait_penalty_cap", None)
        self.output.mkdir()
        self.write_manifest(manifest)
        checkpoint_path(self.output, manifest).write_bytes(b"not-loaded-by-tests")
        return manifest

    @staticmethod
    def fake_torch():
        return SimpleNamespace(__version__="test", version=SimpleNamespace(cuda=None),
                               cuda=SimpleNamespace(is_available=Mock(return_value=False),
                                                    get_device_name=Mock(return_value="mock-gpu")))

    def test_cli_defaults_preserve_constant_and_explicit_progressive_is_signed(self):
        _, args = self.parse()
        self.assertEqual(args.voluntary_wait_penalty, 0.0)
        self.assertEqual(args.voluntary_wait_penalty_mode, "constant")
        self.assertEqual(args.voluntary_wait_penalty_cap, 10)
        del args.voluntary_wait_penalty_mode, args.voluntary_wait_penalty_cap
        self.assertEqual(training_settings(args)["voluntary_wait_penalty_mode"], "constant")
        self.assertEqual(training_settings(args)["voluntary_wait_penalty_cap"], 10)
        _, args = self.parse("--voluntary-wait-penalty-mode", "progressive", "--voluntary-wait-penalty-cap", "7")
        settings = checkpoint_manifest(args, ".pt")["training_settings"]
        self.assertEqual(settings["voluntary_wait_penalty_mode"], "progressive")
        self.assertEqual(settings["voluntary_wait_penalty_cap"], 7)

    def test_cli_rejects_unknown_mode_or_nonpositive_noninteger_cap(self):
        for flag, value in (("--voluntary-wait-penalty-mode", "automatic"),
                            *(('--voluntary-wait-penalty-cap', value)
                              for value in ("0", "-1", "2.5", "true", "nan", "inf"))):
            with self.subTest(flag=flag, value=value), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.parse(flag, value)

    def test_context_records_mode_and_cap_without_changing_net_schema_or_cost_weights(self):
        plain, progressive = self.context(), self.context("progressive", 7)
        for name in ("schema_version", "observation_schema", "global_weights", "baseline_reference_values"):
            self.assertEqual(plain[name], progressive[name])
        _, _, config = validate_training_context(progressive)
        self.assertEqual(config["voluntary_wait_penalty_mode"], "progressive")
        self.assertEqual(config["voluntary_wait_penalty_cap"], 7)
        with self.assertRaisesRegex(ValueError, "abweichen|weichen"):
            validate_training_context(progressive, env_config={"voluntary_wait_penalty_mode": "constant"})
        with self.assertRaisesRegex(ValueError, "abweichen|weichen"):
            validate_training_context(progressive, env_config={"voluntary_wait_penalty_cap": 10})

    def test_legacy_context_defaults_only_local_copy_and_remains_otherwise_strict(self):
        context = self.context()
        for name in ("voluntary_wait_penalty_mode", "voluntary_wait_penalty_cap"):
            del context["environment"][name]
        before = deepcopy(context)
        _, _, restored = validate_training_context(context)
        self.assertEqual(restored["voluntary_wait_penalty_mode"], "constant")
        self.assertEqual(restored["voluntary_wait_penalty_cap"], 10)
        self.assertEqual(context, before)
        del context["environment"]["max_actions"]
        with self.assertRaisesRegex(ValueError, "alle Environment"):
            validate_training_context(context)

    def test_configuration_rejects_bad_mode_and_cap_types(self):
        config = self.context()["environment"]
        for name, values in (("voluntary_wait_penalty_mode", (None, True, 1, [], "unknown")),
                             ("voluntary_wait_penalty_cap", (None, True, False, 0, -1, 1.5, "10", float("inf")))):
            for value in values:
                bad = {**config, name: value}
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    _environment_config(bad)

    def test_legacy_resume_preserves_raw_signature_and_constant_semantics(self):
        manifest = self.manifest(mode="constant", legacy=True)
        before = (self.output / "manifest.json").read_bytes()
        signature = training_signature(manifest)
        _, args = self.parse("--resume", str(self.output))
        self.assertEqual(args.voluntary_wait_penalty_mode, "constant")
        self.assertEqual(args.voluntary_wait_penalty_cap, 10)
        restored = read_resume_manifest(self.output)
        validate_training_context(restored["artifact_context"])
        self.assertNotIn("voluntary_wait_penalty_mode", restored["training_settings"])
        self.assertNotIn("voluntary_wait_penalty_cap", restored["artifact_context"]["environment"])
        self.assertEqual(training_signature(restored), signature)
        self.assertEqual((self.output / "manifest.json").read_bytes(), before)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.parse("--resume", str(self.output), "--voluntary-wait-penalty-mode", "progressive")

    def test_resume_restores_progressive_and_cap_and_refuses_changes(self):
        self.manifest(cap=7)
        _, args = self.parse("--resume", str(self.output))
        self.assertEqual(args.voluntary_wait_penalty_mode, "progressive")
        self.assertEqual(args.voluntary_wait_penalty_cap, 7)
        for flag, value in (("--voluntary-wait-penalty-mode", "constant"),
                            ("--voluntary-wait-penalty-cap", "8"), ("--voluntary-wait-penalty", "0.001")):
            with self.subTest(flag=flag), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.parse("--resume", str(self.output), flag, value)

    def test_mode_and_cap_in_context_and_settings_are_signature_bound(self):
        manifest = self.manifest()
        model = SimpleNamespace(training_run_id=manifest["training_run_id"],
                                training_signature=training_signature(manifest), observation_space=None,
                                action_space=None, network_schema=None)
        validate_resumed_model(model, manifest, None, None, None)
        for section in ("environment", "training_settings"):
            for name, value in (("voluntary_wait_penalty_mode", "constant"), ("voluntary_wait_penalty_cap", 11)):
                changed = deepcopy(manifest)
                target = changed["artifact_context"][section] if section == "environment" else changed[section]
                target[name] = value
                self.assertNotEqual(training_signature(manifest), training_signature(changed))
                with self.subTest(section=section, name=name), self.assertRaisesRegex(ValueError, "verändert"):
                    validate_resumed_model(model, changed, None, None, None)

    def test_resume_validates_all_mode_cap_metadata_and_types(self):
        manifest = self.manifest()
        for section in ("environment", "training_settings", "runtime", "hyperparameters", "top"):
            for name, value in (("voluntary_wait_penalty_mode", "constant"),
                                ("voluntary_wait_penalty_mode", None),
                                ("voluntary_wait_penalty_cap", 7), ("voluntary_wait_penalty_cap", True)):
                changed = deepcopy(manifest)
                target = changed["artifact_context"][section] if section == "environment" else (
                    changed if section == "top" else changed[section])
                target[name] = value
                self.write_manifest(changed)
                with self.subTest(section=section, name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    read_resume_manifest(self.output)

    def test_metadata_separates_progressive_units_from_simple_wait_count(self):
        for mode, rate, expected in (("constant", 0.0001, "terminal_plus_voluntary_wait_penalty"),
                                     ("progressive", 0.0001, "terminal_plus_progressive_voluntary_wait_penalty"),
                                     ("progressive", 0.0, "terminal_global_cost")):
            metadata = monte_carlo_reports.reward_metadata(rate, mode, 7)
            self.assertEqual(metadata["reward_mode"], expected)
            self.assertEqual(metadata["voluntary_wait_penalty_mode"], mode)
            self.assertEqual(metadata["voluntary_wait_penalty_cap"], 7)
            self.assertIn("unchanged", metadata["reward_semantics"]["global_cost"])
            if mode == "progressive":
                self.assertIn("episode_wait_penalty_units", metadata["reward_semantics"]["wait_penalty_units"])
                self.assertIn("min(streak, cap)", metadata["reward_semantics"]["wait_penalty_rule"])

    def test_manifest_runtime_finished_and_error_reports_label_progressive_mode(self):
        _, args = self.parse("--voluntary-wait-penalty", "0.0001", "--voluntary-wait-penalty-mode", "progressive",
                             "--voluntary-wait-penalty-cap", "7")
        self.output.mkdir()
        baseline = {"elapsed_seconds": 0.1}
        model = SimpleNamespace(gamma=1.0, baseline_mode="none", device=SimpleNamespace(type="cpu"))
        with (patch.dict("sys.modules", {"torch": self.fake_torch()}),
              patch.object(monte_carlo_reports.importlib.metadata, "version", return_value="test")):
            runtime, manifest = monte_carlo_reports.write_manifest(args, self.context("progressive", 7), baseline, model, 1)
        for metadata in (runtime, manifest, manifest["hyperparameters"], manifest["training_settings"]):
            self.assertEqual(metadata["voluntary_wait_penalty_mode"], "progressive")
            self.assertEqual(metadata["voluntary_wait_penalty_cap"], 7)
        reports = monte_carlo_reports.MonteCarloReports(args, runtime, baseline, 0)
        for status in ("finished", "failed", "interrupted"):
            reports.write_report({"status": status})
            saved = json.loads((self.output / "training_report.json").read_text())
            self.assertEqual(saved["reward_mode"], "terminal_plus_progressive_voluntary_wait_penalty")
            self.assertEqual(saved["reward_semantics"], manifest["reward_semantics"])

    def test_training_rejects_config_mismatch_before_environment_or_model_creation(self):
        _, args = self.parse("--voluntary-wait-penalty", "0.0001", "--voluntary-wait-penalty-mode", "progressive")
        context = self.context("constant")
        with self.assertRaisesRegex(ValueError, "voluntary_wait_penalty_mode"):
            monte_carlo_training.train_monte_carlo(args, context, {}, 0)
        args.voluntary_wait_penalty_mode, args.voluntary_wait_penalty_cap = "constant", 7
        with self.assertRaisesRegex(ValueError, "voluntary_wait_penalty_cap"):
            monte_carlo_training.train_monte_carlo(args, context, {}, 0)

    def test_progressive_positive_rate_still_rejects_terminal_only_baseline(self):
        for rate in ("0.0001", "0"):
            arguments = ("--baseline-mode", "past-episode-mean", "--voluntary-wait-penalty", rate,
                         "--voluntary-wait-penalty-mode", "progressive")
            if rate == "0":
                _, args = self.parse(*arguments)
                self.assertEqual(args.voluntary_wait_penalty_mode, "progressive")
            else:
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    self.parse(*arguments)
        with self.assertRaisesRegex(ValueError, "Zwischenrewards"):
            validate_wait_penalty_configuration({"voluntary_wait_penalty": 0.0001,
                "voluntary_wait_penalty_mode": "progressive", "voluntary_wait_penalty_cap": 10,
                "baseline_mode": "past-episode-mean"}, self.context("progressive"))

    def test_normal_training_passes_progressive_fields_into_context(self):
        parser, args = self.parse("--voluntary-wait-penalty", "0.0001", "--voluntary-wait-penalty-mode", "progressive",
                                  "--voluntary-wait-penalty-cap", "7")
        args.baseline_seeds, args.evaluation_seeds = [31, 32], [91, 92]
        baseline = {"limit_calibration": {"max_simulation_time": 222.0}}
        setup = SimpleNamespace(
            load_app_configuration=Mock(return_value={"model_file": "factory.py"}),
            calibrate_references=Mock(return_value=(object(), baseline)),
            build_training_context=Mock(return_value={"environment": {}}), validate_training_context=Mock())
        torch = SimpleNamespace(ones=Mock(), set_num_threads=Mock(),
                                cuda=SimpleNamespace(is_available=Mock(return_value=True), synchronize=Mock()))
        train = Mock()
        with (patch.dict("sys.modules", {"torch": torch, "tianshou": SimpleNamespace(__version__="test"),
                "SpineML.Control.RLPolicy.Shared.TrainingSetup": setup,
                "SpineML.Control.RLPolicy.Shared.RLObservationEncoder": SimpleNamespace(CAPACITY_NAMES=()),
                "tools.monte_carlo_training": SimpleNamespace(train_monte_carlo=train)}), redirect_stdout(StringIO())):
            train_rl_policy._run_training(parser, args)
        config = setup.build_training_context.call_args.args[2]
        self.assertEqual(config["voluntary_wait_penalty_mode"], "progressive")
        self.assertEqual(config["voluntary_wait_penalty_cap"], 7)

    def test_resume_runtime_uses_saved_progressive_mode_without_rewriting_manifest(self):
        manifest = self.manifest(cap=7)
        _, args = self.parse("--resume", str(self.output))
        before = (self.output / "manifest.json").read_bytes()
        environment = SimpleNamespace(observation_space="observation", action_space="actions",
                                      unwrapped=SimpleNamespace(encoder=SimpleNamespace(network_schema="schema")), close=Mock())
        model = SimpleNamespace(training_run_id=manifest["training_run_id"], training_signature=training_signature(manifest),
            observation_space="observation", action_space="actions", network_schema="schema", gamma=1.0,
            baseline_mode="none", device="cuda", episodes_collected=0, learn=Mock(), save=Mock())
        model_class = Mock()
        model_class.load_training_checkpoint.return_value = model
        reports = Mock()
        with (patch.dict("sys.modules", {"torch": self.fake_torch(),
                "SpineML.Control.RLPolicy.MonteCarlo.MonteCarloModel": SimpleNamespace(MonteCarloModel=model_class),
                "SpineML.Control.RLPolicy.Shared.TrainingSetup": SimpleNamespace(
                    EnvironmentCreator=Mock(return_value=Mock(return_value=environment)))}),
              patch.object(monte_carlo_training, "write_manifest") as writer,
              patch.object(monte_carlo_training, "checkpoint_callback", return_value=Mock()),
              patch.object(monte_carlo_training, "MonteCarloReports", return_value=reports) as reports_class,
              redirect_stdout(StringIO())):
            monte_carlo_training.train_monte_carlo(args, manifest["artifact_context"], manifest["baseline"], 0)
        runtime = reports_class.call_args.args[1]
        self.assertEqual(runtime["voluntary_wait_penalty_mode"], "progressive")
        self.assertEqual(runtime["voluntary_wait_penalty_cap"], 7)
        self.assertEqual(runtime["reward_mode"], "terminal_plus_progressive_voluntary_wait_penalty")
        self.assertEqual((self.output / "manifest.json").read_bytes(), before)
        writer.assert_not_called()
        model.learn.assert_called_once_with(args.episodes, resume=True, checkpoint_callback=ANY)


if __name__ == "__main__":
    unittest.main()
