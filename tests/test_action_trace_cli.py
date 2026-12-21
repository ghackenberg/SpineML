"""CPU-only CLI checks with fake inference; never loads a trained checkpoint."""

from __future__ import annotations

import builtins
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import trace_rl_actions


class ActionTraceCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.run = self.root / "frozen_run"
        self.run.mkdir()
        self.output = self.root / "diagnostics"
        self.factory = self.root / "factory.py"
        self.factory.write_text("# CPU fixture: never executed\n", encoding="utf-8")
        self.checkpoint = self.run / "model.pt"
        self.checkpoint.write_bytes(b"not a model; must not be loaded by these tests")
        self.manifest = {
            "algorithm": "TianshouREINFORCE", "policy_class": "MonteCarloPolicy",
            "checkpoint_file": "model.pt", "train_seeds": [1, 2],
            "baseline": {"seeds": [31, 32]}, "validation_seeds": [61],
            "evaluation_seeds": [81, 82],
            "artifact_context": {
                "schema_version": 6, "model_file": str(self.factory),
                "model_sha256": trace_rl_actions.sha256(self.factory),
                "global_weights": {"makespan": 1}, "baseline_reference_values": {"makespan": 1},
                "environment": {"max_simulation_time": 100, "response_timeout": 5, "max_actions": 4},
                "observation_schema": {"fixture": True},
            },
        }
        self.write_manifest()

    def write_manifest(self):
        (self.run / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def plan(self, **options):
        return trace_rl_actions.build_plan(self.run, self.output, **options)

    def arguments(self, *extra):
        return ["--run-dir", str(self.run), "--output-dir", str(self.output), *extra]

    def runtime(self):
        class FakePolicy:
            def __init__(self):
                self.set_training_mode = Mock()
                self.requires_grad_ = Mock()

        policy = FakePolicy()
        network = SimpleNamespace(policy=policy, observation_space="observation", action_space="action",
                                  network_schema={"fixture": "schema"})
        numpy_random = SimpleNamespace(get_state=Mock(return_value="outer numpy state"), set_state=Mock())
        torch = SimpleNamespace(
            device=Mock(return_value="cuda"), ones=Mock(), set_num_threads=Mock(),
            cuda=SimpleNamespace(is_available=Mock(return_value=True), synchronize=Mock(),
                                 current_device=Mock(return_value=0)),
            random=SimpleNamespace(fork_rng=Mock(side_effect=lambda **options: nullcontext())),
        )
        environments = []

        def make_environment(*args, **kwargs):
            environment = SimpleNamespace(observation_space="observation", action_space="action",
                                          encoder=SimpleNamespace(network_schema=network.network_schema), close=Mock())
            environments.append(environment)
            return environment

        def trace(network_arg, environment, seed, *, deterministic, trace_decisions, stream, policy_seed=None):
            mode = "argmax" if deterministic else "sampling"
            stream.write(json.dumps({"seed": seed, "mode": mode}) + "\n")
            return {"seed": seed, "mode": mode, "decisions": trace_decisions,
                    "wait_selections": 1, "non_wait_selections": trace_decisions - 1,
                    "stop_reason": "diagnostic_prefix_complete", "episode_result": None}

        runtime = SimpleNamespace(
            np=SimpleNamespace(random=numpy_random), torch=torch, policy_class=FakePolicy,
            algorithm_class=SimpleNamespace(load=Mock(return_value=network)),
            checkpoint_path=Mock(return_value=self.checkpoint),
            validate_context=Mock(return_value=(self.factory, "evaluation", {"max_actions": 4})),
            environment_class=Mock(side_effect=make_environment), trace_prefix=Mock(side_effect=trace),
        )
        return runtime, network, environments

    def test_parser_defaults_and_explicit_prefix_options(self):
        defaults = trace_rl_actions.build_parser().parse_args(self.arguments())
        self.assertEqual(defaults.trace_decisions, 100)
        self.assertEqual(defaults.modes, ["argmax", "sampling"])
        self.assertIsNone(defaults.seeds)
        self.assertIsNone(defaults.policy_seed)
        selected = trace_rl_actions.build_parser().parse_args(
            self.arguments("--seeds", "91", "92", "--trace-decisions", "7", "--modes", "sampling",
                           "--policy-seed", "501"))
        self.assertEqual(selected.seeds, [91, 92])
        self.assertEqual(selected.trace_decisions, 7)
        self.assertEqual(selected.modes, ["sampling"])
        self.assertEqual(selected.policy_seed, 501)

    def test_parser_rejects_nonpositive_prefix_invalid_seed_and_unknown_mode(self):
        for extra in (("--trace-decisions", "0"), ("--trace-decisions", "-1"),
                      ("--seeds", "-1"), ("--seeds", str(2**64)), ("--modes", "greedy"),
                      ("--policy-seed", "-1"), ("--policy-seed", str(2**64)), ("--policy-seed", "True")):
            with self.subTest(extra=extra), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                trace_rl_actions.build_parser().parse_args(self.arguments(*extra))

    def test_help_and_preflight_never_import_torch_numpy_or_simulation(self):
        original_import = builtins.__import__

        def standard_library_only(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "numpy", "tianshou", "SpineML"}:
                raise AssertionError(f"Unexpected runtime import: {name}")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=standard_library_only):
            plan = self.plan()
            self.assertEqual(plan["test_seeds"], [81, 82])
            self.assertFalse(self.output.exists())
            with redirect_stdout(StringIO()), self.assertRaises(SystemExit) as caught:
                trace_rl_actions.main(["--help"])
            self.assertEqual(caught.exception.code, 0)

    def test_invalid_preflight_exits_before_runtime_import_or_output_creation(self):
        with patch.object(trace_rl_actions, "_load_runtime") as load_runtime:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                trace_rl_actions.main(self.arguments("--seeds", "1"))
        load_runtime.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_seed_groups_reject_overlap_duplicates_and_invalid_manifest_seeds(self):
        for seeds in ([1], [31], [61], [81, 81], [-1], [True], [2**64], []):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                self.plan(seeds=seeds)
        self.manifest["evaluation_seeds"] = [False]
        self.write_manifest()
        with self.assertRaises(ValueError):
            self.plan()

    def test_rejects_duplicate_modes_and_invalid_prefix(self):
        for options in ({"modes": ["argmax", "argmax"]}, {"modes": []},
                        {"trace_decisions": 0}, {"trace_decisions": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.plan(**options)

    def test_independent_policy_seed_has_own_validation_and_does_not_change_simulation_seeds(self):
        default = self.plan()
        self.assertIsNone(default["policy_seed"])
        self.assertEqual(default["policy_seed_mode"], "simulation_seed")
        for value in (0, 1, 501, 2**64 - 1):
            with self.subTest(value=value):
                plan = self.plan(policy_seed=value)
                self.assertEqual(plan["test_seeds"], [81, 82])
                self.assertEqual(plan["policy_seed"], value)
                self.assertEqual(plan["policy_seed_mode"], "independent")
        for value in (True, False, -1, 2**64, 501.0, "501"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.plan(policy_seed=value)
        # A policy RNG seed is not a simulation seed: overlap with training is allowed.
        self.assertEqual(self.plan(policy_seed=1)["policy_seed"], 1)

    def test_output_must_be_new_even_when_existing_directory_is_empty(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "neu"):
            self.plan()
        sentinel = self.output / "summary.json"
        sentinel.write_text("existing diagnostic", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.plan()
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "existing diagnostic")

    def test_output_cannot_be_inside_source_run_or_trained_models_or_checkpoint(self):
        for output in (self.run / "new", self.root / "trained_models" / "new",
                       self.root / "TRAINED_MODELS" / "new", self.root / "new.pt", self.root / "new.zip"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                trace_rl_actions.build_plan(self.run, output)
            self.assertFalse(output.exists())

    def test_checkpoint_must_be_plain_pt_filename(self):
        for filename in ("../model.pt", "sub/model.pt", "sub\\model.pt", "C:model.pt", "model.zip", ".", ""):
            self.manifest["checkpoint_file"] = filename
            self.write_manifest()
            with self.subTest(filename=filename), self.assertRaisesRegex(ValueError, "pt-Dateiname"):
                self.plan()

    def test_factory_override_requires_identical_content_not_identical_path(self):
        copied_factory = self.root / "relocated.py"
        copied_factory.write_bytes(self.factory.read_bytes())
        self.assertEqual(self.plan(model=copied_factory)["model"], copied_factory)
        copied_factory.write_text("different factory", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.plan(model=copied_factory)
        with self.assertRaisesRegex(ValueError, "kein NN-Checkpoint"):
            self.plan(model=self.checkpoint)

    def test_four_mocked_prefixes_have_fresh_environments_and_finished_summary(self):
        runtime, network, environments = self.runtime()
        plan = self.plan(trace_decisions=7)
        before = self.checkpoint.read_bytes()
        with patch.object(trace_rl_actions, "_load_runtime", return_value=runtime), redirect_stdout(StringIO()):
            report = trace_rl_actions.run_trace(plan)
        self.assertEqual(len(environments), 4)
        for environment in environments:
            environment.close.assert_called_once()
        self.assertEqual([call.kwargs["deterministic"] for call in runtime.trace_prefix.call_args_list],
                         [True, True, False, False])
        self.assertEqual([call.args[2] for call in runtime.trace_prefix.call_args_list], [81, 82, 81, 82])
        self.assertTrue(all(call.kwargs["trace_decisions"] == 7 for call in runtime.trace_prefix.call_args_list))
        self.assertTrue(all(call.kwargs["include_debug_info"] is False
                            for call in runtime.environment_class.call_args_list))
        network.policy.set_training_mode.assert_called_once_with(False)
        network.policy.requires_grad_.assert_called_once_with(False)
        runtime.algorithm_class.load.assert_called_once_with(self.checkpoint, device="cuda", seed=None)
        self.assertEqual(report["status"], "finished")
        self.assertEqual(report["scope"], "diagnostic_prefix_only")
        self.assertEqual(report["checkpoint_sha256_before"], report["checkpoint_sha256_after"])
        self.assertNotIn("artifact_context", report)
        self.assertEqual(self.checkpoint.read_bytes(), before)
        self.assertEqual(json.loads((self.output / "summary.json").read_text(encoding="utf-8")), report)
        self.assertEqual(sorted(path.name for path in self.output.glob("*.jsonl")),
                         ["argmax_seed81.jsonl", "argmax_seed82.jsonl", "sampling_seed81.jsonl", "sampling_seed82.jsonl"])
        self.assertEqual(report["policy_seed_mode"], "simulation_seed")
        self.assertIsNone(report["policy_seed"])
        self.assertEqual([item["policy_seed"] for item in report["results"]], [81, 82, 81, 82])
        self.assertTrue(all("policy_seed" not in call.kwargs for call in runtime.trace_prefix.call_args_list))

    def test_explicit_policy_seed_reaches_trace_and_report_without_changing_simulation_seed(self):
        runtime, _, environments = self.runtime()
        with patch.object(trace_rl_actions, "_load_runtime", return_value=runtime), redirect_stdout(StringIO()):
            report = trace_rl_actions.run_trace(self.plan(seeds=[81], policy_seed=501, trace_decisions=7))
        self.assertEqual(len(environments), 2)
        self.assertEqual([call.args[2] for call in runtime.trace_prefix.call_args_list], [81, 81])
        self.assertTrue(all(call.kwargs["policy_seed"] == 501
                            for call in runtime.trace_prefix.call_args_list))
        self.assertEqual(report["test_seeds"], [81])
        self.assertEqual(report["policy_seed"], 501)
        self.assertEqual(report["policy_seed_mode"], "independent")
        self.assertIn("Argmax", report["policy_seed_semantics"])
        self.assertEqual([item["policy_seed"] for item in report["results"]], [501, 501])
        self.assertEqual(sorted(path.name for path in self.output.glob("*.jsonl")),
                         ["argmax_seed81_policy501.jsonl", "sampling_seed81_policy501.jsonl"])

    def test_load_restores_python_and_numpy_rng_states(self):
        runtime, network, _ = self.runtime()
        original_python_rng = random.getstate()

        def load(*args, **kwargs):
            random.seed(123456)
            return network

        runtime.algorithm_class.load.side_effect = load
        with patch.object(trace_rl_actions, "_load_runtime", return_value=runtime), redirect_stdout(StringIO()):
            trace_rl_actions.run_trace(self.plan(modes=["argmax"], seeds=[81]))
        self.assertEqual(random.getstate(), original_python_rng)
        runtime.np.random.set_state.assert_called_once_with("outer numpy state")
        runtime.torch.random.fork_rng.assert_called_once_with(devices=[0])

    def test_trace_failure_closes_environment_and_never_writes_finished_summary(self):
        runtime, _, environments = self.runtime()
        runtime.trace_prefix.side_effect = RuntimeError("fixture trace failure")
        with patch.object(trace_rl_actions, "_load_runtime", return_value=runtime), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, "fixture trace failure"):
                trace_rl_actions.run_trace(self.plan())
        self.assertEqual(len(environments), 1)
        environments[0].close.assert_called_once()
        self.assertFalse((self.output / "summary.json").exists())

    def test_gpu_is_required_without_cpu_fallback(self):
        runtime, _, environments = self.runtime()
        runtime.torch.cuda.is_available.return_value = False
        with patch.object(trace_rl_actions, "_load_runtime", return_value=runtime):
            with self.assertRaisesRegex(ValueError, "Kein CPU-Fallback"):
                trace_rl_actions.run_trace(self.plan())
        runtime.algorithm_class.load.assert_not_called()
        self.assertEqual(environments, [])
        self.assertFalse(self.output.exists())

    def test_output_created_after_preflight_cannot_be_overwritten(self):
        plan = self.plan()
        self.output.mkdir()
        with patch.object(trace_rl_actions, "_load_runtime") as load_runtime:
            with self.assertRaises(ValueError):
                trace_rl_actions.run_trace(plan)
        load_runtime.assert_not_called()


if __name__ == "__main__":
    unittest.main()
