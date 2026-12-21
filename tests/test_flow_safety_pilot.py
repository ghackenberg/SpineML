"""Standard-library-only pilot preflight and owned-process supervision checks."""

from __future__ import annotations

import builtins
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import run_flow_safety_pilot as pilot


class PilotFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="flow-safety-pilot-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.sources = self.root / "sources"
        self.factory = self.sources / "examples/normal/example-5.py"
        self.flow = self.sources / "SpineML/Control/ActionGeneration/FlowSafety.py"
        self.bridge = self.sources / "SpineML/SimulationInterface/SimulationBridge.py"
        self.runner = self.sources / "tools/run_flow_safety_pilot.py"
        for path in (self.factory, self.flow, self.bridge, self.runner):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# immutable test fixture: " + path.name + "\n", encoding="utf-8")
        self.reference = self.root / "trained_models/monte-carlo/mc_201"
        self.reference.mkdir(parents=True)
        self.manifest = {
            "artifact_context": {
                "model_sha256": pilot.sha(self.factory),
                "global_weights": {"makespan": 5.0, "total_tardiness": 4.0},
            },
            "evaluation_seeds": list(range(91, 101)),
        }
        self.manifest_path = self.reference / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")
        self.historical = [self.reference / "model.pt", self.reference / "training_checkpoint.pt",
            self.root / "rl_runs/experiments/progressive_wait_20261221_1140/progressive/model.pt"]
        for path in self.historical:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"historical-not-a-checkpoint-must-never-be-loaded")
        self.output = self.root / "rl_runs/experiments/new_flow_pilot"
        patcher = patch.multiple(pilot, ROOT=self.root, SOURCES=self.sources)
        patcher.start()
        self.addCleanup(patcher.stop)

    def file_contents(self):
        return {str(path.relative_to(self.root)): path.read_bytes()
                for path in self.root.rglob("*") if path.is_file()}

    def plan(self):
        return pilot.make_plan(self.output)


class PilotPlanTests(PilotFixture):
    def test_preflight_is_read_only_without_importing_training_or_simulation(self):
        before = self.file_contents()
        original_import = builtins.__import__

        def standard_only(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "numpy", "tianshou", "gymnasium", "SpineML", "salabim"}:
                raise AssertionError("Unexpected runtime import: " + name)
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=standard_only), patch.object(pilot.subprocess, "Popen") as launch:
            plan = self.plan()
            pilot.verify(plan)
        launch.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertEqual(self.file_contents(), before)
        self.assertTrue(plan["fresh_initialization"])
        self.assertFalse(plan["old_weights_loaded_for_training"])
        self.assertFalse(plan["automatic_best_checkpoint_selection"])

    def test_schedule_seeds_reward_and_training_settings_are_fixed(self):
        plan = self.plan()
        for name, value in {
            "episodes": 24, "workers": 2, "episodes_per_update": 2, "batch_size": 64,
            "learning_rate": 0.0001, "gamma": 1.0, "baseline_mode": "none", "network_seed": 201,
            "check_after_episodes": [8, 16, 24], "development_seeds": [41, 42],
            "train_seeds": list(range(1, 31)), "baseline_seeds": list(range(31, 41)),
            "reserved_final_test_seeds": list(range(91, 101)), "limit_safety_factor": 2.0,
            "voluntary_wait_penalty": 0.0001, "voluntary_wait_penalty_mode": "progressive",
            "voluntary_wait_penalty_cap": 10,
        }.items():
            with self.subTest(setting=name):
                self.assertEqual(plan[name], value)
        groups = [set(plan[name]) for name in ("train_seeds", "baseline_seeds", "development_seeds",
                                               "reserved_final_test_seeds")]
        for index, left in enumerate(groups):
            for right in groups[index + 1:]:
                self.assertFalse(left & right)
        self.assertEqual(plan["watchdogs"]["evaluation_seconds_per_seed"], 180)
        self.assertEqual(plan["watchdogs"]["evaluation_diagnostic_decisions"], 2500)
        self.assertEqual(tuple(plan["check_after_episodes"]), pilot.CHECKS)
        self.assertEqual(tuple(plan["development_seeds"]), pilot.DEVELOPMENT_SEEDS)

    def test_all_python_sources_and_historical_checkpoints_have_provenance(self):
        plan = self.plan()
        source_paths = {str(path.relative_to(self.root)) for path in self.sources.rglob("*.py")}
        self.assertEqual(set(plan["source_hashes"]), source_paths)
        protected = [self.manifest_path, *self.historical]
        self.assertEqual(set(plan["protected_input_hashes"]),
                         {str(path.relative_to(self.root)) for path in protected})
        for path in protected:
            self.assertEqual(plan["protected_input_hashes"][str(path.relative_to(self.root))], pilot.sha(path))
        self.assertEqual(plan["factory_sha256"], pilot.sha(self.factory))
        self.assertEqual(plan["global_weights"], self.manifest["artifact_context"]["global_weights"])

    def test_existing_or_outside_experiment_outputs_are_rejected_without_writes(self):
        occupied = self.root / "rl_runs/experiments/occupied"
        occupied.mkdir()
        keep = occupied / "keep.txt"
        keep.write_text("preserve me", encoding="utf-8")
        for target in (occupied, self.reference, self.root, self.root / "rl_runs",
                       self.root / "rl_runs/experiments", self.root / "elsewhere/new",
                       self.root.parent / (self.root.name + "-outside")):
            before = self.file_contents()
            with self.subTest(output=target), self.assertRaises(ValueError):
                pilot.make_plan(target)
            self.assertEqual(before, self.file_contents())
        self.assertEqual(keep.read_text(encoding="utf-8"), "preserve me")

    def test_changed_factory_is_rejected_before_output_creation(self):
        self.factory.write_text("# changed factory\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.plan()
        self.assertFalse(self.output.exists())

    def test_missing_protected_checkpoint_fails_before_output_creation(self):
        self.historical[-1].unlink()
        with self.assertRaises(FileNotFoundError):
            self.plan()
        self.assertFalse(self.output.exists())

    def test_reserved_final_seeds_reject_overlap_invalid_values_and_duplicates(self):
        for seeds in ([1], [31], [41], [42], [91, 91], [], [True], [-1], "91"):
            changed = deepcopy(self.manifest)
            changed["evaluation_seeds"] = seeds
            self.manifest_path.write_text(json.dumps(changed), encoding="utf-8")
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                self.plan()
            self.assertFalse(self.output.exists())

    def test_verify_detects_source_factory_and_protected_artifact_mutations(self):
        plan = self.plan()
        for path in (self.flow, self.bridge, self.factory, self.manifest_path, *self.historical):
            original = path.read_bytes()
            try:
                path.write_bytes(original + b"\nmutation")
                with self.subTest(path=path), self.assertRaises(ValueError):
                    pilot.verify(plan)
            finally:
                path.write_bytes(original)
            pilot.verify(plan)

    def test_verify_independently_checks_factory_even_if_not_in_source_map(self):
        plan = self.plan()
        plan["source_hashes"].pop(str(self.factory.relative_to(self.root)))
        self.factory.write_text("# changed factory\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            pilot.verify(plan)

    def test_verify_detects_calibration_data_mutation(self):
        plan = self.plan()
        self.output.mkdir(parents=True)
        paths = [self.output / name for name in ("baseline_report.json", "training_context.json")]
        for path in paths:
            path.write_text("{}\n", encoding="utf-8")
        pilot.write_new(self.output / "calibration_hashes.json", {path.name: pilot.sha(path) for path in paths})
        pilot.verify(plan)
        for path in paths:
            original = path.read_bytes()
            try:
                path.write_bytes(b'{"changed":true}\n')
                with self.subTest(path=path), self.assertRaises(ValueError):
                    pilot.verify(plan)
            finally:
                path.write_bytes(original)
        pilot.verify(plan)

    def test_verify_rejects_incomplete_calibration_hash_set(self):
        plan = self.plan()
        self.output.mkdir(parents=True)
        pilot.write_new(self.output / "calibration_hashes.json", {"baseline_report.json": "incomplete"})
        with self.assertRaises(ValueError):
            pilot.verify(plan)


class PilotChildTests(PilotFixture):
    def setUp(self):
        super().setUp()
        self.test_plan = self.plan()
        self.output.mkdir(parents=True)
        self.process = Mock(pid=7321)
        self.stop_owned = Mock()
        runtime = SimpleNamespace(stop_owned_process=self.stop_owned)
        patcher = patch.dict(sys.modules, {"tools.run_gamma_experiment": runtime})
        patcher.start()
        self.addCleanup(patcher.stop)

    def events(self):
        return [json.loads(line) for line in (self.output / "processes.jsonl").read_text(encoding="utf-8").splitlines()]

    def invoke(self):
        return pilot.run_child(self.test_plan, "evaluate", episode_count=8, seed=41, seconds=180)

    def test_success_uses_only_requested_owned_child_and_explicit_development_case(self):
        self.process.wait.return_value = 0
        with patch.object(pilot.subprocess, "Popen", return_value=self.process) as launch:
            self.assertTrue(self.invoke())
        self.stop_owned.assert_not_called()
        self.process.wait.assert_called_once_with(timeout=180)
        command = launch.call_args.args[0]
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(command[command.index("--phase") + 1], "evaluate")
        self.assertEqual(command[command.index("--episode-count") + 1], "8")
        self.assertEqual(command[command.index("--seed") + 1], "41")
        self.assertEqual(Path(launch.call_args.kwargs["cwd"]), self.root)
        self.assertEqual([event["event"] for event in self.events()], ["started", "exited"])
        self.assertEqual(self.events()[-1]["exit_code"], 0)

    def test_watchdog_stops_exact_owned_process_and_never_returns_success(self):
        self.process.wait.side_effect = subprocess.TimeoutExpired("owned fixture", 180)
        with patch.object(pilot.subprocess, "Popen", return_value=self.process) as launch:
            self.assertFalse(self.invoke())
        launch.assert_called_once()
        self.stop_owned.assert_called_once_with(self.process)
        self.assertEqual([event["event"] for event in self.events()], ["started", "watchdog_timeout"])
        self.assertEqual({event["pid"] for event in self.events()}, {7321})
        self.assertFalse((self.output / "finished.json").exists())

    def test_nonzero_exit_is_failure_not_success_and_does_not_stop_unrelated_processes(self):
        self.process.wait.return_value = 9
        with patch.object(pilot.subprocess, "Popen", return_value=self.process), self.assertRaises(RuntimeError):
            self.invoke()
        self.stop_owned.assert_not_called()
        self.assertEqual(self.events()[-1]["exit_code"], 9)
        self.assertFalse((self.output / "finished.json").exists())

    def test_interruption_stops_only_owned_child_and_propagates(self):
        self.process.wait.side_effect = KeyboardInterrupt
        with patch.object(pilot.subprocess, "Popen", return_value=self.process), self.assertRaises(KeyboardInterrupt):
            self.invoke()
        self.stop_owned.assert_called_once_with(self.process)
        self.assertFalse((self.output / "finished.json").exists())

    def test_failed_start_event_logging_still_stops_owned_child(self):
        with patch.object(pilot.subprocess, "Popen", return_value=self.process):
            with patch.object(pilot, "append", side_effect=OSError("log unavailable")):
                with self.assertRaisesRegex(OSError, "log unavailable"):
                    self.invoke()
        self.stop_owned.assert_called_once_with(self.process)
        self.process.wait.assert_not_called()
        self.assertFalse((self.output / "finished.json").exists())


class PilotSupervisorTests(PilotFixture):
    def test_phase_watchdog_cannot_create_finished_marker_or_start_next_phase(self):
        with patch.object(pilot, "run_child", return_value=False) as child, self.assertRaises(TimeoutError):
            pilot.main(["--output", str(self.output)])
        child.assert_called_once()
        self.assertEqual(child.call_args.args[1], "calibrate")
        self.assertFalse((self.output / "finished.json").exists())
        failure = pilot.read(self.output / "failed.json")
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(failure["type"], "TimeoutError")

    def test_failed_phase_cannot_create_success_marker_or_start_next_phase(self):
        with patch.object(pilot, "run_child", side_effect=RuntimeError("fixture failure")) as child:
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                pilot.main(["--output", str(self.output)])
        child.assert_called_once()
        self.assertFalse((self.output / "finished.json").exists())
        self.assertEqual(pilot.read(self.output / "failed.json")["type"], "RuntimeError")

    def test_success_requires_both_phases_and_preserves_input_hashes(self):
        before = self.file_contents()
        with patch.object(pilot, "run_child", return_value=True) as child:
            pilot.main(["--output", str(self.output)])
        self.assertEqual([call.args[1] for call in child.call_args_list], ["calibrate", "train"])
        self.assertEqual(pilot.read(self.output / "finished.json"),
                         {"status": "finished", "input_hashes_unchanged": True})
        for relative, content in before.items():
            self.assertEqual((self.root / relative).read_bytes(), content)
        self.assertFalse((self.output / "failed.json").exists())


if __name__ == "__main__":
    unittest.main()
