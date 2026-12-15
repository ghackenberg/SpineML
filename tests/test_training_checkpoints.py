"""Atomare Dateien und CLI-Wiederaufnahme, ohne echte Fabriksimulationen."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from SpineML.Control.RLPolicy.Shared.TrainingCheckpoint import atomic_write
from tools import train_rl_policy
from tools.training_checkpoints import (
    checkpoint_manifest, checkpoint_path, read_resume_manifest, training_run_lock,
    training_signature, validate_resumed_model,
)


class AtomicCheckpointTests(unittest.TestCase):
    def test_failed_write_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.zip"
            path.write_bytes(b"previous-complete-checkpoint")

            def failing_writer(target):
                self.assertEqual(target.suffix, ".zip")
                target.write_bytes(b"incomplete-new-data")
                raise OSError("disk full")

            with self.assertRaisesRegex(OSError, "disk full"):
                atomic_write(path, failing_writer)
            self.assertEqual(path.read_bytes(), b"previous-complete-checkpoint")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_completed_write_replaces_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            path.write_bytes(b"old")
            atomic_write(path, lambda target: target.write_bytes(b"complete-new-data"))
            self.assertEqual(path.read_bytes(), b"complete-new-data")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_random_states_restore_next_numbers(self):
        import numpy as np
        import torch
        from SpineML.Control.RLPolicy.Shared.TrainingCheckpoint import capture_random_state, restore_random_state

        with patch.object(torch.cuda, "is_available", return_value=False):
            state = capture_random_state()
            expected = (random.random(), np.random.random(), torch.rand(3))
            restore_random_state(state)
            actual = (random.random(), np.random.random(), torch.rand(3))
            self.assertEqual(expected[:2], actual[:2])
            self.assertTrue(torch.equal(expected[2], actual[2]))
            restore_random_state(state)

    def test_run_lock_rejects_second_writer_and_releases_after_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                with training_run_lock(temporary):
                    with self.assertRaises(ValueError):
                        with training_run_lock(temporary):
                            self.fail("second writer acquired the run")
                    raise RuntimeError("intentional")
            with training_run_lock(temporary):
                pass

    def test_run_lock_is_released_when_its_process_is_killed(self):
        code = (
            "import os, sys\nfrom tools.training_checkpoints import training_run_lock\n"
            "with training_run_lock(sys.argv[1]):\n"
            " print('locked:' + str(os.getpid()), flush=True)\n sys.stdin.read()\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            process = subprocess.Popen(
                [sys.executable, "-u", "-c", code, temporary],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            actual_pid = None
            try:
                identity = process.stdout.readline().strip().split(":")
                self.assertEqual(identity[0], "locked")
                actual_pid = int(identity[1])
                with self.assertRaises(ValueError):
                    with training_run_lock(temporary):
                        self.fail("second process acquired the run")
                # Windows-venvs können einen Launcher vor den eigentlichen Interpreter schalten.
                os.kill(actual_pid, signal.SIGTERM)
                process.wait(timeout=10)
                with training_run_lock(temporary):
                    pass
            finally:
                if process.poll() is None:
                    if actual_pid is not None:
                        try:
                            os.kill(actual_pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    process.kill()
                    process.wait(timeout=10)
                process.communicate(timeout=10)


class ResumeCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "run"

    def _parse(self, *arguments):
        with patch("sys.argv", ["train_rl_policy.py", *arguments]):
            return train_rl_policy.parse_arguments()

    def _manifest(self, *, dreamer=False):
        arguments = ["--algorithm", "dreamer" if dreamer else "monte-carlo",
                     "--output", str(self.root), "--episodes", "4", "--workers", "1",
                     "--train-seeds", "10", "11", "--baseline-seeds", "1",
                     "--evaluation-seeds", "20", "21"]
        if dreamer:
            arguments += ["--validation-seeds", "30", "31"]
        _, args = self._parse(*arguments)
        self.root.mkdir()
        manifest = {
            "algorithm": "Dreamer" if dreamer else "TianshouREINFORCE",
            "artifact_context": {"model_file": str(self.root / "factory.py")},
            "baseline": {"seeds": [1], "elapsed_seconds": 0.1},
            **checkpoint_manifest(args, ".zip" if dreamer else ".pt"),
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        checkpoint_path(self.root, manifest).write_bytes(b"unit-test-placeholder")
        return manifest

    def test_new_run_still_rejects_nonempty_output(self):
        self.root.mkdir()
        (self.root / "keep.txt").write_text("keep", encoding="utf-8")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self._parse("--output", str(self.root))
        self.assertEqual((self.root / "keep.txt").read_text(encoding="utf-8"), "keep")

    def test_resume_restores_algorithm_and_all_settings(self):
        for dreamer in (False, True):
            with self.subTest(dreamer=dreamer):
                self.root = Path(self.temporary.name) / ("dreamer" if dreamer else "mc")
                manifest = self._manifest(dreamer=dreamer)
                _, args = self._parse("--resume", str(self.root))
                self.assertEqual(args.algorithm, manifest["training_settings"]["algorithm"])
                self.assertEqual(args.output, self.root.resolve())
                for name, value in manifest["training_settings"].items():
                    self.assertEqual(getattr(args, name), value)

    def test_resume_does_not_allow_changing_workers_seeds_or_budget(self):
        self._manifest()
        for change in (("--workers", "2"), ("--episodes", "100"), ("--seed", "99"),
                       ("--train-seeds", "40", "41"), ("--algorithm", "dreamer"),
                       ("--output", str(self.root.parent / "other"))):
            with self.subTest(change=change), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self._parse("--resume", str(self.root), *change)

    def test_inference_only_old_runs_are_not_silently_resumed(self):
        self.root.mkdir()
        (self.root / "manifest.json").write_text(json.dumps({"algorithm": "Dreamer"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "ältere Lauf"):
            read_resume_manifest(self.root)

    def test_checkpoint_path_cannot_escape_run_directory(self):
        for name in ("../other.pt", "..\\other.pt", "C:\\other.pt", "/other.pt", "..", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                checkpoint_path(self.root, {"training_checkpoint_file": name})

    def test_model_from_other_run_is_rejected(self):
        manifest = self._manifest()
        model = SimpleNamespace(training_run_id="different-run")
        with self.assertRaisesRegex(ValueError, "gehört nicht"):
            validate_resumed_model(model, manifest, None, None, None)

    def test_modified_manifest_cannot_change_training_or_evaluation(self):
        manifest = self._manifest()
        model = SimpleNamespace(
            training_run_id=manifest["training_run_id"], training_signature=training_signature(manifest),
            observation_space=None, action_space=None, network_schema=None,
        )
        validate_resumed_model(model, manifest, None, None, None)
        for component in ("artifact_context", "baseline", "training_settings"):
            changed = json.loads(json.dumps(manifest))
            changed[component]["changed"] = True
            with self.subTest(component=component), self.assertRaisesRegex(ValueError, "verändert"):
                validate_resumed_model(model, changed, None, None, None)

    def test_resume_main_reuses_references_and_preserves_manifest(self):
        self._manifest()
        before = (self.root / "manifest.json").read_bytes()
        setup = SimpleNamespace(
            build_training_context=Mock(), calibrate_references=Mock(),
            load_app_configuration=Mock(), validate_training_context=Mock(),
        )
        torch = SimpleNamespace(
            ones=Mock(), set_num_threads=Mock(),
            cuda=SimpleNamespace(is_available=Mock(return_value=True), synchronize=Mock()),
        )
        train = Mock()
        with (
            patch("sys.argv", ["train_rl_policy.py", "--resume", str(self.root)]),
            patch.dict("sys.modules", {
                "torch": torch, "tianshou": SimpleNamespace(__version__="unit-test"),
                "SpineML.Control.RLPolicy.Shared.TrainingSetup": setup,
                "tools.monte_carlo_training": SimpleNamespace(train_monte_carlo=train),
            }),
            redirect_stdout(StringIO()),
        ):
            train_rl_policy.main()
        setup.calibrate_references.assert_not_called()
        setup.build_training_context.assert_not_called()
        setup.load_app_configuration.assert_not_called()
        setup.validate_training_context.assert_called_once()
        train.assert_called_once()
        self.assertEqual(train.call_args.args[0].resume, self.root)
        self.assertEqual((self.root / "manifest.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
