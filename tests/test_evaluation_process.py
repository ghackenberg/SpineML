"""CPU-only checks of evaluator timeout cleanup; no models or live-task PIDs."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[1] / "sources" / "tools" / "evaluation_process.py"
SPEC = importlib.util.spec_from_file_location("evaluation_process", SCRIPT)
evaluation_process = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation_process)


class EvaluationProcessTests(unittest.TestCase):
    command = ["fixture-python", "fixture-evaluator.py"]

    def setUp(self):
        self.process = Mock(pid=123456)
        self.process.poll.return_value = None
        self.stdout, self.stderr = Mock(), Mock()
        self.addCleanup(patch.stopall)
        self.popen = patch.object(evaluation_process.subprocess, "Popen", return_value=self.process).start()
        self.taskkill = patch.object(evaluation_process.subprocess, "run", return_value=
                                    subprocess.CompletedProcess([], 0, stdout="tree stopped", stderr="")).start()
        patch.object(evaluation_process, "_IS_WINDOWS", True).start()

    def run_evaluator(self):
        return evaluation_process.run_evaluator(self.command, cwd="fixture-workspace", stdout=self.stdout,
                                                stderr=self.stderr, timeout=0.25)

    def timeout_first_wait(self, *, cleanup_result=1):
        self.process.wait.side_effect = [subprocess.TimeoutExpired(self.command, 0.25), cleanup_result]

    def test_normal_exit_returns_completed_process_without_cleanup(self):
        self.process.wait.return_value = 7
        result = self.run_evaluator()
        self.assertIsInstance(result, subprocess.CompletedProcess)
        self.assertEqual(result.args, self.command)
        self.assertEqual(result.returncode, 7)
        self.taskkill.assert_not_called()
        self.process.kill.assert_not_called()
        self.popen.assert_called_once_with(self.command, cwd="fixture-workspace", stdout=self.stdout,
                                          stderr=self.stderr, shell=False, start_new_session=False)

    def test_windows_timeout_stops_exact_owned_tree_before_reaping_launcher(self):
        events = []

        def wait(**options):
            events.append("wait")
            if len(events) == 1:
                raise subprocess.TimeoutExpired(self.command, 0.25)
            return 1

        def taskkill(*args, **options):
            events.append("tree")
            self.assertEqual(args[0][1:], ["/PID", "123456", "/T", "/F"])
            self.assertNotIn("/IM", args[0])
            self.assertFalse(options["shell"])
            self.assertEqual(options["timeout"], evaluation_process._CLEANUP_TIMEOUT_SECONDS)
            return subprocess.CompletedProcess(args[0], 0, stdout="stopped", stderr="")

        self.process.wait.side_effect = wait
        self.taskkill.side_effect = taskkill
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_evaluator()
        self.assertEqual(events, ["wait", "tree", "wait"])
        self.process.kill.assert_not_called()

    def test_uncertain_cleanup_stops_a_callers_scheduling_loop(self):
        self.timeout_first_wait()
        self.taskkill.return_value = subprocess.CompletedProcess([], 1, stdout="", stderr="access denied")
        with self.assertRaises(evaluation_process.EvaluationCleanupError) as caught:
            for command in (self.command, ["must-not-start"]):
                evaluation_process.run_evaluator(command, cwd="fixture-workspace", stdout=self.stdout,
                                                stderr=self.stderr, timeout=0.25)
        self.assertEqual(self.popen.call_count, 1)
        self.assertEqual(caught.exception.pid, self.process.pid)
        self.assertIs(caught.exception.process, self.process)
        self.assertIn("access denied", caught.exception.detail)
        self.assertNotIsInstance(caught.exception, subprocess.TimeoutExpired)
        self.process.kill.assert_called_once()

    def test_tree_failure_attempts_tree_before_direct_launcher_fallback(self):
        self.timeout_first_wait()
        events = []
        self.taskkill.side_effect = lambda *args, **options: events.append("tree") or \
            subprocess.CompletedProcess([], 1, stdout="", stderr="fixture error")
        self.process.kill.side_effect = lambda: events.append("launcher")
        with self.assertRaises(evaluation_process.EvaluationCleanupError):
            self.run_evaluator()
        self.assertEqual(events, ["tree", "launcher"])

    def test_tree_utility_timeout_is_uncertain_even_if_launcher_fallback_succeeds(self):
        self.timeout_first_wait()
        self.taskkill.side_effect = subprocess.TimeoutExpired(["taskkill"], 10.0)
        with self.assertRaises(evaluation_process.EvaluationCleanupError):
            self.run_evaluator()
        self.process.kill.assert_called_once()

    def test_tree_utility_spawn_failure_is_uncertain(self):
        self.timeout_first_wait()
        self.taskkill.side_effect = OSError("fixture taskkill unavailable")
        with self.assertRaisesRegex(evaluation_process.EvaluationCleanupError, "unavailable"):
            self.run_evaluator()

    def test_dead_launcher_does_not_make_failed_tree_cleanup_safe(self):
        self.timeout_first_wait()
        self.process.poll.return_value = 0
        self.taskkill.return_value = subprocess.CompletedProcess([], 128, stdout="", stderr="not found")
        with self.assertRaises(evaluation_process.EvaluationCleanupError):
            self.run_evaluator()
        self.process.kill.assert_not_called()

    def test_launcher_wait_and_fallback_are_bounded_on_cleanup_failure(self):
        self.process.wait.side_effect = [subprocess.TimeoutExpired(self.command, 0.25),
                                         subprocess.TimeoutExpired(self.command, 10.0),
                                         subprocess.TimeoutExpired(self.command, 10.0)]
        with self.assertRaisesRegex(evaluation_process.EvaluationCleanupError, "fallback failed"):
            self.run_evaluator()
        self.assertEqual([call.kwargs["timeout"] for call in self.process.wait.call_args_list],
                         [0.25, 10.0, 10.0])
        self.process.kill.assert_called_once()

    def test_keyboard_interrupt_cleans_tree_then_propagates(self):
        self.process.wait.side_effect = [KeyboardInterrupt(), 1]
        with self.assertRaises(KeyboardInterrupt):
            self.run_evaluator()
        self.taskkill.assert_called_once()

    def test_posix_starts_own_session_and_kills_only_its_group(self):
        self.timeout_first_wait()
        with patch.object(evaluation_process, "_IS_WINDOWS", False), \
                patch.object(evaluation_process.signal, "SIGKILL", 9, create=True), \
                patch.object(evaluation_process.os, "killpg", create=True) as killpg:
            with self.assertRaises(subprocess.TimeoutExpired):
                self.run_evaluator()
            killpg.assert_called_once_with(self.process.pid, evaluation_process.signal.SIGKILL)
        self.assertTrue(self.popen.call_args.kwargs["start_new_session"])
        self.taskkill.assert_not_called()


@unittest.skipUnless(os.name == "nt", "Windows-only owned process-tree regression")
class WindowsOwnedTreeIntegrationTests(unittest.TestCase):
    def test_cpu_launcher_grandchild_stop_and_unrelated_sentinel_survives(self):
        """Only synthetic owned processes; hold handles before any timeout cleanup."""
        from concurrent.futures import ThreadPoolExecutor
        import ctypes
        from ctypes import wintypes
        import json
        from uuid import uuid4

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
        kernel.TerminateProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL
        fixture = (
            "import json,os,subprocess,sys,time; "
            "child=subprocess.Popen([sys._base_executable,'-c','import time; time.sleep(60)']); "
            "payload={'nonce':sys.argv[2],'launcher_pid':os.getpid(),'grandchild_pid':child.pid}; "
            "open(sys.argv[1]+'.tmp','w').write(json.dumps(payload)); "
            "os.replace(sys.argv[1]+'.tmp',sys.argv[1]); time.sleep(60)"
        )
        owned, handles = [], []
        real_popen = subprocess.Popen
        executor = ThreadPoolExecutor(max_workers=1)
        with tempfile.TemporaryDirectory(prefix="owned-evaluator-tree-") as temporary, \
                open(os.devnull, "w") as sink:
            ready = Path(temporary) / "ready.json"
            nonce = uuid4().hex
            command = [sys.executable, "-c", fixture, str(ready), nonce]
            sentinel = real_popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                  stdout=sink, stderr=sink)

            def launch(arguments, **options):
                process = real_popen(arguments, **options)
                if arguments == command:
                    owned.append(process)
                return process

            try:
                with patch.object(evaluation_process.subprocess, "Popen", side_effect=launch):
                    future = executor.submit(evaluation_process.run_evaluator, command, cwd=temporary,
                                             stdout=sink, stderr=sink, timeout=5.0)
                    deadline = monotonic() + 4.0
                    while not ready.is_file() and monotonic() < deadline:
                        sleep(0.01)
                    self.assertTrue(ready.is_file(), "Synthetic launcher did not become ready")
                    payload = json.loads(ready.read_text(encoding="utf-8"))
                    self.assertEqual(payload["nonce"], nonce)
                    for key in ("launcher_pid", "grandchild_pid"):
                        self.assertNotEqual(payload[key], sentinel.pid)
                        handle = kernel.OpenProcess(0x00100000 | 0x1000 | 0x0001, False, payload[key])
                        if not handle:
                            raise ctypes.WinError(ctypes.get_last_error())
                        handles.append(handle)
                    with self.assertRaises(subprocess.TimeoutExpired):
                        future.result(timeout=30.0)
                self.assertEqual(len(owned), 1)
                self.assertIsNotNone(owned[0].poll())
                for handle in handles:
                    self.assertEqual(kernel.WaitForSingleObject(handle, 5000), 0,
                                     "An owned fixture descendant survived cleanup")
                self.assertIsNone(sentinel.poll(), "Unrelated sentinel was affected")
            finally:
                # Cleanup only retained handles and exact Popen objects from this
                # fixture, never image-name filters or recovered arbitrary PIDs.
                for handle in handles:
                    if kernel.WaitForSingleObject(handle, 0) == 258:
                        kernel.TerminateProcess(handle, 99)
                        kernel.WaitForSingleObject(handle, 5000)
                    kernel.CloseHandle(handle)
                for process in [*owned, sentinel]:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=10.0)
                executor.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
