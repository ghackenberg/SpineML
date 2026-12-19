"""Bounded cleanup of one evaluator's owned process tree.

Windows taskkill is best-effort tree discovery, not Job Object containment. A
successful tree command and reaped launcher are required before TimeoutExpired
is propagated. Any uncertain cleanup raises EvaluationCleanupError instead;
callers MUST stop scheduling evaluators on that exception. No image-name kills.
Output streams should be files/DEVNULL, not undrained subprocess.PIPE objects.
"""

from __future__ import annotations

import os
import signal
import subprocess


_IS_WINDOWS = os.name == "nt"
_CLEANUP_TIMEOUT_SECONDS = 10.0


class EvaluationCleanupError(RuntimeError):
    """The owned launcher/tree could not be reliably cleaned up; stop scheduling."""

    def __init__(self, process, command, detail):
        super().__init__(f"Evaluator cleanup uncertain for owned PID {process.pid}: {detail}")
        # Retain the owned process handle, including on uncertain cleanup.
        self.process = process
        self.pid = process.pid
        self.command = command
        self.detail = detail


def _stop_launcher(process) -> str:
    """Last-resort direct-child cleanup, never evidence of successful tree cleanup."""
    try:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=_CLEANUP_TIMEOUT_SECONDS)
    except (OSError, subprocess.SubprocessError) as error:
        return f"; direct-launcher fallback failed: {error}"
    return ""


def _stop_owned_tree(process, command) -> None:
    failure = None
    if _IS_WINDOWS:
        taskkill = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
        try:
            # Do this BEFORE kill()/terminate(): a dead venv launcher can orphan
            # its real Python child before tree discovery has a chance to run.
            result = subprocess.run(
                [taskkill, "/PID", str(process.pid), "/T", "/F"], shell=False,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
                timeout=_CLEANUP_TIMEOUT_SECONDS, check=False,
            )
            if result.returncode != 0:
                failure = (f"taskkill exited {result.returncode}: "
                           f"{result.stdout or ''} {result.stderr or ''}").strip()
        except (OSError, subprocess.SubprocessError) as error:
            failure = f"taskkill failed: {error}"
    else:
        try:
            # The evaluator was started in its own session/process group.
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # The owned group has already exited.
        except OSError as error:
            failure = f"owned process-group termination failed: {error}"
    if failure is None:
        try:
            process.wait(timeout=_CLEANUP_TIMEOUT_SECONDS)
        except (OSError, subprocess.SubprocessError) as error:
            failure = f"owned launcher did not reap after tree termination: {error}"
    if failure is not None:
        failure += _stop_launcher(process)
        raise EvaluationCleanupError(process, command, failure)


def run_evaluator(command, *, cwd, stdout, stderr, timeout):
    """Run one evaluator; raise TimeoutExpired only after best-effort tree cleanup.

    Cleanup adds bounded overhead beyond timeout. On Windows this is not a
    guarantee against every process-creation race or breakaway descendant.
    EvaluationCleanupError is deliberately NOT a TimeoutExpired subclass:
    callers must stop, preserve partial reports, and report uncertain cleanup.
    KeyboardInterrupt and other wait errors also attempt owned-tree cleanup.
    """
    process = subprocess.Popen(command, cwd=cwd, stdout=stdout, stderr=stderr,
                               shell=False, start_new_session=not _IS_WINDOWS)
    try:
        returncode = process.wait(timeout=timeout)
    except BaseException:
        _stop_owned_tree(process, command)
        raise
    return subprocess.CompletedProcess(command, returncode)
