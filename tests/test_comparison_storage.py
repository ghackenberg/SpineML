"""Atomic report writes, without importing simulation or neural libraries."""

import ctypes
import errno
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from apps._internal.comparison import comparison_jobs, comparison_storage
from apps._internal.comparison import parallel_control_comparison


def windows_error(code):
    error = OSError(errno.EIO, "simulated Windows sharing error")
    error.winerror = code
    return error


class AtomicJsonTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "report.json"
        self.original = b'{"previous": true}\n'
        self.path.write_bytes(self.original)

    def assert_original_and_clean(self):
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_temporary_locks_retry_then_publish_complete_json(self):
        replace = os.replace
        errors = [PermissionError("locked"), *map(windows_error, (5, 32, 33))]
        sources = []
        unrelated = self.path.parent / ".report.json.unrelated.tmp"
        unrelated.write_text("leave me", encoding="utf-8")

        def sometimes_locked(source, destination):
            sources.append(Path(source))
            self.assertEqual(self.path.read_bytes(), self.original)
            self.assertEqual(json.loads(Path(source).read_text(encoding="utf-8")), payload)
            if errors:
                raise errors.pop(0)
            replace(source, destination)

        payload = {"name": "Größe", "values": [1, 2]}
        with mock.patch.object(comparison_storage.os, "replace", side_effect=sometimes_locked) as operation:
            with mock.patch.object(comparison_storage.time, "sleep") as sleep:
                comparison_storage.atomic_json(self.path, payload)
        self.assertEqual(operation.call_count, 5)
        self.assertEqual(sleep.call_args_list, [mock.call(0.05)] * 4)
        self.assertEqual(len(set(sources)), 1)
        self.assertEqual(sources[0].parent, self.path.parent)
        self.assertNotEqual(sources[0], self.path)
        self.assertFalse(sources[0].exists())
        self.assertEqual(unrelated.read_text(encoding="utf-8"), "leave me")
        rendered = self.path.read_text(encoding="utf-8")
        self.assertIn('  "name": "Größe"', rendered)
        self.assertEqual(json.loads(rendered), payload)

    def test_permanent_lock_has_bounded_retries_and_preserves_old_report(self):
        for error in (PermissionError("locked"), windows_error(32)):
            with self.subTest(error=error):
                with mock.patch.object(comparison_storage.os, "replace", side_effect=error) as operation:
                    with mock.patch.object(comparison_storage.time, "sleep") as sleep:
                        with self.assertRaises(OSError) as raised:
                            comparison_storage.atomic_json(self.path, {"new": True})
                self.assertIs(raised.exception, error)
                self.assertEqual(operation.call_count, 31)
                self.assertEqual(sleep.call_args_list, [mock.call(0.05)] * 30)
                self.assert_original_and_clean()

    def test_unrelated_os_errors_are_not_retried(self):
        for error in (OSError(errno.EIO, "disk error"), windows_error(2)):
            with self.subTest(error=error):
                with mock.patch.object(comparison_storage.os, "replace", side_effect=error) as operation:
                    with mock.patch.object(comparison_storage.time, "sleep") as sleep:
                        with self.assertRaises(OSError) as raised:
                            comparison_storage.atomic_json(self.path, {"new": True})
                self.assertIs(raised.exception, error)
                operation.assert_called_once()
                sleep.assert_not_called()
                self.assert_original_and_clean()

    def test_invalid_json_never_replaces_existing_report(self):
        for value, error in ((float("nan"), ValueError), (float("inf"), ValueError), (object(), TypeError)):
            with self.subTest(value=value):
                with mock.patch.object(comparison_storage.os, "replace") as operation:
                    with self.assertRaises(error):
                        comparison_storage.atomic_json(self.path, {"invalid": value})
                operation.assert_not_called()
                self.assert_original_and_clean()

    def test_cleanup_error_does_not_hide_original_failure(self):
        error = OSError(errno.EIO, "disk error")
        with mock.patch.object(comparison_storage.os, "replace", side_effect=error):
            with mock.patch.object(Path, "unlink", side_effect=PermissionError("cleanup locked")):
                with self.assertRaises(OSError) as raised:
                    comparison_storage.atomic_json(self.path, {"new": True})
        self.assertIs(raised.exception, error)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_both_existing_wrappers_delegate_to_shared_writer(self):
        payload = {"new": True}
        for module in (comparison_jobs, parallel_control_comparison):
            with self.subTest(module=module.__name__):
                with mock.patch.object(comparison_storage, "atomic_json") as writer:
                    module._atomic_json(self.path, payload)
                writer.assert_called_once_with(self.path, payload)

    @unittest.skipUnless(os.name == "nt", "Windows sharing semantics")
    def test_real_windows_reader_releases_handle_before_retry(self):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                      ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
        kernel.CreateFileW.restype = ctypes.c_void_p
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.CloseHandle.restype = ctypes.c_int
        ready, release, closed = threading.Event(), threading.Event(), threading.Event()
        failures = []

        def reader():
            handle = kernel.CreateFileW(str(self.path), 0x80000000, 3, None, 3, 0, None)
            if handle == ctypes.c_void_p(-1).value:
                failures.append(ctypes.WinError(ctypes.get_last_error()))
                ready.set()
                return
            ready.set()
            try:
                if not release.wait(5):
                    failures.append(AssertionError("writer did not release reader"))
            finally:
                kernel.CloseHandle(handle)
                closed.set()

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(release.set)
        self.assertTrue(ready.wait(5), "reader did not open report")
        self.assertEqual(failures, [])

        def release_reader(delay):
            self.assertEqual(delay, 0.05)
            self.assertEqual(self.path.read_bytes(), self.original)
            release.set()
            self.assertTrue(closed.wait(5), "reader did not close report")

        with mock.patch.object(comparison_storage.time, "sleep", side_effect=release_reader) as sleep:
            comparison_storage.atomic_json(self.path, {"new": True})
        sleep.assert_called_once_with(0.05)
        self.assertEqual(failures, [])
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), {"new": True})
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])


if __name__ == "__main__":
    unittest.main()
