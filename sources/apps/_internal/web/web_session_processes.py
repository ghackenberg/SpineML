"""Contain only this web session's owned server and worker processes.

Windows uses a private, named Job Object with KILL_ON_JOB_CLOSE. Gated Python
children can join the same job themselves before importing Streamlit, covering
the Windows virtual-environment redirector's early real-Python child as well.
The browser is deliberately NOT attached. No process enumeration, image-name
kills or arbitrary historical PID termination is used.

The POSIX fallback owns a new process group. Descendants must not create new
sessions/groups if the caller relies on that fallback for whole-tree cleanup.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import re
import signal
import subprocess
import time
from uuid import uuid4


_IS_WINDOWS = os.name == "nt"
_JOB_NAME = re.compile(r"Local\\SpineML_Web_[0-9a-f]{32}\Z")
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION = 1
JOB_OBJECT_ASSIGN_PROCESS = 0x0001
JOB_OBJECT_QUERY = 0x0004
ERROR_ALREADY_EXISTS = 183


class _BasicLimitInformation(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class _IOCounters(ctypes.Structure):
    _fields_ = [("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong)]


class _ExtendedLimitInformation(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimitInformation),
                ("IoInfo", _IOCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


class _BasicAccountingInformation(ctypes.Structure):
    _fields_ = [("TotalUserTime", ctypes.c_longlong),
                ("TotalKernelTime", ctypes.c_longlong),
                ("ThisPeriodTotalUserTime", ctypes.c_longlong),
                ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
                ("TotalPageFaultCount", wintypes.DWORD),
                ("TotalProcesses", wintypes.DWORD),
                ("ActiveProcesses", wintypes.DWORD),
                ("TotalTerminatedProcesses", wintypes.DWORD)]


class WebProcessCleanupError(RuntimeError):
    """The owned session's containment/termination could not be confirmed."""


class _WindowsJobApi:
    """Typed Win32 calls kept separate so unit tests can mock the native API."""

    def __init__(self):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.OpenJobObjectW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        kernel.OpenJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                     wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        kernel.QueryInformationJobObject.restype = wintypes.BOOL
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel.TerminateJobObject.restype = wintypes.BOOL
        kernel.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
        kernel.IsProcessInJob.restype = wintypes.BOOL
        kernel.GetCurrentProcess.argtypes = []
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        self.kernel = kernel

    @staticmethod
    def _error():
        return ctypes.WinError(ctypes.get_last_error())

    def create(self, name):
        ctypes.set_last_error(0)
        handle = self.kernel.CreateJobObjectW(None, name)
        if not handle:
            raise self._error()
        if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
            self.close(handle)
            raise FileExistsError("Eine fremde/ältere Web-Sitzung besitzt bereits diesen Jobnamen.")
        try:
            limits = _ExtendedLimitInformation()
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not self.kernel.SetInformationJobObject(handle, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                                                       ctypes.byref(limits), ctypes.sizeof(limits)):
                raise self._error()
        except BaseException:
            self.close(handle)
            raise
        return handle

    def open(self, name):
        handle = self.kernel.OpenJobObjectW(JOB_OBJECT_ASSIGN_PROCESS | JOB_OBJECT_QUERY, False, name)
        if not handle:
            raise self._error()
        return handle

    def assign(self, job, process_handle):
        if not self.kernel.AssignProcessToJobObject(job, process_handle):
            raise self._error()

    def current_process(self):
        return self.kernel.GetCurrentProcess()

    def contains(self, job, process_handle):
        member = wintypes.BOOL()
        if not self.kernel.IsProcessInJob(process_handle, job, ctypes.byref(member)):
            raise self._error()
        return bool(member.value)

    def terminate(self, job):
        if not self.kernel.TerminateJobObject(job, 1):
            raise self._error()

    def active_count(self, job):
        counters = _BasicAccountingInformation()
        if not self.kernel.QueryInformationJobObject(job, JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION,
                                                     ctypes.byref(counters), ctypes.sizeof(counters), None):
            raise self._error()
        return int(counters.ActiveProcesses)

    def close(self, handle):
        if not self.kernel.CloseHandle(handle):
            raise self._error()


def _validated_job_name(name):
    if not isinstance(name, str) or _JOB_NAME.fullmatch(name) is None:
        raise ValueError("Nur der private SpineML-Web-Jobname mit gültiger UUID ist erlaubt.")
    return name


def join_current_process(job_name, *, _api=None):
    """Join ONLY the calling gated Python process to its parent's private job.

    Invoke this before Streamlit imports, opening a port or spawning any worker.
    The child's temporary job handle is always closed; the parent remains the
    sole long-lived owner, so parent death reliably triggers KILL_ON_JOB_CLOSE.
    """
    _validated_job_name(job_name)
    if not _IS_WINDOWS and _api is None:
        raise RuntimeError("Benannte Job-Objekte werden nur unter Windows verwendet.")
    api = _api or _WindowsJobApi()
    job = api.open(job_name)
    try:
        current = api.current_process()
        if not api.contains(job, current):
            api.assign(job, current)
        if not api.contains(job, current):
            raise WebProcessCleanupError("Der Python-Webprozess ist nicht im eigenen Sitzungsjob enthalten.")
    finally:
        api.close(job)


class OwnedWebProcesses:
    """Lifetime owner of one web session; attach only fresh, owned Popen objects."""

    def __init__(self, *, _windows=None, _api=None):
        self._windows = _IS_WINDOWS
        if _windows is not None:
            self._windows = bool(_windows)
        self._api = None
        if self._windows:
            self._api = _api or _WindowsJobApi()
        self._handle = None
        self._processes = []
        self._closed = False
        self.job_name = None
        if self._windows:
            self.job_name = f"Local\\SpineML_Web_{uuid4().hex}"
            self._handle = self._api.create(self.job_name)

    @property
    def process(self):
        if self._processes:
            return self._processes[-1]
        return None

    @property
    def processes(self):
        return tuple(self._processes)

    def attach(self, process):
        if self._closed:
            raise RuntimeError("Die Web-Prozesssitzung ist bereits geschlossen.")
        if not isinstance(process, subprocess.Popen):
            raise TypeError("Nur ein neu gestartetes eigenes Popen-Objekt darf zugeordnet werden.")
        if process in self._processes:
            return process
        if process.poll() is not None:
            raise RuntimeError("Der eigene Webprozess wurde vor seiner Zuordnung bereits beendet.")
        if self._windows:
            handle = getattr(process, "_handle", None)
            if handle is None:
                raise ValueError("Der Windows-Prozesshandle fehlt; keine Zuordnung über eine bloße PID.")
            self._api.assign(self._handle, int(handle))
            if not self._api.contains(self._handle, int(handle)):
                raise WebProcessCleanupError("Der eigene Webprozess wurde nicht sicher dem Sitzungsjob zugeordnet.")
        else:
            # A caller that forgot start_new_session=True must never make this
            # class signal the user's shell or this Python interpreter's group.
            if os.getpgid(process.pid) != process.pid or os.getsid(process.pid) != process.pid:
                raise ValueError("Der POSIX-Webprozess benötigt start_new_session=True und eine eigene Prozessgruppe.")
        self._processes.append(process)
        return process

    def track_launcher(self, process):
        """Reap our venv redirector; its real Python child self-joins the job.

        Do not concurrently assign the redirector and its already-started real
        Python child: Windows can reject the resulting nested-job race. The
        child joins before the start gate and before any server/worker imports.
        """
        if self._closed:
            raise RuntimeError("Die Web-Prozesssitzung ist bereits geschlossen.")
        if not isinstance(process, subprocess.Popen):
            raise TypeError("Nur ein neu gestartetes eigenes Popen-Objekt darf verfolgt werden.")
        if process not in self._processes:
            self._processes.append(process)
        return process

    @staticmethod
    def _timeout(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 60:
            raise ValueError("Das Bereinigungstimeout muss größer als 0 und höchstens 60 Sekunden sein.")
        return float(value)

    def stop(self, timeout=8):
        """Terminate this job/group, confirm all Windows members stopped, reap owners."""
        timeout = self._timeout(timeout)
        if self._closed:
            return
        deadline = time.monotonic() + timeout
        if self._windows:
            self._api.terminate(self._handle)
            while self._api.active_count(self._handle):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise WebProcessCleanupError("Nicht alle eigenen Web-Worker wurden rechtzeitig beendet.")
                time.sleep(min(0.025, remaining))
        else:
            for process in self._processes:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            grace_deadline = min(deadline, time.monotonic() + 1)
            while time.monotonic() < grace_deadline:
                still_running = False
                for process in self._processes:
                    if process.poll() is None:
                        still_running = True
                        break
                if not still_running:
                    break
                time.sleep(0.025)
            for process in self._processes:
                # The original group id remains owned while any descendants
                # remain in it, even if its direct leader has already exited.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for process in self._processes:
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired as error:
                raise WebProcessCleanupError("Der eigene Webprozess wurde nach dem Sitzungsende nicht beendet.") from error

    terminate = stop

    def close(self):
        if self._closed:
            return
        try:
            self.stop()
        finally:
            self._closed = True
            if self._windows and self._handle is not None:
                handle, self._handle = self._handle, None
                # KILL_ON_JOB_CLOSE remains the last-resort safety net even if
                # an explicit termination or accounting query failed above.
                self._api.close(handle)

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Die Web-Prozesssitzung ist bereits geschlossen.")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
