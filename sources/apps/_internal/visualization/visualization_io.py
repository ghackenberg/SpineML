"""Kurze Dateizugriffe und atomare Statusdateien für die Browseransicht."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import time
from uuid import uuid4


if os.name == "nt":
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                   ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    _kernel.CreateFileW.restype = wintypes.HANDLE
    _kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel.CloseHandle.restype = wintypes.BOOL
    _kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    _kernel.CreateMutexW.restype = wintypes.HANDLE
    _kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _kernel.WaitForSingleObject.restype = wintypes.DWORD
    _kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
    _kernel.ReleaseMutex.restype = wintypes.BOOL


@contextmanager
def _file_access(path, seconds):
    if os.name != "nt":
        yield
        return
    path = Path(path)
    canonical = str(path.parent.resolve() / path.name).casefold()
    name = "Local\\SpineML_JSON_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    handle = _kernel.CreateMutexW(None, False, name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    acquired = False
    try:
        state = _kernel.WaitForSingleObject(handle, int(max(0, seconds) * 1000))
        if state == 0x102:
            raise PermissionError("Die Visualisierungsdatei wird gerade gelesen oder geschrieben: " + str(path))
        if state not in (0, 0x80):  # Auch einen vom Vorgänger verlassenen Mutex übernehmen.
            raise ctypes.WinError(ctypes.get_last_error())
        acquired = True
        yield
    finally:
        if acquired:
            _kernel.ReleaseMutex(handle)
        _kernel.CloseHandle(handle)


def _read_bytes(path):
    if os.name != "nt":
        return path.read_bytes()
    # Normales open() gibt unter Windows DELETE nicht frei. Beim atomaren
    # Austausch müssen Leser ihre alte vollständige Datei aber weiter lesen
    # dürfen, während am Dateinamen bereits die neue Version steht.
    handle = _kernel.CreateFileW(str(path), 0x80000000, 0x1 | 0x2 | 0x4,
                                 None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _kernel.CloseHandle(handle)
        raise
    try:
        stream = os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise
    with stream:
        return stream.read()


def is_temporary_error(error):
    """Windows-Lesesperren können das Ersetzen kurzzeitig verhindern."""
    return isinstance(error, PermissionError) or getattr(error, "winerror", None) in (5, 32, 33)


def _retry(operation, seconds):
    deadline = time.monotonic() + seconds
    delay = 0.01
    while True:
        try:
            return operation()
        except OSError as error:
            remaining = deadline - time.monotonic()
            if not is_temporary_error(error) or remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.1)


def read_json(path):
    """Die Datei nur zum Lesen der Bytes öffnen, nicht während des Parsens."""
    path = Path(path)
    deadline = time.monotonic() + 2.0
    with _file_access(path, 2.0):
        contents = _retry(lambda: _read_bytes(path), max(0, deadline - time.monotonic()))
    value = json.loads(contents.decode("utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Die Visualisierungsdatei muss ein Dictionary enthalten.")
    return value


def write_json(path, value, *, retry_seconds=2.0):
    """Eine vollständige neue Datei ersetzen; niemals die aktive Datei leeren."""
    if (isinstance(retry_seconds, bool) or not isinstance(retry_seconds, (int, float))
            or not math.isfinite(retry_seconds) or not 0 <= retry_seconds <= 2):
        raise ValueError("Die Wiederholungszeit muss zwischen 0 und 2 Sekunden liegen.")
    if not isinstance(value, dict):
        raise ValueError("Die Visualisierungsdatei muss ein Dictionary enthalten.")
    # Ungültige Werte schon vor dem Anlegen der temporären Datei ablehnen.
    contents = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    deadline = time.monotonic() + retry_seconds
    try:
        with _file_access(path, retry_seconds):
            with temporary.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(contents)
                stream.flush()
                os.fsync(stream.fileno())
            _retry(lambda: os.replace(temporary, path), max(0, deadline - time.monotonic()))
    finally:
        # Es wird ausschließlich die selbst angelegte Datei entfernt. Ein
        # Bereinigungsfehler darf den ursprünglichen Schreibfehler nicht ersetzen.
        try:
            _retry(lambda: temporary.unlink(missing_ok=True), 0.1)
        except OSError:
            pass
