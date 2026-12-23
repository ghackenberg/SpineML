"""Private, gated Streamlit child; the launcher owns its complete process tree."""

from __future__ import annotations

import argparse
from concurrent.futures import Future
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from uuid import uuid4

SOURCES = Path(__file__).resolve().parents[3]
if str(SOURCES) not in sys.path:
    sys.path.insert(0, str(SOURCES))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        # A Windows reader/virus scanner may briefly deny replacing the target.
        # Keep the last complete state and retry for at most about 1.4 seconds.
        for attempt in range(16):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 15:
                    raise
                time.sleep(min(0.02 * 2 ** attempt, 0.1))
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass  # Only our own temporary file; a later state write uses a different name.


def read_json(path):
    try:
        # Close the reader immediately; Windows replacement retries cover a collision.
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(value, dict):
            return value
        return {}
    except (OSError, ValueError):
        return {}


def wait_for_gate(directory, session_id, *, timeout=30, clock=time.monotonic, sleep=time.sleep):
    deadline = clock() + timeout
    while clock() < deadline:
        gate = read_json(Path(directory) / "start.json")
        if gate.get("session_id") == session_id:
            return
        sleep(0.05)
    raise TimeoutError("Die eigene Web-Sitzung wurde nicht zum Start freigegeben.")


def runtime_snapshot(runtime, *, timeout=5):
    """Read Streamlit's session manager on its event-loop thread, never concurrently."""
    result = Future()

    def snapshot():
        try:
            state = runtime.state.name
            status = "running"
            if state == "STOPPED":
                status = "stopped"
            result.set_result({
                "active_clients": len(runtime._session_mgr.list_active_sessions()),
                "ready": state in {"NO_SESSIONS_CONNECTED", "ONE_OR_MORE_SESSIONS_CONNECTED"},
                "status": status,
            })
        except BaseException as error:
            result.set_exception(error)

    runtime._get_async_objs().eventloop.call_soon_threadsafe(snapshot)
    return result.result(timeout=timeout)


def monitor(directory, session_id, done, runtime_api):
    ever_connected = False
    next_warning_at = 0
    while not done.is_set():
        values = {"active_clients": 0, "ready": False, "status": "starting"}
        try:
            if runtime_api.exists():
                runtime = runtime_api.get_instance()
                # The singleton exists slightly before its event loop starts.
                if runtime._async_objs is not None:
                    values = runtime_snapshot(runtime)
                    if read_json(directory / "stop.json").get("session_id") == session_id:
                        runtime.stop()  # Streamlit explicitly allows this call from another thread.
            ever_connected = ever_connected or values["active_clients"] > 0
            write_json(directory / "browser_state.json", {
                **values, "session_id": session_id, "server_pid": os.getpid(),
                "ever_connected": ever_connected,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            })
        except OSError as error:
            # Temporary file contention or a busy event loop is not a server failure.
            # Retry without publishing a false zero-client/failed state. A permanently
            # missing heartbeat is still bounded by the parent's watchdog.
            if time.monotonic() >= next_warning_at:
                logging.getLogger(__name__).warning("Web-Status vorübergehend nicht aktualisiert: %s: %s",
                                                    type(error).__name__, error)
                next_warning_at = time.monotonic() + 5
        except Exception as error:
            try:
                write_json(directory / "browser_state.json", {
                    "session_id": session_id, "server_pid": os.getpid(),
                    "status": "failed", "ready": False, "active_clients": 0,
                    "ever_connected": ever_connected,
                    "error": f"{type(error).__name__}: {error}",
                })
            except OSError:
                logging.getLogger(__name__).exception("Web-Überwachung fehlgeschlagen; Statusdatei nicht schreibbar.")
            return  # Parent fails closed instead of leaving an unmonitored server.
        done.wait(0.25)


def serve(args):
    # Self-join also covers Windows venv's early real-Python child before any imports/spawns.
    from apps._internal.web.web_session_processes import join_current_process
    join_current_process(args.job_name)
    directory = Path(args.session_directory).resolve()
    wait_for_gate(directory, args.session_id)
    os.environ["SPINEML_STREAMLIT_STARTED"] = "1"
    os.environ["SPINEML_WEB_SESSION_ID"] = args.session_id
    os.environ["SPINEML_WEB_SESSION_DIRECTORY"] = str(directory)

    import streamlit.runtime as runtime_api
    from streamlit.web import bootstrap

    flags = {"server.address": "127.0.0.1", "server.port": args.port,
             "server.headless": True, "browser.gatherUsageStats": False}
    bootstrap.load_config_options(flags)
    done = threading.Event()
    watcher = threading.Thread(target=monitor, args=(directory, args.session_id, done, runtime_api),
                               name="SpineML-browser-monitor", daemon=True)
    watcher.start()
    try:
        bootstrap.run(str(Path(args.app).resolve()), False, [], flags)
    finally:
        done.set()
        watcher.join(timeout=6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-directory", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--app", default=str(SOURCES / "apps/web_app.py"))
    args = parser.parse_args()
    try:
        serve(args)
    except Exception as error:
        directory = Path(args.session_directory)
        if directory.is_dir():
            write_json(directory / "browser_state.json", {
                "session_id": args.session_id, "status": "failed", "error": str(error),
                "server_pid": os.getpid(), "ready": False, "active_clients": 0,
                "ever_connected": False,
            })
        raise


if __name__ == "__main__":
    main()
