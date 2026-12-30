"""Startet SpineML im Browser; das Schließen des letzten Tabs beendet die Sitzung."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen
from uuid import uuid4
import webbrowser

SOURCES = Path(__file__).resolve().parents[3]
if str(SOURCES) not in sys.path:
    sys.path.insert(0, str(SOURCES))

from apps._internal.web.web_session_processes import OwnedWebProcesses
from apps._internal.web.web_session_runtime import read_json, write_json

WEB_PORT = 8501


def available_port(port=WEB_PORT):
    """Require this exact port; never switch ports or terminate its occupant."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            candidate.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            candidate.bind(("127.0.0.1", port))
        except OSError as error:
            raise RuntimeError(f"Port {port} ist bereits belegt oder nicht verfügbar. "
                               "Bitte den bisherigen eigenen Server beenden; "
                               "SpineML wechselt nicht auf einen anderen Port.") from error
    return port


def healthy(url):
    try:
        with urlopen(url + "/_stcore/health", timeout=1) as response:
            return response.status == 200 and response.read(64).strip() == b"ok"
    except OSError:
        return False


def managed_environment(job_name):
    environment = os.environ.copy()
    environment["SPINEML_STREAMLIT_STARTED"] = "1"
    environment["SPINEML_WEB_JOB_NAME"] = job_name
    environment["SPINEML_WEB_VENV_PYTHON"] = sys.executable
    # Opt-in only for these children, not the parent or the browser it opens.
    paths = [str(SOURCES / "apps/_internal/web/bootstrap"), str(SOURCES)]
    if environment.get("PYTHONPATH"):
        paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    return environment


def finish_owned_jobs(root, session_id, reason):
    """After confirmed job termination, mark only this session's incomplete jobs failed."""
    for folder in ("training_jobs", "comparison", "visualization"):
        for path in (root / "rl_runs" / folder).glob("*/execution.json"):
            value = read_json(path)
            if (value.get("web_session_id") != session_id
                    or value.get("status") not in {"starting", "running", "stopping", "cleanup_uncertain"}):
                continue
            value.update(status="failed", cleanup_confirmed=True,
                         finished_at_utc=datetime.now(timezone.utc).isoformat(),
                         error={"type": "WebSessionClosed", "message":
                                "Verwaltete Web-Sitzung beendet: " + reason})
            write_json(path, value)


class BrowserLifetime:
    """A short disconnect is allowed; only the last connected tab ends the session."""

    def __init__(self, *, grace=8, connection_timeout=90):
        self.grace = grace
        self.connection_timeout = connection_timeout
        self.opened_at = None
        self.disconnected_at = None
        self.connected = False

    def check(self, state, now):
        if state.get("active_clients", 0) > 0:
            self.connected = True
            self.disconnected_at = None
        elif self.connected or state.get("ever_connected", False):
            self.connected = True
            if self.disconnected_at is None:
                self.disconnected_at = now
            if now - self.disconnected_at >= self.grace:
                return "browser_closed"
        elif self.opened_at is not None and now - self.opened_at >= self.connection_timeout:
            raise TimeoutError("Keine Browserverbindung zur Oberfläche hergestellt.")
        return None


def supervise(process, directory, session_id, url, *, open_browser=webbrowser.open,
              clock=time.monotonic, sleep=time.sleep, health_check=healthy,
              startup_timeout=60, lifetime=None):
    lifetime = lifetime or BrowserLifetime()
    started = clock()
    last_state_at = started
    last_stamp = object()
    while True:
        now = clock()
        state = read_json(directory / "browser_state.json")
        if state.get("session_id") != session_id:
            state = {}
        fresh = False
        if state:
            stamp = state.get("updated_at_utc")
            if stamp != last_stamp:
                last_state_at, last_stamp = now, stamp
                fresh = True
            if state.get("status") == "failed":
                raise RuntimeError("Webserver: " + state.get("error", "Start fehlgeschlagen."))
        if process.poll() is not None:
            raise RuntimeError(f"Der Webserver wurde beendet (Code {process.returncode}).")
        if lifetime.opened_at is None:
            if state.get("ready") and health_check(url):
                print(f"SpineML: {url}", flush=True)
                # The parent is outside the job: Chrome and unrelated tabs are never owned.
                if not open_browser(url):
                    raise RuntimeError("Der Standardbrowser konnte nicht geöffnet werden.")
                lifetime.opened_at = clock()
                print("Zum Beenden den letzten SpineML-Tab schließen (ca. 8 Sekunden Frist).", flush=True)
            elif now - started >= startup_timeout:
                raise TimeoutError("Der eigene Webserver wurde nicht rechtzeitig bereit.")
        else:
            if now - last_state_at > 15:
                raise TimeoutError("Die Browserüberwachung antwortet nicht mehr; Sitzung wird beendet.")
            if state and fresh:
                # Old zero-client data is not new evidence that the browser is still closed.
                reason = lifetime.check(state, now)
                if reason:
                    return reason
        sleep(0.25)


def launch(*, port=WEB_PORT, project_root=None, open_browser=webbrowser.open):
    if os.name != "nt":
        raise RuntimeError("Der browsergebundene Starter benötigt Windows. Auf anderen Systemen Streamlit manuell starten.")
    root = SOURCES.parent
    if project_root:
        root = Path(project_root).resolve()
    selected_port = available_port(port)
    session_id = uuid4().hex
    directory = root / "rl_runs/web_sessions" / (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_") + session_id)
    directory.mkdir(parents=True, exist_ok=False)
    runtime_script = SOURCES / "apps/_internal/web/web_session_runtime.py"
    process = None
    owner = OwnedWebProcesses()
    reason = "startup_or_monitor_failure"
    try:
        with (directory / "server.log").open("wb") as log:
            environment = managed_environment(owner.job_name)
            command = [sys.executable, "-u", str(runtime_script),
                       "--session-directory", str(directory), "--session-id", session_id,
                       "--job-name", owner.job_name, "--port", str(selected_port)]
            process = subprocess.Popen(command, cwd=root, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW)
            # The real Python child self-joins before the gate; avoid racing its venv redirector.
            owner.track_launcher(process)
            write_json(directory / "start.json", {"session_id": session_id})
            try:
                reason = supervise(process, directory, session_id,
                                   f"http://127.0.0.1:{selected_port}", open_browser=open_browser)
            except KeyboardInterrupt:
                reason = "terminal_interrupt"
            finally:
                write_json(directory / "stop.json", {"session_id": session_id})
                # Request normal Streamlit shutdown first; the job also contains background workers.
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        print("SpineML-Sitzung wird beendet …", flush=True)
    finally:
        try:
            owner.close()
            finish_owned_jobs(root, session_id, reason)
        finally:
            # Only our freshly created handle, also when attachment itself failed.
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
    write_json(directory / "finished.json", {"session_id": session_id, "reason": reason})
    print("Webserver und zugehörige Worker beendet; Port freigegeben.", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        return launch()
    except (OSError, RuntimeError, TimeoutError) as error:
        print(f"SpineML konnte nicht laufen: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
