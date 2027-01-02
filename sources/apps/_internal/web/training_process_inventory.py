"""Conservative, read-only evidence that no orphan Python workers remain."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import subprocess


def _process_inventory() -> list[dict] | None:
    """Return a complete Windows census, or None when it cannot be trusted."""
    if os.name != "nt":
        return None  # No equally reliable cross-platform ancestry adapter yet.
    powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / (
        "System32/WindowsPowerShell/v1.0/powershell.exe")
    command = (
        "$ErrorActionPreference='Stop';"
        "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false);"
        "$rows=@(Get-CimInstance Win32_Process -ErrorAction Stop | Select-Object "
        "@{n='pid';e={[int64]$_.ProcessId}},"
        "@{n='ppid';e={[int64]$_.ParentProcessId}},"
        "@{n='name';e={$_.Name}},@{n='command_line';e={$_.CommandLine}});"
        "ConvertTo-Json -InputObject $rows -Compress")
    try:
        result = subprocess.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True, check=True, timeout=8, encoding="utf-8-sig",
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        rows = json.loads(result.stdout) if not result.stderr.strip() else None
        return rows if isinstance(rows, list) and all(isinstance(row, dict) for row in rows) else None
    except (OSError, ValueError, UnicodeError, subprocess.SubprocessError):
        return None


def _arguments(command):
    # Windows quoting keeps backslashes literal. Unknown/unbalanced input fails closed.
    try:
        return [part[1:-1] if part[:1] == part[-1:] == '"' else part
                for part in shlex.split(command, posix=False)]
    except ValueError:
        return []


def _ui_command(command, root):
    arguments = _arguments(command)
    if not arguments:
        return False
    arguments = arguments[1:]
    if arguments[:1] == ["-u"]:
        arguments = arguments[1:]
    if not arguments:
        return False
    script = (root / arguments[0]).resolve()
    if script in {root / "sources/tools/start_web.py",
                  root / "sources/apps/_internal/web/web_session_launcher.py"}:
        return len(arguments) == 1
    if script != root / "sources/apps/_internal/web/web_session_runtime.py":
        return False
    tail = arguments[1:]
    options = dict(zip(tail[::2], tail[1::2]))
    required = {"--session-directory", "--session-id", "--job-name", "--port"}
    if len(tail) != 2 * len(options) or set(options) not in (required, required | {"--app"}):
        return False
    session = options["--session-id"]
    directory = (root / options["--session-directory"]).resolve()
    return bool(
        re.fullmatch(r"[0-9a-f]{32}", session)
        and re.fullmatch(r"Local\\SpineML_Web_[0-9a-f]{32}", options["--job-name"])
        and directory.parent == root / "rl_runs/web_sessions"
        and re.fullmatch(r"\d{8}_\d{6}_" + session, directory.name)
        and options["--port"].isascii() and options["--port"].isdigit()
        and 1 <= int(options["--port"]) <= 65535
        and (root / options.get("--app", "sources/apps/web_app.py")).resolve()
        == root / "sources/apps/web_app.py")


def training_workers_absent(plan) -> bool:
    """False for any ambiguous/unrelated Python; never kill or signal a process.

    The caller separately proves owner identities absent and locks the attempt.
    Only the reader and verified UI/redirector ancestors may be discounted;
    descendants are never exempt because they can be the orphan workers.
    """
    try:
        root = Path(plan["project_root"]).resolve()
        executable = Path(plan["python_executable"]).name.casefold()
        if not executable:
            return False
        rows = _process_inventory()
        if not isinstance(rows, list) or not rows:
            return False
        processes = {}
        for row in rows:
            if (not isinstance(row, dict) or type(row.get("pid")) is not int
                    or row["pid"] < 0 or type(row.get("ppid")) is not int
                    or row["ppid"] < 0 or row["pid"] in processes
                    or not {"pid", "ppid", "name", "command_line"} <= row.keys()
                    or not isinstance(row.get("name"), str) or not row["name"]
                    or row.get("command_line") is not None
                    and not isinstance(row["command_line"], str)):
                return False
            processes[row["pid"]] = row

        def python_process(row):
            name = row["name"].casefold()
            return (name == executable or name.startswith(("python", "pypy"))
                or "multiprocessing.spawn" in (row.get("command_line") or ""))

        def standard_python(row):
            return bool(re.fullmatch(r"python(?:\d+(?:\.\d+)*)?[tw]?(?:\.exe)?",
                                     row["name"].casefold()))

        current = processes.get(os.getpid())
        if not current or not current.get("command_line"):
            return False
        allowed, visited = {current["pid"]}, {current["pid"]}
        while current["ppid"] in processes:
            parent = processes[current["ppid"]]
            if parent["pid"] in visited:
                return False
            visited.add(parent["pid"])
            if not python_process(parent):
                break
            command = parent.get("command_line")
            redirector = (command == current["command_line"]
                          and standard_python(parent) and standard_python(current))
            if not command or not (redirector
                                   or _ui_command(command, root)):
                break
            allowed.add(parent["pid"])
            current = parent
        return all(not python_process(row) or row["pid"] in allowed
                   for row in rows)
    except (KeyError, OSError, TypeError, ValueError):
        return False
