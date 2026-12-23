"""Opt-in child bootstrap, on PYTHONPATH only for a managed SpineML web session.

Windows Store/venv launchers can change job inheritance. Every Python child
therefore joins explicitly before executing its server, training or worker code.
Fail closed: Python normally ignores sitecustomize exceptions, which would leave
an uncontained worker. This bootstrap must instead exit without running that code.
"""

import os
import sys

_job_name = os.environ.get("SPINEML_WEB_JOB_NAME")
if _job_name:
    try:
        from apps._internal.web.web_session_processes import join_current_process
        join_current_process(_job_name)
        # Match multiprocessing's Windows-venv workaround: spawn the base
        # interpreter directly, preserving the venv via its launcher setting.
        # A fresh venv redirector creates another job and silently breaks away.
        _venv_python = os.environ.get("SPINEML_WEB_VENV_PYTHON")
        if _venv_python and getattr(sys, "_base_executable", None):
            os.environ["__PYVENV_LAUNCHER__"] = _venv_python
            sys.executable = sys._base_executable
    except BaseException as error:
        try:
            print(f"SpineML: sichere Web-Prozesszuordnung fehlgeschlagen: {error}",
                  file=sys.stderr, flush=True)
        finally:
            os._exit(71)
