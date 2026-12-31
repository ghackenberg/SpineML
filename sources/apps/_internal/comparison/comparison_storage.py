"""Speichert Vergleichsdaten vollständig, auch bei kurzen Windows-Dateisperren."""

import json
import os
from pathlib import Path
import time
from uuid import uuid4


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")

        # Ein Leser oder Virenscanner kann den Austausch kurz blockieren.
        # Bis zu 1,5 Sekunden erneut versuchen; die alte Datei bleibt intakt.
        for attempt in range(31):
            try:
                os.replace(temporary, path)
                return
            except OSError as error:
                temporary_lock = (isinstance(error, PermissionError)
                                  or getattr(error, "winerror", None) in (5, 32, 33))
                if not temporary_lock or attempt == 30:
                    raise
                time.sleep(0.05)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass  # Nur die eigene temporäre Datei; ein echter Schreibfehler bleibt sichtbar.
