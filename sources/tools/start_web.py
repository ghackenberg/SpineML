"""Startet die Weboberfläche für Optimierung, Netztraining und Vergleich."""

import sys
from pathlib import Path


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from apps._internal.web.web_session_launcher import main

    raise SystemExit(main())
