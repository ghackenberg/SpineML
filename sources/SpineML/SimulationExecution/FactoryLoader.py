"""Lädt eine Fabrikdatei und gibt ihr Layout und Szenario zurück."""

from __future__ import annotations

from pathlib import Path
import runpy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..Configuration import Layout, Scenario


SOURCES_DIRECTORY = Path(__file__).resolve().parents[2]
SIMULATION_EXAMPLES_DIRECTORY = SOURCES_DIRECTORY / "simulationexamples"

# Alte Dateinamen bleiben fuer gespeicherte Einstellungen auffindbar.
OLD_EXAMPLE_NAMES = {
    "compact_factory.py": "example_1.py",
    "two_corridor_factory.py": "example_2.py",
    "mixed_production_factory.py": "example_5.py",
    "example-1.py": "example_1.py",
    "example-2.py": "example_2.py",
    "example-5.py": "example_5.py",
}


def _resolve_model_path(model_file: str | Path) -> Path:
    """Findet die angegebene Datei oder sucht ihren Namen im Beispielordner."""
    path = Path(model_file)
    if path.suffix != ".py":
        raise ValueError("Bitte den vollständigen Dateinamen angeben, z. B. example_5.py.")
    if not path.is_file():
        local_example = path.parent == Path(".") or path.parent.resolve() == SIMULATION_EXAMPLES_DIRECTORY
        if local_example and path.name in OLD_EXAMPLE_NAMES:
            path = SIMULATION_EXAMPLES_DIRECTORY / OLD_EXAMPLE_NAMES[path.name]
        else:
            path = SIMULATION_EXAMPLES_DIRECTORY / path
    if not path.is_file():
        raise FileNotFoundError(f"Modelldatei nicht gefunden: {model_file}")
    return path.resolve()


def load_layout_and_scenario(model_path: str | Path) -> tuple[Layout, Scenario]:
    """Lädt die Konfiguration, ohne ihre Simulation zu starten."""
    path = _resolve_model_path(model_path)
    # Der __main__-Block der Fabrikdatei soll beim Laden nicht ausgeführt werden.
    model = runpy.run_path(str(path), run_name="spine_model")
    layout = model["layout"]
    scenario = model["scenario"]
    return layout, scenario
