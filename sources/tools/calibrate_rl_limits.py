"""Kalibriert das simulierte RL-Zeitlimit mit CPU-Referenzläufen, ohne Training."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

SOURCES_DIRECTORY = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(SOURCES_DIRECTORY)]:
    sys.path.insert(0, str(SOURCES_DIRECTORY))

DEFAULT_BASELINE_SEEDS = tuple(range(31, 41))
PROTECTED_MODEL_DIRECTORY = SOURCES_DIRECTORY.parent / "trained_models"


def simulation_seed(value: str) -> int:
    number = int(value)
    if not 0 <= number < 2**64:
        raise argparse.ArgumentTypeError("Simulations-Seeds müssen zwischen 0 und 2**64-1 liegen.")
    return number


def safety_factor(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 1:
        raise argparse.ArgumentTypeError("Der Sicherheitsfaktor muss endlich und größer als 1 sein.")
    return number


def _new_output_path(path: Path) -> Path:
    """Prüft nur; erstellt und verändert vor den Referenzläufen keine Datei."""
    requested = path.expanduser()
    if requested.suffix.lower() != ".json":
        raise ValueError("--output muss eine neue .json-Berichtsdatei sein, kein Modell oder Checkpoint.")
    # Auch ein defekter symbolischer Link ist ein vorhandenes fremdes Ziel.
    if requested.exists() or requested.is_symlink():
        raise ValueError("--output ist bereits vorhanden; Dateien und Verzeichnisse werden nicht überschrieben.")
    output = requested.resolve()
    if output.is_relative_to(PROTECTED_MODEL_DIRECTORY.resolve()):
        raise ValueError("Berichte dürfen nicht in trained_models geschrieben werden.")
    if output.exists() or output.is_symlink():
        raise ValueError("--output ist bereits vorhanden; Dateien und Verzeichnisse werden nicht überschrieben.")
    parent = output.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if not parent.is_dir():
        raise ValueError("Der übergeordnete Ausgabepfad muss ein Verzeichnis sein.")
    return output


def parse_arguments(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--model", type=Path,
        help="Fabrikkonfiguration (.py), nicht ein trainiertes Netz. Standard: Optimierungsanwendung.",
    )
    parser.add_argument(
        "--baseline-seeds", type=simulation_seed, nargs="+", default=list(DEFAULT_BASELINE_SEEDS),
        help="Mindestens zwei verschiedene Referenz-Seeds ohne Duplikate. Standard: 31 bis 40 (10 Läufe).",
    )
    parser.add_argument(
        "--limit-safety-factor", type=safety_factor, default=2.0,
        help="Endlicher Faktor größer als 1 auf die größte tatsächliche Simulationsendzeit; Standard: 2 (+100 %% Reserve).",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Neue .json-Datei für den vollständigen Bericht; vorhandene Dateien bleiben unverändert.",
    )
    args = parser.parse_args(argv)
    if len(args.baseline_seeds) < 2 or len(set(args.baseline_seeds)) != len(args.baseline_seeds):
        parser.error("--baseline-seeds benötigt mindestens zwei verschiedene Seeds ohne Duplikate.")
    try:
        args.output = _new_output_path(args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return parser, args


def _load_calibration_api():
    # Absichtlich erst nach Argument-/Zielprüfung. Keine Netze, Trainer oder CUDA laden.
    from SpineML.Control.RLPolicy.Shared.TrainingSetup import calibrate_references, load_app_configuration
    from SpineML.SimulationExecution.ModelLoader import _resolve_model_path

    return calibrate_references, load_app_configuration, _resolve_model_path


def _calibrated_limit(baseline: dict) -> float:
    try:
        limit = baseline["limit_calibration"]["max_simulation_time"]
    except (KeyError, TypeError) as error:
        raise ValueError("Der Referenzbericht enthält kein kalibriertes Simulationslimit.") from error
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("Das kalibrierte Simulationslimit muss endlich und positiv sein.")
    return float(limit)


def _write_new_report(output: Path, report: dict) -> None:
    # Vor dem exklusiven Anlegen vollständig prüfen: NaN/Inf oder nicht
    # JSON-fähige Referenzdaten dürfen keinen halben Abschlussbericht erzeugen.
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            created = True
            stream.write(rendered)
    except BaseException:
        if created:
            output.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> None:
    command_arguments = list(sys.argv[1:] if argv is None else argv)
    parser, args = parse_arguments(command_arguments)
    started_at = perf_counter()
    try:
        calibrate_references, load_app_configuration, resolve_model_path = _load_calibration_api()
    except ImportError as error:
        parser.error(f'Kalibrierungspakete fehlen: python -m pip install -e ".[rl]"\n{error}')
    try:
        selected_model = args.model
        if selected_model is None:
            selected_model = load_app_configuration()["model_file"]
        model_file = resolve_model_path(selected_model)
        model_hash = hashlib.sha256(model_file.read_bytes()).hexdigest()
        print("CPU-Referenzkalibrierung: keine Netze, kein Training, kein CUDA.", flush=True)
        _, baseline = calibrate_references(
            model_file, args.baseline_seeds,
            limit_safety_factor=args.limit_safety_factor,
            progress=lambda seed: print(f"  Baseline-Seed {seed}", flush=True),
        )
        calibrated_limit = _calibrated_limit(baseline)
        if hashlib.sha256(model_file.read_bytes()).hexdigest() != model_hash:
            raise ValueError("Die Fabrikkonfiguration wurde während der Kalibrierung verändert; kein Bericht gespeichert.")
        report = {
            "schema_version": 1,
            "report_type": "rl_limit_calibration",
            "status": "finished",
            "model_file": str(model_file),
            "model_sha256": model_hash,
            "baseline": baseline,
            "elapsed_seconds": perf_counter() - started_at,
            "provenance": {
                "command": [sys.executable, str(Path(__file__).resolve()), *command_arguments],
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        }
        _write_new_report(args.output, report)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(
        f"Kalibriertes Simulationslimit: {calibrated_limit:g} h "
        f"(Sicherheitsfaktor {args.limit_safety_factor:g}).",
        flush=True,
    )
    print(f"Bericht: {args.output}", flush=True)


if __name__ == "__main__":
    main()
