"""Verbindet Trainingssicherungen mit dem ursprünglichen Lauf und seinen Einstellungen."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from uuid import uuid4


_ALGORITHMS = {"TianshouREINFORCE": "monte-carlo", "Dreamer": "dreamer"}
_SETTINGS = (
    "algorithm", "episodes", "workers", "train_seeds", "baseline_seeds",
    "evaluation_seeds", "seed", "max_simulation_time", "device", "batch_size",
    "learning_rate", "episodes_per_update", "episodes_per_round", "validation_seeds",
    "sequence_length", "imagination_horizon", "world_model_updates", "imagination_updates",
    "checkpoint_every",
)


def has_run_data(directory):
    return any(path.name != ".training.lock" for path in Path(directory).iterdir())


@contextmanager
def training_run_lock(directory):
    """Genau ein schreibender Trainingsprozess pro Ordner; der OS-Lock endet auch beim Absturz."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / ".training.lock"
    if lock_path.is_symlink():
        raise ValueError("Die Trainingssperre darf kein symbolischer Link sein.")
    with lock_path.open("a+b") as stream:
        if lock_path.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("In diesem Trainingsordner läuft bereits ein Training oder die Sperre ist nicht verfügbar.") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def checkpoint_path(directory, manifest):
    name = manifest.get("training_checkpoint_file")
    if (not isinstance(name, str) or not name or name in (".", "..")
            or "\x00" in name or ":" in name
            or PurePosixPath(name).name != name or PureWindowsPath(name).name != name):
        raise ValueError("Das Manifest enthält keinen gültigen Trainingssicherungs-Dateinamen.")
    return Path(directory).resolve() / name


def read_resume_manifest(directory):
    """Liest nur eigene vorhandene Läufe; startet weder Baseline noch Simulation."""
    directory = Path(directory).resolve()
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Trainingsmanifest nicht lesbar: {directory / 'manifest.json'}") from error
    if not isinstance(manifest, dict) or manifest.get("algorithm") not in _ALGORITHMS:
        raise ValueError("Der Ordner enthält kein unterstütztes Training.")
    if (manifest.get("training_state_version") != 1
            or not isinstance(manifest.get("training_run_id"), str)
            or not manifest["training_run_id"]
            or not isinstance(manifest.get("training_settings"), dict)):
        raise ValueError(
            "Dieser ältere Lauf enthält noch keinen vollständigen Trainingszustand. "
            "Sein Netz kann für Vorhersagen geladen, aber nicht zuverlässig fortgesetzt werden."
        )
    settings = manifest["training_settings"]
    if settings.get("algorithm") != _ALGORITHMS[manifest["algorithm"]]:
        raise ValueError("Lernverfahren und gespeicherte Trainingseinstellungen widersprechen sich.")
    if not checkpoint_path(directory, manifest).is_file():
        raise ValueError("Es wurde noch keine vollständige Trainingssicherung geschrieben.")
    return manifest


def training_settings(args):
    return {name: getattr(args, name) for name in _SETTINGS if hasattr(args, name)}


def checkpoint_manifest(args, extension):
    """Diese unveränderlichen Angaben ordnen eine Sicherung genau einem Trainingslauf zu."""
    return {
        "training_state_version": 1,
        "training_run_id": uuid4().hex,
        "training_checkpoint_file": "training_checkpoint" + extension,
        "training_settings": training_settings(args),
    }


def training_signature(manifest):
    fixed = {name: manifest[name] for name in ("artifact_context", "baseline", "training_settings")}
    encoded = json.dumps(fixed, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_resumed_model(model, manifest, observation_space, action_space, network_schema):
    if getattr(model, "training_run_id", None) != manifest["training_run_id"]:
        raise ValueError("Die Trainingssicherung gehört nicht zu diesem Trainingsmanifest.")
    if getattr(model, "training_signature", None) != training_signature(manifest):
        raise ValueError("Fabrik-, Bewertungs- oder Trainingseinstellungen wurden seit der Sicherung verändert.")
    if (model.observation_space != observation_space or model.action_space != action_space
            or model.network_schema != network_schema):
        raise ValueError("Die Trainingssicherung passt nicht zur Fabrik oder zur Netzeingabe.")
    for name in ("batch_size", "learning_rate", "episodes_per_update", "sequence_length", "imagination_horizon", "seed"):
        if name in manifest["training_settings"] and hasattr(model, name):
            if getattr(model, name) != manifest["training_settings"][name]:
                raise ValueError(f"Die Trainingssicherung widerspricht der gespeicherten Einstellung {name!r}.")


def checkpoint_callback(args, manifest, *, dreamer=False):
    """Schreibt nur vollständige Sammlungen/Runden; eine alte Sicherung bleibt bis dahin gültig."""
    from SpineML.Control.RLPolicy.Shared.TrainingCheckpoint import atomic_write

    def save(model):
        completed = model.rounds_completed if dreamer else model.collections_completed
        if (completed and completed % getattr(args, "checkpoint_every", 1)
                and model.episodes_collected < args.episodes):
            return
        model.training_run_id = manifest["training_run_id"]
        model.training_signature = training_signature(manifest)
        path = checkpoint_path(args.output, manifest)
        atomic_write(path, model.save_training_checkpoint)
        print(f"Trainingsstand gesichert: {model.episodes_collected}/{args.episodes} Episoden ({path.name}).", flush=True)

    return save
