"""Verbindet Trainingssicherungen mit dem ursprünglichen Lauf und seinen Einstellungen."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from uuid import uuid4

from SpineML.Control.RLPolicy.Shared.VoluntaryWaitPenalty import (
    checked_voluntary_wait_penalty,
    checked_voluntary_wait_penalty_cap,
    checked_voluntary_wait_penalty_mode,
)


_ALGORITHMS = {"TianshouREINFORCE": "monte-carlo"}
# Der Kalibrierungsfaktor steht im signierten Baseline-Bericht, nicht hier:
# So bleiben auch alte Manifeste ohne diesen neuen Parameter unverändert fortsetzbar.
_SETTINGS = (
    "algorithm", "episodes", "workers", "train_seeds", "baseline_seeds",
    "evaluation_seeds", "seed", "max_simulation_time", "device", "batch_size",
    "learning_rate", "episodes_per_update", "gamma", "baseline_mode", "voluntary_wait_penalty",
    "voluntary_wait_penalty_mode", "voluntary_wait_penalty_cap",
    "checkpoint_every",
)


def has_run_data(directory):
    for path in Path(directory).iterdir():
        if path.name != ".training.lock":
            return True
    return False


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
    gamma = settings.get("gamma", 1.0)
    if (isinstance(gamma, bool) or not isinstance(gamma, (int, float))
            or not math.isfinite(gamma) or not 0 < gamma <= 1):
        raise ValueError("Das gespeicherte gamma muss größer als 0 und höchstens 1 sein.")
    hyperparameters = manifest.get("hyperparameters", {})
    if (isinstance(hyperparameters, dict) and "gamma" in hyperparameters
            and hyperparameters["gamma"] != gamma):
        raise ValueError("Gamma in Manifest und gespeicherten Trainingseinstellungen widersprechen sich.")
    baseline_mode = settings.get("baseline_mode", "none")
    if baseline_mode not in ("none", "past-episode-mean", "past-total-return"):
        raise ValueError("Der gespeicherte Return-Baseline-Modus ist nicht unterstützt.")
    if baseline_mode != "none" and gamma != 1.0:
        raise ValueError("Die gespeicherte Return-Baseline past-episode-mean benötigt gamma=1.")
    for metadata in (hyperparameters, manifest.get("runtime", {})):
        if (isinstance(metadata, dict) and "baseline_mode" in metadata
                and metadata["baseline_mode"] != baseline_mode):
            raise ValueError("Return-Baseline in Manifest und gespeicherten Trainingseinstellungen widersprechen sich.")
    penalty = validate_wait_penalty_configuration(settings, manifest.get("artifact_context", {}))
    penalty_mode = checked_voluntary_wait_penalty_mode(settings.get("voluntary_wait_penalty_mode", "constant"))
    penalty_cap = checked_voluntary_wait_penalty_cap(settings.get("voluntary_wait_penalty_cap", 10))
    for metadata in (hyperparameters, manifest.get("runtime", {}), manifest):
        if not isinstance(metadata, dict):
            continue
        for name, expected, validator in (
                ("voluntary_wait_penalty", penalty, checked_voluntary_wait_penalty),
                ("voluntary_wait_penalty_mode", penalty_mode, checked_voluntary_wait_penalty_mode),
                ("voluntary_wait_penalty_cap", penalty_cap, checked_voluntary_wait_penalty_cap)):
            if name in metadata and validator(metadata[name]) != expected:
                raise ValueError(f"{name} in Manifest und Trainingseinstellungen widersprechen sich.")
    if not checkpoint_path(directory, manifest).is_file():
        raise ValueError("Es wurde noch keine vollständige Trainingssicherung geschrieben.")
    return manifest


def validate_wait_penalty_configuration(settings: Mapping, context: Mapping) -> float:
    """Prüft den optionalen Reward-Abzug, ohne signierte Altdaten zu ergänzen."""
    penalty = checked_voluntary_wait_penalty(settings.get("voluntary_wait_penalty", 0.0))
    if not isinstance(context, Mapping):
        raise ValueError("Der Trainingskontext muss ein Dictionary sein.")
    environment = context.get("environment", {})
    if not isinstance(environment, Mapping):
        raise ValueError("Der Trainingskontext enthält keine gültigen Environment-Einstellungen.")
    saved_penalty = checked_voluntary_wait_penalty(environment.get("voluntary_wait_penalty", 0.0))
    if settings.get("training_wait_weight") != environment.get("training_wait_weight"):
        raise ValueError("Inconsistent training wait weight")
    if saved_penalty != penalty:
        raise ValueError("voluntary_wait_penalty in Trainingskontext und Trainingseinstellungen widersprechen sich.")
    for name, default, validator in (
            ("voluntary_wait_penalty_mode", "constant", checked_voluntary_wait_penalty_mode),
            ("voluntary_wait_penalty_cap", 10, checked_voluntary_wait_penalty_cap)):
        if validator(settings.get(name, default)) != validator(environment.get(name, default)):
            raise ValueError(f"{name} in Trainingskontext und Trainingseinstellungen widersprechen sich.")
    if penalty and settings.get("baseline_mode", "none") not in ("none", "past-total-return"):
        raise ValueError("Die Return-Baseline past-episode-mean unterstützt keine Zwischenrewards; voluntary_wait_penalty muss 0 sein.")
    return penalty


def training_settings(args):
    settings = {}
    for name in _SETTINGS:
        if hasattr(args, name):
            settings[name] = getattr(args, name)
    if settings.get("algorithm") == "monte-carlo":
        settings.setdefault("gamma", 1.0)
        settings.setdefault("baseline_mode", "none")
        settings.setdefault("voluntary_wait_penalty", 0.0)
        settings.setdefault("voluntary_wait_penalty_mode", "constant")
        settings.setdefault("voluntary_wait_penalty_cap", 10)
    if getattr(args, "training_wait_weight", None) is not None:
        settings["training_wait_weight"] = args.training_wait_weight
    if getattr(args, "development_every", None):
        settings["development_every"] = args.development_every
    if getattr(args, "two_head", False):
        settings["two_head"] = True
    if getattr(args, "mask_wait", False):
        settings["mask_wait"] = True
    return settings


def checkpoint_manifest(args, extension):
    """Diese unveränderlichen Angaben ordnen eine Sicherung genau einem Trainingslauf zu."""
    return {
        "training_state_version": 1,
        "training_run_id": uuid4().hex,
        "training_checkpoint_file": "training_checkpoint" + extension,
        "training_settings": training_settings(args),
    }


def training_signature(manifest):
    fixed = {}
    for name in ("artifact_context", "baseline", "training_settings"):
        fixed[name] = manifest[name]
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
    for name in ("batch_size", "learning_rate", "episodes_per_update", "seed"):
        if name in manifest["training_settings"] and hasattr(model, name):
            if getattr(model, name) != manifest["training_settings"][name]:
                raise ValueError(f"Die Trainingssicherung widerspricht der gespeicherten Einstellung {name!r}.")
    if getattr(model, "gamma", 1.0) != manifest["training_settings"].get("gamma", 1.0):
        raise ValueError("Die Trainingssicherung widerspricht der gespeicherten Einstellung 'gamma'.")
    if getattr(model, "baseline_mode", "none") != manifest["training_settings"].get("baseline_mode", "none"):
        raise ValueError("Die Trainingssicherung widerspricht der gespeicherten Einstellung 'baseline_mode'.")


def checkpoint_callback(args, manifest):
    """Schreibt nur vollständige Sammlungen/Runden; eine alte Sicherung bleibt bis dahin gültig."""
    from SpineML.Control.RLPolicy.Shared.TrainingStateStorage import atomic_write

    def save(model):
        completed = model.collections_completed
        if (completed and completed % getattr(args, "checkpoint_every", 1)
                and model.episodes_collected < args.episodes):
            return
        model.training_run_id = manifest["training_run_id"]
        model.training_signature = training_signature(manifest)
        path = checkpoint_path(args.output, manifest)
        atomic_write(path, model.save_training_checkpoint)
        print(f"Trainingsstand gesichert: {model.episodes_collected}/{args.episodes} Episoden ({path.name}).", flush=True)

    return save
