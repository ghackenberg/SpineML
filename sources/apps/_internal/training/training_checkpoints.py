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

_ALGORITHMS = {"TianshouREINFORCE": "monte-carlo"}
# Der Kalibrierungsfaktor steht im signierten Baseline-Bericht, nicht hier:
# So bleiben auch alte Manifeste ohne diesen neuen Parameter unverändert fortsetzbar.
_SETTINGS = (
    "algorithm", "episodes", "workers", "train_seeds", "baseline_seeds",
    "evaluation_seeds", "seed", "max_simulation_time", "device", "batch_size",
    "learning_rate", "episodes_per_update", "gamma", "baseline_mode",
    "checkpoint_every",
    "embedding_dim", "hidden_dim", "unfinished_job_weight", "time_limit_penalty", "development_seeds",
)

_SETTING_DEFAULTS = {
    "embedding_dim": 32, "hidden_dim": 64, "unfinished_job_weight": 20.0,
    "time_limit_penalty": 30.0, "development_seeds": [41, 42], "mask_wait": False,
}


def normalized_training_settings(settings):
    """Ergänzt neue Standards in einer Kopie; signierte alte Manifeste bleiben unverändert."""
    values = dict(settings)
    for name, value in _SETTING_DEFAULTS.items():
        if isinstance(value, list):
            value = list(value)
        values.setdefault(name, value)
    return values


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
            or not math.isfinite(gamma) or not 0 <= gamma <= 1):
        raise ValueError("Das gespeicherte gamma muss zwischen 0 und 1 liegen.")
    hyperparameters = manifest.get("hyperparameters", {})
    if (isinstance(hyperparameters, dict) and "gamma" in hyperparameters
            and hyperparameters["gamma"] != gamma):
        raise ValueError("Gamma in Manifest und gespeicherten Trainingseinstellungen widersprechen sich.")
    baseline_mode = settings.get("baseline_mode", "none")
    if baseline_mode not in ("none", "past-episode-mean", "past-total-return"):
        raise ValueError("Der gespeicherte Return-Baseline-Modus ist nicht unterstützt.")
    if baseline_mode == "past-episode-mean" and gamma != 1.0:
        raise ValueError("Die gespeicherte Return-Baseline past-episode-mean benötigt gamma=1.")
    for metadata in (hyperparameters, manifest.get("runtime", {})):
        if (isinstance(metadata, dict) and "baseline_mode" in metadata
                and metadata["baseline_mode"] != baseline_mode):
            raise ValueError("Return-Baseline in Manifest und gespeicherten Trainingseinstellungen widersprechen sich.")
    validate_reward_configuration(settings, manifest.get("artifact_context", {}))
    for name in ("embedding_dim", "hidden_dim"):
        value = settings.get(name, _SETTING_DEFAULTS[name])
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Die gespeicherte Einstellung {name} muss eine positive ganze Zahl sein.")
        if name in manifest.get("policy_kwargs", {}) and manifest["policy_kwargs"][name] != value:
            raise ValueError(f"Netzgröße {name} widerspricht den gespeicherten Trainingseinstellungen.")
    for metadata in (hyperparameters, manifest.get("runtime", {}), manifest):
        if not isinstance(metadata, dict):
            continue
        reject_legacy_wait_penalty(metadata)
    if not checkpoint_path(directory, manifest).is_file():
        raise ValueError("Es wurde noch keine vollständige Trainingssicherung geschrieben.")
    return manifest


def reject_legacy_wait_penalty(metadata):
    """Alte Läufe ohne Abzug bleiben lesbar; andere Rewards werden nicht still geändert."""
    penalty = metadata.get("voluntary_wait_penalty", 0.0)
    if isinstance(penalty, bool) or not isinstance(penalty, (int, float)) or penalty != 0:
        raise ValueError("Läufe mit freiwilligem Warteabzug werden nicht mehr unterstützt.")


def validate_reward_configuration(settings: Mapping, context: Mapping) -> None:
    """Prüft die Reward-Einstellungen, ohne signierte Altdaten zu verändern."""
    if not isinstance(context, Mapping):
        raise ValueError("Der Trainingskontext muss ein Dictionary sein.")
    environment = context.get("environment", {})
    if not isinstance(environment, Mapping):
        raise ValueError("Der Trainingskontext enthält keine gültigen Environment-Einstellungen.")
    reject_legacy_wait_penalty(settings)
    reject_legacy_wait_penalty(environment)
    if settings.get("training_wait_weight") != environment.get("training_wait_weight"):
        raise ValueError("Inconsistent training wait weight")
    for name, default in (("unfinished_job_weight", 20.0), ("time_limit_penalty", 30.0)):
        value = settings.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} muss endlich und nichtnegativ sein.")
        saved = environment.get(name, default)
        if isinstance(saved, bool) or not isinstance(saved, (int, float)) or not math.isfinite(saved) or saved < 0:
            raise ValueError(f"Der gespeicherte Kontext enthält keinen gültigen Wert für {name}.")
        if value != saved:
            raise ValueError(f"Reward-Einstellung {name} stimmt nicht mit dem gespeicherten Kontext überein.")


def training_settings(args):
    reject_legacy_wait_penalty(vars(args))
    settings = {}
    for name in _SETTINGS:
        if hasattr(args, name):
            settings[name] = getattr(args, name)
    if settings.get("algorithm") == "monte-carlo":
        settings.setdefault("gamma", 1.0)
        settings.setdefault("baseline_mode", "none")
    if getattr(args, "training_wait_weight", None) is not None:
        settings["training_wait_weight"] = args.training_wait_weight
    if getattr(args, "development_every", None):
        settings["development_every"] = args.development_every
    if getattr(args, "two_head", False):
        settings["two_head"] = True
    settings["mask_wait"] = bool(getattr(args, "mask_wait", False))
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
    for name in ("embedding_dim", "hidden_dim"):
        if getattr(model.policy, name) != manifest["training_settings"].get(name, _SETTING_DEFAULTS[name]):
            raise ValueError(f"Die Trainingssicherung widerspricht der gespeicherten Netzgröße {name!r}.")


def checkpoint_callback(args, manifest):
    """Schreibt nur vollständige Sammlungen/Runden; eine alte Sicherung bleibt bis dahin gültig."""
    from SpineML.Control.RLPolicy.Shared.TrainingStateStorage import atomic_write

    def save(model, *, force=False):
        completed = model.collections_completed
        if (not force and completed and completed % getattr(args, "checkpoint_every", 1)
                and model.episodes_collected < args.episodes):
            return False
        model.training_run_id = manifest["training_run_id"]
        model.training_signature = training_signature(manifest)
        path = checkpoint_path(args.output, manifest)
        atomic_write(path, model.save_training_checkpoint)
        with path.open("rb") as stream:
            checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        progress = {
            "episodes": int(model.episodes_collected), "collections": int(model.collections_completed),
            "gradient_updates": int(model.gradient_updates), "checkpoint_file": path.name,
            "training_run_id": manifest["training_run_id"], "training_signature": model.training_signature,
            "checkpoint_sha256": checkpoint_sha256,
        }

        def write_progress(target):
            target.write_text(json.dumps(progress, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

        atomic_write(Path(args.output) / "checkpoint_progress.json", write_progress)
        print(f"Trainingsstand gesichert: {model.episodes_collected}/{args.episodes} Episoden ({path.name}).", flush=True)
        return True

    return save
