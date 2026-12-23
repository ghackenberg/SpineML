"""Diagnostiziert Aktionspräfixe eines eingefrorenen RL-Modells, ohne Training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import random
import sys
from time import perf_counter
from types import SimpleNamespace


SOURCES_DIRECTORY = Path(__file__).resolve().parents[1]
PROJECT_DIRECTORY = SOURCES_DIRECTORY.parent
if str(SOURCES_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCES_DIRECTORY))


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Die Anzahl der Trace-Entscheidungen muss positiv sein.")
    return number


def seed_int(value: str) -> int:
    number = int(value)
    if not 0 <= number < 2**64:
        raise argparse.ArgumentTypeError("Seeds müssen ganze Zahlen von 0 bis 2**64-1 sein.")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Trainingsordner mit manifest.json und .pt-Checkpoint.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Neuer Ordner außerhalb von trained_models und Trainingsordner.")
    parser.add_argument("--model", type=Path,
                        help="Optionaler lokaler Pfad derselben Fabrikdatei; SHA256 muss übereinstimmen.")
    parser.add_argument("--seeds", type=seed_int, nargs="+",
                        help="Standard: evaluation_seeds aus dem Manifest.")
    parser.add_argument("--policy-seed", type=seed_int,
                        help="Unabhängiger Zufallsstartwert für die stochastische Netzauswahl; "
                             "Standard: jeweils der Simulations-Seed. Argmax zieht keine Aktion zufällig.")
    parser.add_argument("--trace-decisions", type=positive_int, default=100,
                        help="Maximale Entscheidungen je Diagnosepräfix (Standard: 100).")
    parser.add_argument("--modes", choices=("argmax", "sampling", "hierarchical"), nargs="+",
                        default=["argmax", "sampling"],
                        help="Auswahlmodi (Standard: argmax sampling).")
    return parser


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _seeds(values, label: str, *, allow_empty: bool = False) -> list[int]:
    if not isinstance(values, list) or (not values and not allow_empty):
        raise ValueError(f"{label}: eine Seed-Liste ist erforderlich.")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64
           for seed in values):
        raise ValueError(f"{label}: Seeds müssen ganze Zahlen von 0 bis 2**64-1 sein.")
    if len(set(values)) != len(values):
        raise ValueError(f"{label}: doppelte Seeds sind nicht erlaubt.")
    return list(values)


def _check_output_directory(output: Path, run_directory: Path) -> None:
    if output.exists():
        raise ValueError("Der Ergebnisordner muss neu sein; kein Überschreiben/Resume.")
    if output == run_directory or run_directory in output.parents:
        raise ValueError("Der Ergebnisordner darf nicht im Trainingsordner liegen.")
    if any(part.casefold() == "trained_models" for part in output.parts):
        raise ValueError("Ergebnisse dürfen nicht innerhalb von trained_models liegen.")
    if output.suffix.lower() in (".pt", ".zip"):
        raise ValueError("Der Ergebnisordner darf kein Modell-Checkpoint sein.")


def build_plan(run_dir: Path, output_dir: Path, *, model: Path | None = None,
               seeds: list[int] | None = None, trace_decisions: int = 100,
               modes: list[str] | None = None, policy_seed: int | None = None) -> dict:
    """Schreibfreier Vorabcheck mit ausschließlich der Python-Standardbibliothek."""
    directory, output = run_dir.resolve(), output_dir.resolve()
    _check_output_directory(output, directory)
    if isinstance(trace_decisions, bool) or not isinstance(trace_decisions, int) or trace_decisions < 1:
        raise ValueError("Die Anzahl der Trace-Entscheidungen muss positiv sein.")
    if policy_seed is not None:
        policy_seed = _seeds([policy_seed], "Policy")[0]
    modes = ["argmax", "sampling"] if modes is None else list(modes)
    if not modes or any(mode not in ("argmax", "sampling", "hierarchical") for mode in modes):
        raise ValueError("Mindestens ein Modus aus argmax, hierarchical und sampling ist erforderlich.")
    if len(set(modes)) != len(modes):
        raise ValueError("Doppelte Auswahlmodi sind nicht erlaubt.")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Das Manifest muss einen RL-Trainingslauf beschreiben.")
    if (manifest.get("algorithm") != "TianshouREINFORCE"
            or manifest.get("policy_class") not in ("MonteCarloPolicy", "ReinforcePolicy")):
        raise ValueError("Nur aktuelle Monte-Carlo-Modelle sind zulässig.")
    # Derselbe Dateinamenschutz wie im Evaluator; zusätzlich nur normale .pt-Dateien.
    name = manifest.get("checkpoint_file", "model.pt")
    if (not isinstance(name, str) or not name or "\x00" in name or ":" in name
            or PurePosixPath(name).name != name or PureWindowsPath(name).name != name
            or Path(name).suffix.lower() != ".pt"):
        raise ValueError("Der Checkpoint muss ein .pt-Dateiname im Trainingsordner sein.")
    checkpoint = directory / name
    if not checkpoint.is_file():
        raise ValueError(f"Modell-Checkpoint fehlt: {checkpoint}")
    if checkpoint.resolve().parent != directory:
        raise ValueError("Der Modell-Checkpoint muss innerhalb des Trainingsordners liegen.")
    selected_seeds = _seeds(manifest.get("evaluation_seeds") if seeds is None else seeds, "Test")
    baseline = manifest.get("baseline")
    if not isinstance(baseline, dict):
        raise ValueError("Die gespeicherten Baseline-Seeds fehlen.")
    protected_seeds = set(_seeds(manifest.get("train_seeds"), "Training"))
    protected_seeds.update(_seeds(baseline.get("seeds"), "Baseline"))
    protected_seeds.update(_seeds(manifest.get("validation_seeds") or [], "Validation", allow_empty=True))
    if protected_seeds.intersection(selected_seeds):
        raise ValueError("Trace-Seeds müssen außerhalb von Training, Baseline und gespeicherten Prüfläufen liegen.")
    context = manifest.get("artifact_context")
    required = {"schema_version", "model_file", "model_sha256", "global_weights",
                "baseline_reference_values", "environment", "observation_schema"}
    if not isinstance(context, dict) or not required.issubset(context):
        raise ValueError("Im Manifest fehlt ein vollständiger artifact_context.")
    if isinstance(context["schema_version"], bool) or context["schema_version"] != 6:
        raise ValueError("Aktuelles Beobachtungsschema 6 ist erforderlich.")
    for key in ("global_weights", "baseline_reference_values", "environment", "observation_schema"):
        if not isinstance(context[key], dict) or not context[key]:
            raise ValueError(f"Ungültiger Kontextwert: {key}.")
    saved_model = context["model_file"]
    if not isinstance(saved_model, str) or not saved_model.strip() or "\x00" in saved_model:
        raise ValueError("Der gespeicherte Fabrikmodellpfad ist ungültig.")
    if model is None and not Path(saved_model).is_absolute():
        raise ValueError("Ein relativer gespeicherter Fabrikpfad benötigt --model.")
    selected_model = Path(saved_model) if model is None else model
    if selected_model.suffix != ".py":
        raise ValueError("Das Fabrikmodell muss eine .py-Datei sein, kein NN-Checkpoint.")
    if not selected_model.is_file():
        selected_model = SOURCES_DIRECTORY / "examples" / "normal" / selected_model
    if not selected_model.is_file():
        raise ValueError(f"Fabrikmodell fehlt: {selected_model}")
    selected_model = selected_model.resolve()
    factory_hash = sha256(selected_model)
    if factory_hash != context["model_sha256"]:
        raise ValueError("Der Fabrikmodell-SHA256 stimmt nicht mit dem Manifest überein.")
    return {"run_dir": directory, "output_dir": output, "manifest": manifest,
            "manifest_sha256": sha256(manifest_path), "checkpoint": checkpoint,
            "checkpoint_sha256_before": sha256(checkpoint), "model": selected_model,
            "factory_sha256": factory_hash, "test_seeds": selected_seeds,
            "policy_seed": policy_seed,
            "policy_seed_mode": "simulation_seed" if policy_seed is None else "independent",
            "modes": modes, "trace_decisions": trace_decisions}


def _load_runtime(manifest: dict) -> SimpleNamespace:
    """Erst nach dem Vorabcheck Torch, Netzklassen und Simulation importieren."""
    import numpy as np
    import torch
    from SpineML.Control.RLPolicy.Shared.TrainedPolicy import training_algorithm_classes, training_checkpoint_path
    from SpineML.Control.RLPolicy.Shared.SpineRLEnv import SpineRLEnv
    from SpineML.Control.RLPolicy.Shared.TrainingSetup import validate_training_context
    from tools.action_diagnostics import trace_prefix

    algorithm_class, policy_class = training_algorithm_classes(manifest)
    return SimpleNamespace(np=np, torch=torch, algorithm_class=algorithm_class,
                           policy_class=policy_class, checkpoint_path=training_checkpoint_path,
                           environment_class=SpineRLEnv, validate_context=validate_training_context,
                           trace_prefix=trace_prefix)


def run_trace(plan: dict) -> dict:
    """Erfasst frische Diagnosepräfixe; kein learn(), save() oder vollständiger Vergleich."""
    started_at = perf_counter()
    directory, output = plan["run_dir"], plan["output_dir"]
    _check_output_directory(output, directory)
    runtime = _load_runtime(plan["manifest"])
    np, torch = runtime.np, runtime.torch
    if not torch.cuda.is_available():
        raise ValueError("NN-Vorhersagen benötigen eine CUDA-GPU und CUDA-PyTorch. Kein CPU-Fallback.")
    device = torch.device("cuda")
    try:
        probe = torch.ones(1, device=device)
        torch.cuda.synchronize(device)
        del probe
    except RuntimeError as error:
        raise ValueError("Die CUDA-GPU ist für NN-Vorhersagen nicht verfügbar.") from error
    gpu_index = torch.cuda.current_device()
    torch.set_num_threads(1)
    checkpoint = runtime.checkpoint_path(directory, plan["manifest"])
    if checkpoint != plan["checkpoint"] or sha256(checkpoint) != plan["checkpoint_sha256_before"]:
        raise ValueError("Der Checkpoint wurde seit dem Vorabcheck verändert.")
    model_path, evaluation, env_config = runtime.validate_context(
        plan["manifest"]["artifact_context"], plan["model"],
    )
    # Checkpoint-Konstruktoren dürfen die späteren Auswahl-/Simulationsströme nicht verschieben.
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[gpu_index]):
            network = runtime.algorithm_class.load(checkpoint, device=device, seed=None)
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    if not isinstance(network.policy, runtime.policy_class):
        raise ValueError("Der Checkpoint enthält nicht die im Manifest angegebene Netzklasse.")
    network.policy.set_training_mode(False)
    network.policy.requires_grad_(False)
    # Exklusive Erstellung schützt auch gegen zwischenzeitlich entstandene Ergebnisordner.
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for mode in plan["modes"]:
        for seed in plan["test_seeds"]:
            print(f"Trace {mode}, Seed {seed}: Start, höchstens {plan['trace_decisions']} Entscheidungen.", flush=True)
            environment = runtime.environment_class(model_path, evaluation, include_debug_info=False, **env_config)
            try:
                if (network.observation_space != environment.observation_space
                        or network.action_space != environment.action_space):
                    raise ValueError("Beobachtungs- oder Aktionsraum passt nicht zum Checkpoint.")
                if network.network_schema != environment.encoder.network_schema:
                    raise ValueError("Die gespeicherte Feldzuordnung passt nicht zum aktuellen Encoder.")
                requested_policy_seed = plan.get("policy_seed")
                effective_policy_seed = seed if requested_policy_seed is None else requested_policy_seed
                suffix = "" if requested_policy_seed is None else f"_policy{requested_policy_seed}"
                trace_file = output / f"{mode}_seed{seed}{suffix}.jsonl"
                policy_options = {} if requested_policy_seed is None else {"policy_seed": requested_policy_seed}
                if mode == "hierarchical":
                    policy_options["hierarchical"] = True
                with trace_file.open("x", encoding="utf-8") as stream:
                    result = runtime.trace_prefix(network, environment, seed,
                                                  deterministic=mode != "sampling",
                                                  trace_decisions=plan["trace_decisions"], stream=stream,
                                                  **policy_options)
                result = {**result, "policy_seed": effective_policy_seed,
                          "policy_seed_mode": plan.get("policy_seed_mode", "simulation_seed"),
                          "trace_file": trace_file.name}
                results.append(result)
                print(f"Trace {mode}, Seed {seed}: Diagnosepräfix mit {result['decisions']} Entscheidungen; "
                      f"Warten={result['wait_selections']}, Nicht-Warten={result['non_wait_selections']}.", flush=True)
            finally:
                environment.close()
    checkpoint_after = sha256(checkpoint)
    if checkpoint_after != plan["checkpoint_sha256_before"]:
        raise RuntimeError("Der eingefrorene Checkpoint wurde während der Diagnose verändert.")
    report = {"status": "finished", "scope": "diagnostic_prefix_only",
              "algorithm": plan["manifest"]["algorithm"], "run_dir": str(directory),
              "checkpoint": str(checkpoint), "checkpoint_sha256_before": plan["checkpoint_sha256_before"],
              "checkpoint_sha256_after": checkpoint_after, "manifest_sha256": plan["manifest_sha256"],
              "factory_model": str(model_path), "factory_sha256": plan["factory_sha256"],
              "test_seeds": plan["test_seeds"], "modes": plan["modes"],
              "policy_seed": plan.get("policy_seed"),
              "policy_seed_mode": plan.get("policy_seed_mode", "simulation_seed"),
              "policy_seed_semantics": "Der Policy-Seed bestimmt den Zufallsstrom der stochastischen "
                                       "Netzauswahl, nicht den Simulationszufall; Argmax zieht keine Aktion zufällig.",
              "trace_decisions": plan["trace_decisions"], "results": results,
              "elapsed_seconds": perf_counter() - started_at}
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"Diagnosepräfixe abgeschlossen; keine vollständige Evaluation. Bericht: {output / 'summary.json'}", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args.run_dir, args.output_dir, model=args.model, seeds=args.seeds,
                          trace_decisions=args.trace_decisions, modes=args.modes, policy_seed=args.policy_seed)
        run_trace(plan)
    except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
