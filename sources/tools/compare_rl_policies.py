"""Reproduzierbarer MC-Vergleich; schreibt ausschließlich in einen neuen Ergebnisordner."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
from statistics import mean, stdev
import subprocess
import sys
from time import perf_counter


SOURCES_DIRECTORY = Path(__file__).resolve().parents[1]
if str(SOURCES_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCES_DIRECTORY))

from tools.evaluation_process import EvaluationCleanupError, run_evaluator

PROJECT_DIRECTORY = SOURCES_DIRECTORY.parent
EVALUATOR = Path(__file__).with_name("evaluate_rl_policy.py")
RL_POLICY = "RL (Tianshou REINFORCE)"
BASELINES = ("Random", "Heuristic (default)")


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON-Objekt erwartet: {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_group(values, name: str, *, allow_empty: bool = False) -> list[int]:
    if not isinstance(values, list) or (not values and not allow_empty):
        raise ValueError(f"{name}: eine Seed-Liste ist erforderlich.")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64
           for seed in values):
        raise ValueError(f"{name}: Seeds müssen ganze Zahlen von 0 bis 2**64-1 sein.")
    if len(set(values)) != len(values):
        raise ValueError(f"{name}: doppelte Seeds sind nicht erlaubt.")
    return values


def optimized_weights_source(path: Path) -> dict:
    """Benutzt die echte Gewichtsvalidierung, ohne ein Netz oder eine Simulation zu laden."""
    from dataclasses import asdict

    if str(SOURCES_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(SOURCES_DIRECTORY))
    from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights

    values = read_json(path)
    if "optimization_result" in values:
        values = values["optimization_result"]["best_weights"]
    elif "best_weights" in values:
        values = values["best_weights"]
    if not isinstance(values, dict) or not values:
        raise ValueError("Ein nichtleerer optimierter Gewichtssatz ist erforderlich.")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) for value in values.values()):
        raise ValueError("Optimierte Gewichte müssen endliche Zahlen sein.")
    weights = HeuristicWeights(**values)
    return {"file": str(path), "sha256": sha256(path), "weights": asdict(weights)}


def build_plan(run_dirs: list[Path], model: Path, seeds: list[int], output_dir: Path,
               *, phase: str = "pilot", optimized_weights: Path | None = None,
               wall_timeout_seconds: float | None = None) -> dict:
    """Vollständiger schreibfreier Vorabcheck, auch ohne Torch/CUDA importierbar."""
    seeds = seed_group(seeds, "Test")
    if phase not in ("pilot", "final"):
        raise ValueError("phase muss pilot oder final sein.")
    if wall_timeout_seconds is not None and (not math.isfinite(wall_timeout_seconds)
                                              or wall_timeout_seconds <= 0):
        raise ValueError("Das reale Prozesszeitlimit muss endlich und positiv sein.")
    model, output_dir = model.resolve(), output_dir.resolve()
    if not model.is_file():
        raise ValueError(f"Fabrikmodell fehlt: {model}")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("Der Ergebnisordner muss neu oder leer sein; kein Überschreiben/Resume.")
    protected = (PROJECT_DIRECTORY / "trained_models").resolve()
    if output_dir == protected or protected in output_dir.parents:
        raise ValueError("Ergebnisse dürfen nicht innerhalb von trained_models liegen.")
    if not run_dirs:
        raise ValueError("Mindestens ein Trainingsordner ist erforderlich.")
    directories = [directory.resolve() for directory in run_dirs]
    if len(set(directories)) != len(directories):
        raise ValueError("Doppelte Trainingsordner sind nicht erlaubt.")
    labels = [directory.name for directory in directories]
    if len(set(labels)) != len(labels):
        raise ValueError("Trainingsordner benötigen eindeutige Namen für die Policy-Labels.")
    model_hash = sha256(model)
    runs = []
    common_context = None
    schema_encoding = None
    for label, directory in zip(labels, directories):
        if output_dir == directory or directory in output_dir.parents:
            raise ValueError("Der Ergebnisordner darf nicht in einem Trainingsordner liegen.")
        manifest_path = directory / "manifest.json"
        manifest = read_json(manifest_path)
        if (manifest.get("algorithm") != "TianshouREINFORCE"
                or manifest.get("policy_class") not in ("MonteCarloPolicy", "ReinforcePolicy")):
            raise ValueError(f"{label}: nur aktuelle Monte-Carlo-Modelle sind zulässig.")
        name = manifest.get("checkpoint_file", "model.pt")
        if (not isinstance(name, str) or not name or "\x00" in name or ":" in name
                or PurePosixPath(name).name != name or PureWindowsPath(name).name != name
                or Path(name).suffix.lower() != ".pt"):
            raise ValueError(f"{label}: Checkpoint muss ein .pt-Dateiname im Trainingsordner sein.")
        checkpoint = directory / name
        if not checkpoint.is_file():
            raise ValueError(f"{label}: Checkpoint fehlt: {checkpoint}")
        context = manifest.get("artifact_context")
        required = {"schema_version", "model_file", "model_sha256", "global_weights",
                    "baseline_reference_values", "environment", "observation_schema"}
        if not isinstance(context, dict) or not required.issubset(context):
            raise ValueError(f"{label}: artifact_context ist unvollständig.")
        if isinstance(context["schema_version"], bool) or context["schema_version"] != 6:
            raise ValueError(f"{label}: aktuelles Beobachtungsschema 6 ist erforderlich.")
        if context["model_sha256"] != model_hash:
            raise ValueError(f"{label}: Fabrikmodell-SHA256 stimmt nicht überein.")
        for key in ("global_weights", "baseline_reference_values", "observation_schema", "environment"):
            if not isinstance(context[key], dict) or not context[key]:
                raise ValueError(f"{label}: ungültiger Kontextwert {key}.")
        for key in ("max_simulation_time", "response_timeout"):
            value = context["environment"].get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{label}: ungültiges Environment-Limit {key}.")
        # Der Fabrikpfad darf umgezogen sein; Inhalt und alle übrigen Einstellungen nicht.
        comparable = {key: value for key, value in context.items() if key != "model_file"}
        encoded_schema = json.dumps(context["observation_schema"], ensure_ascii=True)
        if common_context is None:
            common_context, schema_encoding = comparable, encoded_schema
        elif comparable != common_context or encoded_schema != schema_encoding:
            raise ValueError(f"{label}: artifact_context/Schema-Feldreihenfolge weicht ab.")
        baseline = manifest.get("baseline")
        if not isinstance(baseline, dict):
            raise ValueError(f"{label}: gespeicherte Baseline-Seeds fehlen.")
        groups = {
            "Training": seed_group(manifest.get("train_seeds"), f"{label}/Training"),
            "Baseline": seed_group(baseline.get("seeds"), f"{label}/Baseline"),
            "Validation": seed_group([] if manifest.get("validation_seeds") is None
                                     else manifest["validation_seeds"],
                                     f"{label}/Validation", allow_empty=True),
            "Test": seeds,
        }
        seen = set()
        for group_name, group in groups.items():
            if seen.intersection(group):
                raise ValueError(f"{label}: Seed-Gruppen überlappen bei {group_name}.")
            seen.update(group)
        training_seed = manifest.get("hyperparameters", {}).get("seed")
        if training_seed is None:
            training_seed = manifest.get("training_settings", {}).get("seed")
        runs.append({"label": label, "run_dir": str(directory), "train_seed": training_seed,
                     "train_seeds": groups["Training"], "baseline_seeds": groups["Baseline"],
                     "validation_seeds": groups["Validation"],
                     "manifest": {"file": str(manifest_path), "sha256": sha256(manifest_path)},
                     "checkpoint": {"file": str(checkpoint), "sha256": sha256(checkpoint)}})
    weights = optimized_weights_source(optimized_weights.resolve()) if optimized_weights else None
    return {"phase": phase, "test_seeds": list(seeds), "output_dir": str(output_dir),
            "model": {"file": str(model), "sha256": model_hash}, "runs": runs,
            "artifact_context": {**common_context, "model_file": str(model)},
            "optimized_weights_source": weights, "wall_timeout_seconds": wall_timeout_seconds}


def runtime_metadata() -> dict:
    versions = {}
    for package in ("SpineML", "numpy", "torch", "tianshou", "gymnasium", "salabim"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    revision = None
    dirty = None
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_DIRECTORY,
                                           text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_DIRECTORY,
                                            text=True, stderr=subprocess.DEVNULL, timeout=10).strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {"python_executable": sys.executable, "python": platform.python_version(),
            "platform": platform.platform(), "versions": versions, "git_head": revision,
            "git_dirty": dirty,
            "orchestrator_sha256": sha256(Path(__file__)), "evaluator_sha256": sha256(EVALUATOR),
            "process_runner_sha256": sha256(Path(__file__).with_name("evaluation_process.py")),
            "training_setup_sha256": sha256(SOURCES_DIRECTORY / "SpineML" / "Control" / "RLPolicy"
                                            / "Shared" / "TrainingSetup.py")}


def policy_summary(label: str, policy: str, source: dict, report: dict | None,
                   seeds: list[int], execution_ok: bool) -> dict:
    records = [item for item in (report or {}).get("runs", []) if item["policy"] == policy]
    completed = [item for item in records if item["terminated"] is True
                 and item["truncated"] is False and item.get("metrics", {}).get("unfinished_jobs") == 0]
    truncated = sum(item["truncated"] is True for item in records)
    all_complete = execution_ok and len(completed) == len(seeds) and len(records) == len(seeds)
    costs = [item["global_cost"] for item in completed]
    return {"label": label, "policy": policy, "source_run_label": source["label"],
            "train_seed": source["train_seed"] if policy == RL_POLICY else None,
            "train_seeds": source["train_seeds"] if policy == RL_POLICY else [],
            "expected_test_runs": len(seeds), "actual_test_runs": len(records),
            "completed_runs": len(completed), "truncated_runs": truncated,
            "missing_runs": len(seeds) - len(records), "completion_rate": len(completed) / len(seeds),
            "mean_global_cost": mean(costs) if all_complete else None,
            "std_global_cost": stdev(costs) if all_complete and len(costs) > 1 else None,
            "cost_statistics_valid": all_complete,
            "status": "completed" if all_complete else "incomplete"}


def checked_report(path: Path, seeds: list[int], policies: list[str]) -> dict:
    report = read_json(path)
    if report.get("test_seeds") != seeds:
        raise ValueError("Evaluatorbericht enthält andere Test-Seeds.")
    if report.get("deterministic") is False or (report.get("status") == "finished"
                                                and report.get("deterministic") is not True):
        raise ValueError("Evaluatorbericht bestätigt keine deterministische Policy-Auswahl.")
    records = report.get("runs")
    if not isinstance(records, list):
        raise ValueError("Evaluatorbericht enthält keine Liste von Läufen.")
    seen = set()
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("Ungültiger Einzellauf im Evaluatorbericht.")
        key = (item.get("policy"), item.get("seed"))
        if key[0] not in policies or key[1] not in seeds or key in seen:
            raise ValueError("Unerwartete/doppelte Policy-Seed-Kombination im Evaluatorbericht.")
        seen.add(key)
        if not isinstance(item.get("terminated"), bool) or not isinstance(item.get("truncated"), bool):
            raise ValueError("Einzellauf enthält keine eindeutigen Abschlusskennzeichen.")
        if item["terminated"] and item["truncated"]:
            raise ValueError("Einzellauf ist zugleich abgeschlossen und abgebrochen.")
        cost = item.get("global_cost")
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost):
            raise ValueError("Einzellauf enthält keine endlichen globalen Kosten.")
        metrics = item.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError("Fehlende oder ungültige Metriken im Einzellauf.")
        unfinished = metrics.get("unfinished_jobs")
        if isinstance(unfinished, bool) or not isinstance(unfinished, int) or unfinished < 0:
            raise ValueError("Einzellauf enthält keine gültige Anzahl unfertiger Jobs.")
        if item["terminated"] and unfinished:
            raise ValueError("Einzellauf meldet einen Abschluss mit unfertigen Jobs.")
    return report


def write_summary(output: Path, summary: dict) -> None:
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                   allow_nan=False) + "\n", encoding="utf-8")
    columns = ("label", "policy", "train_seed", "expected_test_runs", "actual_test_runs",
               "completed_runs", "truncated_runs", "missing_runs", "completion_rate",
               "mean_global_cost", "std_global_cost", "cost_statistics_valid", "status")
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary["policies"])
    lines = [f"# MC-Vergleich ({summary['phase']})", "", f"Status: {summary['status']}.", "",
             "Pilot: Laufzeit-/Plausibilitätsprüfung, kein finales Ranking." if summary["phase"] == "pilot"
             else "Finalphase: ausschließlich die explizit angegebene Testmenge; keine automatische Erweiterung.",
             "", f"Test-Seeds: {', '.join(map(str, summary['test_seeds']))}. Deterministische NN-Auswahl.", "",
             "| Policy | Training-Seed | vollständig / geplant | abgebrochen | Kostenmittel | Stichproben-Std. |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for item in summary["policies"]:
        cost = "—" if item["mean_global_cost"] is None else f"{item['mean_global_cost']:.6f}"
        std = "—" if item["std_global_cost"] is None else f"{item['std_global_cost']:.6f}"
        seed = "—" if item["train_seed"] is None else str(item["train_seed"])
        lines.append(f"| {item['label']} | {seed} | {item['completed_runs']} / {item['expected_test_runs']}"
                     f" | {item['truncated_runs']} | {cost} | {std} |")
    lines += ["", "Kostenmittel/Std. fehlen bei Abbruch, fehlenden Seeds oder fehlgeschlagener Ausführung.",
              "Abschlussquote = vollständig abgeschlossene / geplante Testläufe. Std. verwendet n−1."]
    if summary["errors"]:
        lines += ["", "Fehler: " + "; ".join(summary["errors"])]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_comparison(plan: dict) -> dict:
    output = Path(plan["output_dir"])
    # Auch beim direkten Funktionsaufruf keine vorhandenen Berichte überschreiben.
    if output.exists() and any(output.iterdir()):
        raise ValueError("Der Ergebnisordner ist nicht mehr leer.")
    output.mkdir(parents=True, exist_ok=True)
    summary = {"format_version": 1, **plan, "status": "in_progress",
               "started_at_utc": datetime.now(timezone.utc).isoformat(),
               "runtime": runtime_metadata(), "deterministic": True,
               "protocol": {"nn_selection": "highest-probability valid action; no NN exploration",
                            "baseline_selection": "existing seeded Random/default/optional optimized heuristic behavior",
                            "baselines": "once, in first evaluator invocation",
                            "test_set": "explicit CLI seeds only; no automatic expansion",
                            "cost_statistics": "only successful full-policy test sets; sample std (n-1)",
                            "limits": plan["artifact_context"]["environment"]},
               "executions": [], "policies": [], "errors": []}
    policies = [RL_POLICY, *BASELINES]
    if plan["optimized_weights_source"]:
        policies.append("Heuristic (optimized)")
    reports = {}

    def save():
        summary["policies"] = []
        for index, source in enumerate(plan["runs"]):
            execution = next((item for item in summary["executions"] if item["label"] == source["label"]), {})
            report = reports.get(source["label"])
            ok = execution.get("status") == "finished" and summary.get("inputs_unchanged", True)
            summary["policies"].append(policy_summary(source["label"], RL_POLICY, source, report,
                                                       plan["test_seeds"], ok))
            if index == 0:
                for policy in policies[1:]:
                    summary["policies"].append(policy_summary(policy, policy, source, report,
                                                               plan["test_seeds"], ok))
        write_summary(output, summary)

    save()
    started = perf_counter()
    for index, source in enumerate(plan["runs"]):
        directory = output / source["label"]
        directory.mkdir()
        report_path = directory / "evaluation.json"
        command = [sys.executable, str(EVALUATOR), "--run-dir", source["run_dir"],
                   "--model", plan["model"]["file"], "--seeds", *map(str, plan["test_seeds"]),
                   "--output", str(report_path)]
        if index:
            command.append("--skip-comparisons")
        elif plan["optimized_weights_source"]:
            command.extend(["--optimized-weights", plan["optimized_weights_source"]["file"]])
        execution = {"label": source["label"], "command": command, "status": "in_progress",
                     "evaluation_file": str(report_path), "stdout_file": str(directory / "stdout.log"),
                     "stderr_file": str(directory / "stderr.log"), "returncode": None, "errors": []}
        summary["executions"].append(execution)
        save()
        print(f"Starte {source['label']}: {len(plan['test_seeds'])} Test-Seeds"
              + (" mit Baseline-Vergleichen." if index == 0 else " ohne erneute Baselines."), flush=True)
        process_started = perf_counter()
        interrupted = False
        cleanup_uncertain = False
        try:
            with (directory / "stdout.log").open("w", encoding="utf-8") as stdout, \
                    (directory / "stderr.log").open("w", encoding="utf-8") as stderr:
                result = run_evaluator(command, cwd=PROJECT_DIRECTORY, stdout=stdout, stderr=stderr,
                                       timeout=plan["wall_timeout_seconds"])
            execution["returncode"] = result.returncode
            if result.returncode:
                execution["errors"].append(f"Evaluator-Endecode {result.returncode}")
        except EvaluationCleanupError as error:
            cleanup_uncertain = True
            execution["cleanup_uncertain"] = True
            execution["errors"].append(str(error))
        except subprocess.TimeoutExpired:
            execution["errors"].append("Reales Prozesszeitlimit erreicht (keine Änderung des Simulationslimits).")
        except KeyboardInterrupt:
            interrupted = True
            execution["errors"].append("Vom Benutzer unterbrochen.")
        except OSError as error:
            execution["errors"].append(str(error))
        execution["elapsed_seconds"] = perf_counter() - process_started
        try:
            report = checked_report(report_path, plan["test_seeds"], policies if index == 0 else [RL_POLICY])
            reports[source["label"]] = report
            if report.get("status") != "finished":
                execution["errors"].append("Evaluatorbericht ist unvollständig.")
            elif any(sum(item["policy"] == policy for item in report["runs"]) != len(plan["test_seeds"])
                     for policy in (policies if index == 0 else [RL_POLICY])):
                execution["errors"].append("Evaluatorbericht enthält nicht alle geplanten Läufe.")
            execution["evaluation_sha256"] = sha256(report_path)
        except (OSError, ValueError, TypeError) as error:
            execution["errors"].append(f"Evaluatorbericht nicht verwendbar: {error}")
        execution["status"] = "failed" if execution["errors"] else "finished"
        summary["errors"].extend(f"{source['label']}: {error}" for error in execution["errors"])
        save()
        print(f"{source['label']}: {execution['status']} nach {execution['elapsed_seconds']:.1f} s; "
              f"Bericht: {report_path}", flush=True)
        if interrupted or cleanup_uncertain:
            break
    artifacts = [plan["model"]]
    for source in plan["runs"]:
        artifacts.extend((source["manifest"], source["checkpoint"]))
    if plan["optimized_weights_source"]:
        artifacts.append(plan["optimized_weights_source"])
    summary["inputs_unchanged"] = True
    for artifact in artifacts:
        try:
            unchanged = sha256(Path(artifact["file"])) == artifact["sha256"]
        except OSError:
            unchanged = False
        if not unchanged:
            summary["inputs_unchanged"] = False
            summary["errors"].append(f"Eingabedatei wurde während des Vergleichs verändert: {artifact['file']}")
    summary["elapsed_seconds"] = perf_counter() - started
    summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    save()
    summary["status"] = ("failed" if summary["errors"] else
                         "incomplete" if any(not item["cost_statistics_valid"] for item in summary["policies"])
                         else "finished")
    write_summary(output, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Neuer oder leerer Ordner außerhalb trained_models.")
    parser.add_argument("--phase", choices=("pilot", "final"), default="pilot")
    parser.add_argument("--optimized-weights", type=Path)
    parser.add_argument("--wall-timeout-seconds", type=float,
                        help="Optionales reales Zeitlimit pro Evaluatorprozess; Simulationslimits bleiben unverändert.")
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args.run_dirs, args.model, args.seeds, args.output_dir, phase=args.phase,
                          optimized_weights=args.optimized_weights, wall_timeout_seconds=args.wall_timeout_seconds)
    except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
        parser.error(str(error))
    summary = run_comparison(plan)
    print(f"Status: {summary['status']}; Berichte: {Path(plan['output_dir']) / 'summary.md'}", flush=True)
    return 0 if summary["status"] == "finished" else 1


if __name__ == "__main__":
    raise SystemExit(main())
