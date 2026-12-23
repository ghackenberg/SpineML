"""Trainiert Monte Carlo mit der Salabim-Fabrikumgebung."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
from time import perf_counter

SOURCES_DIRECTORY = Path(__file__).resolve().parents[3]
if sys.path[:1] != [str(SOURCES_DIRECTORY)]:
    sys.path.insert(0, str(SOURCES_DIRECTORY))

from apps._internal.training.training_checkpoints import has_run_data, read_resume_manifest, training_run_lock, training_settings


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Der Wert muss mindestens 1 sein.")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Der Wert darf nicht negativ sein.")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Der Wert muss endlich und positiv sein.")
    return number


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("Der Wert muss endlich und nichtnegativ sein.")
    return number


def discount_factor(value: str) -> float:
    number = positive_float(value)
    if number > 1:
        raise argparse.ArgumentTypeError("gamma muss größer als 0 und höchstens 1 sein.")
    return number


def safety_factor(value: str) -> float:
    number = positive_float(value)
    if number <= 1:
        raise argparse.ArgumentTypeError("Der Sicherheitsfaktor muss größer als 1 sein.")
    return number


def parse_arguments():
    # Zuerst nur das Verfahren lesen, damit seine Parameter eine eigene Hilfe bekommen.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument(
        "--algorithm", choices=("monte-carlo",), default=None,
        help="Lernverfahren auswählen. Standard: monte-carlo.",
    )
    selector.add_argument(
        "--resume", type=Path,
        help="Eigenen Trainingsordner ab letzter sicherer Sammlung fortsetzen; Einstellungen bleiben unverändert.",
    )
    selection, _ = selector.parse_known_args()
    resume_manifest = None
    if selection.resume is not None:
        try:
            resume_manifest = read_resume_manifest(selection.resume)
        except ValueError as error:
            selector.error(str(error))
        stored_algorithm = resume_manifest["training_settings"]["algorithm"]
        if selection.algorithm is not None and selection.algorithm != stored_algorithm:
            selector.error("--algorithm muss zum fortzusetzenden Training passen.")
        selection.algorithm = stored_algorithm
    selection.algorithm = selection.algorithm or "monte-carlo"
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, parents=[selector],
    )
    parser.set_defaults(algorithm=selection.algorithm)

    # #################### GEMEINSAME PARAMETER ####################
    common = parser.add_argument_group("Gemeinsame Parameter")
    default_output = Path("rl_runs/reinforce")
    common.add_argument(
        "--model", type=Path,
        help="Datei mit der Fabrikkonfiguration (Layout und Szenario), nicht das trainierte Netz. "
             "Standard: Beispiel aus der Optimierungsanwendung.",
    )
    common.add_argument(
        "--output", type=Path, default=default_output,
        help="Neuer oder leerer Ordner für das trainierte Netz, seine Einstellungen und den Abschlussbericht. "
             f"Standard: {default_output.as_posix()}.",
    )
    common.add_argument(
        "--episodes", type=positive_int, default=100,
        help=(
              "Gesamtzahl realer Simulationsepisoden; eine Episode ist ein Simulationslauf. "
              "Sicherheitsabbrüche zählen mit, Baseline-Läufe nicht. Standard: 100."),
    )
    available_workers = os.cpu_count() or 1
    common.add_argument(
        "--workers", type=positive_int, default=min(available_workers, 4),
        help="Maximale Anzahl paralleler CPU-Prozesse; jeder enthält eine SpineRLEnv mit Wrappern, "
             "die nacheinander Simulationsepisoden ausführt. Standard: kleinere Zahl aus CPU-Anzahl und 4.",
    )
    common.add_argument(
        "--train-seeds", type=nonnegative_int, nargs="+", default=list(range(1, 11)),
        help=(
              "Simulations-Zufallsstartwerte (Seeds) für alle Worker und ihre Trainingsepisoden, z. B. "
              "--train-seeds 1 2 3. Die Liste wird zyklisch verwendet; Worker starten versetzt. Standard: 1 bis 10."),
    )
    common.add_argument(
        "--baseline-seeds", type=nonnegative_int, nargs="+",
        help="Simulations-Zufallsstartwerte für die Standardheuristik-Läufe vor dem Training. "
             "Daraus entstehen Zeitreferenzen und die automatische Zeitgrenze. "
             "Getrennt von Trainings- und Test-Seeds; automatisch mindestens zwei Seeds. Standard: 31 bis 40.",
    )
    common.add_argument(
        "--evaluation-seeds", type=nonnegative_int, nargs="+",
        help=(
              "Reservierte Simulations-Seeds für spätere Tests, hier nur gespeichert; getrennt von Trainings- und Baseline-Seeds. "
              "Standard: TEST_SEEDS aus der Optimierungsanwendung."),
    )


    common.add_argument(
        "--seed", type=nonnegative_int, default=0,
        help="Zufallsstartwert für Netzinitialisierung, Aktionsauswahl und Mischen beziehungsweise Ziehen "
             "von Lerndaten; nicht der Zufallsstartwert der Simulation. Standard: 0.",
    )
    common.add_argument(
        "--checkpoint-every", type=positive_int, default=1,
        help="Nach so vielen vollständig gelernten Sammlungen "
             "den Trainingszustand sichern. Keine feste Zeitspanne. Standard: 1.",
    )

    common.add_argument(
        "--max-simulation-time", type=positive_float, default=None,
        help="Zeitgrenze pro Episode in simulierten Stunden, nicht in realen Sekunden. Sind am Limit noch "
             "Jobs unfertig, endet die Episode mit Belohnung -1. Standard: automatisch aus dem längsten "
             "vollständigen Standardheuristik-Lauf mal --limit-safety-factor. Ein positiver Wert überschreibt die Automatik.",
    )
    common.add_argument(
        "--limit-safety-factor", type=safety_factor, default=None,
        help="Faktor größer als 1 für die automatisch kalibrierte Zeitgrenze. Standard: 2.0 "
             "(100 Prozent Reserve). Empirische Reserve, keine Garantie für andere Seeds oder Policies; "
             "nicht mit einer manuellen --max-simulation-time kombinieren.",
    )
    common.add_argument(
        "--voluntary-wait-penalty", type=nonnegative_float, default=0.0,
        help="Grundbetrag des Reward-Abzugs, wenn das Netz Warten wählt und zugleich mindestens eine Nicht-Warten-Aktion gültig ist. "
             "Erzwungenes Warten bleibt ohne Abzug; globale Kosten und Endbelohnung bleiben unverändert. "
             "Standard: 0.0 (deaktiviert); nicht mit --baseline-mode past-episode-mean kombinieren.",
    )
    common.add_argument(
        "--voluntary-wait-penalty-mode", choices=("constant", "progressive", "logarithmic"), default="constant",
        help="logarithmic: Grundbetrag mal min(cap, log2(1 + produktive Aktionen)). constant: jede freiwillige Wartewahl kostet den Grundbetrag. progressive: wiederholtes freiwilliges Warten "
             "desselben Objekts kostet 1x, 2x, ... bis zur Obergrenze; Nicht-Warten und Episodenstart setzen die Serie zurück. "
             "Standard: constant; nur bei positivem --voluntary-wait-penalty wirksam.",
    )
    common.add_argument(
        "--voluntary-wait-penalty-cap", type=positive_int, default=10,
        help="Höchster Multiplikator der progressiven Warte-Strafe pro Objekt, nicht die Anzahl erlaubter Warteaktionen. "
             "Standard: 10, also höchstens 10 mal --voluntary-wait-penalty je freiwilliger Wartewahl.",
    )


    common.add_argument(
        "--device", choices=("cuda",), default="cuda",
        help="Rechengerät für die neuronalen Netze: ausschließlich die NVIDIA-GPU über CUDA. "
             "Die Salabim-Simulationen bleiben auf der CPU; kein CPU-Ersatz für das Netz. Standard: cuda.",
    )


    # #################### MONTE CARLO ####################
    monte_carlo = parser.add_argument_group("Monte-Carlo-Parameter")
    monte_carlo.add_argument(
        "--episodes-per-update", type=positive_int,
        help="Anzahl neuer abgeschlossener Episoden vor jeder Lernphase; die letzte Gruppe darf kleiner sein. "
             "Begrenzt auch die Worker-Anzahl. Standard: kleinere Zahl aus --workers und --episodes.",
    )

    monte_carlo.add_argument(
        "--batch-size", type=positive_int, default=64,
        help="Gewünschte Anzahl Entscheidungseinträge pro Minibatch für einen Adam-Schritt. "
             "Ein letzter Rest kann den vorherigen Minibatch vergrößern. Standard: 64.",
    )


    monte_carlo.add_argument(
        "--learning-rate", type=positive_float, default=0.0001,
        help="Positive Lernrate für Adam; skaliert die Anpassungen der Actor-Netzgewichte. Standard: 0.0001.",
    )
    monte_carlo.add_argument(
        "--gamma", type=discount_factor, default=1.0,
        help="Monte-Carlo-Return: 1 gewichtet die Endbelohnung für alle früheren Entscheidungen gleich; "
             "ein Wert zwischen 0 und 1 diskontiert sie pro Entscheidungsschritt. "
             "Standard: 1.0; kleinere Werte kennzeichnen einen gesonderten Trainingsversuch.",
    )
    monte_carlo.add_argument(
        "--baseline-mode", choices=("none", "past-episode-mean", "past-total-return"), default="none",
        help="past-total-return mittelt alle bisher abgeschlossenen Episodenreturns inklusive Zwischenrewards. past-episode-mean verwendet nur den Mittelwert "
             "der vor der aktuellen Sammlung abgeschlossenen Trainingsepisoden und benötigt --gamma 1. Standard: none. "
             "Unabhängig von den Standardheuristik-Läufen für die Zeitreferenzen.",
    )
    monte_carlo.add_argument("--stop-after", type=positive_int,
        help="Nach dieser Gesamtzahl gelernter Episoden an einer Sammlungsgrenze pausieren.")
    monte_carlo.add_argument("--training-wait-weight", type=nonnegative_float,
        help="Endreward 1/(1+Trainingskosten) mit diesem Gewicht für die freiwillige Wartequote.")
    monte_carlo.add_argument("--mask-wait", action="store_true",
        help="Warten bei gültigen produktiven Alternativen in Training und Anwendung ausschließen.")
    monte_carlo.add_argument("--two-head", action="store_true",
        help="Separate Entscheidung für Warten und bedingte Aktionsauswahl trainieren.")
    monte_carlo.add_argument("--development-every", type=positive_int,
        help="Episoden- und Sammlungshistorie sowie feste Entwicklungsprüfungen im Abstand N Episoden (Seeds 41/42).")
    if resume_manifest is not None:
        parser.set_defaults(**resume_manifest["training_settings"])
        parser.set_defaults(
            output=selection.resume.resolve(),
            model=Path(resume_manifest["artifact_context"]["model_file"]),
        )

    # Liest alle Argumente ein und speichert ihre Werte in args.
    args = parser.parse_args()
    if args.mask_wait and (args.two_head or args.voluntary_wait_penalty or args.training_wait_weight):
        parser.error("--mask-wait benötigt einen einfachen Actor ohne freiwillige Wartekosten.")
    logarithmic = args.voluntary_wait_penalty_mode == "logarithmic"
    if logarithmic and args.training_wait_weight != 0:
        parser.error("logarithmic benötigt --training-wait-weight 0.")
    if args.training_wait_weight is not None and ((args.voluntary_wait_penalty and not logarithmic) or args.gamma != 1):
        parser.error("Kostenreward benötigt Gamma 1 und keine separate Warte-Strafe.")
    if args.baseline_mode != "none" and args.gamma != 1.0:
        parser.error("--baseline-mode past-episode-mean benötigt --gamma 1.")
    if args.baseline_mode == "past-episode-mean" and args.voluntary_wait_penalty != 0.0:
        parser.error("--baseline-mode past-episode-mean unterstützt keine Zwischenrewards; --voluntary-wait-penalty muss 0 sein.")
    if resume_manifest is not None:
        expected = dict(resume_manifest["training_settings"])
        # Alte undiskontierte Läufe haben gamma noch nicht ausdrücklich gespeichert.
        expected.setdefault("gamma", 1.0)
        # Fehlende Return-Baseline bezeichnet alte Läufe ohne Varianzreduktion.
        expected.setdefault("baseline_mode", "none")
        # Vor Einführung des optionalen Zwischenrewards war der Abzug immer null.
        expected.setdefault("voluntary_wait_penalty", 0.0)
        expected.setdefault("voluntary_wait_penalty_mode", "constant")
        expected.setdefault("voluntary_wait_penalty_cap", 10)
        if training_settings(args) != expected:
            parser.error("Beim Fortsetzen bleiben Episodenziel, Seeds und Trainingsparameter unverändert; bitte nur --resume verwenden.")
        if args.output.resolve() != args.resume.resolve():
            parser.error("--output muss beim Fortsetzen der vorhandene Trainingsordner sein.")
        if args.model.resolve() != Path(resume_manifest["artifact_context"]["model_file"]).resolve():
            parser.error("Beim Fortsetzen wird dieselbe Fabrikdatei wie im ursprünglichen Lauf verwendet.")
        stored_factor = resume_manifest.get("baseline", {}).get("limit_calibration", {}).get("safety_factor")
        if args.limit_safety_factor is not None and args.limit_safety_factor != stored_factor:
            parser.error("Beim Fortsetzen bleibt der gespeicherte Kalibrierungsfaktor unverändert; bitte nur --resume verwenden.")
        args.limit_safety_factor = stored_factor
    elif args.max_simulation_time is not None and args.limit_safety_factor is not None:
        parser.error("--limit-safety-factor wird nur ohne manuelle --max-simulation-time verwendet.")
    elif args.max_simulation_time is None and args.limit_safety_factor is None:
        args.limit_safety_factor = 2.0
    # Bricht ab, wenn Monte Carlo gewählt wurde, aber Python älter als Version 3.11 ist.
    if args.algorithm == "monte-carlo" and sys.version_info < (3, 11):
        parser.error("Tianshou 2 benötigt Python ab 3.11. Bitte die .venv-reinforce mit Python 3.12 verwenden.")
    # Setzt nur bei Monte Carlo einen Standardwert, falls --episodes-per-update nicht angegeben wurde.
    if args.algorithm == "monte-carlo" and args.episodes_per_update is None:
        # Wählt die kleinere Zahl aus angeforderten Workern und gesamtem Episodenbudget.
        args.episodes_per_update = min(args.workers, args.episodes)
    # set() entfernt doppelte Werte; unterschiedliche Anzahlen bedeuten daher doppelte Trainings-Seeds.
    if len(set(args.train_seeds)) != len(args.train_seeds):
        parser.error("--train-seeds darf keine doppelten Seeds enthalten.")
    # Bricht ab, wenn der Seed plus größtem Worker-Versatz (workers - 1) den Wert 2**32 erreicht oder überschreitet.
    if args.seed + args.workers - 1 >= 2**32:
        parser.error("Der Trainings-Seed einschließlich Worker-Offsets muss kleiner als 2**32 sein.")
    # Wandelt den Ausgabeordner in einen absoluten Pfad um; erstellt noch keinen Ordner.
    args.output = args.output.resolve()
    # exists(): Ziel vorhanden; not is_dir(): Das Ziel ist kein Ordner.
    # any(iterdir()): Der Ordner enthält mindestens einen Eintrag. Solche Ziele werden nicht überschrieben.
    if args.resume is None and args.output.exists() and (not args.output.is_dir() or has_run_data(args.output)):
        parser.error("Der Ausgabeordner muss neu oder leer sein; vorhandene Modelle werden nicht überschrieben.")
    # Gibt den Parser und die eingelesenen, geprüften Einstellungen zurück.
    return parser, args


def _configure_seed_groups(parser, args, configuration):
    """Ergänzt Seed-Standards und hält Lern-, Prüf- und Testdaten getrennt."""
    if args.baseline_seeds is None:
        if args.resume is None:
            args.baseline_seeds = list(range(31, 41))
        else:
            args.baseline_seeds = list(configuration["baseline_seeds"])
    if args.evaluation_seeds is None:
        args.evaluation_seeds = list(configuration["test_seeds"])

    if getattr(args, "stop_after", None) is not None:
        if (args.stop_after >= args.episodes or args.stop_after % args.episodes_per_update
                or args.checkpoint_every != 1):
            parser.error("--stop-after requires an earlier collection boundary and checkpoint-every 1")
    if args.development_every:
        if args.checkpoint_every != 1 or args.development_every % args.episodes_per_update:
            parser.error("Entwicklungsintervall muss auf Sammlungsgrenze liegen und checkpoint-every 1 verwenden.")
        if {41, 42}.intersection(args.train_seeds + args.baseline_seeds + args.evaluation_seeds):
            parser.error("Entwicklungsseeds 41 und 42 müssen reserviert bleiben.")
    groups = [args.train_seeds, args.baseline_seeds, args.evaluation_seeds]

    for seeds in groups:
        if not seeds or len(set(seeds)) != len(seeds):
            parser.error("Simulations-Seeds müssen nichtleere Listen ohne Duplikate sein.")
        for seed in seeds:
            if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
                parser.error("Simulations-Seeds müssen ganze Zahlen zwischen 0 und 2**64-1 sein.")
    if set(args.evaluation_seeds) & (set(args.train_seeds) | set(args.baseline_seeds)):
        parser.error("Test-Seeds müssen von Trainings- und Baseline-Seeds getrennt sein.")
    if args.resume is None:
        if set(args.train_seeds) & set(args.baseline_seeds):
            parser.error("Baseline-Seeds müssen von Trainings-Seeds getrennt sein.")
        if args.max_simulation_time is None and len(args.baseline_seeds) < 2:
            parser.error("Die automatische Zeitgrenze benötigt mindestens zwei unterschiedliche Baseline-Seeds.")


def main() -> None:


    # parser enthält die Eingaberegeln
    # args enthält die eingelesenen Werte, z. B. args.algorithm="monte-carlo" und args.episodes=100.
    parser, args = parse_arguments()

    try:
        with training_run_lock(args.output):
            if args.resume is None and has_run_data(args.output):
                parser.error("Der Ausgabeordner enthält bereits Trainingsdaten.")
            _run_training(parser, args)
    except ValueError as error:
        parser.error(str(error))


def _run_training(parser, args):


    try:
        import torch


        import tianshou
        from apps._internal.training.monte_carlo_training import train_monte_carlo as train
        trainer_name = f"Tianshou {tianshou.__version__}: REINFORCE"
        from SpineML.Control.RLPolicy.Shared.TrainingSetup import (
            build_training_context, calibrate_references, load_app_configuration, validate_training_context,
        )


        from SpineML.Control.RLPolicy.Shared.RLObservationEncoder import CAPACITY_NAMES


    except ImportError as error:
        extra = "rl-training"
        parser.error(f'Trainingspakete fehlen: python -m pip install -e ".[{extra}]"\n{error}')


    if not torch.cuda.is_available():
        parser.error("Das Training benötigt eine CUDA-GPU und eine passende CUDA-PyTorch-Installation. Kein CPU-Fallback.")


    try:
        # Testet CUDA, indem ein Tensor mit dem Wert 1.0 direkt im GPU-Speicher erstellt wird.
        probe = torch.ones(1, device="cuda")
        # Wartet auf den Abschluss der GPU-Arbeit, damit mögliche CUDA-Fehler hier sichtbar werden.
        torch.cuda.synchronize()
        # Entfernt die Referenz auf den Testtensor; PyTorch kann seinen Speicher wiederverwenden.
        del probe


    except RuntimeError as error:
        parser.error(f"Die CUDA-GPU ist für Berechnungen nicht verfügbar. Das Training wurde nicht gestartet.\n{error}")


    # Begrenzt einzelne PyTorch-CPU-Berechnungen auf einen Thread, um CPU-Konkurrenz mit den Simulations-Workern zu verringern.
    torch.set_num_threads(1)
    configuration = {}
    if args.resume is None:
        configuration = load_app_configuration()


    # train_seeds: Simulations-Zufallsstartwerte für die Episoden, aus denen das Netz lernt.
    # baseline_seeds: Simulations-Zufallsstartwerte für Standardheuristik-Läufe vor dem Training zur Berechnung der Zeitreferenzen.
    # evaluation_seeds: reservierte Salabim-Testläufe ohne Lernen.
    # seed: Zufallsstartwert für Netz-Anfangsgewichte, zufällige Aktionsauswahl und Mischen/Ziehen der Lerndaten.
    _configure_seed_groups(parser, args, configuration)

    # Speichert den Startwert für die spätere Laufzeitmessung im Abschlussbericht (Referenzläufe und Training).
    started_at = perf_counter()
    model_file = args.model or configuration["model_file"]
    print(trainer_name, flush=True)
    if args.resume is not None:
        manifest = read_resume_manifest(args.resume)
        context = manifest["artifact_context"]
        # Beim Neustart dieselbe Fabrik, Bewertung und Zeitreferenzen verwenden.
        validate_training_context(context, model_file=args.model)
        baseline_report = manifest["baseline"]
        print("Vorhandenen Trainingsstand fortsetzen; keine neuen Baseline-Läufe.", flush=True)
        train(args, context, baseline_report, started_at)
        return

    print("Referenzen aus vollständigen Standardheuristik-Läufen berechnen ...", flush=True)


    # Berechnet aus den Standardheuristik-Läufen die vier Zeitreferenzen als Mittelwerte:
    # Produktionsdauer, Gesamtverspätung, Transportzeit und Werkzeugwechselzeit.
    calibration_factor = None
    if args.max_simulation_time is None:
        calibration_factor = args.limit_safety_factor
    def baseline_progress(seed):
        print(f"  Baseline-Seed {seed}", flush=True)

    evaluation, baseline_report = calibrate_references(
        model_file, args.baseline_seeds,
        progress=baseline_progress,
        limit_safety_factor=calibration_factor,
    )
    requested_limit = args.max_simulation_time
    limit_mode = "manual"
    limit_description = "manuell vorgegeben"
    if requested_limit is None:
        args.max_simulation_time = baseline_report["limit_calibration"]["max_simulation_time"]
        limit_mode = "automatic"
        limit_description = "automatisch kalibriert; empirische Reserve, keine Garantie"
    baseline_report["simulation_time_limit"] = {
        "mode": limit_mode,
        "max_simulation_time": args.max_simulation_time,
        "requested_max_simulation_time": requested_limit,
    }
    print(f"Simulierte Zeitgrenze: {args.max_simulation_time:g} Stunden "
          f"({limit_description}).",
          flush=True)


    env_config = {
        "cost_version": "production_v3",
        "max_simulation_time": args.max_simulation_time,
        "response_timeout": 120.0,
        "voluntary_wait_penalty": args.voluntary_wait_penalty,
        "voluntary_wait_penalty_mode": args.voluntary_wait_penalty_mode,
        "voluntary_wait_penalty_cap": args.voluntary_wait_penalty_cap,
    }


    if getattr(args, "training_wait_weight", None) is not None:
        env_config["training_wait_weight"] = args.training_wait_weight
    context = build_training_context(model_file, evaluation, env_config)


    capacities = {}
    for name in CAPACITY_NAMES:
        capacities[name] = context["environment"][name]
    print("Schemaorientierte Netzeingabe: context, entities und candidates.", flush=True)
    print(f"Automatische Tabellenkapazitäten: {capacities}", flush=True)

    # Erstellt den Ausgabeordner, in dem später das trainierte Netz und die Berichte gespeichert werden.
    args.output.mkdir(parents=True, exist_ok=True)


    # Startet den ausgewählten Trainingsablauf (Monte Carlo): Modell erstellen, Episoden sammeln und lernen.
    train(args, context, baseline_report, started_at)


if __name__ == "__main__":
    main()
