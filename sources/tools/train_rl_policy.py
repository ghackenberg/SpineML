"""Trainiert Monte Carlo oder Dreamer mit der Salabim-Fabrikumgebung."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
from time import perf_counter

SOURCES_DIRECTORY = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(SOURCES_DIRECTORY)]:
    sys.path.insert(0, str(SOURCES_DIRECTORY))

from tools.training_checkpoints import has_run_data, read_resume_manifest, training_run_lock, training_settings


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


def parse_arguments():
    # Zuerst nur das Verfahren lesen, damit seine Parameter eine eigene Hilfe bekommen.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument(
        "--algorithm", choices=("monte-carlo", "dreamer"), default=None,
        help="Lernverfahren auswählen. Standard: monte-carlo.",
    )
    selector.add_argument(
        "--resume", type=Path,
        help="Eigenen Trainingsordner ab letzter sicherer Sammlung/Runde fortsetzen; Einstellungen bleiben unverändert.",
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
    default_output = Path("rl_runs/reinforce" if selection.algorithm == "monte-carlo" else "rl_runs/dreamer")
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
        help=("Gesamtzahl echter Lern-Episoden über alle Runden. Prüfepisoden und der anfängliche/abschließende "
              "Salabim-Test kommen zusätzlich hinzu; Sicherheitsabbrüche zählen mit. Standard: 100."
              if selection.algorithm == "dreamer" else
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
        help=("Simulations-Seeds für die Lern-Episoden; über alle Runden zyklisch verwendet, "
              "unabhängig davon, welcher Worker eine Episode ausführt. Standard: 1 bis 10."
              if selection.algorithm == "dreamer" else
              "Simulations-Zufallsstartwerte (Seeds) für alle Worker und ihre Trainingsepisoden, z. B. "
              "--train-seeds 1 2 3. Die Liste wird zyklisch verwendet; Worker starten versetzt. Standard: 1 bis 10."),
    )
    common.add_argument(
        "--baseline-seeds", type=nonnegative_int, nargs="+",
        help="Simulations-Zufallsstartwerte für die Standardheuristik-Läufe vor dem Training. "
             "Daraus entstehen die vier Zeitreferenzen. Standard: SEEDS aus der Optimierungsanwendung.",
    )
    common.add_argument(
        "--evaluation-seeds", type=nonnegative_int, nargs="+",
        help=("Mindestens zwei reservierte Test-Seeds: gleicher Salabim-Vergleich des anfänglichen und fertigen Actors, "
              "ohne Lernen auf diesen Daten. Standard: TEST_SEEDS aus der Optimierungsanwendung."
              if selection.algorithm == "dreamer" else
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
        help="Nach so vielen vollständig gelernten Sammlungen (Monte Carlo) bzw. Runden (Dreamer) "
             "den Trainingszustand sichern. Keine feste Zeitspanne. Standard: 1.",
    )

    common.add_argument(
        "--max-simulation-time", type=positive_float, default=10_000.0,
        help="Zeitgrenze pro Episode in simulierten Stunden, nicht in realen Sekunden. Sind am Limit noch "
             "Jobs unfertig, endet die Episode mit Belohnung -1. Standard: 10000 simulierte Stunden.",
    )
    
    
    common.add_argument(
        "--device", choices=("cuda",), default="cuda",
        help="Rechengerät für die neuronalen Netze: ausschließlich die NVIDIA-GPU über CUDA. "
             "Die Salabim-Simulationen bleiben auf der CPU; kein CPU-Ersatz für das Netz. Standard: cuda.",
    )




    # #################### MONTE CARLO ####################
    if selection.algorithm == "monte-carlo":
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

    # #################### DREAMER ####################
    else:
        
        
        dreamer = parser.add_argument_group(
            "Dreamer-Parameter",
            "Neue echte Erfahrungen sammeln, Weltmodell und Actor/Critic weitertrainieren, dann erneut sammeln.",
        )
        dreamer.add_argument(
            "--episodes-per-round", type=positive_int,
            help="Maximale neue Lern-Episoden pro Sammel-/Lernrunde; muss kleiner als --episodes sein. "
                 "Standard: kleinere Zahl aus --workers und der halben Gesamtzahl (mindestens 1).",
        )
        dreamer.add_argument(
            "--validation-seeds", type=nonnegative_int, nargs="+",
            help="Mindestens zwei getrennte Simulations-Seeds für feste Weltmodell-Prüfepisoden, nie Lerndaten. "
                 "Standard: drei freie Seeds, verschieden von Trainings-, Baseline- und Test-Seeds.",
        )
        dreamer.add_argument(
            "--sequence-length", type=positive_int, default=32,
            help="Maximale Anzahl aufeinanderfolgender Entscheidungen pro Abschnitt; jeder Abschnitt stammt aus genau einer Episode. "
                 "Am Episodenende kann der Abschnitt kürzer sein. Standard: 32.",
        )
        dreamer.add_argument(
            "--batch-size", type=positive_int, default=1,
            help="Anzahl solcher Abschnitte, die gemeinsam für einen Adam-Schritt (ein Netzupdate) verwendet werden. "
                 "Die Abschnitte können aus unterschiedlichen Episoden stammen; ihre Länge bestimmt --sequence-length. Standard: 1.",
        )
        dreamer.add_argument(
            "--learning-rate", type=positive_float, default=0.0003,
            help="Positive Lernrate für Adam; skaliert die Anpassungen von Weltmodell, Actor und Critic. Standard: 0.0003.",
        )
        dreamer.add_argument(
            "--imagination-horizon", type=positive_int, default=15,
            help="Training von Actor und Critic: Anzahl vorgestellter Schritte pro Startzustand. "
                 "Standard: 15. Der Actor wählt Aktionen; das Weltmodell sagt Folgezustände und Zeitkennzahlen voraus. "
                 "Die feste RLReward berechnet die Belohnung, ohne Salabim. Das Horizontende ist kein Episodenende.",
        )
        dreamer.add_argument(
            "--world-model-updates", type=positive_int, default=10,
            help="Gewichtsupdates des Weltmodells pro Runde mit bisherigen und neuen echten Lern-Episoden. "
                 "Pro Update wird ein Fensterbatch gezogen. Standard: 10 Updates pro Runde.",
        )
        dreamer.add_argument(
            "--imagination-updates", type=positive_int, default=10,
            help="Actor-/Critic-Updateversuche pro Runde anhand vorgestellter Abläufe; das Weltmodell bleibt fest. "
                 "Ungültige vorhergesagte Zustände führen zu gezählten Auslassungen ohne Gewichtsupdate. Standard: 10 Versuche pro Runde.",
        )

    if resume_manifest is not None:
        parser.set_defaults(**resume_manifest["training_settings"])
        parser.set_defaults(
            output=selection.resume.resolve(),
            model=Path(resume_manifest["artifact_context"]["model_file"]),
        )

    # Liest alle Argumente ein und speichert ihre Werte in args.
    args = parser.parse_args()
    if resume_manifest is not None:
        expected = resume_manifest["training_settings"]
        if training_settings(args) != expected:
            parser.error("Beim Fortsetzen bleiben Episodenziel, Seeds und Trainingsparameter unverändert; bitte nur --resume verwenden.")
        if args.output.resolve() != args.resume.resolve():
            parser.error("--output muss beim Fortsetzen der vorhandene Trainingsordner sein.")
        if args.model.resolve() != Path(resume_manifest["artifact_context"]["model_file"]).resolve():
            parser.error("Beim Fortsetzen wird dieselbe Fabrikdatei wie im ursprünglichen Lauf verwendet.")
    # Bricht ab, wenn Monte Carlo gewählt wurde, aber Python älter als Version 3.11 ist.
    if args.algorithm == "monte-carlo" and sys.version_info < (3, 11):
        parser.error("Tianshou 2 benötigt Python ab 3.11. Bitte die .venv-reinforce mit Python 3.12 verwenden.")
    # Mindestens zwei Lern-Episoden ermöglichen mehrere Sammel-/Lernrunden.
    if args.algorithm == "dreamer" and args.episodes < 2:
        parser.error("Dreamer benötigt mindestens zwei Lern-Episoden für mehrere Runden.")
    if args.algorithm == "dreamer":
        if args.episodes_per_round is None:
            args.episodes_per_round = min(args.workers, max(1, args.episodes // 2))
        if args.episodes_per_round >= args.episodes:
            parser.error("--episodes-per-round muss kleiner als --episodes sein, damit mehrere Runden stattfinden.")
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
        args.baseline_seeds = list(configuration["baseline_seeds"])
    if args.evaluation_seeds is None:
        args.evaluation_seeds = list(configuration["test_seeds"])

    groups = [args.train_seeds, args.baseline_seeds, args.evaluation_seeds]
    if args.algorithm == "dreamer":
        if args.validation_seeds is None:
            occupied = set().union(*map(set, groups))
            args.validation_seeds = []
            candidate = 0
            while len(args.validation_seeds) < 3:
                if candidate not in occupied:
                    args.validation_seeds.append(candidate)
                candidate += 1
        groups.append(args.validation_seeds)

    for seeds in groups:
        if not seeds or len(set(seeds)) != len(seeds):
            parser.error("Simulations-Seeds müssen nichtleere Listen ohne Duplikate sein.")
        for seed in seeds:
            if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
                parser.error("Simulations-Seeds müssen ganze Zahlen zwischen 0 und 2**64-1 sein.")
    if set(args.evaluation_seeds) & (set(args.train_seeds) | set(args.baseline_seeds)):
        parser.error("Test-Seeds müssen von Trainings- und Baseline-Seeds getrennt sein.")
    if args.algorithm == "dreamer":
        if len(args.validation_seeds) < 2 or len(args.evaluation_seeds) < 2:
            parser.error("Dreamer benötigt mindestens zwei verschiedene Prüf-Seeds und zwei verschiedene Test-Seeds.")
        if set(args.validation_seeds) & (
            set(args.train_seeds) | set(args.baseline_seeds) | set(args.evaluation_seeds)
        ):
            parser.error("Prüf-Seeds müssen von Trainings-, Baseline- und Test-Seeds getrennt sein.")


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
        
        
        if args.algorithm == "monte-carlo":
            import tianshou
            from tools.monte_carlo_training import train_monte_carlo as train
            trainer_name = f"Tianshou {tianshou.__version__}: REINFORCE"
        
        
        else:
            from SpineML.Control.RLPolicy.Dreamer.DreamerModel import DreamerModel
            from tools.dreamer_training import train_dreamer as train
            trainer_name = "Dreamer: Weltmodell und darauf trainierter Actor/Critic"
        
        
        from SpineML.Control.RLPolicy.Shared.TrainingSetup import (
            build_training_context, calibrate_references, load_app_configuration, validate_training_context,
        )
        
        
        from SpineML.Control.RLPolicy.Shared.RLObservationEncoder import CAPACITY_NAMES
    
    
    except ImportError as error:
        extra = "rl-training" if args.algorithm == "monte-carlo" else "rl-dreamer"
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
    configuration = load_app_configuration() if args.resume is None else {}
    
    
    # train_seeds: Simulations-Zufallsstartwerte für die Episoden, aus denen das Netz lernt.
    # baseline_seeds: Simulations-Zufallsstartwerte für Standardheuristik-Läufe vor dem Training zur Berechnung der Zeitreferenzen.
    # evaluation_seeds: reservierte Salabim-Testläufe ohne Lernen (bei Dreamer: Anfangs- und fertiger Actor).
    # validation_seeds (nur Dreamer): feste Weltmodell-Prüfepisoden, getrennt von Lernen und abschließendem Test.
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
    evaluation, baseline_report = calibrate_references(
        model_file, args.baseline_seeds,
        progress=lambda seed: print(f"  Baseline-Seed {seed}", flush=True),
    )
    
    
    env_config = {
        "max_simulation_time": args.max_simulation_time,
        "response_timeout": 120.0,
    }
    
    
    context = build_training_context(model_file, evaluation, env_config)
    
    
    capacities = {}
    for name in CAPACITY_NAMES:
        capacities[name] = context["environment"][name]
    print("Schemaorientierte Netzeingabe: context, entities und candidates.", flush=True)
    print(f"Automatische Tabellenkapazitäten: {capacities}", flush=True)
    
    # Erstellt den Ausgabeordner, in dem später das trainierte Netz und die Berichte gespeichert werden.
    args.output.mkdir(parents=True, exist_ok=True)


    # Startet den ausgewählten Trainingsablauf (Monte Carlo oder Dreamer): Modell erstellen, Episoden sammeln und lernen.
    train(args, context, baseline_report, started_at)


if __name__ == "__main__":
    main()
