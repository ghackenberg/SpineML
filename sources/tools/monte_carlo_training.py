"""Bereitet das Monte-Carlo-Modell vor und startet sein Training."""

from __future__ import annotations

from tools.monte_carlo_reports import MonteCarloReports, write_manifest


def train_monte_carlo(args, context: dict, baseline_report: dict, started_at: float) -> None:
    from SpineML.Control.RLPolicy.MonteCarlo.MonteCarloModel import MonteCarloModel
    from SpineML.Control.RLPolicy.Shared.TrainingSetup import EnvironmentCreator

    # Legt vor dem Training den absoluten Speicherpfad fest; Netz und Abschlussbericht werden dort am Trainingsende gespeichert.
    output = args.output.resolve()
    # Anzahl paralleler CPU-Worker: kleinster Wert aus gewünschter Workeranzahl, Gesamt-Episoden und Episoden pro Lernphase.
    active_workers = min(args.workers, args.episodes, args.episodes_per_update)
    
    
    environment_creators = []
    for worker_number in range(active_workers):
        environment_creators.append(EnvironmentCreator(
            context["model_file"],     # Pfad zur Fabrikkonfigurationsdatei.
            context,                  # Trainingsdictionary mit Fabrikkonfiguration, Bewertung, Umgebungseinstellungen und Netzeingabebeschreibung; keine Netzgewichte.
            context["environment"],   # RL-Umgebungseinstellungen: Zeitgrenze, Antwortwartezeit und Eingabekapazitäten.
            tuple(args.train_seeds),  # Simulations-Seeds für die Trainingsepisoden, z. B. (1, 2, 3).
            worker_number,            # Nummer dieses Workers: 0, 1, 2, ...
        ))

    # Erstellt eine Hilfsumgebung, um Beobachtungsraum, Aktionsraum und Tabellenverknüpfungen auszulesen; startet keine Episode.
    environment = environment_creators[0]()
    try:
        # Erstellt das MonteCarloModel mit einem dazu passenden, noch untrainierten Actor-Netz; das Lernen beginnt erst bei model.learn(...).
        model = MonteCarloModel(
            environment.observation_space, environment.action_space,
            network_schema=environment.unwrapped.encoder.network_schema,
            environment_creators=environment_creators,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            episodes_per_update=args.episodes_per_update,
            device=args.device,
            seed=args.seed,
        )
    finally:
        environment.close()

    runtime = write_manifest(args, context, baseline_report, model, active_workers)
    reports = MonteCarloReports(args, runtime, baseline_report, started_at)

    print(f"Tianshou REINFORCE: {args.episodes} neue Episoden mit bis zu {active_workers} "
          f"Simulationsprozessen; nach jeweils höchstens {args.episodes_per_update} "
          "Episoden lernen. Kein Wiederverwenden älterer Trainingsphasen.", flush=True)
    print(f"Netzberechnungen auf {model.device}; PyTorch {runtime['torch_version']}.", flush=True)
    interrupted = False
    try:
        try:
            model.learn(args.episodes)
        except KeyboardInterrupt:
            interrupted = True
            print("Training unterbrochen; aktuellen Netzstand speichern ...", flush=True)
        model.save(output / "model.pt")
        report = reports.finished_report(model, interrupted)
    except BaseException as error:
        reports.write_report(reports.failed_report(model, error))
        raise
    reports.write_report(report)
    print(f"Modell und Berichte gespeichert: {output}", flush=True)
    print(f'Prüfen: python sources/tools/evaluate_rl_policy.py --run-dir "{output}"', flush=True)
