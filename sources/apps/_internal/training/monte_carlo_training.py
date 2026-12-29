"""Bereitet das Monte-Carlo-Modell vor und startet sein Training."""

from __future__ import annotations

from apps._internal.training.monte_carlo_reports import MonteCarloReports, reward_metadata, write_manifest
from apps._internal.training.training_checkpoints import (
    checkpoint_callback, checkpoint_path, read_resume_manifest, validate_resumed_model,
    training_settings, validate_reward_configuration,
)


def train_monte_carlo(args, context: dict, baseline_report: dict, started_at: float) -> None:
    validate_reward_configuration(training_settings(args), context)
    resuming = getattr(args, "resume", None) is not None
    manifest = None
    if resuming:
        manifest = read_resume_manifest(args.resume)
        validate_reward_configuration(manifest["training_settings"], context)
    from SpineML.Control.RLPolicy.MonteCarlo.MonteCarloModel import MonteCarloModel
    from SpineML.Control.RLPolicy.Shared.TrainingSetup import EnvironmentCreator

    # Legt vor dem Training den absoluten Speicherpfad fest; Netz und Abschlussbericht werden dort am Trainingsende gespeichert.
    output = args.output.resolve()
    # Anzahl paralleler CPU-Worker: kleinster Wert aus gewünschter Workeranzahl, Gesamt-Episoden und Episoden pro Lernphase.
    active_workers = min(args.workers, args.episodes, args.episodes_per_update)


    environment_creators = []
    model_file = getattr(args, "model", None) or context["model_file"]
    for worker_number in range(active_workers):
        environment_creators.append(EnvironmentCreator(
            model_file,                # Lokale Fabrikdatei; beim Fortsetzen bleibt der signierte Kontext unverändert.
            context,                  # Trainingsdictionary mit Fabrikkonfiguration, Bewertung, Umgebungseinstellungen und Netzeingabebeschreibung; keine Netzgewichte.
            context["environment"],   # RL-Umgebungseinstellungen: Zeitgrenze, Antwortwartezeit und Eingabekapazitäten.
            tuple(args.train_seeds),  # Simulations-Seeds für die Trainingsepisoden, z. B. (1, 2, 3).
            worker_number,            # Nummer dieses Workers: 0, 1, 2, ...
        ))

    # Erstellt eine Hilfsumgebung, um Beobachtungsraum, Aktionsraum und Tabellenverknüpfungen auszulesen; startet keine Episode.
    environment = environment_creators[0]()
    try:
        # Erstellt das MonteCarloModel mit einem dazu passenden, noch untrainierten Actor-Netz; das Lernen beginnt erst bei model.learn(...).
        mask_wait = getattr(args, "mask_wait", False)
        columns = ()
        if mask_wait or getattr(args, "two_head", False):
            from SpineML.Control.RLPolicy.Shared.ObservationSchema import ACTION_TYPES
            fields = environment.unwrapped.encoder.field_names["candidates"]
            wait_columns = []
            for name in ACTION_TYPES:
                if name.startswith("wait_"):
                    wait_columns.append(fields.index(f"action_type.value[{name}]"))
            columns = tuple(wait_columns)
        masked_columns = ()
        unmasked_columns = columns
        if mask_wait:
            masked_columns = columns
            unmasked_columns = ()
        if resuming:
            model = MonteCarloModel.load_training_checkpoint(
                checkpoint_path(args.output, manifest),
                environment_creators=environment_creators, device=args.device,
            )
            validate_resumed_model(
                model, manifest, environment.observation_space, environment.action_space,
                environment.unwrapped.encoder.network_schema,
            )
            saved_policy = getattr(model, "policy", None)
            if getattr(saved_policy, "mask_wait_columns", ()) != masked_columns:
                raise ValueError("Die Wartemaske passt nicht zum Checkpoint.")
        else:
            model = MonteCarloModel(
                environment.observation_space, environment.action_space,
                wait_columns=unmasked_columns,
                mask_wait_columns=masked_columns,
                network_schema=environment.unwrapped.encoder.network_schema,
                environment_creators=environment_creators,
                learning_rate=args.learning_rate,
                gamma=getattr(args, "gamma", 1.0),
                baseline_mode=getattr(args, "baseline_mode", "none"),
                batch_size=args.batch_size,
                episodes_per_update=args.episodes_per_update,
                embedding_dim=getattr(args, "embedding_dim", 32),
                hidden_dim=getattr(args, "hidden_dim", 64),
                device=args.device,
                seed=args.seed,
            )
    finally:
        environment.close()

    if resuming:
        import torch

        runtime = dict(manifest["runtime"])
        runtime.update({
            "actual_device": str(model.device), "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu_name": torch.cuda.get_device_name(model.device),
            "gamma": float(getattr(model, "gamma", 1.0)),
            "baseline_mode": getattr(model, "baseline_mode", "none"),
            **reward_metadata(getattr(args, "training_wait_weight", None),
                              getattr(args, "unfinished_job_weight", 20.0),
                              getattr(args, "time_limit_penalty", 30.0)),
        })
    else:
        runtime, manifest = write_manifest(args, context, baseline_report, model, active_workers)
    model.training_run_id = manifest["training_run_id"]
    save_progress = checkpoint_callback(args, manifest)
    history = None
    if getattr(args, "development_every", None):
        from apps._internal.training.training_history import TrainingHistory
        history = TrainingHistory(args, manifest, save_progress)
        model.episode_observer = history.episode
    reports = MonteCarloReports(args, runtime, baseline_report, started_at)

    print(f"Tianshou REINFORCE: Ziel {args.episodes} Episoden, davon {model.episodes_collected} gelernt; bis zu {active_workers} "
          f"Simulationsprozessen; nach jeweils höchstens {args.episodes_per_update} "
          "Episoden lernen. Kein Wiederverwenden älterer Trainingsphasen.", flush=True)
    print(f"Netzberechnungen auf {model.device}; PyTorch {runtime['torch_version']}; "
          f"Gamma {getattr(model, 'gamma', 1.0):g}; "
          f"Return-Baseline {getattr(model, 'baseline_mode', 'none')}.", flush=True)
    if getattr(args, "training_wait_weight", None) is not None:
        print(f"Kostenreward 1/(1+K), Gewicht der Wartequote {args.training_wait_weight:g}", flush=True)

    class PlannedStop(Exception):
        pass

    stop = getattr(args, "stop_after", None)
    stop_file = getattr(args, "stop_request_file", None)

    def save_checkpoint(current):
        requested = stop_file is not None and stop_file.is_file()
        planned_stop = stop is not None and current.episodes_collected == stop
        if stop is not None and current.episodes_collected > stop:
            raise ValueError("Checkpoint beyond requested stop")
        force = requested or planned_stop
        if history is not None:
            saved = history(current, force=force)
        else:
            saved = save_progress(current, force=force)
        # Die Anforderung kann auch während einer Entwicklungsprüfung eintreffen.
        requested = stop_file is not None and stop_file.is_file()
        if requested and not saved:
            save_progress(current, force=True)
        if requested or planned_stop:
            raise PlannedStop

    planned = False
    interrupted = False
    try:
        try:
            model.learn(args.episodes, resume=resuming, checkpoint_callback=save_checkpoint)
        except PlannedStop:
            planned = stop is not None and model.episodes_collected == stop
            interrupted = True
            if planned:
                print(f"Vergleichsziel {stop} erreicht.", flush=True)
            else:
                print("Training nach vollständig gelernter und gesicherter Sammlung pausiert.", flush=True)
        except KeyboardInterrupt:
            interrupted = True
            # Eine unterbrochene Sammlung kann bereits Episoden oder Updates enthalten.
            # Nur der letzte vollständige Checkpoint darf als Lernfortschritt gelten.
            model = MonteCarloModel.load_training_checkpoint(
                checkpoint_path(output, manifest),
                environment_creators=environment_creators, device=args.device,
            )
            if history is not None:
                history.restore(model)
            print("Training unterbrochen; letzter vollständig gesicherter Lernstand wird verwendet.", flush=True)
        from SpineML.Control.RLPolicy.Shared.TrainingStateStorage import atomic_write

        atomic_write(output / "model.pt", model.save)
        report = reports.finished_report(model, interrupted)
        if history is not None:
            import json
            from SpineML.GlobalEvaluation.TotalCost import aggregate
            episodes = []
            for line in history.episodes:
                episodes.append(json.loads(line))
            report.update(aggregate(episodes))
        if planned:
            report.update(status="planned_stop", comparison_target=stop)
    except BaseException as error:
        reports.write_report(reports.failed_report(model, error))
        raise
    reports.write_report(report)
    print(f"Modell und Berichte gespeichert: {output}", flush=True)
    if interrupted:
        print(f"{model.episodes_collected}/{args.episodes} Episoden gesichert. Das Training kann fortgesetzt werden.", flush=True)
    else:
        print("Das gespeicherte Netz ist für den Steuerungsvergleich in der Weboberfläche bereit.", flush=True)
