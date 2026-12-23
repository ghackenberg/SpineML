"""Zeigt Netztraining und Steuerungsvergleich in der gemeinsamen Weboberfläche."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys


SOURCES_DIRECTORY = Path(__file__).resolve().parents[3]
if str(SOURCES_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCES_DIRECTORY))

from apps._internal.comparison.comparison_report import build_comparison_view, records_csv
from apps._internal.comparison.comparison_progress import build_live_progress, read_log_tail


LABELS = {
    "control": "Steuerung", "seed": "Simulations-Seed", "policy_seed": "Policy-Seed",
    "expected_runs": "Geplant", "recorded_runs": "Erfasst", "completed_runs": "Regulär beendet",
    "truncated_runs": "Zeitlimit", "missing_runs": "Noch ohne Ergebnis",
    "statistics_valid": "Vollständige Vergleichsgruppe", "completed": "Regulär beendet",
    "statistics_reason": "Hinweis zum Mittelwert",
    "truncated": "Zeitlimit", "limit_reason": "Abbruchgrund",
    "global_cost": "Globale Kosten ↓", "cost_std_across_seeds": "Kosten-Streuung über Test-Seeds",
    "total_cost": "Gesamtkosten ↓", "failed_runs": "Fehlerhafte Läufe",
    "decisions": "Entscheidungen", "voluntary_wait_count": "Freiwillige Wartewahlen",
    "simulation_end_time": "Simulierte Endzeit (h)",
    "makespan": "Produktionsdauer (h) ↓", "total_tardiness": "Gesamtverspätung (h) ↓",
    "total_transport_time": "Transportzeit (h) ↓", "tool_change_time": "Werkzeugwechselzeit (h) ↓",
    "elapsed_seconds": "Reale Laufzeit je Simulation (s)", "total_jobs": "Jobs gesamt",
    "completed_jobs": "Jobs abgeschlossen", "unfinished_jobs": "Jobs unfertig",
    "intact_jobs": "Intakte Jobs", "rework_job_count": "Nachgearbeitete Jobs",
    "scrap_job_count": "Ausschuss-Jobs", "downgraded_job_count": "Herabgestufte Jobs",
    "intact_percent": "Intakte Jobs (%) ↑", "rework_percent": "Nacharbeit (%) ↓",
    "scrap_percent": "Ausschuss (%) ↓", "downgrade_percent": "Herabstufung (%) ↓",
}
STATUS = {"in_progress": "Auswertung läuft laut Bericht", "failed": "Auswertung fehlgeschlagen",
          "finished": "Auswertung beendet"}
MANUAL_REPORT = "__manual_report_path__"


def _automatic_optimization_weights(root, model_file, state=None, global_weights=None):
    """Use only completed weights belonging to this selected factory and goal."""
    from apps._internal import factory_catalog
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

    if (state and not state.get("running") and not state.get("error")
            and state.get("result") is not None and state.get("run_report") is not None):
        from apps._internal.optimization.optimization_export import weights_export

        payload = weights_export(state)
        configuration = payload.get("provenance", {}).get("configuration", {})
        if not model_file_matches(model_file, configuration.get("model_sha256")):
            raise ValueError("Die aktuellen Heuristikgewichte gehören nicht zur ausgewählten Fabrik. Bitte die Gewichtssuche neu starten.")
        if global_weights is not None and configuration.get("global_weights") != global_weights:
            raise ValueError("Die Heuristikgewichte wurden für andere Bewertungsziele optimiert.")
        return payload, None
    return factory_catalog.reuse_saved_weights(model_file, project_root=root, global_weights=global_weights)


def _belongs_to_model(path, model_run_dir, *, model_file=None):
    """Compare a complete model identity, not only a repeated directory name."""
    if model_run_dir is None:
        return False
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(report, dict):
            return False
        if model_file is not None:
            from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

            expected = report.get("artifact_context", {}).get("model_sha256", report.get("model_sha256"))
            if not model_file_matches(model_file, expected):
                return False
        directory = Path(model_run_dir).resolve()
        if report.get("format_version") == 2:
            neural = []
            for spec in report.get("controllers", []):
                if spec.get("kind") == "monte_carlo":
                    neural.append(spec)
            if not neural:
                return False
            for spec in neural:
                if Path(spec.get("run_dir", "")).resolve() != directory:
                    return False
            return True
        checkpoint = report.get("checkpoint")
        return isinstance(checkpoint, str) and Path(checkpoint).resolve().parent == directory
    except (OSError, UnicodeError, ValueError, TypeError, AttributeError):
        return False


def _matching_report_paths(model_run_dir, *, model_file=None):
    root = SOURCES_DIRECTORY.parent / "rl_runs/comparison"
    paths = []
    for path in root.glob("*/evaluation.json"):
        if _belongs_to_model(path, model_run_dir, model_file=model_file):
            paths.append(path.resolve())

    def newest_first(path):
        return -path.stat().st_mtime, str(path)

    paths.sort(key=newest_first)
    return paths


def _render_training_progress(job_directory, st):
    from apps._internal.training import training_jobs as training_controller

    try:
        job = training_controller.read_training_job(job_directory)
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        st.error(f"Der Trainingsfortschritt ist nicht lesbar: {error}")
        return
    status = job.get("status", "unverified")
    completed = job.get("episodes", 0)
    total = job.get("total_episodes", 1000)
    if type(completed) is not int or completed < 0:
        completed = 0
    if type(total) is not int or total <= 0:
        total = 1000
    st.progress(min(1.0, completed / total), text=f"{completed} von {total} Episoden gespeichert")
    first, second, third = st.columns(3)
    first.metric("Gelernte Episoden", completed)
    second.metric("Abgeschlossene Sammlungen", job.get("collections", 0))
    third.metric("Adam-Gewichtsupdates", job.get("gradient_updates", 0))
    if status == "finished":
        st.success("Training abgeschlossen. Der vollständige Netzstand wurde gespeichert.")
    elif status in ("failed", "unverified", "cleanup_uncertain"):
        st.error("Das Training ist fehlgeschlagen oder sein Prozessstatus ist nicht sicher geklärt.")
    else:
        st.info("Training läuft · " + str(job.get("phase") or "Start und Kalibrierung werden vorbereitet"))
    st.caption("Die Episodenzahl zeigt gesicherten Lernfortschritt. Während Kalibrierung und Initialisierung bleibt sie zunächst bei 0.")
    with st.expander("Trainingsprotokoll und Speicherort", expanded=status != "finished"):
        st.code(str(job.get("output_dir", "")), language=None)
        st.code(str(job.get("log_tail") or "Noch keine Protokollmeldungen vorhanden."), language=None)
        if job.get("stderr_tail"):
            st.code(str(job["stderr_tail"]), language=None)
        if job.get("error"):
            st.json(job["error"])
        if job.get("console_warning"):
            st.warning("Das zusätzliche CMD-Protokollfenster konnte nicht geöffnet werden: " + str(job["console_warning"]))
    key = "training_stage_last_status_" + str(job_directory)
    previous = st.session_state.get(key)
    st.session_state[key] = status
    if previous in ("starting", "running", "active") and status in ("finished", "failed") and not job.get("blocks_start"):
        st.rerun()


def render_training_stage(model_file, *, optimization_state=None, cpu_workers=2, global_weights=None):
    """Reuse/train a matching network independently of heuristic optimization."""
    import streamlit as st
    from apps._internal import factory_catalog
    from apps._internal.comparison import comparison_jobs as comparison_controller
    from apps._internal.training import training_jobs as training_controller
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

    root = SOURCES_DIRECTORY.parent
    try:
        trained_model = factory_catalog.find_trained_model(
            model_file, project_root=root, global_weights=global_weights)
        jobs = training_controller.training_jobs(project_root=root)
        comparison_busy = False
        for job in comparison_controller.running_evaluations(project_root=root):
            if job.get("blocks_start"):
                comparison_busy = True
                break
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        st.error(f"Die Trainingsbedingungen konnten nicht geprüft werden: {error}")
        return None
    busy = False
    matching = []
    for job in jobs:
        if job.get("blocks_start"):
            busy = True
        if not job.get("model_file"):
            continue
        if Path(job["model_file"]).resolve() != Path(model_file).resolve():
            continue
        if job.get("model_sha256") and not model_file_matches(model_file, job["model_sha256"]):
            continue
        matching.append(job)
    if trained_model is not None:
        st.success("Passendes Netz bereits trainiert – dieser Trainingsschritt wird übersprungen.")
        st.caption(f"Verwendet wird der geprüfte gespeicherte Netzstand für {Path(model_file).name}; kein zusätzliches Training.")
        with st.expander("Gespeichertes neuronales Netz"):
            st.code(str(Path(trained_model) / "model.pt"), language=None)
    else:
        st.info("Für diese Fabrikkonfiguration und Bewertungsgrundlage ist noch kein passendes fertiges Netz vorhanden.")
        optimization_running = bool(optimization_state and optimization_state.get("running"))
        st.caption("Das Netztraining ist unabhängig von der Heuristikoptimierung. "
                   "Du kannst die Reihenfolge frei wählen; zur Schonung der Rechenressourcen läuft nur eine Aufgabe gleichzeitig.")
        if optimization_running:
            st.info("Die Heuristikoptimierung läuft. Das Netztraining ist bis zu ihrem Ende gesperrt.")
        if busy:
            st.warning("Ein Training läuft bereits oder sein Prozessstatus ist unklar. Kein zweiter Start.")
        st.caption("Der Start trainiert ein neues Monte-Carlo-Netz mit insgesamt 1.000 Episoden. "
                   "Der Lauf kann viele Stunden dauern. Fortschritt erscheint hier und in einem separaten CMD-Protokollfenster.")
        if st.button("Netz trainieren – 1.000 Episoden", key="training_stage_start", type="primary",
                     disabled=optimization_running or busy or comparison_busy):
            try:
                launched = training_controller.start_training(
                    model_file, project_root=root, workers=min(2, max(1, int(cpu_workers))),
                    optimization_provenance=None, global_weights=global_weights, show_console=True)
                st.session_state["training_stage_job_directory"] = launched["directory"]
                st.session_state["training_stage_last_status_" + str(launched["directory"])] = launched.get("status", "starting")
            except (OSError, ValueError, TypeError, RuntimeError) as error:
                st.error(f"Training nicht gestartet: {error}")
            else:
                st.rerun()
    if matching:
        directory = matching[0].get('directory')
    else:
        directory = None
    if directory:
        running = bool(matching and matching[0].get("blocks_start"))
        refresh_interval = None
        if running:
            refresh_interval = 2

        @st.fragment(run_every=refresh_interval)
        def progress():
            _render_training_progress(directory, st)

        progress()
    return trained_model


def _selection_mode(report):
    if report.get("format_version") == 2:
        modes = set()
        for item in report.get("controllers", []):
            if item.get("kind") == "monte_carlo":
                modes.add(item.get("deterministic"))
        if modes == {True, False}:
            return "Beide, getrennt ausgewertet", "mixed", "getrennte_netzmodi"
    if report.get("deterministic") is True:
        return "Deterministisch", "deterministic", "deterministisch"
    if report.get("deterministic") is False:
        return "Stochastisch", "stochastic", "stochastisch"
    return "Nicht angegeben", "unspecified", "auswahlmodus_unbekannt"


def _report_option_label(value: str) -> str:
    if value == MANUAL_REPORT:
        return "Anderen Berichtspfad eingeben …"
    path = Path(value)
    try:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(report, dict):
            raise ValueError("Kein Berichtsobjekt")
        mode = _selection_mode(report)[0]
    except (OSError, UnicodeError, ValueError):
        mode = "Bericht noch nicht lesbar"
    return f"{mode} · {path.parent.name}"


def _statistics_reason(row, status):
    """Explain absent statistics without changing any result or averaging rule."""
    if row.get("statistics_valid"):
        return "Vollständige Testgruppe"
    if row.get("total_cost_statistics_valid"):
        return "Gesamtkosten vollständig inkl. Abbruchzuschlag; Produktionsmittel wegen Zeitlimit nicht gültig"
    reasons = []
    if status == "interrupted":
        reasons.append("Auf Wunsch unterbrochen")
    elif status == "failed":
        reasons.append("Auswertung fehlgeschlagen")
    limits = row.get("truncated_runs", 0)
    if limits:
        if limits == 1:
            reasons.append(f"{limits} Zeitlimit-Lauf")
        else:
            reasons.append(f"{limits} Zeitlimit-Läufe")
    recorded, expected = row.get("recorded_runs", 0), row.get("expected_runs", 0)
    missing = expected - recorded
    if missing:
        reasons.append(f"{recorded} von {expected} Läufen erfasst")
    other_incomplete = recorded - row.get("completed_runs", 0) - limits
    if other_incomplete:
        reasons.append(f"{other_incomplete} weitere nicht reguläre Läufe")
    if not reasons and status == "in_progress":
        reasons.append("Testgruppe vollständig; Gesamtauswertung läuft noch")
    return "; ".join(reasons) or "Kein gültiger Gesamtmittelwert"


def _live_details(report, report_path, st):
    execution_path = report_path.with_name("execution.json")
    execution = None
    try:
        execution = json.loads(execution_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, ValueError):
        pass
    log_path = report_path.with_name("stdout.log")
    log_text = ""
    log_mtime = None
    try:
        log_text = read_log_tail(log_path)
        log_mtime = log_path.stat().st_mtime
    except OSError:
        pass
    progress_data = None
    if report.get("format_version") == 2:
        try:
            progress_data = json.loads(report_path.with_name("progress.json").read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, ValueError):
            pass
        live = build_live_progress(report, log_text, execution=execution, log_mtime=log_mtime,
                                   progress=progress_data)
    else:
        live = build_live_progress(report, log_text, execution=execution, log_mtime=log_mtime)
    st.subheader("Aktueller Testlauf")
    if report.get("format_version") == 2:
        active = live.get("active_cases", [])
        if active:
            import pandas as pd

            names = {}
            for item in report.get("controllers", []):
                names[item["id"]] = item.get("label", item["id"])
            rows = []
            for item in active:
                rows.append({
                    "Steuerung": names.get(item.get("policy"), item.get("policy")),
                    "Worker-PID": item.get("worker_pid"),
                    "Simulations-Seed": item.get("seed"),
                    "Policy-Seed": item.get("policy_seed"),
                    "Entscheidungen": item.get("decisions"),
                    "Simulationszeit (h)": item.get("simulation_hours"),
                    "Reale Laufzeit (s)": item.get("case_elapsed_seconds", item.get("elapsed_seconds")),
                })
            st.dataframe(pd.DataFrame(rows).style.format(na_rep="—", precision=2),
                         hide_index=True, width="stretch")
        elif report.get("status") == "in_progress":
            st.info("Die Worker werden vorbereitet oder warten auf den nächsten Auftrag.")
        if live.get("status") in ("failed", "incomplete"):
            st.error("Der Vergleich wurde nicht vollständig abgeschlossen. Fehler und bereits fertige Ergebnisse bleiben erhalten.")
        elif report.get("status") == "finished":
            st.success("Alle angeforderten Vergleichsläufe sind erfasst; Zeitlimits sind gesondert sichtbar.")
        if progress_data:
            st.caption(f"Parallelität: {progress_data.get('cpu_workers', report.get('cpu_workers', '—'))} CPU-Worker "
                       f"und {progress_data.get('gpu_workers', report.get('gpu_workers', 1))} CUDA-Worker. "
                       "— bedeutet: Für diesen Wert liegt noch keine Meldung vor.")
        if live.get("total_elapsed_seconds") is not None:
            st.caption(f"Vergangene reale Zeit seit Vergleichsstart: {live['total_elapsed_seconds'] / 60:.1f} Minuten.")
        with st.expander("Protokoll der Auswertung"):
            st.code("\n".join(log_text.splitlines()[-20:]) or "Noch keine Meldungen.", language=None)
            try:
                errors = read_log_tail(report_path.with_name("stderr.log"), max_bytes=8192).strip()
            except OSError:
                errors = ""
            if errors:
                st.code(errors, language=None)
        return
    current = live["current_case"]
    if report.get("interrupted") is True:
        st.warning("Diese Auswertung wurde auf deinen Wunsch unterbrochen. "
                   "Das ist kein zusätzlicher Zeitlimit-Lauf des Netzes.")
    elif live["status"] == "failed":
        st.error("Das Ausführungsprotokoll meldet einen Fehler. Die bisherigen Ergebnisse bleiben erhalten.")
    elif live["status"] == "incomplete":
        st.warning("Das Startprotokoll meldet ein Prozessende, aber der Ergebnisbericht ist noch unvollständig.")
    if current is not None:
        policy_name = {"RL (Tianshou REINFORCE)": "Monte Carlo", "Random": "Zufallssteuerung",
                       "Heuristic (default)": "Standardheuristik"}.get(current["policy"], current["policy"])
        if current['policy'] == 'RL (Tianshou REINFORCE)' and report.get('deterministic') is not True:
            suffix = f" · Policy-Seed {current['policy_seed']}"
        else:
            suffix = ''
        st.markdown(f"**Testfall {current['case_number']} von {live['expected_runs']}: "
                    f"{policy_name} · Simulations-Seed {current['seed']}{suffix}**")
        decisions, simulated, duration = st.columns(3)
        decision_text = "Noch keine Meldung"
        if live["decisions"] is not None:
            decision_text = f"{live['decisions']:,}".replace(",", ".")
        simulation_text = "—"
        if live["simulation_hours"] is not None:
            simulation_text = f"{live['simulation_hours']:.2f}"
        duration_text = "—"
        if live["case_elapsed_seconds"] is not None:
            duration_text = f"{live['case_elapsed_seconds']:.1f}"
        decisions.metric("Entscheidungen im aktuellen Lauf", decision_text)
        simulated.metric("Simulationszeit im aktuellen Lauf (h)", simulation_text)
        duration.metric("Gemeldete Laufzeit dieses Falls (s)", duration_text)
        st.caption("Diese Werte stammen aus der letzten Fortschrittsmeldung, nicht aus einer Schätzung. "
                   "Monte Carlo meldet alle 250 Entscheidungen; die Referenzsteuerungen melden bisher nur ihr Endergebnis.")
    elif report["status"] == "finished":
        st.success("Alle angeforderten Testläufe sind ausgewertet. Zeitlimits werden separat gezählt.")
    elif live["status"] == "in_progress":
        st.info("Der nächste Fall wird vorbereitet oder der Bericht wird gerade abgeschlossen.")
    if live["total_elapsed_seconds"] is not None:
        st.caption(f"Vergangene reale Zeit seit Auswertungsstart: {live['total_elapsed_seconds'] / 60:.1f} Minuten.")
    if live["log_age_seconds"] is not None:
        st.caption(f"Letzte Änderung im Auswertungslog vor {live['log_age_seconds']:.0f} Sekunden. "
                   "Ein unverändertes Log allein beweist keinen Stillstand.")
    st.caption(f"Ansicht aktualisiert: {datetime.now().astimezone():%d.%m.%Y %H:%M:%S}. "
               "Die Fortschrittsanzeige liest Dateien und steuert den Prozess nicht.")
    with st.expander("Letzte Meldungen der laufenden Auswertung", expanded=True):
        st.code("\n".join(log_text.splitlines()[-10:]) or "Noch keine Logmeldungen vorhanden.", language=None)
    try:
        errors = read_log_tail(report_path.with_name("stderr.log"), max_bytes=8192).strip()
    except OSError:
        errors = ""
    if errors:
        with st.expander("Warnungen und Fehlerprotokoll"):
            st.code(errors, language=None)


def _render_report(report_path, st, pd):
    st.button("Jetzt aktualisieren")
    st.caption(f"Berichtsdatei: {report_path}")
    try:
        raw = report_path.read_bytes()
        report = json.loads(raw.decode("utf-8-sig"))
        view = build_comparison_view(report)
        modified = datetime.fromtimestamp(report_path.stat().st_mtime, timezone.utc).astimezone()
    except FileNotFoundError:
        st.info("Die Auswertung hat noch keine Berichtsdatei geschrieben. Später aktualisieren.")
        st.stop()
    except (OSError, UnicodeError, ValueError, TypeError, KeyError) as error:
        st.warning("Der Bericht ist gerade nicht lesbar oder noch unvollständig geschrieben. "
                   "Bitte erneut aktualisieren. Es werden keine Ersatzwerte erfunden.")
        st.code(str(error))
        st.stop()

    interrupted = report.get("interrupted") is True
    if interrupted:
        statistics_status = 'interrupted'
    else:
        statistics_status = view['status']
    if interrupted:
        title = "Auf Wunsch unterbrochen"
    else:
        title = STATUS[view["status"]]
    st.subheader(title)
    mode_name, mode_code, mode_file = _selection_mode(report)
    st.markdown(f"**Netz-Auswahlmodus: {mode_name}**")
    if mode_code == "deterministic":
        st.caption("Das Netz wählt immer den gültigen Kandidaten mit der höchsten Wahrscheinlichkeit. "
                   "Die Netzauswahl benötigt keinen Policy-Zufall; die Simulation bleibt zufallsbehaftet.")
    elif mode_code == "stochastic":
        st.caption("Das Netz zieht Aktionen aus seinen gelernten Wahrscheinlichkeiten. "
                   "Die Policy-Seeds machen diese Ziehungsfolgen wiederholbar.")
    st.caption("Alle Tabellen und Diagramme darunter gehören zu diesem gemeinsamen Bericht. "
               "Unterschiedliche Netze und Auswahlmodi stehen in getrennten Zeilen und werden nicht vermischt.")
    if isinstance(report.get("checkpoint"), str):
        st.caption(f"Gespeichertes Netz: {report['checkpoint']}")
    st.caption(f"Letzte Dateiänderung: {modified:%d.%m.%Y %H:%M:%S %Z}. "
               "Der Status stammt aus der Datei; die Seite überprüft keinen laufenden Prozess.")
    progress = view["recorded_runs"] / view["expected_runs"]
    st.progress(progress, text=f"{view['recorded_runs']} von {view['expected_runs']} Simulationen erfasst")
    first, second, third = st.columns(3)
    first.metric("Regulär beendete Simulationen", view["completed_runs"])
    second.metric("Simulationen mit Zeitlimit", view["truncated_runs"])
    third.metric("Berichtslaufzeit (h)", f"{view['elapsed_seconds'] / 3600:.2f}")
    _live_details(report, report_path, st)
    if report.get("error") and not interrupted:
        st.error("Der Evaluator hat einen Fehler gemeldet.")
        st.json(report["error"])
    if report.get("failed_cases") or report.get("errors"):
        st.error("Mindestens ein Testfall ist technisch fehlgeschlagen. Das ist kein reguläres Zeitlimit.")
        with st.expander("Fehler je Testfall", expanded=True):
            st.json(report.get("failed_cases") or report.get("errors"))
    if interrupted:
        st.info("Der unvollständige Bericht bleibt erhalten. Aus der Unterbrechung "
                "werden keine fertigen Episoden oder Gesamtmittelwerte abgeleitet.")
    elif view["status"] != "finished":
        st.info("Dies ist ein Zwischenstand, noch kein Gesamtergebnis. "
                "Gesamtmittelwerte erscheinen erst nach vollständiger Auswertung.")
    else:
        for row in view["policies"]:
            if not row["statistics_valid"]:
                st.warning("Mindestens eine Steuerung hat fehlende oder nicht regulär beendete Läufe. "
                           "Für sie wird kein Kostenmittelwert aus den übrigen Läufen gebildet.")
                break

    st.subheader("Welche Läufe gehören zum Vergleich?")
    seeds = view["test_seeds"]
    st.write(f"Simulations-Seeds: {', '.join(map(str, seeds))}.")
    if view["policy_seeds"] is not None:
        draws = len(view["policy_seeds"])
        if report.get('format_version') == 2:
            subject = 'Jeder stochastische Netzmodus'
        else:
            subject = 'Monte Carlo'
        st.write(f"{subject} wird je Simulations-Seed mit {draws} Aktions-Zufallsfolgen "
                 f"ausgeführt (Policy-Seeds: {', '.join(map(str, view['policy_seeds']))}). "
                 "Zuerst werden diese Wiederholungen je Simulations-Seed gemittelt, "
                 "danach die Simulations-Seeds gleich gewichtet.")
        st.caption(f"Das sind {len(seeds)} verschiedene Umweltfälle, nicht "
                   f"{len(seeds) * draws} unabhängige Fabrikfälle. "
                   "Random und Standardheuristik haben je eine Aktions-Zufallsfolge pro Umweltfall.")
    st.caption("Random wählt zufällig unter Nicht-Warteaktionen; Warten ist nur die Ausweichaktion. "
               "Reguläres Episodenende bedeutet nicht automatisch, dass alle Produkte intakt sind.")
    context = report.get("artifact_context", {})
    limit = context.get("environment", {}).get("max_simulation_time")
    if limit is not None:
        st.caption(f"Gemeinsame Grenze: {limit:g} simulierte Stunden je Episode. "
                   "Kostenbewertung und Referenzwerte stammen unverändert aus dem Trainingskontext.")
    if report.get("format_version") == 2:
        with st.expander("Gemeinsame Vergleichsbedingungen und eingesetzte Steuerungen"):
            st.json({"Fabrik": report.get("model_file", context.get("model_file")),
                     "Test-Seeds": seeds, "Globale Bewertungsgewichte": context.get("global_weights"),
                     "Zeitreferenzen": context.get("baseline_reference_values"),
                     "Kostenformat": report.get("cost_version", context.get("environment", {}).get("cost_version", "legacy")),
                     "Simulationszeitgrenze": limit, "Steuerungen": report.get("controllers"),
                     "Optimierte Heuristik": report.get("optimized_weights_source")})
        st.caption("Gemeinsames Kostenformat: " + str(report.get("cost_version") or
                   context.get("environment", {}).get("cost_version", "legacy")) +
                   ". Es gilt unverändert für alle Steuerungen; es werden keine Ranglisten aus alten Berichten vermischt.")

    def frame(rows, columns=None):
        value = pd.DataFrame(rows)
        if "statistics_valid" in value:
            reasons = []
            for row in rows:
                reasons.append(_statistics_reason(row, statistics_status))
            value["statistics_reason"] = reasons
        if "control" in value:
            value["control"] = value["control"].replace({"Monte Carlo": f"Monte Carlo ({mode_name.lower()})"})
        if columns is not None:
            value = value.reindex(columns=columns)
        else:
            value = value.drop(columns=["policy"], errors="ignore")
        return value.rename(columns=LABELS)

    st.subheader("Abschlussstatus je Steuerung")
    status_columns = ["control", "expected_runs", "recorded_runs", "completed_runs", "truncated_runs",
                      "failed_runs", "missing_runs"]
    st.dataframe(frame(view["policies"], status_columns), hide_index=True, width="stretch")
    status_values = ["control", "completed_runs", "truncated_runs", "missing_runs"]
    if report.get("format_version") == 2:
        status_values.insert(3, "failed_runs")
    statuses = frame(view["policies"], status_values)
    st.bar_chart(statuses.set_index("Steuerung"), horizontal=True, stack=True)

    st.subheader("Gesamtvergleich")
    value_columns = ["control", "statistics_reason", "global_cost", "cost_std_across_seeds", "makespan", "total_tardiness",
                     "total_transport_time", "tool_change_time", "intact_percent", "rework_percent",
                     "scrap_percent", "downgrade_percent", "elapsed_seconds"]
    if report.get("format_version") == 2:
        value_columns = ["control", "statistics_reason", "total_cost", "global_cost", "cost_std_across_seeds",
                         "makespan", "total_tardiness", "total_transport_time", "tool_change_time",
                         "decisions", "voluntary_wait_count", "completed_jobs", "unfinished_jobs",
                         "intact_percent", "rework_percent", "scrap_percent", "downgrade_percent", "elapsed_seconds"]
    st.dataframe(frame(view["policies"], value_columns).style.format(na_rep="—", precision=2),
                 hide_index=True, width="stretch")
    if report.get("format_version") == 2:
        st.caption("↓ Kleiner ist günstiger. ↑ Größer ist günstiger. — bedeutet fehlend oder nicht gültig, nicht Null. "
                   "Produktionsmittel benötigen vollständige reguläre Abschlüsse. Die Gesamtkosten berücksichtigen "
                   "dagegen auch vollständig erfasste Zeitlimit-Läufe mit dem festgelegten Abbruchzuschlag. "
                   "Bei technischen Fehlern oder fehlenden Fällen wird kein Gesamtmittel veröffentlicht.")
    else:
        st.caption("↓ Kleiner ist günstiger. ↑ Größer ist günstiger. — ist weder Null noch eine Netzausgabe. "
                   "Ein Gesamtkostenmittel wird nur bei vollständiger, regulär beendeter Testgruppe angezeigt. "
                   "Kosten-Streuung bezeichnet die Standardabweichung über die Simulations-Seeds.")
    ranking_metric = 'global_cost'
    if report.get('format_version') == 2:
        for row in view['policies']:
            if row.get('total_cost_statistics_valid'):
                ranking_metric = 'total_cost'
                break
    if ranking_metric == 'total_cost':
        ranking_valid = 'total_cost_statistics_valid'
    else:
        ranking_valid = 'statistics_valid'
    valid_policies = []
    for row in view["policies"]:
        if row.get(ranking_valid):
            valid_policies.append(row)
    if valid_policies:
        st.bar_chart(frame(valid_policies, ["control", ranking_metric]).set_index("Steuerung"),
                     horizontal=True)

    st.subheader("Ergebnisse je Simulations-Seed")
    metric_options = ["global_cost", "makespan", "total_tardiness", "total_transport_time",
                      "tool_change_time", "intact_percent", "scrap_percent", "downgrade_percent",
                      "rework_percent", "elapsed_seconds"]
    if report.get("format_version") == 2:
        metric_options = ["total_cost", *metric_options, "decisions", "voluntary_wait_count"]
    def metric_label(key):
        return LABELS[key]

    metric = st.selectbox("Kennzahl im Diagramm", options=metric_options,
                         format_func=metric_label)
    seed_frame = pd.DataFrame(view["per_seed"])
    if metric == 'total_cost':
        valid_column = 'total_cost_statistics_valid'
    else:
        valid_column = 'statistics_valid'
    available = seed_frame[seed_frame[valid_column]]
    if not available.empty:
        chart_frame = available.pivot(index="seed", columns="control", values=metric).reindex(seeds)
        st.bar_chart(chart_frame, stack=False)
    st.dataframe(frame(view["per_seed"], ["control", "seed", "expected_runs", "recorded_runs",
                 "completed_runs", "truncated_runs", "statistics_valid", *value_columns[1:]])
                 .style.format(na_rep="—", precision=2),
                 hide_index=True, width="stretch")
    if report.get("format_version") == 2:
        st.caption("Produktionsmittel je Seed erfordern vollständig reguläre Abschlüsse. "
                   "Gesamtkosten mit definierten Zeitlimit-Abzügen benötigen alle geplanten Wiederholungen "
                   "ohne technische Fehler. Teilweise verfügbare Ergebnisse sind kein Gesamtranking.")
    else:
        st.caption("Ein Seed-Mittel erscheint nur, wenn alle zugehörigen Wiederholungen regulär beendet sind. "
                   "Teilweise verfügbare Seed-Ergebnisse sind Diagnosewerte, kein Gesamtranking.")

    with st.expander("Alle bereits erfassten Einzelläufe", expanded=report.get("format_version") == 2):
        st.dataframe(frame(view["runs"]), hide_index=True, width="stretch")
        st.caption("Auch Kennzahlen abgebrochener Läufe bleiben hier sichtbar. "
                   "Ihre möglicherweise kleinen Kosten belegen keine erfolgreiche Produktion.")
    st.subheader("Ergebnisse herunterladen")
    st.download_button("Originalbericht (JSON)", raw, file_name=f"evaluation_{mode_file}.json",
                       mime="application/json")
    for name, rows in (("gesamtvergleich", view["policies"]), ("je_seed", view["per_seed"]),
                       ("einzellaeufe", view["runs"])):
        exported = []
        for row in rows:
            exported_row = dict(row)
            exported_row["nn_selection_mode"] = mode_code
            if "statistics_valid" in row:
                exported_row["statistics_reason"] = _statistics_reason(row, statistics_status)
            exported.append(exported_row)
        st.download_button(f"{name.replace('_', ' ').capitalize()} (CSV)",
                           records_csv(exported).encode("utf-8-sig"), file_name=f"{name}_{mode_file}.csv",
                           mime="text/csv", key=f"download_{name}")


def _render_start_controls(st, *, model_file=None, optimization_state=None, cpu_workers=2,
                           trained_model=None, global_weights=None):
    """Only an explicit click may launch a new, isolated evaluation."""
    from apps._internal import factory_catalog
    from apps._internal.comparison import comparison_jobs as comparison_controller
    from apps._internal.training import training_jobs as training_controller

    root = SOURCES_DIRECTORY.parent
    st.caption("Verglichen werden Zufallssteuerung, Standardheuristik, optimierte Heuristik und das fertige "
               "Monte-Carlo-Netz für die ausgewählte Fabrik. Die passenden Heuristikgewichte werden automatisch übernommen.")
    if model_file is None:
        st.info("Zuerst oben eine Fabrikkonfiguration auswählen.")
        return None
    try:
        jobs = comparison_controller.running_evaluations(project_root=root)
        trainings = training_controller.running_trainings(project_root=root)
        optimized_weights, weight_file = _automatic_optimization_weights(
            root, model_file, optimization_state, global_weights)
        if trained_model is None:
            trained_model = factory_catalog.find_trained_model(
                model_file, project_root=root, global_weights=global_weights)
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        st.error(f"Die Startbedingungen konnten nicht geprüft werden: {error}")
        st.button("Steuerungsvergleich", key="control_comparison_start", disabled=True)
        return None
    blocked = []
    for job in jobs:
        if job.get("blocks_start"):
            blocked.append(job)
    if blocked:
        for job in blocked:
            if job.get("status") == "active":
                st.warning(f"Eine Auswertung läuft bereits: {Path(job['directory']).name}. "
                           "Ein zweiter Start ist deshalb gesperrt.")
            else:
                st.warning("Der Prozessstatus einer Auswertung ist nicht sicher geklärt: "
                           f"{Path(job['directory']).name}. Ein zweiter Start ist deshalb gesperrt.")
        st.caption("Dieser Lauf läuft auf deinem Rechner im Hintergrund. Das Ansehen eines Berichts "
                   "hat ihn nicht gestartet. Hier wird kein laufender Prozess ungefragt beendet.")
    optimization_running = bool(optimization_state and optimization_state.get("running"))
    weights_missing = optimized_weights is None
    if optimization_running:
        st.info("Optimierte Heuristik: Optimierung läuft. Noch nicht bereit für den Vergleich.")
    elif weights_missing:
        st.info("Optimierte Heuristik: noch nicht fertig. Für den Vergleich fehlen optimierte Gewichte.")
    else:
        st.success("Optimierte Heuristik: bereit für den Vergleich.")
        if weight_file:
            st.caption("Die passenden optimierten Gewichte wurden aus dem gespeicherten Ergebnis geladen.")
    if trained_model is not None:
        trained_model = Path(trained_model).resolve()
        if not (trained_model / "manifest.json").is_file() or not (trained_model / "model.pt").is_file():
            st.error("Der geprüfte Netzstand ist nicht mehr vollständig vorhanden. Bitte die Ansicht aktualisieren.")
            trained_model = None
    if trainings:
        st.info("Neuronales Netz: Training läuft oder sein Status ist noch nicht geklärt. Noch nicht bereit für den Vergleich.")
    elif trained_model is None:
        st.info("Neuronales Netz: noch nicht fertig. Für den Vergleich fehlt ein passendes fertig trainiertes Netz.")
    else:
        st.success("Neuronales Netz: bereit für den Vergleich.")
    if optimization_running or weights_missing or trained_model is None or trainings:
        st.caption("Der Steuerungsvergleich wird erst freigegeben, wenn die Heuristikoptimierung "
                   "abgeschlossen und ein passendes fertiges Netz vorhanden ist.")
        st.button("Steuerungsvergleich", key="control_comparison_start", disabled=True)
        return None
    selected_models = [trained_model]
    modes = ("deterministic",)
    optimization_provenance = None
    if optimized_weights:
        optimization_provenance = optimized_weights.get("provenance")
    options = dict(project_root=root, model_file=model_file, optimized_weights=optimized_weights,
                   modes=modes, cpu_workers=cpu_workers,
                   optimization_provenance=optimization_provenance)
    try:
        plan = comparison_controller.build_comparison_plan(selected_models, **options)
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        st.error(f"Diese Auswertung kann nicht gestartet werden: {error}")
        st.button("Steuerungsvergleich", key="control_comparison_start", disabled=True)
        return None
    seeds = plan["test_seeds"]
    st.caption("Das fertige Netz entscheidet deterministisch mit seiner gespeicherten Aktionsmaske. "
               "Beim Vergleich wird nicht trainiert.")
    with st.expander("Vergleichsbedingungen und Laufdetails"):
        st.button("Laufstatus aktualisieren", key="control_comparison_refresh_jobs")
        for warning in plan.get("warnings", []):
            st.warning(warning)
        context = plan.get("artifact_context", {})
        weight_source = "Aktuelle Optimierung"
        if weight_file:
            weight_source = str(weight_file)
        st.json({"Fertiges Netz": str(trained_model / "model.pt"),
                 "Fabrik": plan.get("model_file"), "Test-Seeds": seeds,
                 "Heuristikgewichte": weight_source,
                 "Globale Bewertungsgewichte": context.get("global_weights"),
                 "Zeitreferenzen": context.get("baseline_reference_values"),
                 "Simulationszeitgrenze (h)": plan.get("simulated_time_limit_hours",
                                                        context.get("environment", {}).get("max_simulation_time")),
                 "CPU-Worker": cpu_workers, "CUDA-Worker": 1})
    if not weights_missing:
        st.caption(f"{plan['expected_runs']} Vergleichsläufe mit denselben Test-Seeds, Bewertungsgewichten "
                   "und Zeitgrenzen. Fortschritt und Ergebnisse erscheinen hier.")
    if st.button("Steuerungsvergleich", disabled=bool(blocked) or bool(trainings) or optimization_running or weights_missing,
                 type="primary",
                 key="control_comparison_start"):
        try:
            launched = comparison_controller.start_comparison(selected_models, **options)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            st.error(f"Auswertung nicht gestartet: {error}")
        else:
            report = Path(launched["report_file"])
            st.session_state["control_comparison_new_report_path"] = str(report)
            st.session_state["control_comparison_saved_report"] = str(report)
            st.session_state["control_comparison_started_notice"] = str(report.parent.name)
            st.rerun()
    notice = st.session_state.pop("control_comparison_started_notice", None)
    if notice:
        st.success(f"Auswertung ausdrücklich gestartet: {notice}. Die Ergebnisse erscheinen unten.")
    pending = st.session_state.get("control_comparison_new_report_path")
    if pending:
        return Path(pending)
    else:
        return None


def render_control_comparison(report_path: Path | None = None, *, model_file=None, optimization_state=None,
                              cpu_workers=2, trained_model=None, global_weights=None):
    """One interface: launches only on explicit click, never on report selection."""
    import pandas as pd
    import streamlit as st
    from apps._internal import factory_catalog

    if trained_model is None and model_file is not None:
        try:
            trained_model = factory_catalog.find_trained_model(
                model_file, project_root=SOURCES_DIRECTORY.parent,
                global_weights=global_weights)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            st.warning(f"Das passende Netz konnte noch nicht zugeordnet werden: {error}")
    new_report = _render_start_controls(st, model_file=model_file, optimization_state=optimization_state,
                                        cpu_workers=cpu_workers, trained_model=trained_model,
                                        global_weights=global_weights)
    history = _matching_report_paths(trained_model, model_file=model_file)
    requested = new_report or report_path
    if requested and (not requested.exists() or _belongs_to_model(requested, trained_model, model_file=model_file)):
        supplied = requested.resolve()
    elif history:
        supplied = history[0]
    else:
        factory_name = "selected_factory"
        if model_file:
            factory_name = Path(model_file).stem
        supplied = SOURCES_DIRECTORY.parent / "rl_runs/comparison" / factory_name / "evaluation.json"
    with st.expander("Gespeicherte Vergleiche für die ausgewählte Fabrik", expanded=False):
        options = []
        seen_paths = set()
        for path in [supplied] + history:
            if path not in seen_paths:
                options.append(str(path))
                seen_paths.add(path)
        if st.session_state.get("control_comparison_saved_report") not in options:
            st.session_state["control_comparison_saved_report"] = str(supplied)
        selected = st.selectbox("Gespeicherte Auswertung", options=options,
                                index=None, format_func=_report_option_label,
                                key="control_comparison_saved_report")
        st.button("Berichtsliste aktualisieren", key="control_comparison_refresh_list")
        selected_path = Path(selected)
    automatic = st.toggle("Automatisch alle 5 Sekunden aktualisieren", value=True,
                          key="control_comparison_auto_refresh")

    refresh_interval = None
    if automatic:
        refresh_interval = 5

    @st.fragment(run_every=refresh_interval)
    def results(path):
        if not path.exists():
            st.info("Noch kein passender Steuerungsvergleich gestartet. "
                    "Nach Gewichtsoptimierung und Netzprüfung auf ‚Steuerungsvergleich‘ klicken.")
            return
        if not _belongs_to_model(path, trained_model, model_file=model_file):
            st.warning("Dieser Bericht gehört nicht zur ausgewählten Fabrik und ihrem geprüften Netz und wird hier nicht angezeigt.")
            return
        _render_report(path, st, pd)

    results(selected_path)
