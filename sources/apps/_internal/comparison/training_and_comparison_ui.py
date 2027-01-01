"""Zeigt Netztraining und Steuerungsvergleich in der gemeinsamen Weboberfläche."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys


SOURCES_DIRECTORY = Path(__file__).resolve().parents[3]
if str(SOURCES_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCES_DIRECTORY))

from apps._internal.comparison.comparison_report import build_comparison_view
from apps._internal.comparison.comparison_progress import build_live_progress, read_log_tail
from apps._internal.worker_limits import logical_cpu_count, process_pool_worker_limit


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


def _visualization_busy(root):
    from apps._internal.visualization.visual_simulation_jobs import running_visualizations

    return any(job.get("blocks_start") for job in running_visualizations(project_root=root))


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


def _belongs_to_model(path, model_run_dir, *, model_file=None, deterministic=None):
    """Ein Bericht gehört genau zur ausgewählten Menge vollständiger Modellpfade."""
    if model_run_dir is None:
        return False
    if isinstance(model_run_dir, (str, Path)):
        model_run_dir = [model_run_dir]
    if not isinstance(model_run_dir, (list, tuple)) or not model_run_dir:
        return False
    if any(not isinstance(value, (str, Path)) for value in model_run_dir):
        return False
    selected = {Path(value).resolve() for value in model_run_dir}
    if len(selected) != len(model_run_dir):
        return False
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(report, dict):
            return False
        if deterministic is not None and report.get("deterministic") is not deterministic:
            return False
        if model_file is not None:
            from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

            expected = report.get("artifact_context", {}).get("model_sha256", report.get("model_sha256"))
            if not model_file_matches(model_file, expected):
                return False
        if report.get("format_version") == 2:
            neural = set()
            for spec in report.get("controllers", []):
                if spec.get("kind") == "monte_carlo":
                    if not isinstance(spec.get("run_dir"), str) or not spec["run_dir"]:
                        return False
                    neural.add(Path(spec["run_dir"]).resolve())
            if not neural:
                return False
            return neural == selected
        checkpoint = report.get("checkpoint")
        return len(selected) == 1 and isinstance(checkpoint, str) and Path(checkpoint).resolve().parent in selected
    except (OSError, UnicodeError, ValueError, TypeError, AttributeError):
        return False


def _matching_report_paths(model_run_dir, *, model_file=None, deterministic=None):
    root = SOURCES_DIRECTORY.parent / "rl_runs/comparison"
    paths = []
    for path in root.glob("*/evaluation.json"):
        if _belongs_to_model(path, model_run_dir, model_file=model_file, deterministic=deterministic):
            paths.append(path.resolve())

    def newest_first(path):
        try:
            return -path.stat().st_mtime, str(path)
        except OSError:
            return float("inf"), str(path)

    paths.sort(key=newest_first)
    return paths


def _seed_values(text):
    """Akzeptiert beispielsweise '1-30' oder '41, 42'."""
    seeds = []
    for entry in text.replace("–", "-").replace(",", " ").split():
        if "-" in entry:
            start, end = entry.split("-", 1)
            start, end = int(start), int(end)
            if start < 0 or end < start or end - start > 10000:
                raise ValueError("Ungültiger Seed-Bereich.")
            seeds.extend(range(start, end + 1))
        else:
            seeds.append(int(entry))
    return seeds


def _new_training_form(model_file, st, defaults, blocked):
    settings = dict(defaults)
    factory = str(Path(model_file).resolve())
    factory_hash = hashlib.sha256(factory.encode("utf-8")).hexdigest()[:16]
    prefix = "training_form_" + factory_hash + "_"

    def initial_value(key, default):
        # A restored session value must not compete with an explicit default.
        return None if prefix + key in st.session_state else default

    # Unlike a form, ordinary inputs send edits before navigation can hide them.
    # The explicit start button below remains the only training trigger.
    with st.container():
        basic, learning, reward, seeds = st.tabs(["Grundeinstellungen", "Lernen", "Belohnung", "Seeds"])
        with basic:
            name = st.text_input("Name des neuen Modells", value=initial_value("name", Path(model_file).stem + "_mc"), key=prefix + "name", disabled=blocked)
            first, second = st.columns(2)
            settings["episodes"] = first.number_input("Trainingsepisoden", min_value=1, value=initial_value("episodes", int(defaults["episodes"])), step=100, key=prefix + "episodes", disabled=blocked)
            settings["workers"] = second.number_input("Maximale Simulations-Worker", min_value=1, max_value=logical_cpu_count(), value=initial_value("workers", min(int(defaults["workers"]), logical_cpu_count())), help="Obergrenze aus der logischen CPU-Anzahl dieses Rechners. Tatsächlich höchstens so viele wie Episoden pro Lernphase und noch fehlende Episoden.", key=prefix + "workers", disabled=blocked)
            st.caption("Ein neues Training speichert ein eigenes Modell. Vorhandene Netze bleiben erhalten.")
        with learning:
            first, second = st.columns(2)
            settings["learning_rate"] = first.number_input("Lernrate", min_value=0.00000001, value=initial_value("learning_rate", float(defaults["learning_rate"])), step=0.00001, format="%.8f", help="Bestimmt die Stärke der Gewichtsänderungen durch Adam.", key=prefix + "learning_rate", disabled=blocked)
            settings["batch_size"] = second.number_input("Minibatchgröße", min_value=1, value=initial_value("batch_size", int(defaults["batch_size"])), help="Entscheidungseinträge pro Gewichtsupdate, nicht Episoden.", key=prefix + "batch_size", disabled=blocked)
            settings["episodes_per_update"] = first.number_input("Episoden pro Lernphase", min_value=1, value=initial_value("episodes_per_update", int(defaults["episodes_per_update"])), key=prefix + "episodes_per_update", disabled=blocked)
            settings["gamma"] = second.number_input("Gamma", min_value=0.0, max_value=1.0, value=initial_value("gamma", float(defaults["gamma"])), step=0.01, help="1 wertet spätere Belohnungen nicht ab; kleinere Werte schwächen ihren Einfluss pro Entscheidungsschritt.", key=prefix + "gamma", disabled=blocked)
            first, second = st.columns(2)
            settings["development_every"] = first.number_input("Entwicklungsprüfung alle N Episoden", min_value=1, value=initial_value("development_every", int(defaults["development_every"])), key=prefix + "development_every", disabled=blocked)
            settings["checkpoint_every"] = second.number_input("Trainingsstand alle N Lernphasen sichern", min_value=1, value=initial_value("checkpoint_every", int(defaults["checkpoint_every"])), key=prefix + "checkpoint_every", disabled=blocked)
        with reward:
            first, second = st.columns(2)
            settings["unfinished_job_weight"] = first.number_input("Zuschlag für den unfertigen Jobanteil", min_value=0.0, value=initial_value("unfinished_job_weight", float(defaults["unfinished_job_weight"])), step=1.0, key=prefix + "unfinished_job_weight", disabled=blocked)
            settings["time_limit_penalty"] = second.number_input("Zuschlag bei Simulationszeitlimit", min_value=0.0, value=initial_value("time_limit_penalty", float(defaults["time_limit_penalty"])), step=1.0, key=prefix + "time_limit_penalty", disabled=blocked)
            st.caption("Trainingskosten = Produktionskosten + Zuschlag × unfertiger Jobanteil + Zeitlimit-Zuschlag (nur bei Abbruch). Reward = 1 / (1 + Trainingskosten).")
        with seeds:
            settings["seed"] = st.number_input("Trainings-Seed", min_value=0, max_value=2**32 - 1, value=initial_value("seed", int(defaults["seed"])), key=prefix + "seed", disabled=blocked)
            seed_text = {}
            for key, label in (("train_seeds", "Trainings-Seeds"), ("baseline_seeds", "Heuristik-Seeds für Referenzen und Zeitgrenze"), ("development_seeds", "Entwicklungs-Seeds für Zwischenprüfungen"), ("evaluation_seeds", "Zurückgehaltene Test-Seeds für den Endvergleich")):
                seed_text[key] = st.text_input(label, value=initial_value(key, ", ".join(map(str, defaults[key]))), help="Einzelwerte oder Bereiche, zum Beispiel 1-30 oder 41, 42.", key=prefix + key, disabled=blocked)
            st.caption("Die vier Simulations-Seed-Gruppen müssen getrennt bleiben. Der Trainings-Seed steuert dagegen den Zufall des Lernprogramms.")
        start = st.button("Neues Netz trainieren", key="training_start_" + factory_hash, type="primary", disabled=blocked)
    if not start:
        return None
    try:
        for key, value in seed_text.items():
            settings[key] = _seed_values(value)
    except ValueError as error:
        st.error(f"Seeds nicht gültig: {error}")
        return None
    return name, settings


def _training_chart_data(directory, secured_episodes):
    """Liest nur vorhandene Protokolle; startet keine Auswertung."""
    directory = Path(directory)
    episodes = []
    try:
        lines = (directory / "episodes.jsonl").read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and type(row.get("episode")) is int and 0 < row["episode"] <= secured_episodes:
            episodes.append(row)
    checks = []
    for path in sorted(directory.glob("development_*_deterministic.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8-sig"))
            count = report.get("development", {}).get("episodes")
            if report.get("status") != "finished" or type(count) is not int or count > secured_episodes:
                continue
            for run in report.get("runs", []):
                cost = run.get("global_cost")
                complete = run.get("cost_complete") is True and not run.get("truncated")
                if not complete or not isinstance(cost, (int, float)) or not math.isfinite(cost):
                    cost = None
                checks.append({"Episode": count, "Seed": str(run["seed"]), "Kosten": cost,
                               "Zeitlimit": int(bool(run.get("truncated")))})
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
    return episodes, checks


def _render_training_charts(directory, st, secured_episodes):
    import pandas as pd

    episodes, checks = _training_chart_data(directory, secured_episodes)
    if episodes:
        frame = pd.DataFrame(episodes).set_index("episode")
        left, right = st.columns(2)
        if "training_return" in frame:
            reward = pd.DataFrame({"Episode": frame["training_return"], "Mittelwert (20 Episoden)": frame["training_return"].rolling(20, min_periods=1).mean()})
            left.markdown("**Trainingsreward ↑**")
            left.line_chart(reward)
        if "global_cost" in frame:
            cost = frame["global_cost"].copy()
            cost[frame["status"] != "completed"] = float("nan")
            right.markdown("**Produktionskosten regulär beendeter Episoden ↓**")
            right.line_chart(cost)
        if "completed_jobs" in frame and "unfinished_jobs" in frame:
            st.markdown("**Fertige und unfertige Jobs je Episode**")
            st.line_chart(frame[["completed_jobs", "unfinished_jobs"]].rename(columns={"completed_jobs": "Fertig", "unfinished_jobs": "Unfertig"}))
        st.caption(f"{sum(row.get('status') == 'limit' for row in episodes)} Zeitlimit-Abbrüche in den gesicherten Trainingsepisoden.")
    else:
        st.info("Lernkurven erscheinen nach der ersten gesicherten Lernphase.")
    st.markdown("**Entwicklungsprüfungen – deterministisch, ohne Lernen**")
    if checks:
        frame = pd.DataFrame(checks)
        values = frame.pivot(index="Episode", columns="Seed", values="Kosten")
        if values.notna().any().any():
            st.line_chart(values)
        st.caption("Globale Produktionskosten je Entwicklungs-Seed; Zeitlimit-Läufe erhalten keinen Kostenwert in dieser Kurve.")
        st.dataframe(frame.rename(columns={"Episode": "Gelernte Episoden", "Seed": "Simulations-Seed", "Kosten": "Globale Kosten ↓"}), hide_index=True, width="stretch")
    else:
        st.caption("Noch keine abgeschlossene Entwicklungsprüfung gespeichert.")
    st.caption("Die zurückgehaltenen Test-Seeds werden erst beim abschließenden Steuerungsvergleich verwendet.")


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
    st.progress(min(1.0, completed / total), text=f"{completed} von {total} Episoden gelernt und gesichert")
    first, second, third = st.columns(3)
    first.metric("Gesicherte Episoden", completed)
    second.metric("Verbleibende Episoden", max(0, total - completed))
    third.metric("Reale Laufzeit (min)", f"{job.get('elapsed_seconds', 0) / 60:.1f}")
    if status == "finished":
        st.success("Training abgeschlossen. Das neue Netz kann für den Vergleich ausgewählt werden.")
    elif status == "paused":
        st.info("Training unterbrochen. Der gesicherte Stand kann fortgesetzt werden.")
    elif status in ("failed", "unverified", "cleanup_uncertain"):
        st.error(job.get("detail") or "Das Training ist fehlgeschlagen oder sein Prozessstatus ist unklar.")
    elif status == "stopping" or job.get("stop_requested"):
        st.info(job.get("phase") or "Training wird gestoppt. Die letzte vollständige Sicherung bleibt erhalten.")
    else:
        st.info("Training läuft · " + str(job.get("phase") or "Vorbereitung"))
    if job.get("error"):
        st.error(str(job["error"]))
    if status != "finished":
        with st.expander("Trainingsprotokoll", expanded=False):
            st.code("\n".join(str(job.get("log_tail") or "Noch keine Protokollmeldungen.").splitlines()[-15:]), language=None)
            if job.get("stderr_tail"):
                st.code(str(job["stderr_tail"]), language=None)
    _render_training_charts(job["output_dir"], st, completed)
    key = "training_stage_last_status_" + str(job_directory)
    previous = st.session_state.get(key)
    st.session_state[key] = status
    if previous in ("starting", "running", "active", "stopping") and not job.get("blocks_start"):
        st.rerun()


def _training_resume_controls(st, selected, model_file, *, blocked=False, job=None):
    from apps._internal.training import training_jobs

    root = SOURCES_DIRECTORY.parent
    if _training_result_row(selected, job)["Status"] == "Abgeschlossen":
        return
    if job is not None and job.get("blocks_start"):
        return
    try:
        status = training_jobs.training_resume_status(selected, project_root=root)
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        status = {"can_resume": False, "can_restart": False, "reason": str(error)}
    if not status.get("can_resume") and not status.get("can_restart"):
        st.warning("Training nicht fortsetzbar: " + str(status.get("reason") or "Keine gültige Trainingssicherung vorhanden."))
        return
    if blocked:
        st.warning("Fortsetzen derzeit gesperrt: Ein anderer Rechenauftrag läuft oder sein Prozessstatus ist ungeklärt.")
    resume = False
    if status.get("can_resume"):
        resume = st.button("Training fortsetzen", type="primary", key="training_result_resume", disabled=blocked)
    restart = False
    if status.get("can_restart"):
        if not blocked:
            st.caption(status.get("restart_reason") or status.get("reason"))
        restart = st.button("Training erneut starten", type="primary", key="training_result_restart", disabled=blocked)
    elif status.get("reason") and not blocked:
        st.caption(status["reason"])
    if (resume or restart) and not blocked:
        try:
            if resume:
                launched = training_jobs.resume_training(status["job_directory"], project_root=root)
            else:
                launched = training_jobs.restart_training(selected, project_root=root)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            st.error(f"Training nicht gestartet: {error}")
        else:
            st.session_state["training_results_selection_" + str(Path(model_file).resolve())] = launched["output_dir"]
            st.rerun()


def _training_result_row(output_dir, job):
    """Ein Episodenziel allein ist noch kein bestätigter Trainingsabschluss."""
    if job is not None:
        episodes = job.get("episodes_safe", job.get("episodes"))
        total = job.get("total_episodes")
        state = job.get("status")
        finished = state == "finished" and not job.get("blocks_start")
        elapsed = job.get("elapsed_seconds")
    else:
        # Diese Ordner stammen ausschließlich aus der geprüften Modellliste.
        try:
            path = Path(output_dir)
            report = json.loads((path / "training_report.json").read_text(encoding="utf-8-sig"))
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8-sig"))
            episodes = report.get("episodes")
            total = manifest.get("requested_episodes", report.get("requested_episodes"))
            finished = (report.get("status") == "finished" and type(episodes) is int
                        and type(total) is int and total > 0 and episodes >= total)
            state = "finished" if finished else "unverified"
            elapsed = report.get("total_elapsed_seconds", report.get("elapsed_seconds"))
        except (OSError, ValueError, TypeError, AttributeError):
            episodes, total, elapsed, state, finished = None, None, None, "unverified", False
    labels = {"finished": "Fertig", "starting": "Vorbereitung", "running": "Läuft", "active": "Läuft",
              "stopping": "Wird pausiert", "paused": "Pausiert", "interrupted": "Unterbrochen",
              "failed": "Fehlgeschlagen", "unverified": "Prozessstatus ungeklärt", "cleanup_uncertain": "Bereinigung ungeklärt"}
    minutes = None
    if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) and math.isfinite(elapsed) and elapsed >= 0:
        minutes = elapsed / 60
    return {"Training": Path(output_dir).name, "Status": "Abgeschlossen" if finished else "Zwischenstand",
            "Gesicherte Episoden": episodes, "Episodenziel": total,
            "Zustand": labels.get(state, "Ungeklärt"),
            "Laufzeit (min)": minutes}


def _training_result_history(history):
    """Fasst nur ausdrücklich verknüpfte, ungelernte Alt-Versuche zusammen."""
    def absolute_path(value):
        if not isinstance(value, (str, Path)) or not str(value):
            return None
        try:
            path = Path(value)
            return path.resolve() if path.is_absolute() else None
        except (OSError, ValueError, RuntimeError):
            return None

    by_directory = {}
    for output, job in history.items():
        if not isinstance(job, dict):
            continue
        directory = absolute_path(job.get("directory"))
        if directory is not None:
            by_directory.setdefault(directory, []).append((output, job))

    successors = {}
    for output, job in history.items():
        if not isinstance(job, dict):
            continue
        predecessor = absolute_path(job.get("restarted_from"))
        matches = by_directory.get(predecessor, [])
        if len(matches) != 1:
            continue
        previous_output, previous = matches[0]
        episodes = previous.get("episodes_safe", previous.get("episodes"))
        digest = job.get("model_sha256")
        settings, weights = job.get("settings"), job.get("global_weights")
        if (previous_output == output or type(episodes) is not int or episodes != 0
                or previous.get("blocks_start")
                or previous.get("status") not in ("failed", "paused", "interrupted")
                or previous.get("execution_status") == "finished"
                or previous.get("resumable") or previous.get("checkpoint_file")
                or not isinstance(digest, str) or not digest
                or previous.get("model_sha256") != digest
                or absolute_path(job.get("model_file")) is None
                or absolute_path(job.get("model_file")) != absolute_path(previous.get("model_file"))
                or not isinstance(settings, dict) or not settings or previous.get("settings") != settings
                or not isinstance(weights, dict) or not weights or previous.get("global_weights") != weights):
            continue
        successors.setdefault(previous_output, []).append(output)

    # Mehrdeutige oder zyklische Verknüpfungen bleiben vollständig sichtbar.
    redirects = {path: values[0] for path, values in successors.items() if len(values) == 1}
    aliases = {}
    for original in redirects:
        current, visited = original, set()
        while current in redirects:
            if current in visited:
                break
            visited.add(current)
            current = redirects[current]
        else:
            aliases[original] = current
    return {path: job for path, job in history.items() if path not in aliases}, aliases


def _training_result_selection(st, model_file, history):
    """Nur eine angehakte Tabellenzeile öffnet die Trainingsdetails."""
    import pandas as pd

    history, aliases = _training_result_history(history)
    factory = str(Path(model_file).resolve())
    view_key = "training_results_view_" + hashlib.sha256(factory.encode("utf-8")).hexdigest()[:16]
    view = dict(st.session_state.get(view_key) or {})
    pending_key = "training_results_selection_" + factory
    if pending_key in st.session_state:
        pending = st.session_state.pop(pending_key)
        pending = aliases.get(pending, pending)
        view = {"path": pending if pending in history else None, "generation": view.get("generation", 0) + 1}
    elif view.get("path") in aliases:
        view = {"path": aliases[view["path"]], "generation": view.get("generation", 0) + 1}
    paths = list(history)
    if not paths:
        view["path"] = None
        st.session_state[view_key] = view
        st.info("Für diese Fabrik sind noch keine Trainingsergebnisse gespeichert.")
        return None
    rows = [_training_result_row(path, history[path]) for path in paths]
    identity = factory + "\0" + "\0".join(paths) + "\0" + str(view.get("generation", 0))
    key = "training_results_table_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    defaults = [index for index, path in enumerate(paths) if path == view.get("path")]
    selection = st.dataframe(pd.DataFrame(rows).style.format(
        {"Gesicherte Episoden": "{:.0f}", "Episodenziel": "{:.0f}", "Laufzeit (min)": "{:.2f}"}, na_rep="—"),
        hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key=key,
        selection_default={"selection": {"rows": defaults}})
    st.caption("Häkchen setzen: Trainingsdetails anzeigen. Häkchen entfernen: Anzeige leeren. Gespeicherte Dateien bleiben erhalten.")
    selected = None
    if selection.selection.rows:
        index = selection.selection.rows[0]
        if type(index) is int and 0 <= index < len(paths):
            selected = paths[index]
    view["path"] = selected
    st.session_state[view_key] = view
    return selected


def render_training_stage(model_file, *, optimization_state=None, cpu_workers=2, global_weights=None):
    """Neue Läufe und Fortsetzungen starten ausschließlich per Klick."""
    import streamlit as st
    from apps._internal import factory_catalog
    from apps._internal.comparison import comparison_jobs as comparison_controller
    from apps._internal.training import training_jobs as training_controller
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

    with st.container(border=True):
        st.header("3 · Passendes neuronales Netz")
        root = SOURCES_DIRECTORY.parent
        try:
            models = factory_catalog.list_trained_models(model_file, project_root=root, global_weights=global_weights)
            jobs = training_controller.training_jobs(project_root=root)
            comparison_busy = any(job.get("blocks_start") for job in comparison_controller.running_evaluations(project_root=root))
            visualization_busy = _visualization_busy(root)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            st.error(f"Die Trainingsbedingungen konnten nicht geprüft werden: {error}")
            return None
        matching = []
        for job in jobs:
            if job.get("model_file") and Path(job["model_file"]).resolve() == Path(model_file).resolve():
                if not job.get("model_sha256") or model_file_matches(model_file, job["model_sha256"]):
                    matching.append(job)
        busy = any(job.get("blocks_start") for job in jobs)
        optimization_running = bool(optimization_state and optimization_state.get("running"))
        blocked = busy or comparison_busy or optimization_running or visualization_busy
        if blocked:
            st.info("Eine Berechnung läuft oder ihr Prozessstatus ist unklar. Neue Trainingsstarts sind gesperrt.")
        if models:
            st.success(f"{len(models)} passendes fertiges Netz vorhanden." if len(models) == 1 else f"{len(models)} passende fertige Netze vorhanden.")
        factory = str(Path(model_file).resolve())
        choice_prefix = "training_choice_" + hashlib.sha256(factory.encode("utf-8")).hexdigest()[:16] + "_"
        task_index = None if choice_prefix + "task" in st.session_state else 0
        action = st.radio("Trainingsaufgabe", ["Neues Netz trainieren", "Training fortsetzen"],
                          index=task_index, key=choice_prefix + "task", horizontal=True, disabled=blocked)
        if action == "Neues Netz trainieren":
            defaults = training_controller.default_training_settings()
            request = _new_training_form(model_file, st, defaults, blocked)
            if request is not None:
                name, settings = request
                try:
                    launched = training_controller.start_training(model_file, project_root=root, settings=settings,
                        workers=settings["workers"], model_name=name, global_weights=global_weights,
                        allow_retraining=True)
                except (OSError, ValueError, TypeError, RuntimeError) as error:
                    st.error(f"Training nicht gestartet: {error}")
                else:
                    st.session_state["training_stage_job_directory"] = launched["directory"]
                    st.session_state["training_results_selection_" + str(Path(model_file).resolve())] = launched["output_dir"]
                    st.rerun()
        else:
            resumable = [job for job in matching if job.get("resumable")]
            if resumable:
                by_directory = {job["directory"]: job for job in resumable}
                directory_key = choice_prefix + "rundirectory"
                if directory_key in st.session_state and st.session_state[directory_key] not in by_directory:
                    del st.session_state[directory_key]
                def resume_label(directory):
                    job = by_directory[directory]
                    return f"{Path(job['output_dir']).name} · {job['episodes']} / {job['total_episodes']} Episoden"
                directory = st.selectbox("Unterbrochenes Training", list(by_directory),
                                         index=None if directory_key in st.session_state else 0,
                                         key=directory_key, format_func=resume_label, disabled=blocked)
                st.caption("Fortsetzen übernimmt Gewichte, Optimierer, Lernbaseline, Einstellungen und gesicherten Episodenstand.")
                if st.button("Training fortsetzen", key="training_resume", type="primary", disabled=blocked):
                    try:
                        launched = training_controller.resume_training(directory, project_root=root)
                    except (OSError, ValueError, TypeError, RuntimeError) as error:
                        st.error(f"Training nicht fortgesetzt: {error}")
                    else:
                        st.session_state["training_stage_job_directory"] = launched["directory"]
                        st.session_state["training_results_selection_" + str(Path(model_file).resolve())] = launched["output_dir"]
                        st.rerun()
            else:
                st.info("Für diese Fabrik ist derzeit kein Training fortsetzbar. Vorhandene Zwischenstände und ihre Sperrgründe stehen unter „Trainingsergebnisse“.")
    @st.fragment(run_every=5)
    def training_results():
        with st.container(border=True):
            st.header("4 · Trainingsergebnisse")
            try:
                current_jobs = training_controller.training_jobs(project_root=root)
                current_models = factory_catalog.list_trained_models(model_file, project_root=root, global_weights=global_weights)
                current_blocked = any(job.get("blocks_start") for job in current_jobs)
                current_blocked = current_blocked or bool(optimization_state and optimization_state.get("running"))
                current_blocked = current_blocked or any(job.get("blocks_start") for job in comparison_controller.running_evaluations(project_root=root))
                current_blocked = current_blocked or _visualization_busy(root)
            except (OSError, ValueError, TypeError, RuntimeError) as error:
                st.error(f"Die Trainingsergebnisse sind nicht lesbar: {error}")
                return
            if current_blocked != blocked:
                st.rerun()
            history = {}
            for job in current_jobs:
                if (job.get("output_dir") and job.get("model_file")
                        and Path(job["model_file"]).resolve() == Path(model_file).resolve()
                        and (not job.get("model_sha256") or model_file_matches(model_file, job["model_sha256"]))):
                    history[job["output_dir"]] = job
            for path in current_models:
                history.setdefault(str(path), None)
            selected = _training_result_selection(st, model_file, history)
            if selected is not None:
                _training_resume_controls(st, selected, model_file, blocked=current_blocked, job=history[selected])
            if selected is None:
                return
            job = history[selected]
            if job is not None:
                _render_training_progress(job["directory"], st)
            else:
                try:
                    report = json.loads((Path(selected) / "training_report.json").read_text(encoding="utf-8-sig"))
                    completed = report.get("episodes", 0)
                except (OSError, ValueError, TypeError):
                    completed = 0
                st.caption(f"Gespeichertes Training: {completed} gelernte Episoden.")
                _render_training_charts(selected, st, completed)
    training_results()
    if models:
        return models[0]
    return None


def _selection_mode(report):
    if report.get("format_version") == 2:
        modes = set()
        for item in report.get("controllers", []):
            if item.get("kind") == "monte_carlo":
                modes.add(item.get("deterministic"))
        if not modes:
            return "Kein Netz", "not_applicable", "ohne_netz"
        if modes == {True, False}:
            return "Beide, getrennt ausgewertet", "mixed", "getrennte_netzmodi"
    if report.get("deterministic") is True:
        return "Deterministisch", "deterministic", "deterministisch"
    if report.get("deterministic") is False:
        return "Stochastisch", "stochastic", "stochastisch"
    return "Nicht angegeben", "unspecified", "auswahlmodus_unbekannt"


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
    if (report.get("status") == "finished" and not report.get("interrupted")
            and live.get("status") not in ("failed", "incomplete")):
        return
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
    try:
        raw = report_path.read_bytes()
        report = json.loads(raw.decode("utf-8-sig"))
        view = build_comparison_view(report)
    except FileNotFoundError:
        st.info("Die Auswertung hat noch keine Berichtsdatei geschrieben. Später aktualisieren.")
        st.stop()
    except (OSError, UnicodeError, ValueError, TypeError, KeyError) as error:
        st.warning("Der Bericht ist gerade nicht lesbar oder noch unvollständig geschrieben. "
                   "Bitte erneut aktualisieren. Es werden keine Ersatzwerte erfunden.")
        st.code(str(error))
        st.stop()

    if report.get("phase") == "reference_calibration":
        preparation = report.get("reference_calibration") or {}
        reference_settings = report.get("reference_preparation") or {}
        expected = preparation.get("expected_runs", len(reference_settings.get("seeds") or []))
        completed = preparation.get("completed_runs", 0)
        st.subheader("Gemeinsame Bewertung vorbereiten")
        if report.get("error"):
            st.error("Die Referenzläufe konnten nicht vollständig abgeschlossen werden.")
            st.json(report["error"])
        elif report.get("interrupted"):
            st.info("Die Vorbereitung wurde gestoppt. Gesicherte Referenzläufe bleiben erhalten.")
        else:
            st.info("Die Standardheuristik liefert die festen Zeitreferenzen dieser Fabrik. "
                    "Danach beginnen die ausgewählten Testläufe.")
        if type(expected) is int and expected > 0 and type(completed) is int:
            st.progress(min(1.0, max(0.0, completed / expected)),
                        text=f"{completed} von {expected} Referenzläufen erfasst")
        st.caption("Referenzläufe zählen nicht als Vergleichsergebnisse.")
        return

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
    mode_name = _selection_mode(report)[0]
    st.markdown(f"**Netz-Auswahlmodus: {mode_name}**")
    if view["status"] == "in_progress" and not interrupted:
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

    seeds = view["test_seeds"]
    st.write(f"Simulations-Seeds: {', '.join(map(str, seeds))}.")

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


def _comparison_selection(st, model_file, optimization_state, global_weights):
    """Wählt Teilnehmer; das Lesen gespeicherter Varianten startet keine Simulation."""
    from apps._internal import factory_catalog
    from apps._internal.comparison import comparison_jobs
    from apps._internal.optimization.optimization_export import list_optimization_results
    from apps._internal.training import training_jobs

    root = SOURCES_DIRECTORY.parent
    factory = str(Path(model_file).resolve())
    st.caption(f"Steuerungen für die gewählte Fabrik: {Path(model_file).name}")
    models = factory_catalog.list_trained_models(model_file, project_root=root,
                                                global_weights=global_weights)
    heuristics = []
    for result in list_optimization_results(model_file, project_root=root, global_weights=global_weights):
        if result["status"] != "finished":
            continue
        try:
            comparison_jobs._optimized_payload(result["payload"])
        except (ValueError, TypeError, KeyError):
            continue
        heuristics.append(result["report_file"])
    model_options = list(map(str, models))
    jobs = comparison_jobs.running_evaluations(project_root=root)
    trainings = training_jobs.running_trainings(project_root=root)
    locked = bool(optimization_state and optimization_state.get("running"))
    locked = locked or bool(trainings) or any(job.get("blocks_start") for job in jobs)
    locked = locked or _visualization_busy(root)
    base_key = "comparison_controls_" + factory
    heuristic_key = "comparison_heuristics_" + factory
    model_key = "comparison_models_" + factory
    # Nach Neuladen bleibt die tatsächliche Gruppe eines laufenden Auftrags sichtbar.
    for job in jobs:
        if not job.get("blocks_start") or not job.get("model_file"):
            continue
        if Path(job["model_file"]).resolve() != Path(model_file).resolve():
            continue
        try:
            plan = json.loads((Path(job["directory"]) / "plan.json").read_text(encoding="utf-8-sig"))
            st.session_state[base_key] = [item["id"] for item in plan.get("controllers", [])
                                          if item["id"] in ("random", "heuristic_default")]
            st.session_state[heuristic_key] = plan.get("optimized_runs") or []
            st.session_state[model_key] = plan.get("run_dirs") or []
        except (OSError, ValueError, TypeError, KeyError):
            pass
        if job.get("report_file"):
            st.session_state["control_comparison_new_report_path"] = job["report_file"]
            st.session_state["control_comparison_auto_view_report"] = job["report_file"]
            st.session_state["control_comparison_auto_view_factory"] = factory
        break
    if base_key not in st.session_state:
        st.session_state[base_key] = ["random", "heuristic_default"]
    if heuristic_key not in st.session_state:
        st.session_state[heuristic_key] = heuristics[:1]
    if model_key not in st.session_state:
        st.session_state[model_key] = model_options[:1]
    labels = {"random": "Zufallssteuerung", "heuristic_default": "Standardheuristik"}
    base = st.multiselect("Steuerungen", list(labels), format_func=labels.get,
                          key=base_key, disabled=locked)

    def variants(label, choices, key, *, report=False):
        unavailable = [value for value in st.session_state[key] if value not in choices]
        def name(value):
            path = Path(value)
            title = path.parent.name if report else path.name
            if value in unavailable:
                return title + " (nicht mehr verfügbar)"
            same_name = [item for item in choices
                         if (Path(item).parent.name if report else Path(item).name) == title]
            if len(same_name) > 1:
                try:
                    return str((path.parent if report else path).relative_to(root))
                except ValueError:
                    return str(path.parent if report else path)
            return title
        selected = st.multiselect(label, choices + unavailable, format_func=name, key=key,
                                   disabled=locked or not (choices or unavailable))
        return selected, any(value in unavailable for value in selected)

    optimized, missing_heuristic = variants("Optimierte Heuristiken", heuristics, heuristic_key, report=True)
    selected_models, missing_model = variants("Gespeicherte Netze für den Steuerungsvergleich", model_options, model_key)
    if not model_options:
        st.caption("Für diese Fabrik ist kein abgeschlossenes Netz verfügbar. "
                   "Ein Vergleich von Zufallssteuerung und Heuristiken ist trotzdem möglich.")
    return {"base_controllers": base, "optimized_runs": optimized,
            "run_dirs": selected_models,
            "reference_run_dir": None,
            "invalid": missing_heuristic or missing_model}


def _render_start_controls(st, *, model_file=None, optimization_state=None, cpu_workers=2,
                           selection=None):
    """Only an explicit click may launch a new, isolated evaluation."""
    from apps._internal.comparison import comparison_jobs as comparison_controller
    from apps._internal.training import training_jobs as training_controller

    root = SOURCES_DIRECTORY.parent
    if model_file is None:
        st.info("Zuerst auf Seite 1 eine Fabrikkonfiguration auswählen.")
        return None
    try:
        jobs = comparison_controller.running_evaluations(project_root=root)
        trainings = training_controller.running_trainings(project_root=root)
        visualization_busy = _visualization_busy(root)
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        st.error(f"Die Startbedingungen konnten nicht geprüft werden: {error}")
        st.button("Vergleich starten", key="control_comparison_start", type="primary", disabled=True)
        return None
    blocked = []
    for job in jobs:
        if job.get("blocks_start"):
            blocked.append(job)
    was_blocked = st.session_state.get("control_comparison_was_blocked", False)
    st.session_state["control_comparison_was_blocked"] = bool(blocked) or visualization_busy
    if was_blocked != (bool(blocked) or visualization_busy):
        st.rerun()
    if blocked:
        for job in blocked:
            if job.get("status") == "active":
                st.warning(f"Eine Auswertung läuft bereits: {Path(job['directory']).name}. "
                           "Ein zweiter Start ist deshalb gesperrt.")
            else:
                st.warning("Der Prozessstatus einer Auswertung ist nicht sicher geklärt: "
                           f"{Path(job['directory']).name}. Ein zweiter Start ist deshalb gesperrt.")
    optimization_running = bool(optimization_state and optimization_state.get("running"))
    worker_limit = process_pool_worker_limit()
    cpu_workers = st.number_input("CPU-Worker im Steuerungsvergleich", min_value=1,
                                 max_value=worker_limit,
                                 value=None if "comparison_cpu_workers" in st.session_state else min(max(1, int(cpu_workers)), worker_limit),
                                 help="Obergrenze aus der CPU-Anzahl dieses Rechners und technischen Grenzen des Prozesspools.",
                                 key="comparison_cpu_workers",
                                 disabled=bool(blocked) or bool(trainings) or optimization_running or visualization_busy)
    selection = selection or {}
    selected_models = sorted(selection.get("run_dirs") or [])
    base = selection.get("base_controllers") or []
    optimized = selection.get("optimized_runs") or []
    count = len(selected_models) + len(base) + len(optimized)
    invalid = selection.get("invalid", False)
    if invalid:
        st.error("Eine ausgewählte Variante ist nicht mehr verfügbar oder passt nicht zur Fabrik. Diese Variante aus der Auswahl entfernen.")
    elif count < 2:
        st.info("Mindestens zwei Steuerungen auswählen. Auch mehrere Heuristik-Ergebnisse oder mehrere Netze sind möglich.")
    if optimization_running or trainings or visualization_busy:
        st.info("Ein anderer Auftrag läuft oder sein Status ist noch nicht geklärt. Der Vergleich bleibt gesperrt.")
    if optimization_running or trainings or blocked or visualization_busy or invalid or count < 2:
        st.button("Vergleich starten", key="control_comparison_start", type="primary", disabled=True)
        return None
    options = dict(project_root=root, model_file=model_file, base_controllers=base,
                   optimized_runs=optimized, modes=("deterministic",), cpu_workers=cpu_workers,
                   reference_run_dir=selection.get("reference_run_dir"))
    try:
        plan = comparison_controller.build_comparison_plan(selected_models, **options)
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        st.error(f"Diese Auswertung kann nicht gestartet werden: {error}")
        st.button("Vergleich starten", key="control_comparison_start", type="primary", disabled=True)
        return None
    st.caption(f"{count} Steuerungen · Test-Seeds: {', '.join(map(str, plan['test_seeds']))} · "
               f"{plan['expected_runs']} Simulationen. Jede ausgewählte Variante erhält eine eigene Ergebniszeile.")
    source = plan.get("reference_source")
    if source == "optimization":
        reference_file = plan.get("reference_file")
        name = f" · {Path(reference_file).parent.name}" if reference_file else ""
        st.caption("Gemeinsame Bewertungswerte und Zeitgrenze stammen aus dem ausgewählten "
                   f"Heuristikergebnis dieser Fabrik{name}.")
    elif source == "calibration":
        preparation = plan.get("reference_preparation") or {}
        seeds = preparation.get("seeds") or []
        st.caption(f"Beim Start werden zuerst {len(seeds)} Standardheuristik-Referenzläufe "
                   "für diese Fabrik ausgeführt. Ein gespeichertes Netz ist nicht erforderlich.")
    if st.button("Vergleich starten", type="primary", key="control_comparison_start"):
        try:
            launched = comparison_controller.start_comparison(selected_models, **options)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            st.error(f"Auswertung nicht gestartet: {error}")
        else:
            report = Path(launched["report_file"])
            st.session_state["control_comparison_new_report_path"] = str(report)
            st.session_state["control_comparison_auto_view_report"] = str(report)
            st.session_state["control_comparison_auto_view_factory"] = str(Path(model_file).resolve())
            st.session_state["control_comparison_new_models"] = list(map(str, selected_models))
            st.session_state["control_comparison_started_notice"] = str(report.parent.name)
            st.rerun()
    notice = st.session_state.pop("control_comparison_started_notice", None)
    if notice:
        st.success(f"Auswertung ausdrücklich gestartet: {notice}. Die Ergebnisse erscheinen unten.")
    pending = st.session_state.get("control_comparison_new_report_path")
    if pending:
        if st.session_state.get("control_comparison_auto_view_factory") == str(Path(model_file).resolve()):
            return Path(pending)
    return None


def _comparison_matches_factory(path, model_file):
    """Archivansicht prüft die Fabrik, nicht die Auswahl für einen neuen Lauf."""
    if model_file is None:
        return False
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches

    try:
        report = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        context = report.get("artifact_context") or {}
        return model_file_matches(model_file, context.get("model_sha256") or report.get("model_sha256"))
    except (OSError, UnicodeError, ValueError, TypeError, AttributeError):
        return False


def _saved_comparison_selection(model_file, st, pd, initial_report=None):
    from apps._internal.comparison.comparison_report import list_comparison_results

    if model_file is None:
        return None
    try:
        reports = list_comparison_results(model_file, project_root=SOURCES_DIRECTORY.parent)
    except (OSError, ValueError, TypeError) as error:
        st.warning(f"Gespeicherte Auswertungen sind nicht lesbar: {error}")
        return None
    st.subheader("Gespeicherte Steuerungsvergleiche")
    if not reports:
        st.caption("Für diese Fabrik ist noch keine passende Auswertung gespeichert.")
        return None
    modes = {"deterministic": "Deterministisch", "stochastic": "Stochastisch", "mixed": "Getrennte Modi", "unknown": "Nicht angegeben", "not_applicable": "Kein Netz"}
    statuses = {"finished": "Abgeschlossen", "in_progress": "Zwischenstand", "failed": "Fehlgeschlagen", "incomplete": "Unvollständig"}
    rows = []
    for report in reports:
        status = "Unterbrochen" if report.get("interrupted") else statuses.get(report.get("status"), "Unbekannt")
        elapsed = report.get("elapsed_seconds")
        rows.append({
            "Auswertung": report["id"],
            "Steuerungen": ", ".join(report.get("controller_names") or report.get("model_names") or []) or "Nicht angegeben",
            "Netzauswahl": modes.get(report.get("selection_mode"), "Nicht angegeben"),
            "Status": status,
            "Simulationen erfasst / geplant": f"{report['recorded_runs']} / {report['expected_runs']}",
            "Zeitlimit": report.get("truncated_runs"),
            "Laufzeit (min)": elapsed / 60 if elapsed is not None else None,
        })
    # Nach neuen/entfernten Berichten darf derselbe Zeilenindex keinen anderen
    # Bericht anzeigen. Eine frühere Auswahl dient nur als sichtbare Vorbelegung.
    factory = str(Path(model_file).resolve())
    automatic = None
    if st.session_state.get("control_comparison_auto_view_factory") == factory:
        automatic = st.session_state.get("control_comparison_auto_view_report")
    view_key = "comparison_archive_view_" + hashlib.sha256(factory.encode("utf-8")).hexdigest()[:16]
    view = dict(st.session_state.get(view_key) or {})
    available = {report["report_file"] for report in reports}
    if automatic in available and view.get("last_auto") != automatic:
        view = {"last_auto": automatic, "path": automatic}
    elif not view and initial_report is not None:
        initial = str(Path(initial_report).absolute())
        if initial in available:
            view["path"] = initial
    st.session_state[view_key] = view
    identity = factory + "\0" + "\0".join(report["report_file"] for report in reports)
    identity += "\0" + str(automatic or "")
    key = "comparison_archive_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    default_rows = [index for index, report in enumerate(reports) if report["report_file"] == view.get("path")]
    selected = st.dataframe(pd.DataFrame(rows).style.format({"Laufzeit (min)": "{:.2f}"}, na_rep="—"),
        hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key=key,
        selection_default={"selection": {"rows": default_rows}})
    st.caption("Häkchen setzen: Ergebnisse anzeigen. Häkchen entfernen: Anzeige leeren. Gespeicherte Dateien bleiben erhalten.")
    selected_rows = selected.selection.rows
    if not selected_rows:
        view["path"] = None
        st.session_state[view_key] = view
        return None
    index = selected_rows[0]
    if type(index) is not int or not 0 <= index < len(reports):
        view["path"] = None
        st.session_state[view_key] = view
        st.warning("Das Archiv hat sich geändert. Bitte erneut auswählen.")
        return None
    view["path"] = reports[index]["report_file"]
    st.session_state[view_key] = view
    _comparison_resume_controls(st, model_file, view["path"], report=reports[index])
    return Path(view["path"])


def _comparison_resume_controls(st, model_file, report_file, *, report=None):
    """Nur ein unvollständiges ausgewähltes Ergebnis kann fortgesetzt werden."""
    from apps._internal.comparison.comparison_jobs import running_evaluations, comparison_resume_status, resume_comparison
    from apps._internal.optimization.optimization_export import running_optimizations
    from apps._internal.training.training_jobs import running_trainings

    path = Path(report_file).absolute() if report_file is not None else None
    if path is None:
        return
    if (report is not None and report.get("status") == "finished" and not report.get("interrupted")
            and report.get("expected_runs", 0) > 0
            and report.get("recorded_runs") == report.get("expected_runs")
            and not report.get("failed_runs", 0)):
        return
    root = SOURCES_DIRECTORY.parent
    try:
        jobs = running_evaluations(project_root=root)
        protected = any(job.get("blocks_start") for job in jobs)
        protected = protected or bool(running_optimizations(root)) or bool(running_trainings(project_root=root))
        protected = protected or _visualization_busy(root)
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        st.warning(f"Fortsetzen derzeit gesperrt: Prozessstatus nicht sicher lesbar. {error}")
        return
    status = {"can_resume": False}
    if path is not None:
        try:
            status = comparison_resume_status(path, project_root=root)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            status["reason"] = str(error)
    if status.get("completed_cases", 0) > 0 and status.get("pending_cases", 0) == 0:
        return
    if protected:
        st.warning("Fortsetzen derzeit gesperrt: Ein Rechenauftrag läuft oder sein Prozessstatus ist ungeklärt.")
    elif not status.get("can_resume") and status.get("reason"):
        st.warning("Vergleich nicht fortsetzbar: " + status["reason"])
    if path is not None and status.get("pending_cases", 0) > 0:
        if st.button("Vergleich fortsetzen", type="primary", key="comparison_result_resume",
                     disabled=protected or not status.get("can_resume")):
            try:
                launched = resume_comparison(path, project_root=root)
            except (OSError, ValueError, TypeError, RuntimeError) as error:
                st.error(f"Vergleich nicht fortgesetzt: {error}")
            else:
                st.session_state["control_comparison_auto_view_report"] = launched["report_file"]
                st.session_state["control_comparison_auto_view_factory"] = str(Path(model_file).resolve())
                st.rerun()
        if status.get("can_resume") and not protected:
            st.caption(f"{status['completed_cases']} fertige Testfälle werden übernommen; "
                       f"{status['pending_cases']} offene oder fehlerhafte Testfälle werden neu ausgeführt. Der alte Bericht bleibt erhalten.")


def render_control_comparison(report_path: Path | None = None, *, model_file=None, optimization_state=None,
                              cpu_workers=2, trained_model=None, global_weights=None):
    """Aktualisiert den Vergleich automatisch; neue Läufe starten nur per Klick."""
    import pandas as pd
    import streamlit as st

    @st.fragment(run_every=5)
    def results():
        with st.container(border=True):
            st.header("5 · Steuerungsvergleich")
            selection = None
            if model_file is not None:
                try:
                    selection = _comparison_selection(st, model_file, optimization_state, global_weights)
                except (OSError, ValueError, TypeError, RuntimeError) as error:
                    st.error(f"Die gespeicherten Steuerungen konnten nicht zugeordnet werden: {error}")
            if selection is None:
                st.button("Vergleich starten", key="control_comparison_start", type="primary", disabled=True)
            else:
                _render_start_controls(st, model_file=model_file, optimization_state=optimization_state,
                                       cpu_workers=cpu_workers, selection=selection)
        with st.container(border=True):
            selected_path = _saved_comparison_selection(model_file, st, pd, initial_report=report_path)
            if selected_path is None:
                automatic = st.session_state.get("control_comparison_auto_view_report")
                automatic_factory = st.session_state.get("control_comparison_auto_view_factory")
                if automatic and model_file is not None and automatic_factory == str(Path(model_file).resolve()):
                    candidate = Path(automatic)
                    if not candidate.exists():
                        st.info("Für die gestartete Auswertung liegt noch keine Berichtsdatei vor.")
            if selected_path is None:
                return
            if not selected_path.exists():
                st.info("Die ausgewählte Auswertung ist nicht mehr vorhanden. Bitte erneut auswählen.")
                return
            if not _comparison_matches_factory(selected_path, model_file):
                st.warning("Dieser Bericht gehört nicht zur ausgewählten Fabrikkonfiguration und wird hier nicht angezeigt.")
                return
            st.caption(f"Angezeigte Auswertung: {selected_path.parent.name}.")
            _render_report(selected_path, st, pd)

    results()
