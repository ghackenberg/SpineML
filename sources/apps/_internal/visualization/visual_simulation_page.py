"""Fabrik im Browser ansehen und gespeicherte Einzelergebnisse vergleichen."""

import hashlib
from pathlib import Path

from . import visual_simulation_jobs as jobs
from SpineML.SimulationExecution.FactoryIdentity import model_file_matches


def _refresh_after_end(st, directory, job):
    """Auch ein sehr früh beendeter Start muss die äußeren Knöpfe auffrischen."""
    key = "visualization_last_active_" + str(directory)
    previous = st.session_state.get(key)
    active = bool(job.get("blocks_start"))
    st.session_state[key] = active
    if previous is not False and not active:
        st.rerun()


def _last_visualization(model_file, root):
    """Nur gespeicherte Anzeigen lesen, keine Simulation starten."""
    from .visual_simulation_results import is_complete_visualization

    folders = []
    for path in (root / "rl_runs/visualization").glob("*/execution.json"):
        try:
            folders.append((path.stat().st_mtime, path))
        except OSError:
            continue
    for _, path in sorted(folders, key=lambda item: item[0], reverse=True):
        try:
            job = jobs.read_visualization(path.parent, project_root=root)
            complete = is_complete_visualization(job)
            if not job.get("blocks_start") and not complete:
                continue
            if (Path(job["model_file"]).resolve() == Path(model_file).resolve()
                    and model_file_matches(model_file, job.get("model_sha256"))):
                return job["directory"]
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            continue
    return None


def _render_results(st, model_file, root, global_weights, view_key):
    import pandas as pd
    from .visual_simulation_results import list_visualization_results

    results = list_visualization_results(model_file, project_root=root, global_weights=global_weights)
    st.subheader("Gespeicherte Simulationsergebnisse")
    if not results:
        st.caption("Nach einem vollständig abgeschlossenen Produktionslauf erscheinen hier die Kennzahlen.")
        return
    rows = [result["row"] for result in results]
    identifiers = "\0".join(result["directory"] for result in results)
    key = "visualization_results_" + hashlib.sha256((str(model_file) + identifiers).encode()).hexdigest()[:16]
    current = st.session_state.get(view_key)
    defaults = [index for index, result in enumerate(results) if result["directory"] == current]
    formats = {column: "{:.2f}" for column in rows[0] if "(h)" in column or "(%)" in column or column == "Globale Kosten ↓"}
    table = st.dataframe(pd.DataFrame(rows).style.format(formats, na_rep="—"),
                         hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                         key=key, selection_default={"selection": {"rows": defaults}})
    selected = table.selection.rows
    if selected and type(selected[0]) is int and 0 <= selected[0] < len(results):
        directory = results[selected[0]]["directory"]
        if directory != current:
            st.session_state[view_key] = directory
            st.rerun()
    elif defaults:
        st.session_state[view_key] = None
        st.rerun()
    st.caption("Eine Zeile gehört zu einem Lauf mit einem Seed, nicht zu einem Mittelwert über mehrere Seeds. "
               "Gespeichert werden nur vollständig abgeschlossene Produktionsläufe. — bedeutet: kein gültiger Wert.")


def render_visualization_page(st, model_file, *, project_root, global_weights=None, blocked=False):
    root = Path(project_root).resolve()
    factory = str(Path(model_file).resolve())
    suffix = hashlib.sha256(factory.encode("utf-8")).hexdigest()[:16]
    prefix = "visualization_input_" + suffix + "_"
    view_key = "visualization_view_" + factory

    with st.container(border=True):
        st.header("4 · Simulation mit Visualisierung")
        st.caption("Eine Steuerung auswählen, die Fabrik im Browser beobachten und anschließend die Kennzahlen des Laufs ansehen.")
        try:
            controls = jobs.available_controls(model_file, project_root=root, global_weights=global_weights)
            active = jobs.running_visualizations(project_root=root)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            st.error(f"Steuerungen sind nicht sicher lesbar: {error}")
            return
        if not controls:
            st.warning("Für diese Fabrik ist keine Steuerung verfügbar.")
            return
        choices = {choice["id"]: choice for choice in controls}
        key = prefix + "control"
        if key in st.session_state and st.session_state[key] not in choices:
            del st.session_state[key]
        locked = blocked or any(job.get("blocks_start") for job in active)
        selected = st.selectbox("Steuerung für die Simulation", list(choices),
                                index=None if key in st.session_state else min(1, len(choices) - 1),
                                format_func=lambda value: choices[value]["label"], key=key, disabled=locked)
        left, right = st.columns(2)
        seed_key, speed_key = prefix + "seed", prefix + "speed"
        seed = left.number_input("Simulations-Seed", min_value=0, max_value=2**32 - 1,
                                value=None if seed_key in st.session_state else 91, key=seed_key, disabled=locked)
        speed = right.number_input("Simulationsgeschwindigkeit", min_value=0.1, max_value=100.0, step=0.5,
                                  value=None if speed_key in st.session_state else 5.0, key=speed_key, disabled=locked,
                                  help="Gewünschte Fabrikstunden je realer Sekunde. Bei aufwendigen Berechnungen kann die Simulation langsamer laufen.")
        choice = choices.get(selected)
        if choice and choice["policy_kind"] == "monte_carlo":
            st.caption("Das gespeicherte Netz wählt deterministisch. Für seine Anwendung ist CUDA erforderlich.")
        if st.button("Simulation starten", type="primary", key="start_visualization", disabled=locked or choice is None):
            try:
                job = jobs.start_visualization(model_file, choice, seed=int(seed), animation_speed=float(speed),
                                               project_root=root, global_weights=global_weights)
            except (OSError, ValueError, TypeError, RuntimeError) as error:
                st.error(f"Simulation nicht gestartet: {error}")
            else:
                st.session_state[view_key] = job["directory"]
                st.rerun()
        if locked:
            st.info("Der Start ist gesperrt, solange ein Auftrag läuft oder sein Prozessstatus ungeklärt ist.")
    if view_key not in st.session_state:
        st.session_state[view_key] = _last_visualization(model_file, root)
        for job in active:
            if (job.get("blocks_start") and job.get("model_file")
                    and Path(job["model_file"]).resolve() == Path(model_file).resolve()):
                st.session_state[view_key] = job["directory"]
                break
    directory = st.session_state.get(view_key)

    @st.fragment(run_every=0.25)
    def live_view():
        from .browser_scene_view import render_browser_scene
        from .visual_simulation_results import is_complete_visualization

        with st.container(border=True):
            st.subheader("Fabrikansicht und Simulationsstatus")
            if not directory:
                render_browser_scene(st, None, key="visualization_scene_" + suffix)
                return
            try:
                job = jobs.read_visualization(directory, project_root=root)
            except FileNotFoundError:
                # Der Prozessmonitor kann einen unvollständigen Lauf bereits
                # verworfen haben. Die äußere Seite muss dann ebenfalls enden.
                st.session_state[view_key] = None
                st.rerun()
                return
            except (OSError, ValueError, TypeError, RuntimeError) as error:
                st.warning(f"Simulationsstatus nicht lesbar: {error}")
                return
            complete = is_complete_visualization(job)
            if not job.get("blocks_start") and not complete:
                try:
                    jobs.discard_incomplete_visualization(directory, project_root=root)
                except (OSError, ValueError, TypeError, RuntimeError):
                    pass  # Keine Teilansicht zeigen; die sichere Bereinigung wird erneut versucht.
                st.session_state[view_key] = None
                st.rerun()
                return
            _refresh_after_end(st, directory, job)
            if not model_file_matches(model_file, job.get("model_sha256")):
                st.info("Die gespeicherte Anzeige gehört zu einem anderen Stand der Fabrikdatei. Eine neue Simulation kann gestartet werden.")
                return
            progress = job.get("progress") or {}
            status = job.get("status")
            labels = {"starting": "Wird gestartet", "running": "Läuft", "stopping": "Wird gestoppt",
                      "finished": "Beendet", "stopped": "Gestoppt", "failed": "Fehlgeschlagen",
                      "cleanup_uncertain": "Prozessstatus ungeklärt"}
            st.write(job.get("label", "Simulation") + " · " + labels.get(status, "Status ungeklärt"))
            if (not complete and status not in ("starting", "running", "stopping")
                    or progress.get("outcome") in ("stopped", "time_limit", "interrupted", "window_closed", "failed")
                    or progress.get("status") == "failed"):
                st.caption("Ohne bestätigten vollständigen Abschluss werden keine Ergebnisse angezeigt.")
                return
            if job.get("blocks_start") and progress.get("phase"):
                st.caption(progress["phase"])
            if job.get("error"):
                message = str(job["error"])
                if status == "failed" and ("PermissionError" in message or "WinError 5" in message):
                    st.error("Windows hat den Zugriff auf eine Fortschrittsdatei verweigert. Dieser Lauf ist beendet. "
                             "Sobald kein anderer Auftrag läuft, kann die Simulation erneut gestartet werden.")
                else:
                    st.error(message)
            simulated_time = progress.get("simulation_time_hours")
            st.metric("Simulationszeit (h)", f"{simulated_time:.2f}" if isinstance(simulated_time, (int, float)) else "—")
            render_browser_scene(st, progress.get("scene"), key="visualization_scene_" + Path(directory).name)
            st.caption("Schematische 3D-Ansicht aus den tatsächlichen Fabrikzuständen. Drehen und Zoomen verändern nur die Kamera.")
            if complete:
                st.success("Der Produktionslauf ist abgeschlossen. Die Kennzahlen stehen unten.")

    @st.fragment(run_every=2)
    def saved_results():
        with st.container(border=True):
            try:
                _render_results(st, model_file, root, global_weights, view_key)
            except (OSError, ValueError, TypeError, RuntimeError) as error:
                st.warning(f"Ergebnisse nicht lesbar: {error}")

    live_view()
    saved_results()
