"""Eine Steuerung auswählen und ihre Entscheidungen in der Fabrik ansehen."""

import hashlib
import json
from pathlib import Path

from . import visual_simulation_jobs as jobs
from SpineML.SimulationExecution.FactoryIdentity import model_file_matches


def _last_visualization(model_file, root):
    """Nur gespeicherte Anzeigen lesen, keine Simulation starten."""
    folders = sorted((root / "rl_runs/visualization").glob("*/execution.json"),
                     key=lambda path: path.stat().st_mtime, reverse=True)
    for path in folders:
        try:
            job = jobs.read_visualization(path.parent, project_root=root)
            if (Path(job["model_file"]).resolve() == Path(model_file).resolve()
                    and model_file_matches(model_file, job.get("model_sha256"))):
                return job["directory"]
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            continue
    return None


def _decision_rows(actions):
    rows = []
    for action in reversed(actions):
        rows.append({
            "Nr.": action.get("sequence"),
            "Simulationszeit (h)": action.get("simulation_time_hours"),
            "Objekt": action.get("target_id"),
            "Gewählte Aktion": action.get("action_type"),
            "Angaben zur Aktion": json.dumps(action.get("payload", {}), ensure_ascii=False),
        })
    return rows


def render_visualization_page(st, model_file, *, project_root, global_weights=None, blocked=False):
    root = Path(project_root).resolve()
    factory = str(Path(model_file).resolve())
    suffix = hashlib.sha256(factory.encode("utf-8")).hexdigest()[:16]
    prefix = "visualization_input_" + suffix + "_"
    view_key = "visualization_view_" + factory

    st.caption("Eine Steuerung auswählen und dieselbe Fabrik in der Salabim-3D-Ansicht beobachten. Es wird nicht trainiert.")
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
    speed = right.number_input("Animationsgeschwindigkeit", min_value=0.1, max_value=100.0, step=0.5,
                              value=None if speed_key in st.session_state else 5.0, key=speed_key, disabled=locked,
                              help="Simulierte Fabrikstunden je realer Sekunde. Kleinere Werte zeigen den Ablauf langsamer.")
    choice = choices.get(selected)
    if choice and choice["policy_kind"] == "monte_carlo":
        st.caption("Das gespeicherte Netz wählt deterministisch. Für seine Anwendung ist CUDA erforderlich.")
    st.caption("Die 3D-Ansicht öffnet sich in eigenen Fenstern auf dem Rechner des Webservers. Die gewählten Aktionen stehen unten live.")
    if st.button("Simulation mit Visualisierung starten", type="primary", key="start_visualization", disabled=locked or choice is None):
        try:
            job = jobs.start_visualization(model_file, choice, seed=int(seed), animation_speed=float(speed),
                                           project_root=root, global_weights=global_weights)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            st.error(f"Simulation nicht gestartet: {error}")
        else:
            st.session_state[view_key] = job["directory"]
            st.rerun()
    if locked:
        st.info("Ein Rechenauftrag ist aktiv oder sein Prozessstatus ist ungeklärt. Ein weiterer Start ist gesperrt.")
    for job in active:
        if job.get("model_file") and Path(job["model_file"]).resolve() == Path(model_file).resolve():
            st.session_state[view_key] = job["directory"]
            break
    if view_key not in st.session_state:
        st.session_state[view_key] = _last_visualization(model_file, root)
    directory = st.session_state.get(view_key)
    if not directory:
        return

    @st.fragment(run_every=1)
    def live_decisions():
        try:
            job = jobs.read_visualization(directory, project_root=root)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            st.warning(f"Simulationsstatus nicht lesbar: {error}")
            return
        if not model_file_matches(model_file, job.get("model_sha256")):
            st.info("Die gespeicherte Anzeige gehört zu einem anderen Stand der Fabrikdatei. Eine neue Simulation kann gestartet werden.")
            return
        progress = job.get("progress") or {}
        status = job.get("status")
        labels = {"starting": "Wird gestartet", "running": "Läuft", "stopping": "Wird gestoppt",
                  "finished": "Beendet", "stopped": "Gestoppt", "failed": "Fehlgeschlagen",
                  "cleanup_uncertain": "Prozessstatus ungeklärt"}
        st.subheader("Gewählte Aktionen")
        st.write(job.get("label", "Simulation") + " · " + labels.get(status, "Status ungeklärt"))
        if job.get("blocks_start") and progress.get("phase"):
            st.caption(progress["phase"])
        first, second = st.columns(2)
        simulated_time = progress.get("simulation_time_hours")
        first.metric("Simulationszeit (h)", f"{simulated_time:.2f}" if isinstance(simulated_time, (int, float)) else "—")
        second.metric("Gewählte Aktionen", progress.get("selected_action_count", len(job.get("recent_actions") or [])))
        actions = job.get("recent_actions") or progress.get("recent_actions") or []
        if actions:
            st.dataframe(_decision_rows(actions), hide_index=True, width="stretch")
            st.caption("Die letzten 100 Auswahlen, neueste zuerst. Eine Auswahl ist noch keine Bestätigung, dass die Bewegung bereits beendet ist.")
        else:
            st.caption("Die erste Auswahl erscheint, sobald ein Objekt eine Aktion benötigt.")
        if job.get("error"):
            st.error(str(job["error"]))
        if progress.get("outcome") == "time_limit":
            st.warning("Die gespeicherte Simulationszeitgrenze des Netzes wurde erreicht. Noch offene Jobs bleiben unfertig.")
        elif progress.get("outcome") == "completed":
            st.success("Der Produktionslauf ist beendet.")
        elif progress.get("outcome") == "window_closed":
            st.info("Die Visualisierung wurde durch Schließen eines Simulationsfensters beendet.")
        previous = st.session_state.get("visualization_last_active_" + str(directory))
        st.session_state["visualization_last_active_" + str(directory)] = bool(job.get("blocks_start"))
        if previous is True and not job.get("blocks_start"):
            st.rerun()

    live_decisions()
