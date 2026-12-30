"""Eigener GUI-Prozess für eine Fabrik und eine ausgewählte Steuerung."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Mapping
from dataclasses import asdict
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import random
import sys
import threading
import time


SOURCES = Path(__file__).resolve().parents[3]
if str(SOURCES) not in sys.path:
    sys.path.insert(0, str(SOURCES))


def _read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Erwartet wird ein JSON-Dictionary.")
    return value


def _enter_owned_job(plan):
    """Erst die eigene Prozesszuordnung bestätigen, dann GUI/CUDA importieren."""
    if os.name == "nt":
        from apps._internal.web.web_session_processes import join_current_process

        join_current_process(plan["private_job_name"])
    gate = Path(plan["gate_file"])
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            if _read_json(gate).get("ready") is True:
                break
        except (OSError, ValueError):
            pass
        time.sleep(0.05)
    else:
        raise TimeoutError("Die Visualisierung wurde nicht zum Start freigegeben.")

    if os.name != "nt":
        owner_pid = plan["owner_pid"]
        if type(owner_pid) is not int or owner_pid < 1:
            raise ValueError("Der Besitzer der Visualisierung fehlt.")

        def watch_parent():
            while True:
                if os.getppid() != owner_pid:
                    os._exit(1)  # Nur diesen eigenen GUI-Prozess beenden.
                time.sleep(0.5)

        threading.Thread(target=watch_parent, daemon=True).start()


def _plain(value):
    """Nur kleine JSON-Werte protokollieren, keine laufenden Simulationsobjekte."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return str(value)


class ActionProgress:
    """Hält die letzten Auswahlen bereit und schreibt den sichtbaren Laufstatus."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.recent_actions = deque(maxlen=100)
        self.decision_count = 0
        self.selected_action_count = 0
        self.simulation_time_hours = 0.0
        self.last_write = 0.0

    def write(self, *, status="running", force=False, **extra):
        now = time.monotonic()
        if not force and now - self.last_write < 0.25:
            return
        from apps._internal.comparison.comparison_jobs import _atomic_json

        value = {"status": status, "simulation_time_hours": self.simulation_time_hours,
                 "decision_count": self.decision_count,
                 "selected_action_count": self.selected_action_count,
                 "recent_actions": list(self.recent_actions), **extra}
        _atomic_json(self.directory / "progress.json", _plain(value))
        self.last_write = now

    def record(self, observation, decision):
        self.simulation_time_hours = float(observation.simulation_configuration_snapshot["time"])
        if decision.actions:
            self.decision_count += 1
            with (self.directory / "actions.jsonl").open("a", encoding="utf-8") as stream:
                for action in decision.actions:
                    self.selected_action_count += 1
                    row = {"sequence": self.selected_action_count,
                           "simulation_time_hours": self.simulation_time_hours,
                           "target_id": action.target_id, "action_type": action.action_type,
                           "payload": _plain(action.payload)}
                    self.recent_actions.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.write()


def _traced_policy(policy, progress):
    from SpineML.SimulationInterface.PolicyInterface import Policy

    class TracedPolicy(Policy):
        # Derselbe Generator bleibt für die Bridge zugänglich.
        action_generator = policy.action_generator

        def make_decision(self, observation):
            decision = policy.make_decision(observation)
            progress.record(observation, decision)
            return decision

    return TracedPolicy()


def _create_policy(plan):
    """Lädt nur die gewählte Steuerung; trainiert und verändert kein Netz."""
    kind, seed = plan["policy_kind"], plan["seed"]
    if kind == "random":
        from SpineML.Control.RandomPolicy.RandomPolicy import RandomPolicy

        return RandomPolicy(seed=seed), None
    if kind in ("standard_heuristic", "optimized_heuristic"):
        from SpineML.Control.HeuristicPolicy.HeuristicPolicyFactory import HeuristicPolicyFactory
        from SpineML.Control.HeuristicPolicy.HeuristicWeights import HeuristicWeights

        weights = HeuristicWeights(**plan["local_weights"]) if kind == "optimized_heuristic" else HeuristicWeights()
        return HeuristicPolicyFactory(weights)(seed), None
    if kind == "monte_carlo":
        from SpineML.Control.RLPolicy.Shared.TrainedPolicy import TrainedCandidatePolicy

        directory = Path(plan["run_directory"])
        manifest = _read_json(directory / "manifest.json")
        settings = manifest.get("training_settings") or {}
        mask_wait = settings.get("mask_wait", manifest.get("mask_wait", False))
        if type(mask_wait) is not bool:
            raise ValueError("Der gespeicherte Wartemasken-Modus ist ungültig.")
        policy = TrainedCandidatePolicy(directory, model_file=plan["model_file"],
                                        deterministic=True, seed=seed, device="cuda",
                                        hierarchical=False, mask_wait=mask_wait)
        limit = policy.artifact_context["environment"]["max_simulation_time"]
        if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0:
            raise ValueError("Die gespeicherte Simulationszeitgrenze ist ungültig.")
        return policy, float(limit)
    raise ValueError("Die ausgewählte Steuerung ist unbekannt.")


def _configure_animation(env, *, speed):
    from SpineML.simulate import guard_zero_sized_salabim_3d_window

    guard_zero_sized_salabim_3d_window()
    env.width(950)
    env.height(768)
    env.position((960, 100))
    env.width3d(950)
    env.height3d(768)
    env.position3d((0, 100))
    env.show_camera_position(True)
    env.show_camera_position(over3d=True)
    env.view(x_eye=0, y_eye=15, z_eye=5)
    env.animation_parameters(animate=True, animate3d=True, speed=speed,
                             show_fps=True, show_time=True)


def run_simulation(plan, progress, *, animate=True):
    import salabim as sim
    from SpineML.SimulationExecution.FactoryLoader import load_layout_and_scenario
    from SpineML.SimulationExecution.FactoryIdentity import model_file_matches
    from SpineML.SimulationExecution.SimulationRunner import SimulationRunner
    from SpineML.SimulationInterface.SimulationBridge import SimulationBridge
    from SpineML.Simulation import SimLayout, SimScenario
    from SpineML.Simulation.SimMachine import SimMachine

    class VisibleEnvironment(sim.Environment):
        window_closed = False

        def animation_post_tick(self, t):
            super().animation_post_tick(t)
            progress.simulation_time_hours = float(t)
            progress.write()

        def on_closing(self):
            self.window_closed = True
            super().on_closing()

        def animation3d_init(self):
            super().animation3d_init()
            from OpenGL import GLUT as glut

            # FreeGLUT soll beim Fensterschließen den Lauf beenden, nicht den
            # Prozess verlassen, bevor dessen Abschlussstatus geschrieben ist.
            close = getattr(glut, "glutCloseFunc", None)
            option = getattr(glut, "glutSetOption", None)
            if close and option:
                option(glut.GLUT_ACTION_ON_WINDOW_CLOSE, glut.GLUT_ACTION_CONTINUE_EXECUTION)
                close(self.on_closing)

    if plan.get("model_sha256") and not model_file_matches(plan["model_file"], plan["model_sha256"]):
        raise ValueError("Die Fabrikdatei wurde seit dem Start der Visualisierung geändert.")
    layout, scenario = load_layout_and_scenario(plan["model_file"])
    policy, time_limit = _create_policy(plan)
    sim.yieldless(False)
    random.seed(plan["seed"])
    SimMachine.QUALITY_SEED = int(plan["seed"])
    env = VisibleEnvironment(time_unit="hours", random_seed=plan["seed"])
    progress.write(force=True, phase="Fabrik aufbauen")
    if animate:
        _configure_animation(env, speed=plan["animation_speed"])
    traced = _traced_policy(policy, progress)
    bridge = SimulationBridge(traced, env=env)
    sim_layout = SimLayout(layout, scenario, bridge, env=env)
    sim_scenario = SimScenario(layout, scenario, sim_layout.store_start, bridge, env=env)
    progress.write(force=True, phase="Simulation läuft")
    try:
        try:
            env.run(till=time_limit if time_limit is not None else sim.inf)
        except sim.SimulationStopped:
            pass  # Fertig-Wächter und Schließen der GUI sind kontrollierte Enden.
        progress.simulation_time_hours = float(env.now())
        metrics = SimulationRunner(layout, scenario).collect_global_metrics(sim_layout, sim_scenario, env.now())
        if metrics.unfinished_jobs == 0:
            outcome = "completed"
        elif time_limit is not None and env.now() >= time_limit:
            outcome = "time_limit"
        else:
            outcome = "window_closed" if env.window_closed else "interrupted"
        progress.write(status="finished", force=True, outcome=outcome, metrics=asdict(metrics))
    finally:
        if animate:
            env.quit()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    args = parser.parse_args(argv)
    path = Path(args.plan)
    if not path.is_absolute():
        parser.error("Der Startplan muss ein absoluter Pfad sein.")
    progress = None
    try:
        plan = _read_json(path)
        if plan.get("format_version") != 1 or Path(plan["output_directory"]).resolve() != path.parent.resolve():
            raise ValueError("Der Startplan gehört nicht zu diesem Visualisierungslauf.")
        _enter_owned_job(plan)
        progress = ActionProgress(plan["output_directory"])
        progress.write(force=True, phase="Steuerung laden")
        run_simulation(plan, progress)
        return 0
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        if progress is not None:
            progress.write(status="failed", force=True, error=message)
        print(message, file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
