from __future__ import annotations

import copy
import math
import operator
import os
import sys
import traceback
import queue
import random
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import salabim as sim

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as error:
    raise ImportError('RL-Control benötigt Gymnasium: python -m pip install ".[rl]"') from error

from ....Simulation import SimLayout, SimScenario
from ....Simulation.SimMachine import SimMachine
from ....GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationEvaluation
from ....SimulationExecution.ModelLoader import _resolve_model_path, load_layout_and_scenario
from ....SimulationExecution.SimulationRunner import SimulationRunner
from ....SimulationInterface.SimulationBridge import SimulationBridge
from .RLSimulationPolicy import DecisionRequest, RLSimulationPolicy
from .RLObservationEncoder import RLObservationEncoder, observation_capacities
from .RLReward import RLReward
from .VoluntaryWaitPenalty import (
    checked_voluntary_wait_penalty,
    checked_voluntary_wait_penalty_cap,
    checked_voluntary_wait_penalty_mode,
)


# Verhindert, dass eine RL-Umgebung im selben Worker-Prozess eine zweite Salabim-Simulation gleichzeitig startet.
_ACTIVE_SIMULATION = threading.Lock()


# Eigene Ausnahme für einen beabsichtigten Episodenabbruch, z. B. beim Schließen der Umgebung.
# Erst raise _EpisodeAbort("closed") löst den Abbruch aus, nicht diese Klassendefinition.
class _EpisodeAbort(Exception):
    # Kein zusätzlicher Inhalt nötig; die Klasse dient als eigener erkennbarer Ausnahmetyp.
    pass


# Verwaltungsdaten einer Episode; Worker-Prozess und RL-Umgebung bleiben für weitere Episoden bestehen.
@dataclass
class _Episode:
    # Zufallsstartwert für den Simulationslauf dieser Episode.
    seed: int
    # Eigene Warteschlange: Simulation -> RL-Umgebung, etwa Entscheidungsanfragen, Episodenende oder Fehler.
    messages: queue.Queue = field(default_factory=queue.Queue)
    # Eigene Warteschlange: RL-Umgebung -> Simulation, etwa ausgewählter Kandidatenindex oder Abbruch.
    answers: queue.Queue = field(default_factory=queue.Queue)
    # Signal, dass die RL-Umgebung einen Abbruch angefordert hat; die Simulation prüft es selbst.
    # Beendet den Thread nicht unmittelbar: Erst die Simulation bricht ab, dadurch endet ihr Thread.
    cancelled: threading.Event = field(default_factory=threading.Event)
    # Text mit dem Abbruchgrund, z. B. "closed" oder "reset".
    abort_reason: str = "closed"
    # reset() erstellt und startet pro Episode einen neuen Python-Thread, der ihre Salabim-Simulation ausführt.
    thread: threading.Thread | None = None


class SpineRLEnv(gym.Env):


    # Beschreibt den Belohnungsbereich: -1 bei Sicherheitsabbruch, 0 bei Zwischenschritten,
    # positive Werte bis 1 bei regulärem Abschluss. Die optionale Warte-Strafe erweitert
    # die Untergrenze pro Schritt; diese Angabe begrenzt die Werte nicht selbst.
    reward_range = (-1.0, 1.0)

    def __init__(
        self,
        model_file: str | Path,
        global_evaluation: GlobalSimulationEvaluation,
        *,
        max_actions: int | None = None,
        max_entities: int | None = None,
        max_stores: int | None = None,
        max_operations: int | None = None,
        max_products: int | None = None,
        max_tools: int | None = None,
        max_config_machines: int | None = None,
        max_corridors: int | None = None,
        max_layouts: int | None = None,
        max_orders: int | None = None,
        max_scenarios: int | None = None,
        max_jobs: int | None = None,
        max_routes: int | None = None,
        max_route_steps: int | None = None,
        max_simulation_time: float = 10_000.0,
        response_timeout: float = 120.0,
        include_debug_info: bool = True,
        voluntary_wait_penalty: float = 0.0,
        voluntary_wait_penalty_mode: str = "constant",
        voluntary_wait_penalty_cap: int = 10,
        cost_version: str = "legacy",
        training_wait_weight: float | None = None,
    ):


        super().__init__()


        if not isinstance(include_debug_info, bool):
            raise ValueError("include_debug_info muss True oder False sein.")
        self.voluntary_wait_penalty = checked_voluntary_wait_penalty(voluntary_wait_penalty)
        self.voluntary_wait_penalty_mode = checked_voluntary_wait_penalty_mode(voluntary_wait_penalty_mode)
        self.voluntary_wait_penalty_cap = checked_voluntary_wait_penalty_cap(voluntary_wait_penalty_cap)
        maximum_multiplier = self.voluntary_wait_penalty_cap if self.voluntary_wait_penalty_mode in ("progressive", "logarithmic") else 1
        self.reward_range = (-1.0 - self._scaled_wait_penalty(maximum_multiplier), 1.0)
        
        for name, value in (
            ("max_simulation_time", max_simulation_time),
            ("response_timeout", response_timeout),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} muss endlich und positiv sein.")
        
        
        
        self.model_file = _resolve_model_path(model_file)
        
        self._model = load_layout_and_scenario(self.model_file)
        
        
        capacities = observation_capacities(*self._model)
        
        
        requested_capacities = {
            "max_actions": max_actions,
            "max_entities": max_entities,
            "max_stores": max_stores,
            "max_operations": max_operations,
            "max_products": max_products,
            "max_tools": max_tools,
            "max_config_machines": max_config_machines,
            "max_corridors": max_corridors,
            "max_layouts": max_layouts,
            "max_orders": max_orders,
            "max_scenarios": max_scenarios,
            "max_jobs": max_jobs,
            "max_routes": max_routes,
            "max_route_steps": max_route_steps,
        }
        
        
        for name, value in requested_capacities.items():
            if value is not None:
                capacities[name] = value



        # Übernimmt die bereits durch TrainingSetup vorbereiteten Bewertungsgewichte und Zeitreferenzwerte für die spätere Endbelohnungsberechnung.
        if cost_version not in ("legacy", "completion_v2", "production_v3"):
            raise ValueError("Unknown cost version")
        if training_wait_weight is not None and (
            cost_version != "production_v3"
            or (self.voluntary_wait_penalty != 0 and not (
                self.voluntary_wait_penalty_mode == "logarithmic" and training_wait_weight == 0))
            or not math.isfinite(training_wait_weight) or training_wait_weight < 0
        ):
            raise ValueError("Cost reward requires production_v3. Logarithmic step penalties require zero terminal wait weight.")
        self.training_wait_weight = training_wait_weight
        self.cost_version = cost_version
        self.reward_model = RLReward(global_evaluation)
        
        self.encoder = RLObservationEncoder(**capacities)
        
                
        self.max_simulation_time = float(max_simulation_time)
        self.response_timeout = float(response_timeout)
        self.include_debug_info = include_debug_info

        self.action_space = spaces.Discrete(self.encoder.max_actions)
        self.observation_space = self.encoder.observation_space()
        
        self._episode: _Episode | None = None
        self._request: DecisionRequest | None = None
        self._observation = self.encoder.empty_observation()
        self._steps = 0
        self._reset_training_reward_tracking()
        # Noch keine Episode gestartet; True bedeutet: keine laufende Episode. reset() setzt den Wert beim Start auf False.
        self._finished = True
        # Die RL-Umgebung ist nicht geschlossen und kann Episoden starten.
        self._closed = False

    
    
    # Startet eine neue Episode in einem Simulationsthread und liefert die erste Beobachtung mit Kandidaten und info.
    def reset(self, *, seed=None, options=None):
        if self._closed:
            raise RuntimeError("Die Umgebung wurde geschlossen; bitte eine neue Instanz erstellen.")
        if options:
            raise ValueError("Für diese Umgebung sind noch keine reset-Optionen definiert.")
        
        super().reset(seed=seed)
        
        # Beendet eine noch laufende vorherige Episode dieser Umgebung und räumt ihre Verwaltung auf.
        # Wartet dabei auf das Ende ihres Simulationsthreads, bevor der neue Lauf vorbereitet wird.
        self._stop_episode("reset")
        # Verhindert einen zweiten gleichzeitigen Simulationsstart im selben Prozess.
        if not _ACTIVE_SIMULATION.acquire(blocking=False):
            raise RuntimeError("Nur eine aktive Salabim-RL-Umgebung pro Prozess; für Parallelität getrennte Prozesse nutzen.")
        if seed is None:
            episode_seed = int(self.np_random.integers(0, 2**31 - 1))
        else:
            episode_seed = int(seed)
        episode = _Episode(episode_seed)
        self._episode = episode
        self._steps = 0
        self._reset_training_reward_tracking()
        self._finished = False
        self._request = None
        self._observation = self.encoder.empty_observation()
        episode.thread = threading.Thread(target=self._simulate, args=(episode,), daemon=True)
        
        try:
            # Startet den zuvor erstellten Python-Thread; er führt _simulate(episode) und darin die Salabim-Simulation aus.
            episode.thread.start()
        except BaseException:
            self._episode = None
            self._finished = True
            _ACTIVE_SIMULATION.release()
            raise
        # Erste kodierte Beobachtung der Episode mit den aktuell angebotenen Aktionskandidaten.
        observation, _, terminated, truncated, info = self._next_transition()
        if terminated or truncated:
            raise RuntimeError("Die Episode endete vor der ersten Entscheidung: " + str(info.get("truncation_reason", "")))
        info.update(self._training_reward_info(0.0, 0.0, False))
        return observation, info

    
    
    
    # Übergibt den gewählten Kandidatenindex an die Simulation und liefert die nächste Beobachtung, Reward, Endflags und info.
    def step(self, action):
        if self._closed or self._finished or self._episode is None or self._request is None:
            raise RuntimeError("Vor step() muss eine laufende Episode mit reset() gestartet werden.")
        if isinstance(action, (bool, np.bool_)):
            raise ValueError("Eine ganze Kandidatennummer ist erforderlich, kein boolescher Wert.")
        try:
            index = operator.index(action)
        except TypeError as error:
            raise ValueError("Eine ganze Kandidatennummer ist erforderlich.") from error
        if not self.action_space.contains(index) or not self._observation["candidates"]["mask"][index]:
            raise ValueError("Dieser Kandidatenindex ist für die aktuelle Entscheidung ungültig.")
        # Nur die tatsächlich angebotenen, gültigen Alternativen dieser alten Anfrage zählen.
        # Die Kandidaten und ihre Maske bleiben unverändert, auch bei aktivierter Strafe.
        request = self._request
        mask = self._observation["candidates"]["mask"]
        productive_count = sum(
            bool(mask[i]) and not action["action_type"].startswith("wait_")
            for i, action in enumerate(request.candidates)
        )
        voluntary_wait_chosen = (productive_count > 0 and
                                 request.candidates[index]["action_type"].startswith("wait_"))
        object_id = request.observation.current_object_id
        if not isinstance(object_id, str):
            raise ValueError("current_object_id muss für die objektbezogene Warte-Strafe ein String sein.")
        # Betrachtet ausschließlich die externen Netzentscheidungen dieses Objekts.
        # Andere Objekte und intern automatisch übernommene Aktionen verändern die Folge nicht.
        wait_streak = self._voluntary_wait_streaks.get(object_id, 0) + 1 if voluntary_wait_chosen else 0
        multiplier = 0
        if voluntary_wait_chosen:
            multiplier = 1
            if self.voluntary_wait_penalty_mode == "progressive":
                multiplier = min(wait_streak, self.voluntary_wait_penalty_cap)
            elif self.voluntary_wait_penalty_mode == "logarithmic":
                multiplier = min(math.log2(1 + productive_count), self.voluntary_wait_penalty_cap)
        # Vor dem Senden prüfen; ein nicht darstellbarer Betrag darf keine Aktion auslösen.
        wait_penalty = self._scaled_wait_penalty(multiplier)
        self._steps += 1
        self._request = None
        # RL-Umgebung -> Simulation: den gewählten Kandidatenindex in die Antwortwarteschlange legen.
        self._episode.answers.put(index)
        # Wartet auf die nächste Entscheidung derselben Episode oder ihr Ende; startet keine neue Episode.
        observation, base_reward, terminated, truncated, info = self._next_transition()
        # Erst eine erfolgreich empfangene Transition zählt, nicht eine ungültige
        # Aktion, ein Simulationsfehler oder ein Kommunikations-Timeout.
        reward = base_reward if wait_penalty == 0.0 else base_reward - wait_penalty
        if wait_streak:
            self._voluntary_wait_streaks[object_id] = wait_streak
        else:
            self._voluntary_wait_streaks.pop(object_id, None)
        self.voluntary_wait_count += int(voluntary_wait_chosen)
        self.episode_wait_penalty_units += multiplier
        weight = getattr(self, "training_wait_weight", None)
        if weight is not None and (terminated or truncated):
            from SpineML.GlobalEvaluation.TotalCost import cost_reward
            params = (info["global_cost"], info["metrics"], terminated,
                      self.voluntary_wait_count, info["decision_count"])
            _, base_reward = cost_reward(*params, 0)
            info["training_cost"], reward = cost_reward(*params, weight)
            if self.voluntary_wait_penalty_mode == "logarithmic":
                reward -= wait_penalty
            else:
                # The terminal cost already contains the wait penalty.
                wait_penalty = base_reward - reward
        self.episode_wait_penalty += wait_penalty
        self.episode_training_return += reward
        if (terminated or truncated) and getattr(self, "cost_version", "legacy") in ("completion_v2", "production_v3"):
            from SpineML.GlobalEvaluation.TotalCost import total_cost
            info["total_cost"] = total_cost(info["global_cost"], info["metrics"], terminated,
                                            self.voluntary_wait_count, info["decision_count"],
                                            version=self.cost_version)
        info.update(self._training_reward_info(base_reward, wait_penalty, voluntary_wait_chosen, wait_streak, multiplier))
        return observation, reward, terminated, truncated, info

    def _scaled_wait_penalty(self, multiplier):
        if multiplier == 0 or self.voluntary_wait_penalty == 0.0:
            return 0.0
        try:
            amount = self.voluntary_wait_penalty * multiplier
        except OverflowError as error:
            raise ValueError("Die skalierte freiwillige Warte-Strafe muss endlich sein.") from error
        if not math.isfinite(amount):
            raise ValueError("Die skalierte freiwillige Warte-Strafe muss endlich sein.")
        return amount

    def _reset_training_reward_tracking(self):
        self._voluntary_wait_streaks: dict[str, int] = {}
        self.voluntary_wait_count = 0
        self.episode_wait_penalty_units = 0
        self.episode_wait_penalty = 0.0
        self.episode_training_return = 0.0

    def _training_reward_info(self, base_reward, wait_penalty, voluntary_wait_chosen, wait_streak=0, multiplier=0):
        return {
            "base_reward": base_reward,
            "wait_penalty": wait_penalty,
            "voluntary_wait_chosen": voluntary_wait_chosen,
            "voluntary_wait_count": self.voluntary_wait_count,
            "voluntary_wait_streak": wait_streak,
            "wait_penalty_multiplier": multiplier,
            "episode_wait_penalty_units": self.episode_wait_penalty_units,
            "voluntary_wait_penalty_mode": self.voluntary_wait_penalty_mode,
            "voluntary_wait_penalty_cap": self.voluntary_wait_penalty_cap,
            "episode_wait_penalty": self.episode_wait_penalty,
            "episode_training_return": self.episode_training_return,
        }

    
    
    def action_masks(self):
        """True kennzeichnet die in genau diesem Zustand wählbaren Kandidaten."""
        return np.asarray(self._observation["candidates"]["mask"], dtype=bool).copy()

    
    
    def close(self):
        self._stop_episode("closed")
        self._closed = True

    # Fordert den Episodenabbruch an, wartet auf den Thread und räumt die Episodenverwaltung auf.
    def _stop_episode(self, reason):
        # Aktuelle Episode holen; ohne Episode ist nichts zu stoppen.
        episode = self._episode
        if episode is None:
            return
        # Speichert nur den Abbruchgrund, z. B. "reset" oder "closed".
        episode.abort_reason = reason
        # Setzt das Abbruchsignal, das die Simulation selbst prüft.
        episode.cancelled.set()
        # Weckt eine auf einen Kandidatenindex wartende Simulation mit einer Abbruchnachricht auf.
        episode.answers.put(_EpisodeAbort(reason))
        # Wartet auf das Threadende, bevor die Episodenverwaltung geleert wird.
        self._join_episode(episode)
        # Entfernt die Verweise auf die alte Episode und ihre offene Entscheidungsanfrage.
        self._episode = None
        self._request = None
        # Markiert die Episode als beendet, ohne die RL-Umgebung zu schließen.
        self._finished = True
        # Ersetzt die alte Beobachtung durch leere Zahlenarrays und Masken.
        self._observation = self.encoder.empty_observation()

    def _join_episode(self, episode):
        if episode.thread is not None:
            # Wartet höchstens response_timeout reale Sekunden auf das Threadende; beendet den Thread nicht.
            episode.thread.join(timeout=self.response_timeout)
            if episode.thread.is_alive():
                # Der Worker gibt die Prozesssperre selbst frei, sobald er wirklich endet.
                raise TimeoutError("Die Simulation reagiert nicht auf den Abbruch; keine weitere Umgebung im selben Prozess starten.")

    def _next_transition(self):
        episode = self._episode
        try:
            while True:

                # RL-Umgebung liest die Nachricht von simulation
                try:
                    kind, value = episode.messages.get(timeout=self.response_timeout)
                except queue.Empty:
                    limit = float(os.environ.get("SPINEML_WAIT_SECONDS", self.response_timeout))
                    if not math.isfinite(limit) or limit <= self.response_timeout:
                        raise
                    print(f"Seed {episode.seed}: nach {self.response_timeout}s noch keine Entscheidung, warte bis {limit}s.", flush=True)
                    frame = sys._current_frames().get(episode.thread.ident)
                    if frame is not None:
                        traceback.print_stack(frame, limit=8)
                    del frame
                    kind, value = episode.messages.get(timeout=limit-self.response_timeout)
                    print(f"Seed {episode.seed}: Simulation antwortet wieder.", flush=True)

                
                # Die Simulation fordert eine Aktionsauswahl an; value ist ein DecisionRequest mit drei Feldern:
                # observation: Fabrik-Snapshot und aktuelles Objekt, z. B. current_object_id="Main robot".
                # candidates: Aktions-Dictionaries, z. B. pick_main_robot für Job 1 oder Job 2 und wait_main_robot.
                # selected_actions: bereits gewählte Aktionen dieses Snapshots; () falls noch keine vorgemerkt ist.
                # Diese Rohdaten werden in der folgenden Zeile vom Encoder in Zahlenarrays umgewandelt.
                if kind == "decision":
                    
                    

                    # kodierte Netzeingabe mit context , entities, candidates
                    self._observation = self.encoder.encode(value)

                    self._request = value
                    
                    
                    
                    info = {
                        # Verwendeter Zufallsstartwert dieses Simulationslaufs, nicht die Episodennummer.
                        "episode_seed": episode.seed,
                        "decision_count": self._steps,
                        "simulation_time": float(value.observation.simulation_configuration_snapshot["time"]),
                        "current_object_id": value.observation.current_object_id,
                    }
                    # Training benötigt nur die Zahlenfelder, nicht nochmals den Roh-Snapshot.
                    
                    
                    if self.include_debug_info:
                        info.update({
                            "candidates": copy.deepcopy(list(value.candidates)),
                            "policy_observation": copy.deepcopy(value.observation),
                            "pending_actions": copy.deepcopy(value.selected_actions),
                        })
                    
                    
                    # Kopie der kodierten Beobachtung mit Kandidaten für die nächste Aktionsauswahl.
                    # Danach: Reward 0, terminated=False, truncated=False und Zusatzinfos; die Episode läuft weiter.
                    return self._observation_copy(), 0.0, False, False, info
                
                
                if kind == "error":
                    raise RuntimeError("Salabim-RL-Episode fehlgeschlagen: " + value)
                
                # kommt vom Simulationsthread, wenn die Episode beendet ist
                if kind == "done":
                    self._join_episode(episode)
                    self._request = None
                    self._finished = True
                    terminated = value["terminated"]
                    info = value["info"]
                    
                    if terminated:
                        self._observation = self.encoder.empty_observation()
                    
                    else:
                        self._observation = self.encoder.encode_snapshot(value["snapshot"])
                    info.update(episode_seed=episode.seed, decision_count=self._steps)
                    
                    
                    return (
                        self._observation_copy(), value["reward"], terminated,
                        value["truncated"], copy.deepcopy(info),
                    )
                
                
                raise RuntimeError("Unbekannte Nachricht der RL-Simulation.")
        
        except queue.Empty as error:
            self._stop_episode("response_timeout")
            raise TimeoutError("Keine neue RL-Entscheidung innerhalb des Zeitlimits erhalten.") from error
        
        except BaseException:
            self._stop_episode("error")
            raise

    def _observation_copy(self):
        # Auch die Arrays innerhalb von entities und candidates unabhängig kopieren.
        return copy.deepcopy(self._observation)




    def _simulate(self, episode):

        try:
            layout, scenario = self._model
            
            job_count = 0
            for order in scenario.orders:
                job_count += order.quantity
            if job_count < 1:
                raise ValueError("Eine RL-Episode benötigt mindestens einen Job.")

            # Prüft, ob ein Abbruch angefordert wurde, und löst dann die Abbruchausnahme mit dem Grund aus.
            def check_cancelled():
                if episode.cancelled.is_set():
                    raise _EpisodeAbort(episode.abort_reason)

            
            
            def request_decision(request):
                
                check_cancelled()


               # Simulation → RL-Umgebung.  Entscheidungsanfrage mit Beobachtung und Kandidaten senden.
                episode.messages.put(("decision", request))

                # RL-Umgebung → Simulation: auf den gewählten Kandidatenindex oder eine Abbruchnachricht warten.
                answer = episode.answers.get()
                
                if isinstance(answer, _EpisodeAbort):
                    raise answer
                
                check_cancelled()
                
                # Gibt den gewählten Kandidatenindex an RLSimulationPolicy zurück.
                return answer

            
            sim.yieldless(False)

            random.seed(episode.seed)

            SimMachine.QUALITY_SEED = episode.seed



            env = sim.Environment(time_unit="hours", random_seed=episode.seed)
            policy = RLSimulationPolicy(request_decision, cancellation_check=check_cancelled)
            bridge = SimulationBridge(policy, env=env)
            
            
            sim_layout = SimLayout(layout, scenario, bridge, env=env)
            sim_scenario = SimScenario(layout, scenario, sim_layout.store_start, bridge, env=env)
            
            
            try:
                
                # Führt die Simulation bis zum Stopp oder zur simulierten Zeitgrenze in Stunden aus.
                env.run(till=self.max_simulation_time)
            
            # Regulären Simulationsstopp abfangen; danach mit der Auswertung weitermachen.
            except sim.SimulationStopped:
                pass
            
            except _EpisodeAbort:
                # Bei reset(), close() oder einem Kommunikations-Timeout die Episode nur aufräumen.
                return
            
            
            jobs = []
            for order in sim_scenario.sim_orders:
                for job in order.sim_jobs:
                    jobs.append(job)



            # Zunächst annehmen, dass alle Jobs fertig sind.
            terminated = True
            for job in jobs:
                if not job.process_finished:
                    # Ein unfertiger Job reicht aus: kein regulärer Abschluss.
                    terminated = False
                    # Nur die Job-Prüfschleife beenden; danach geht die Auswertung weiter.
                    break



            # Dieser Block wird erst nach dem Ende von env.run(...) ausgeführt, nicht während die Simulation läuft.
            # Alle Jobs fertig: truncated=False; mindestens ein Job unfertig: truncated=True.
            truncated = not terminated
            # Unfertige Jobs nach env.run() bedeuten, dass die simulierte Zeitgrenze erreicht wurde.
            truncation_reason = "max_simulation_time" if truncated else None


            # Sammelt die Produktionskennzahlen des beendeten Laufs; startet keine neue Simulation.
            metrics = SimulationRunner(layout, scenario).collect_global_metrics(
                sim_layout, sim_scenario, env.now(),
            )


            # Berechnet aus metrics die Endbelohnung (reward) und Zusatzinfos (reward_info).
            # Die versionierte Endbewertung wird vor dem freiwilligen Warteabzug berechnet.
            # Zwischenschritte erhalten 0.0 in _next_transition(), nicht in dieser Endauswertung.
            reward, reward_info = self.reward_model.evaluate(metrics, terminated=terminated, truncated=truncated)
            if self.cost_version in ("completion_v2", "production_v3"):
                from SpineML.GlobalEvaluation.TotalCost import terminal_reward
                reward = terminal_reward(reward_info["global_cost"], metrics.completed_jobs,
                                         metrics.unfinished_jobs, terminated)
            
            
            snapshot = None
            
            
            
            if truncated:

                snapshot = bridge.build_policy_simulation_snapshot()



    #         info = {
    # "global_cost": 2.0,
    # "reward_reason": "truncated",
    #            }
            
            info = dict(reward_info)
            
            
            # Ergänzt die Abschlussinfos für Collector und Berichte, nicht die Eingabemerkmale des Netzes.
            info.update({
                # Produktionskennzahlen als Dictionary statt als GlobalSimulationMetrics-Objekt.
                "metrics": asdict(metrics),
                # Erreichte simulierte Zeit in Stunden, nicht die reale Rechenzeit.
                "simulation_time": float(env.now()),
                # "max_simulation_time" bei erreichter Zeitgrenze; sonst None.
                "truncation_reason": truncation_reason,
                # In den Abschlussinfos werden keine weiteren Kandidaten angeboten.
                "candidates": [],
                # Keine weitere Entscheidungsanfrage für ein bestimmtes Objekt.
                "current_object_id": None,
            })




            episode.messages.put(
            ("done", {
                "reward": reward, "terminated": terminated, "truncated": truncated,
                "snapshot": snapshot,
                "info": info,
            }))



        except BaseException as error:
            episode.messages.put(("error", f"{type(error).__name__}: {error}"))




        finally:
            _ACTIVE_SIMULATION.release()
