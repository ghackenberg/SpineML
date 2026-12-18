from __future__ import annotations

import copy
import math
import operator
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
    # Optional: echte kumulierte Zeiten am aktuellen Entscheidungspunkt, nur für Dreamer-Lerndaten.
    reward_time_totals: dict[str, float] | None = None


class SpineRLEnv(gym.Env):


    # Beschreibt den Belohnungsbereich: -1 bei Sicherheitsabbruch, 0 bei Zwischenschritten,
    # positive Werte bis 1 bei regulärem Abschluss. Diese Angabe begrenzt die Werte nicht selbst.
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
        include_reward_metrics: bool = False,
    ):


        super().__init__()


        if not isinstance(include_debug_info, bool):
            raise ValueError("include_debug_info muss True oder False sein.")
        if not isinstance(include_reward_metrics, bool):
            raise ValueError("include_reward_metrics muss True oder False sein.")
        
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
        self.reward_model = RLReward(global_evaluation)
        
        self.encoder = RLObservationEncoder(**capacities)
        
                
        self.max_simulation_time = float(max_simulation_time)
        self.response_timeout = float(response_timeout)
        self.include_debug_info = include_debug_info
        # Dreamer benötigt die tatsächlichen Zeitsummen und den vollständigen Endzustand.
        # Standardmäßig bleiben Beobachtungen und Abschlussverhalten unverändert.
        self.include_reward_metrics = include_reward_metrics

        self.action_space = spaces.Discrete(self.encoder.max_actions)
        self.observation_space = self.encoder.observation_space()
        
        self._episode: _Episode | None = None
        self._request: DecisionRequest | None = None
        self._observation = self.encoder.empty_observation()
        self._steps = 0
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
        self._steps += 1
        self._request = None
        # RL-Umgebung -> Simulation: den gewählten Kandidatenindex in die Antwortwarteschlange legen.
        self._episode.answers.put(index)
        # Wartet auf die nächste Entscheidung derselben Episode oder ihr Ende; startet keine neue Episode.
        return self._next_transition()

    
    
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
                kind, value = episode.messages.get(timeout=self.response_timeout)

                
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
                    if self.include_reward_metrics:
                        if episode.reward_time_totals is None:
                            raise RuntimeError("Die Simulation hat keine kumulierten Reward-Zeiten geliefert.")
                        info["reward_time_totals"] = dict(episode.reward_time_totals)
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
                    
                    if terminated and not self.include_reward_metrics:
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

                if self.include_reward_metrics:
                    # Salabim-Monitore erfassen auch Zustandswechsel zwischen zwei
                    # Entscheidungen; aus den Entscheidungssnapshots allein wäre
                    # diese Historie nicht exakt rekonstruierbar.
                    decision_metrics = SimulationRunner(layout, scenario).collect_global_metrics(
                        sim_layout, sim_scenario, env.now(),
                    )
                    episode.reward_time_totals = {
                        "total_transport_time": float(decision_metrics.total_transport_time),
                        "tool_change_time": float(decision_metrics.tool_change_time),
                    }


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
            # Regulärer Abschluss: 1.0 / (1.0 + global_cost); Abbruch durch ein Limit: -1.0.
            # Zwischenschritte erhalten 0.0 in _next_transition(), nicht in dieser Endauswertung.
            reward, reward_info = self.reward_model.evaluate(metrics, terminated=terminated, truncated=truncated)
            
            
            snapshot = None
            
            
            
            if truncated or self.include_reward_metrics:

                snapshot = bridge.build_policy_simulation_snapshot()



    #         info = {
    # "global_cost": 2.0,
    # "reward_reason": "truncated",
    #            }
            
            info = dict(reward_info)
            if self.include_reward_metrics:
                info["reward_time_totals"] = {
                    "total_transport_time": float(metrics.total_transport_time),
                    "tool_change_time": float(metrics.tool_change_time),
                }
            
            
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
