from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from typing import Callable

from ...ActionGeneration.SpineActionGenerator import SpineActionGenerator
from ...ActionGeneration.StoreCapacityReservations import copy_snapshot_for_decision, reserve_destination_in_snapshot
from ....SimulationInterface.PolicyInterface import (
    ActionGenerator,
    Policy,
    PolicyDecision,
    PolicyObservation,
    SelectedObjectAction,
)


@dataclass(frozen=True)
class DecisionRequest:
    """Kopierter Zustand, Kandidaten und bisher gewählte Aktionen einer Entscheidung."""

    observation: PolicyObservation
    candidates: tuple[dict, ...]
    selected_actions: tuple[SelectedObjectAction, ...] = ()


class RLSimulationPolicy(Policy):
    # Bereitet die Policy mit Entscheidungsfunktion, Generator und optionaler Abbruchprüfung vor.
    def __init__(
        # Dieses Policy-Objekt; Python übergibt self automatisch.
        self,
        # Pflichtfunktion: erhält einen DecisionRequest und liefert den ausgewählten Kandidatenindex.
        decision_callback: Callable[[DecisionRequest], int],

        # Generator der möglichen Aktionen; bei None wird ein SpineActionGenerator erstellt.
        action_generator: ActionGenerator | None = None,
        # Die folgenden Einstellungen müssen beim Aufruf mit ihrem Namen angegeben werden.
        *,

        # False: einzigen Kandidaten direkt übernehmen. True: auch dann die Entscheidungsfunktion fragen.
        ask_rl_when_only_one_candidate: bool = False,

        # Optionale Funktion ohne Argumente, die einen angeforderten Abbruch prüfen und auslösen kann.
        # None bedeutet: keine zusätzliche Abbruchprüffunktion.
        cancellation_check: Callable[[], None] | None = None,
    ):
        if not callable(decision_callback):
            raise TypeError("decision_callback must be callable")

        if not isinstance(ask_rl_when_only_one_candidate, bool):
            raise TypeError("ask_rl_when_only_one_candidate must be a bool")

        if cancellation_check is not None and not callable(cancellation_check):
            raise TypeError("cancellation_check must be callable or None")

        self.decision_callback = decision_callback
        self.ask_rl_when_only_one_candidate = ask_rl_when_only_one_candidate
        self.cancellation_check = cancellation_check
        if action_generator is None:
            action_generator = SpineActionGenerator()
        self.action_generator = action_generator

    def make_decision(self, observation: PolicyObservation) -> PolicyDecision:
        # Prüft, ob die Simulation abgebrochen werden soll.
        if self.cancellation_check is not None:
            self.cancellation_check()

        # Verwendet den von der Bridge gelieferten Fabrik-Snapshot.
        snapshot = copy_snapshot_for_decision(observation.simulation_configuration_snapshot)

        # Sammelt die ausgewählten Aktionen für diesen Snapshot.
        selected_actions: list[SelectedObjectAction] = []
        selected_pick_jobs: set[str] = set()

        for object_id, state in snapshot["simulation_object_states_by_id"].items():
            if not state["is_waiting_for_action"]:
                continue

            object_observation = PolicyObservation(snapshot, object_id)
            available_actions = []

            # Der Generator erzeugt die möglichen Aktionen für das aktuelle Objekt.
            for action in self.action_generator.generate_actions(object_observation):
                # Derselbe Job darf in dieser Auswahl nur einmal aufgenommen werden.
                if (
                    action["action_type"].startswith("pick_")
                    and str(action["payload"]["selected_job_id"]) in selected_pick_jobs
                ):
                    continue
                available_actions.append(action)
            if not available_actions:
                raise ValueError(f"No feasible RL action for waiting object {object_id!r}")

            index = 0

            if len(available_actions) > 1 or self.ask_rl_when_only_one_candidate:
                # Falls die Entscheidungsfunktion diese Daten verändert,
                # bleiben die ursprünglichen Daten der Simulation unverändert.
                copied_observation = deepcopy(object_observation)
                copied_candidates = deepcopy(tuple(available_actions))
                copied_selected_actions = deepcopy(tuple(selected_actions))
                request = DecisionRequest(
                    observation=copied_observation,
                    candidates=copied_candidates,
                    selected_actions=copied_selected_actions,
                )

                index = self.decision_callback(request)

            if isinstance(index, bool) or not isinstance(index, Integral):
                raise ValueError("The RL action must be an integer candidate index")
            index = int(index)

            if not 0 <= index < len(available_actions):
                raise ValueError(
                    f"RL candidate index {index} outside [0, {len(available_actions)}) "
                    f"for object {object_id!r}"
                )

            # Kopiert die ausgewählte Aktion unabhängig von der Kandidatenliste.
            chosen = deepcopy(available_actions[index])
            reserve_destination_in_snapshot(snapshot, chosen["action_type"], chosen["payload"])

            selected_action = SelectedObjectAction(
                object_id, chosen["action_type"], chosen["payload"]
            )
            selected_actions.append(selected_action)

            # Merkt den gewählten Job,
            # damit kein weiterer Roboter denselben Job zum Aufnehmen auswählt.
            if chosen["action_type"].startswith("pick_"):
                selected_pick_jobs.add(str(chosen["payload"]["selected_job_id"]))

        return PolicyDecision(selected_actions)
