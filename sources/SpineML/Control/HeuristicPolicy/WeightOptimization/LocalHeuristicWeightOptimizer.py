from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, fields
import json
import math
import random
from statistics import mean
from typing import Iterable

from ..HeuristicPolicyFactory import HeuristicPolicyFactory
from ..HeuristicWeights import HeuristicWeights
from ....GlobalEvaluation.GlobalSimulationEvaluation import GlobalSimulationEvaluation, GlobalSimulationMetrics
from ....SimulationExecution.ParallelSimulationRunner import SimulationRunRequest


@dataclass(frozen=True)
class WeightEvaluation:
    """Tatsächliche Seed-Kennzahlen; unfertige Läufe haben keine Bewertungszahl."""

    weights: HeuristicWeights
    objective_values: tuple[float | None, ...]
    mean_global_cost: float | None
    metrics_by_seed: tuple[GlobalSimulationMetrics, ...] = ()
    valid: bool = True
    failure_reason: str | None = None


@dataclass(frozen=True)
class WeightOptimizationResult:
    """Global bester gültiger Satz und Memory seiner strikten Verbesserungen.

    Bei ``optimize_iteratively`` ist ``evaluations`` das Verbesserungs-Memory;
    das vollständige Protokoll steht im Checkpoint unter ``history``. Die
    Auswahl aus einer vorgegebenen Kandidatenliste liefert deren Bewertungen.
    """

    best_weights: HeuristicWeights
    best_mean_global_cost: float
    best_evaluation: WeightEvaluation
    evaluations: tuple[WeightEvaluation, ...]


class LocalHeuristicWeightOptimizer:
    """Positive, unnormierte (1+1)-ES mit Parent und separatem globalem Bestwert."""

    MIN_WEIGHT = 1e-6
    MAX_WEIGHT = 1.0
    # Einzelterm-Gewichte kürzen sich heraus und bleiben auf den Startwerten.
    FIXED_WEIGHT_NAMES = ("complete_job_weight", "wait_action_weight", "wait_defect_job_weight")
    ACTIVE_WEIGHT_NAMES = tuple(
        field.name for field in fields(HeuristicWeights)
        if field.name not in ("complete_job_weight", "wait_action_weight", "wait_defect_job_weight")
    )

    def __init__(self, simulation_runner, global_evaluation: GlobalSimulationEvaluation):
        self.simulation_runner = simulation_runner
        self.global_evaluation = global_evaluation

    def optimize_iteratively(
        self,
        initial_local_weights: HeuristicWeights,
        seeds: Iterable[int],
        iterations: int = 50,
        initial_local_weight_step_fraction: float = 0.1,
        restart_after_no_improvement: int = 20,
        max_restarts: int = 3,
        max_simulation_time: float = 10000,
        progress_callback=None,
        *,
        search_seed: int = 0,
        resume_state=None,
        checkpoint_callback=None,
    ) -> WeightOptimizationResult:
        """Gesamtbudget vollständiger Kandidatenbewertungen, inklusive Initial/Restarts.

        Initial- und Restart-Parents zählen nicht als Mutationsversuche. Ein
        Restart akzeptiert seinen neuen Parent auch bei schlechteren Kosten.
        Technische Fehler werden unverändert an den Aufrufer weitergegeben.
        """
        seed_values = self._validate_seeds(seeds)
        self._validate_weights(initial_local_weights)
        self._positive_integer(iterations, "iterations")
        self._positive_integer(restart_after_no_improvement, "restart_after_no_improvement")
        if type(max_restarts) is not int or max_restarts < 0:
            raise ValueError("max_restarts muss eine nichtnegative ganze Zahl sein.")
        self._finite_number(initial_local_weight_step_fraction, "initial_step", self.MIN_WEIGHT, self.MAX_WEIGHT)
        self._finite_number(max_simulation_time, "max_simulation_time", 0, exclusive_minimum=True)
        if type(search_seed) is not int or not 0 <= search_seed < 2**32:
            raise ValueError("Der Such-Seed muss eine ganze Zahl zwischen 0 und 2**32-1 sein.")
        rng = random.Random(search_seed)
        settings = {
            "seeds": list(seed_values), "initial_weights": asdict(initial_local_weights),
            "initial_step": initial_local_weight_step_fraction,
            "restart_after_no_improvement": restart_after_no_improvement,
            "max_restarts": max_restarts, "max_simulation_time": max_simulation_time,
            "search_seed": search_seed, "global_weights": asdict(self.global_evaluation.weights),
            "baseline_reference_values": deepcopy(self.global_evaluation.baseline_reference_values),
            "active_weight_names": list(self.ACTIVE_WEIGHT_NAMES),
        }
        self._json_copy(settings)
        if resume_state is None:
            state = {
                "format_version": 2, "algorithm": "one_plus_one_es", "settings": settings,
                "iteration": 1, "target_iterations": iterations,
                "current_weights": asdict(initial_local_weights), "current_evaluation": None,
                "step": initial_local_weight_step_fraction, "best_evaluation": None,
                "best_memory": [], "restart_count": 0, "no_improvement_count": 0,
                "candidates": [], "seed_metrics": [], "history": [], "rng_state": rng.getstate(),
                "finished": False, "stop_reason": None, "candidate_kind": "initial",
            }
        else:
            state = self._json_copy(resume_state)
            self._validate_resume_state(state, settings, iterations)
            rng.setstate(self._tuple_state(state["rng_state"]))
            state["target_iterations"] = iterations
            state["finished"] = False
            state["stop_reason"] = None

        def checkpoint():
            state["rng_state"] = rng.getstate()
            snapshot = self._json_copy(state)  # Auch ohne Writer: endliches JSON.
            if checkpoint_callback is not None:
                checkpoint_callback(snapshot)

        while state["iteration"] <= iterations:
            iteration_number, kind = state["iteration"], state["candidate_kind"]
            if not state["candidates"]:
                if kind == "initial":
                    candidate = initial_local_weights
                elif kind == "restart":
                    values = asdict(initial_local_weights)
                    values.update({name: rng.uniform(self.MIN_WEIGHT, self.MAX_WEIGHT)
                                   for name in self.ACTIVE_WEIGHT_NAMES})
                    candidate = HeuristicWeights(**values)
                    state["restart_count"] += 1
                    state["no_improvement_count"] = 0
                    state["step"] = initial_local_weight_step_fraction
                else:
                    values = dict(state["current_weights"])
                    values.update({name: self._bounded(values[name] + rng.gauss(0, state["step"]))
                                   for name in self.ACTIVE_WEIGHT_NAMES})
                    candidate = HeuristicWeights(**values)
                state["candidates"] = [asdict(candidate)]
                state["seed_metrics"] = [[None for _ in seed_values]]
                checkpoint()
            candidate = HeuristicWeights(**state["candidates"][0])
            if progress_callback is not None:
                progress_callback(iteration_number, None, 0, 1)
            self._collect_metrics(candidate, seed_values, max_simulation_time, state["seed_metrics"][0], checkpoint)
            evaluation = self._evaluate_metrics_by_seed(
                candidate, (GlobalSimulationMetrics(**item) for item in state["seed_metrics"][0]),
            )
            state["history"].append({"iteration": iteration_number, "candidate": 1, "evaluation": asdict(evaluation)})
            if evaluation.valid and (state["best_evaluation"] is None
                    or evaluation.mean_global_cost < state["best_evaluation"]["mean_global_cost"]):
                state["best_evaluation"] = asdict(evaluation)
                state["best_memory"].append(asdict(evaluation))
            if kind in ("initial", "restart"):
                state["current_weights"] = asdict(candidate)
                state["current_evaluation"] = asdict(evaluation)
                state["no_improvement_count"] = 0
                if evaluation.valid:
                    state["candidate_kind"] = "mutation"
                else:
                    self._restart_or_stop(state, max_restarts, "no_valid_parent")
            else:
                successful = evaluation.valid and evaluation.mean_global_cost < state["current_evaluation"]["mean_global_cost"]
                if successful:
                    state["current_weights"] = asdict(candidate)
                    state["current_evaluation"] = asdict(evaluation)
                    state["no_improvement_count"] = 0
                    state["step"] = self._bounded(state["step"] * 1.5)
                else:
                    state["no_improvement_count"] += 1
                    state["step"] = self._bounded(state["step"] * 1.5 ** (-0.25))
                    if state["no_improvement_count"] >= restart_after_no_improvement:
                        self._restart_or_stop(state, max_restarts, "no_improvement")
            state["iteration"] += 1
            state["candidates"], state["seed_metrics"] = [], []
            if state["stop_reason"] is None and state["iteration"] > iterations:
                state["stop_reason"] = "budget_exhausted"
            state["finished"] = state["stop_reason"] is not None
            checkpoint()  # Evaluation und Parentwechsel gemeinsam sichern.
            if progress_callback is not None:
                progress_callback(iteration_number, evaluation, 1, 1)
            if state["finished"]:
                break
        if state["best_evaluation"] is None:
            raise ValueError("Kein gültiger Gewichtssatz gefunden: Alle bewerteten Kandidaten enthalten unfertige Läufe.")
        best = self._saved_evaluation(state["best_evaluation"], len(seed_values))
        return WeightOptimizationResult(best.weights, best.mean_global_cost, best,
            tuple(self._saved_evaluation(item, len(seed_values)) for item in state["best_memory"]))

    @staticmethod
    def _restart_or_stop(state, max_restarts, reason):
        if state["restart_count"] < max_restarts:
            state["candidate_kind"] = "restart"
        else:
            state["stop_reason"] = reason

    @classmethod
    def _bounded(cls, value):
        return min(cls.MAX_WEIGHT, max(cls.MIN_WEIGHT, value))

    @staticmethod
    def _positive_integer(value, name):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} muss eine positive ganze Zahl sein.")

    @staticmethod
    def _finite_number(value, name, minimum=None, maximum=None, *, exclusive_minimum=False):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} muss eine endliche Zahl sein.")
        if minimum is not None and (value <= minimum if exclusive_minimum else value < minimum):
            raise ValueError(f"{name} liegt unter seiner zulässigen Grenze.")
        if maximum is not None and value > maximum:
            raise ValueError(f"{name} liegt über seiner zulässigen Grenze.")

    @staticmethod
    def _validate_seeds(seeds):
        seeds = tuple(seeds)
        if (not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("Mindestens ein eindeutiger ganzzahliger Seed zwischen 0 und 2**32-1 ist erforderlich.")
        return seeds

    @classmethod
    def _validate_weights(cls, weights, initial_weights=None):
        for field in fields(HeuristicWeights):
            value = getattr(weights, field.name)
            cls._finite_number(value, field.name, cls.MIN_WEIGHT, cls.MAX_WEIGHT)
            if initial_weights is not None and field.name in cls.FIXED_WEIGHT_NAMES and value != initial_weights[field.name]:
                raise ValueError("Die Suchsicherung verändert ein festes lokales Gewicht.")

    @staticmethod
    def _json_copy(value):
        try:
            return json.loads(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise ValueError("Suchparameter und Suchsicherungen müssen endliches JSON enthalten.") from error

    @staticmethod
    def _saved_weights(value):
        names = {field.name for field in fields(HeuristicWeights)}
        if not isinstance(value, dict) or set(value) != names:
            raise ValueError("Die Suchsicherung enthält keinen vollständigen aktuellen Gewichtssatz.")
        try:
            return HeuristicWeights(**value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Die Suchsicherung enthält ungültige lokale Gewichte.") from error

    @staticmethod
    def _tuple_state(value):
        if isinstance(value, (list, tuple)):
            return tuple(LocalHeuristicWeightOptimizer._tuple_state(item) for item in value)
        return value

    def _validate_resume_state(self, state, settings, iterations):
        if not isinstance(state, dict) or state.get("format_version") != 2:
            raise ValueError("Nur Suchsicherungen im Format 2 werden unterstützt; Format 1 wird nicht migriert.")
        if state.get("algorithm") != "one_plus_one_es" or state.get("settings") != settings:
            raise ValueError("Die Suchsicherung gehört zu einer anderen Suche oder anderen Bewertungsbedingungen.")
        required = {"iteration", "target_iterations", "current_weights", "current_evaluation", "step",
            "best_evaluation", "best_memory", "restart_count", "no_improvement_count", "candidates",
            "seed_metrics", "history", "rng_state", "finished", "stop_reason", "candidate_kind"}
        if not required.issubset(state):
            raise ValueError("Die Suchsicherung ist unvollständig.")
        self._positive_integer(state["iteration"], "Gespeicherte Iteration")
        self._positive_integer(state["target_iterations"], "Gespeichertes Suchbudget")
        if state["iteration"] > iterations + 1 or state["iteration"] > state["target_iterations"] + 1:
            raise ValueError("Die gespeicherte Suchrunde passt nicht zum Suchbudget.")
        if state["stop_reason"] not in (None, "budget_exhausted", "no_improvement", "no_valid_parent"):
            raise ValueError("Unbekannter Abbruchgrund in der Suchsicherung.")
        if state["stop_reason"] in ("no_improvement", "no_valid_parent"):
            raise ValueError("Diese Suche erreichte ihre Abbruchgrenze; bitte eine neue Suche starten.")
        if state["stop_reason"] == "budget_exhausted" and iterations <= state["target_iterations"]:
            raise ValueError("Zum Fortsetzen ist ein größeres Gesamtbudget erforderlich.")
        if type(state["finished"]) is not bool:
            raise ValueError("Ungültiger Abschlussstatus in der Suchsicherung.")
        self._finite_number(state["step"], "Gespeicherte Schrittweite", self.MIN_WEIGHT, self.MAX_WEIGHT)
        for name in ("restart_count", "no_improvement_count"):
            if type(state[name]) is not int or state[name] < 0:
                raise ValueError("Ungültiger Zähler in der Suchsicherung.")
        if state["restart_count"] > settings["max_restarts"]:
            raise ValueError("Die Suchsicherung überschreitet das Restartbudget.")
        if state["candidate_kind"] not in ("initial", "mutation", "restart"):
            raise ValueError("Unbekannter Kandidatentyp in der Suchsicherung.")
        initial, count = settings["initial_weights"], len(settings["seeds"])
        self._validate_weights(self._saved_weights(state["current_weights"]), initial)
        current = state["current_evaluation"]
        if current is not None:
            self._saved_evaluation(current, count, initial)
            if current["weights"] != state["current_weights"]:
                raise ValueError("Der gespeicherte Parent passt nicht zu seiner Bewertung.")
        if state["candidate_kind"] == "mutation" and (current is None or not current["valid"]):
            raise ValueError("Eine Mutation benötigt einen gültigen gespeicherten Parent.")
        if state["best_evaluation"] is not None and not self._saved_evaluation(state["best_evaluation"], count, initial).valid:
            raise ValueError("Der gespeicherte beste Satz ist ungültig.")
        if not isinstance(state["best_memory"], list) or not isinstance(state["history"], list):
            raise ValueError("Ungültiges Bewertungsprotokoll in der Suchsicherung.")
        memory = [self._saved_evaluation(item, count, initial) for item in state["best_memory"]]
        if (any(not item.valid for item in memory)
            or any(right.mean_global_cost >= left.mean_global_cost for left, right in zip(memory, memory[1:]))
            or (state["best_memory"][-1] if memory else None) != state["best_evaluation"]):
            raise ValueError("Das Verbesserungs-Memory passt nicht zum gespeicherten Bestwert.")
        if len(state["history"]) != state["iteration"] - 1:
            raise ValueError("Das Suchprotokoll passt nicht zur nächsten Iteration.")
        for index, entry in enumerate(state["history"], start=1):
            if not isinstance(entry, dict) or entry.get("iteration") != index or entry.get("candidate") != 1:
                raise ValueError("Das Suchprotokoll enthält ungültige Kandidatenpositionen.")
            self._saved_evaluation(entry["evaluation"], count, initial)
        candidates, matrix = state["candidates"], state["seed_metrics"]
        if not isinstance(candidates, list) or not isinstance(matrix, list) or len(candidates) > 1 or len(matrix) != len(candidates):
            raise ValueError("Die Suchsicherung muss null oder einen offenen Kandidaten enthalten.")
        if candidates:
            if state["iteration"] > iterations:
                raise ValueError("Der offene Kandidat überschreitet das neue Suchbudget.")
            self._validate_weights(self._saved_weights(candidates[0]), initial)
            if not isinstance(matrix[0], list) or len(matrix[0]) != count:
                raise ValueError("Die gespeicherten Seed-Ergebnisse passen nicht zum Kandidaten.")
            for metrics in matrix[0]:
                if metrics is not None:
                    self._validate_metrics(GlobalSimulationMetrics(**metrics))
        try:
            random.Random().setstate(self._tuple_state(state["rng_state"]))
        except (IndexError, TypeError, ValueError) as error:
            raise ValueError("Die Suchsicherung enthält keinen gültigen Zufallszustand.") from error

    def _saved_evaluation(self, value, seed_count=None, initial_weights=None):
        if not isinstance(value, dict):
            raise ValueError("Die Suchsicherung enthält keine Kandidatenbewertung.")
        weights = self._saved_weights(value["weights"])
        self._validate_weights(weights, initial_weights)
        evaluation = self._evaluate_metrics_by_seed(weights,
            (GlobalSimulationMetrics(**item) for item in value["metrics_by_seed"]))
        if seed_count is not None and len(evaluation.metrics_by_seed) != seed_count:
            raise ValueError("Die gespeicherte Bewertung passt nicht zur Seedanzahl.")
        if self._json_copy(asdict(evaluation)) != self._json_copy(value):
            raise ValueError("Die gespeicherte Kandidatenbewertung passt nicht zu ihren Kennzahlen.")
        return evaluation

    @classmethod
    def _validate_metrics(cls, metrics):
        for name, value in asdict(metrics).items():
            cls._finite_number(value, f"Kennzahl {name}")
        if metrics.unfinished_jobs < 0:
            raise ValueError("unfinished_jobs darf nicht negativ sein.")

    def _collect_metrics(self, weights, seeds, max_simulation_time, row, checkpoint=None):
        """Nur fehlende Seeds ausführen; jeden erfolgreichen Seed sofort sichern."""
        positions = [index for index, item in enumerate(row) if item is None]
        requests = tuple(SimulationRunRequest(HeuristicPolicyFactory(weights), seeds[index],
            max_simulation_time=max_simulation_time, allow_incomplete=True) for index in positions)

        def completed(request_index, result):
            if type(request_index) is not int or not 0 <= request_index < len(positions):
                raise ValueError("Der Runner meldete einen unbekannten Anfrageindex.")
            seed_index = positions[request_index]
            if row[seed_index] is not None:
                return
            self._validate_metrics(result.metrics)
            row[seed_index] = asdict(result.metrics)
            if checkpoint is not None:
                checkpoint()

        run_many = getattr(self.simulation_runner, "run_many", None)
        if requests and callable(run_many):
            results = tuple(run_many(requests, on_completed=completed))
            if len(results) != len(requests):
                raise ValueError("Der Runner muss genau ein Ergebnis je Simulationsanfrage liefern.")
            for index, result in enumerate(results):
                completed(index, result)
        elif requests:
            runner = self.simulation_runner
            has_till = hasattr(runner, "till")
            old_till = runner.till if has_till else None
            try:
                if has_till:
                    runner.till = max_simulation_time
                for request_index, request in enumerate(requests):
                    metrics = runner.run_policy(request.policy_factory(request.seed), request.seed, allow_incomplete=True)
                    self._validate_metrics(metrics)
                    row[positions[request_index]] = asdict(metrics)
                    if checkpoint is not None:
                        checkpoint()
            finally:
                if has_till:
                    runner.till = old_till
        if any(item is None for item in row):
            raise ValueError("Der Kandidat enthält noch unvollständige Seed-Ergebnisse.")

    def select_best_local_weight_set_across_seeds(
        self, local_weight_candidates: Iterable[HeuristicWeights], seeds: Iterable[int],
        iteration_number: int = 0, progress_callback=None,
    ) -> WeightOptimizationResult:
        seed_values = self._validate_seeds(seeds)
        candidates = tuple(dict.fromkeys(local_weight_candidates))
        if not candidates:
            raise ValueError("Mindestens ein Gewichtssatz ist erforderlich.")
        evaluations = []
        for index, weights in enumerate(candidates, start=1):
            if progress_callback is not None:
                progress_callback(iteration_number, None, index - 1, len(candidates))
            evaluation = self.evaluate_local_weights_across_seeds(weights, seed_values)
            evaluations.append(evaluation)
            if progress_callback is not None:
                progress_callback(iteration_number, evaluation, index, len(candidates))
        valid = [item for item in evaluations if item.valid]
        if not valid:
            raise ValueError("Kein gültiger Gewichtssatz gefunden.")
        best = min(valid, key=lambda item: item.mean_global_cost)
        return WeightOptimizationResult(best.weights, best.mean_global_cost, best, tuple(evaluations))

    def evaluate_local_weights_across_seeds(
        self, local_weights: HeuristicWeights, seeds: Iterable[int],
    ) -> WeightEvaluation:
        seed_values = self._validate_seeds(seeds)
        self._validate_weights(local_weights)
        row = [None for _ in seed_values]
        self._collect_metrics(local_weights, seed_values, 10000, row)
        return self._evaluate_metrics_by_seed(local_weights, (GlobalSimulationMetrics(**item) for item in row))

    def _evaluate_metrics_by_seed(
        self, local_weights: HeuristicWeights, metrics_by_seed: Iterable[GlobalSimulationMetrics],
    ) -> WeightEvaluation:
        ordered_metrics = tuple(metrics_by_seed)
        if not ordered_metrics:
            raise ValueError("Mindestens ein Simulationsergebnis ist erforderlich.")
        objective_values = []
        for metrics in ordered_metrics:
            self._validate_metrics(metrics)
            if metrics.unfinished_jobs > 0:
                objective_values.append(None)
            else:
                cost = self.global_evaluation.calculate_weighted_sum_of_metrics_relative_to_baseline(metrics)
                self._finite_number(cost, "Globale Bewertungszahl")
                objective_values.append(float(cost))
        valid = all(value is not None for value in objective_values)
        cost = mean(objective_values) if valid else None
        if valid:
            self._finite_number(cost, "Mittlere globale Bewertungszahl")
        return WeightEvaluation(local_weights, tuple(objective_values), cost, ordered_metrics,
            valid, None if valid else "unfinished_jobs")
