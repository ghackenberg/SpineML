from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, replace
import json
import math
from statistics import mean
from typing import Iterable

from ..HeuristicPolicyFactory import HeuristicPolicyFactory
from ..HeuristicWeights import HeuristicWeights
from ....GlobalEvaluation.GlobalSimulationEvaluation import (
    GlobalSimulationEvaluation,
    GlobalSimulationMetrics,
)
from ....SimulationExecution.ParallelSimulationRunner import SimulationRunRequest


@dataclass(frozen=True)
class WeightEvaluation:
    """Ein Gewichtssatz mit Kennzahlen je Seed, Bewertungszahlen und ihrem Mittelwert."""
    weights: HeuristicWeights
    objective_values: tuple[float, ...]
    mean_global_cost: float
    metrics_by_seed: tuple[GlobalSimulationMetrics, ...] = ()


@dataclass(frozen=True)
class WeightOptimizationResult:
    """Bester Gewichtssatz, seine Bewertung und die gespeicherten Gewichtssatzbewertungen."""
    best_weights: HeuristicWeights
    best_mean_global_cost: float
    best_evaluation: WeightEvaluation
    evaluations: tuple[WeightEvaluation, ...]


class LocalHeuristicWeightOptimizer:
    """Sucht lokale Gewichtssätze mit einer kleinen mittleren globalen Bewertungszahl."""

    # Speichert den Runner für Simulationsläufe und die globale Bewertung ihrer Kennzahlen.
    def __init__(self, simulation_runner, global_evaluation: GlobalSimulationEvaluation):
        self.simulation_runner = simulation_runner
        self.global_evaluation = global_evaluation

    # Erstellt und prüft in mehreren Iterationen lokale Gewichtssätze.
    # Für die Auswahl zählt der Mittelwert der globalen Bewertungszahlen über die Seeds.
    def optimize_iteratively(
        self,
        initial_local_weights: HeuristicWeights,
        seeds: Iterable[int],
        iterations: int = 5,
        initial_local_weight_step_fraction: float = 0.25,
        exploration_candidate_count: int = 10,
        restart_after_no_improvement: int = 2,
        stop_after_no_improvement: int | None = 6,
        progress_callback=None,
        *,
        search_seed: int = 0,
        resume_state=None,
        checkpoint_callback=None,
    ) -> WeightOptimizationResult:
        seed_values = tuple(seeds)
        if not seed_values:
            raise ValueError("Mindestens ein Seed ist erforderlich.")
        if type(iterations) is not int or iterations < 1:
            raise ValueError("iterations muss mindestens 1 sein.")
        if type(search_seed) is not int or not 0 <= search_seed < 2**32:
            raise ValueError("Der Such-Seed muss eine ganze Zahl zwischen 0 und 2**32-1 sein.")
        exploration_rng = random.Random(search_seed)
        settings = {
            "seeds": list(seed_values), "initial_weights": asdict(initial_local_weights),
            "initial_step": initial_local_weight_step_fraction,
            "exploration_candidates": exploration_candidate_count,
            "restart_after_no_improvement": restart_after_no_improvement,
            "stop_after_no_improvement": stop_after_no_improvement, "search_seed": search_seed,
            "global_weights": asdict(self.global_evaluation.weights),
            "baseline_reference_values": self.global_evaluation.baseline_reference_values,
        }
        if resume_state is None:
            state = {"format_version": 1, "settings": settings, "iteration": 1,
                     "target_iterations": iterations, "current_weights": asdict(initial_local_weights),
                     "step": initial_local_weight_step_fraction, "best_evaluation": None,
                     "best_memory": [], "restart_count": 0, "no_improvement_count": 0,
                     "candidates": [], "seed_metrics": [], "history": [],
                     "rng_state": exploration_rng.getstate(), "finished": False, "stop_reason": None}
        else:
            # JSON-Kopieren entfernt veränderliche Verweise auf die Websitzung.
            state = json.loads(json.dumps(resume_state, allow_nan=False))
            if state.get("format_version") != 1 or state.get("settings") != settings:
                raise ValueError("Die Suchsicherung gehört zu anderen Gewichten, Seeds oder Bewertungsbedingungen.")
            if type(state.get("iteration")) is not int or not 1 <= state["iteration"] <= iterations + 1:
                raise ValueError("Die gespeicherte Suchrunde passt nicht zum Suchbudget.")
            if state.get("stop_reason") == "no_improvement":
                raise ValueError("Diese Suche erreichte ihre Abbruchgrenze; weitere Runden benötigen eine neue Suche ab dem besten Satz.")
            state["target_iterations"] = iterations
            state["finished"] = False
            exploration_rng.setstate(self._tuple_state(state["rng_state"]))

        def checkpoint():
            state["rng_state"] = exploration_rng.getstate()
            if checkpoint_callback is not None:
                checkpoint_callback(deepcopy(state))

        while state["iteration"] <= iterations:
            iteration_number = state["iteration"]
            if not state["candidates"]:
                current = HeuristicWeights(**state["current_weights"])
                candidates = list(self.neighboring_weights(current, state["step"]))
                candidates.extend(self.random_local_weight_candidates(exploration_candidate_count, exploration_rng))
                # Der unveränderte Satz kann mit einer begrenzten Variante übereinstimmen.
                candidates = list(dict.fromkeys(candidates))
                state["candidates"] = [asdict(item) for item in candidates]
                state["seed_metrics"] = [[None for _ in seed_values] for _ in candidates]
                checkpoint()
            candidates = [HeuristicWeights(**item) for item in state["candidates"]]
            matrix = state["seed_metrics"]
            if len(matrix) != len(candidates) or any(len(row) != len(seed_values) for row in matrix):
                raise ValueError("Die gespeicherten Seed-Ergebnisse passen nicht zu den Kandidaten.")
            evaluations = [None for _ in candidates]
            if progress_callback is not None:
                progress_callback(iteration_number, None, 0, len(candidates))

            def finish_candidate(index):
                if evaluations[index] is not None or any(item is None for item in matrix[index]):
                    return
                metrics = [GlobalSimulationMetrics(**item) for item in matrix[index]]
                evaluation = self._evaluate_metrics_by_seed(candidates[index], metrics)
                evaluations[index] = evaluation
                if not any(item["iteration"] == iteration_number and item["candidate"] == index + 1
                           for item in state["history"]):
                    state["history"].append({"iteration": iteration_number, "candidate": index + 1,
                                             "evaluation": asdict(evaluation)})
                if progress_callback is not None:
                    progress_callback(iteration_number, evaluation, index + 1, len(candidates))

            # Gesicherte Seed-Läufe werden nur eingelesen, nicht erneut simuliert.
            requests, positions = [], []
            for candidate_index, weights in enumerate(candidates):
                finish_candidate(candidate_index)
                for seed_index, seed in enumerate(seed_values):
                    if matrix[candidate_index][seed_index] is None:
                        requests.append(SimulationRunRequest(HeuristicPolicyFactory(weights), seed))
                        positions.append((candidate_index, seed_index))

            def completed(index, result):
                candidate_index, seed_index = positions[index]
                if matrix[candidate_index][seed_index] is not None:
                    return
                metrics = asdict(result.metrics)
                if any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) for value in metrics.values()):
                    raise ValueError("Ein Simulationsergebnis enthält keine endlichen Kennzahlen.")
                matrix[candidate_index][seed_index] = metrics
                finish_candidate(candidate_index)
                checkpoint()

            run_many = getattr(self.simulation_runner, "run_many", None)
            if requests and callable(run_many):
                results = tuple(run_many(tuple(requests), on_completed=completed))
                if len(results) != len(requests):
                    raise ValueError("Der Runner muss genau ein Ergebnis je Simulationsanfrage liefern.")
                for index, result in enumerate(results):
                    completed(index, result)
            elif requests:
                for index, request in enumerate(requests):
                    metrics = self.simulation_runner.run_policy(request.policy_factory(request.seed), request.seed)
                    candidate_index, seed_index = positions[index]
                    matrix[candidate_index][seed_index] = asdict(metrics)
                    finish_candidate(candidate_index)
                    checkpoint()
            if any(item is None for item in evaluations):
                raise ValueError("Die Suchrunde enthält noch unvollständige Kandidaten.")
            iteration_best = min(evaluations, key=lambda item: item.mean_global_cost)
            previous = state["best_evaluation"]
            if previous is None or iteration_best.mean_global_cost < previous["mean_global_cost"]:
                state["best_evaluation"] = asdict(iteration_best)
                state["best_memory"].append(asdict(iteration_best))
                state["current_weights"] = asdict(iteration_best.weights)
                state["step"] /= 2.0
                state["restart_count"] = 0
                state["no_improvement_count"] = 0
            else:
                state["restart_count"] += 1
                state["no_improvement_count"] += 1
                if stop_after_no_improvement is not None and state["no_improvement_count"] >= stop_after_no_improvement:
                    state["stop_reason"] = "no_improvement"
                elif state["restart_count"] >= restart_after_no_improvement:
                    state["step"] = initial_local_weight_step_fraction
                    state["restart_count"] = 0
            state["iteration"] += 1
            state["candidates"] = []
            state["seed_metrics"] = []
            state["finished"] = state["iteration"] > iterations or state["stop_reason"] is not None
            checkpoint()
            if state["finished"]:
                break

        best_evaluation = self._saved_evaluation(state["best_evaluation"])
        return WeightOptimizationResult(
            best_weights=best_evaluation.weights,
            best_mean_global_cost=best_evaluation.mean_global_cost,
            best_evaluation=best_evaluation,
            evaluations=tuple(self._saved_evaluation(item) for item in state["best_memory"]),
        )

    @staticmethod
    def _tuple_state(value):
        if isinstance(value, (list, tuple)):
            return tuple(LocalHeuristicWeightOptimizer._tuple_state(item) for item in value)
        return value

    def _saved_evaluation(self, value):
        if not isinstance(value, dict):
            raise ValueError("Die Suchsicherung enthält noch keinen besten Gewichtssatz.")
        evaluation = self._evaluate_metrics_by_seed(HeuristicWeights(**value["weights"]),
            [GlobalSimulationMetrics(**item) for item in value["metrics_by_seed"]])
        if list(evaluation.objective_values) != list(value["objective_values"]) or evaluation.mean_global_cost != value["mean_global_cost"]:
            raise ValueError("Die gespeicherte Kandidatenbewertung passt nicht zu ihren Kennzahlen.")
        return evaluation

    # Erzeugt den aktuellen Gewichtssatz und zwei Varianten pro Gewicht.
    # Pro Variante wird nur dieses eine Gewicht neu gesetzt; die übrigen bleiben unverändert.
    def neighboring_weights(
        self,
        local_weights: HeuristicWeights,
        weight_step_fraction: float,
    ) -> tuple[HeuristicWeights, ...]:
        neighbors = [local_weights]
        for weight_field in fields(local_weights):
            field_name = weight_field.name
            current_value = float(getattr(local_weights, field_name))
            # Erlaubter Bereich: 0.000001 bis 1.0; doppelte Sätze werden später entfernt.
            lower_value = max(1e-6, current_value - weight_step_fraction)
            higher_value = min(1.0, current_value + weight_step_fraction)
            neighbors.append(replace(local_weights, **{field_name: lower_value}))
            neighbors.append(replace(local_weights, **{field_name: higher_value}))
        return tuple(neighbors)

    # Erzeugt candidate_count vollständige Gewichtssätze mit zufälligen Werten.
    # Mehrere Gewichte können dabei gleichzeitig vom Ausgangssatz der Suche abweichen.
    def random_local_weight_candidates(
        self,
        candidate_count: int,
        rng: random.Random,
    ) -> tuple[HeuristicWeights, ...]:
        candidates = []
        for _ in range(candidate_count):
            values = {}
            for weight_field in fields(HeuristicWeights):
                field_name = weight_field.name
                upper_limit = 1.0
                if field_name == "wait_action_weight":
                    upper_limit = 0.1
                random_fraction = rng.random()
                values[field_name] = 1e-6 + random_fraction * (upper_limit - 1e-6)
            candidates.append(HeuristicWeights(**values))
        return tuple(candidates)

    # Prüft jeden unterschiedlichen Gewichtssatz mit allen Seeds und wählt
    # den Satz mit der kleinsten mittleren globalen Bewertungszahl.
    def select_best_local_weight_set_across_seeds(
        self,
        local_weight_candidates: Iterable[HeuristicWeights],
        seeds: Iterable[int],
        iteration_number: int = 0,
        progress_callback=None,
    ) -> WeightOptimizationResult:
        seed_values = tuple(seeds)
        if not seed_values:
            raise ValueError("Mindestens ein Seed ist erforderlich.")
        # Entfernt doppelte Gewichtssätze und behält die Reihenfolge bei.
        unique_candidates = []
        seen_candidates = set()
        for candidate in local_weight_candidates:
            if candidate not in seen_candidates:
                seen_candidates.add(candidate)
                unique_candidates.append(candidate)
        candidate_list = tuple(unique_candidates)
        total_candidates = len(candidate_list)
        if not total_candidates:
            raise ValueError("Mindestens ein Gewichtssatz ist erforderlich.")

        run_many = getattr(self.simulation_runner, "run_many", None)
        if callable(run_many):
            # Alle Gewichtssatz-Seed-Paare gemeinsam ausführen lassen.
            evaluations = self._evaluate_candidates_with_run_many(
                candidate_list,
                seed_values,
                run_many,
                iteration_number,
                progress_callback,
            )
        else:
            # Ohne Prozesspool: Gewichtssätze nacheinander prüfen.
            evaluations = []
            for candidate_number, local_weights in enumerate(candidate_list, start=1):
                if progress_callback is not None:
                    progress_callback(iteration_number, None, candidate_number, total_candidates)
                evaluation = self.evaluate_local_weights_across_seeds(
                    local_weights,
                    seed_values,
                )
                evaluations.append(evaluation)
                if progress_callback is not None:
                    progress_callback(iteration_number, evaluation, candidate_number, total_candidates)
        best_evaluation = evaluations[0]

        # Wählt den kleinsten Mittelwert. Bei Gleichstand bleibt der zuerst geprüfte Satz.
        for evaluation in evaluations:
            if evaluation.mean_global_cost < best_evaluation.mean_global_cost:
                best_evaluation = evaluation
        return WeightOptimizationResult(
            best_weights=best_evaluation.weights,
            best_mean_global_cost=best_evaluation.mean_global_cost,
            best_evaluation=best_evaluation,
            evaluations=tuple(evaluations),
        )

    # Führt für jeden Gewichtssatz einen Simulationslauf pro Seed über run_many() aus.
    # Berechnet pro Gewichtssatz die globalen Bewertungszahlen und deren Mittelwert.
    def _evaluate_candidates_with_run_many(
        self,
        candidates: tuple[HeuristicWeights, ...],
        seeds: tuple[int, ...],
        run_many,
        iteration_number: int,
        progress_callback,
    ) -> list[WeightEvaluation]:
        seed_count = len(seeds)
        total_candidates = len(candidates)
        # Erstellt für jede Kombination aus Gewichtssatz und Seed einen Auftrag mit Policy-Factory und Seed.
        request_list = []
        for weights in candidates:
            for seed in seeds:
                request_list.append(SimulationRunRequest(HeuristicPolicyFactory(weights), seed))
        requests = tuple(request_list)
        # Seedpositionen statt Seedwerte als Schlüssel erhalten auch doppelte Seeds.
        metrics_by_candidate = []
        evaluations = []
        for _ in candidates:
            metrics_by_candidate.append({})
            evaluations.append(None)

        if progress_callback is not None:
            progress_callback(iteration_number, None, 0, total_candidates)

        def record_completed_run(request_index, result):
            # run_many ruft diese Funktion im Elternprozess auf, nicht im Worker.
            candidate_index = request_index // seed_count
            seed_index = request_index % seed_count
            candidate_metrics = metrics_by_candidate[candidate_index]
            if seed_index in candidate_metrics:
                return
            # Speichert die Produktionskennzahlen dieses Seed-Laufs für den zugehörigen Gewichtssatz.
            candidate_metrics[seed_index] = result.metrics
            if len(candidate_metrics) != seed_count:
                return

            # Mittelwerte immer in der ursprünglichen Seedreihenfolge berechnen.
            ordered_metrics = []
            for index in range(seed_count):
                ordered_metrics.append(candidate_metrics[index])
            evaluation = self._evaluate_metrics_by_seed(
                candidates[candidate_index],
                tuple(ordered_metrics),
            )
            evaluations[candidate_index] = evaluation
            if progress_callback is not None:
                progress_callback(
                    iteration_number,
                    evaluation,
                    candidate_index + 1,
                    total_candidates,
                )

        results = tuple(run_many(requests, on_completed=record_completed_run))
        if len(results) != len(requests):
            raise ValueError("Der Runner muss genau ein Ergebnis je Simulationsanfrage liefern.")
        # Auch Runner ohne Abschlussmeldungen unterstützen; keine Ergebnisse doppelt zählen.
        for request_index, result in enumerate(results):
            record_completed_run(request_index, result)
        completed_evaluations = []
        for evaluation in evaluations:
            if evaluation is not None:
                completed_evaluations.append(evaluation)
        return completed_evaluations

    # Führt für einen Gewichtssatz einen Produktionslauf pro Seed aus.
    # Berechnet je Lauf eine globale Bewertungszahl und danach deren Mittelwert.
    def evaluate_local_weights_across_seeds(
        self,
        local_weights: HeuristicWeights,
        seeds: Iterable[int],
    ) -> WeightEvaluation:
        seed_values = tuple(seeds)
        if not seed_values:
            raise ValueError("Mindestens ein Seed ist erforderlich.")
        run_many = getattr(self.simulation_runner, "run_many", None)
        if callable(run_many):
            request_list = []
            for seed in seed_values:
                request_list.append(SimulationRunRequest(HeuristicPolicyFactory(local_weights), seed))
            requests = tuple(request_list)
            results = tuple(run_many(requests))
            if len(results) != len(requests):
                raise ValueError("Der Runner muss genau ein Ergebnis je Simulationsanfrage liefern.")
            collected_metrics = []
            for result in results:
                collected_metrics.append(result.metrics)
            metrics_by_seed = tuple(collected_metrics)
        else:
            # Jeweils einen Lauf simulieren und bewerten, bevor der nächste startet.
            def simulate_metrics_by_seed():
                for seed in seed_values:
                    metrics = self.simulation_runner.run_policy(
                        HeuristicPolicyFactory(local_weights)(seed), seed
                    )
                    yield metrics

            metrics_by_seed = simulate_metrics_by_seed()
        return self._evaluate_metrics_by_seed(local_weights, metrics_by_seed)

    # Bewertet die Kennzahlen je Seed und bildet den Mittelwert der Bewertungszahlen.
    def _evaluate_metrics_by_seed(
        self,
        local_weights: HeuristicWeights,
        metrics_by_seed: Iterable[GlobalSimulationMetrics],
    ) -> WeightEvaluation:
        ordered_metrics = []
        objective_values = []
        for metrics in metrics_by_seed:
            ordered_metrics.append(metrics)
            objective_values.append(
                self.global_evaluation.calculate_weighted_sum_of_metrics_relative_to_baseline(
                    metrics
                )
            )
        if not ordered_metrics:
            raise ValueError("Mindestens ein Simulationsergebnis ist erforderlich.")
        objective_values_tuple = tuple(objective_values)
        mean_global_cost = mean(objective_values_tuple)
        return WeightEvaluation(
            weights=local_weights,
            objective_values=objective_values_tuple,
            mean_global_cost=mean_global_cost,
            metrics_by_seed=tuple(ordered_metrics),
        )
