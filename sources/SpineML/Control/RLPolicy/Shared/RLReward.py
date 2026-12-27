from __future__ import annotations

from dataclasses import asdict
import math

from ....GlobalEvaluation.GlobalSimulationEvaluation import (
    GlobalSimulationEvaluation,
    GlobalSimulationMetrics,
    GlobalSimulationWeights,
)
from ....GlobalEvaluation.TotalCost import terminal_reward


class RLReward:
    """Berechnet Produktionskosten und die gemeinsame Basis-Endbewertung."""

    reward_range = (-1.0, 1.0)
    _REFERENCE_NAMES = (
        "makespan",
        "total_tardiness",
        "total_transport_time",
        "tool_change_time",
    )

    def __init__(self, global_evaluation: GlobalSimulationEvaluation) -> None:
        weights = asdict(global_evaluation.weights)
        for name, value in weights.items():
            try:
                value = float(value)
                if not math.isfinite(value) or value < 0:
                    raise ValueError
            except (TypeError, ValueError) as error:
                raise ValueError(f"Gewicht {name!r} muss endlich und mindestens 0 sein.") from error
            weights[name] = value

        baseline = global_evaluation.baseline_reference_values
        if baseline is None:
            raise ValueError("Vor RLReward müssen die Baseline-Referenzwerte feststehen.")

        references = {}
        for name in self._REFERENCE_NAMES:
            try:
                value = float(baseline[name])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Referenzwert {name!r} muss vorhanden, endlich und größer als 0 sein.") from error
            references[name] = value

        checked_weights = GlobalSimulationWeights(**weights)
        self._evaluation = GlobalSimulationEvaluation(
            checked_weights,
            baseline_reference_values=references,
        )

    def evaluate(
        self,
        metrics: GlobalSimulationMetrics,
        *,
        terminated: bool,
        truncated: bool,
    ) -> tuple[float, dict[str, float | str]]:
        """Bewertet den Abschluss; den Kostenreward des Webtrainings berechnet das Environment."""
        if not terminated and not truncated:
            raise ValueError(
                "RLReward.evaluate() ist nur für das Episodenende vorgesehen; "
                "Zwischenschritte haben die Belohnung 0."
            )
        if terminated and metrics.unfinished_jobs > 0:
            raise ValueError(
                "Eine erfolgreich beendete Episode darf keine unfertigen Jobs enthalten."
            )

        global_cost = float(
            self._evaluation.calculate_weighted_sum_of_metrics_relative_to_baseline(
                metrics
            )
        )
        if not math.isfinite(global_cost) or global_cost < 0.0:
            raise ValueError("Die globalen RL-Kosten müssen endlich und nichtnegativ sein.")

        reward = terminal_reward(
            global_cost, metrics.completed_jobs, metrics.unfinished_jobs, terminated,
        )
        return reward, {
            "global_cost": global_cost,
            "reward_reason": "truncated" if truncated else "completed",
        }
