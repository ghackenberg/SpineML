from __future__ import annotations

from dataclasses import dataclass
import random

from ..ActionGeneration.SpineActionGenerator import SpineActionGenerator
from .HeuristicActionSelector import HeuristicActionSelector
from .HeuristicPolicy import HeuristicPolicy
from .HeuristicWeights import HeuristicWeights
from .LocalHeuristicActionEvaluator import LocalHeuristicActionEvaluator


@dataclass(frozen=True)
class HeuristicPolicyFactory:
    """Erstellt je Seed eine frische heuristische Policy mit diesem Gewichtssatz."""

    weights: HeuristicWeights = HeuristicWeights()

    def __call__(self, seed: int) -> HeuristicPolicy:
        generator = SpineActionGenerator()
        evaluator = LocalHeuristicActionEvaluator(
            self.weights, action_generator=generator,
        )
        random_generator = random.Random(seed)
        selector = HeuristicActionSelector(rng=random_generator)
        policy = HeuristicPolicy(
            action_generator=generator,
            action_evaluator=evaluator,
            action_selector=selector,
        )
        return policy
