class Scenario:

    """Representation of scenarios for evaluation."""

    def __init__(self, name: str) -> None:

        from .Order import Order

        self.name = name

        self.orders: list[Order] = []

        SCENARIOS.append(self)

    def __repr__(self) -> str:

        return f"{self.name}"

SCENARIOS: list[Scenario] = []

