class Layout:

    """Representation of layouts with corridors."""

    def __init__(self, name: str, storage_out_time: int, storage_in_time: int, storage_capacity: int) -> None:

        from .Corridor import Corridor

        self.name = name
        self.storage_capacity = storage_capacity
        self.storage_out_time = storage_out_time
        self.storage_in_time = storage_in_time

        self.corridors: list[Corridor] = []

        LAYOUTS.append(self)

    def __repr__(self) -> str:

        return f"{self.name}"

LAYOUTS: list[Layout] = []

