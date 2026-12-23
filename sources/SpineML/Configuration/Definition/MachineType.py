class MachineType:

    """Representation of machine types."""

    from .ToolType import ToolType

    def __init__(self, name: str) :

        from .OperationType import OperationType

        from ..Solution import Machine

        self.name = name

        self.machines: list[Machine] = []
        self.operations: list[OperationType] = []

        MACHINE_TYPES.append(self)

    def __repr__(self) -> str:

        return f"{self.name}"

    def computeToolTypes(self) -> list[ToolType]:

        """Compute tool types for this machine type from operation types."""

        from .ToolType import ToolType

        tool_types: list[ToolType] = []
        for operation in self.operations:
            if operation.tool_type not in tool_types:
                tool_types.append(operation.tool_type)
        return tool_types

MACHINE_TYPES: list[MachineType] = []

