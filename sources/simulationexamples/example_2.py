"""Eigenständige Spine-Fabrik mit verteilten Maschinen und zwei Endprodukten."""

from SpineML import (
    Corridor, Layout, Machine, MachineType, OperationType, Order,
    ProductType, Scenario, ToolType, simulate,
)

EXAMPLE_TITLE = "Verteilte Zweikorridor-Fabrik"
EXAMPLE_DESCRIPTION = "Zwei Seitenkorridore, drei Maschinen, zwei Endprodukte und drei Jobs."

basic = MachineType("EX2 Grundbearbeitung")
finishing = MachineType("EX2 Endbearbeitung")
rough_tool = ToolType("EX2 Fraeswerkzeug", 1, 1, 100)
finish_tool = ToolType("EX2 Endwerkzeug", 1, 1, 100)
blank_a = ProductType("EX2 Rohteil A", 10, 8, 8, 2)
intermediate_a = ProductType("EX2 Zwischenprodukt A", 10, 8, 8, 2)
finished_a = ProductType("EX2 Fertigteil A", 10, 8, 8, 2)
blank_b = ProductType("EX2 Rohteil B", 8, 10, 8, 2)
finished_b = ProductType("EX2 Fertigteil B", 8, 10, 8, 2)

OperationType("EX2 A vorbearbeiten", 3, 2, basic, rough_tool, blank_a, intermediate_a)
OperationType("EX2 A fertigstellen", 4, 1, finishing, finish_tool, intermediate_a, finished_a)
OperationType("EX2 B direkt fertigen", 5, 2, finishing, finish_tool, blank_b, finished_b)

scenario = Scenario("EX2 Gemischte Dreier-Serie")
# Knappe Fristen liefern auch für die Zeitreferenzen messbare Verspätung.
Order("EX2 Auftrag A", 2, 0, 15, finished_a, scenario)
Order("EX2 Auftrag B", 1, 2, 20, finished_b, scenario)

layout = Layout("EX2 Spine mit zwei Seitenkorridoren", 1, 1, 16)
near = Corridor("EX2 Naher Korridor", 3, 1, 1, layout)
far = Corridor("EX2 Ferner Korridor", 4, 2, 1, layout)
Machine("EX2 Nahe Grundmaschine", basic, near, True, 2, 2,
        tool_types=[rough_tool], defect_probability=0.0)
Machine("EX2 Endmaschine", finishing, far, True, 2, 2,
        tool_types=[finish_tool], defect_probability=0.0)
# Eine weitere Grundmaschine eröffnet eine räumliche Bearbeitungsalternative.
Machine("EX2 Ferne Grundmaschine", basic, far, False, 2, 2,
        tool_types=[rough_tool], defect_probability=0.0)

if __name__ == "__main__":
    simulate(layout, scenario, till=500, animation_speed=5)
