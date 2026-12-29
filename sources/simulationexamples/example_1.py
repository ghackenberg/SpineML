"""Kleine Spine-Fabrik mit konkurrierenden Routen und knappen Puffern."""

from SpineML import (
    Corridor, Layout, Machine, MachineType, OperationType, Order,
    ProductType, Scenario, ToolType, simulate,
)

EXAMPLE_TITLE = "Kompakte Spine-Fabrik"
EXAMPLE_DESCRIPTION = (
    "Ein Seitenkorridor, vier Maschinen, zwei Bearbeitungsalternativen "
    "und sieben Jobs mit unterschiedlichen Fristen."
)

basic = MachineType("EX1 Grundbearbeitung")
precision = MachineType("EX1 Praezisionsbearbeitung")
tool = ToolType("EX1 Universalwerkzeug", 1, 1, 100)
blank = ProductType("EX1 Rohteil", 8, 8, 8, 1)
finished = ProductType("EX1 Fertigteil", 8, 8, 8, 1)

# Die nahe Maschine spart Transport, die weiter entfernte Bearbeitungszeit.
OperationType("EX1 Nahbearbeitung", 16, 2, basic, tool, blank, finished)
OperationType("EX1 Schnellbearbeitung", 3, 1, precision, tool, blank, finished)

scenario = Scenario("EX1 Kleine Serie")
# Eil- und Normalaufträge konkurrieren um dieselben Maschinen und Puffer.
Order("EX1 Normalauftrag", 4, 0, 85, finished, scenario)
Order("EX1 Eilauftrag", 3, 4, 50, finished, scenario)

layout = Layout("EX1 Kompakte Spine", 1, 1, 8)
corridor = Corridor("EX1 Seitenkorridor", 3, 1, 1, layout)
# Links teilen zwei Maschinen einen Arm; die schnelle Maschine liegt weiter hinten.
Machine("EX1 Nahmaschine", basic, corridor, True, 2, 1,
        tool_types=[tool], defect_probability=0.0)
Machine("EX1 Schnellmaschine", precision, corridor, True, 2, 1,
        tool_types=[tool], defect_probability=0.0)
# Rechts gibt es dieselben Alternativen mit einem eigenen Roboterarm.
Machine("EX1 Rechte Nahmaschine", basic, corridor, False, 2, 1,
        tool_types=[tool], defect_probability=0.0)
Machine("EX1 Rechte Schnellmaschine", precision, corridor, False, 2, 1,
        tool_types=[tool], defect_probability=0.0)

if __name__ == "__main__":
    simulate(layout, scenario, till=500, animation_speed=5)
