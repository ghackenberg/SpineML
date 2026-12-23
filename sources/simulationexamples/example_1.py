"""Kleine eigenständige Spine-Fabrik für Optimierung und Funktionstests."""

from SpineML import (
    Corridor, Layout, Machine, MachineType, OperationType, Order,
    ProductType, Scenario, ToolType, simulate,
)

EXAMPLE_TITLE = "Kompakte Spine-Fabrik"
EXAMPLE_DESCRIPTION = "Ein Seitenkorridor, zwei Bearbeitungsalternativen und zwei Jobs."

basic = MachineType("EX1 Grundbearbeitung")
precision = MachineType("EX1 Praezisionsbearbeitung")
tool = ToolType("EX1 Universalwerkzeug", 1, 1, 100)
blank = ProductType("EX1 Rohteil", 8, 8, 8, 1)
finished = ProductType("EX1 Fertigteil", 8, 8, 8, 1)

# Zwei technisch mögliche Wege zum selben Endprodukt.
OperationType("EX1 Schnellbearbeitung", 3, 2, basic, tool, blank, finished)
OperationType("EX1 Praezisionsweg", 5, 1, precision, tool, blank, finished)

scenario = Scenario("EX1 Kleine Zweier-Serie")
# Die knappe Frist macht Verspätung als Bewertungsziel messbar.
Order("EX1 Auftrag", 2, 0, 8, finished, scenario)

layout = Layout("EX1 Kompakte Spine", 1, 1, 12)
corridor = Corridor("EX1 Seitenkorridor", 4, 1, 1, layout)
Machine("EX1 Grundmaschine", basic, corridor, True, 2, 2,
        tool_types=[tool], defect_probability=0.0)
Machine("EX1 Praezisionsmaschine", precision, corridor, False, 2, 2,
        tool_types=[tool], defect_probability=0.0)

if __name__ == "__main__":
    simulate(layout, scenario, till=500, animation_speed=5)
