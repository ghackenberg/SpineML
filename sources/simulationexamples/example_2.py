"""Zweikorridor-Fabrik mit konkurrierenden Routen und Werkzeugwechseln."""

from SpineML import (
    Corridor, Layout, Machine, MachineType, OperationType, Order,
    ProductType, Scenario, ToolType, simulate,
)

EXAMPLE_TITLE = "Verteilte Zweikorridor-Fabrik"
EXAMPLE_DESCRIPTION = "Zwei Seitenkorridore, acht Maschinen, zwei Endprodukte und acht Jobs."

basic = MachineType("EX2 Grundbearbeitung")
finishing = MachineType("EX2 Endbearbeitung")
rough_tool = ToolType("EX2 Fraeswerkzeug", 2, 2, 12)
finish_tool = ToolType("EX2 Endwerkzeug A", 3, 2, 12)
finish_tool_b = ToolType("EX2 Endwerkzeug B", 2, 2, 12)
blank_a = ProductType("EX2 Rohteil A", 10, 8, 8, 2)
intermediate_a = ProductType("EX2 Zwischenprodukt A", 10, 8, 8, 2)
finished_a = ProductType("EX2 Fertigteil A", 10, 8, 8, 2)
blank_b = ProductType("EX2 Rohteil B", 8, 10, 8, 2)
intermediate_b = ProductType("EX2 Zwischenprodukt B", 8, 10, 8, 2)
finished_b = ProductType("EX2 Fertigteil B", 8, 10, 8, 2)

# Kurze zweistufige Routen konkurrieren mit längeren Direktbearbeitungen:
# weniger Bearbeitungszeit bedeutet einen zusätzlichen Transport und Maschinenbesuch.
OperationType("EX2 A vorbearbeiten", 4, 3, basic, rough_tool, blank_a, intermediate_a)
OperationType("EX2 A fertigstellen", 4, 3, finishing, finish_tool, intermediate_a, finished_a)
OperationType("EX2 A direkt fertigen", 14, 4, finishing, finish_tool, blank_a, finished_a)
OperationType("EX2 B vorbearbeiten", 3, 3, basic, rough_tool, blank_b, intermediate_b)
OperationType("EX2 B fertigstellen", 6, 4, finishing, finish_tool_b, intermediate_b, finished_b)
OperationType("EX2 B direkt fertigen", 12, 4, basic, rough_tool, blank_b, finished_b)

scenario = Scenario("EX2 Gemischte Achter-Serie")
# Überlappende Aufträge erzeugen Warteschlangen; knappe Fristen messbare Verspätung.
Order("EX2 Auftrag A frueh", 2, 0, 18, finished_a, scenario)
Order("EX2 Auftrag B frueh", 2, 0, 22, finished_b, scenario)
Order("EX2 Auftrag A spaet", 2, 6, 26, finished_a, scenario)
Order("EX2 Auftrag B spaet", 2, 10, 30, finished_b, scenario)

layout = Layout("EX2 Spine mit zwei Seitenkorridoren", 1, 1, 24)
near = Corridor("EX2 Naher Korridor", 4, 1, 1, layout)
far = Corridor("EX2 Ferner Korridor", 4, 3, 2, layout)
# Beide Korridore bieten beide Maschinentypen: kurze Wege gegen freie Puffer.
Machine("EX2 Nahe Grundmaschine", basic, near, True, 3, 2,
        tool_types=[rough_tool], defect_probability=0.0)
Machine("EX2 Nahe Endmaschine", finishing, near, False, 3, 2,
        tool_types=[finish_tool, finish_tool_b], defect_probability=0.0)
Machine("EX2 Ferne Grundmaschine", basic, far, False, 3, 2,
        tool_types=[rough_tool], defect_probability=0.0)
# A und B benötigen verschiedene Endwerkzeuge; die Reihenfolge beeinflusst Rüstzeiten.
Machine("EX2 Ferne Endmaschine", finishing, far, True, 3, 2,
        tool_types=[finish_tool, finish_tool_b], defect_probability=0.0)

# Eine zweite Maschine je Typ und Korridor bietet weitere Ausweichmöglichkeiten.
Machine("EX2 Zweite nahe Grundmaschine", basic, near, True, 3, 2,
        tool_types=[rough_tool], defect_probability=0.0)
Machine("EX2 Zweite nahe Endmaschine", finishing, near, False, 3, 2,
        tool_types=[finish_tool, finish_tool_b], defect_probability=0.0)
Machine("EX2 Zweite ferne Grundmaschine", basic, far, False, 3, 2,
        tool_types=[rough_tool], defect_probability=0.0)
Machine("EX2 Zweite ferne Endmaschine", finishing, far, True, 3, 2,
        tool_types=[finish_tool, finish_tool_b], defect_probability=0.0)

if __name__ == "__main__":
    simulate(layout, scenario, till=500, animation_speed=5)
