"""Mixed production with 24 machines and alternative processing routes."""
import salabim as sim
from SpineML import (Corridor, Layout, Machine, MachineType, OperationType,
                     Order, ProductType, Scenario, ToolType, simulate)

EXAMPLE_DESCRIPTION = "24 Maschinen in 6 Seitenkorridoren, 36 Jobs und 3 Endprodukte mit alternativen Bearbeitungswegen."

basic = MachineType("Basic machining")
precision = MachineType("Precision machining")
drilling = MachineType("Drilling")
finishing = MachineType("Finishing")
rough_tool = ToolType("Roughing tool", 3, 2, 48)
milling_tool = ToolType("Milling tool", 2, 2, 32)
precision_tool = ToolType("Precision tool", 3, 3, 36)
drill_tool = ToolType("Drill tool", 1, 2, 28)
polishing_tool = ToolType("Polishing tool", 2, 2, 40)
blank_a = ProductType("Blank A", 12, 12, 12, 5)
blank_b = ProductType("Blank B", 14, 14, 12, 6)
base_body = ProductType("Base body", 16, 16, 12, 6)
milled_body = ProductType("Milled body", 18, 16, 12, 7)
drilled_body = ProductType("Drilled body", 16, 18, 12, 7)
finished_housing = ProductType("Finished housing", 18, 16, 12, 7)
finished_bracket = ProductType("Finished bracket", 16, 18, 12, 7)
polished_part = ProductType("Polished part", 16, 16, 12, 6)
OperationType("Rough blank A", 3, 8, basic, rough_tool, blank_a, base_body)
OperationType("Precision blank A", 7, 4, precision, precision_tool, blank_a, base_body)
OperationType("Rough blank B", 5, 6, basic, milling_tool, blank_b, base_body)
OperationType("Basic housing milling", 8, 8, basic, milling_tool, base_body, milled_body)
OperationType("Precision housing milling", 5, 5, precision, precision_tool, base_body, milled_body)
OperationType("Direct housing from blank B", 12, 9, basic, rough_tool, blank_b, milled_body)
OperationType("Basic bracket drilling", 9, 6, basic, drill_tool, base_body, drilled_body)
OperationType("Specialist bracket drilling", 4, 4, drilling, drill_tool, base_body, drilled_body)
OperationType("Housing finishing", 6, 4, finishing, polishing_tool, milled_body, finished_housing)
OperationType("Bracket finishing", 4, 3, finishing, polishing_tool, drilled_body, finished_bracket)
OperationType("Precision bracket finishing", 7, 2, precision, precision_tool, drilled_body, finished_bracket)
OperationType("Base body polishing", 8, 4, finishing, polishing_tool, base_body, polished_part)

scenario = Scenario("Mixed production - 36 jobs")
for wave in range(4):
    for i, (name, product) in enumerate([
        ("Housing", finished_housing), ("Bracket", finished_bracket), ("Polished", polished_part)
    ]):
        release = 36 * wave + 8 * i
        Order(f"{name} batch {wave + 1}", 3, release, release + 110 + 20 * wave, product, scenario)

layout = Layout("Mixed production - six corridors", 3, 2, 500)
for i in range(6):
    label = f"Zone {i + 1}"
    corridor = Corridor(label, 6, 2 + i, 3, layout)
    # Distant corridors have lower defect rates but require more travel.
    risk = 0.14 - 0.02 * i
    Machine(f"{label} basic", basic, corridor, True, 3, 2,
            tool_types=[rough_tool, milling_tool, drill_tool], defect_probability=risk)
    Machine(f"{label} precision", precision, corridor, True, 3, 2,
            tool_types=[precision_tool], defect_probability=risk * 0.6)
    Machine(f"{label} drill", drilling, corridor, False, 2, 2,
            tool_types=[drill_tool], defect_probability=risk * 0.5)
    Machine(f"{label} finishing", finishing, corridor, False, 3, 2,
            tool_types=[polishing_tool], defect_probability=risk * 0.7)

if __name__ == "__main__":
    simulate(layout, scenario, till=sim.inf, animation_speed=5)
