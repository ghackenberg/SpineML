"""Heterogeneous factory configuration based on main: sources/example-0.py."""

EXAMPLE_TITLE = "Heterogeneous Main-Based Example 0"
EXAMPLE_DESCRIPTION = "Ein Korridor, zwei Maschinen mit endlichen Puffern und zehn Jobs in zwei zeitversetzten Aufträgen; Layout 1 mit Scenario 1."
MAIN_SOURCE_REVISION = "ec3dda19bb68c26b53d06b78a275f3ecde7af1a9"

# Main stores these operation parameters but does not apply them in its simulation.
# Retain the source values as metadata; active defect probabilities are set on each Machine.
MAIN_OPERATION_DEFECT_PROBABILITIES = {
    'Operation 1': 0.15,
    'Operation 2': 0.20,
}

# Main stores remain unbounded; this configuration uses finite machine buffers.
from SpineML import (
    Corridor, Layout, Machine, MachineType, OperationType, Order,
    ProductType, Scenario, ToolType, simulate,
)

# Create machine types (name)

mt1 = MachineType('Machine type 1')
mt2 = MachineType('Machine type 2')

# Create tool types (name, mount time, unmount time, total life units)

tt1 = ToolType('Tool type 1', 2, 3, 25)
tt2 = ToolType('Tool type 2', 1, 2, 25)

# Create product types (name, length, width, depth, weight)

pt1 = ProductType('Product Type 1', 12, 12, 12, 5)
pt2 = ProductType('Product Type 2', 12, 24, 11, 10)
pt3 = ProductType('Product Type 3', 14, 15, 15, 6)

# Create operation types (name, duration, consumed life units, machine type, tool type, input product, output product)

OperationType('Operation 1', 12, 10, mt1, tt1, pt1, pt2)
OperationType('Operation 2', 28, 10, mt2, tt2, pt1, pt3)

# Create scenarios (name)

s1 = Scenario('Scenario 1')

# Create orders (name, quantity, earliest start time, latest end time, product type, scenario)

o1_1 = Order("Order 1.1", 5, 0, 160, pt2, s1)
o1_2 = Order("Order 1.2", 5, 20, 520, pt3, s1)

# Create layouts (name, storage out time, storage in time, storage capacity)

l1 = Layout('Layout 1', 10, 5, float('inf'))

# Create corridors (name, storage capacity, storage out time, storage in time, layout)

c1_1 = Corridor("Corridor 1.1", 200, 6, 2, l1)

# Create machines (name, machine type, corridor, left, input capacity, output capacity)

Machine('Machine 1.1.1', mt1, c1_1, True, 1, 1, defect_probability=0.05)
Machine('Machine 1.1.2', mt2, c1_1, False, 2, 2, defect_probability=0.10)

# Keep the active layout/scenario pair from the Main source configuration.
layout = l1
scenario = s1

if __name__ == "__main__":
    simulate(layout, scenario, till=float("inf"), animation_speed=5)
