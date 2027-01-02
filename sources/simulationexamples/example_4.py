"""Factory data based on Main with heterogeneous profiles: sources/example-4.py."""

EXAMPLE_TITLE = "Main-Based Example 4 with Heterogeneous Profiles"
EXAMPLE_DESCRIPTION = "Acht Korridore, 64 Maschinen mit endlichen Puffern und 20 Jobs in vier zeitversetzten Aufträgen; Layout 1 mit Scenario 1."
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

# Layout parameters

NUM_CORRIDORS = 8
CORRIDOR_HANDLING_TIMES = ((8, 6), (3, 2), (6, 4), (1, 1), (5, 3), (2, 2), (4, 5), (2, 1))

NUM_MACHINES_LEFT = 4
NUM_MACHINES_RIGHT = 4

# Create machine types (name)

mt1 = MachineType('Machine type 1')

# Create tool types (name, mount time, unmount time, total life units)

tt1 = ToolType('Tool type 1', 2, 3, 10)
tt2 = ToolType('Tool type 2', 1, 2, 9)

# Create product types (name, length, width, depth, weight)

pt1 = ProductType('Product type 1', 12, 12, 12, 5)
pt2 = ProductType('Product type 2', 12, 24, 11, 10)
pt3 = ProductType('Product type 3', 14, 15, 15, 6)

# Create operation types (name, duration, consumed life units, machine type, tool type, input product, output product)

o1 = OperationType('Operation 1', 14, 5, mt1, tt1, pt1, pt2)
o2 = OperationType('Operation 2', 38, 4, mt1, tt2, pt1, pt3)

# Create scenarios (name)

scenario1 = Scenario('Scenario 1')

# Create orders (name, quantity, earliest start time, latest end time, product type, scenario)

o1_1 = Order("Order 1.1", 5, 0, 240, pt2, scenario1)
o1_2 = Order("Order 1.2", 5, 40, 520, pt3, scenario1)
o1_3 = Order("Order 1.3", 5, 80, 760, pt2, scenario1)
o1_4 = Order("Order 1.4", 5, 120, 1000, pt3, scenario1)

# Create layouts (name, storage out time, storage in time, storage capacity)

l1 = Layout('Layout 1', 10, 5, float('inf'))

# Create corridors (name, storage capacity, storage out time, storage in time, layout)

for i in range(NUM_CORRIDORS):
    storage_out_time, storage_in_time = CORRIDOR_HANDLING_TIMES[i]
    Corridor(f"Corridor {i + 1}", 200, storage_out_time, storage_in_time, l1)

# Create machines (name, machine type, corridor, left, input capacity, output capacity)

for i in range(NUM_CORRIDORS):
    for j in range(NUM_MACHINES_LEFT):
        Machine(f'Machine 1.{i + 1}.{j + 1}.left', mt1, l1.corridors[i], True, 1 + (i + j) % 4, 1 + (i + j) % 2, defect_probability=(0.05, 0.10, 0.15, 0.20)[(i + j) % 4])
    for j in range(NUM_MACHINES_RIGHT):
        Machine(f'Machine 1.{i + 1}.{j + 1}.right', mt1, l1.corridors[i], False, 1 + (i + j + 1) % 4, 1 + (i + j + 1) % 2, defect_probability=(0.05, 0.10, 0.15, 0.20)[(i + j + 1) % 4])

# Keep the active layout/scenario pair from the Main source configuration.
layout = l1
scenario = scenario1

if __name__ == "__main__":
    simulate(layout, scenario, till=float("inf"), animation_speed=5)
