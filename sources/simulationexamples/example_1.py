"""Original factory data from main: sources/example-1.py."""

EXAMPLE_TITLE = "Main Example 1"
EXAMPLE_DESCRIPTION = "Zwei Korridore, sechs Maschinen und zehn Jobs; Layout 1 mit Scenario 1."
MAIN_SOURCE_REVISION = "ec3dda19bb68c26b53d06b78a275f3ecde7af1a9"

# Main stores these operation parameters but does not apply them in its simulation.
# Retain the source values as metadata; active defect probabilities are set on each Machine.
MAIN_OPERATION_DEFECT_PROBABILITIES = {
    'Operation 1': 0.15,
    'Operation 2': 0.20,
    'Operation 3': 0.11,
}

# Main leaves the main stores and machine input/output buffers unbounded.
from SpineML import (
    Corridor, Layout, Machine, MachineType, OperationType, Order,
    ProductType, Scenario, ToolType, simulate,
)

# Create machine types (name)

mt1 = MachineType('Machine type 1')
mt2 = MachineType('Machine type 2')
mt3 = MachineType('Machine type 3')

# Create tool types (name, mount time, unmount time, total life units)

tt1 = ToolType('Tool type 1', 2, 3, 10)
tt2 = ToolType('Tool type 2', 1, 2, 9)
tt3 = ToolType('Tool type 3', 3, 4, 12)

# Create product types (name, length, width, depth, weight)

pt1 = ProductType('Product type 1', 12, 12, 12, 5)
pt2 = ProductType('Product type 2', 12, 24, 11, 10)
pt3 = ProductType('Product type 3', 14, 15, 15, 6)
pt4 = ProductType('Product type 4', 33, 12, 22, 17)

# Create operation types (name, duration, consumed life units, machine type, tool type, input product, output product)

OperationType('Operation 1', 1, 5, mt1, tt1, pt1, pt2)
OperationType('Operation 2', 1, 4, mt2, tt2, pt4, pt1)
OperationType('Operation 3', 1, 6, mt3, tt3, pt3, pt4)

# Create scenarios (name)

s1 = Scenario('Scenario 1')
s2 = Scenario('Scenario 2')

# Create orders (name, quantity, earliest start time, latest end time, product type, scenario)

# ... scenario 1
o1_1 = Order("Order 1.1", 10, 11, 20, pt1, s1)
# ... scenario 2
o2_1 = Order("Order 2.1", 500, 25, 26, pt2, s2)
o2_2 = Order("Order 2.2", 400, 14, 16, pt2, s2)

# Create layouts (name, storage out time, storage in time, storage capacity)

l1 = Layout('Layout 1', 10, 5, float('inf'))
l2 = Layout('Layout 2', 11, 7, float('inf'))
l3 = Layout('Layout 3', 11, 3, float('inf'))

# Create corridors (name, storage capacity, storage out time, storage in time, layout)

# ... layout 1
c1_1 = Corridor("Corridor 1.1", 200, 3, 4, l1)
c1_2 = Corridor("Corridor 1.2", 150, 1, 2, l1)
# ... layout 2
c2_1 = Corridor("Corridor 2.1", 300, 2, 3, l2)
c2_2 = Corridor("Corridor 2.2", 200, 1, 1, l2)
# ... layout 3
c3_1 = Corridor("Corridor 3.1", 200, 1, 1, l3)
c3_2 = Corridor("Corridor 3.2", 300, 1, 1, l3)
c3_3 = Corridor("Corridor 3.3", 200, 1, 1, l3)

# Create machines (name, machine type, corridor, left, input capacity, output capacity)

# ... layout 1 / corridor 1
Machine('Machine 1.1.1', mt3, c1_1, True, float('inf'), float('inf'), defect_probability=0.05)
Machine('Machine 1.1.2', mt2, c1_1, True, float('inf'), float('inf'), defect_probability=0.10)
Machine('Machine 1.1.3', mt1, c1_1, False, float('inf'), float('inf'), defect_probability=0.15)
# ... layout 1 / corridor 2
Machine('Machine 1.2.1', mt3, c1_2, True, float('inf'), float('inf'), defect_probability=0.20)
Machine('Machine 1.2.2', mt2, c1_2, True, float('inf'), float('inf'), defect_probability=0.05)
Machine('Machine 1.2.3', mt1, c1_2, False, float('inf'), float('inf'), defect_probability=0.10)

# ... layout 2 / corridor 1
Machine('Machine 2.1.1', mt3, c2_1, True, float('inf'), float('inf'), defect_probability=0.15)
Machine('Machine 2.1.2', mt2, c2_1, True, float('inf'), float('inf'), defect_probability=0.20)
# ... layout 2 / corridor 2
Machine('Machine 2.2.1', mt1, c2_2, True, float('inf'), float('inf'), defect_probability=0.05)

# ... layout 3 / corridor 1
Machine('Machine 3.1.1', mt1, c3_1, True, float('inf'), float('inf'), defect_probability=0.10)
# ... layout 3 / corridor 2
Machine('Machine 3.2.1', mt3, c3_2, True, float('inf'), float('inf'), defect_probability=0.15)
# ... layout 3 / corridor 3
Machine('Machine 3.3.1', mt2, c3_3, True, float('inf'), float('inf'), defect_probability=0.20)

# The active pair matches the simulate(...) call in the original main example.
layout = l1
scenario = s1

if __name__ == "__main__":
    simulate(layout, scenario, till=float("inf"), animation_speed=5)
