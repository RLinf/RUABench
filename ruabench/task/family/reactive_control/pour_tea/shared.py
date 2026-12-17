"""Tea service vessel dimensions and bilateral grip predicates."""

from math import pi

from ruabench.task.family.reactive_control.pour_tea.dexterous import touching

CUPS = ("cup_1", "cup_2", "cup_3")
SPOUT = (0.084, 0.0, 0.062)
POT_RADIUS, POT_DEPTH = 0.032, 0.047
# The rated fill line leaves headspace below the rim during pickup.
CAPACITY = 0.90 * pi * POT_RADIUS**2 * POT_DEPTH * 1e6
LID_SEAT = (0.0, 0.0, 0.064)
CUP_RADIUS, CUP_RIM = 0.028, 0.042


def holding_handle(state):
    return touching(state, "pot", "right", "thumb", "Handle") and any(
        touching(state, "pot", "right", d, "Handle") for d in ("index", "middle", "ring")
    )


def pressing_lid(state):
    lid = state["entities"]["lid"]
    return (
        any(
            touching(state, "lid", "left", digit)
            for digit in ("thumb", "index", "middle", "ring", "pinky", "little")
        )
        and lid.get("support_contact_n", {}).get("pot", 0.0) > 0.05
    )


def service_grip(state):
    return holding_handle(state) and pressing_lid(state)
