"""Support evidence for a ball retained inside the upright wire/v2 basket."""

from math import isfinite

import numpy as np

# Measured top of the upper rail, in the basket's local frame (metres).
# A ball may project above it; a ball perched on top has its centre above it.
WIRE_BASKET_RIM_Z_M = 0.04742658510804176


def basket_supports_ball(state, ball_id, local, radius):
    """Require actual basket support, without requiring the ball to touch its floor.

    Callers separately enforce horizontal containment, release and settling.
    The low entrance lip alone is not evidence of collection inside the basket.
    """
    ball = state["entities"][ball_id]
    basket = state["entities"]["collector"]
    force = np.asarray(ball.get("support_contact_force_w", {}).get("collector", ()))
    if not (
        isfinite(radius)
        and radius > 0
        and np.isfinite(local).all()
        and ball["position"][2] - radius > basket["floor_z"] - 0.008
        and local[2] < WIRE_BASKET_RIM_Z_M
        and force.shape == (3,)
        and np.isfinite(force).all()
        and force[2] > 0.005
        and ball.get("support_contact_n", {}).get("collector", 0) > 0.005
    ):
        return False

    ball_path = f"/Objects/{ball_id}/"
    collector_path = "/Objects/collector/Visual/"
    for a, b in state.get("contact_pairs", ()):
        other = b if ball_path in a else a if ball_path in b else ""
        if collector_path not in other:
            continue
        shape = other.split(collector_path, 1)[1]
        if shape == "Floor/Cube_001" or shape.startswith(
            ("BasketWire/", "BasketWire_", "BasketRail/", "BasketRail_")
        ):
            return True
    return False
