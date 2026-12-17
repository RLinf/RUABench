from dataclasses import dataclass
from math import dist, isfinite, sqrt

import numpy as np

__all__ = [
    "Goal",
    "goal_satisfied",
    "placed",
    "support_target",
    "speed",
    "supported",
    "max_hand_contact_n",
    "grasp_contact_n",
    "measured_bilateral_grasp",
    "hand_release_ready",
]


def max_hand_contact_n(contact):
    """Largest measured hand-link force; retain Panda's historical comparison."""
    contact = contact or {}
    if "hand_max_n" in contact:
        return contact["hand_max_n"]
    return max(contact.get("left_finger_n", 0), contact.get("right_finger_n", 0))


def grasp_contact_n(contact):
    """Contact engagement strength, not a stable-grasp or task-success certificate."""
    contact = contact or {}
    if "engagement_n" in contact:
        return contact["engagement_n"]
    return min(contact.get("left_finger_n", 0), contact.get("right_finger_n", 0))


def measured_bilateral_grasp(entity) -> bool:
    """Require native bilateral engagement and both measured finger forces above 0.1 N."""
    if entity.get("grasped") is not True or entity.get("grasped_source") != "bilateral_contact":
        return False
    contact = entity.get("contact_force_n") or {}
    for side in ("left_finger_n", "right_finger_n"):
        force = contact.get(side)
        if (
            isinstance(force, (bool, np.bool_))
            or not isinstance(force, (int, float, np.integer, np.floating))
            or not isfinite(force)
            or force <= 0.1
        ):
            return False
    return True


def hand_release_ready(robot, *, panda_width_m=0.075):
    """Use measured hand opening; object contact/support remain separate checks."""
    if "finger_gap" in robot:
        return robot["finger_gap"] >= panda_width_m
    return robot.get("release_ready") is True


def placed(item, target) -> bool:
    p = item["position"]
    extent = item.get("extents", item["half_size"])
    center = target["position"]
    half = target["half_size"]
    inside = all(abs(p[i] - center[i]) + extent[i] <= half[i] + 0.003 for i in (0, 1))
    supported = target["floor_z"] - 0.006 <= p[2] - extent[2] <= target["floor_z"] + 0.009
    relative_speed = sqrt(
        sum((a - b) ** 2 for a, b in zip(item["velocity"], target.get("velocity", (0, 0, 0))))
    )
    contact = item.get("contact_force_n")
    released = not item["grasped"]
    if contact is not None:
        supported = supported and contact["net_contact_n"] > 0.15
        released = released and max_hand_contact_n(contact) < 0.1
    # A window peak can invalidate an uninterrupted release, but a brief
    # impact cannot certify support at the end of the window.
    released = released and max_hand_contact_n(item.get("contact_force_peak_n")) < 0.1
    return inside and supported and released and relative_speed < 0.08


@dataclass(frozen=True)
class Goal:
    name: str
    kind: str
    item: str = ""
    target: str = ""
    depends: tuple[str, ...] = ()
    offset: tuple[float, float] = (0.0, 0.0)
    final: bool = True
    threshold_m: float | None = None


def support_target(goal, state):
    target = state["entities"][goal.target]
    if goal.kind == "stack":
        extent = target.get("extents", target["half_size"])
        return {**target, "floor_z": target["position"][2] + extent[2]}
    return target


def goal_satisfied(goal, state):
    if goal.kind in {"open", "close"}:
        q = state["entities"][goal.target]["displacement_m"]
        threshold = goal.threshold_m
        if threshold is None:
            threshold = 0.135 if goal.kind == "open" else 0.015
        return q > threshold if goal.kind == "open" else q < threshold
    item = state["entities"][goal.item]
    target = support_target(goal, state)
    if not placed(item, target):
        return False
    return not any(goal.offset) or all(
        abs(item["position"][i] - target["position"][i] - goal.offset[i]) <= 0.035 for i in (0, 1)
    )


def speed(obj):
    return sqrt(sum(v * v for v in obj["velocity"]))


def supported(state, object_id, target_id, *, radius=0.055, height=0.14):
    obj, target = state["entities"][object_id], state["entities"][target_id]
    force = obj.get("contact_force_n") or {}
    support = obj.get("support_contact_n") or {}
    return (
        dist(obj["position"][:2], target["position"][:2]) < radius
        and abs(obj["position"][2] - target.get("floor_z", target["position"][2])) < height
        and support.get(target_id, 0) > 0.005
        and not obj.get("grasped", False)
        and max_hand_contact_n(force) < 0.08
        and max_hand_contact_n(obj.get("contact_force_peak_n")) < 0.08
        and speed(obj) < 0.025
    )
