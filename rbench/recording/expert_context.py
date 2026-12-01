"""Detached expert and measured grip metadata for event logs only."""

from rbench.motion.types import Pose


def expert_context(expert, state, held=None):
    """Read existing state without evaluating the expert, task or controller."""
    active = getattr(expert, "active", None)
    config = getattr(active, "config", {}) or {}
    step = {key: config.get(key) for key in ("skill", "target_query", "object_id", "target_id")}
    entities, robot = state.get("entities", {}), state.get("robot", {})
    names = {name for name, value in entities.items() if value.get("grasped", False)}
    names.update(name for name in (held, step["object_id"]) if name in entities)
    objects = {}
    for name in sorted(names):
        item = entities[name]
        force = item.get("contact_force_n") or {}
        record = {
            "grasped": bool(item.get("grasped", False)),
            "finger_forces_n": {
                key: float(force.get(key, 0)) for key in ("left_finger_n", "right_finger_n")
            },
        }
        try:
            hand = Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"]))
            obj = Pose(tuple(item["position"]), tuple(item["orientation_wxyz"]))
            relative = hand.inverse().compose(obj)
            record["object_in_hand"] = {
                "position_m": [float(v) for v in relative.position_m],
                "orientation_wxyz": [float(v) for v in relative.orientation_wxyz],
            }
        except (KeyError, TypeError, ValueError) as exc:
            # Optional diagnostics must not create a new control failure when
            # a lightweight world does not expose rigid body pose fields.
            record["pose_unavailable"] = type(exc).__name__
        objects[name] = record
    return {
        "expert_phase": getattr(expert, "phase", None),
        "expert_step": step if active is not None else None,
        "expert_held_objects": objects,
    }
