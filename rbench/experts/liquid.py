"""Tool and held-liquid operations driven by observed process state.

A skill performs one operation. Completion thresholds and sequence order come
from YAML; this module never changes fluid quantities or advances physics.
"""

from math import cos, sin

from rbench.experts.base import Skill
from rbench.experts.geometry import (
    HeldObjectMotion,
    _orientation_action,
)


class LiquidOperation(Skill):
    def __init__(self, step, sequence):
        self.config = step
        self.sequence = sequence
        if step.get("tilt_axis", "y") not in {"x", "y"}:
            raise ValueError("pour tilt_axis must be x or y")
        self.phase = step["skill"]
        self.motion = HeldObjectMotion()

    def reset(self, state):
        super().reset(state)
        self.rest_rotation = tuple(state["robot"]["hand_quaternion"])

    def complete(self, state):
        return self.sequence.condition(self.config["until"], state)

    def contact_complete(self, state, feedback):
        return self.complete(state)

    def advance(self, state, *, feedback):
        c = self.config
        kind = c["skill"]
        elapsed = state["sim_time_s"] - self.started_s
        if kind == "shake":
            center = c["center_m"]
            amplitude = c["amplitude_m"]
            angle = c["angular_speed_rad_s"] * elapsed
            target = (
                center[0] + amplitude[0] * sin(angle),
                center[1] + amplitude[1] * cos(angle),
                center[2],
            )
            return self.motion.move_object(state, c["object_id"], target, feedback=feedback)
        if kind == "pour":
            half_angle = c["tilt_rad"] / 2
            ct, st = cos(half_angle), sin(half_angle)
            w, x, y, z = self.rest_rotation
            if c.get("tilt_axis", "y") == "x":
                target_rotation = (
                    ct * w - st * x,
                    ct * x + st * w,
                    ct * y - st * z,
                    ct * z + st * y,
                )
            else:
                target_rotation = (
                    ct * w - st * y,
                    ct * x + st * z,
                    ct * y + st * w,
                    ct * z - st * x,
                )
            rotation, _ = _orientation_action(state["robot"]["hand_quaternion"], target_rotation)
            target = state["entities"][c["target_id"]]["position"]
            if "feature_points_m" in c:
                points = c["feature_points_m"]
            else:
                # Functional geometry is owned by the task/asset, not copied here.
                points = self.sequence.task.expert_target(
                    c["feature_query"], state, self.sequence.context, c
                )
            return self.motion.move_lowest_feature(
                state,
                c["object_id"],
                points,
                target[:2],
                c["height_m"],
                rotation,
                feedback=feedback,
            )
