"""Adapt a model's action array to the sequential chunk worker interface."""

from dataclasses import asdict

import numpy as np

from rbench.motion.actions import RobotAction


def is_policy_finish(value):
    return isinstance(value, dict) and value.keys() == {"finish"} and value["finish"] is True


class VLAAdapter:
    """Wrap predict(observation) -> [H, D] without requiring IDs from the model.

    Joint rows contain absolute joint radians followed by gripper width in meters.
    EE rows contain robot-base xyz, quaternion wxyz, then gripper width in meters.
    Model-specific normalization and delta conversion belong in predict().
    """

    def __init__(self, model, *, action_kind="joint_abs", max_chunk_actions=256):
        if action_kind not in {"joint_abs", "ee_abs"}:
            raise ValueError("VLA adapter requires joint_abs or ee_abs actions")
        if type(max_chunk_actions) is not int or max_chunk_actions < 1:
            raise ValueError("max_chunk_actions must be positive")
        self.model, self.action_kind = model, action_kind
        self.max_chunk_actions = max_chunk_actions

    def __call__(self, request):
        observation = {
            "instruction": request["instruction"],
            "task_description": request.get("task_description", request["instruction"]),
            "main_rgb": np.asarray(request["frame"])[..., :3].copy(),
            "wrist_rgb": np.asarray(request["wrist_frame"])[..., :3].copy()
            if "wrist_frame" in request
            else None,
            "robot_state": request["robot_state"],
            "joint_positions_rad": request["positions"],
            "state_sim_time_s": request["sim_time_s"],
            "image_sim_time_s": request["captured_sim_time_s"],
        }
        prediction = self.model.predict(observation)
        if is_policy_finish(prediction):
            return {"finish": True}
        values = np.asarray(prediction, dtype=float)
        names = tuple(request["joint_names"]) if self.action_kind == "joint_abs" else ()
        dimension = len(names) + 1 if names else 8
        if (
            values.ndim != 2
            or values.shape[1] != dimension
            or not 1 <= len(values) <= self.max_chunk_actions
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"VLA must return a finite [H, {dimension}] action array")
        return {
            "actions": [
                asdict(
                    RobotAction(
                        robot_id=request["robot_id"],
                        kind=self.action_kind,
                        values=tuple(float(value) for value in row[:-1]),
                        duration_s=1 / request["control_hz"],
                        joint_names=names,
                        gripper_width_m=float(row[-1]),
                    )
                )
                for row in values
            ]
        }
