"""Adapt a model's action array to the sequential chunk worker interface."""

from dataclasses import asdict

import numpy as np

from ruabench.env.planner.actions import RobotAction


def is_policy_finish(value):
    return isinstance(value, dict) and value.keys() == {"finish"} and value["finish"] is True


class VLAAdapter:
    """Wrap predict(observation) -> [H, D] without requiring IDs from the model.

    Joint rows contain absolute joint radians followed by gripper width in meters.
    EE rows contain robot-base xyz, quaternion wxyz, then gripper width in meters.
    Model-specific normalization and delta conversion belong in predict().
    """

    def __init__(self, model, *, action_kind="joint_abs", max_chunk_actions=256):
        if action_kind not in {"joint_abs", "joint_delta", "ee_abs"}:
            raise ValueError("VLA adapter requires joint_abs, joint_delta, or ee_abs actions")
        if (
            isinstance(max_chunk_actions, (bool, np.bool_))
            or not isinstance(max_chunk_actions, (int, np.integer))
            or max_chunk_actions < 1
        ):
            raise ValueError("max_chunk_actions must be positive")
        self.model, self.action_kind = model, action_kind
        self.max_chunk_actions = max_chunk_actions

    def _encode_arm_actions(self, arm_id, arm, rows, control_hz):
        values = np.asarray(rows, dtype=float)
        names = tuple(arm["joint_names"]) if self.action_kind.startswith("joint") else ()
        hands = tuple(arm.get("state", {}).get("hand_joint_names", ()))
        if hands and not names:
            raise ValueError(f"{arm_id}: dexterous policy requires joint actions")
        arm_width = len(names) if names else 7
        dimension = arm_width + (len(hands) if hands else 1)
        if (
            values.ndim != 2
            or values.shape[1] != dimension
            or not 1 <= len(values) <= self.max_chunk_actions
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"{arm_id}: expected finite [H, {dimension}] actions")
        payload = {
            "actions": [
                asdict(
                    RobotAction(
                        arm_id,
                        self.action_kind,
                        tuple(float(v) for v in row[:arm_width]),
                        1 / control_hz,
                        names,
                        None if hands else float(row[-1]),
                        hand_joint_names=hands,
                        hand_positions_rad=(
                            tuple(float(v) for v in row[arm_width:]) if hands else ()
                        ),
                    )
                )
                for row in values
            ]
        }
        if self.action_kind.endswith("delta"):
            payload["delta_reference"] = "chunk_start"
        return payload

    def __call__(self, request):
        robots = request["robots"]
        images = {
            name: np.asarray(image)[..., :3].copy() for name, image in request["frames"].items()
        }
        observation = {
            "instruction": request["instruction"],
            "task_description": request.get("task_description", request["instruction"]),
            "images": images,
            "robots": robots,
            "state_sim_time_s": request["sim_time_s"],
            "image_sim_time_s": request["captured_sim_time_s"],
        }
        observation.update(
            {
                key: request[key]
                for key in ("env_id", "episode_id", "request_id", "control_hz")
                if key in request
            }
        )
        if "depth_frames" in request:
            observation["depths"] = {
                name: np.asarray(depth).copy() for name, depth in request["depth_frames"].items()
            }
        if "depth_units" in request:
            observation["depth_units"] = request["depth_units"]
        prediction = self.model.predict(observation)
        if is_policy_finish(prediction):
            return {"finish": True}
        if isinstance(prediction, dict):
            if not prediction:
                raise ValueError("policy must return actions for at least one configured arm")
            result = {}
            for name, rows in prediction.items():
                if name not in robots:
                    raise KeyError(name)
                result[name] = self._encode_arm_actions(
                    name, robots[name], rows, request["control_hz"]
                )
            return {"arms": result}
        if len(robots) > 1:
            raise ValueError("dual-arm policy returns a mapping from arm_id to action rows")
        ((only_id, only_arm),) = robots.items()
        return self._encode_arm_actions(only_id, only_arm, prediction, request["control_hz"])
