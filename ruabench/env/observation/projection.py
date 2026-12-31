"""Capture camera frames and project robot readings into runtime observations."""

from __future__ import annotations

from ruabench.core.state import local_prim_path as local_prim_path
from ruabench.core.state import state_json as state_json


def capture_view(renderer, slot_index, view):
    """Capture a single slot in the legacy observation format."""
    import numpy as np

    image = {"rgb": renderer.snapshot(slot_index, view)}
    if renderer.depth_buffers is not None:
        depth = renderer.snapshot_depth(slot_index, view).astype(np.float32, copy=False)
        if depth.ndim == 2:
            depth = depth[..., None]
        valid = np.isfinite(depth) & (depth > 0)
        depth[~valid] = 0
        image.update(depth=depth, depth_valid=valid)
    return image


def _slot_proprio(self, slot):
    robots = getattr(getattr(slot, "world", None), "robots", {})
    if len(robots) > 1:
        return {arm_id: self._robot_observation(slot, arm_id) for arm_id in robots}
    return self._robot_observation(slot)


def _robot_observation(self, slot, arm_id=None):
    import numpy as np

    from ruabench.core.types import Pose

    robot = slot.world.robots[arm_id] if arm_id is not None else slot.world.robot
    state = (
        (slot.world_state or slot.state)["robots"][arm_id]
        if arm_id is not None
        else (slot.world_state or slot.state)["robot"]
    )
    base = Pose(**robot.description()["base_pose"])
    pose = Pose(state["hand_position"], state["hand_quaternion"]).relative_to(base)
    observation = {
        "joint_position": np.asarray(robot.arm_positions(), dtype=np.float32),
        "joint_velocity": np.asarray(
            robot.articulation.data.joint_vel[robot.env_index, list(robot.arm_ids)].cpu().tolist(),
            dtype=np.float32,
        ),
        "tcp_pose": np.asarray((*pose.position_m, *pose.orientation_wxyz), dtype=np.float32),
    }
    if robot.supports_gripper_width:
        observation["gripper_width"] = np.asarray([state["finger_gap"]], dtype=np.float32)
    else:
        # Preserve real hand DOFs; angular joints are not a parallel-gripper width.
        # Joint names, order and units are published in robot.description().
        observation["hand_joint_position"] = np.asarray(state["hand_joint_pos"], dtype=np.float32)
        observation["hand_joint_velocity"] = np.asarray(
            robot.articulation.data.joint_vel[robot.env_index, list(robot.hand_ids)].cpu().tolist(),
            dtype=np.float32,
        )
        # Offline task scripts read measured link poses as hand proprioception.
        if self._offline_manual_sdk() and (links := robot.model.get("fingertip_links")):
            world_to_base = base.inverse()
            observation["fingertip_positions"] = np.asarray(
                [world_to_base.apply(robot.frame_pose(link)[:3]) for link in links],
                dtype=np.float32,
            )
    return observation


def _view_observation(self, slot, view):
    return capture_view(self.renderer, slot.index, view)


def observation_spec(self):
    if self._client:
        return self._rpc("observation_spec")

    def describe(value):
        if isinstance(value, dict):
            return {k: describe(v) for k, v in value.items()}
        if isinstance(value, list):
            return {"shape": (len(value),), "dtype": "string"}
        return {"shape": value.shape, "dtype": str(value.dtype)}

    return describe(self.observe())
