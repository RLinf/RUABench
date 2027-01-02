"""Assemble the policy-visible metadata and observations for one episode."""

import copy

import numpy as np

from ruabench.core.geom import quat_to_rot
from ruabench.core.language import episode_instruction
from ruabench.core.types import Pose, finite_tuple
from ruabench.env.camera.config import CameraUtils


def _pose(position, orientation, offset=(0, 0, 0)):
    pose = Pose(position, orientation)
    return {
        "position_m": [float(x - d) for x, d in zip(pose.position_m, offset, strict=True)],
        "orientation_wxyz": list(map(float, pose.orientation_wxyz)),
    }


def _sample_time(seconds, now):
    # A reset at step k can subtract k / hz from k * (1 / hz).
    if not -1e-9 <= seconds <= now + 1e-9:
        raise ValueError("sensor sample outside the current episode")
    return max(0.0, seconds)


def _robot_state(sample, arm_ids, sensors, spec, sampled_at_s):
    joints = [sample["joint_pos"][i] for i in arm_ids]
    if spec["end_effector"] == "hand":
        count = len(spec["hand_joint_names"])
        effector = {
            "joint_pos": list(map(float, finite_tuple(sample["hand_joint_pos"], count))),
            "joint_vel": list(map(float, finite_tuple(sensors["hand_joint_vel"], count))),
        }
        if "tactile_pads" in spec:
            tactile = {}
            for digit in spec["tactile_pads"]:
                load = list(map(float, finite_tuple(sensors["tactile"][digit], 6)))
                tactile[digit] = {"force_n": load[:3], "torque_nm": load[3:]}
            effector["tactile"] = tactile
    else:
        (width,) = finite_tuple([sample["finger_gap"]])
        effector = {"width_m": float(width)}
    count = len(spec["joint_names"])
    state = {
        "timestamp": sampled_at_s,
        "joint_pos": list(map(float, finite_tuple(joints, count))),
        "joint_vel": list(map(float, finite_tuple(sensors["joint_vel"], count))),
        "ee_pose": _pose(sample["hand_position"], sample["hand_quaternion"]),
        "end_effector": effector,
    }
    if spec["has_joint_torque_sensors"]:
        state["joint_torque_nm"] = list(map(float, finite_tuple(sensors["joint_torque_nm"], count)))
    return state


class ObservationManager:
    """Bind the policy observation to one environment and episode."""

    def __init__(self, slot, camera, view_names, control_hz):
        self.calibration = CameraUtils.calibration(slot.world.camera, camera, view_names)
        self._episode = (slot.index, slot.episode_id)
        self._offset = slot.offset
        self._control_hz = control_hz
        self._fps = camera.frequency_hz
        robots = getattr(slot.world, "robots", None) or {
            slot.world.robot.robot_id: slot.world.robot
        }
        # Reuse these world poses for the native interactive protocol as well.
        self.base_poses = {name: robot.description()["base_pose"] for name, robot in robots.items()}
        self._robots = {}
        self._arm_ids = {}
        for name, robot in robots.items():
            base = self.base_poses[name]
            gripper = getattr(robot, "supports_gripper_width", True)
            spec = {
                "model": robot.profile.name,
                "ee_link": robot.ee_link,
                "joint_names": list(robot.joint_names),
                "has_joint_torque_sensors": robot.profile.has_joint_torque_sensors,
                "joint_limits_rad": [list(bounds) for bounds in robot.joint_limits],
                "base_pose": _pose(base["position_m"], base["orientation_wxyz"], self._offset),
                "end_effector": "gripper" if gripper else "hand",
            }
            if gripper:
                spec["gripper_max_width_m"] = robot.gripper_max_width_m
            else:
                spec["hand_joint_names"] = list(robot.hand_joint_names)
                spec["hand_joint_limits_rad"] = [list(bounds) for bounds in robot.hand_joint_limits]
                if robot.tactile_pads:
                    spec["tactile_pads"] = dict(robot.tactile_pads)
            self._robots[name] = spec
            self._arm_ids[name] = tuple(robot.arm_ids)

    def _require_cameras(self):
        if not self.calibration:
            raise ValueError("policy observations require at least one RGB camera")

    def get_metadata(self):
        """Return an owned description without any episode language or task identifiers."""
        self._require_cameras()
        return {
            "version": "ruabench.observation.v1",
            "control_hz": self._control_hz,
            "cameras": {
                name: {
                    "resolution": [c["width"], c["height"]],
                    "intrinsics": copy.deepcopy(c["intrinsic_matrix"]),
                    "fps": self._fps,
                    "depth_enabled": c["depth_enabled"],
                    "clipping_range_m": list(c["clipping_range_m"]),
                }
                for name, c in self.calibration.items()
            },
            "robots": copy.deepcopy(self._robots),
        }

    def get_obs(self, slot, renderer, *, step, physics_hz):
        """Read the last completed frame and measured joints without stepping or polling."""
        self._require_cameras()
        if not slot.active:
            raise ValueError("episode has ended")
        if (slot.index, slot.episode_id) != self._episode:
            raise ValueError("observation belongs to a different environment or episode")
        frame = renderer.last
        if not frame:
            raise ValueError("policy observation requires a completed frame")
        start_s = slot.start_step / physics_hz
        timestamp = (step - slot.start_step) / physics_hz
        captured_at_s = _sample_time(float(frame["sim_time_s"]) - start_s, timestamp)
        # TaskEnv has already localized both robot poses and their sample time.
        sampled_at_s = _sample_time(float(slot.state["sim_time_s"]), timestamp)
        vision = {}
        for name, c in self.calibration.items():
            pose = frame["cameras"][name]["poses"][slot.index]
            transform = np.eye(4)
            transform[:3, :3] = quat_to_rot(pose[3:])
            transform[:3, 3] = np.subtract(finite_tuple(pose[:3], 3), self._offset)
            image = renderer.snapshot_view(slot.index, name)
            size = (c["height"], c["width"])
            if image["rgb"].dtype != np.uint8 or image["rgb"].shape != (*size, 3):
                raise ValueError("invalid RGB image")
            depth = image.get("depth") if c["depth_enabled"] else None
            if c["depth_enabled"] and (
                depth is None or depth.dtype != np.float32 or depth.shape != (*size, 1)
            ):
                raise ValueError("missing or invalid depth image")
            vision[name] = {
                "frame_id": int(frame["frame_id"]),
                "timestamp": captured_at_s,
                "camera_to_world": transform.tolist(),
                "rgb": image["rgb"],
                "depth_m": depth[..., 0] if depth is not None else None,
            }
        samples = slot.state.get("robots") or {slot.world.robot.robot_id: slot.state["robot"]}
        return {
            "timestamp": timestamp,
            "instruction": episode_instruction(slot.task),
            "vision": vision,
            "state": {
                name: _robot_state(
                    samples[name],
                    self._arm_ids[name],
                    slot.world_state["sensors"][name],
                    spec,
                    sampled_at_s,
                )
                for name, spec in self._robots.items()
            },
        }
