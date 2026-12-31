"""Assemble policy observations and native SDK batches from captured sensor data."""

import copy
from dataclasses import dataclass

import numpy as np

from ruabench.core.geom import quat_to_rot
from ruabench.core.language import episode_instruction, task_language
from ruabench.core.types import Pose, finite_tuple
from ruabench.env.camera.config import CameraUtils


@dataclass(frozen=True)
class ImageBatch:
    """Borrowed pixels for one SDK view. Materialize before the next render poll."""

    rgba: np.ndarray
    depth: np.ndarray | None
    terminal: tuple = ()

    def owned(self):
        image = CameraUtils.observation(self.rgba, self.depth)
        for index, frozen in self.terminal:
            for key, value in frozen.items():
                image[key][index] = value
        return image


def _pose(position, orientation, offset=(0, 0, 0)):
    pose = Pose(position, orientation)
    return {
        "position_m": [float(x - d) for x, d in zip(pose.position_m, offset, strict=True)],
        "orientation_wxyz": list(map(float, pose.orientation_wxyz)),
    }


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


def _arm_proprioception(robot, state, include_fingertips):
    base = Pose(**robot.description()["base_pose"])
    pose = Pose(state["hand_position"], state["hand_quaternion"]).relative_to(base)
    observation = {
        "joint_position": np.asarray(robot.arm_positions(), dtype=np.float32),
        "joint_velocity": np.asarray(robot.joint_velocities(robot.arm_ids), dtype=np.float32),
        "tcp_pose": np.asarray((*pose.position_m, *pose.orientation_wxyz), dtype=np.float32),
    }
    if robot.supports_gripper_width:
        observation["gripper_width"] = np.asarray([state["finger_gap"]], dtype=np.float32)
    else:
        # Preserve real hand DOFs; angular joints are not a parallel-gripper width.
        # Joint names, order and units are published in robot.description().
        observation["hand_joint_position"] = np.asarray(state["hand_joint_pos"], dtype=np.float32)
        observation["hand_joint_velocity"] = np.asarray(
            robot.joint_velocities(robot.hand_ids), dtype=np.float32
        )
        # Offline task scripts read measured link poses as hand proprioception.
        if include_fingertips and (links := robot.model.get("fingertip_links")):
            world_to_base = base.inverse()
            observation["fingertip_positions"] = np.asarray(
                [world_to_base.apply(robot.frame_pose(link)[:3]) for link in links],
                dtype=np.float32,
            )
    return observation


def _stack(rows):
    return {
        key: _stack([row[key] for row in rows])
        if isinstance(value, dict)
        else np.stack([row[key] for row in rows])
        for key, value in rows[0].items()
    }


class ObservationManager:
    """Bind policy metadata to one episode. SDK batches can span several episodes."""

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
                "ee_link": robot.tool_frame,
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
        if (slot.index, slot.episode_id) != self._episode:
            raise ValueError("observation belongs to a different environment or episode")
        frame = renderer.last
        if not frame:
            raise ValueError("policy observation requires a completed frame")
        start_s = slot.start_step / physics_hz
        captured_at_s = float(frame["sim_time_s"]) - start_s
        timestamp = (step - slot.start_step) / physics_hz
        # TaskEnv has already localized both robot poses and their sample time.
        sampled_at_s = float(slot.state["sim_time_s"])
        if not (0 <= captured_at_s <= timestamp + 1e-9 and 0 <= sampled_at_s <= timestamp + 1e-9):
            raise ValueError("sensor sample outside the current episode")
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

    @staticmethod
    def proprioception(slot, *, include_fingertips):
        """Express SDK end-effector poses relative to the robot base."""
        state = slot.world_state or slot.state
        robots = slot.world.robots
        if len(robots) > 1:
            return {
                name: _arm_proprioception(robot, state["robots"][name], include_fingertips)
                for name, robot in robots.items()
            }
        return _arm_proprioception(slot.world.robot, state["robot"], include_fingertips)

    @classmethod
    def batch(cls, slots, renderer, *, include_fingertips, borrow_images=False):
        """Build the native SDK batch, retaining each stopped environment's final sample."""
        proprio = [
            slot.terminal_proprio
            if not slot.active and slot.terminal_proprio is not None
            else cls.proprioception(slot, include_fingertips=include_fingertips)
            for slot in slots
        ]
        images = {}
        if renderer is not None:
            for view in renderer.view_names:
                frozen = tuple(
                    (slot.index, slot.terminal_images[view])
                    for slot in slots
                    if not slot.active and view in slot.terminal_images
                )
                batch = ImageBatch(*renderer.borrow_batch(view), frozen)
                images[view] = batch if borrow_images else batch.owned()
        return {
            "proprio": _stack(proprio),
            "instruction": [episode_instruction(slot.task) for slot in slots],
            "task_description": [task_language(slot.task).description for slot in slots],
            "images": images,
        }

    @classmethod
    def observation_spec(cls, value):
        """Describe an owned SDK observation without reading the environment again."""
        if isinstance(value, dict):
            return {k: cls.observation_spec(v) for k, v in value.items()}
        if isinstance(value, list):
            return {"shape": (len(value),), "dtype": "string"}
        return {"shape": value.shape, "dtype": str(value.dtype)}
