"""Native SDK batches for env.observe() and shared-memory replies."""

from dataclasses import dataclass

import numpy as np

from ruabench.core.language import episode_instruction, task_language
from ruabench.core.types import Pose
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


def _arm_proprioception(robot, state, sensors, include_fingertips):
    base = Pose(**robot.description()["base_pose"])
    pose = Pose(state["hand_position"], state["hand_quaternion"]).relative_to(base)
    observation = {
        "joint_position": np.asarray(
            [state["joint_pos"][i] for i in robot.arm_ids], dtype=np.float32
        ),
        "joint_velocity": np.asarray(sensors["joint_vel"], dtype=np.float32),
        "tcp_pose": np.asarray((*pose.position_m, *pose.orientation_wxyz), dtype=np.float32),
    }
    if robot.supports_gripper_width:
        observation["gripper_width"] = np.asarray([state["finger_gap"]], dtype=np.float32)
    else:
        # Preserve real hand DOFs; angular joints are not a parallel-gripper width.
        # Joint names, order and units are published in robot.description().
        observation["hand_joint_position"] = np.asarray(state["hand_joint_pos"], dtype=np.float32)
        observation["hand_joint_velocity"] = np.asarray(sensors["hand_joint_vel"], dtype=np.float32)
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


def proprioception(slot, *, include_fingertips):
    """Express SDK end-effector poses relative to the robot base."""
    state = slot.world_state
    if not state:
        raise RuntimeError("SDK proprioception requires a world snapshot")
    robots = slot.world.robots
    if len(robots) == 1:
        name, robot = next(iter(robots.items()))
        return _arm_proprioception(
            robot, state["robot"], state["sensors"][name], include_fingertips
        )
    return {
        name: _arm_proprioception(
            robot, state["robots"][name], state["sensors"][name], include_fingertips
        )
        for name, robot in robots.items()
    }


def batch(slots, renderer, *, include_fingertips, borrow_images=False):
    """Build the native SDK batch, retaining each stopped environment's final sample."""
    proprio = [
        slot.terminal_proprio
        if not slot.active and slot.terminal_proprio is not None
        else proprioception(slot, include_fingertips=include_fingertips)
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
            image = ImageBatch(*renderer.borrow_batch(view), frozen)
            images[view] = image if borrow_images else image.owned()
    return {
        "proprio": _stack(proprio),
        "instruction": [episode_instruction(slot.task) for slot in slots],
        "task_description": [task_language(slot.task).description for slot in slots],
        "images": images,
    }


def observation_spec(value):
    """Describe an owned SDK observation without reading the environment again."""
    if isinstance(value, dict):
        return {k: observation_spec(v) for k, v in value.items()}
    if isinstance(value, list):
        return {"shape": (len(value),), "dtype": "string"}
    return {"shape": value.shape, "dtype": str(value.dtype)}
