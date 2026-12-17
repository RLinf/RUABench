"""Task bridge contracts and the actual named-arm backend adapter.

Draft validation is reused through inheritance; unsupported native capabilities
remain explicit errors. Shared-clock submission alone does not guarantee
synchronized IK or collision-checked execution."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from ruabench.core.config import as_float, as_int
from ruabench.core.types import Pose

from .schema import MEASUREMENT_SCHEMA

# ========================================================================
# Draft capability validation and task observation contract
# ========================================================================


class MissingCapability(RuntimeError):
    """An explicitly required backend or task-observation capability is absent."""


def numbers(value, shape=None):
    if any(isinstance(item, (bool, np.bool_)) for item in np.asarray(value, dtype=object).flat):
        raise ValueError("booleans are not physical measurements")
    array = np.asarray(value)
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError("expected finite numeric values in SI units")
    if shape is not None and array.shape != shape:
        raise ValueError(f"expected shape {shape}, got {array.shape}")
    return array.astype(float, copy=True)


def is_finite_scalar(value):
    try:
        as_float(value, "measurement")
    except ValueError:
        return False
    return True


def method(obj, name):
    function = getattr(obj, name, None)
    if not callable(function):
        raise MissingCapability(f"required method missing: {name}")
    return function


@dataclass(frozen=True)
class ArmSpec:
    joint_names: tuple[str, ...]
    joint_limits_rad: tuple[tuple[float, float], ...]
    base_pose_world: Pose
    tool_frame: str
    gripper_range_m: tuple[float, float]
    action_kinds: frozenset[str]

    def __post_init__(self):
        names = self.joint_names
        if (
            not names
            or len(set(names)) != len(names)
            or any(not isinstance(n, str) or not n for n in names)
        ):
            raise ValueError("joint names must be ordered, unique, nonempty strings")
        limits = numbers(self.joint_limits_rad, (len(names), 2))
        widths = numbers(self.gripper_range_m, (2,))
        if np.any(limits[:, 0] >= limits[:, 1]) or not 0 <= widths[0] < widths[1]:
            raise ValueError("invalid joint limits or physical gripper width range")
        if not isinstance(self.tool_frame, str) or not self.tool_frame:
            raise ValueError("an explicit tool frame is required")
        if not self.action_kinds or not self.action_kinds <= {
            "joint_abs",
            "joint_delta",
            "ee_abs",
            "ee_delta",
        }:
            raise ValueError("unsupported or missing action capabilities")

    @property
    def dof(self):
        return len(self.joint_names)


@dataclass(frozen=True)
class SystemSpec:
    setup_id: str
    arm_ids: frozenset[str]

    def __post_init__(self):
        if not isinstance(self.setup_id, str) or not self.setup_id or not self.arm_ids:
            raise ValueError("explicit setup identity and arm mapping are required")
        if any(not isinstance(name, str) or not name for name in self.arm_ids):
            raise ValueError("invalid arm identity")


@dataclass(frozen=True)
class FramedPose:
    pose: Pose
    frame: str

    def __post_init__(self):
        if self.frame not in {"base", "world"}:
            raise ValueError("frame decoder must explicitly identify base or world coordinates")


class DraftArmBridge:
    """Validate task-side input, route calls, and submit one complete chunk.

    Synchronization, IK, collision checks, held targets, cancellation and clock
    advancement remain backend responsibilities. This class never emulates them.
    """

    def __init__(
        self,
        manager,
        env,
        *,
        num_envs,
        decode_system: Callable[[object], SystemSpec],
        decode_arm: Callable[[str, object], ArmSpec],
        decode_state=None,
        decode_frame: Callable[[str, str, object], FramedPose] | None = None,
    ):
        try:
            self.num_envs = as_int(num_envs, "num_envs", positive=True)
        except ValueError:
            raise ValueError("num_envs must be a positive integer") from None
        self.env = env
        self.decode_state, self.decode_frame = decode_state, decode_frame
        self.system = decode_system(method(manager, "describe_system")())
        if not {"left", "right"}.issubset(getattr(self.system, "arm_ids", ())):
            raise MissingCapability("toolbox task requires explicit left and right arm identities")
        self.arms, self.specs = {}, {}
        for arm_id in ("left", "right"):
            arm = method(manager, "get_arm")(arm_id)
            spec = decode_arm(arm_id, method(arm, "description")())
            self.arms[arm_id], self.specs[arm_id] = arm, spec
        method(env, "chunk_step")

    def _arm(self, arm_id):
        if arm_id not in self.arms:
            raise ValueError(f"unknown task arm_id: {arm_id}")
        return self.arms[arm_id], self.specs[arm_id]

    def _joints(self, arm_id, values, joint_names=None, *, absolute=True):
        _, spec = self._arm(arm_id)
        if isinstance(values, Mapping):
            if joint_names is not None or set(values) != set(spec.joint_names):
                raise ValueError("joint mapping must exactly match the arm description")
            result = numbers([values[name] for name in spec.joint_names], (spec.dof,))
        else:
            result = numbers(values)
            if result.ndim < 1 or result.shape[-1] != spec.dof:
                raise ValueError("joint dimension does not match this arm")
            if joint_names is not None:
                names = tuple(joint_names)
                if (
                    len(names) != spec.dof
                    or len(set(names)) != spec.dof
                    or set(names) != set(spec.joint_names)
                ):
                    raise ValueError("joint names must exactly match this arm")
                result = result[..., [names.index(name) for name in spec.joint_names]]
        if absolute:
            limits = np.asarray(spec.joint_limits_rad)
            if np.any(result < limits[:, 0]) or np.any(result > limits[:, 1]):
                raise ValueError("joint absolute target exceeds this arm's limits")
        return result

    def arm_positions(self, arm_id):
        arm, spec = self._arm(arm_id)
        return numbers(method(arm, "arm_positions")(), (spec.dof,)).tolist()

    def get_state(self, arm_id):
        arm, spec = self._arm(arm_id)
        if self.decode_state is None:
            raise MissingCapability("Arm.get_state return schema needs an explicit decoder")
        return deepcopy(self.decode_state(method(arm, "get_state")(), spec))

    def set_arm_positions(self, arm_id, positions, *, joint_names=None):
        arm, spec = self._arm(arm_id)
        values = self._joints(arm_id, positions, joint_names)
        if values.shape != (spec.dof,):
            raise ValueError("direct Arm command expects one joint vector")
        return method(arm, "set_arm_positions")(values.tolist())

    def set_arm_trajectory_targets(self, arm_id, positions, velocities, *, joint_names=None):
        arm, spec = self._arm(arm_id)
        position = self._joints(arm_id, positions, joint_names)
        velocity = self._joints(arm_id, velocities, joint_names, absolute=False)
        if position.shape != (spec.dof,) or velocity.shape != (spec.dof,):
            raise ValueError("direct trajectory target expects one position and velocity vector")
        return method(arm, "set_arm_trajectory_targets")(position.tolist(), velocity.tolist())

    def set_gripper(self, arm_id, width_m):
        arm, spec = self._arm(arm_id)
        width = float(numbers(width_m, ()))
        if not spec.gripper_range_m[0] <= width <= spec.gripper_range_m[1]:
            raise ValueError("gripper command is physical width in meters, outside declared range")
        return method(arm, "set_gripper")(width)

    def pose_in_base(self, arm_id, world_pose: Pose) -> Pose:
        _, spec = self._arm(arm_id)
        return world_pose.relative_to(spec.base_pose_world)

    def frame_pose(self, arm_id, name, *, frame):
        arm, spec = self._arm(arm_id)
        if self.decode_frame is None:
            raise MissingCapability(
                "draft does not fix frame_pose return coordinates; supply a decoder"
            )
        if frame not in {"world", "base"} or not isinstance(name, str) or not name:
            raise ValueError("explicit frame name and base/world output are required")
        result = self.decode_frame(arm_id, name, method(arm, "frame_pose")(name))
        if result.frame not in {"base", "world"}:
            raise ValueError("frame decoder must explicitly identify base or world coordinates")
        if result.frame == frame:
            return result.pose
        return (
            spec.base_pose_world.compose(result.pose)
            if frame == "world"
            else result.pose.relative_to(spec.base_pose_world)
        )

    def chunk_step(self, chunk, *, joint_orders=None):
        return method(self.env, "chunk_step")(self._prepare_chunk(chunk, joint_orders=joint_orders))

    def _prepare_chunk(self, chunk, *, joint_orders=None):
        """Validate the task contract without executing or promising synchronization."""
        if not isinstance(chunk, Mapping) or set(chunk) != {"arms", "synchronization"}:
            raise ValueError("multi-arm input requires explicit arms and synchronization")
        if (
            chunk["synchronization"] != "shared_start"
            or not isinstance(chunk["arms"], Mapping)
            or not chunk["arms"]
        ):
            raise ValueError("a nonempty shared_start chunk is required")
        orders = joint_orders or {}
        if set(orders) - set(chunk["arms"]):
            raise ValueError("joint order supplied for an uncommanded arm")
        prepared, horizon = {}, None
        for arm_id, command in chunk["arms"].items():
            _, spec = self._arm(arm_id)
            if not isinstance(command, Mapping) or set(command) - {
                "kind",
                "values",
                "gripper_width_m",
                "delta_reference",
            }:
                raise ValueError("invalid arm chunk fields")
            if not {"kind", "values", "gripper_width_m"} <= set(command):
                raise ValueError("explicit kind, values and gripper width are required")
            kind = command["kind"]
            if kind not in spec.action_kinds:
                raise MissingCapability(f"{arm_id} does not declare {kind} support")
            values = numbers(command["values"])
            dimension = spec.dof if kind.startswith("joint_") else (7 if kind == "ee_abs" else 6)
            if (
                values.ndim != 3
                or values.shape[0] != self.num_envs
                or values.shape[1] < 1
                or values.shape[2] != dimension
            ):
                raise ValueError(f"{arm_id} chunk requires [N,T,{dimension}]")
            steps = values.shape[1]
            if horizon is not None and steps != horizon:
                raise ValueError(
                    "submitted arms must share T; control period belongs to RobotSystem"
                )
            horizon = steps
            widths = numbers(command["gripper_width_m"], (self.num_envs, steps, 1))
            if np.any(widths < spec.gripper_range_m[0]) or np.any(widths > spec.gripper_range_m[1]):
                raise ValueError("chunk gripper widths exceed physical meter range")
            if kind.startswith("joint_"):
                values = self._joints(
                    arm_id, values, orders.get(arm_id), absolute=kind == "joint_abs"
                )
            elif arm_id in orders:
                raise ValueError("joint order is not a Cartesian command field")
            if kind == "ee_abs" and np.any(
                np.abs(np.linalg.norm(values[..., 3:], axis=-1) - 1) > 1e-4
            ):
                raise ValueError(
                    "ee_abs requires normalized wxyz quaternions in the arm base frame"
                )
            reference = command.get("delta_reference")
            if kind.endswith("delta"):
                if (steps > 1 and reference != "chunk_start") or (
                    reference is not None and reference != "chunk_start"
                ):
                    raise ValueError("multistep deltas require explicit chunk_start reference")
            elif reference is not None:
                raise ValueError("delta_reference is only valid for increment commands")
            prepared[arm_id] = {
                "kind": kind,
                "values": values.tolist(),
                "gripper_width_m": widths.tolist(),
            }
            if reference is not None:
                prepared[arm_id]["delta_reference"] = reference
        # One backend call after all local validation. Never split into Arm calls,
        # fabricate start timestamps, or fill an omitted arm with zero targets.
        return {"arms": prepared, "synchronization": "shared_start"}


def validate_task_observation(state, *, maximum_age_s):
    """Task-owned observations; these fields are not added to the draft Arm API."""
    try:
        now = float(numbers(state["sim_time_s"], ()))
        if now < 0 or not {"toolbox", "lid", "wrench", "pliers"} <= set(state["entities"]):
            raise ValueError("missing task entities or invalid timestamp")
        measured = state["toolbox_measurements"]
        if measured["schema"] != MEASUREMENT_SCHEMA or measured["visibility_checked"] is not True:
            raise ValueError("missing verified visibility measurement")
        if not isinstance(measured["joint_connected"], bool):
            raise ValueError("missing measured joint status")
        if measured["visibility_source"] not in {
            "usd_visual_mesh_raycast",
            "rendered_instance_segmentation",
        }:
            raise ValueError("unrecognized visibility measurement source")
        timestamp = float(numbers(measured["visibility_time_s"], ()))
        if not 0 <= now - timestamp <= maximum_age_s:
            raise ValueError("stale or future visibility measurement")
        visible = measured["visible_tools"]
        if not isinstance(visible, (list, tuple, set, frozenset)) or not set(visible) <= {
            "wrench",
            "pliers",
        }:
            raise ValueError("invalid visible tool collection")
        contacts = measured["finger_contacts_n"]
        if set(contacts) != {"left", "right"}:
            raise ValueError("contact observations require explicit left/right")
        for arm in ("left", "right"):
            for entity in ("lid", "wrench", "pliers"):
                if np.any(numbers(contacts[arm][entity], (2,)) < 0):
                    raise ValueError("contact forces must be nonnegative Newtons")
    except (KeyError, TypeError, ValueError, IndexError) as error:
        raise MissingCapability(f"incomplete or invalid toolbox observation: {error}") from error
    return deepcopy(state)


class ToolboxRuntimeAdapter:
    """Compose draft robot calls with separately supplied task lifecycle/observations."""

    def __init__(
        self, robots: DraftArmBridge, *, observations, reset_scene, maximum_observation_age_s=0.1
    ):
        if robots.num_envs != 1:
            raise MissingCapability(
                "task observation adapter currently requires one environment; no implicit batch flattening"
            )
        if not callable(reset_scene):
            raise MissingCapability("task scene reset must be supplied separately from Arm")
        method(observations, "read_task_state")
        if not is_finite_scalar(maximum_observation_age_s) or maximum_observation_age_s <= 0:
            raise ValueError("positive finite observation age bound required")
        self.robots, self.observations = robots, observations
        self.reset_scene, self.maximum_age_s = reset_scene, maximum_observation_age_s
        self.setup = robots.system.setup_id
        self.arm_ids = frozenset(robots.arms)

    def reset_task(self, task, context):
        # Reset is a task lifecycle callback, not an invented method on draft Arm.
        self.reset_scene(task, context)
        self.observe()

    def observe(self):
        state = validate_task_observation(
            method(self.observations, "read_task_state")(), maximum_age_s=self.maximum_age_s
        )
        arms = {arm_id: self.robots.get_state(arm_id) for arm_id in ("left", "right")}
        for measured in arms.values():
            timestamp = measured.get("timestamp_s")
            if (
                not is_finite_scalar(timestamp)
                or not 0 <= state["sim_time_s"] - timestamp <= self.maximum_age_s
            ):
                raise MissingCapability("robot state timestamp must be supplied and aligned")
        state["robot_system"] = {"setup_id": self.setup, "arms": arms}
        return state


# ========================================================================
# Actual named-arm backend bridge; shared clock does not imply synchronized IK
# ========================================================================


class NativeToolboxBridge(DraftArmBridge):
    """Reuse local validation, with explicit decoding of the installed backend.

    One simulation-owner world only. read_snapshot supplies a measured world state
    and joint velocities at the same physics boundary; it must not invent a time.
    Tool offsets are asset-backed control-frame -> grasp-frame poses, not guesses.
    """

    def __init__(
        self,
        world,
        env,
        *,
        setup_id,
        read_snapshot,
        tool_offsets: Mapping[str, tuple[str, Pose]],
        action_mode="joint_abs",
        synchronized_submit=None,
    ):
        if not callable(read_snapshot):
            raise MissingCapability("a measured, timestamped world snapshot is required")
        if action_mode not in {"joint_abs", "joint_delta", "ee_abs", "ee_delta"}:
            raise ValueError("unknown environment action mode")
        if set(world.robots) != {"left", "right"}:
            raise MissingCapability("explicit left/right robots required")
        if set(tool_offsets) != {"left", "right"}:
            raise MissingCapability("asset-backed tool transforms required for both arms")
        self.num_envs, self.env, self.world = 1, env, world
        self.system = SystemSpec(setup_id, frozenset(world.robots))
        self.read_snapshot = read_snapshot
        self.synchronized_submit = synchronized_submit
        self.tool_offsets = tool_offsets
        self.arms, self.specs = {}, {}
        kinds = {"joint_abs", "joint_delta"}
        if action_mode.startswith("ee"):
            kinds |= {"ee_abs", "ee_delta"}
        for name in ("left", "right"):
            arm = method(world, "get_robot")(name)
            description = method(arm, "description")()
            if description["robot_id"] != name:
                raise MissingCapability("RobotManager identity differs from arm mapping")
            spec = ArmSpec(
                tuple(description["joint_names"]),
                tuple(map(tuple, arm.joint_limits)),
                Pose(**description["base_pose"]),
                description["tool_frame"],
                (0.0, arm.gripper_max_width_m),
                frozenset(kinds),
            )
            frame, _ = tool_offsets[name]
            if not isinstance(frame, str) or not frame or frame == spec.tool_frame:
                raise ValueError("a distinct grasp frame is required")
            self.arms[name], self.specs[name] = arm, spec
        method(env, "chunk_step")

    def _snapshot(self, arm_id):
        arm, spec = self._arm(arm_id)
        snapshot = self.read_snapshot()
        try:
            timestamp = float(numbers(snapshot["sim_time_s"], ()))
            state = snapshot["robots"][arm_id]
            if (
                timestamp < 0
                or state["robot_id"] != arm_id
                or state["tool_frame"] != spec.tool_frame
            ):
                raise ValueError("wrong identity, control frame or timestamp")
            position = numbers(state["joint_pos"])[list(arm.arm_ids)]
            velocity = numbers(snapshot["arm_joint_velocity"][arm_id], (spec.dof,))
            world_pose = Pose(
                tuple(numbers(state["hand_position"], (3,)).tolist()),
                tuple(numbers(state["hand_quaternion"], (4,)).tolist()),
            )
            width = float(numbers(state["finger_gap"], ()))
            if not 0 <= width <= spec.gripper_range_m[1] + 1e-4:
                raise ValueError("measured gripper coordinate outside native limits")
        except (KeyError, TypeError, IndexError, ValueError) as error:
            raise MissingCapability(f"invalid native robot snapshot: {error}") from error
        return position, velocity, world_pose, width, timestamp

    def get_state(self, arm_id):
        position, velocity, world_pose, width, timestamp = self._snapshot(arm_id)
        base_pose = self.pose_in_base(arm_id, world_pose)
        grasp = self.pose_in_base(arm_id, world_pose.compose(self.tool_offsets[arm_id][1]))
        return {
            "joint_position": position.tolist(),
            "joint_velocity": velocity.tolist(),
            "tcp_pose_base": [*base_pose.position_m, *base_pose.orientation_wxyz],
            "grasp_pose_base": [*grasp.position_m, *grasp.orientation_wxyz],
            "grasp_frame": self.tool_offsets[arm_id][0],
            "gripper_width_m": width,
            "timestamp_s": timestamp,
            "tool_frame": self.specs[arm_id].tool_frame,
        }

    def frame_pose(self, arm_id, name, *, frame):
        _, spec = self._arm(arm_id)
        if frame not in {"base", "world"}:
            raise ValueError("frame must explicitly be base or world")
        pose = self._snapshot(arm_id)[2]
        grasp_name, offset = self.tool_offsets[arm_id]
        if name == grasp_name:
            pose = pose.compose(offset)
        elif name != spec.tool_frame:
            raise MissingCapability(f"frame {name!r} has no verified transform")
        return pose if frame == "world" else self.pose_in_base(arm_id, pose)

    def chunk_step(self, chunk, *, joint_orders=None):
        if not isinstance(chunk, Mapping):
            raise ValueError("explicit named-arm chunk required")
        synchronization = chunk.get("synchronization")
        if synchronization not in {"shared_clock", "shared_start"}:
            raise ValueError("explicit execution guarantee required")
        if synchronization == "shared_start" and not callable(self.synchronized_submit):
            raise MissingCapability(
                "native interface does not guarantee shared_start; provide a verified coordinator"
            )
        prepared = self._prepare_chunk(
            {**chunk, "synchronization": "shared_start"}, joint_orders=joint_orders
        )
        if synchronization == "shared_start":
            return self.synchronized_submit(deepcopy(prepared))
        return method(self.env, "chunk_step")(self.native_payload(prepared))

    @staticmethod
    def native_payload(prepared):
        """Translate validated per-arm references to the native chunk's single reference."""
        arms = {name: dict(command) for name, command in prepared["arms"].items()}
        wire = {"arms": arms}
        for command in arms.values():
            if "delta_reference" in command:
                wire["delta_reference"] = command.pop("delta_reference")
        return wire


def measured_world_snapshot(world):
    """Owner-thread helper: no physics is advanced between these state reads."""
    state = world.get_state()
    state["arm_joint_velocity"] = {
        name: arm.articulation.data.joint_vel[arm.env_index, list(arm.arm_ids)].cpu().tolist()
        for name, arm in world.robots.items()
    }
    return state
