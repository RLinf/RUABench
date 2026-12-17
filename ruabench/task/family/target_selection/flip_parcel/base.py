"""Single-parcel bimanual label-up task; robot-system implementation is external."""

from dataclasses import replace
from math import cos, isfinite, pi, sqrt

import numpy as np

from ruabench.core.state import contact_forces_by_arm
from ruabench.core.types import Pose
from ruabench.env.scene.scene_types import DeviceCommand, configured_entities
from ruabench.task.base import BaseTask
from ruabench.task.shared.parcel_geometry import load_label_metadata

# X5A link6 points along the fingers (+X); task +Z points into a grasp.
# Task +Y follows the jaws. The public robot tool_frame remains link6.
TASK_TCP_IN_LINK6 = Pose((0.145, 0, 0), (2**-0.5, 0, 2**-0.5, 0))


def task_state(state, descriptions, offset=(0, 0, 0)):
    arms, contacts = {}, {}
    for name, description in descriptions.items():
        robot = state["robots"][name]
        # The hand snapshot is environment-local; robot base poses are in world coordinates.
        hand = [p + shift for p, shift in zip(robot["hand_position"], offset, strict=True)]
        tool = Pose(hand, robot["hand_quaternion"])
        tcp = tool.compose(TASK_TCP_IN_LINK6).relative_to(Pose(**description["base_pose"]))
        arms[name] = {
            "tcp_pose_base": {
                "position_m": tcp.position_m,
                "orientation_wxyz": tcp.orientation_wxyz,
            },
            "gripper_width_m": float(robot["finger_gap"]),
        }
        contacts[name] = {
            entity_id: by_arm[name]
            for entity_id, item in state["entities"].items()
            if name in (by_arm := contact_forces_by_arm(item))
        }
    return {**state, "robot_system": {"arms": arms}, "arm_contacts": contacts}


def parcel_snapshot(state, world, offset, conveyor, *, moving=False, extra_entities=()):
    """Collect the physical inputs used by parcel scoring."""
    from ruabench.env.scene.objects import translate_entity_state

    entities = state["entities"]
    for name in (conveyor, *extra_entities):
        if name not in entities:
            row = world.scene.objects[name].get_state()
            entities[name] = translate_entity_state(row, offset)
    if moving:
        device = world.scene.devices[conveyor]
        vel_attr = getattr(device, "_ruabench_surface_vel_attr", None)
        if vel_attr is None:
            from pxr import PhysxSchema

            surface = PhysxSchema.PhysxSurfaceVelocityAPI(
                device.stage.GetPrimAtPath(device.prim_path)
            )
            if surface.GetSurfaceVelocityLocalSpaceAttr().Get():
                raise RuntimeError(
                    "moving task expects the authored world-frame belt surface velocity"
                )
            vel_attr = surface.GetSurfaceVelocityAttr()
            device._ruabench_surface_vel_attr = vel_attr
        velocity = vel_attr.Get()
        if velocity is None:
            raise RuntimeError("moving task expects the authored world-frame belt surface velocity")
        entities[conveyor]["surface_velocity_m_s"] = (
            float(velocity[0]),
            float(velocity[1]),
            float(velocity[2]),
        )
    descriptions = getattr(world, "_ruabench_cached_raw_descriptions", None)
    if descriptions is None:
        descriptions = {name: robot.description() for name, robot in world.robots.items()}
        world._ruabench_cached_raw_descriptions = descriptions
    return task_state(state, descriptions, offset)


def object_pose(item):
    return Pose(tuple(item["position"]), tuple(item["orientation_wxyz"]))


def label_normal(item, local_normal):
    rotation = Pose((0, 0, 0), object_pose(item).orientation_wxyz)
    return rotation.apply(local_normal)


def world_extents(item):
    if "extents" in item:
        return tuple(item["extents"])
    rotation = Pose((0, 0, 0), object_pose(item).orientation_wxyz)
    axes = [rotation.apply(axis) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    return tuple(sum(abs(axes[j][i]) * item["half_size"][j] for j in range(3)) for i in range(3))


def finger_forces(state, arm_id, object_id):
    """Read the measured finger forces for one arm and one parcel.

    This does not reinterpret a single Panda's two fingers as two robot arms.
    Missing arm observations are an integration error, never zero-force evidence.
    """
    contacts = state.get("arm_contacts", {})
    if arm_id not in contacts or object_id not in contacts[arm_id]:
        raise RuntimeError(
            f"Parcel handling needs measured arm_contacts[{arm_id!r}][{object_id!r}]; "
            "the dual-arm robot backend is not connected"
        )
    row = contacts[arm_id][object_id]
    values = tuple(row[name] for name in ("left_finger_n", "right_finger_n"))
    if any(
        (
            not isinstance(value, (int, float, np.integer, np.floating))
            or isinstance(value, (bool, np.bool_))
        )
        or not isfinite(value)
        or value < 0
        for value in values
    ):
        raise ValueError("arm contact forces must be finite nonnegative Newton values")
    return values


class ParcelFlipTask(BaseTask):
    moving_belt = False

    def augment_snapshot(self, state, world, offset):
        return parcel_snapshot(
            state, world, offset, self.config.conveyor_id, moving=self.moving_belt
        )

    required_arm_ids = ("left", "right")
    config_fields = frozenset(
        {
            "entities",
            "parcel_id",
            "conveyor_id",
            "arm_ids",
            "initial_orientation_wxyz",
            "belt_speed_m_s",
            "label_tolerance_rad",
            "required_dwell_s",
            "timeout_s",
            "contact_threshold_n",
            "release_threshold_n",
            "support_threshold_n",
            "co_grasp_dwell_s",
            "lift_clearance_m",
            "support_height_tolerance_m",
            "placement_margin_m",
            "relative_speed_limit_m_s",
            "angular_speed_limit_rad_s",
            "lost_height_m",
        }
    )

    def __init__(self, config):
        self.config = config
        self.validate_config()
        self.sample_episode(self.configured_seed)

    def validate_config(self):
        super().validate_config()
        cfg = self.config
        if tuple(cfg.arm_ids) != self.required_arm_ids:
            raise ValueError("this task requires explicit left and right arm identities")
        if cfg.parcel_id == cfg.conveyor_id:
            raise ValueError("parcel and conveyor IDs must differ")
        self.validate_belt_speed()
        if not 0 < cfg.label_tolerance_rad < pi / 2:
            raise ValueError("label angle tolerance must lie between zero and pi/2")
        for name in (
            "contact_threshold_n",
            "release_threshold_n",
            "support_threshold_n",
            "co_grasp_dwell_s",
            "lift_clearance_m",
            "support_height_tolerance_m",
            "placement_margin_m",
            "relative_speed_limit_m_s",
            "angular_speed_limit_rad_s",
            "lost_height_m",
        ):
            value = cfg[name]
            if (
                (
                    not isinstance(value, (int, float, np.integer, np.floating))
                    or isinstance(value, (bool, np.bool_))
                )
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")
        if cfg.release_threshold_n >= cfg.contact_threshold_n:
            raise ValueError("release threshold must be below grasp contact threshold")
        Pose((0, 0, 0), tuple(cfg.initial_orientation_wxyz))

    def validate_belt_speed(self):
        if self.config.belt_speed_m_s != 0:
            raise ValueError("phase one supports one parcel on a stationary conveyor only")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.definitions = configured_entities(self.task_id, self.config.entities)
        entities = {entity.entity_id: entity for entity in self.definitions}
        # The resolver includes robot and common-scene entities before task
        # entities. Preserve them; only the task's movable parcel is singular.
        movable_ids = {entity.entity_id for entity in self.definitions if entity.role == "movable"}
        if movable_ids != {self.config.parcel_id}:
            raise ValueError("phase one requires exactly one movable parcel")
        parcel = entities[self.config.parcel_id]
        conveyor = entities.get(self.config.conveyor_id)
        if conveyor is None or conveyor.role != "conveyor":
            raise ValueError("the selected scene must provide the task conveyor")
        annotation = load_label_metadata(parcel.parameters["usd_path"])
        self.label_normal_local = tuple(annotation["normal"])
        parameters = dict(parcel.parameters)
        parameters["initial_orientation_wxyz"] = tuple(self.config.initial_orientation_wxyz)
        parcel = replace(parcel, parameters=parameters)
        self.definitions = tuple(
            parcel if entity.entity_id == parcel.entity_id else entity
            for entity in self.definitions
        )
        self.parcel_spec = parcel
        self.sampled = {
            "seed": seed,
            "parcel_id": parcel.entity_id,
            "label_normal_local": self.label_normal_local,
            "initial_orientation_wxyz": tuple(self.config.initial_orientation_wxyz),
            "phase": "single_stationary_parcel",
        }
        initial = Pose((0, 0, 0), tuple(self.config.initial_orientation_wxyz))
        self.initial_label_z = initial.apply(self.label_normal_local)[2]
        if abs(self.initial_label_z) < cos(self.config.label_tolerance_rad):
            raise ValueError("phase one starts with a label facing either upwards or downwards")
        self.needs_flip = self.initial_label_z < 0
        self.reset_progress()

    def reset_progress(self):
        self.since = None
        self.co_grasp_since = None
        self.flipped_with_two_arms = False
        self.lift_seen = False
        self.last_time = None
        self.last_label_z = self.initial_label_z
        self.hacking_reason = ""
        self._achieved_subtasks = set()
        self.last_score = 0

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def reset(self, context, rng):
        self.reset_progress()
        context.set_initial_pose(
            self.config.parcel_id,
            self.parcel_spec.position,
            tuple(self.config.initial_orientation_wxyz),
        )

    def contacts(self, state):
        return {
            arm: finger_forces(state, arm, self.config.parcel_id) for arm in self.config.arm_ids
        }

    def belt_top(self, state):
        belt = state["entities"][self.config.conveyor_id]
        return belt["position"][2] + belt["half_size"][2]

    def lifted(self, state):
        item = state["entities"][self.config.parcel_id]
        bottom = item["position"][2] - world_extents(item)[2]
        contact = item.get("support_contact_n", {}).get(self.config.conveyor_id, 0.0)
        return (
            bottom > self.belt_top(state) + self.config.lift_clearance_m
            and contact < self.config.support_threshold_n
        )

    def supported(self, state):
        cfg = self.config
        item, belt = (state["entities"][name] for name in (cfg.parcel_id, cfg.conveyor_id))
        extent = world_extents(item)
        inside = all(
            abs(item["position"][i] - belt["position"][i]) + extent[i]
            <= belt["half_size"][i] + cfg.placement_margin_m
            for i in (0, 1)
        )
        bottom = item["position"][2] - extent[2]
        height_ok = abs(bottom - self.belt_top(state)) <= cfg.support_height_tolerance_m
        contact = item.get("support_contact_n", {}).get(cfg.conveyor_id, 0.0)
        relative_speed = sqrt(
            sum(
                (a - b) ** 2
                for a, b in zip(item["velocity"], belt.get("velocity", (0, 0, 0)), strict=True)
            )
        )
        angular_speed = sqrt(sum(value * value for value in item["angular_velocity"]))
        return (
            inside
            and height_ok
            and contact > cfg.support_threshold_n
            and relative_speed < cfg.relative_speed_limit_m_s
            and angular_speed < cfg.angular_speed_limit_rad_s
        )

    def update(self, state, dt):
        # All parcel motion comes from robot contact; only the belt mechanism is commanded.
        return (DeviceCommand(self.config.conveyor_id, self.config.belt_speed_m_s),)


MOVING_PARCEL_FLIP_FIELDS = ParcelFlipTask.config_fields | {
    "window_duration_s",
    "window_exit_y_m",
    "free_travel_m",
    "push_excess_m",
    "cooperative_rotation_rad",
    "downstream_travel_m",
    "manipulation_center_m",
}
