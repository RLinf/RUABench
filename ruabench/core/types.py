"""Serializable motion goals; trajectories are internal planner results."""

from dataclasses import dataclass, field
from math import isfinite, pi, sqrt

import numpy as np


def finite_tuple(values, size=None):
    values = tuple(values)
    if (
        (size is not None and len(values) != size)
        or not values
        or any(
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, (int, float, np.integer, np.floating))
            or not isfinite(v)
            for v in values
        )
    ):
        raise ValueError("expected finite numeric values")
    return values


def identity(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("identity must be a nonempty string")
    return value


def validate_cartesian_constraints(
    arrival_position_tolerance_m,
    arrival_orientation_tolerance_rad,
    local_joint_motion_limit_rad,
    local_cartesian_path_tolerance_m,
):
    for name, value, limit in (
        ("arrival position tolerance", arrival_position_tolerance_m, None),
        ("arrival orientation tolerance", arrival_orientation_tolerance_rad, pi),
        ("local Cartesian path tolerance", local_cartesian_path_tolerance_m, 0.02),
    ):
        if value is not None and (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not isfinite(value)
            or value <= 0
            or (limit is not None and value > limit)
        ):
            raise ValueError(f"invalid {name}")
    value = local_joint_motion_limit_rad
    if value is not None and (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not isfinite(value)
        or not 0 < value < pi / 2
    ):
        raise ValueError("invalid local joint motion limit")
    if (local_joint_motion_limit_rad is None) != (local_cartesian_path_tolerance_m is None):
        raise ValueError("local joint and Cartesian path constraints must be specified together")


def fixed_point_path_spec(value):
    """A carried point in the commanded tool frame, constrained in world coordinates."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {
        "point_in_tool_m",
        "anchor_world_m",
        "tolerance_m",
    }:
        raise ValueError("fixed point path requires point, world anchor and tolerance")
    tolerance = value["tolerance_m"]
    if (
        isinstance(tolerance, (bool, np.bool_))
        or not isinstance(tolerance, (int, float, np.integer, np.floating))
        or not isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("fixed point path tolerance must be positive and finite")
    return {
        "point_in_tool_m": finite_tuple(value["point_in_tool_m"], 3),
        "anchor_world_m": finite_tuple(value["anchor_world_m"], 3),
        "tolerance_m": tolerance,
    }


def hinge_arc_spec(value):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {
        "entity_id",
        "pivot_world_m",
        "axis_world",
        "start_angle_rad",
        "angle_rad",
        "step_rad",
        "speed_rad_s",
    }:
        raise ValueError("hinge arc requires entity, axis, pivot, angle, step and speed")
    axis = finite_tuple(value["axis_world"], 3)
    start, angle, step, speed = finite_tuple(
        (value["start_angle_rad"], value["angle_rad"], value["step_rad"], value["speed_rad_s"]), 4
    )
    if abs(sum(v * v for v in axis) - 1) > 1e-4 or not (
        0 < abs(angle) <= pi and 0.015 <= step <= 0.20 and 0 < speed <= 0.5
    ):
        raise ValueError("invalid hinge arc axis, length, step or speed")
    return {
        "entity_id": identity(value["entity_id"]),
        "pivot_world_m": finite_tuple(value["pivot_world_m"], 3),
        "axis_world": axis,
        "start_angle_rad": start,
        "angle_rad": angle,
        "step_rad": step,
        "speed_rad_s": speed,
    }


@dataclass(frozen=True)
class Pose:
    position_m: tuple
    orientation_wxyz: tuple = (1, 0, 0, 0)

    def __post_init__(self):
        object.__setattr__(self, "position_m", finite_tuple(self.position_m, 3))
        q = finite_tuple(self.orientation_wxyz, 4)
        norm = sqrt(sum(v * v for v in q))
        if abs(norm - 1) > 1e-4:
            raise ValueError("quaternion must have unit norm")
        object.__setattr__(self, "orientation_wxyz", q)

    def apply(self, vector):
        w, *q = self.orientation_wxyz

        def cross(a, b):
            return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

        uv = cross(q, vector)
        uuv = cross(q, uv)
        return tuple(self.position_m[i] + vector[i] + 2 * (w * uv[i] + uuv[i]) for i in range(3))

    def compose(self, child):
        a, b, c, d = self.orientation_wxyz
        w, x, y, z = child.orientation_wxyz
        return Pose(
            self.apply(child.position_m),
            (
                a * w - b * x - c * y - d * z,
                a * x + b * w + c * z - d * y,
                a * y - b * z + c * w + d * x,
                a * z + b * y - c * x + d * w,
            ),
        )

    def inverse(self):
        w, x, y, z = self.orientation_wxyz
        rotation = Pose((0, 0, 0), (w, -x, -y, -z))
        return Pose(rotation.apply(tuple(-v for v in self.position_m)), rotation.orientation_wxyz)

    def relative_to(self, parent):
        return parent.inverse().compose(self)


@dataclass(frozen=True)
class EEGoal:
    robot_id: str
    pose: Pose
    tool_frame: str | None = None
    linear_axis: str | None = (
        None  # Free axis in the robot-base frame; hold other axes and orientation.
    )
    linear_speed_m_s: float | None = None
    orientation_path_tolerance_rad: float | None = None
    time_scale: float = 1.0
    settle_error_rad: float | None = None
    arrival_position_tolerance_m: float | None = None
    arrival_orientation_tolerance_rad: float | None = None
    local_joint_motion_limit_rad: float | None = None
    local_cartesian_path_tolerance_m: float | None = None

    path_position_cost_scale: float = 0.0
    fixed_point_path: dict | None = None
    hinge_arc: dict | None = None
    waypoints: tuple[Pose, ...] = ()

    def __post_init__(self):
        identity(self.robot_id)
        validate_cartesian_constraints(
            self.arrival_position_tolerance_m,
            self.arrival_orientation_tolerance_rad,
            self.local_joint_motion_limit_rad,
            self.local_cartesian_path_tolerance_m,
        )
        scale = self.path_position_cost_scale
        if (
            isinstance(scale, (bool, np.bool_))
            or not isinstance(scale, (int, float, np.integer, np.floating))
            or not isfinite(scale)
            or scale < 0
        ):
            raise ValueError("path position cost scale must be finite and nonnegative")
        object.__setattr__(self, "fixed_point_path", fixed_point_path_spec(self.fixed_point_path))
        object.__setattr__(self, "hinge_arc", hinge_arc_spec(self.hinge_arc))
        waypoints = tuple(self.waypoints)
        if len(waypoints) > 8 or any(not isinstance(pose, Pose) for pose in waypoints):
            raise ValueError("waypoints require up to eight world-frame Pose values")
        if waypoints and (
            self.hinge_arc is not None
            or self.fixed_point_path is not None
            or self.linear_speed_m_s is not None
            or self.local_joint_motion_limit_rad is not None
        ):
            raise ValueError("Cartesian routes cannot mix specialized path constraints")
        object.__setattr__(self, "waypoints", waypoints)
        value = self.settle_error_rad
        if value is not None and (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not isfinite(value)
            or not 0 < value < pi / 2
        ):
            raise ValueError("invalid joint settling tolerance")
        if (
            isinstance(self.time_scale, (bool, np.bool_))
            or not isinstance(self.time_scale, (int, float, np.integer, np.floating))
            or not isfinite(self.time_scale)
            or not 1 <= self.time_scale <= 5
        ):
            raise ValueError("motion time scale must be within [1, 5]")
        if self.tool_frame is not None:
            identity(self.tool_frame)
        if not isinstance(self.pose, Pose):
            raise ValueError("EEGoal requires Pose")
        if self.linear_axis not in {None, "x", "y", "z"}:
            raise ValueError("linear_axis must be x, y, z or None")
        if self.linear_speed_m_s is not None and (
            self.linear_axis is None
            or isinstance(self.linear_speed_m_s, (bool, np.bool_))
            or not isinstance(self.linear_speed_m_s, (int, float, np.integer, np.floating))
            or not isfinite(self.linear_speed_m_s)
            or self.linear_speed_m_s <= 0
        ):
            raise ValueError("linear_speed_m_s requires a positive finite speed and linear_axis")
        value = self.orientation_path_tolerance_rad
        if value is not None and (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not isfinite(value)
            or not 0 < value < pi / 2
        ):
            raise ValueError("invalid orientation path tolerance")


@dataclass(frozen=True)
class JointGoal:
    robot_id: str
    joint_names: tuple
    positions_rad: tuple

    def __post_init__(self):
        identity(self.robot_id)
        names = tuple(identity(v) for v in self.joint_names)
        if len(set(names)) != len(names):
            raise ValueError("duplicate joints")
        object.__setattr__(self, "joint_names", names)
        object.__setattr__(self, "positions_rad", finite_tuple(self.positions_rad, len(names)))


@dataclass(frozen=True)
class GripperGoal:
    robot_id: str
    width_m: float

    def __post_init__(self):
        identity(self.robot_id)
        if finite_tuple((self.width_m,))[0] < 0:
            raise ValueError("gripper width must be nonnegative")


MotionGoal = EEGoal | JointGoal | GripperGoal


@dataclass(frozen=True)
class MotionFeedback:
    command_id: int = 0
    status: str = "idle"
    error: str | None = None
    planning_horizon_s: float = 1.5
    obstacle_horizon_s: float = 3.5
    trajectory_finished: bool = False
    contact_arrived: bool = False
    contact_tops: dict = field(default_factory=dict)

    matches_phase: bool = True

    @property
    def arrived(self):
        return self.status == "succeeded" and self.matches_phase


@dataclass(frozen=True)
class JointTrajectory:
    robot_id: str
    joint_names: tuple
    times_s: tuple
    positions_rad: tuple

    def __post_init__(self):
        identity(self.robot_id)
        names = tuple(identity(v) for v in self.joint_names)
        times = finite_tuple(self.times_s)
        if len(set(names)) != len(names) or len(times) < 2 or times[0] != 0:
            raise ValueError("invalid trajectory names/times")
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("trajectory times must increase")
        points = tuple(finite_tuple(p, len(names)) for p in self.positions_rad)
        if len(points) != len(times):
            raise ValueError("trajectory time/position count mismatch")
        object.__setattr__(self, "joint_names", names)
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "positions_rad", points)


def clamp_measured_positions(positions, limits, *, tolerance=1e-4):
    """Clamp only tiny measured joint-limit deflections, never commanded targets."""
    if (
        isinstance(tolerance, (bool, np.bool_))
        or not isinstance(tolerance, (int, float, np.integer, np.floating))
        or not isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("measured joint tolerance must be finite and nonnegative")
    limits = tuple(finite_tuple(pair, 2) for pair in limits)
    values = finite_tuple(positions, len(limits))
    if any(lower > upper for lower, upper in limits):
        raise ValueError("joint lower limit exceeds upper limit")
    if any(
        value < lower - tolerance or value > upper + tolerance
        for value, (lower, upper) in zip(values, limits)
    ):
        raise ValueError("measured joint exceeds limit tolerance")
    return tuple(min(upper, max(lower, value)) for value, (lower, upper) in zip(values, limits))


def ordered_positions(names, positions, expected, limits):
    names, expected = tuple(names), tuple(expected)
    values = finite_tuple(positions, len(names))
    if len(set(names)) != len(names) or (names != expected and set(names) != set(expected)):
        raise ValueError("goal must name every arm joint exactly once")
    result = values if names == expected else tuple(values[names.index(n)] for n in expected)
    if limits is not None and (
        len(limits) != len(expected)
        or any(not lo <= v <= hi for v, (lo, hi) in zip(result, limits))
    ):
        raise ValueError("joint target exceeds limits")
    return result
