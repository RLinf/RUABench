"""Rotation constraints and rigid-body motion prediction in the robot frame."""

from math import acos, ceil, cos, dist, isfinite, pi, sin, sqrt

import numpy as np

from ruabench.core.types import Pose, finite_tuple, fixed_point_path_spec


def densify_joint_path(positions, interval_s, maximum_interval_s=0.005):
    """Sample the executor's linear joint interpolation, including both endpoints."""
    for value in (interval_s, maximum_interval_s):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not isfinite(value)
            or value <= 0
        ):
            raise ValueError("joint path intervals must be positive and finite")
    if not positions:
        raise ValueError("empty joint path")
    points = [finite_tuple(row, len(positions[0])) for row in positions]
    subdivisions = max(1, ceil(interval_s / maximum_interval_s))
    dense = [points[0]]
    for a, b in zip(points, points[1:]):
        dense.extend(
            tuple(x + (y - x) * part / subdivisions for x, y in zip(a, b))
            for part in range(1, subdivisions + 1)
        )
    return dense, interval_s / subdivisions


def validate_fixed_point_path(positions, quaternions, specification, base_pose):
    """Check a carried tool-frame point against its fixed world anchor at every FK sample."""
    guard = fixed_point_path_spec(specification)
    if guard is None or not positions or len(positions) != len(quaternions):
        raise ValueError("fixed point path requires matching nonempty FK poses")
    errors = [
        dist(
            base_pose.compose(Pose(p, q)).apply(guard["point_in_tool_m"]),
            guard["anchor_world_m"],
        )
        for p, q in zip(positions, quaternions)
    ]
    maximum = max(errors)
    # One micrometre covers float32 FK roundoff; never a task-scale relaxation.
    if maximum > guard["tolerance_m"] + 1e-6:
        raise ValueError(
            f"trajectory violates fixed point path: {maximum:.6f} > "
            f"{guard['tolerance_m']:.6f} m; sample={errors.index(maximum)}"
        )
    return {
        "maximum_fixed_point_error_m": maximum,
        "fixed_point_path_limit_m": guard["tolerance_m"],
        "fixed_point_path_samples": len(errors),
    }


def rotation_distance(a, b):
    na = sqrt(sum(v * v for v in a))
    nb = sqrt(sum(v * v for v in b))
    if min(na, nb) < 1e-12:
        raise ValueError("invalid orientation quaternion")
    return 2 * acos(min(1.0, abs(sum(x * y for x, y in zip(a, b))) / (na * nb)))


def bounded_rotation(q, limit):
    norm = sqrt(sum(v * v for v in q))
    values = tuple(v / norm for v in q)
    if values[0] < 0:
        values = tuple(-v for v in values)
    angle = 2 * acos(min(1.0, max(-1.0, values[0])))
    if angle <= limit or angle < 1e-10:
        return values
    scale = sin(limit / 2) / sqrt(sum(v * v for v in values[1:]))
    return (cos(limit / 2), *(v * scale for v in values[1:]))


def validate_rotation_path(quaternions, limit):
    if (
        isinstance(limit, (bool, np.bool_))
        or not isinstance(limit, (int, float, np.integer, np.floating))
        or not isfinite(limit)
        or not 0 < limit < pi / 2
    ):
        raise ValueError("orientation path limit must be between zero and pi/2")
    maximum = max(rotation_distance(quaternions[0], q) for q in quaternions)
    if maximum > limit + 1e-4:
        raise ValueError(
            f"trajectory violates orientation path limit: {maximum:.6f} > {limit:.6f} rad"
        )
    return {"maximum_orientation_excursion_rad": maximum, "orientation_path_limit_rad": limit}


def forecast_pose(motion, elapsed_s):
    if motion["geometry"] != "linear_rigid":
        raise ValueError("unsupported timed conveyor forecast")

    if not 0 <= elapsed_s <= 8:
        raise ValueError("linear rigid forecast requires a horizon within 8 seconds")
    body = Pose(**motion["pose_world"])
    velocity = motion["velocity_world_m_s"]
    omega = motion.get("angular_velocity_world_rad_s", (0, 0, 0))
    speed = sqrt(sum(v * v for v in omega))
    turn = (
        (1, 0, 0, 0)
        if speed < 1e-10
        else (
            cos(speed * elapsed_s / 2),
            *(v / speed * sin(speed * elapsed_s / 2) for v in omega),
        )
    )
    orientation = (
        Pose((0, 0, 0), turn).compose(Pose((0, 0, 0), body.orientation_wxyz)).orientation_wxyz
    )
    world = Pose(
        tuple(body.position_m[i] + velocity[i] * elapsed_s for i in range(3)),
        orientation,
    )
    return world.relative_to(Pose(**motion["base_pose"]))


def forecast_world(description, elapsed_s):
    world = {
        kind: {name: dict(value) for name, value in obstacles.items()}
        for kind, obstacles in description["world"].items()
    }
    for name, motion in description.get("dynamic_meshes", {}).items():
        pose = forecast_pose(motion, elapsed_s)
        world["mesh"][name]["pose"] = [*pose.position_m, *pose.orientation_wxyz]
    return world
