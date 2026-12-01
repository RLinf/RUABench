"""Conservative, opt-in local motion guards; never replace native collision checks."""

import numpy as np


def local_ik_indices(solutions, success, feasible, current, limit):
    """Keep only successful feasible IK in the current joint branch, nearest first."""
    points = np.asarray(solutions, dtype=float).reshape(-1, len(current))
    delta = points - np.asarray(current, dtype=float)
    maximum = np.max(np.abs(delta), axis=1)
    mask = np.asarray(success, dtype=bool).reshape(-1)
    if feasible is not None:
        mask &= np.asarray(feasible, dtype=bool).reshape(-1)
    mask &= np.isfinite(points).all(axis=1) & (maximum <= limit)
    indices = np.flatnonzero(mask)
    indices = indices[np.argsort(np.linalg.norm(delta[indices], axis=1), kind="stable")]
    return indices.tolist(), {
        "candidate_count": len(points),
        "successful_feasible_local_count": len(indices),
        "max_joint_delta_rad_by_candidate": [float(v) if np.isfinite(v) else None for v in maximum],
        "nonfinite_candidate_count": int((~np.isfinite(points).all(axis=1)).sum()),
        "selected_indices_nearest_first": indices.tolist(),
    }


def validate_arrival_endpoint(
    position,
    quaternion,
    *,
    target_position,
    target_quaternion,
    position_tolerance,
    orientation_tolerance,
):
    """Reserve 20% of the measured arrival budget for real tracking/model error."""
    error = float(np.linalg.norm(np.asarray(position) - np.asarray(target_position)))
    q, target = np.asarray(quaternion, dtype=float), np.asarray(target_quaternion, dtype=float)
    if (
        not (np.isfinite(q).all() and np.isfinite(target).all())
        or min(np.linalg.norm(q), np.linalg.norm(target)) < 1e-9
    ):
        raise ValueError("invalid arrival endpoint quaternion")
    angle = float(
        2
        * np.arccos(
            np.clip(abs(np.dot(q, target) / np.linalg.norm(q) / np.linalg.norm(target)), 0, 1)
        )
    )
    p_budget = position_tolerance * 0.8 if position_tolerance is not None else None
    q_budget = orientation_tolerance * 0.8 if orientation_tolerance is not None else None
    if not np.isfinite(error) or (p_budget is not None and error > p_budget):
        raise ValueError(
            f"trajectory endpoint exceeds reserved arrival position budget: {error:.6f} m"
        )
    if q_budget is not None and angle > q_budget:
        raise ValueError(
            f"trajectory endpoint exceeds reserved arrival orientation budget: {angle:.6f} rad"
        )
    return {
        "arrival_endpoint_position_error_m": error,
        "arrival_endpoint_orientation_error_rad": angle,
        "planned_arrival_position_budget_m": p_budget,
        "planned_arrival_orientation_budget_rad": q_budget,
    }


def validate_local_path(
    joints,
    positions,
    quaternions,
    *,
    current,
    start_position,
    start_quaternion,
    target_position,
    joint_limit,
    path_tolerance,
    target_quaternion=None,
    endpoint_position_tolerance=None,
    endpoint_orientation_tolerance=None,
):
    """Bound every interpolated waypoint around actual-start FK and the goal segment.

    This is an extra rejection gate, never evidence of collision clearance. Native
    full robot/self/payload collision verification must still run afterwards.
    """
    q = np.asarray(joints, dtype=float)
    p = np.asarray(positions, dtype=float)
    orientation = np.asarray(quaternions, dtype=float)
    if not all(np.isfinite(x).all() for x in (q, p, orientation)):
        raise ValueError("nonfinite local motion path")
    maximum_joint = float(np.max(np.abs(q - np.asarray(current))))
    if maximum_joint > joint_limit + 1e-7:
        raise ValueError(f"local motion leaves current joint branch: {maximum_joint:.6f} rad")
    start, target = np.asarray(start_position), np.asarray(target_position)
    direction = target - start
    denominator = float(direction @ direction)
    if denominator > 0.0151**2:
        raise ValueError("local motion request exceeds the near-contact translation range")
    fraction = (
        np.clip((p - start) @ direction / denominator, 0, 1) if denominator else np.zeros(len(p))
    )
    nearest = start + fraction[:, None] * direction
    maximum_path = float(np.linalg.norm(p - nearest, axis=1).max())
    if maximum_path > path_tolerance + 1e-7:
        raise ValueError(f"local motion leaves Cartesian contact corridor: {maximum_path:.6f} m")
    initial = np.asarray(start_quaternion, dtype=float)
    if not np.isfinite(initial).all() or np.linalg.norm(initial) < 1e-9:
        raise ValueError("invalid local motion start quaternion")
    initial /= np.linalg.norm(initial)
    norms = np.linalg.norm(orientation, axis=1)
    if np.any(norms < 1e-9):
        raise ValueError("invalid local motion quaternion")
    dots = np.abs((orientation / norms[:, None]) @ initial)
    maximum_rotation = float((2 * np.arccos(np.clip(dots, 0, 1))).max())
    if maximum_rotation > 0.10 + 1e-7:
        raise ValueError(f"local motion changes held orientation: {maximum_rotation:.6f} rad")
    endpoint_error = float(np.linalg.norm(p[-1] - target))
    if endpoint_position_tolerance is not None and endpoint_error > endpoint_position_tolerance:
        raise ValueError(
            f"local trajectory endpoint misses arrival position: {endpoint_error:.6f} m"
        )
    endpoint_angle = None
    if target_quaternion is not None:
        target_q = np.asarray(target_quaternion, dtype=float)
        if not np.isfinite(target_q).all() or np.linalg.norm(target_q) < 1e-9:
            raise ValueError("invalid local motion target quaternion")
        target_q /= np.linalg.norm(target_q)
        endpoint_angle = float(
            2 * np.arccos(np.clip(abs(np.dot(orientation[-1] / norms[-1], target_q)), 0, 1))
        )
        if (
            endpoint_orientation_tolerance is not None
            and endpoint_angle > endpoint_orientation_tolerance
        ):
            raise ValueError(
                f"local trajectory endpoint misses arrival orientation: {endpoint_angle:.6f} rad"
            )
    return {
        "local_motion_endpoint_position_error_m": endpoint_error,
        "local_motion_endpoint_orientation_error_rad": endpoint_angle,
        "local_motion_max_joint_delta_rad": maximum_joint,
        "local_motion_max_cartesian_deviation_m": maximum_path,
        "local_motion_max_orientation_change_rad": maximum_rotation,
    }


# Optional local IK seed selection with full trajectory collision and path validation.
def nearby_pose(backend, planner, robot, request, current, full_spheres, optimization_world):
    from rbench.motion.types import Pose

    if request["kind"] != "ee":
        return None
    local = Pose(**request["goal"]["pose"]).relative_to(Pose(**robot["base_pose"]))
    target = backend._pose([*local.position_m, *local.orientation_wxyz])
    goal = backend.GoalToolPose.from_poses({robot["tool_frame"]: target}, num_goalset=1)
    pose = planner.compute_kinematics(current).tool_poses.get_link_pose(robot["tool_frame"])
    if float((pose.position.reshape(-1, 3)[0] - target.position.reshape(-1, 3)[0]).norm()) > 0.03:
        return None
    ik = planner.ik_solver.solve_pose(
        goal, current_state=current, return_seeds=min(16, planner.ik_solver.config.num_seeds)
    )
    points = ik.solution.reshape(-1, len(robot["joint_names"]))
    ok = ik.success.reshape(-1)
    delta = (points - current.position.reshape(1, -1)).abs().amax(dim=1)
    params = planner.attachment_manager.kinematics_params
    masked = params.link_spheres.clone()
    axis = request["goal"].get("linear_axis")
    guard = request["goal"].get("orientation_path_tolerance_rad")
    weights = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0] if axis is None else [1.0] * 6
    if axis is not None:
        weights["xyz".index(axis)] = 0.0
    if guard is not None:
        weights = [x * backend.config.get("path_pose_cost_scale", 1.0) for x in weights]
    try:
        for index in delta.argsort().cpu().tolist():
            if not bool(ok[index]) or float(delta[index]) > 0.25:
                continue
            endpoint = backend.JointState.from_position(
                points[index : index + 1], joint_names=planner.kinematics.joint_names
            )
            params.link_spheres.copy_(full_spheres)
            try:
                backend._validate_static(
                    planner,
                    backend._joints(
                        [points[index].cpu().tolist()] * 2, planner.kinematics.joint_names
                    ),
                    request["scene"],
                )
            except ValueError:
                continue
            finally:
                params.link_spheres.copy_(masked)
                backend._update_world(planner, optimization_world)
            if axis is not None or guard is not None:
                planner.update_tool_pose_criteria(
                    {
                        robot["tool_frame"]: backend.ToolPoseCriteria(
                            non_terminal_pose_axes_weight_factor=weights,
                            project_distance_to_goal=False,
                            device_cfg=backend.device,
                        )
                    }
                )
            seed = (
                points[index]
                .reshape(1, 1, -1)
                .repeat(1, planner.trajopt_solver.config.num_seeds, 1)
            )
            result = planner.trajopt_solver.solve_pose(
                goal, current, seed_config=seed, use_implicit_goal=False, goal_state=endpoint
            )
            if result is not None and bool(result.success.any()):
                trajectory = result.get_interpolated_plan().reorder(robot["joint_names"])
                description = dict(request["scene"])
                if guard is not None:
                    description["orientation_path"] = {
                        "tool_frame": robot["tool_frame"],
                        "tolerance_rad": guard,
                    }
                    if axis == "z":
                        description["orientation_path"]["vertical_target_z_m"] = local.position_m[2]
                params.link_spheres.copy_(full_spheres)
                try:
                    backend._validate(planner, trajectory, description)
                except ValueError:
                    continue
                else:
                    return result
                finally:
                    params.link_spheres.copy_(masked)
                    backend._update_world(planner, optimization_world)
        return None
    finally:
        params.link_spheres.copy_(masked)
        backend._update_world(planner, optimization_world)
        planner.update_tool_pose_criteria(
            {robot["tool_frame"]: backend.ToolPoseCriteria(device_cfg=backend.device)}
        )
