"""cuRobo trajectory solving, waypoint planning, and hinge-arc planning."""

import json
from math import acos, ceil, cos, hypot, isfinite, pi, prod, sin
from time import monotonic_ns

from ruabench.core.types import Pose
from ruabench.env.planner.curobo.engine import CuroboEngine
from ruabench.env.planner.curobo.geometry import linear_speed_timing
from ruabench.env.planner.curobo.model import FIXED_POINT_TOOL_FRAME
from ruabench.env.planner.curobo.validation import CuroboValidationMixin


class CuroboBackend(CuroboValidationMixin, CuroboEngine):
    def _solve_local_pose(self, planner, goal, request, current):
        """Search current-branch IK explicitly; no global/graph fallback near contact."""
        from ruabench.env.planner.curobo.local_motion import local_ik_indices

        self._local_search_audit = []
        result = None
        limit = request["goal"]["local_joint_motion_limit_rad"]
        wanted = planner.trajopt_solver.config.num_seeds
        for _ in range(self.config["max_attempts"]):
            ik = planner.ik_solver.solve_pose(
                goal, return_seeds=self.config["ik_seeds"], current_state=current
            )
            indices, audit = local_ik_indices(
                ik.solution.detach().cpu().tolist(),
                ik.success.detach().cpu().tolist(),
                ik.feasible.detach().cpu().tolist() if ik.feasible is not None else None,
                current.position.reshape(-1, len(planner.kinematics.joint_names))[0]
                .detach()
                .cpu()
                .tolist(),
                limit,
            )
            self._local_search_audit.append(audit)
            if not indices:
                continue
            points = ik.solution.reshape(-1, len(request["current_positions_rad"]))
            chosen = [indices[i % len(indices)] for i in range(wanted)]
            seeds = points[self.torch.tensor(chosen, device=points.device)].reshape(1, wanted, -1)
            result = planner.trajopt_solver.solve_pose(
                goal,
                current,
                seed_config=seeds,
                use_implicit_goal=True,
                finetune_attempts=1,
                finetune_dt_scale=0.55,
            )
            if bool(result.success.any().item()):
                break
        return result

    def _uses_local_guarded_pose(self, request):
        return bool(
            self.config.get("guarded_pose_local_ik", False)
            and request["kind"] == "ee"
            and request["goal"].get("local_joint_motion_limit_rad") is None
            and request["goal"].get("linear_axis") is None
            and request["goal"].get("orientation_path_tolerance_rad") is not None
        )

    def _solve_local_guarded_pose(self, planner, goal, current):
        ik = planner.ik_solver
        lm = ik.seed_ik_solver
        seed_count = lm.config.num_seeds if lm is not None else ik.config.num_seeds
        seeds = current.position.view(1, 1, -1).repeat(1, seed_count, 1)
        result = ik.solve_pose(
            goal, current_state=current, seed_config=seeds, return_seeds=ik.config.num_seeds
        )
        dimension = current.position.shape[-1]
        solutions = result.solution.reshape(-1, dimension)
        start = current.position.reshape(-1).cpu().tolist()
        candidates = []
        limit = self.config.get("guarded_pose_max_joint_delta_rad", 1.0)
        for index, (point, success) in enumerate(
            zip(solutions.cpu().tolist(), result.success.reshape(-1).cpu().tolist(), strict=True)
        ):
            delta = [abs(a - b) for a, b in zip(point, start, strict=True)]
            if success and all(isfinite(v) for v in delta) and max(delta) <= limit:
                candidates.append((sum(v * v for v in delta), index))
        if not candidates:
            self._local_guard_failure_reason = (
                f"guarded pose has no successful local IK within {limit:.6f} rad per joint"
            )
            return None
        _, index = min(candidates)
        target = self.JointState.from_position(
            solutions[index].reshape(1, -1), joint_names=planner.kinematics.joint_names
        )
        self._local_guard_failure_reason = "guarded pose local joint-space trajectory was rejected"
        return planner.plan_cspace(target, current, max_attempts=1, enable_graph_attempt=99)

    def _default_tool_pose_criteria(self, robot, *, fixed_tcp=None):
        criteria = {robot["tool_frame"]: self.ToolPoseCriteria(device_cfg=self.device)}
        if fixed_tcp is None:
            fixed_tcp = getattr(self, "active_fixed_tcp", {}).get(robot.get("robot_id"), False)
        if fixed_tcp:
            criteria[FIXED_POINT_TOOL_FRAME] = self.ToolPoseCriteria(
                terminal_pose_axes_weight_factor=[0.0] * 6,
                non_terminal_pose_axes_weight_factor=[0.0] * 6,
                device_cfg=self.device,
            )
        return criteria

    def _solve(self, planner, robot, request, current):
        if request["kind"] == "ee":
            local = Pose(**request["goal"]["pose"]).relative_to(Pose(**robot["base_pose"]))
            target = self._pose([*local.position_m, *local.orientation_wxyz])
            poses = {robot["tool_frame"]: target}
            tcp_scale = (
                self.config.get("fixed_point_tcp_cost_scale", 0.0)
                if getattr(self, "active_fixed_tcp", {}).get(robot.get("robot_id"), False)
                else 0.0
            )
            fixed_point = request["goal"].get("fixed_point_path")
            if tcp_scale > 0:
                position = (
                    Pose(**robot["base_pose"]).inverse().apply(fixed_point["anchor_world_m"])
                    if fixed_point is not None
                    else local.position_m
                )
                poses[FIXED_POINT_TOOL_FRAME] = self._pose([*position, 1, 0, 0, 0])
            goal = self.GoalToolPose.from_poses(poses, num_goalset=1)
            if request["goal"].get("local_joint_motion_limit_rad") is not None:
                return self._solve_local_pose(planner, goal, request, current)
            if self._uses_local_guarded_pose(request):
                return self._solve_local_guarded_pose(planner, goal, current)
            position_cost = request["goal"].get("path_position_cost_scale", 0.0)
            # The nearby solver builds a single-tool goal and does not install
            # fixed-tip or additional hand-position costs. Use the full solver
            # for these opt-in constraints, preserving the ordinary fast path.
            if (
                self.config.get("nearby_ik", False)
                and fixed_point is None
                and position_cost == 0
                and tcp_scale == 0
            ):
                from ruabench.env.planner.curobo.local_motion import nearby_pose

                result = nearby_pose(
                    self,
                    planner,
                    robot,
                    request,
                    current,
                    self._nearby_full_spheres,
                    self._nearby_optimization_world,
                )
                if result is not None:
                    return result
            axis = request["goal"].get("linear_axis")
            orientation_guard = request["goal"].get("orientation_path_tolerance_rad")
            if axis is None and orientation_guard is None and position_cost == 0 and tcp_scale == 0:
                return planner.plan_pose(goal, current, max_attempts=self.config["max_attempts"])
            weights = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0] if axis is None else [1.0] * 6
            if axis is not None:
                weights["xyz".index(axis)] = 0.0
            path_scale = (
                self.config.get("path_pose_cost_scale", 1.0)
                if orientation_guard is not None
                else 1.0
            )
            weights = [w * path_scale for w in weights]
            if position_cost > 0:
                weights[:3] = [position_cost] * 3
                if axis is None and orientation_guard is None:
                    weights[3:] = [0.0] * 3
            # SDK linear-motion criteria, explicitly allocated on this planner's device.
            criteria = self._default_tool_pose_criteria(robot)
            if axis is not None or orientation_guard is not None or position_cost > 0:
                criteria[robot["tool_frame"]] = self.ToolPoseCriteria(
                    non_terminal_pose_axes_weight_factor=weights,
                    project_distance_to_goal=False,
                    device_cfg=self.device,
                )
            if tcp_scale > 0 and fixed_point is not None:
                criteria[FIXED_POINT_TOOL_FRAME] = self.ToolPoseCriteria(
                    terminal_pose_axes_weight_factor=[0.0] * 6,
                    non_terminal_pose_axes_weight_factor=[tcp_scale] * 3 + [0.0] * 3,
                    project_distance_to_goal=False,
                    device_cfg=self.device,
                )
            planner.update_tool_pose_criteria(criteria)
            try:
                return planner.plan_pose(goal, current, max_attempts=self.config["max_attempts"])
            finally:
                planner.update_tool_pose_criteria(self._default_tool_pose_criteria(robot))
        data = request["goal"]
        target = self._joints([data["positions_rad"]], data["joint_names"]).reorder(
            planner.kinematics.joint_names
        )
        return planner.plan_cspace(target, current, max_attempts=self.config["max_attempts"])

    @staticmethod
    def _contact_scenes(description):
        world = description["world"]
        identities = description["obstacle_entities"]
        present = set(identities.values())
        permissions = [p for p in description.get("permissions", ()) if p["entity_id"] in present]
        excluded = {p["entity_id"] for p in permissions}
        links = frozenset(link for p in permissions for link in p["robot_links"])
        candidates = []
        if excluded:
            filtered = {
                kind: {
                    name: value
                    for name, value in obstacles.items()
                    if identities.get(name) not in excluded
                }
                for kind, obstacles in world.items()
            }
            candidates.append((frozenset(), excluded, {k: v for k, v in filtered.items() if v}))
        for mask in dict.fromkeys((links & {"held_object"}, links)):
            candidates.append((mask, set(), world))
        return tuple(candidates)

    def plan(self, request):
        if request["goal"].get("hinge_arc") is not None:
            return self._plan_hinge_arc(request)
        if request["goal"].get("waypoints"):
            return self._plan_waypoints(request)
        if self.config.get("fixed_point_tcp_cost_scale", 0) == 0:
            return self._plan(request)
        robot_id = request["goal"]["robot_id"]
        try:
            return self._plan(request)
        finally:
            if robot_id in self.planners:
                try:
                    self.planners[robot_id].update_tool_pose_criteria(
                        self._default_tool_pose_criteria(self.robots[robot_id])
                    )
                finally:
                    # Restore the inactive virtual frame even on failed verification
                    # or solver exceptions; preserve the last valid measured fingers.
                    self._update_locked_joints(
                        robot_id,
                        {
                            "locked_joints": self.locked_positions.get(
                                robot_id,
                                self.models[robot_id]["robot_cfg"]["kinematics"].get(
                                    "lock_joints", {}
                                ),
                            )
                        },
                    )

    def _plan_waypoints(self, request):
        from ruabench.env.planner.curobo.route import blend_and_retime

        goal = request["goal"]
        robot_id = goal["robot_id"]
        robot = self.robots[robot_id]
        names = robot["joint_names"]
        scene = request["scene"]
        if scene.get("timing"):
            return {"success": False, "error": "Cartesian routes require an untimed planning scene"}
        targets = [Pose(**p) for p in (*goal["waypoints"], goal["pose"])]
        attachment = scene.get("attachment")
        planner = self._planner_for(robot_id, self._attachment_capacity(attachment))
        self._update_locked_joints(robot_id, scene)
        initial = request["current_positions_rad"]
        current = initial

        def as_vector(pose):
            return [*pose.position_m, *pose.orientation_wxyz]

        def tool_pose(q):
            joints = self._joints([q], names).reorder(planner.kinematics.joint_names)
            pose = planner.compute_kinematics(joints).tool_poses.get_link_pose(robot["tool_frame"])
            return Pose(
                tuple(pose.position.reshape(-1, 3)[0].cpu().tolist()),
                tuple(pose.quaternion.reshape(-1, 4)[0].cpu().tolist()),
            )

        if attachment:
            vector = attachment["pose"]
            relative_object = Pose(vector[:3], vector[3:]).relative_to(tool_pose(initial))
        segments = []
        for index, pose in enumerate(targets, 1):
            part_scene = scene
            if attachment:
                placed = tool_pose(current).compose(relative_object)
                part_scene = {**scene, "attachment": {**attachment, "pose": as_vector(placed)}}
            part = {
                **request,
                "command_id": 1000 * request["command_id"] + index,
                "current_positions_rad": current,
                "scene": part_scene,
                "goal": {
                    **goal,
                    "waypoints": (),
                    "linear_axis": goal.get("linear_axis") if index == len(targets) else None,
                    "pose": {
                        "position_m": pose.position_m,
                        "orientation_wxyz": pose.orientation_wxyz,
                    },
                },
            }
            planned = self._plan(part)
            if not planned["success"]:
                return {**planned, "error": f"Cartesian route segment {index}: {planned['error']}"}
            points = planned["trajectory"]["positions_rad"]
            segments.append(points)
            current = points[-1]

        planner.attachment_manager.detach()
        if attachment:
            spheres = self._tensor(attachment["spheres"])
            if spheres.shape[0] == 1:
                spheres = spheres.repeat(2, 1)
            start = self._joints([initial], names).reorder(planner.kinematics.joint_names)
            planner.attachment_manager.update(
                spheres,
                start,
                world_objects_pose_offset=self._pose(attachment["pose"]),
            )
        try:
            for radius in (0.025, 0.008, 0.0):
                path, times, joins = blend_and_retime(segments, radius_rad=radius)
                try:
                    proof = self._validate_static(planner, self._joints([path], names), scene)
                except ValueError as error:
                    reason = str(error)
                    continue
                return {
                    "success": True,
                    "collision_verification": {
                        **proof,
                        "route_segments": len(segments),
                        "route_blended_joins": joins if radius else 0,
                        "route_blend_radius_rad": radius,
                    },
                    "trajectory": {
                        "robot_id": robot_id,
                        "joint_names": names,
                        "times_s": times,
                        "positions_rad": path,
                    },
                }
            return {"success": False, "error": f"continuous route verification failed: {reason}"}
        finally:
            planner.attachment_manager.detach()
            self._update_world(planner, scene["world"])

    def _plan_hinge_arc(self, request):
        """Plan short checked hinge arcs and execute their joint path as one motion."""
        from collections import deque
        from copy import deepcopy

        from ruabench.core.types import hinge_arc_spec

        goal = request["goal"]
        arc = hinge_arc_spec(goal["hinge_arc"])
        end_angle = arc["angle_rad"]
        pivot, axis = arc["pivot_world_m"], arc["axis_world"]
        robot = self.robots[goal["robot_id"]]
        base = Pose(**robot["base_pose"])
        pivot_local = base.inverse().apply(pivot)
        axis_local = Pose((0, 0, 0), base.inverse().orientation_wxyz).apply(axis)

        def swing(pose, angle, centre, direction):
            rot = Pose((0, 0, 0), (cos(angle / 2), *(v * sin(angle / 2) for v in direction)))
            relative = tuple(a - b for a, b in zip(pose.position_m, centre))
            moved = rot.compose(Pose(relative, pose.orientation_wxyz))
            return Pose(
                tuple(a + b for a, b in zip(centre, moved.position_m)), moved.orientation_wxyz
            )

        door_parts = {
            name
            for name, entity in request["scene"]["obstacle_entities"].items()
            if entity == arc["entity_id"]
        }
        if not door_parts:
            return {"success": False, "error": "hinge has no collision geometry"}

        def scene_at_angle(angle):
            scene = deepcopy(request["scene"])
            for shapes in scene["world"].values():
                for name in door_parts.intersection(shapes):
                    shape = shapes[name]
                    old = shape["pose"]
                    moved = swing(Pose(old[:3], old[3:]), angle, pivot_local, axis_local)
                    shape["pose"] = [*moved.position_m, *moved.orientation_wxyz]
            return scene

        if not hasattr(self, "_opening_arcs"):
            self._opening_arcs = {}
        key = (goal["robot_id"], arc["entity_id"])
        if end_angle < 0 and key in self._opening_arcs:
            try:
                path, progress = self._checked_reverse_hinge_arc(
                    request,
                    arc,
                    self._opening_arcs[key],
                    scene_at_angle,
                )
                return self._retime_hinge_arc(
                    arc, robot, path, progress, {"hinge_arc_reversed_opening": True}
                )
            except ValueError as error:
                # Try a new continuous arc when the current scene no longer
                # admits the recorded opening path.
                reverse_failure = str(error)
        else:
            reverse_failure = None

        tool_start = swing(Pose(**goal["pose"]), -end_angle, pivot, axis)
        segments = ceil(abs(end_angle) / arc["step_rad"])
        pending = deque(end_angle * i / segments for i in range(1, segments + 1))
        angle = 0.0
        path = [tuple(request["current_positions_rad"])]
        progress = [0.0]
        checked = []
        attempt_id = 0
        while pending:
            target_angle = pending.popleft()
            attempt_id += 1
            target = swing(tool_start, target_angle, pivot, axis)
            part = {
                **request,
                "command_id": request["command_id"] * 1000 + attempt_id,
                "current_positions_rad": path[-1],
                "goal": {
                    **goal,
                    "hinge_arc": None,
                    "pose": {
                        "position_m": target.position_m,
                        "orientation_wxyz": target.orientation_wxyz,
                    },
                },
                "scene": scene_at_angle(angle),
            }
            planned = self._plan(part)
            if not planned["success"]:
                if abs(target_angle - angle) > 0.035:
                    pending.appendleft(target_angle)
                    pending.appendleft((angle + target_angle) / 2)
                    continue
                return {
                    "success": False,
                    "error": f"hinge arc rejected at {target_angle:.3f} rad: {planned['error']}",
                    "attempts": planned.get("attempts", []),
                    "reverse_failure": reverse_failure,
                }
            points = planned["trajectory"]["positions_rad"]
            if max(abs(a - b) for a, b in zip(points[0], path[-1])) > 1e-5:
                return {"success": False, "error": "hinge arc joint paths do not join"}
            distances = [
                hypot(*(a - b for a, b in zip(start, end)))
                for start, end in zip(points, points[1:])
            ]
            length = sum(distances)
            if length < 1e-8:
                return {"success": False, "error": "hinge arc planner returned no motion"}
            travelled = 0.0
            for point, distance in zip(points[1:], distances):
                travelled += distance
                if distance > 1e-9:
                    fraction = travelled / length
                    path.append(tuple(point))
                    progress.append(abs(angle + fraction * (target_angle - angle)) / abs(end_angle))
            checked.append(target_angle)
            angle = target_angle

        if end_angle > 0:
            self._opening_arcs[key] = (
                arc["pivot_world_m"],
                [arc["start_angle_rad"] + f * end_angle for f in progress],
                path,
            )
        return self._retime_hinge_arc(
            arc, robot, path, progress, {"hinge_arc_checked_angles_rad": checked}
        )

    def _checked_reverse_hinge_arc(self, request, arc, opening, scene_at_angle):
        from bisect import bisect_right
        from math import dist

        pivot, angles, opening_path = opening
        start = arc["start_angle_rad"]
        end = start + arc["angle_rad"]
        if dist(pivot, arc["pivot_world_m"]) > 0.003 or (
            start > angles[-1] + 0.02 or end < angles[0] - 0.01
        ):
            raise ValueError("opening path does not match the current hinge")

        def joints_at(angle):
            if angle <= angles[0]:
                return opening_path[0]
            if angle >= angles[-1]:
                return opening_path[-1]
            i = bisect_right(angles, angle) - 1
            u = (angle - angles[i]) / (angles[i + 1] - angles[i])
            return tuple(a + (b - a) * u for a, b in zip(opening_path[i], opening_path[i + 1]))

        current = tuple(request["current_positions_rad"])
        on_arc = joints_at(start)
        if max(abs(a - b) for a, b in zip(current, on_arc)) > 0.075:
            raise ValueError("current joints have drifted away from the opening path")
        samples = [(start, current), (start, on_arc)]
        samples.extend(
            (angle, joints)
            for angle, joints in reversed(list(zip(angles, opening_path)))
            if end < angle < start
        )
        samples.append((end, joints_at(end)))
        path = [p for _, p in samples]
        progress = [(start - angle) / (start - end) for angle, _ in samples]

        robot_id = request["goal"]["robot_id"]
        names = self.robots[robot_id]["joint_names"]
        planner = self._planner_for(robot_id, self._attachment_capacity(None))
        planner.attachment_manager.detach()
        self._update_locked_joints(robot_id, request["scene"])
        first = 0
        try:
            while first < len(samples) - 1:
                angle = samples[first][0]
                last = first + 1
                while last + 1 < len(samples) and angle - samples[last + 1][0] <= arc["step_rad"]:
                    last += 1
                scene = scene_at_angle(angle - start)
                self._validate_static(planner, self._joints([path[first : last + 1]], names), scene)
                first = last
        finally:
            self._update_world(planner, request["scene"]["world"])
        return path, progress

    @staticmethod
    def _retime_hinge_arc(arc, robot, path, progress, verification):
        # Preserve all checked positions. Time the path by its arc progress,
        # with easing only at the start and end and a conservative joint speed cap.
        duration = abs(arc["angle_rad"]) * pi / (2 * arc["speed_rad_s"])
        times = [0.0]
        previous_nominal = 0.0
        for prior, point, fraction in zip(path, path[1:], progress[1:]):
            nominal = duration * acos(1 - 2 * min(1.0, fraction)) / pi
            velocity_limit = max(abs(a - b) for a, b in zip(prior, point)) / 0.65
            times.append(times[-1] + max(nominal - previous_nominal, velocity_limit, 1e-5))
            previous_nominal = nominal
        return {
            "success": True,
            "collision_verification": verification,
            "trajectory": {
                "robot_id": robot["robot_id"],
                "joint_names": robot["joint_names"],
                "times_s": times,
                "positions_rad": path,
            },
        }

    def _plan(self, request):
        if self.config.get("_shared_render_gpu", False):
            import time as _time

            yield_fn = getattr(self, "_yield_shared_gpu", None)
            if (
                yield_fn is not None
                and _time.monotonic() - getattr(self, "_last_yield_s", 0.0) > 0.025
            ):
                yield_fn(force=True)
        if getattr(self, "diagnostic_trace", None):
            self._diagnostic_command_id = request.get("command_id")
        robot_id = request["goal"]["robot_id"]
        robot = self.robots[robot_id]
        description = request["scene"]
        arrival_position = request["goal"].get("arrival_position_tolerance_m")
        arrival_orientation = request["goal"].get("arrival_orientation_tolerance_rad")
        if arrival_position is not None or arrival_orientation is not None:
            arrival_goal = Pose(**request["goal"]["pose"]).relative_to(Pose(**robot["base_pose"]))
            description = {
                **description,
                "arrival_pose": {
                    "target_position": arrival_goal.position_m,
                    "target_quaternion": arrival_goal.orientation_wxyz,
                    "position_tolerance": arrival_position,
                    "orientation_tolerance": arrival_orientation,
                    "tool_frame": robot["tool_frame"],
                },
            }
        local_limit = request["goal"].get("local_joint_motion_limit_rad")
        if local_limit is not None:
            local_goal = Pose(**request["goal"]["pose"]).relative_to(Pose(**robot["base_pose"]))
            description = {
                **description,
                "local_motion": {
                    "current": request["current_positions_rad"],
                    "target_position": local_goal.position_m,
                    "target_quaternion": local_goal.orientation_wxyz,
                    "arrival_position_tolerance": (
                        request["goal"].get("arrival_position_tolerance_m")
                        or self.config.get("pose_position_tolerance_m", 0.005)
                    ),
                    "arrival_orientation_tolerance": (
                        request["goal"].get("arrival_orientation_tolerance_rad")
                        or self.config.get("pose_orientation_tolerance_rad", 0.05)
                    ),
                    "tool_frame": robot["tool_frame"],
                    "joint_limit": local_limit,
                    "path_tolerance": request["goal"]["local_cartesian_path_tolerance_m"],
                },
            }
        local_guarded_pose = self._uses_local_guarded_pose(request)
        if local_guarded_pose:
            description = {
                **description,
                "joint_path": {
                    "joint_names": robot["joint_names"],
                    "current_positions_rad": request["current_positions_rad"],
                    "limit_rad": self.config.get("guarded_pose_max_joint_delta_rad", 1.0),
                },
            }
        orientation_guard = request["goal"].get("orientation_path_tolerance_rad")
        if orientation_guard is not None:
            guard = {"tool_frame": robot["tool_frame"], "tolerance_rad": orientation_guard}
            if request["goal"].get("linear_axis") == "z":
                guard["vertical_target_z_m"] = (
                    Pose(**request["goal"]["pose"])
                    .relative_to(Pose(**robot["base_pose"]))
                    .position_m[2]
                )
            description = {**description, "orientation_path": guard}
        if "world" not in description:
            description = {"world": description, "obstacle_entities": {}}
        if request["goal"].get("fixed_point_path") is not None:
            from ruabench.core.types import fixed_point_path_spec

            description = {
                **description,
                "fixed_point_path": {
                    "specification": fixed_point_path_spec(request["goal"]["fixed_point_path"]),
                    "tool_frame": robot["tool_frame"],
                    "base_pose": robot["base_pose"],
                    "trajectory_interval_s": self.config["interpolation_dt_s"]
                    * self.config.get("trajectory_time_scale", 1.0)
                    * request["goal"].get("time_scale", 1.0),
                },
            }
        attachment = description.get("attachment")
        self._other_robots(description, robot)
        self._reserve_collision_world(description["world"])
        if (
            self.config.get("fixed_point_tcp_cost_scale", 0) > 0
            and request["goal"].get("fixed_point_path") is not None
        ):
            planner = self._planner_for(
                robot_id, self._attachment_capacity(attachment), fixed_tcp=True
            )
        else:
            planner = self._planner_for(robot_id, self._attachment_capacity(attachment))
        if isinstance(request.get("scene"), dict) and request["scene"].get("_env_command_id") == 1:
            planner.reset_seed()
        planner.attachment_manager.detach()
        self._update_locked_joints(robot_id, description)
        current = self._joints([request["current_positions_rad"]], robot["joint_names"]).reorder(
            planner.kinematics.joint_names
        )
        if attachment:
            spheres = self._tensor(attachment["spheres"])
            # cuRobo squeezes away a singleton sphere axis during its pose transform.
            # Duplicating the sphere preserves the covered geometry and its radius.
            if spheres.shape[0] == 1:
                spheres = spheres.repeat(2, 1)
            planner.attachment_manager.update(
                spheres,
                current,
                world_objects_pose_offset=self._pose(attachment["pose"]),
            )
        params = planner.attachment_manager.kinematics_params
        original = params.link_spheres.clone()
        self._nearby_full_spheres = original.clone()
        try:
            reason = "collision or motion constraints rejected the plan"
            attempts = []
            optimization_description = description
            if description.get("timing") and description.get("dynamic_meshes"):
                from ruabench.env.planner.geometry import forecast_world

                horizon = description["timing"]["arrival_time_s"] - description["sim_time_s"]
                optimization_description = {
                    **description,
                    "world": forecast_world(description, max(0, horizon)),
                }
            scenes = self._contact_scenes(optimization_description)
            cost_modes = (
                (True, False)
                if (
                    orientation_guard is not None
                    and request["goal"].get("linear_axis") is None
                    and not local_guarded_pose
                )
                else (True,)
            )
            candidates = (
                (mask, excluded, world, orientation_cost)
                for mask, excluded, world in scenes
                for orientation_cost in cost_modes
            )
            for mask, excluded, optimization_world, orientation_cost in candidates:
                if attempts and self.config.get("_shared_render_gpu", False):
                    import time as _time

                    self.torch.cuda.synchronize(self.device.device)
                    _time.sleep(0.045)
                solve_request = request
                if not orientation_cost:
                    solve_request = {
                        **request,
                        "goal": {**request["goal"], "orientation_path_tolerance_rad": None},
                    }
                attempt = {
                    "contact_links": sorted(mask),
                    "contact_entities": sorted(excluded),
                }
                if orientation_guard is not None:
                    attempt["orientation_search_cost"] = orientation_cost
                attempts.append(attempt)
                params.link_spheres.copy_(original)
                self._update_world(planner, optimization_world)
                self._nearby_optimization_world = optimization_world
                planner.disable_link_collision(
                    ["attached_object" if link == "held_object" else link for link in mask]
                )
                trace = getattr(self, "diagnostic_trace", None)
                if trace:
                    solve_started = monotonic_ns()
                    trace.event(
                        "solve_started",
                        command_id=request["command_id"],
                        attempt=len(attempts),
                        contact_links=sorted(mask),
                        contact_entities=sorted(excluded),
                        permissions=description.get("permissions", []),
                        linear_axis=request["goal"].get("linear_axis"),
                    )
                try:
                    from ruabench.env.planner.curobo.trace import sdk_timings

                    self._local_guard_failure_reason = None
                    with sdk_timings(trace, planner, request.get("command_id"), len(attempts)):
                        result = self._solve(planner, robot, solve_request, current)
                finally:
                    if trace:
                        trace.event(
                            "solve_finished",
                            command_id=request["command_id"],
                            attempt=len(attempts),
                            solve_wall_s=(monotonic_ns() - solve_started) / 1e9,
                        )
                params.link_spheres.copy_(original)
                if local_limit is not None:
                    attempt["local_motion_search"] = self._local_search_audit
                if result is None or not bool(result.success.any().item()):
                    if result is not None:
                        status = getattr(result, "status", None)
                        status_name = getattr(status, "name", None)
                        if status is not None and not status_name:
                            status_name = str(status)
                        detail = (
                            f"status={status_name}"
                            if status_name
                            else "trajectory optimizer rejected the goal or path"
                        )
                    elif local_limit is not None:
                        detail = "No successful IK solution within the local joint branch"
                    elif local_guarded_pose and self._local_guard_failure_reason:
                        detail = self._local_guard_failure_reason
                    else:
                        detail = "IK search returned no feasible solution"
                    attempt["error"] = detail
                    if local_guarded_pose:
                        reason = detail
                    else:
                        reason = f"collision or motion constraints rejected the plan ({detail})"
                    if trace:
                        trace.event(
                            "solve_rejected",
                            command_id=request["command_id"],
                            attempt=len(attempts),
                            reason=attempt["error"],
                        )
                    continue
                trajectory = result.get_interpolated_plan().reorder(robot["joint_names"])
                positions = trajectory.position
                if (
                    positions.shape[-1] != len(robot["joint_names"])
                    or prod(positions.shape[:-2]) != 1
                ):
                    raise ValueError(
                        "planner returned multiple trajectories or unknown joint shape"
                    )
                points = None
                if trace:
                    points = positions.reshape(-1, len(robot["joint_names"])).cpu().tolist()
                    trace.packet(
                        f"candidate-{len(attempts)}",
                        json.dumps(
                            {
                                "command_id": request["command_id"],
                                "identity": request.get("identity"),
                                "scope": "solver candidate before restored collision validation; NOT accepted execution",
                                "trajectory": {
                                    "robot_id": robot_id,
                                    "joint_names": robot["joint_names"],
                                    "times_s": [
                                        i * self.config["interpolation_dt_s"]
                                        for i in range(positions.shape[-2])
                                    ],
                                    "positions_rad": points,
                                },
                            },
                            allow_nan=False,
                        )
                        + "\n",
                    )
                timing = {}
                speed = request["goal"].get("linear_speed_m_s")
                if speed is not None:
                    joints = self._joints(
                        trajectory.position.reshape(1, -1, len(trajectory.joint_names)),
                        trajectory.joint_names,
                    )
                    poses = planner.compute_kinematics(joints).tool_poses.get_link_pose(
                        robot["tool_frame"]
                    )
                    tool_points = poses.position.reshape(-1, 3).cpu().tolist()
                    timing = linear_speed_timing(
                        tool_points, self.config["interpolation_dt_s"], speed
                    )
                    timing["first_tool_position_m"] = Pose(**robot["base_pose"]).apply(
                        tool_points[0]
                    )
                validation_description = description
                if timing and description.get("fixed_point_path") is not None:
                    # Match the executor's final slowdown before choosing FK
                    # samples, so the fixed-point guard checks every <=5ms of
                    # executed time even when a linear-speed cap dominates.
                    guard = description["fixed_point_path"]
                    validation_description = {
                        **description,
                        "fixed_point_path": {
                            **guard,
                            "trajectory_interval_s": max(
                                guard["trajectory_interval_s"],
                                self.config["interpolation_dt_s"] * timing["minimum_time_scale"],
                            ),
                        },
                    }
                try:
                    verification = self._validate(planner, trajectory, validation_description)
                except ValueError as error:
                    reason = str(error)
                    attempt["error"] = reason
                    if trace:
                        trace.event(
                            "collision_rejected",
                            command_id=request["command_id"],
                            attempt=len(attempts),
                            reason=reason,
                            held_entity=(description.get("attachment") or {}).get("entity_id"),
                        )
                    continue
                attempt["verified"] = True
                if points is None:
                    points = positions.reshape(-1, len(robot["joint_names"])).cpu().tolist()
                return {
                    "success": True,
                    "optimization_contact_links": sorted(mask),
                    "optimization_contact_entities": sorted(excluded),
                    "attempts": attempts,
                    "collision_verification": verification,
                    **({"linear_timing": timing} if timing else {}),
                    "trajectory": {
                        "robot_id": robot_id,
                        "joint_names": robot["joint_names"],
                        "times_s": [
                            i * self.config["interpolation_dt_s"] for i in range(len(points))
                        ],
                        "positions_rad": points,
                    },
                }
            return {"success": False, "error": reason, "attempts": attempts}
        finally:
            params.link_spheres.copy_(original)
            self._update_world(planner, description["world"])

    def close(self):
        if getattr(self, "_render_slot", None) is not None:
            self._render_slot.close()
            del self._render_slot
        planners, self.planners = self.planners, {}
        cached, self.planner_cache = self.planner_cache, {}
        errors = []
        unique = {id(planner): planner for planner in (*planners.values(), *cached.values())}
        for planner in unique.values():
            try:
                planner.destroy()
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup("cuRobo cleanup failed", errors)
