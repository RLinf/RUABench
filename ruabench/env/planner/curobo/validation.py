"""Trajectory collision, rotation, and fixed-point validation for cuRobo."""

from math import ceil, isfinite

from ruabench.core.types import Pose
from ruabench.env.planner.curobo.geometry import carried_robot_clearance


class CuroboValidationMixin:
    def _validate_fixed_point(self, planner, trajectory, description):
        guard = description.get("fixed_point_path")
        if guard is None:
            return {}
        from ruabench.env.planner.geometry import densify_joint_path, validate_fixed_point_path

        points, checked_dt = densify_joint_path(
            trajectory.position.reshape(-1, len(trajectory.joint_names)).cpu().tolist(),
            guard["trajectory_interval_s"],
        )
        joints = self._joints([points], trajectory.joint_names)
        poses = planner.compute_kinematics(joints).tool_poses.get_link_pose(guard["tool_frame"])
        return {
            **validate_fixed_point_path(
                poses.position.reshape(-1, 3).cpu().tolist(),
                poses.quaternion.reshape(-1, 4).cpu().tolist(),
                guard["specification"],
                Pose(**guard["base_pose"]),
            ),
            "fixed_point_path_sample_interval_s": checked_dt,
        }

    @staticmethod
    def _collision_permissions(description):
        permissions = {}
        for permission in description.get("permissions", ()):
            permissions.setdefault(permission["entity_id"], set()).update(permission["robot_links"])
        return permissions

    @staticmethod
    def _mask_permitted_spheres(query, params, links):
        for link in links:
            native = "attached_object" if link == "held_object" else link
            query[..., params.get_sphere_index_from_link_name(native), 3] = -100.0

    def _swept_collision_distances(self, planner, query, dt):
        buffer = self.CollisionBuffer.from_shape(query.shape, self.device)
        return planner.scene_collision_checker.get_swept_sphere_distance_raw(
            query.contiguous(),
            buffer,
            self._tensor([1]),
            self._tensor([0]),
            self._tensor([dt]),
            enable_speed_metric=False,
            return_loss=False,
        )

    def _validate_static(self, planner, trajectory, description):
        fixed_point_proof = self._validate_fixed_point(planner, trajectory, description)
        params = planner.attachment_manager.kinematics_params
        permissions = self._collision_permissions(description)
        groups = {}
        for kind, obstacles in description["world"].items():
            for name, obstacle in obstacles.items():
                links = frozenset(permissions.get(description["obstacle_entities"].get(name), ()))
                groups.setdefault(links, {}).setdefault(kind, {})[name] = obstacle
        joints = self.JointState.from_position(
            trajectory.position.reshape(1, -1, len(trajectory.joint_names)),
            joint_names=trajectory.joint_names,
        ).reorder(planner.kinematics.joint_names)
        kinematics = planner.compute_kinematics(joints)
        spheres = kinematics.get_link_spheres()
        orientation_proof = {}
        if description.get("arrival_pose"):
            from ruabench.env.planner.curobo.local_motion import validate_arrival_endpoint

            arrival = description["arrival_pose"]
            poses = kinematics.tool_poses.get_link_pose(arrival["tool_frame"])
            orientation_proof.update(
                validate_arrival_endpoint(
                    poses.position.reshape(-1, 3)[-1].cpu().tolist(),
                    poses.quaternion.reshape(-1, 4)[-1].cpu().tolist(),
                    target_position=arrival["target_position"],
                    target_quaternion=arrival["target_quaternion"],
                    position_tolerance=arrival["position_tolerance"],
                    orientation_tolerance=arrival["orientation_tolerance"],
                )
            )
        if description.get("local_motion"):
            from ruabench.env.planner.curobo.local_motion import validate_local_path

            limits = description["local_motion"]
            start = self._joints([limits["current"]], trajectory.joint_names).reorder(
                planner.kinematics.joint_names
            )
            initial = planner.compute_kinematics(start).tool_poses.get_link_pose(
                limits["tool_frame"]
            )
            poses = kinematics.tool_poses.get_link_pose(limits["tool_frame"])
            orientation_proof.update(
                validate_local_path(
                    trajectory.position.reshape(-1, len(trajectory.joint_names)).cpu().tolist(),
                    poses.position.reshape(-1, 3).cpu().tolist(),
                    poses.quaternion.reshape(-1, 4).cpu().tolist(),
                    current=limits["current"],
                    start_position=initial.position.reshape(-1, 3)[0].cpu().tolist(),
                    start_quaternion=initial.quaternion.reshape(-1, 4)[0].cpu().tolist(),
                    target_position=limits["target_position"],
                    joint_limit=limits["joint_limit"],
                    path_tolerance=limits["path_tolerance"],
                    target_quaternion=limits["target_quaternion"],
                    endpoint_position_tolerance=limits["arrival_position_tolerance"],
                    endpoint_orientation_tolerance=limits["arrival_orientation_tolerance"],
                )
            )
        if description.get("joint_path"):
            guard = description["joint_path"]
            current = dict(zip(guard["joint_names"], guard["current_positions_rad"], strict=True))
            start = [current[name] for name in trajectory.joint_names]
            points = trajectory.position.reshape(-1, len(start)).cpu().tolist()
            if not points or any(not isfinite(v) for point in points for v in point):
                raise ValueError("guarded pose trajectory contains no finite joint path")
            excursions = [
                max(abs(point[j] - value) for point in points) for j, value in enumerate(start)
            ]
            maximum = max(excursions)
            if maximum > guard["limit_rad"] + 1e-6:
                raise ValueError(
                    f"guarded pose trajectory violates joint path limit: {maximum:.6f} > {guard['limit_rad']:.6f} rad"
                )
            orientation_proof.update(
                maximum_joint_excursion_rad=maximum,
                joint_path_limit_rad=guard["limit_rad"],
                joint_path_excursion_by_name_rad=dict(
                    zip(trajectory.joint_names, excursions, strict=True)
                ),
            )
        if description.get("orientation_path"):
            from ruabench.env.planner.geometry import validate_rotation_path

            guard = description["orientation_path"]
            poses = kinematics.tool_poses.get_link_pose(guard["tool_frame"])
            orientation_proof.update(
                validate_rotation_path(
                    poses.quaternion.reshape(-1, 4).cpu().tolist(), guard["tolerance_rad"]
                )
            )
            if guard.get("vertical_target_z_m") is not None:
                heights = poses.position.reshape(-1, 3)[:, 2].cpu().tolist()
                if (
                    guard["vertical_target_z_m"] > heights[0] + 0.01
                    and min(heights) < heights[0] - 0.003
                ):
                    raise ValueError("recovery lift trajectory descends below its starting height")
        cargo_clearance = None
        attachment = description.get("attachment") or {}
        if attachment.get("strict_carried_robot_contact"):
            ranges = attachment.get("carried_sphere_ranges")
            if not ranges:
                raise ValueError("strict cargo collision check requires sphere ownership")
            indices = params.get_sphere_index_from_link_name("attached_object")
            cargo_clearance = carried_robot_clearance(
                spheres.detach().cpu().numpy(),
                indices.detach().cpu().numpy(),
                ranges,
            )
            if cargo_clearance["clearance_m"] < -1e-6:
                raise ValueError(f"carried cargo collides with robot: {cargo_clearance}")
        constraints = planner.trajopt_solver.auxiliary_rollout.constraint_manager
        if not constraints.has_cost("self_collision"):
            raise ValueError("planner has no self-collision verification")
        self_collision = constraints.get_cost("self_collision")
        self_collision.setup_batch_tensors(spheres.shape[0], spheres.shape[1])
        if float(self_collision.forward(spheres).max().item()) > 0:
            raise ValueError("trajectory violates restored robot self-collision constraints")
        maximum = 0.0
        for links, world in groups.items():
            self._update_world(planner, world)
            query = spheres.clone()
            self._mask_permitted_spheres(query, params, links)
            distances = self._swept_collision_distances(
                planner, query, self.config["interpolation_dt_s"]
            )
            penetration = float(distances.max().item())
            maximum = max(maximum, penetration)
            if penetration > 1e-6:
                index = int(distances.argmax().item())
                step, sphere = divmod(index, query.shape[2])
                start = max(0, step - 1)
                sample = query[:, start : step + 1, sphere : sphere + 1].contiguous()
                collisions = []
                for kind, obstacles in world.items():
                    for name, obstacle in obstacles.items():
                        self._update_world(planner, {kind: {name: obstacle}})
                        values = self._swept_collision_distances(
                            planner, sample, self.config["interpolation_dt_s"]
                        )
                        if float(values.max().item()) > 1e-6:
                            collisions.append(description["obstacle_entities"].get(name, name))
                sphere_data = [round(value, 6) for value in query[0, step, sphere].cpu().tolist()]
                trace = getattr(self, "diagnostic_trace", None)
                if trace:
                    trace.event(
                        "planning_collision_pair",
                        command_id=getattr(self, "_diagnostic_command_id", None),
                        robot_sphere_index=sphere,
                        trajectory_step=step,
                        opposing_entities=sorted(set(collisions)),
                        penetration_m=penetration,
                        center_base_m=sphere_data[:3],
                        radius_m=sphere_data[3],
                    )
                raise ValueError(
                    f"trajectory violates unpermitted collision ({penetration:.6f} m); "
                    f"entities={sorted(set(collisions))}, sphere={sphere}, step={step}, "
                    f"center_base_m={sphere_data[:3]}, radius_m={sphere_data[3]}"
                )
        return {
            "unpermitted_penetration_m": maximum,
            **orientation_proof,
            **fixed_point_proof,
            "obstacle_count": sum(len(obstacles) for obstacles in description["world"].values()),
            "held_entity_id": (description.get("attachment") or {}).get("entity_id"),
            "other_robot_ids": list(description.get("other_robots", {})),
            "peer_reservations": description.get("peer_reservations", {}),
            "carried_robot_collision_check": cargo_clearance,
        }

    def _validate(self, planner, trajectory, description):
        timing, moving = description.get("timing"), description.get("dynamic_meshes")
        if not timing or not moving:
            return self._validate_static(planner, trajectory, description)
        from ruabench.env.planner.geometry import forecast_pose

        scale = timing["trajectory_time_scale"]
        dt = self.config["interpolation_dt_s"] * scale
        duration = (trajectory.position.shape[-2] - 1) * dt
        horizon = timing["arrival_time_s"] - description["sim_time_s"]
        if not 0 <= horizon <= 8 or duration > horizon + 0.05:
            raise ValueError("timed interception trajectory cannot meet arrival deadline")
        wait = max(0, horizon - duration)
        hold_until = timing.get("hold_until_time_s", timing["arrival_time_s"])
        if not timing["arrival_time_s"] <= hold_until <= description["sim_time_s"] + 8:
            raise ValueError("invalid capture holding interval")
        checked_duration = max(wait + duration, hold_until - description["sim_time_s"])
        static = {
            **description,
            "world": {
                kind: {name: value for name, value in values.items() if name not in moving}
                for kind, values in description["world"].items()
            },
        }
        verified = self._validate_static(planner, trajectory, static)
        times = [min(i * dt, checked_duration) for i in range(ceil(checked_duration / dt) + 1)]
        indices = self._tensor(
            [max(0, min(trajectory.position.shape[-2] - 1, (t - wait) / dt)) for t in times]
        )
        low = indices.floor().long()
        high = (low + 1).clamp(max=trajectory.position.shape[-2] - 1)
        points = trajectory.position.reshape(-1, len(trajectory.joint_names))
        samples = points[low] + (points[high] - points[low]) * (indices - low).unsqueeze(-1)
        joints = self.JointState.from_position(
            samples.unsqueeze(0), joint_names=trajectory.joint_names
        )
        spheres = planner.compute_kinematics(joints).get_link_spheres()
        params = planner.attachment_manager.kinematics_params
        permissions = self._collision_permissions(description)
        maximum = verified["unpermitted_penetration_m"]
        for name, motion in moving.items():
            poses = [forecast_pose(motion, t) for t in times]
            translations = self._tensor([p.position_m for p in poses])[None, :, None, :]
            rotations = self._tensor([p.orientation_wxyz for p in poses])[None, :, None, :]
            query = spheres.clone()
            v = query[..., :3] - translations
            qv = -rotations[..., 1:].expand_as(v)
            cross = 2 * self.torch.linalg.cross(qv, v, dim=-1)
            query[..., :3] = (
                v + rotations[..., :1] * cross + self.torch.linalg.cross(qv, cross, dim=-1)
            )
            entity = description["obstacle_entities"][name]
            self._mask_permitted_spheres(query, params, permissions.get(entity, ()))
            obstacle = {**description["world"]["mesh"][name], "pose": [0, 0, 0, 1, 0, 0, 0]}
            self._update_world(planner, {"mesh": {name: obstacle}})
            distances = self._swept_collision_distances(planner, query, dt)
            penetration = float(distances.max().item())
            maximum = max(maximum, penetration)
            if penetration > 1e-6:
                step, sphere = divmod(int(distances.argmax().item()), query.shape[2])
                raise ValueError(
                    f"timed trajectory collides with {entity}; "
                    f"penetration_m={penetration:.6f}, time_s={times[step]:.3f}, sphere={sphere}"
                )
        return {
            **verified,
            "unpermitted_penetration_m": maximum,
            "obstacle_count": sum(len(v) for v in description["world"].values()),
            "timed_obstacle_count": len(moving),
            "forecast_horizon_s": horizon,
            "trajectory_duration_s": duration,
            "scheduled_wait_s": wait,
            "capture_hold_s": checked_duration - wait - duration,
        }
