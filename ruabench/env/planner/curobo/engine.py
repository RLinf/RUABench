"""cuRobo planner workspace initialization, caching, and world updates."""

from pathlib import Path

import numpy as np

from ruabench.core.types import Pose
from ruabench.env.planner.curobo.model import (
    FIXED_POINT_TOOL_FRAME,
    apply_collision_padding,
    gpu_burst,
    load_robot_model,
    lock_transform_model,
    planner_model_config,
    validated_locked_joints,
    with_fixed_point_tool,
)


def _batch_interpolated_checks(solver):
    """Keep the full trajectory but reuse one CUDA graph for its pointwise constraints."""
    import torch
    from curobo._src.rollout.metrics import RolloutMetrics
    from curobo._src.state.state_joint_trajectory_ops import trim_joint_state_trajectory

    rollout = solver.additional_metrics_rollouts["interpolated_rollout"]
    config = rollout.config
    # A swept collision check would need neighbours across the batch boundary.
    width = 200
    if (
        config.constraint_cfg.scene_collision_cfg.use_sweep
        or config.hybrid_cost_constraint_cfg is not None
        or solver.config.interpolation_buffer_size % width
    ):
        return

    def evaluate(js_optimized):
        trajectory, last, _ = solver.get_interpolated_trajectory(js_optimized)
        model = rollout.transition_model
        parts = []
        for start in range(0, trajectory.shape[1], width):
            chunk = trim_joint_state_trajectory(trajectory, start, start + width)
            state = model.compute_augmented_state(chunk)
            metrics = rollout.compute_metrics_from_state(state)
            # Graph replay overwrites its outputs. Save only the constraints
            # used by TrajOptSolverResult to rank the interpolated candidates.
            parts.append(metrics.costs_and_constraints.constraints.clone())
        checks = metrics.costs_and_constraints.clone()
        checks.constraints.values = [
            torch.cat(values, dim=1)
            for values in zip(*(part.values for part in parts), strict=True)
        ]
        shape = (solver.solve_state.batch_size, solver.solve_state.num_seeds)
        full = trajectory.view(*shape, trajectory.shape[1], solver.action_dim)
        return (
            RolloutMetrics(costs_and_constraints=checks),
            model.get_full_dof_from_solution(full),
            last.view(*shape),
        )

    solver._interpolate_and_compute_metrics = evaluate


class CuroboEngine:
    _render_slot = None

    def __init__(self, config, robots, *, initial_scene=None, parallel=False):
        import os
        from copy import deepcopy

        import torch

        selected_device = torch.device(config["device"])
        torch.cuda.set_device(selected_device)
        import curobo.runtime as runtime
        import warp as wp

        wp.set_device(str(selected_device))
        import curobo
        from curobo._src.geom.collision.buffer_collision import CollisionBuffer
        from curobo._src.geom.types import SceneCfg
        from curobo._src.util.config_io import join_path, resolve_config
        from curobo.content import get_robot_configs_path
        from curobo.kinematics import KinematicsCfg
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import DeviceCfg, GoalToolPose, JointState, ToolPoseCriteria
        from curobo.types import Pose as CuroboPose

        self.config, self.robots = config, {robot["robot_id"]: robot for robot in robots}
        self.parallel = parallel
        self.full_payload_collision_cache = (
            config.get("full_payload_collision_cache", False)
            or os.environ.get("RUABENCH_BOWL_FULL_PAYLOAD_CACHE") == "1"
        )
        solver_runtime = None
        if parallel:
            from curobo._src import runtime as solver_runtime

            # Shared planners change goal shapes after warmup; CUDA 12 supports recapture.
            cuda_major = int((torch.version.cuda or "0").split(".")[0])
            if cuda_major >= 12:
                runtime.cuda_graph_reset = solver_runtime.cuda_graph_reset = True
        self.compact_mesh_cache = parallel and config.get("_compact_mesh_cache", False)
        self.collision_cache = {"cuboid": 256, "mesh": 256}
        if parallel and initial_scene is None:
            raise ValueError("shared planners require the complete initial collision scene")
        if initial_scene is not None:
            normalized = SceneCfg.create(initial_scene["world"]).get_collision_check_world()
            mesh_count = len(normalized.mesh or [])
            peer_count = (
                max(0, len(robots) - 1) if config.get("_peer_collision_reserve", True) else 0
            )
            # Peer robot spheres enter world["sphere"] -> mesh BVH; count actual positive spheres
            # per peer model so dual-Panda (~61 spheres) allocates 128 mesh slots instead of 512.
            mesh_robot_reserve = 0
            if peer_count > 0:
                for peer_robot in robots[1:]:
                    try:
                        peer_cfg = planner_model_config(peer_robot["planner_model"])
                        if isinstance(peer_cfg, str):
                            peer_cfg = resolve_config(join_path(get_robot_configs_path(), peer_cfg))
                        kin = peer_cfg["robot_cfg"]["kinematics"]
                        raw_cs = kin.get("collision_spheres", {})
                        if isinstance(raw_cs, str):
                            raw_cs = resolve_config(join_path(get_robot_configs_path(), raw_cs))[
                                "collision_spheres"
                            ]
                        allowed = set(kin.get("collision_link_names", raw_cs.keys()))
                        pos_spheres = sum(
                            1
                            for lnk, rows in raw_cs.items()
                            if lnk in allowed and rows
                            for s in rows
                            if s.get("radius", 0) > 0
                        )
                        mesh_robot_reserve += (pos_spheres + 8) if pos_spheres > 0 else 256
                    except Exception:
                        mesh_robot_reserve += 256
            # Swept peer arm + carried cargo boxes enter world["cuboid"]; retain >=256 per peer.
            cuboid_robot_reserve = max(256 * peer_count, mesh_robot_reserve)
            payload_reserve = 0
            if self.full_payload_collision_cache:
                payload_reserve = peer_count * config["attachment_spheres"]
            mesh_count += mesh_robot_reserve
            cuboid_count = len(normalized.cuboid or []) + cuboid_robot_reserve
            self.collision_cache = {
                "cuboid": max(
                    32, 1 << (cuboid_count + 4).bit_length(), cuboid_count + payload_reserve
                ),
                "mesh": (
                    mesh_count + (8 if len(robots) > 1 else 1)
                    if self.compact_mesh_cache
                    else max(32, 1 << (mesh_count + 6).bit_length())
                ),
            }
            if config.get("_fixed_cuboids") and not mesh_count and not peer_count:
                # Interactive Sharpa loads only the table and optional worktop.
                # Do not run empty mesh queries for every sphere on every seed.
                self.collision_cache = {"cuboid": max(2, cuboid_count), "mesh": 0}
        self.collision_cache["cuboid"] = max(
            self.collision_cache["cuboid"], config.get("collision_cache_min_cuboids", 0)
        )
        self.torch, self.SceneCfg, self.CollisionBuffer = torch, SceneCfg, CollisionBuffer
        self.JointState, self.CuroboPose, self.GoalToolPose = JointState, CuroboPose, GoalToolPose
        self.ToolPoseCriteria = ToolPoseCriteria
        self.device = DeviceCfg(device=torch.device(config["device"]))
        cache = Path(config["cache_dir"])
        runtime.cache_dir, wp.config.kernel_cache_dir = str(cache / "curobo"), str(cache / "warp")
        self.planners, self.models, self.locked_positions, self.planner_cache = {}, {}, {}, {}
        self.fixed_tcp_offsets = {}
        self.active_fixed_tcp = {}
        self.planner_family_diagnostics = []
        self.MotionPlanner, self.MotionPlannerCfg = MotionPlanner, MotionPlannerCfg
        self.KinematicsCfg = KinematicsCfg
        try:
            for name, robot in self.robots.items():
                model = load_robot_model(robot["planner_model"])
                extra = model["robot_cfg"]["kinematics"].setdefault("extra_collision_spheres", {})
                extra["attached_object"] = config.get("attachment_spheres", 16)
                self.models[name] = deepcopy(model)
                from curobo.content import get_task_configs_path

                transition = resolve_config(
                    join_path(get_task_configs_path(), "trajopt/transition_bspline_trajopt.yml")
                )
                # Short task primitives should not inherit the SDK's 150 ms knot
                # spacing. SDK velocity/acceleration constraints still apply.
                transition["transition_model_cfg"]["dt_traj_params"]["base_dt"] = 0.075
                optimizer = resolve_config(
                    join_path(get_task_configs_path(), "trajopt/lbfgs_bspline_trajopt.yml")
                )
                optimizer["optimizer"]["num_iters"] = config.get("trajectory_iterations", 100)
                ik_optimizer = resolve_config(join_path(get_task_configs_path(), "ik/lbfgs_ik.yml"))
                if config.get("_shared_render_gpu", False):
                    multi_cam = int(config.get("_render_view_count", 0) or 0) >= 3
                    traj_inner = 4 if multi_cam else 5
                    ik_inner = 3 if multi_cam else 4
                    if multi_cam and config.get("_sharpa_render_dir"):
                        # A non-divisor rounds up the SDK's iteration budget.
                        traj_inner = 2 if optimizer["optimizer"]["num_iters"] % 2 == 0 else 5
                        ik_inner = 4
                    optimizer["optimizer"]["inner_iters"] = min(
                        traj_inner, optimizer["optimizer"]["num_iters"]
                    )
                    ik_optimizer["optimizer"]["inner_iters"] = min(
                        ik_inner, ik_optimizer["optimizer"].get("num_iters", 100)
                    )
                self.transition, self.optimizer = transition, optimizer
                self.ik_optimizer = ik_optimizer
                # Every reachable bucket must be warm before task time starts.
                # Warming only the minimum and limit left 512-sphere covers
                # compiling inside their first physical lift request.
                for capacity in reversed(self._attachment_capacities()):
                    self._planner_for(name, capacity)
                    if config.get("fixed_point_tcp_cost_scale", 0) > 0:
                        self._planner_for(name, capacity, fixed_tcp=True)
                # Scene warmup and ordinary moves retain the original single-tool family.
                self._planner_for(name, min(self._attachment_capacities()))
        except BaseException:
            self.close()
            raise
        properties = torch.cuda.get_device_properties(selected_device)
        self.metadata = {
            "device_index": torch.cuda.current_device(),
            "device_name": properties.name,
            "cuda_sm_count": getattr(properties, "multi_processor_count", None),
            "cuda_device_uuid": str(getattr(properties, "uuid", "")),
            "parallel_optimizations": parallel,
            "cuda_graph_reset": bool(solver_runtime.cuda_graph_reset)
            if solver_runtime is not None
            else False,
            "mps_active_thread_percentage": os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")
            if parallel
            else None,
            "mps_client_priority": os.environ.get("CUDA_MPS_CLIENT_PRIORITY") if parallel else None,
            "collision_cache_capacity": self.collision_cache,
            "unused_attachment_capacity": min(256, config.get("attachment_spheres", 16)),
            "backend": "curobo",
            "version": getattr(curobo, "__version__", "unknown"),
            "device": config["device"],
            "models": {name: robot["planner_model"] for name, robot in self.robots.items()},
            "planner_families": self.planner_family_diagnostics,
        }

    def prewarm_scene(self, scene, positions, robot):
        from dataclasses import asdict
        from itertools import count
        from time import monotonic

        started = monotonic()
        planner = self.planners[robot["robot_id"]]
        current = self._joints([positions], robot["joint_names"]).reorder(
            planner.kinematics.joint_names
        )
        native = planner.compute_kinematics(current).tool_poses.to_dict()[robot["tool_frame"]]
        local = Pose(
            tuple(native.position.reshape(-1, 3)[0].cpu().tolist()),
            tuple(native.quaternion.reshape(-1, 4)[0].cpu().tolist()),
        )
        target = Pose(**robot["base_pose"]).compose(local)
        # The initial cspace probe uses -1. Give every warmup a separate
        # diagnostic candidate file without consuming live command IDs.
        warmup_ids = count(-2, -1)
        value = self.plan(
            {
                "command_id": next(warmup_ids),
                "kind": "ee",
                "goal": {
                    "robot_id": robot["robot_id"],
                    "pose": asdict(target),
                    "tool_frame": robot["tool_frame"],
                },
                "current_positions_rad": positions,
                "scene": scene,
            }
        )
        # Prewarm linear-axis criteria, local joint-branch IK/cspace, and higher
        # attachment-sphere buckets against the actual collision world before task
        # time starts so no CUDA graph recapture stalls shared-GPU rendering.
        capacities = self._attachment_capacities()
        min_cap = min(capacities)
        attach_pose = [*local.position_m, *local.orientation_wxyz]
        attach_pt = [local.position_m[0], local.position_m[1], local.position_m[2] + 0.10, 0.001]
        for cap in capacities:
            warm_scene = {
                **scene,
                "attachment": {
                    "pose": attach_pose,
                    "spheres": [attach_pt] * cap,
                },
            }
            self.plan(
                {
                    "command_id": next(warmup_ids),
                    "kind": "ee",
                    "goal": {
                        "robot_id": robot["robot_id"],
                        "pose": asdict(target),
                        "tool_frame": robot["tool_frame"],
                    },
                    "current_positions_rad": positions,
                    "scene": warm_scene,
                }
            )
            self.plan(
                {
                    "command_id": next(warmup_ids),
                    "kind": "ee",
                    "goal": {
                        "robot_id": robot["robot_id"],
                        "pose": asdict(target),
                        "tool_frame": robot["tool_frame"],
                        "linear_axis": "z",
                    },
                    "current_positions_rad": positions,
                    "scene": warm_scene,
                }
            )
        self.plan(
            {
                "command_id": next(warmup_ids),
                "kind": "ee",
                "goal": {
                    "robot_id": robot["robot_id"],
                    "pose": asdict(target),
                    "tool_frame": robot["tool_frame"],
                    "local_joint_motion_limit_rad": 0.5,
                    "local_cartesian_path_tolerance_m": 0.05,
                },
                "current_positions_rad": positions,
                "scene": scene,
            }
        )
        planner = self._planner_for(robot["robot_id"], min_cap)
        if getattr(planner, "graph_planner", None) is not None:
            warm_goal = self.GoalToolPose.from_poses(
                {robot["tool_frame"]: self._pose([*local.position_m, *local.orientation_wxyz])},
                num_goalset=1,
            )
            planner._plan_pose_single(warm_goal, current, 1, 0)
        for cached_planner in self.planner_cache.values():
            cached_planner.attachment_manager.detach()
            cached_planner.reset_seed()
            if self.config.get("_shared_render_gpu", False):
                self._install_shared_gpu_pacing(cached_planner)
        self._pacing_ready = True
        self.torch.cuda.synchronize(self.device.device)
        planner.reset_seed()
        self.metadata["actual_world_pose_prewarm"] = {
            "success": value["success"],
            "elapsed_s": monotonic() - started,
            "collision_verification": value.get("collision_verification"),
            "error": value.get("error"),
        }

    def _attachment_capacity(self, attachment):
        required = max(2, len(attachment["spheres"])) if attachment else 0
        limit = self.config.get("attachment_spheres", 16)
        if required > limit:
            raise ValueError("attachment cover exceeds configured capacity")
        bucket = 1 << (required - 1).bit_length() if required else 1
        return min(limit, max(256, bucket))

    def _attachment_capacities(self):
        limit = self.config.get("attachment_spheres", 16)
        capacities = [min(256, limit)]
        while capacities[-1] < limit:
            capacities.append(min(limit, capacities[-1] * 2))
        return capacities

    def _bound_collision_queries(self, checker, *, max_elements=None):
        """Keep discrete SDK collision queries within Warp's signed index range."""
        from weakref import proxy

        torch = self.torch
        owner = proxy(checker)
        original = type(checker).get_sphere_distance
        limit = torch.iinfo(torch.int32).max if max_elements is None else max_elements

        def _slice_mask(mask, start=None, stop=None, s_start=None, s_end=None):
            if mask is None:
                return None
            if mask.ndim == 1:
                return mask if s_start is None else mask[s_start:s_end].contiguous()
            if mask.ndim == 2:
                # Upstream NVlabs/curobo (_query_metadata) enforces shape
                # [kinematics num_envs, num_spheres] indexed by env_query_idx (not batch),
                # so dim 0 must remain intact across batch*horizon chunks.
                return mask if s_start is None else mask[:, s_start:s_end].contiguous()
            if mask.ndim == 3:
                flat = mask.reshape(-1, 1, mask.shape[2])
                if start is not None:
                    flat = flat[start:stop]
                if s_start is not None:
                    flat = flat[:, :, s_start:s_end]
                return flat.contiguous()
            raise ValueError(f"unsupported sphere_collision_mask ndim={mask.ndim}")

        def distance(
            scene,
            query_sphere,
            collision_buffer,
            weight,
            activation_distance,
            env_query_idx=None,
            return_loss=False,
            **extra_kwargs,
        ):
            obstacles = max(1, max((data.max_n for data in scene.get_valid_data()), default=1))
            batches, horizon, spheres_per_pose, _ = query_sphere.shape
            if batches * horizon * spheres_per_pose * obstacles <= limit:
                return original(
                    owner,
                    scene,
                    query_sphere,
                    collision_buffer,
                    weight,
                    activation_distance,
                    env_query_idx,
                    return_loss,
                    **extra_kwargs,
                )

            sum_distance = bool(extra_kwargs.get("sum_distance", False))
            has_mask = "sphere_collision_mask" in extra_kwargs
            mask = extra_kwargs.get("sphere_collision_mask")
            base_kwargs = {k: v for k, v in extra_kwargs.items() if k != "sphere_collision_mask"}

            # The sphere queries are independent. Keep every sample and obstacle.
            if spheres_per_pose * obstacles <= limit:
                spheres = query_sphere.reshape(-1, 1, spheres_per_pose, 4)
                costs = (
                    collision_buffer.distance.view(-1)[: batches * horizon].view(-1, 1, 1)
                    if sum_distance
                    else collision_buffer.distance.reshape(-1, 1, spheres_per_pose)
                )
                gradients = collision_buffer.gradient.reshape(-1, 1, spheres_per_pose, 4)
                environments = (
                    env_query_idx.repeat_interleave(horizon) if env_query_idx is not None else None
                )
                batch_size = max(1, limit // (spheres_per_pose * obstacles))
                outputs = []
                for start in range(0, len(spheres), batch_size):
                    stop = start + batch_size
                    chunk = spheres[start:stop]
                    buffer = type(collision_buffer).from_shape(
                        chunk.shape, collision_buffer.device_cfg
                    )
                    envs = environments[start:stop] if environments is not None else None
                    call_kwargs = (
                        {**base_kwargs, "sphere_collision_mask": _slice_mask(mask, start, stop)}
                        if has_mask
                        else base_kwargs
                    )
                    value = original(
                        owner,
                        scene,
                        chunk,
                        buffer,
                        weight,
                        activation_distance,
                        envs,
                        return_loss,
                        **call_kwargs,
                    )
                    with torch.no_grad():
                        costs[start:stop].copy_(value)
                        gradients[start:stop].copy_(buffer.gradient)
                    outputs.append(value)
                out_width = 1 if sum_distance else spheres_per_pose
                return torch.cat(outputs).reshape(batches, horizon, out_width)

            if mask is None and not sum_distance:
                spheres = query_sphere.reshape(-1, 1, 1, 4)
                costs = collision_buffer.distance.reshape(-1, 1, 1)
                gradients = collision_buffer.gradient.reshape(-1, 1, 1, 4)
                environments = (
                    env_query_idx.repeat_interleave(horizon * spheres_per_pose)
                    if env_query_idx is not None
                    else None
                )
                batch_size = max(1, limit // obstacles)
                outputs = []
                for start in range(0, len(spheres), batch_size):
                    stop = start + batch_size
                    chunk = spheres[start:stop]
                    buffer = type(collision_buffer).from_shape(
                        chunk.shape, collision_buffer.device_cfg
                    )
                    envs = environments[start:stop] if environments is not None else None
                    value = original(
                        owner,
                        scene,
                        chunk,
                        buffer,
                        weight,
                        activation_distance,
                        envs,
                        return_loss,
                        **extra_kwargs,
                    )
                    with torch.no_grad():
                        costs[start:stop].copy_(value)
                        gradients[start:stop].copy_(buffer.gradient)
                    outputs.append(value)
                return torch.cat(outputs).reshape(batches, horizon, spheres_per_pose)

            flat_spheres = query_sphere.reshape(-1, 1, spheres_per_pose, 4)
            flat_grads = collision_buffer.gradient.reshape(-1, 1, spheres_per_pose, 4)
            flat_costs = (
                None if sum_distance else collision_buffer.distance.reshape(-1, 1, spheres_per_pose)
            )
            environments = (
                env_query_idx.repeat_interleave(horizon) if env_query_idx is not None else None
            )
            sphere_stride = max(1, min(spheres_per_pose, limit // (batches * horizon * obstacles)))
            sphere_outputs = []
            for s_start in range(0, spheres_per_pose, sphere_stride):
                s_end = min(spheres_per_pose, s_start + sphere_stride)
                width = s_end - s_start
                batch_size = max(1, limit // (width * obstacles))
                chunk_outputs = []
                for start in range(0, len(flat_spheres), batch_size):
                    stop = start + batch_size
                    chunk = flat_spheres[start:stop, :, s_start:s_end, :].contiguous()
                    buffer = type(collision_buffer).from_shape(
                        chunk.shape, collision_buffer.device_cfg
                    )
                    envs = environments[start:stop] if environments is not None else None
                    call_kwargs = (
                        {
                            **base_kwargs,
                            "sphere_collision_mask": _slice_mask(mask, start, stop, s_start, s_end),
                        }
                        if has_mask
                        else base_kwargs
                    )
                    value = original(
                        owner,
                        scene,
                        chunk,
                        buffer,
                        weight,
                        activation_distance,
                        envs,
                        return_loss,
                        **call_kwargs,
                    )
                    with torch.no_grad():
                        if flat_costs is not None:
                            flat_costs[start:stop, :, s_start:s_end].copy_(value)
                        flat_grads[start:stop, :, s_start:s_end, :].copy_(buffer.gradient)
                    chunk_outputs.append(value)
                slice_width = 1 if sum_distance else width
                sphere_outputs.append(
                    torch.cat(chunk_outputs).reshape(batches, horizon, slice_width)
                )
            if sum_distance:
                total = torch.stack(sphere_outputs, dim=0).sum(dim=0)
                with torch.no_grad():
                    collision_buffer.distance.view(-1)[: total.numel()].copy_(total.reshape(-1))
                return total
            return torch.cat(sphere_outputs, dim=2)

        checker.get_sphere_distance = distance
        swept_query = type(checker).get_swept_sphere_distance

        def swept(
            scene,
            query_sphere,
            collision_buffer,
            weight,
            activation_distance,
            trajectory_dt,
            enable_speed_metric=False,
            env_query_idx=None,
            return_loss=False,
            **extra_kwargs,
        ):
            batch, horizon, spheres, _ = query_sphere.shape
            obstacles = max(1, max((d.max_n for d in scene.get_valid_data()), default=1))
            stride = limit // (batch * horizon * obstacles)
            if stride >= spheres:
                return swept_query(
                    owner,
                    scene,
                    query_sphere,
                    collision_buffer,
                    weight,
                    activation_distance,
                    trajectory_dt,
                    enable_speed_metric,
                    env_query_idx,
                    return_loss,
                    **extra_kwargs,
                )
            if stride < 1:
                raise ValueError("one swept sphere across the batch exceeds the CUDA index range")
            sum_distance = bool(extra_kwargs.get("sum_distance", False))
            has_mask = "sphere_collision_mask" in extra_kwargs
            mask = extra_kwargs.get("sphere_collision_mask")
            base_kwargs = {k: v for k, v in extra_kwargs.items() if k != "sphere_collision_mask"}
            results = []
            # Partition independent spheres. Every sphere sees the complete
            # time history and every obstacle, including peer payload sweeps.
            for start in range(0, spheres, stride):
                end = min(spheres, start + stride)
                chunk = query_sphere[:, :, start:end, :].contiguous()
                buf = type(collision_buffer).from_shape(chunk.shape, collision_buffer.device_cfg)
                mask_chunk = mask[..., start:end].contiguous() if mask is not None else None
                call_kwargs = {
                    **base_kwargs,
                    **({"sphere_collision_mask": mask_chunk} if has_mask else {}),
                }
                result = swept_query(
                    owner,
                    scene,
                    chunk,
                    buf,
                    weight,
                    activation_distance,
                    trajectory_dt,
                    enable_speed_metric,
                    env_query_idx,
                    return_loss,
                    **call_kwargs,
                )
                with torch.no_grad():
                    if not sum_distance:
                        collision_buffer.distance[:, :, start:end].copy_(buf.distance)
                    collision_buffer.gradient[:, :, start:end].copy_(buf.gradient)
                results.append(result)
            if sum_distance:
                total = torch.stack(results, dim=0).sum(dim=0)
                with torch.no_grad():
                    collision_buffer.distance.view(-1)[: total.numel()].copy_(total.reshape(-1))
                return total
            return torch.cat(results, dim=2)

        checker.get_swept_sphere_distance = swept

    def _install_shared_gpu_pacing(self, planner):
        """Let pending camera frames drain between synchronized optimizer bursts."""
        import time as _time

        torch = self.torch
        dev = self.device.device
        owner = self
        if not hasattr(owner, "_gpu_burst_s"):
            owner._gpu_burst_s = 0.0
            owner._last_yield_s = 0.0

        multi_cam = int(self.config.get("_render_view_count", 0) or 0) >= 3
        burst_limit_s = 0.0065 if multi_cam else 0.009
        default_sleep_s = 0.072 if multi_cam else 0.068
        heavy_graph_sleep_s = 0.105 if multi_cam else 0.085
        directory = self.config.get("_sharpa_render_dir")
        if multi_cam and directory:
            from ruabench.core.resources import RenderSlot

            if self._render_slot is None:
                self._render_slot = RenderSlot(
                    self.metadata["cuda_device_uuid"], directory=directory
                )
            default_sleep_s = 0.002
            heavy_graph_sleep_s = 0.032
        slot = self._render_slot

        def _yield_gpu(*, force=False, sleep_s=default_sleep_s):
            if force or owner._gpu_burst_s >= burst_limit_s:
                torch.cuda.synchronize(dev)
                _time.sleep(sleep_s)
                owner._gpu_burst_s = 0.0
                owner._last_yield_s = _time.monotonic()

        owner._yield_shared_gpu = _yield_gpu

        def _wrap_chunk(fn):
            def _wrapped(*args, **kwargs):
                if slot is not None and slot.active:
                    return fn(*args, **kwargs)
                _yield_gpu()
                with gpu_burst(slot, torch, owner.device):
                    t0 = _time.monotonic()
                    out = fn(*args, **kwargs)
                    if slot is None:
                        torch.cuda.synchronize(dev)
                owner._gpu_burst_s += _time.monotonic() - t0
                _yield_gpu()
                return out

            return _wrapped

        def _wrap_heavy_graph(fn):
            def _wrapped(*args, **kwargs):
                _yield_gpu(force=True, sleep_s=heavy_graph_sleep_s)
                with gpu_burst(slot, torch, owner.device):
                    out = fn(*args, **kwargs)
                _yield_gpu(force=True, sleep_s=heavy_graph_sleep_s)
                return out

            return _wrapped

        def _wrap_core_dispatch(orig_dispatch):
            paced = _wrap_chunk(orig_dispatch)

            def _dispatched(method_name, *args, **kwargs):
                dispatch = paced if method_name == "_opt_iters" else orig_dispatch
                return dispatch(method_name, *args, **kwargs)

            return _dispatched

        if not getattr(owner, "_ruabench_validate_paced", False):
            owner._ruabench_validate_paced = True
            owner._validate_static = _wrap_chunk(owner._validate_static)
            owner._update_world = _wrap_chunk(owner._update_world)
        if not getattr(planner, "_ruabench_gpu_paced", False):
            planner._ruabench_gpu_paced = True
            if hasattr(planner.ik_solver, "prepare_action_seeds"):
                planner.ik_solver.prepare_action_seeds = _wrap_chunk(
                    planner.ik_solver.prepare_action_seeds
                )
            sub_opts = [
                *getattr(planner.ik_solver.optimizer, "optimizers", ()),
                *getattr(planner.trajopt_solver.optimizer, "optimizers", ()),
            ]
            seed_ik = getattr(planner.ik_solver, "seed_ik_solver", None)
            if slot is not None:
                # LM seeding and rollout setup precede the L-BFGS iterations.
                # Keep the gaps between iterations outside the critical section.
                for solver, methods in (
                    (seed_ik, ("solve_single", "solve_batch")),
                    (planner.ik_solver, ("_prepare_goal_buffer", "_update_rollout_params")),
                ):
                    for name in methods:
                        if hasattr(solver, name):
                            setattr(solver, name, _wrap_chunk(getattr(solver, name)))
            if seed_ik is not None and hasattr(seed_ik, "optimizer"):
                sub_opts.extend(getattr(seed_ik.optimizer, "optimizers", ()))
            for sub in sub_opts:
                if getattr(sub, "_ruabench_sub_paced", False):
                    continue
                sub._ruabench_sub_paced = True
                core = getattr(sub, "_core", None)
                if core is not None and hasattr(core, "_dispatch"):
                    core._dispatch = _wrap_core_dispatch(core._dispatch)
                elif hasattr(sub, "optimize"):
                    sub.optimize = _wrap_chunk(sub.optimize)
            if hasattr(planner, "_get_graph_seed_trajectories"):
                planner._get_graph_seed_trajectories = _wrap_heavy_graph(
                    planner._get_graph_seed_trajectories
                )

    def _make_planner(self, robot_id, capacity, *, fixed_tcp=False):
        from copy import deepcopy
        from time import monotonic

        started = monotonic()
        memory_before = self.torch.cuda.memory_allocated(self.device.device)

        model, robot = deepcopy(self.models[robot_id]), self.robots[robot_id]
        apply_collision_padding(
            model["robot_cfg"]["kinematics"], self.config.get("collision_sphere_padding_m", {})
        )
        if fixed_tcp:
            model = with_fixed_point_tool(model, robot["tool_frame"])
        model["robot_cfg"]["kinematics"]["extra_collision_spheres"]["attached_object"] = capacity
        cfg = self.MotionPlannerCfg.create(
            robot=model,
            device_cfg=self.device,
            collision_cache=self.collision_cache,
            num_ik_seeds=self.config["ik_seeds"],
            num_trajopt_seeds=self.config["trajectory_seeds"],
            position_tolerance=self.config.get("pose_position_tolerance_m", 0.005),
            orientation_tolerance=self.config.get("pose_orientation_tolerance_rad", 0.05),
            use_cuda_graph=self.parallel,
            interpolation_dt=self.config["interpolation_dt_s"],
            ik_optimizer_configs=[deepcopy(self.ik_optimizer)],
            trajopt_transition_model=deepcopy(self.transition),
            trajopt_optimizer_configs=[deepcopy(self.optimizer)],
        )
        if self.config.get("_fixed_cuboids"):
            # PRM processes all samples in batches of this size.
            cfg.graph_planner_config.feasibility_buffer_size = 256
        planner = self.MotionPlanner(cfg)
        try:
            if self.config.get("_fixed_cuboids"):
                _batch_interpolated_checks(planner.trajopt_solver)
            self._bound_collision_queries(planner.scene_collision_checker.checker)
            if fixed_tcp:
                planner.update_tool_pose_criteria(
                    self._default_tool_pose_criteria(robot, fixed_tcp=True)
                )
            # Compile pose/IK and graph kernels before starting the episode clock.
            planner.warmup(enable_graph=True, num_warmup_iterations=1)
            frames = [robot["tool_frame"]]
            if fixed_tcp:
                frames.append(FIXED_POINT_TOOL_FRAME)
            if (
                set(planner.joint_names) != set(robot["joint_names"])
                or planner.tool_frames != frames
            ):
                raise ValueError("planner model joints/tool frame do not match native robot")
            current = self.JointState.from_position(
                planner.default_joint_state.position.unsqueeze(0),
                joint_names=planner.joint_names,
            )
            warm = planner.plan_cspace(current, current, max_attempts=1)
            if warm is None or not bool(warm.success.any().item()):
                raise RuntimeError("planner warmup failed")
            if fixed_tcp:
                # Warmup/cspace sampling may re-enable all pose costs in the SDK.
                planner.update_tool_pose_criteria(
                    self._default_tool_pose_criteria(robot, fixed_tcp=True)
                )
        except BaseException:
            planner.destroy()
            raise
        self.planner_family_diagnostics.append(
            {
                "robot_id": robot_id,
                "attachment_capacity": capacity,
                "fixed_point_tcp": fixed_tcp,
                "warmup_wall_s": monotonic() - started,
                "cuda_allocated_delta_bytes": self.torch.cuda.memory_allocated(self.device.device)
                - memory_before,
                "cuda_allocated_total_bytes": self.torch.cuda.memory_allocated(self.device.device),
            }
        )
        return planner

    def _planner_for(self, robot_id, capacity, *, fixed_tcp=False):
        key = (robot_id, capacity, fixed_tcp)
        if key not in self.planner_cache:
            self.planner_cache[key] = self._make_planner(robot_id, capacity, fixed_tcp=fixed_tcp)
        planner = self.planner_cache[key]
        if getattr(self, "_pacing_ready", False) and self.config.get("_shared_render_gpu", False):
            self._install_shared_gpu_pacing(planner)
        if self.planners.get(robot_id) is not planner:
            self.models[robot_id]["robot_cfg"]["kinematics"]["extra_collision_spheres"][
                "attached_object"
            ] = capacity
            self.locked_positions.pop(robot_id, None)
            self.fixed_tcp_offsets.pop(robot_id, None)
            self.planners[robot_id] = planner
            self.active_fixed_tcp[robot_id] = fixed_tcp
        return planner

    def _tensor(self, value):
        return self.torch.tensor(value, device=self.device.device, dtype=self.torch.float32)

    def _joints(self, positions, names):
        return self.JointState.from_position(self._tensor(positions), joint_names=names)

    def _update_locked_joints(self, robot_id, description):
        model = self.models[robot_id]
        values = validated_locked_joints(
            model, self.robots[robot_id], description.get("locked_joints")
        )
        tcp_enabled = getattr(self, "active_fixed_tcp", {}).get(robot_id, False)
        point = (0.0, 0.0, 0.0)
        if tcp_enabled and description.get("fixed_point_path") is not None:
            point = tuple(description["fixed_point_path"]["specification"]["point_in_tool_m"])
        if values == self.locked_positions.get(robot_id) and (
            not tcp_enabled or point == self.fixed_tcp_offsets.get(robot_id)
        ):
            return
        updated = lock_transform_model(model, values)
        if tcp_enabled:
            updated = with_fixed_point_tool(updated, self.robots[robot_id]["tool_frame"])
            updated["robot_cfg"]["kinematics"]["extra_links"][FIXED_POINT_TOOL_FRAME][
                "fixed_transform"
            ] = [*point, 1, 0, 0, 0]
        # Finger motion changes fixed transforms, not collision topology. Rebuilding
        # thousands of reserved payload spheres makes every small update quadratic.
        updated["robot_cfg"]["kinematics"]["extra_collision_spheres"]["attached_object"] = 0
        with gpu_burst(self._render_slot, self.torch, self.device, refresh=True):
            config = self.KinematicsCfg.from_data_dict(updated, device_cfg=self.device)
            planner = self.planners[robot_id]
            parameters = planner.kinematics.kinematics_config.clone()
            parameters.fixed_transforms.copy_(config.kinematics_config.fixed_transforms)
            parameters.lock_jointstate = config.kinematics_config.lock_jointstate
            rollouts = [
                *planner.ik_solver.core.get_all_rollout_instances(),
                *planner.trajopt_solver.core.get_all_rollout_instances(),
            ]
            if planner.graph_planner is not None:
                rollouts += planner.graph_planner.get_all_rollout_instances()
            models = {id(planner.kinematics): planner.kinematics}
            for rollout in rollouts:
                kinematics = rollout.transition_model.robot_model
                models[id(kinematics)] = kinematics
            if tcp_enabled or self.robots[robot_id].get("hand_joint_units") == "rad":
                seed_solver = getattr(planner.ik_solver, "seed_ik_solver", None)
                for name in ("_robot_model", "_aux_robot_model"):
                    kinematics = getattr(seed_solver, name, None)
                    if kinematics is not None:
                        models[id(kinematics)] = kinematics
            for kinematics in models.values():
                kinematics.update_kinematics_config(parameters)
        self.locked_positions[robot_id] = dict(values)
        if tcp_enabled:
            self.fixed_tcp_offsets[robot_id] = point

    def _pose(self, values):
        return self.CuroboPose(
            position=self._tensor([values[:3]]), quaternion=self._tensor([values[3:]])
        )

    def _reserve_collision_world(self, world):
        if not self.compact_mesh_cache:
            return
        normalized = self.SceneCfg.create(world).get_collision_check_world()
        growth = {
            kind: 1 << count.bit_length()
            for kind, capacity in self.collision_cache.items()
            if (count := len(getattr(normalized, kind) or [])) > capacity
        }
        if growth:
            # CUDA graphs retain buffer addresses. Release the old planners so the next solve
            # can build against larger buffers without accumulating obsolete capacities.
            self.close()
            self.collision_cache.update(growth)

    def _update_world(self, planner, world):
        normalized = self.SceneCfg.create(world).get_collision_check_world()
        if self.parallel:
            counts = {kind: len(getattr(normalized, kind) or []) for kind in self.collision_cache}
            if any(n > self.collision_cache[kind] for kind, n in counts.items()):
                raise RuntimeError(
                    f"complete collision world exceeds planner cache capacity: {counts}"
                )
        planner.update_world(normalized)

    def _other_robots(self, description, robot):
        world, identities = description["world"], description["obstacle_entities"]
        for name, state in description.get("other_robots", {}).items():
            other = self.robots[name]
            planner = self.planners.get(name)
            if planner is None:
                planner = self._planner_for(name, self._attachment_capacity(None))
            if "locked_joints" in state:
                self._update_locked_joints(name, state)
            planner.attachment_manager.detach()
            current = self._joints(
                [
                    [
                        state["joint_pos"][state["joint_names"].index(joint)]
                        for joint in other["joint_names"]
                    ]
                ],
                other["joint_names"],
            )

            spheres_np = (
                planner.compute_kinematics(current).get_link_spheres().reshape(-1, 4).cpu().numpy()
            )
            link_cache = getattr(self, "_sphere_links_cache", None)
            if link_cache is None:
                link_cache = self._sphere_links_cache = {}
            cache_key = (name, id(planner))
            sphere_links = link_cache.get(cache_key)
            if sphere_links is None:
                params = planner.attachment_manager.kinematics_params
                sphere_links = {
                    index: link
                    for link in params.link_name_to_idx_map
                    for index in params.get_sphere_index_from_link_name(link).cpu().tolist()
                }
                link_cache[cache_key] = sphere_links
            relative = Pose(**other["base_pose"]).relative_to(Pose(**robot["base_pose"]))
            valid_idx = np.flatnonzero(spheres_np[:, 3] > 0)
            if len(valid_idx):
                qw, qx, qy, qz = relative.orientation_wxyz
                rel_mat = np.array(
                    [
                        [
                            1.0 - 2.0 * (qy * qy + qz * qz),
                            2.0 * (qx * qy - qw * qz),
                            2.0 * (qx * qz + qw * qy),
                        ],
                        [
                            2.0 * (qx * qy + qw * qz),
                            1.0 - 2.0 * (qx * qx + qz * qz),
                            2.0 * (qy * qz - qw * qx),
                        ],
                        [
                            2.0 * (qx * qz - qw * qy),
                            2.0 * (qy * qz + qw * qx),
                            1.0 - 2.0 * (qx * qx + qy * qy),
                        ],
                    ],
                    dtype=np.float64,
                )
                rel_pos = np.asarray(relative.position_m, dtype=np.float64)
                centers = (
                    spheres_np[valid_idx, :3].astype(np.float64, copy=False) @ rel_mat.T + rel_pos
                ).tolist()
                radii = spheres_np[valid_idx, 3].astype(float, copy=False).tolist()
                sphere_world = world.setdefault("sphere", {})
                for index, center, radius in zip(valid_idx.tolist(), centers, radii):
                    key = f"robot_{name}_{index}"
                    sphere_world[key] = {
                        "pose": [*center, 1, 0, 0, 0],
                        "radius": radius,
                    }
                    identities[key] = f"{name}/{sphere_links[index]}"
