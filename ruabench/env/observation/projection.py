"""Project simulation state, cameras and contacts into runtime observations."""

from __future__ import annotations

import json
import os
import time

from ruabench.core.state import state_json as state_json
from ruabench.core.task_contract import task_contract

from .cameras import CameraSensor

VK_ERROR_NOT_PERMITTED_EXT = -1000174001


def local_prim_path(path, namespace):
    """Use the task namespace for the same paths published in local state."""
    if not path:
        return path
    prefix = namespace + "/Static" if path.startswith(namespace + "/Static/") else namespace
    return "/World" + path[len(prefix) :] if path.startswith(prefix + "/") else path


def _slot_proprio(self, slot):
    robots = getattr(getattr(slot, "world", None), "robots", {})
    if len(robots) > 1:
        return {arm_id: self._robot_observation(slot, arm_id) for arm_id in robots}
    return self._robot_observation(slot)


def _robot_observation(self, slot, arm_id=None):
    import numpy as np

    from ruabench.core.types import Pose

    robot = slot.world.robots[arm_id] if arm_id is not None else slot.world.robot
    state = (
        (slot.world_state or slot.state)["robots"][arm_id]
        if arm_id is not None
        else (slot.world_state or slot.state)["robot"]
    )
    base = Pose(**robot.description()["base_pose"])
    pose = Pose(state["hand_position"], state["hand_quaternion"]).relative_to(base)
    observation = {
        "joint_position": np.asarray(robot.arm_positions(), dtype=np.float32),
        "joint_velocity": np.asarray(
            robot.articulation.data.joint_vel[robot.env_index, list(robot.arm_ids)].cpu().tolist(),
            dtype=np.float32,
        ),
        "tcp_pose": np.asarray((*pose.position_m, *pose.orientation_wxyz), dtype=np.float32),
    }
    if robot.supports_gripper_width:
        observation["gripper_width"] = np.asarray([state["finger_gap"]], dtype=np.float32)
    else:
        # Preserve real hand DOFs; angular joints are not a parallel-gripper width.
        # Joint names, order and units are published in robot.description().
        observation["hand_joint_position"] = np.asarray(state["hand_joint_pos"], dtype=np.float32)
        observation["hand_joint_velocity"] = np.asarray(
            robot.articulation.data.joint_vel[robot.env_index, list(robot.hand_ids)].cpu().tolist(),
            dtype=np.float32,
        )
        # Offline task scripts read measured link poses as hand proprioception.
        if self._offline_manual_sdk() and (links := robot.model.get("fingertip_links")):
            world_to_base = base.inverse()
            observation["fingertip_positions"] = np.asarray(
                [world_to_base.apply(robot.frame_pose(link)[:3]) for link in links],
                dtype=np.float32,
            )
    return observation


def _view_observation(self, slot, view):
    return CameraSensor.capture_view(self.renderer, slot.index, view)


def observation_spec(self):
    if self._client:
        return self._rpc("observation_spec")

    def describe(value):
        if isinstance(value, dict):
            return {k: describe(v) for k, v in value.items()}
        if isinstance(value, list):
            return {"shape": (len(value),), "dtype": "string"}
        return {"shape": value.shape, "dtype": str(value.dtype)}

    return describe(self.observe())


def _build_renderer(self, settings, poses):
    from ruabench.env.camera import CameraUtils
    from ruabench.env.camera.render import RenderProcess

    submission_phase_s = (
        settings.rendering.get("submission_phase_s") if self.config.run.mode == "realtime" else None
    )
    output = self.output / "renderer"
    output.mkdir()
    self.sim.forward()
    paths = self._render_paths()
    views = CameraUtils.wrist_views(settings.camera)
    if views:
        for slot, pose in zip(self.slots, poses):
            parents = {}
            for view in views:
                arm = (
                    slot.world.robot
                    if view == "wrist"
                    else slot.world.robots[view.removeprefix("wrist_")]
                )
                parent = CameraUtils.wrist_mount(settings.camera, view)["parent_frame"]
                matches = [
                    path
                    for path in paths
                    if path.startswith(arm.prim_path + "/") and path.rsplit("/", 1)[-1] == parent
                ]
                if len(matches) != 1:
                    raise ValueError(f"Wrist parent link not found for {view}")
                parents[view] = matches[0]
            pose["wrist_parent_paths"] = parents
            pose["wrist_parent_path"] = parents[views[0]]
        body_poses = self.render_poses()
        self.camera.sync_source_wrist_poses(
            {
                view: [body_poses[paths.index(pose["wrist_parent_paths"][view])] for pose in poses]
                for view in views
            }
        )
    self.sim.stage.GetRootLayer().Export(str(output / "stage.usda"))
    max_age_s = self._resolve_run_clock().image_age_budget_s(
        self.config.run.max_lag_s,
        self.config.run.get("max_image_age_s"),
    )
    pool = self.config.environment.rendering.get("render_pool", ())
    if pool:
        from ruabench.env.camera.render import RenderPool

        bindings = [self.device_roles["renderer"]]
        bindings.extend(self.device_roles[f"renderer_{i}"] for i in range(1, len(pool)))
        self.renderer = self.session.own(
            RenderPool(
                self.config.environment,
                output,
                paths,
                poses,
                max_age_s=max_age_s,
                realtime_guard=self._realtime_guard,
                workers=[
                    (binding, worker.get("cpus", ())) for binding, worker in zip(bindings, pool)
                ],
                submission_phase_s=submission_phase_s,
            )
        )
        if self.resource_meter is not None:
            self.resource_meter.pids.update(self.renderer.worker_pids)
        frame_processors = self.render_frame_processors()
        self.frames = self.renderer.wait_initial(
            self.render_poses(),
            warmup=True,
            visuals=self.render_visuals(),
            frame_processors=frame_processors,
        )
        self._start_render_recording()
        return
    has_incompatible_processors = any(
        not getattr(processor, "supports_grouped_rgbd_views", False)
        for slot in self.slots
        for processor in task_contract(slot.task).frame_processors
    )
    group_rgbd_views = os.environ.get(
        "RUABENCH_EXPERIMENTAL_GROUP_RGBD_VIEWS", "0"
    ) == "1" and CameraUtils.can_group_rgbd_views(
        self.config.environment.camera,
        len(self.slots),
        has_frame_processors=has_incompatible_processors,
    )
    self.renderer = self.session.own(
        RenderProcess(
            self.config.environment,
            output,
            paths,
            poses,
            max_age_s=max_age_s,
            realtime_guard=self._realtime_guard,
            device_binding=self.device_roles["renderer"],
            submission_phase_s=submission_phase_s,
            group_rgbd_views=group_rgbd_views,
            high_priority=False,
        )
    )
    if self.resource_meter is not None:
        self.resource_meter.pids.add(self.renderer.pid)
    try:
        frame_processors = self.render_frame_processors()
        self.frames = self.renderer.wait_initial(
            self.render_poses(),
            warmup=True,
            visuals=self.render_visuals(),
            frame_processors=frame_processors,
        )
    except (RuntimeError, TimeoutError) as startup_error:
        # Retry only an explicit Vulkan permission denial; retain all other failures.
        priority_file = output / "render-priority.json"
        try:
            priority_receipt = json.loads(priority_file.read_text())
        except (OSError, ValueError):
            raise startup_error
        if (
            self.renderer.queue_priority["requested"] != "high"
            or priority_receipt.get("result") != VK_ERROR_NOT_PERMITTED_EXT
        ):
            raise
        self.renderer.close(abort=True)
        for name in ("worker.log", "result.json", "render-priority.json", "startup-phase.json"):
            source = output / name
            if source.exists():
                source.rename(output / ("denied-high-" + name))
        self.renderer = self.session.own(
            RenderProcess(
                self.config.environment,
                output,
                paths,
                poses,
                max_age_s=max_age_s,
                realtime_guard=self._realtime_guard,
                device_binding=self.device_roles["renderer"],
                submission_phase_s=submission_phase_s,
                group_rgbd_views=group_rgbd_views,
                high_priority=False,
            )
        )
        if self.resource_meter is not None:
            self.resource_meter.pids.add(self.renderer.pid)
        frame_processors = self.render_frame_processors()
        self.frames = self.renderer.wait_initial(
            self.render_poses(),
            warmup=True,
            visuals=self.render_visuals(),
            frame_processors=frame_processors,
        )
        self.renderer.queue_priority.update(
            requested="high", effective="normal", receipt=priority_receipt
        )
    self._start_render_recording()


def _update_state(self, dt, *, advance_process=True, process_dt=None):
    """Update the official scene once per outer tick, then invalidate read-only row caches."""
    scene = self.interactive_scene
    scene.update(dt)
    batch = getattr(scene, "_ruabench_rigid_state", None)
    if batch is not None:
        unbatched = getattr(scene, "_ruabench_unbatched_assets", None)
        if unbatched is None:
            batched_ids = {id(b) for b in batch.bodies} | {id(s) for s in batch.sensors}
            unbatched = scene._ruabench_unbatched_assets = tuple(
                asset
                for collection in (scene.articulations, scene.rigid_objects, scene.sensors)
                for asset in collection.values()
                if id(asset) not in batched_ids
            )
        for asset in unbatched:
            asset._ruabench_state_cache = None
            asset._ruabench_fast_cache = None
            asset._ruabench_contact_norms = None
            asset._ruabench_peak_contact_norms = None
            asset._ruabench_contact_np = None
            asset._ruabench_link_transforms = None
        batch.refresh(dt)
    else:
        for collection in (scene.articulations, scene.rigid_objects, scene.sensors):
            for asset in collection.values():
                asset._ruabench_state_cache = None
                asset._ruabench_fast_cache = None
                asset._ruabench_contact_norms = None
                asset._ruabench_peak_contact_norms = None
                asset._ruabench_contact_np = None
                asset._ruabench_link_transforms = None
        if len(scene.rigid_objects) >= 1:
            from ruabench.env.scene.objects import RigidStateBatch

            batch = scene._ruabench_rigid_state = RigidStateBatch(
                scene.rigid_objects.values(), scene.sensors.values()
            )
            members = {id(sensor) for sensor in batch.sensors}
            for name, sensor in tuple(scene.sensors.items()):
                if id(sensor) in members:
                    del scene.sensors[name]
            if batch.sensors:
                scene.sensors["rigid_state"] = batch
            scene._ruabench_unbatched_assets = None
            batch.refresh(dt)
    if self.config.environment.simulation.get("tactile_feedback", False):
        for slot in self.slots:
            for robot in slot.world.robots.values():
                robot.record_tactile_step()
    if advance_process:
        step_process_dt = dt if process_dt is None else process_dt
        proc_objs = getattr(scene, "_ruabench_process_objects", None)
        if proc_objs is None:
            from ruabench.env.scene.objects import SceneObject

            proc_objs = scene._ruabench_process_objects = tuple(
                obj
                for slot in self.slots
                for obj in slot.world.scene.objects.values()
                if type(obj).update_process is not SceneObject.update_process
            )
        for obj in proc_objs:
            obj.update_process(step_process_dt)


def _augment_snapshot(self, slot):
    """Attach task-specific measurements to the local snapshot used for scoring."""
    augment = task_contract(slot.task).augment_snapshot
    if augment is not None:
        slot.state = augment(slot.state, slot.world, slot.offset)


def render_poses(self):
    poses = []
    for articulation in self.interactive_scene.articulations.values():
        cached_xyzw = getattr(articulation, "_ruabench_link_transforms", None)
        if cached_xyzw is not None:
            poses.extend(cached_xyzw[:, :, (0, 1, 2, 6, 3, 4, 5)].cpu().reshape(-1, 7).tolist())
        else:
            poses.extend(articulation.data.body_link_pose_w.cpu().reshape(-1, 7).tolist())
    batch = getattr(self.interactive_scene, "_ruabench_rigid_state", None)
    if batch is not None:
        rows = (
            batch.render_poses_list()
            if hasattr(batch, "render_poses_list")
            else batch.data.root_link_pose_w.cpu().tolist()
        )
        for indices in batch.indices:
            poses.extend(rows[index] for index in indices)
    else:
        for body in self.interactive_scene.rigid_objects.values():
            poses.extend(body.data.root_link_pose_w.cpu().tolist())
    return (
        [poses[index] for index in self.render_indices]
        if self.render_indices is not None
        else poses
    )


def _render_paths(self):
    from pxr import Usd, UsdPhysics

    paths = []
    for articulation in self.interactive_scene.articulations.values():
        for root in articulation.root_physx_view.prim_paths:
            bodies = {
                prim.GetName(): str(prim.GetPath())
                for prim in Usd.PrimRange(self.sim.stage.GetPrimAtPath(root))
                if prim.HasAPI(UsdPhysics.RigidBodyAPI)
            }
            paths.extend(bodies[name] for name in articulation.body_names)
    for body in self.interactive_scene.rigid_objects.values():
        paths.extend(body.root_physx_view.prim_paths)
    seen, indices = set(), []
    for index, path in enumerate(paths):
        if path not in seen:
            seen.add(path)
            indices.append(index)
    self.render_indices = indices if len(indices) != len(paths) else None
    return [paths[index] for index in indices]


def project_capture_visuals(self, dt):
    """Project task geometry at the exposure time when no frame processor owns it."""
    for slot in self.slots:
        terminal_time = slot.start_step * dt + slot.terminal_state.get("sim_time_s", -1)
        contract = task_contract(slot.task)
        if (
            slot.active or abs(terminal_time - self.steps * dt) < dt / 2
        ) and not contract.frame_processors:
            commands = contract.visual_commands_at_capture
            if commands is not None:
                slot.world.apply_devices(commands(slot.state))


def render_frame_processors(self):
    """Freeze task display state with each submitted render snapshot."""
    snapshots = []
    for slot in self.slots:
        contract = task_contract(slot.task)
        processors = contract.frame_processors
        if processors:
            capture_visuals = contract.visual_commands_at_capture
            if capture_visuals is not None:
                slot.world.apply_devices(capture_visuals(slot.state))
            snapshots.extend(processor.snapshot() for processor in processors)
    return snapshots


def _emit_visual_entries(visuals, prim_path, part, payload):
    material_keys = ("material_mode", "texture_path", "material_filters")
    if "material_mode" in payload and any(k not in (*material_keys, "color") for k in payload):
        mat_payload = {k: payload[k] for k in (*material_keys, "color") if k in payload}
        rest_payload = {k: v for k, v in payload.items() if k not in material_keys}
        visuals.append((prim_path, part, mat_payload))
        if rest_payload:
            visuals.append((prim_path, part, rest_payload))
    elif payload:
        visuals.append((prim_path, part, payload))


def _mark_visuals_synced(self):
    if (
        self.renderer is None
        or not getattr(self.renderer, "supports_incremental_visuals", lambda: False)()
    ):
        return
    obj_revs = {}
    part_revs_out = {}
    for obj in self.visual_objects:
        rev = getattr(obj, "_visual_revision", 0)
        obj_revs[obj.prim_path] = (id(obj._visual_stage), rev)
        part_revs = getattr(obj, "_part_visual_revisions", {})
        for part in obj.visual_state:
            part_revs_out[(obj.prim_path, part)] = part_revs.get(part, rev)
    self.renderer.record_visual_revisions(obj_revs, part_revs_out)


def _collect_render_visuals(self, *, incremental=False):
    if (
        not incremental
        or not getattr(self.renderer, "supports_incremental_visuals", lambda: False)()
    ):
        return self.render_visuals(), None
    visuals = []
    pending_obj_revs = {}
    pending_part_revs = {}
    submitted_obj = self.renderer._submitted_obj_revs
    submitted_part = self.renderer._submitted_visual_revs
    for obj in self.visual_objects:
        stage_token = (id(obj._visual_stage), getattr(obj, "_visual_revision", 0))
        if submitted_obj.get(obj.prim_path) == stage_token:
            continue
        pending_obj_revs[obj.prim_path] = stage_token
        part_revs = getattr(obj, "_part_visual_revisions", {})
        field_revs_by_part = getattr(obj, "_part_field_revisions", {})
        visual_inputs = getattr(obj, "visual_inputs", {})
        for part, values in obj.visual_state.items():
            key = (obj.prim_path, part)
            cur_rev = part_revs.get(part, stage_token[1])
            prev_rev = submitted_part.get(key)
            if prev_rev == cur_rev:
                continue
            pending_part_revs[key] = cur_rev
            if prev_rev is None:
                payload = {k: v for k, v in values.items() if k != "mesh_color_count"}
                colors = visual_inputs.get((part, "mesh_colors"))
                if colors is not None:
                    payload["mesh_colors"] = colors
            else:
                frevs = field_revs_by_part.get(part)
                if not frevs:
                    payload = {k: v for k, v in values.items() if k != "mesh_color_count"}
                else:
                    payload = {
                        k: values[k]
                        for k, r in frevs.items()
                        if r > prev_rev and k != "mesh_colors" and k in values
                    }
                    if frevs.get("mesh_colors", 0) > prev_rev:
                        colors = visual_inputs.get((part, "mesh_colors"))
                        if colors is not None:
                            payload["mesh_colors"] = colors
            self._emit_visual_entries(visuals, obj.prim_path, part, payload)
    return visuals, (pending_obj_revs, pending_part_revs)


def render_visuals(self):
    visuals = []
    for obj in self.visual_objects:
        for part, values in obj.visual_state.items():
            payload = {key: value for key, value in values.items() if key != "mesh_color_count"}
            colors = getattr(obj, "visual_inputs", {}).get((part, "mesh_colors"))
            if colors is not None:
                payload["mesh_colors"] = colors
            self._emit_visual_entries(visuals, obj.prim_path, part, payload)
    return visuals


def sync_render_frame(self):
    frame = self.renderer.last
    if frame is not None:
        self.frames = self.renderer.frame
        self.frame_time = frame["sim_time_s"]
        self.camera.capture_started_s = frame["snapshot_s"]
        self.camera.capture_finished_s = frame["finished_s"]
        self.record_frame(frame)


def visual_observation_ready(self):
    guard = self._realtime_guard
    return (
        guard is None
        or self.renderer is None
        or guard.image_ready(self.renderer.last, time.monotonic())
    )


def _translate_local_contacts_and_rays(
    state, offset, namespace, contact_pair_cache, pairs_ver=None
):
    x, y, z = offset
    has_offset = bool(x or y or z)
    rays = state.get("rays")

    def local_path(path):
        return local_prim_path(path, namespace) if namespace else path

    if namespace and "robot_indirect_contact_history" in state and "contact_pair_history" in state:
        env_prefix = namespace + "/"
        env_root = namespace.rsplit("/", 1)[0] + "/"
        history = []
        for record in state["contact_pair_history"]:
            pair = record.get("pair", ())
            if len(pair) != 2 or not all(isinstance(path, str) for path in pair):
                continue
            inside = [path.startswith(env_prefix) for path in pair]
            foreign = any(not own and path.startswith(env_root) for own, path in zip(inside, pair))
            if any(inside) and not foreign:
                history.append({**record, "pair": [local_path(path) for path in pair]})
        state["contact_pair_history"] = history

    if "contact_points" in state:
        if namespace:
            cache = contact_pair_cache
            if cache is not None:
                translated_points = []
                for target, support, point, normal in state["contact_points"]:
                    lt = cache.get(target)
                    if lt is None:
                        lt = cache[target] = local_prim_path(target, namespace)
                    ls = cache.get(support)
                    if ls is None:
                        ls = cache[support] = local_prim_path(support, namespace)
                    translated_points.append(
                        (lt, ls, (point[0] - x, point[1] - y, point[2] - z), normal)
                    )
                state["contact_points"] = translated_points
            else:
                state["contact_points"] = [
                    (
                        local_prim_path(target, namespace),
                        local_prim_path(support, namespace),
                        (point[0] - x, point[1] - y, point[2] - z),
                        normal,
                    )
                    for target, support, point, normal in state["contact_points"]
                ]
        elif has_offset:
            state["contact_points"] = [
                (target, support, (point[0] - x, point[1] - y, point[2] - z), normal)
                for target, support, point, normal in state["contact_points"]
            ]
    if namespace and ("contact_pairs" in state or rays):
        if "contact_pairs" in state:
            env_root = namespace.rsplit("/", 1)[0] + "/"
            env_prefix = namespace + "/"
            # Cache path translation only. Each snapshot still uses this step's contacts.
            cache = {} if contact_pair_cache is None else contact_pair_cache
            raw_pairs = state["contact_pairs"]
            # SDK snapshots contain immutable path tuples. Compare the current
            # snapshot exactly; contact loss and recontact still update every step.
            reusable = isinstance(raw_pairs, list)
            previous = cache.get(None)
            if (
                reusable
                and previous is not None
                and previous[0] == namespace
                and (
                    (pairs_ver is not None and len(previous) > 3 and previous[3] == pairs_ver)
                    or raw_pairs == previous[1]
                )
            ):
                state["contact_pairs"] = list(previous[2])
            else:
                pairs = []
                snapshot = []
                for contact in raw_pairs:
                    pair = tuple(contact)
                    snapshot.append(pair)
                    try:
                        local = cache[pair]
                    except KeyError:
                        inside = tuple(path.startswith(env_prefix) for path in pair)
                        belongs = any(inside)
                        foreign = any(
                            not own and path.startswith(env_root) for own, path in zip(inside, pair)
                        )
                        local = (
                            tuple(local_path(path) for path in pair)
                            if belongs and not foreign
                            else None
                        )
                        cache[pair] = local
                    if local is not None:
                        pairs.append(local)
                if reusable:
                    cache[None] = (namespace, snapshot, tuple(pairs), pairs_ver)
                else:
                    cache.pop(None, None)
                state["contact_pairs"] = pairs
        if rays and not hasattr(rays, "set_postprocess"):
            for ray in rays.values():
                ray["collision_path"] = local_path(ray["collision_path"])
    if rays and hasattr(rays, "set_postprocess"):
        if namespace or has_offset:

            def _post_ray(ray):
                if namespace:
                    ray["collision_path"] = local_path(ray["collision_path"])
                if has_offset:
                    p = ray["position"]
                    ray["position"] = [p[0] - x, p[1] - y, p[2] - z]
                    o = ray["origin"]
                    ray["origin"] = [o[0] - x, o[1] - y, o[2] - z]

            rays.set_postprocess(_post_ray)
    elif rays and has_offset:
        for ray in rays.values():
            for key in ("position", "origin"):
                position = ray[key]
                ray[key] = [position[0] - x, position[1] - y, position[2] - z]
    return state
