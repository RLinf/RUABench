"""Renderer child process and incremental USD reload handling."""

import faulthandler
import gc
import json
import math
import os
import queue
import signal
import traceback
from pathlib import Path
from time import monotonic, process_time, sleep

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.resources import FrameStorage, watch_parent_process
from ruabench.env.camera.mounts import CameraMounts
from ruabench.env.camera.render import scene_sync
from ruabench.env.camera.sensors import CameraManager


class RenderWorker:
    """Own the visual scene and drive rendering in the child process."""

    @staticmethod
    def _capture(sim, camera, timings=None, *, schedule=False, snapshot_s=None):
        schedule_wait = 0.0
        phase = camera.submission_phase_s
        if schedule and phase is not None:
            period = 1 / camera.config.frequency_hz
            before_wait = monotonic()
            # Keep the phase assigned to the original snapshot. If its slot
            # already passed, draw it immediately instead of deferring it again.
            anchor = before_wait if snapshot_s is None else snapshot_s
            deadline = (math.floor((anchor - phase) / period) + 1) * period + phase
            if (delay := deadline - monotonic()) > 0:
                sleep(delay)
            schedule_wait = monotonic() - before_wait
        camera.begin_capture(timings)
        sim.render()
        return camera.read(timings, schedule_wait=schedule_wait)

    @classmethod
    def _initialize_cameras(cls, sim, camera, progress):
        camera.initialize(sim.device)
        sim.render()
        for attempt in range(16):
            if progress is not None:
                progress(f"initial camera capture {attempt + 1} started")
            try:
                frames = cls._capture(sim, camera)
            except (ValueError, TypeError):
                if attempt == 15:
                    raise
                sleep(0.025)
                sim.render()
                continue
            if progress is not None:
                progress(f"initial camera capture {attempt + 1} returned")
            if all(CameraMounts.rgb_has_variation(frame) for frame in frames):
                camera.batch_ready = True
                return frames
            sleep(0.015)
        raise RuntimeError("tiled camera did not warm up within 16 passes")

    @staticmethod
    def _reset_render_products(sim, sensors):
        shared_flush = len(sensors) >= 3
        if shared_flush:
            # All old products were detached before swapping USD roots. Flush
            # once while every product is still detached.
            sim.render()
            sleep(0.075)
        for index, sensor in enumerate(sensors):
            if index:
                sleep(0.11 + 0.075 if shared_flush else 0.11)
            if shared_flush:
                sensor.attach_render_product()
            else:
                sensor.detach_render_product()
                sim.render()
                sleep(0.075)
                sensor.attach_render_product()
        sleep(0.11)

    @staticmethod
    def _reload_warmup_limits(baseline_render_s=None, baseline_cpu_s=None):
        """Return adaptive wall/CPU quiet limits that catch shader compile spikes on any CPU speed."""
        base_render = (
            0.05 if baseline_render_s is None else min(0.11, max(0.04, float(baseline_render_s)))
        )
        base_cpu = 0.09 if baseline_cpu_s is None else min(0.20, max(0.06, float(baseline_cpu_s)))
        return max(0.08, base_render * 1.65), max(0.14, base_cpu * 1.65)

    @classmethod
    def _pump_reload_warmup(
        cls,
        sim,
        mark_startup,
        *,
        baseline_render_s=None,
        baseline_cpu_s=None,
        min_passes=14,
        max_passes=28,
        required_quiet=4,
        label="reload warmup render",
    ):
        """Pump reload renders until async MDL/SPIR-V/BVH compilation finishes without starving peers."""
        render_limit, cpu_limit = cls._reload_warmup_limits(baseline_render_s, baseline_cpu_s)
        fast_streak = 0
        passes_run = 0
        for pass_index in range(max_passes):
            passes_run = pass_index + 1
            if pass_index % 5 == 0:
                mark_startup(f"{label} {passes_run}/{max_passes} started")
            t_render = monotonic()
            t_cpu = process_time()
            sim.render()
            dt_render = monotonic() - t_render
            dt_cpu = process_time() - t_cpu
            quiet = dt_render <= render_limit and dt_cpu <= cpu_limit
            fast_streak = fast_streak + 1 if quiet else 0
            if passes_run >= min_passes and fast_streak >= required_quiet:
                break
            if not quiet:
                sleep(min(0.40, max(0.15, max(dt_render, dt_cpu) * 0.85)))
            else:
                sleep(0.080)
        return passes_run, render_limit, cpu_limit

    @staticmethod
    def _deinstance_dynamic_bodies(stage, root_paths, *, exposed_roots=None):
        """Un-instance dynamic body subtrees in the visual replica so USD scene delegate refreshes all instances."""
        roots = tuple(dict.fromkeys(str(path) for path in (root_paths or ()) if path))
        if not roots or not hasattr(stage, "GetPrimAtPath"):
            return 0
        from pxr import Usd

        uninstanced = 0
        for _ in range(16):
            inst_paths = []
            for path in roots:
                prim = stage.GetPrimAtPath(path)
                if not prim or not prim.IsValid():
                    continue
                anc = prim
                while anc and anc.IsInstanceProxy():
                    anc = anc.GetParent()
                if anc and anc.IsValid() and (anc.IsInstance() or anc.IsInstanceable()):
                    inst_paths.append(anc.GetPath())
                    continue
                for desc in Usd.PrimRange(prim):
                    if desc.IsInstance() or desc.IsInstanceable():
                        inst_paths.append(desc.GetPath())
            unique = list(dict.fromkeys(inst_paths))
            if not unique:
                break
            changed = 0
            for inst_path in unique:
                inst_prim = stage.GetPrimAtPath(inst_path)
                if inst_prim and inst_prim.IsValid() and inst_prim.IsInstanceable():
                    inst_prim.SetInstanceable(False)
                    if exposed_roots is not None:
                        exposed_roots.add(str(inst_path))
                    uninstanced += 1
                    changed += 1
            if not changed:
                break
        return uninstanced

    @classmethod
    def _prepare_dynamic_update(cls, stage, paths, *, reloaded=()):
        # A proxy can expose its entire instance owner, including siblings
        # outside the requested subtree. Clean those roots after composition.
        roots = set(reloaded)
        count = cls._deinstance_dynamic_bodies(stage, paths, exposed_roots=roots)
        if roots:
            cls._disable_stage_physics(stage, roots)
        return count

    @classmethod
    def _deinstance_visual_targets(cls, stage, visuals, seen_paths):
        """Ensure newly targeted dynamic visual subtrees are de-instanced before authoring."""
        if not visuals:
            return 0
        new_paths = [
            prim_path for prim_path, _, _ in visuals if prim_path and prim_path not in seen_paths
        ]
        if not new_paths:
            return 0
        uninstanced = cls._prepare_dynamic_update(stage, new_paths)
        seen_paths.update(new_paths)
        return uninstanced

    @staticmethod
    def _disable_stage_physics(stage, roots=None):
        """Disable rigid bodies, colliders, articulations, and joints in the visual-only replica."""
        from pxr import Usd, UsdPhysics

        try:
            from pxr import PhysxSchema
        except ImportError:
            PhysxSchema = None

        if roots is None:
            prims = stage.Traverse()
        else:
            prims = []
            # A reloaded root may already cover several nested instances.
            previous_root = None
            for root_path in sorted(map(str, roots)):
                if previous_root and root_path.startswith(previous_root + "/"):
                    continue
                previous_root = root_path
                root_prim = stage.GetPrimAtPath(root_path)
                if root_prim and root_prim.IsValid():
                    prims.extend(Usd.PrimRange(root_prim))
        for prim in prims:
            if prim.IsInstanceProxy():
                continue
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr().Set(False)
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
                # Only this render worker owns the visual copy. Its transforms
                # come from the physics process, so no collider needs cooking.
                prim.RemoveAPI(UsdPhysics.CollisionAPI)
            if PhysxSchema is not None and prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
                PhysxSchema.PhysxArticulationAPI(prim).CreateArticulationEnabledAttr().Set(False)
            if prim.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(prim).CreateJointEnabledAttr().Set(False)

    @staticmethod
    def _should_reset_render_products(sensors, changed_paths):
        """Only destroy/recreate tiled render products when multiple products exist or cameras changed."""
        if len(sensors) > 1:
            return True
        camera_paths = tuple(
            str(prim.GetPath())
            for sensor in sensors
            for prim in (getattr(sensor, "_sensor_prims", None) or ())
        )
        return any(
            cp == rp or cp.startswith(rp + "/") or rp.startswith(cp + "/")
            for cp in camera_paths
            for rp in changed_paths
        )

    @staticmethod
    def _replace_roots(stage, source, changed_paths):
        """Replace authored roots without querying USD while Sdf notices are deferred."""
        from pxr import Sdf

        destination = stage.GetRootLayer()
        copies, removed = [], []
        for path in changed_paths:
            if source.GetPrimAtPath(path):
                copies.append(path)
            elif destination.GetPrimAtPath(path):
                removed.append(Sdf.Path(path))
        edits = Sdf.BatchNamespaceEdit()
        roots = []
        for path in sorted(removed):
            if not any(path.HasPrefix(root) for root in roots):
                edits.Add(path, Sdf.Path.emptyPath)
                roots.append(path)
        with Sdf.ChangeBlock():
            if roots and not destination.Apply(edits):
                raise RuntimeError("could not remove replaced render assets")
            for path in copies:
                parent = Sdf.Path(path).GetParentPath()
                if parent != Sdf.Path.absoluteRootPath:
                    to_define = []
                    cursor = parent
                    while cursor != Sdf.Path.absoluteRootPath:
                        dest_spec = destination.GetPrimAtPath(cursor)
                        src_spec = source.GetPrimAtPath(cursor)
                        if dest_spec is None or (
                            dest_spec.specifier == Sdf.SpecifierOver
                            and src_spec is not None
                            and src_spec.specifier == Sdf.SpecifierDef
                        ):
                            to_define.append(cursor)
                        cursor = cursor.GetParentPath()
                    if not destination.GetPrimAtPath(parent):
                        Sdf.CreatePrimInLayer(destination, parent)
                    for ancestor in reversed(to_define):
                        spec = destination.GetPrimAtPath(ancestor)
                        src_spec = source.GetPrimAtPath(ancestor)
                        if spec is not None:
                            spec.specifier = (
                                src_spec.specifier if src_spec is not None else Sdf.SpecifierDef
                            )
                            if src_spec is not None and not spec.typeName and src_spec.typeName:
                                spec.typeName = src_spec.typeName
                if not Sdf.CopySpec(source, path, destination, path):
                    raise RuntimeError(f"could not reload render asset: {path}")

    @staticmethod
    def _select_deinstance_targets(roots, dynamic_paths):
        """Filter reloaded roots to dynamic-body subtrees so static background instances stay instanced."""
        if dynamic_paths is None:
            return tuple(roots)
        targets = []
        for root in roots:
            root_prefix = root + "/"
            for path in dynamic_paths:
                if path == root or path.startswith(root_prefix):
                    targets.append(path)
                elif root.startswith(path + "/"):
                    targets.append(root)
        return tuple(dict.fromkeys(targets))

    @classmethod
    def _reload_roots_chunked(
        cls, stage, source, changed_paths, sim, *, chunk_size=1, dynamic_paths=None
    ):
        """Apply multi-prim USD reloads in small batches so RTX compiles without starving sibling workers."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if not changed_paths:
            return
        removed_paths, copied_paths = [], []
        for path in changed_paths:
            if source.GetPrimAtPath(path):
                if any(path == root or path.startswith(root + "/") for root in copied_paths):
                    continue
                copied_paths = [p for p in copied_paths if not p.startswith(path + "/")]
                copied_paths.append(path)
            else:
                removed_paths.append(path)
        if removed_paths:
            cls._replace_roots(stage, source, removed_paths)
            cls._disable_stage_physics(stage, removed_paths)
            if copied_paths:
                sim.render()
                sleep(0.12)
        copy_batches = [
            copied_paths[i : i + chunk_size] for i in range(0, len(copied_paths), chunk_size)
        ]
        last_index = len(copy_batches) - 1
        for idx, batch in enumerate(copy_batches):
            cls._replace_roots(stage, source, batch)
            cls._prepare_dynamic_update(
                stage, cls._select_deinstance_targets(batch, dynamic_paths), reloaded=batch
            )
            if idx < last_index:
                t_r = monotonic()
                sim.render()
                dt_r = monotonic() - t_r
                sleep(min(0.40, max(0.15, dt_r * 0.85)))

    @classmethod
    def run(
        cls,
        config,
        output,
        paths,
        camera_poses,
        shape,
        connection,
        commands,
        device_binding,
        render_environment=None,
        parent_pid=None,
    ):
        """Own all rendering SDK calls in the child, applying only captured body poses."""

        output_path = Path(output)
        watchdog_stop = watch_parent_process(
            parent_pid,
            before_force_exit=lambda: FrameStorage.cleanup_transient_dir(
                FrameStorage.locate(output_path)
            ),
            grace_s=3.0,
        )
        os.environ["PXR_WORK_THREAD_LIMIT"] = str(
            (render_environment or {}).get("PXR_WORK_THREAD_LIMIT", "1")
        )
        os.environ["OMP_NUM_THREADS"] = str((render_environment or {}).get("OMP_NUM_THREADS", "1"))
        os.environ.update(render_environment or {})
        output = Path(output)
        log = (output / "worker.log").open("w")
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        faulthandler.register(signal.SIGUSR2, file=log)
        session = None
        scene_frozen = False
        started_s = monotonic()
        phase_path = output / "startup-phase.json"
        phase_tmp = phase_path.with_suffix(".tmp")

        def mark_startup(phase):
            phase_tmp.write_text(
                json.dumps(
                    {
                        "phase": phase,
                        "elapsed_s": monotonic() - started_s,
                        "cpu_threads": os.environ.get("RUABENCH_CPU_THREADS"),
                    }
                )
            )
            phase_tmp.replace(phase_path)
            print(f"renderer startup: {phase} ({monotonic() - started_s:.3f} s)", flush=True)

        try:
            mark_startup("Kit startup")
            config = OmegaConf.create(config)
            profiled = bool(config.simulation.profile_timing)
            render_gpu = device_binding["cuda_ordinal"]
            if render_gpu != 0:
                # Bind CUDA/Warp before SDK startup on non-default cards; separate Kit settings select RTX devices.
                import torch

                torch.cuda.set_device(render_gpu)
            from ruabench.env.session import SimulationSession

            session = SimulationSession()
            session.launch(
                config,
                create_world=False,
                app_device=f"cuda:{render_gpu}",
                work_dir=output / "runtime",
                cache_role="renderer",
            )
            import omni.usd
            from isaaclab.sim import SimulationContext
            from pxr import Gf, Sdf, UsdGeom

            from ruabench.env.scene.objects import SceneObject
            from ruabench.env.simulation import SimulationSettings

            memory_monitor = None
            if config.rendering.get("background_memory_monitor", False):
                from ruabench.env.camera.render.memory import RendererMemoryMonitor

                try:
                    memory_monitor = session.own(RendererMemoryMonitor())
                except RuntimeError as exc:
                    print(f"Keeping Kit memory monitoring: {exc}", flush=True)
            mark_startup("USD scene load")
            omni.usd.get_context().open_stage(str(output / "stage.usda"))
            stage = omni.usd.get_context().get_stage()
            cls._deinstance_dynamic_bodies(stage, paths)
            cls._disable_stage_physics(stage)
            mark_startup("simulation context creation")
            sim_cfg = SimulationSettings.build(config)
            sim_cfg.use_fabric = False
            sim = SimulationContext(sim_cfg)
            if render_gpu != 0:
                # Re-bind PyTorch current CUDA device after Kit/SimulationContext init
                # so camera tile readback (sensors.py) and device checks stay on render_gpu.
                import torch

                torch.cuda.set_device(render_gpu)
            camera = session.own(
                CameraManager(
                    config.camera,
                    submission_phase_s=config.rendering.get("submission_phase_s"),
                )
            )
            camera.build_batch(
                camera_poses, group_rgbd_views=config.rendering.get("group_rgbd_views", False)
            )
            # The parent simulates physics and supplies every body pose. Keep the
            # visual replica stopped while initializing its camera render products.
            mark_startup("camera handles")
            sensors = [
                sensor
                for sensor in (camera.camera, *camera.wrist_sensors.values())
                if sensor is not None
            ]
            for sensor in sensors:
                sensor.initialize_without_playing()
            if camera.grouped_views:
                discovered = tuple(str(prim.GetPath()) for prim in camera.camera._sensor_prims)
                if discovered != camera.grouped_prim_paths:
                    raise RuntimeError("grouped camera discovery did not preserve view order")
            mark_startup("device and camera buffer initialization")

            import torch
            import warp as wp

            device_info = {
                "pid": os.getpid(),
                "requested_rtx_gpu_id": config.rendering.gpu_id,
                "requested_cuda_ordinal": render_gpu,
                "app_cuda_device_id": session.app_cuda_device_id,
                "torch_cuda_device": torch.cuda.current_device(),
                "warp_device": str(wp.get_device()),
                "warp_version": getattr(wp, "__version__", None),
                "warp_module": getattr(wp, "__file__", None),
                "camera_tensor_device": camera.camera.device,
                "image_readback_device": camera.camera.readback_device,
                "render_phase_s": camera.submission_phase_s,
                "grouped_rgbd_views": list(camera.grouped_views),
                "render_product_count": len(sensors),
                "optics_by_view": {
                    view: camera.view_optics(view)
                    for view in ("external", *CameraMounts.wrist_views(config.camera))
                },
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            }
            if render_gpu != 0 and (
                device_info["app_cuda_device_id"] != render_gpu
                or device_info["torch_cuda_device"] != render_gpu
                or device_info["warp_device"] != f"cuda:{render_gpu}"
            ):
                raise RuntimeError(f"renderer CUDA/Warp device binding mismatch: {device_info}")
            actual = (
                str(torch.cuda.get_device_properties(render_gpu).uuid).removeprefix("GPU-").lower()
            )
            if actual != device_binding["cuda_uuid"].removeprefix("GPU-").lower():
                raise RuntimeError("renderer CUDA device identity mismatch after SDK startup")
            device_info["cuda_uuid"] = actual
            device_info["device_binding"] = device_binding
            (output / "devices.json").write_text(json.dumps(device_info, indent=2))
            buffer_output = FrameStorage.locate(output)
            buffers = np.memmap(
                buffer_output / "frames.bin", mode="r+", dtype=np.uint8, shape=shape
            )
            # Fault in every shared slot before any frame is published; the third slot
            # would otherwise pay its first-write cost inside the timed episode.
            buffers.fill(0)
            depths = None
            if config.camera.get("depth", False):
                depths = np.memmap(
                    buffer_output / "depth.bin", mode="r+", dtype=np.float32, shape=shape[:-1]
                )
                depths.fill(0)

            transforms = scene_sync.bind_transforms(stage, paths)
            previous_poses = [None] * len(transforms)

            def wrist_binding():
                return {
                    view: [
                        paths.index(
                            pose.get("wrist_parent_paths", {}).get(
                                view, pose.get("wrist_parent_path")
                            )
                        )
                        for pose in camera_poses
                    ]
                    for view in CameraMounts.wrist_views(config.camera)
                }

            wrist_indices = wrist_binding()
            external_poses = [[*p["position"], *p["orientation"]] for p in camera_poses]
            free, pending = list(range(shape[0])), []
            visual_inputs, visual_state = {}, {}
            deinstanced_visual_paths = set()
            wrist_shaders_warmed = False
            material_only_reload = False
            baseline_render_s = None
            baseline_cpu_s = None

            def accept(message):
                nonlocal paths, transforms, wrist_indices, previous_poses, material_only_reload
                if message["type"] == "reload":
                    if pending:
                        raise RuntimeError("asset reload cannot overtake captured frames")
                    source = Sdf.Layer.FindOrOpen(message["stage_path"])
                    if source is None:
                        raise ValueError("asset reload stage is missing")
                    camera._close_frame_processors()
                    material_only_reload = False
                    if message.get("appearance_root") is not None:
                        from ruabench.env.camera.render.material_reload import apply_material_reload

                        for saved_inputs in visual_inputs.values():
                            SceneObject.restore_visual_inputs(saved_inputs)
                        visual_inputs.clear()
                        visual_state.clear()
                        deinstanced_visual_paths.clear()
                        material_only = paths == tuple(message["paths"]) and apply_material_reload(
                            stage.GetRootLayer(),
                            source,
                            message["changed_paths"],
                            message["appearance_root"],
                        )
                        print(
                            f"renderer material reload: {'incremental' if material_only else 'full'}",
                            flush=True,
                        )
                        if material_only:
                            material_only_reload = True
                            previous_poses = [None] * len(transforms)
                            return True
                    reset_products = cls._should_reset_render_products(
                        sensors, message["changed_paths"]
                    )
                    if reset_products:
                        for sensor in sensors:
                            sensor.detach_render_product()
                    for saved_inputs in visual_inputs.values():
                        SceneObject.restore_visual_inputs(saved_inputs)
                    visual_inputs.clear()
                    visual_state.clear()
                    deinstanced_visual_paths.clear()
                    if len(message["changed_paths"]) > 1:
                        cls._reload_roots_chunked(
                            stage,
                            source,
                            message["changed_paths"],
                            sim,
                            chunk_size=1,
                            dynamic_paths=message["paths"],
                        )
                        cls._prepare_dynamic_update(stage, message["paths"])
                    else:
                        cls._replace_roots(stage, source, message["changed_paths"])
                        cls._prepare_dynamic_update(
                            stage, message["paths"], reloaded=message["changed_paths"]
                        )
                    paths = tuple(message["paths"])
                    transforms = scene_sync.bind_transforms(stage, paths)
                    previous_poses = [None] * len(transforms)
                    if hasattr(camera, "_prev_wrist_parents"):
                        camera._prev_wrist_parents.clear()
                    wrist_indices = wrist_binding()
                    if reset_products:
                        cls._reset_render_products(sim, sensors)
                        sleep(0.25)
                    return True
                if message["type"] == "close":
                    return False
                if message["type"] == "release":
                    index = message["buffer"]
                    if index in free:
                        raise RuntimeError("renderer buffer released twice")
                    free.append(index)
                elif message["type"] == "render":
                    pending.append(message)
                else:
                    raise RuntimeError("unknown render command")
                return True

            running = True
            while running:
                if not pending or not free:
                    while True:
                        if parent_pid is not None and os.getppid() != parent_pid:
                            running = False
                            break
                        try:
                            first_msg = commands.get(timeout=0.5)
                            break
                        except queue.Empty:
                            continue
                    if not running:
                        break
                    running = accept(first_msg)
                while running:
                    try:
                        message = commands.get_nowait()
                    except queue.Empty:
                        break
                    running = accept(message)
                if not running:
                    break
                if not pending or not free:
                    continue
                if memory_monitor is not None:
                    memory_monitor.publish()
                message = pending.pop(0)
                started = monotonic()
                index = free.pop(0)
                camera.set_output_buffer(buffers[index], None if depths is None else depths[index])
                if message.get("reset_history") or message.get("reset_visual_paths"):
                    previous_poses[:] = [None] * len(transforms)
                    if hasattr(camera, "_prev_wrist_parents"):
                        camera._prev_wrist_parents.clear()
                scene_sync.apply_poses(transforms, message["poses"], previous_poses)
                poses_applied = monotonic() if profiled else None
                for path in message.get("reset_visual_paths", ()):
                    SceneObject.restore_visual_inputs(visual_inputs.pop(path, {}))
                    for key in tuple(visual_state):
                        if key[0] == path:
                            del visual_state[key]
                raw_visuals = message.get("visuals", ())
                cls._deinstance_visual_targets(stage, raw_visuals, deinstanced_visual_paths)
                if message["warmup"] and not message.get("reset_history", False):
                    # Initialize camera render products and pre-compile both fractional-opacity and
                    # opaque VisualInstanceMaterial shader permutations on initially hidden process
                    # prims (e.g. drops/vapor/meniscus) before shrinking them to 1e-6.
                    mark_startup("camera initialization")
                    cls._initialize_cameras(sim, camera, mark_startup)
                    if wrist_indices and not wrist_shaders_warmed:
                        wrist_shaders_warmed = True
                        # Sweep wrist cameras across room quadrants during warmup so frustum-culled
                        # wall/floor/ceiling MDL shaders compile before the episode clock starts.
                        base_wrist = {
                            v: [message["poses"][i] for i in rows]
                            for v, rows in wrist_indices.items()
                        }
                        for dx, dy, dz, q in (
                            (0.0, 0.0, 0.0, (0.7071068, 0.0, 0.0, 0.7071068)),
                            (0.0, 0.0, 0.0, (0.0, 0.0, 0.0, 1.0)),
                            (0.0, 0.0, 0.0, (0.7071068, 0.0, 0.0, -0.7071068)),
                            (0.0, 0.0, 0.0, (0.7071068, 0.0, 0.7071068, 0.0)),
                            (0.55, 0.0, 0.25, (0.0, 1.0, 0.0, 0.0)),
                            (0.55, 0.0, 0.25, (0.0, 0.7071068, 0.7071068, 0.0)),
                        ):
                            camera.update_wrist(
                                {
                                    v: [[p[0] + dx, p[1] + dy, p[2] + dz, *q] for p in poses]
                                    for v, poses in base_wrist.items()
                                }
                            )
                            sim.render()
                        camera.update_wrist(base_wrist)
                        if (
                            int(
                                (config.rendering.settings.get("carb_settings") or {}).get(
                                    "/rtx/translucency/maxRefractionBounces"
                                )
                                or 0
                            )
                            >= 10
                        ):
                            sleep(2.5)
                            for _ in range(8):
                                sim.render()
                                sleep(0.15)
                if message["warmup"]:
                    is_reload_warmup = bool(message.get("reset_history", False))
                    deformable_meshes = [
                        UsdGeom.Mesh(p)
                        for p in stage.Traverse()
                        if p.IsA(UsdGeom.Mesh) and "receiver_liquid_entry" in str(p.GetPath())
                    ]
                    orig_mesh_pts = []
                    for m in deformable_meshes:
                        pts_attr = m.GetPointsAttr()
                        pts_val = pts_attr.Get()
                        if pts_val and len(pts_val) > 0:
                            existing_n = m.GetNormalsAttr().Get()
                            norm_val = None
                            if not existing_n or len(existing_n) == 0:
                                from pxr import Vt

                                m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                                src_pts = np.asarray(pts_val, dtype=np.float32)
                                rad = np.linalg.norm(src_pts[:, :2], axis=1, keepdims=True)
                                n_arr = np.zeros_like(src_pts)
                                mask = rad[:, 0] > 1e-6
                                n_arr[mask, :2] = src_pts[mask, :2] / rad[mask]
                                n_arr[~mask, 2] = 1.0
                                norm_val = Vt.Vec3fArray.FromNumpy(n_arr)
                                m.GetNormalsAttr().Set(norm_val)
                            orig_mesh_pts.append((m, pts_attr, pts_val, norm_val))
                            perturbed = list(pts_val)
                            p0 = perturbed[0]
                            perturbed[0] = Gf.Vec3f(p0[0], p0[1], p0[2] + 1e-4)
                            pts_attr.Set(perturbed)
                            if norm_val is not None:
                                m.GetNormalsAttr().Set(norm_val)
                    if orig_mesh_pts:
                        sim.render()
                        if is_reload_warmup:
                            sleep(
                                0.20 if len(CameraMounts.wrist_views(config.camera)) > 1 else 0.15
                            )
                        for m, pts_attr, pts_val, norm_val in orig_mesh_pts:
                            pts_attr.Set(pts_val)
                            if norm_val is not None:
                                m.GetNormalsAttr().Set(norm_val)
                        sim.render()
                        if is_reload_warmup:
                            sleep(
                                0.20 if len(CameraMounts.wrist_views(config.camera)) > 1 else 0.15
                            )
                    if raw_visuals:
                        expanded_visuals = []
                        has_hidden = False
                        for prim_path, part, payload in raw_visuals:
                            sc = payload.get("scale")
                            tr = payload.get("translation")
                            op = payload.get("opacity")
                            shrunk = sc is not None and any(abs(v) < 1e-3 for v in sc)
                            parked = tr is not None and len(tr) == 3 and tr[2] < -10.0
                            hidden_opacity = (
                                not is_reload_warmup and op is not None and float(op) <= 1e-3
                            )
                            if shrunk or parked or hidden_opacity:
                                has_hidden = True
                                patched = dict(payload)
                                if hidden_opacity:
                                    patched["opacity"] = 1.0
                                if shrunk:
                                    patched["scale"] = (
                                        (1.0, 1.0, 0.06)
                                        if part in ("receiver_liquid", "stream")
                                        else (3.0, 3.0, 3.0)
                                    )
                                if parked:
                                    patched["translation"] = (0.0, 0.0, 0.18)
                                    if sc is not None and part not in ("receiver_liquid", "stream"):
                                        patched["scale"] = (2.0, 2.0, 2.0)
                                expanded_visuals.append((prim_path, part, patched))
                            else:
                                expanded_visuals.append((prim_path, part, payload))
                        if has_hidden:
                            if wrist_indices:
                                camera.update_wrist(
                                    {
                                        v: [message["poses"][i] for i in rows]
                                        for v, rows in wrist_indices.items()
                                    }
                                )
                            scene_sync.apply_visuals(
                                stage,
                                expanded_visuals,
                                visual_inputs,
                                visual_state,
                                batch_notices=False,
                                affine_mesh_xform=True,
                            )
                            t_hid = monotonic()
                            sim.render()
                            if is_reload_warmup:
                                if len(CameraMounts.wrist_views(config.camera)) > 1:
                                    sleep(min(0.45, max(0.20, (monotonic() - t_hid) * 0.80)))
                                else:
                                    sleep(min(0.35, max(0.15, (monotonic() - t_hid) * 0.70)))
                scene_sync.apply_visuals(
                    stage,
                    raw_visuals,
                    visual_inputs,
                    visual_state,
                    batch_notices=not message.get("reset_history", False),
                    affine_mesh_xform=True,
                )
                visuals_applied = monotonic() if profiled else None
                camera.set_frame_processor_snapshots(message.get("frame_processors", ()))
                if wrist_indices:
                    camera.update_wrist(
                        {
                            view: [message["poses"][i] for i in indices]
                            for view, indices in wrist_indices.items()
                        }
                    )
                posed = monotonic() if profiled else None
                capture_timings = {} if profiled else None
                reset_history = message.get("reset_history", False)
                if message["warmup"] or reset_history:
                    omni.usd.get_context().reset_renderer_accumulation()
                if message["warmup"] or reset_history:
                    is_pathtracing = (config.rendering.settings.get("carb_settings") or {}).get(
                        "/rtx/rendermode"
                    ) == "PathTracing"
                    if reset_history and message["warmup"] and not is_pathtracing:
                        # After a mid-episode USD reload + render-product recreate, newly swapped
                        # assets trigger multi-frame async MDL/SPIR-V/BVH compilation. Pump
                        # sim.render() using CPU-speed-adaptive limits while yielding enough GPU
                        # headroom so live sibling workers never stall past image age limits.
                        if material_only_reload:
                            min_passes, max_passes, required_quiet = 2, 10, 2
                            material_only_reload = False
                        else:
                            min_passes, max_passes, required_quiet = 6, 20, 3
                        _, render_limit, cpu_limit = cls._pump_reload_warmup(
                            sim,
                            mark_startup,
                            baseline_render_s=baseline_render_s,
                            baseline_cpu_s=baseline_cpu_s,
                            min_passes=min_passes,
                            max_passes=max_passes,
                            required_quiet=required_quiet,
                        )
                    else:
                        passes = (31 if is_pathtracing else 1) if reset_history else 29
                        tail_render, tail_cpu = [], []
                        for pass_index in range(passes):
                            if pass_index % 5 == 0:
                                mark_startup(f"warmup render {pass_index + 1}/{passes} started")
                            t_render = monotonic()
                            t_cpu = process_time()
                            sim.render()
                            if not reset_history and pass_index >= passes - 5:
                                tail_render.append(monotonic() - t_render)
                                tail_cpu.append(process_time() - t_cpu)
                            if reset_history:
                                sleep(0.020)
                        if tail_render:
                            baseline_render_s = float(np.median(tail_render))
                            baseline_cpu_s = float(np.median(tail_cpu))
                        if not reset_history and message["warmup"] and not is_pathtracing:
                            _, render_limit, cpu_limit = cls._pump_reload_warmup(
                                sim,
                                mark_startup,
                                baseline_render_s=baseline_render_s,
                                baseline_cpu_s=baseline_cpu_s,
                                min_passes=2,
                                max_passes=12,
                                required_quiet=2,
                                label="startup quiet check",
                            )
                        else:
                            render_limit, cpu_limit = cls._reload_warmup_limits(
                                baseline_render_s, baseline_cpu_s
                            )
                    mark_startup("final warmup capture started")
                    t_cap = monotonic()
                    t_cap_cpu = process_time()
                    cls._capture(sim, camera)
                    if message["warmup"] and not is_pathtracing:
                        for _ in range(2):
                            if (
                                monotonic() - t_cap <= render_limit
                                and process_time() - t_cap_cpu <= cpu_limit
                            ):
                                break
                            sleep(
                                0.05 if len(CameraMounts.wrist_views(config.camera)) > 1 else 0.06
                            )
                            t_cap = monotonic()
                            t_cap_cpu = process_time()
                            cls._capture(sim, camera)
                    if not reset_history:
                        cls._capture(sim, camera, schedule=True)
                    mark_startup("final warmup capture returned")
                    if depths is not None and not all(
                        np.any(np.isfinite(view) & (view > 0)) for view in depths[index]
                    ):
                        raise RuntimeError("renderer warmup produced an empty depth view")
                else:
                    cls._capture(
                        sim,
                        camera,
                        timings=capture_timings,
                        schedule=True,
                        snapshot_s=message["snapshot_s"],
                    )
                if message["warmup"] and not reset_history:
                    if not scene_frozen:
                        # The visual scene lives until this worker exits. Keep its large
                        # object graph out of timed cyclic-GC scans; new objects still
                        # participate in normal collection and reference counting.
                        gc.collect()
                        gc.freeze()
                        scene_frozen = True
                rendered = monotonic()
                cameras = camera.frame_metadata(
                    external_poses, wrist_indices, message["poses"], profiled=profiled
                )
                if message["warmup"] and not reset_history:
                    log.flush()
                    mark_startup("first frame ready")
                connection.send(
                    dict(
                        type="frame",
                        frame_id=message["frame_id"],
                        buffer=index,
                        sim_time_s=message["sim_time_s"],
                        snapshot_s=message["snapshot_s"],
                        started_s=started,
                        rendered_s=rendered,
                        finished_s=monotonic(),
                        warmup=message["warmup"],
                        cameras=cameras,
                        **(
                            {
                                "posed_s": posed,
                                "poses_applied_s": poses_applied,
                                "visuals_applied_s": visuals_applied,
                                "capture_timings_s": {
                                    name: values[0] for name, values in capture_timings.items()
                                },
                            }
                            if profiled
                            else {}
                        ),
                    )
                )
        except EOFError:
            pass
        except BaseException as exc:
            traceback.print_exc()
            try:
                connection.send(dict(type="error", error=repr(exc)))
            except (OSError, EOFError):
                pass
        finally:
            try:
                if scene_frozen:
                    gc.unfreeze()
                connection.close()
                log.flush()
                if session is not None:
                    session.close()
            finally:
                if parent_pid is not None and os.getppid() != parent_pid:
                    FrameStorage.cleanup_transient_dir(FrameStorage.locate(output_path))
                if watchdog_stop is not None:
                    watchdog_stop.set()
