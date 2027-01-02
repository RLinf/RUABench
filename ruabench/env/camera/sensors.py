"""Camera sensor construction, capture, and tiled image reads."""

import copy
import math
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, perf_counter, process_time, thread_time

import numpy as np

from ruabench.env.camera.mounts import CameraMounts, WristCameraMounts


class CameraManager(WristCameraMounts):
    """Configure sensors and read pixels and poses for each view."""

    def __init__(self, config, *, submission_phase_s=None):
        self.config = config
        self.submission_phase_s = CameraMounts.validate_render_phase(
            submission_phase_s, config.frequency_hz
        )
        self.camera = None
        self.wrist_camera = None
        self.wrist_sensors = {}
        self.grouped_views = ()
        self.grouped_prim_paths = ()
        self.wrist_frame = None
        self.depth_frame = self.wrist_depth_frame = None
        self.wrist_poses = None
        self.wrist_poses_by_view = {}
        self.source_camera = {}
        self.warmup_render_count = 0
        self.recording_warmup_report = None
        self.batch = False
        self.batch_ready = False
        self.batch_poses = ()
        self._copy_pool = None
        self._frame_processors = ()
        self._processor_specs = ()

    @property
    def data(self):
        return {"camera": self.source_camera}

    @data.setter
    def data(self, value):
        self.source_camera = value["camera"]

    def set_camera_pose(self, camera, device, *, view="source"):
        import torch

        pose = self.camera_pose(view)
        camera.set_world_poses(
            torch.as_tensor([pose["position_m"]], device=device),
            torch.as_tensor([pose["orientation_wxyz"]], device=device),
            convention="opengl",
        )

    def build(self, source_camera):
        if not self.config.enabled:
            return
        from isaaclab.sensors.camera import Camera, CameraCfg

        self.source_camera = source_camera
        external_path = "/World/AgentView" if self.config.view == "agent" else "/World/Camera"
        self.camera = Camera(
            CameraCfg(
                prim_path=external_path,
                update_period=0,
                height=self.config.height,
                width=self.config.width,
                data_types=self.data_types,
                spawn=self._camera_cfg(),
            )
        )
        for view in CameraMounts.wrist_views(self.config):
            self.wrist_sensors[view] = Camera(
                CameraCfg(
                    prim_path="/World/" + CameraMounts.wrist_prim_name(view),
                    update_period=0,
                    height=self.config.height,
                    width=self.config.width,
                    data_types=self.data_types,
                    spawn=self._camera_cfg(wrist_view=view),
                    update_latest_camera_pose=True,
                )
            )
        self.wrist_camera = (
            self.wrist_sensors.get(CameraMounts.primary_wrist_view(self.config))
            or next(iter(self.wrist_sensors.values()), None)
            if self.wrist_sensors
            else None
        )

    @property
    def data_types(self):
        return (
            ["rgb", "distance_to_image_plane"] if getattr(self.config, "depth", False) else ["rgb"]
        )

    @property
    def wrist_enabled(self):
        wrist = getattr(self.config, "wrist", None)
        return bool(wrist and wrist.enabled and self.config.enabled)

    def spawn_batch(self, poses):
        """Create camera USD in the physics scene for reuse in the exported render scene."""
        self.source_camera = poses[0]
        camera_cfg = self._camera_cfg()
        wrist_configs = {
            view: self._camera_cfg(wrist_view=view)
            for view in CameraMounts.wrist_views(self.config)
        }
        for index, pose in enumerate(poses):
            camera_cfg.func(
                f"/World/envs/env_{index}/Camera",
                camera_cfg,
                translation=pose["position"],
                orientation=pose["orientation"],
            )

            for view, wrist_cfg in wrist_configs.items():
                wrist_cfg.func(
                    f"/World/envs/env_{index}/" + CameraMounts.wrist_prim_name(view),
                    wrist_cfg,
                )

    def build_batch(self, poses, *, group_rgbd_views=False):
        """Batch environments per view so RTX uses the correct optics for both views."""
        from isaaclab.sensors import TiledCameraCfg

        self.batch = True
        self.source_camera = poses[0]
        self.batch_poses = poses
        paths = {"external": "/World/envs/env_.*/Camera"}
        self.grouped_views = ()
        self.grouped_prim_paths = ()
        if self.wrist_enabled:
            import omni.usd

            stage = omni.usd.get_context().get_stage()
            digits = len(str(len(poses) - 1))
            can_group = group_rgbd_views and CameraMounts.can_group_rgbd_views(
                self.config, len(poses)
            )
            grouped_paths = []
            for view, source in (
                ("external", "Camera"),
                *(
                    (v, CameraMounts.wrist_prim_name(v))
                    for v in CameraMounts.wrist_views(self.config)
                ),
            ):
                for index in range(len(poses)):
                    # Padded references keep SDK discovery in numeric environment order.
                    prim = stage.DefinePrim(
                        f"/World/RenderViews/{view}/env_{index:0{digits}d}/Camera",
                        "Camera",
                    )
                    prim.GetReferences().AddInternalReference(f"/World/envs/env_{index}/{source}")
                    if can_group:
                        tile_path = f"/World/RenderViews/Tiles/tile_{len(grouped_paths):03d}/Camera"
                        tile = stage.DefinePrim(tile_path, "Camera")
                        tile.GetReferences().AddInternalReference(
                            f"/World/envs/env_{index}/{source}"
                        )
                        grouped_paths.append(tile_path)
            paths = {
                view: f"/World/RenderViews/{view}/env_.*/Camera"
                for view in ("external", *CameraMounts.wrist_views(self.config))
            }
            if can_group:
                self.grouped_views = tuple(paths)
                self.grouped_prim_paths = tuple(grouped_paths)
                paths = {"external": "/World/RenderViews/Tiles/tile_.*/Camera"}
        self._copy_pool = ThreadPoolExecutor(
            max_workers=CameraMounts.COPY_WORKERS,
            thread_name_prefix="RUABenchImageCopy",
        )
        for view, path in paths.items():
            sensor = self._create_tiled_camera(
                TiledCameraCfg(
                    prim_path=path,
                    update_period=0,
                    height=self.config.height,
                    width=self.config.width,
                    data_types=self.data_types,
                    spawn=None,
                    update_latest_camera_pose=view != "external" or bool(self.grouped_views),
                )
            )
            sensor._copy_pool = self._copy_pool
            if view == "external":
                self.camera = sensor
            else:
                self.wrist_sensors[view] = sensor
        self.wrist_camera = (
            self.camera
            if self.grouped_views
            else (
                self.wrist_sensors.get(CameraMounts.primary_wrist_view(self.config))
                or next(iter(self.wrist_sensors.values()), None)
                if self.wrist_sensors
                else None
            )
        )

    def view_sensor(self, view):
        return self.camera if view == "external" or self.grouped_views else self.wrist_sensors[view]

    def view_rows(self, view):
        if not self.grouped_views:
            return slice(None)
        count = len(self.batch_poses)
        start = self.grouped_views.index(view) * count
        return slice(start, start + count)

    def _view_tensor(self, view, channel):
        return self._slice_view(view, self.view_sensor(view).data.output[channel])

    def _slice_view(self, view, data):
        return data[self.view_rows(view)] if self.grouped_views else data

    def frame_metadata(self, external_poses, wrist_indices, poses, *, profiled):
        """Read extrinsics from the same view batch that produced these pixels."""
        cameras = {"external": {"poses": external_poses}}
        for view in CameraMounts.wrist_views(self.config):
            cameras[view] = {"poses": self.wrist_poses_by_view[view]}
        if profiled:
            cameras["external"]["sensor_frames"] = (
                self._slice_view("external", self.camera.frame).cpu().tolist()
            )
            for view in CameraMounts.wrist_views(self.config):
                wrist = self.view_sensor(view)
                cameras[view].update(
                    parent_poses=[poses[i] for i in wrist_indices[view]],
                    sensor_frames=self._slice_view(view, wrist.frame).cpu().tolist(),
                    actual_positions=self._slice_view(view, wrist.data.pos_w).cpu().tolist(),
                    actual_orientations=CameraMounts.world_to_opengl(
                        self._slice_view(view, wrist.data.quat_w_world).cpu().numpy()
                    ),
                )
        return cameras

    def view_optics(self, view):
        prims = self.view_sensor(view)._sensor_prims[self.view_rows(view)]
        return [
            {
                "projection": prim.GetProjectionAttr().Get(),
                "focal_length": prim.GetFocalLengthAttr().Get(),
                "horizontal_aperture": prim.GetHorizontalApertureAttr().Get(),
                "vertical_aperture": prim.GetVerticalApertureAttr().Get(),
                "clipping_range": list(prim.GetClippingRangeAttr().Get()),
            }
            for prim in prims
        ]

    def initialize(self, device):
        """Set initial sensor poses before the owner renders the first frame."""
        if self.camera is None:
            return
        import torch

        if self.batch:
            self.camera.set_world_poses(
                torch.tensor([p["position"] for p in self.batch_poses], device=device),
                torch.tensor([p["orientation"] for p in self.batch_poses], device=device),
                convention="opengl",
                env_ids=list(range(len(self.batch_poses))),
            )
        else:
            self.set_camera_pose(self.camera, device, view=self.config.view)

    def set_frame_processors(self, processors):
        """Register optional processors with attach, process and close lifecycle methods."""
        if (
            processors
            and self.grouped_views
            and any(not getattr(p, "supports_grouped_rgbd_views", False) for p in processors)
        ):
            raise RuntimeError("per-product frame processors require separate camera products")
        self._close_frame_processors()
        self._frame_processors = tuple(processors)
        if not self._frame_processors:
            return
        render_products = {"batch" if self.batch else "main": self.camera.render_product_paths}
        for view, sensor in self.wrist_sensors.items():
            render_products[view + "_batch" if self.batch else view] = sensor.render_product_paths
        for processor in self._frame_processors:
            processor.attach(render_products)

    def set_frame_processor_snapshots(self, snapshots):
        """Restore trusted task-owned processors and state from this render snapshot.

        Constructors run only when the processor topology changes. State updates
        precede capture, so queued frames cannot pick up a later physics value.
        """
        from importlib import import_module

        specs = tuple((item["factory"], item["config"]) for item in snapshots)
        if specs != self._processor_specs:
            processors = []
            for factory, config in specs:
                module, name = factory.split(":")
                processors.append(getattr(import_module(module), name)(**config))
            self.set_frame_processors(processors)
            self._processor_specs = copy.deepcopy(specs)
        for processor, item in zip(self._frame_processors, snapshots):
            processor.update_state(item["state"])

    def _close_frame_processors(self):
        for processor in self._frame_processors:
            processor.close()
        self._frame_processors = ()
        self._processor_specs = ()

    def begin_capture(self, timings=None):
        self.capture_started_s = monotonic()
        if timings is not None:
            self._render_start = perf_counter(), thread_time(), process_time()

    def read(self, timings=None, *, schedule_wait=0.0, retry=None):
        """Read the current render products without stepping physics or drawing another frame."""
        if timings is not None:
            started, thread_started, process_started = self._render_start
            rendered = perf_counter()
            self.render_cpu_times = {
                "render_thread_cpu": thread_time() - thread_started,
                "render_process_cpu": process_time() - process_started,
                "render_schedule_wait": schedule_wait,
            }
        pixels, updated = self.read_pixels(timed=timings is not None)
        if self.batch:
            # Batch buffers are borrowed until the next capture; requests take ownership.
            frame = pixels[:, :, :, :3]
        else:
            pixels = pixels[:, :, :3]
            if retry is not None and not CameraMounts.rgb_has_variation(pixels):
                pixels = retry()
            frame = pixels.copy()
        if self._frame_processors:
            views = [("batch" if self.batch else "main", frame)]
            for name, sensor in self.wrist_sensors.items():
                rgb = sensor.data.output["rgb"].cpu().numpy()[..., :3]
                views.append(
                    (name + "_batch" if self.batch else name, rgb if self.batch else rgb[0])
                )
            for view, rgb in views:
                if rgb is not None:
                    for processor in self._frame_processors:
                        processor.process(view, rgb)
        if timings is not None:
            for name, elapsed in (
                ("render", rendered - started),
                ("camera_update", updated - rendered),
                ("readback", perf_counter() - updated),
            ):
                timings.setdefault(name, []).append(elapsed)
        if timings is not None:
            for name, elapsed in getattr(self, "render_cpu_times", {}).items():
                timings.setdefault(name, []).append(elapsed)
        self.capture_finished_s = monotonic()
        if self.batch_ready and any(not CameraMounts.rgb_has_variation(item) for item in frame):
            raise RuntimeError("tiled camera returned a blank frame during the timed episode")
        return frame

    def set_output_buffer(self, buffer, depth_buffer=None):
        """Write the next batch directly into a free shared slot owned by the renderer."""
        import torch

        count = len(self.batch_poses)
        for index, sensor in enumerate((self.camera, *self.wrist_sensors.values())):
            if sensor is None:
                continue
            rows = slice(None) if self.grouped_views else slice(index * count, (index + 1) * count)
            sensor._rgb_buffer = buffer[rows]
            rgba = torch.from_numpy(sensor._rgb_buffer)
            sensor._data.output["rgba"] = rgba
            sensor._data.output["rgb"] = rgba[..., :3]
            if depth_buffer is not None:
                sensor._depth_buffer = depth_buffer[rows, ..., None]
                sensor._data.output["distance_to_image_plane"] = torch.from_numpy(
                    sensor._depth_buffer
                )

    def close(self):
        self._close_frame_processors()
        if self._copy_pool is not None:
            self._copy_pool.shutdown(wait=True)
            self._copy_pool = None
        self.camera = self.wrist_camera = None
        self.wrist_sensors.clear()
        self.wrist_frame = None
        self.depth_frame = self.wrist_depth_frame = None

    def camera_pose(self, view="source"):
        source = self.source_camera
        if view == "near":
            position = [0.67, -0.76, 1.405]
        elif view in {"source", "agent"}:
            position = self.config.position_m or source["position"]
        else:
            raise ValueError(f"Unknown camera view: {view}")
        return {
            "position_m": list(position),
            "orientation_wxyz": list(self.config.orientation_wxyz or source["orientation"]),
            "convention": "opengl",
            "vertical_fov_degrees": self.config.vertical_fov_degrees or source["fovy"],
        }

    def _camera_cfg(self, *, wrist_view=None):
        import isaaclab.sim as sim_utils

        # Preserve vertical FOV at the configured image aspect ratio.
        focal = 24.0
        mount = CameraMounts.wrist_mount(self.config, wrist_view) if wrist_view else None
        fov = (
            mount["vertical_fov_degrees"]
            if mount is not None
            else self.config.vertical_fov_degrees or self.source_camera["fovy"]
        )
        vertical = 2 * focal * math.tan(math.radians(fov) / 2)
        return sim_utils.PinholeCameraCfg(
            focal_length=focal,
            horizontal_aperture=vertical * self.config.width / self.config.height,
            vertical_aperture=vertical,
            clipping_range=(
                tuple(mount.get("clipping_range_m", (0.01, 100.0)))
                if mount is not None
                else (0.01, 100.0)
            ),
        )

    def read_pixels(self, *, timed=False):
        """Refresh camera tensors once, after the owning scene has rendered."""
        self.camera.update(0.0, force_recompute=True)
        for sensor in self.wrist_sensors.values():
            sensor.update(0.0, force_recompute=True)
        primary_wrist = (
            CameraMounts.primary_wrist_view(self.config) if self.wrist_camera is not None else None
        )
        if "distance_to_image_plane" in self.data_types:
            depth = self._view_tensor("external", "distance_to_image_plane").cpu().numpy()[..., 0]
            self.depth_frame = depth if self.batch else depth[0].copy()
            if self.wrist_camera is not None:
                wrist_depth = (
                    self._slice_view(
                        primary_wrist,
                        self.wrist_camera.data.output["distance_to_image_plane"],
                    )
                    .cpu()
                    .numpy()[..., 0]
                )
                self.wrist_depth_frame = wrist_depth if self.batch else wrist_depth[0].copy()
        updated = perf_counter() if timed else 0.0
        if self.wrist_camera is not None:
            wrist = (
                self._slice_view(primary_wrist, self.wrist_camera.data.output["rgb"])
                .cpu()
                .numpy()[..., :3]
            )
            self.wrist_frame = wrist if self.batch else wrist[0].copy()
        pixels = self._view_tensor("external", "rgb")
        if not self.batch:
            pixels = pixels[0]
        return pixels.cpu().numpy(), updated

    @staticmethod
    def _create_tiled_camera(cfg):
        """Copy RGB and optional metric depth into CPU buffers without modifying the shared SDK."""

        from isaaclab.sensors import TiledCamera

        class CpuImageTiledCamera(TiledCamera):
            _copy_pool = None

            def initialize_without_playing(self):
                """Initialize the visual sensor before any PhysX timeline event."""
                if not self.is_initialized:
                    self._initialize_impl()
                    self._is_initialized = True

            def _initialize_impl(self):
                super()._initialize_impl()
                import omni.replicator.core as rep
                import torch

                # Keep CPU pose handling; read image tiles on the selected render GPU.
                device = f"cuda:{torch.cuda.current_device()}"
                self.readback_device = device
                self._tile_buffers = {}
                # Isaac Lab retains only the path; recover the product created above.
                self._render_product = self._tiled_render_product(force_new=False)
                for name, annotator in list(self._annotators.items()):
                    annotator.detach(self._render_product_paths)
                    anno_name = (
                        "rgb"
                        if name == "rgba"
                        else ("distance_to_image_plane" if name == "depth" else name)
                    )
                    replacement = rep.AnnotatorRegistry.get_annotator(
                        anno_name, device=device, do_array_copy=False
                    )
                    replacement.attach(self._render_product_paths)
                    self._annotators[name] = replacement

            def _tiled_render_product(self, *, force_new):
                import omni.replicator.core as rep

                return rep.create.render_product_tiled(
                    cameras=[str(camera.GetPath()) for camera in self._sensor_prims],
                    tile_resolution=(self.cfg.width, self.cfg.height),
                    force_new=force_new,
                )

            @staticmethod
            def _sanitize_synthetic_data(rp_paths=()):
                try:
                    from omni.syntheticdata import SyntheticData

                    sd = SyntheticData.Get()
                except Exception:
                    return
                rp_prefixes = tuple(
                    f"/{str(rp).rstrip('/').rsplit('/', 1)[-1]}_" for rp in rp_paths if rp
                )
                graph_nodes = getattr(sd, "_graphNodes", None)
                has_graph_nodes = isinstance(graph_nodes, dict)
                if has_graph_nodes:
                    for npath, gnode in list(graph_nodes.items()):
                        drop = any(pref in npath for pref in rp_prefixes)
                        if not drop:
                            try:
                                drop = (not gnode.is_valid()) or (gnode.get_attributes() is None)
                            except Exception:
                                drop = True
                        if drop:
                            graph_nodes.pop(npath, None)
                            try:
                                gnode.get_graph().destroy_node(npath, True)
                            except Exception:
                                pass
                activated = getattr(sd, "_activatedNodePaths", None)
                if has_graph_nodes and isinstance(activated, list):
                    for npath in list(activated):
                        if npath not in graph_nodes or any(pref in npath for pref in rp_prefixes):
                            try:
                                activated.remove(npath)
                            except ValueError:
                                pass
                rp_vars = getattr(sd, "_render_product_var_activations", None)
                if isinstance(rp_vars, dict):
                    for rp in rp_paths:
                        rp_vars.pop(rp, None)

            def detach_render_product(self):
                """Detach annotators and destroy product before stage root replacement."""
                rp_paths = tuple(getattr(self, "_render_product_paths", ()) or ())
                self._sanitize_synthetic_data()
                if rp_paths:
                    for annotator in self._annotators.values():
                        try:
                            annotator.detach(self._render_product_paths)
                        except Exception:
                            pass
                if getattr(self, "_render_product", None) is not None:
                    try:
                        self._render_product.destroy()
                    except Exception:
                        pass
                    self._render_product = None
                self._render_product_paths = []
                self._sanitize_synthetic_data(rp_paths)

            def attach_render_product(self):
                """Create a new tiled RTX product after the detached stage was flushed."""
                import omni.replicator.core as rep

                self._sanitize_synthetic_data()
                self._render_product = self._tiled_render_product(force_new=True)
                self._render_product_paths = [self._render_product.path]
                for name in list(self._annotators):
                    anno_name = (
                        "rgb"
                        if name == "rgba"
                        else ("distance_to_image_plane" if name == "depth" else name)
                    )
                    replacement = rep.AnnotatorRegistry.get_annotator(
                        anno_name,
                        device=self.readback_device,
                        do_array_copy=False,
                    )
                    replacement._render_products = []
                    replacement.attach(self._render_product_paths)
                    self._annotators[name] = replacement

            def _copy_tiles(self, raw, output):
                import torch
                import warp as wp

                if isinstance(raw, np.ndarray):
                    CameraMounts.copy_tiles(
                        raw, output, self._tiling_grid_shape()[0], executor=self._copy_pool
                    )
                    return
                tensor = wp.to_torch(raw)
                count, height, width, channels = output.shape
                columns = self._tiling_grid_shape()[0]
                rows = (count + columns - 1) // columns
                shape = (rows, columns, height, width, tensor.shape[-1] if tensor.ndim == 3 else 1)
                if columns == 1 and tensor.is_contiguous() and shape[-1] == channels:
                    # A vertical strip is already in camera order. Complete the host copy
                    # before the annotator can recycle its borrowed GPU buffer.
                    wp.synchronize_device(raw.device)
                    torch.from_numpy(output).copy_(tensor.view(output.shape))
                    return
                key = (shape, tensor.dtype, tensor.device)
                if not hasattr(self, "_tile_buffers"):
                    self._tile_buffers = {}
                if key not in self._tile_buffers:
                    self._tile_buffers[key] = torch.empty(
                        shape, dtype=tensor.dtype, device=tensor.device
                    )
                tiles = self._tile_buffers[key]
                wp.synchronize_device(raw.device)
                tiles.copy_(
                    tensor.reshape(rows, height, columns, width, shape[-1]).permute(0, 2, 1, 3, 4)
                )
                torch.from_numpy(output).copy_(
                    tiles.reshape(-1, height, width, shape[-1])[:count, ..., :channels]
                )

            def _update_buffers_impl(self, env_ids):
                import torch

                self._frame[env_ids] += 1
                if self.cfg.update_latest_camera_pose:
                    self._update_poses(env_ids)
                raw = self._annotators["rgba"].get_data()
                if isinstance(raw, dict):
                    self._data.info["rgb"] = raw["info"]
                    raw = raw["data"]
                source = raw
                src_shape = getattr(source, "shape", ())
                if len(src_shape) < 3 or 0 in src_shape:
                    shape = (self._view.count, self.cfg.height, self.cfg.width, 4)
                    if getattr(self, "_rgb_buffer", None) is None:
                        self._rgb_buffer = np.zeros(shape, dtype=np.uint8)
                        self._data.output["rgb"] = torch.from_numpy(self._rgb_buffer)[..., :3]
                    else:
                        self._rgb_buffer.fill(0)
                    if "distance_to_image_plane" in self._annotators:
                        if getattr(self, "_depth_buffer", None) is None:
                            self._depth_buffer = np.zeros((*shape[:3], 1), dtype=np.float32)
                            self._data.output["distance_to_image_plane"] = torch.from_numpy(
                                self._depth_buffer
                            )
                        else:
                            self._depth_buffer.fill(0.0)
                    return
                shape = (self._view.count, self.cfg.height, self.cfg.width, source.shape[-1])
                if getattr(self, "_rgb_buffer", None) is None:
                    self._rgb_buffer = np.empty(shape, dtype=np.uint8)
                    self._data.output["rgb"] = torch.from_numpy(self._rgb_buffer)[..., :3]
                self._copy_tiles(source, self._rgb_buffer)
                if "distance_to_image_plane" in self._annotators:
                    raw_depth = self._annotators["distance_to_image_plane"].get_data()
                    if isinstance(raw_depth, dict):
                        raw_depth = raw_depth["data"]
                    d_shape = getattr(raw_depth, "shape", ())
                    if len(d_shape) < 2 or 0 in d_shape:
                        if getattr(self, "_depth_buffer", None) is None:
                            self._depth_buffer = np.zeros((*shape[:3], 1), dtype=np.float32)
                            self._data.output["distance_to_image_plane"] = torch.from_numpy(
                                self._depth_buffer
                            )
                        else:
                            self._depth_buffer.fill(0.0)
                        return
                    depth = raw_depth
                    depth = depth.reshape((depth.shape[0], depth.shape[1], 1))
                    if getattr(self, "_depth_buffer", None) is None:
                        self._depth_buffer = np.empty((*shape[:3], 1), dtype=np.float32)
                        self._data.output["distance_to_image_plane"] = torch.from_numpy(
                            self._depth_buffer
                        )
                    self._copy_tiles(depth, self._depth_buffer)

        return CpuImageTiledCamera(cfg)
