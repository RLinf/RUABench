"""Camera creation and capture; an independent renderer synchronizes scene poses and manages three
shared image batches."""

import copy
import faulthandler
import gc
import json
import math
import multiprocessing as mp
import os
import pickle
import queue
import shutil
import signal
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from pathlib import Path
from time import monotonic, perf_counter, process_time, sleep, thread_time

import cv2
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from rbench.runtime.realtime_guard import RealtimeOverrun
from rbench.runtime.resources import FrameStorage
from rbench.runtime.resources import fd_readiness as _fd_readiness


class CameraUtils:
    """Camera orientation and image processing without SDK state."""

    @staticmethod
    def validate_render_phase(phase_s, frequency_hz):
        """Validate an optional SDK submission offset within one camera period."""
        if phase_s is None:
            return None
        if (
            type(phase_s) not in (int, float)
            or not math.isfinite(phase_s)
            or frequency_hz <= 0
            or not 0 <= phase_s < 1 / frequency_hz
        ):
            raise ValueError(
                "rendering.submission_phase_s must be finite and within one camera period"
            )
        return float(phase_s)

    @staticmethod
    def apply_visuals(
        stage, visuals, visual_inputs, visual_state, *, batch_notices=False, affine_mesh_xform=False
    ):
        """Apply initialized scalar changes together; author structural changes individually."""
        from pxr import Gf, Sdf, UsdGeom

        from rbench.env.scene.objects import SceneObject
        from rbench.env.scene.scene_types import VisualCommand

        scalar_fields = (
            "color",
            "scale",
            "translation",
            "opacity",
            "orientation_wxyz",
            "emissive_color",
            "roughness",
        )
        structural_fields = ("material_mode", "mesh_points", "mesh_uvs", "mesh_colors")
        material_keys = ("material_mode", "texture_path", "material_filters")
        expanded = []
        for path, part, values in visuals:
            if affine_mesh_xform and part and "digit" in part and values.get("opacity") is not None:
                full_path = path + "/" + part
                prim = stage.GetPrimAtPath(full_path)
                if prim:
                    v_in = visual_inputs.setdefault(path, {})
                    d_key = (part, "_digit_base_tr")
                    base_tr = v_in.get(d_key)
                    if base_tr is None:
                        xf = UsdGeom.Xformable(prim)
                        existing_ops = list(xf.GetOrderedXformOps())
                        t_op = next(
                            (
                                op
                                for op in existing_ops
                                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
                            ),
                            None,
                        )
                        if t_op is not None and t_op.Get() is not None:
                            raw_tr = t_op.Get()
                            base_tr = (float(raw_tr[0]), float(raw_tr[1]), float(raw_tr[2]))
                        else:
                            if t_op is None:
                                SceneObject._remember_visual_property(
                                    stage, v_in, prim, "xformOpOrder"
                                )
                                SceneObject._remember_visual_property(
                                    stage, v_in, prim, "xformOp:translate"
                                )
                                t_op = xf.AddTranslateOp()
                                t_vec = (
                                    Gf.Vec3d
                                    if t_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                                    else Gf.Vec3f
                                )
                                xf.SetXformOpOrder([t_op, *existing_ops])
                                t_op.Set(t_vec(0.0, 0.0, -50.0))
                                if (
                                    xf.GetLocalTransformation().Transform(Gf.Vec3d(0.0, 0.0, 0.0))[
                                        2
                                    ]
                                    > -10.0
                                ):
                                    xf.SetXformOpOrder([*existing_ops, t_op])
                                t_op.Set(t_vec(0.0, 0.0, 0.0))
                                v_in.get(("xform_ops", ""), {}).pop(part, None)
                            base_tr = (0.0, 0.0, 0.0)
                        v_in[d_key] = base_tr
                    init_key = (part, "_digit_init")
                    first_digit = not v_in.get(init_key, False)
                    v_in[init_key] = True
                    on_seg = float(values["opacity"]) > 0.5
                    values = {
                        **values,
                        "opacity": 1.0 if first_digit else None,
                        "translation": base_tr if on_seg else (0.0, 0.0, -50.0),
                    }
            mp = values.get("mesh_points")
            if affine_mesh_xform and mp is not None:
                tr_chk = values.get("translation")
                if tr_chk is not None and len(tr_chk) == 3 and tr_chk[2] < -10.0:
                    values = {**values, "mesh_points": None}
                    mp = None
            if affine_mesh_xform and mp is not None and len(mp) >= 3:
                full_path = path + ("/" + part if part else "")
                prim = stage.GetPrimAtPath(full_path)
                if prim and prim.IsA(UsdGeom.Mesh):
                    v_in = visual_inputs.setdefault(path, {})
                    src_key = (part, "_affine_src_pts")
                    src_pts = v_in.get(src_key)
                    if src_pts is None:
                        raw_src = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                        if raw_src and len(raw_src) == len(mp):
                            src_pts = np.asarray(raw_src, dtype=np.float64)
                            v_in[src_key] = src_pts
                    if src_pts is not None and len(src_pts) == len(mp):
                        new_pts = np.asarray(mp, dtype=np.float64)
                        src_span = np.ptp(src_pts, axis=0)
                        new_span = np.ptp(new_pts, axis=0)
                        sc = np.where(src_span > 1e-9, new_span / src_span, 1.0)
                        tr = new_pts[0] - sc * src_pts[0]
                        if float(np.max(np.abs(new_pts - (src_pts * sc + tr)))) < 1e-4:
                            ord_key = (part, "_affine_order_ready")
                            if not v_in.get(ord_key):
                                SceneObject._remember_visual_property(
                                    stage, v_in, prim, "xformOpOrder"
                                )
                                xf = UsdGeom.Xformable(prim)
                                ops_map = {op.GetOpType(): op for op in xf.GetOrderedXformOps()}
                                s_op = ops_map.get(UsdGeom.XformOp.TypeScale) or xf.AddScaleOp()
                                t_op = (
                                    ops_map.get(UsdGeom.XformOp.TypeTranslate)
                                    or xf.AddTranslateOp()
                                )
                                s_vec = (
                                    Gf.Vec3d
                                    if s_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                                    else Gf.Vec3f
                                )
                                t_vec = (
                                    Gf.Vec3d
                                    if t_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                                    else Gf.Vec3f
                                )
                                xf.SetXformOpOrder([t_op, s_op])
                                s_op.Set(s_vec(1.0, 1.0, 0.5))
                                t_op.Set(t_vec(0.0, 0.0, 0.1))
                                test_z = xf.GetLocalTransformation().Transform(
                                    Gf.Vec3d(0.0, 0.0, 0.2)
                                )[2]
                                if abs(test_z - 0.2) > 1e-5:
                                    xf.SetXformOpOrder([s_op, t_op])
                                v_in.get(("xform_ops", ""), {}).pop(part, None)
                                v_in[ord_key] = True
                            if float(np.max(sc)) < 1e-3:
                                eff_sc = (0.05, 0.05, 0.05)
                                eff_tr = (0.0, 0.0, -50.0)
                            else:
                                sc_safe = np.maximum(sc, 0.02)
                                tr_safe = new_pts[0] - sc_safe * src_pts[0]
                                eff_sc = (float(sc_safe[0]), float(sc_safe[1]), float(sc_safe[2]))
                                eff_tr = (float(tr_safe[0]), float(tr_safe[1]), float(tr_safe[2]))
                            values = {
                                **values,
                                "scale": eff_sc,
                                "translation": eff_tr,
                                "mesh_points": None,
                            }
            if values.get("material_mode") is not None and any(
                k not in (*material_keys, "color") and v is not None for k, v in values.items()
            ):
                expanded.append(
                    (path, part, {k: values[k] for k in (*material_keys, "color") if k in values})
                )
                rest = {k: v for k, v in values.items() if k not in material_keys}
                if rest:
                    expanded.append((path, part, rest))
            else:
                expanded.append((path, part, values))
        block = None
        try:
            for path, part, values in expanded:
                key = (path, part)
                previous = visual_state.get(key, {})
                prepared = (
                    batch_notices
                    and bool(previous)
                    and all(values.get(name) is None for name in structural_fields)
                    and all(values.get(name) is None or name in previous for name in scalar_fields)
                )
                if not prepared and block is not None:
                    block.__exit__(None, None, None)
                    block = None
                if prepared and block is None:
                    block = Sdf.ChangeBlock()
                    block.__enter__()
                visual_state[key] = SceneObject.update_visual(
                    stage,
                    path,
                    VisualCommand(path, part, **values),
                    visual_inputs.setdefault(path, {}),
                    previous,
                )
        finally:
            if block is not None:
                block.__exit__(None, None, None)

    @staticmethod
    def apply_poses(transforms, poses, previous):
        """Write captured poses using the bindings owned by this renderer stage."""
        from pxr import Gf, Sdf

        with Sdf.ChangeBlock():
            for index, ((op, transform), pose) in enumerate(zip(transforms, poses)):
                pose = tuple(pose)
                if previous[index] == pose:
                    continue
                transform.SetRotation(Gf.Rotation(Gf.Quatd(pose[3], Gf.Vec3d(*pose[4:7]))))
                transform.SetTranslation(Gf.Vec3d(*pose[:3]))
                op.Set(transform.GetMatrix())
                previous[index] = pose

    @staticmethod
    def observation(rgba, depth=None):
        rgb = cv2.cvtColor(rgba.reshape(1, -1, 4), cv2.COLOR_RGBA2RGB)
        image = {"rgb": rgb.reshape(*rgba.shape[:-1], 3)}
        if depth is not None:
            depth = depth.copy()[..., None]
            valid = np.isfinite(depth) & (depth > 0)
            depth[~valid] = 0
            image.update(depth=depth, depth_valid=valid)
        return image

    COPY_WORKERS = 4

    @staticmethod
    def look_at_orientation(position, target, up=(0, 0, 1)):
        """Return a normalized wxyz quaternion: camera -Z forward and +Y up."""
        eye, aim, vertical = (np.asarray(v, dtype=float) for v in (position, target, up))
        if any(v.shape != (3,) or not np.isfinite(v).all() for v in (eye, aim, vertical)):
            raise ValueError("Camera position, target, and up must be finite xyz vectors")
        z = eye - aim
        z_norm = np.linalg.norm(z)
        if z_norm < 1e-9:
            raise ValueError("Camera position and target must differ")
        z /= z_norm
        x = np.cross(vertical, z)
        x_norm = np.linalg.norm(x)
        if x_norm < 1e-9:
            raise ValueError("Camera up must not be parallel to the viewing direction")
        x /= x_norm
        y = np.cross(z, x)
        m = np.column_stack((x, y, z))

        # SciPy returns xyzw by default; preserve wxyz and nonnegative w while supporting SciPy 1.11.
        q = Rotation.from_matrix(m).as_quat()[[3, 0, 1, 2]]
        return tuple(float(v) for v in (q if q[0] >= 0 else -q))

    @staticmethod
    def resolve_orientation(position, target, up, orientation=None):
        expected = CameraUtils.look_at_orientation(position, target, up)
        if orientation is None:
            return list(expected)
        q = np.asarray(orientation, dtype=float)
        if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
            raise ValueError("Camera orientation must be a finite nonzero wxyz quaternion")
        if abs(abs(np.dot(expected, q / np.linalg.norm(q))) - 1) > 1e-8:
            raise ValueError("Camera target and orientation disagree")
        return list(orientation)

    @staticmethod
    def mounted_poses(parent_poses, position, orientation):
        """Compose world-link and link-camera transforms (wxyz, OpenGL camera axes)."""
        if OmegaConf.is_list(position):
            position = list(position)
        if OmegaConf.is_list(orientation):
            orientation = list(orientation)
        parents = np.asarray(parent_poses, dtype=float).reshape(-1, 7)
        rotations = Rotation.from_quat(parents[:, [4, 5, 6, 3]])
        mount = Rotation.from_quat(np.asarray(orientation)[[1, 2, 3, 0]])
        positions = parents[:, :3] + rotations.apply(position)
        orientations = (rotations * mount).as_quat()[:, [3, 0, 1, 2]]
        return positions, orientations

    @staticmethod
    def world_to_opengl(orientations):
        """Convert CPU pose metadata from SDK world axes (+X forward, +Z up) to USD camera axes."""
        values = np.asarray(orientations)
        basis = Rotation.from_euler("XYZ", [math.pi / 2, -math.pi / 2, 0])
        converted = Rotation.from_quat(values[:, [1, 2, 3, 0]]) * basis
        return converted.as_quat()[:, [3, 0, 1, 2]].tolist()

    @staticmethod
    def copy_tiles(source, output, columns, *, executor=None):
        """Copy RGB(A) or scalar-depth tiles into owned, camera-ordered rows."""
        count, height, width, channels = output.shape
        if channels not in (1, 3, 4) or source.dtype != output.dtype or source.ndim != 3:
            raise ValueError("Image tiles require matching HWC buffers and compatible channels")
        if columns < 1:
            raise ValueError("tile columns must be positive")
        rows = (count + columns - 1) // columns
        if (
            source.shape != (rows * height, columns * width, source.shape[-1])
            or source.shape[-1] not in (1, 3, 4)
            or channels > source.shape[-1]
        ):
            raise ValueError("unexpected tiled image layout")
        block = (
            (count + CameraUtils.COPY_WORKERS - 1) // CameraUtils.COPY_WORKERS
            if executor
            else count
        )

        def copy_block(start):
            for index in range(start, min(start + block, count)):
                y, x = divmod(index, columns)
                np.copyto(
                    output[index],
                    source[y * height : (y + 1) * height, x * width : (x + 1) * width, :channels],
                )

        if executor:
            # NumPy releases the GIL for these disjoint copies. Join all blocks
            # before publishing the slot; no worker retains it after capture.
            list(executor.map(copy_block, range(0, count, block)))
        else:
            copy_block(0)

    @staticmethod
    def rgb_has_variation(frame):
        """Exact range test with early exit, avoiding slow reductions of strided RGB views."""
        # A positive range on a subset proves variation; otherwise inspect every pixel.
        sample = frame[::16, ::16, :3]
        if int(sample.max()) - int(sample.min()) >= 5:
            return True
        lower, upper = 255, 0
        for channel in range(3):
            values = frame[..., channel]
            lower = min(lower, int(values.min()))
            upper = max(upper, int(values.max()))
            if upper - lower >= 5:
                return True
        return False


class CameraManager:
    """Manage camera creation, warmup, capture, and shutdown."""

    def __init__(self, config, *, submission_phase_s=None):
        self.config = config
        self.submission_phase_s = CameraUtils.validate_render_phase(
            submission_phase_s, config.frequency_hz
        )
        self.camera = None
        self.wrist_camera = None
        self.wrist_frame = None
        self.depth_frame = self.wrist_depth_frame = None
        self.wrist_poses = None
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
        for attribute, path, wrist in (
            ("camera", external_path, False),
            ("wrist_camera", "/World/WristCamera", True),
        ):
            if wrist and not self.wrist_enabled:
                continue
            camera = Camera(
                CameraCfg(
                    prim_path=path,
                    update_period=0,
                    height=self.config.height,
                    width=self.config.width,
                    data_types=self.data_types,
                    spawn=self._camera_cfg(wrist=wrist),
                    update_latest_camera_pose=wrist,
                )
            )
            setattr(self, attribute, camera)

    @property
    def data_types(self):
        return (
            ["rgb", "distance_to_image_plane"] if getattr(self.config, "depth", False) else ["rgb"]
        )

    @property
    def wrist_enabled(self):
        wrist = getattr(self.config, "wrist", None)
        return bool(wrist and wrist.enabled and self.config.enabled)

    def update_wrist(self, parent_poses):
        """Use the same link snapshot as the rendered robot; never apply an environment offset twice."""
        if self.wrist_camera is None:
            return
        import torch

        wrist = self.config.wrist
        positions, orientations = CameraUtils.mounted_poses(
            parent_poses,
            wrist.position_m,
            wrist.orientation_wxyz,
        )
        self.wrist_camera.set_world_poses(
            torch.as_tensor(positions, device=self.wrist_camera.device, dtype=torch.float32),
            torch.as_tensor(orientations, device=self.wrist_camera.device, dtype=torch.float32),
            convention="opengl",
        )
        self.wrist_poses = np.column_stack((positions, orientations)).tolist()

    def sync_source_wrist_poses(self, parent_poses):
        """Expose the rendered mount pose in the source USD for task observers."""
        if not self.wrist_enabled:
            return
        import omni.usd
        from pxr import Gf, UsdGeom

        positions, orientations = CameraUtils.mounted_poses(
            parent_poses, self.config.wrist.position_m, self.config.wrist.orientation_wxyz
        )
        stage = omni.usd.get_context().get_stage()
        for index, (position, orientation) in enumerate(zip(positions, orientations)):
            prim = stage.GetPrimAtPath(f"/World/envs/env_{index}/WristCamera")
            xform = UsdGeom.Xformable(prim)
            ops = {op.GetOpType(): op for op in xform.GetOrderedXformOps()}
            translate = ops[UsdGeom.XformOp.TypeTranslate]
            rotate = ops[UsdGeom.XformOp.TypeOrient]
            vector = (
                Gf.Vec3d
                if translate.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                else Gf.Vec3f
            )
            quaternion = (
                Gf.Quatd if rotate.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Quatf
            )
            quaternion_vector = (
                Gf.Vec3d if rotate.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Vec3f
            )
            translate.Set(vector(*position))
            rotate.Set(quaternion(float(orientation[0]), quaternion_vector(*orientation[1:])))
            xform.SetResetXformStack(True)

    def spawn_batch(self, poses):
        """Create camera USD in the physics scene for reuse in the exported render scene."""
        self.source_camera = poses[0]
        camera_cfg = self._camera_cfg()
        wrist_cfg = self._camera_cfg(wrist=True) if self.wrist_enabled else None
        for index, pose in enumerate(poses):
            camera_cfg.func(
                f"/World/envs/env_{index}/Camera",
                camera_cfg,
                translation=pose["position"],
                orientation=pose["orientation"],
            )

            if wrist_cfg is not None:
                wrist_cfg.func(f"/World/envs/env_{index}/WristCamera", wrist_cfg)

    def build_batch(self, poses):
        """Batch environments per view so RTX uses the correct optics for both views."""
        from isaaclab.sensors import TiledCameraCfg

        self.batch = True
        self.source_camera = poses[0]
        self.batch_poses = poses
        paths = {"camera": "/World/envs/env_.*/Camera"}
        if self.wrist_enabled:
            import omni.usd

            stage = omni.usd.get_context().get_stage()
            digits = len(str(len(poses) - 1))
            for view, source in (("external", "Camera"), ("wrist", "WristCamera")):
                for index in range(len(poses)):
                    # Padded references keep SDK discovery in numeric environment order.
                    prim = stage.DefinePrim(
                        f"/World/RenderViews/{view}_{index:0{digits}d}/Camera",
                        "Camera",
                    )
                    prim.GetReferences().AddInternalReference(f"/World/envs/env_{index}/{source}")
            paths = {
                "camera": "/World/RenderViews/external_.*/Camera",
                "wrist_camera": "/World/RenderViews/wrist_.*/Camera",
            }
        self._copy_pool = ThreadPoolExecutor(
            max_workers=CameraUtils.COPY_WORKERS,
            thread_name_prefix="RBenchImageCopy",
        )
        for attribute, path in paths.items():
            sensor = self._create_tiled_camera(
                TiledCameraCfg(
                    prim_path=path,
                    update_period=0,
                    height=self.config.height,
                    width=self.config.width,
                    data_types=self.data_types,
                    spawn=None,
                    update_latest_camera_pose=attribute == "wrist_camera",
                )
            )
            sensor._copy_pool = self._copy_pool
            setattr(self, attribute, sensor)

    def initialize(self, sim, *, progress=None):
        """Initialize individual or batched cameras, completing all warmup before episode timing."""
        if self.camera is None:
            return
        import torch

        if self.batch:
            self.camera.set_world_poses(
                torch.tensor([p["position"] for p in self.batch_poses], device=sim.device),
                torch.tensor([p["orientation"] for p in self.batch_poses], device=sim.device),
                convention="opengl",
                env_ids=list(range(len(self.batch_poses))),
            )
            for attempt in range(16):
                if progress is not None:
                    progress(f"initial camera capture {attempt + 1} started")
                frames = self.capture(sim)
                if progress is not None:
                    progress(f"initial camera capture {attempt + 1} returned")
                if all(CameraUtils.rgb_has_variation(frame) for frame in frames):
                    self.batch_ready = True
                    return frames
            raise RuntimeError("tiled camera did not warm up within 16 passes")
        self.set_camera_pose(self.camera, sim.device, view=self.config.view)
        self._warmup(sim)

    def set_frame_processors(self, processors):
        """Register optional processors with attach, process and close lifecycle methods."""
        self._close_frame_processors()
        self._frame_processors = tuple(processors)
        if not self._frame_processors:
            return
        views = ("batch", "wrist_batch") if self.batch else ("main", "wrist")
        render_products = {
            view: sensor.render_product_paths
            for view, sensor in zip(views, (self.camera, self.wrist_camera))
            if sensor is not None
        }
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

    def capture(self, sim, timings=None, *, schedule=False):
        if self.camera is None:
            return None
        self.capture_started_s = monotonic()
        self._schedule_capture = schedule
        pixels, (started, rendered, updated) = self._render_rgb(sim, timed=timings is not None)
        if self.batch:
            # Batch buffers are borrowed until the next capture; requests take ownership.
            frame = pixels[:, :, :, :3]
        else:
            pixels = pixels[:, :, :3]
            frame = (pixels if CameraUtils.rgb_has_variation(pixels) else self._warmup(sim)).copy()
        if self._frame_processors:
            views = (
                (("batch", frame), ("wrist_batch", self.wrist_frame))
                if self.batch
                else (("main", frame), ("wrist", self.wrist_frame))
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
        if self.batch_ready and any(not CameraUtils.rgb_has_variation(item) for item in frame):
            raise RuntimeError("tiled camera returned a blank frame during the timed episode")
        return frame

    def set_output_buffer(self, buffer, depth_buffer=None):
        """Write the next batch directly into a free shared slot owned by the renderer."""
        import torch

        count = len(self.batch_poses)
        for index, sensor in enumerate((self.camera, self.wrist_camera)):
            if sensor is None:
                continue
            rows = slice(index * count, (index + 1) * count)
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

    def _camera_cfg(self, *, wrist=False):
        import isaaclab.sim as sim_utils

        # Preserve vertical FOV at the configured image aspect ratio.
        focal = 24.0
        fov = (
            self.config.wrist.vertical_fov_degrees
            if wrist
            else self.config.vertical_fov_degrees or self.source_camera["fovy"]
        )
        vertical = 2 * focal * math.tan(math.radians(fov) / 2)
        return sim_utils.PinholeCameraCfg(
            focal_length=focal,
            horizontal_aperture=vertical * self.config.width / self.config.height,
            vertical_aperture=vertical,
            clipping_range=(
                tuple(self.config.wrist.get("clipping_range_m", (0.01, 100.0)))
                if wrist
                else (0.01, 100.0)
            ),
        )

    def _render_rgb(self, sim, *, timed=False):
        """Render and read back once, returning timestamps for capture's existing three timing
        phases."""
        schedule_wait = 0.0
        phase = self.submission_phase_s
        if getattr(self, "_schedule_capture", False) and phase is not None:
            period = 1 / self.config.frequency_hz
            before_wait = monotonic()
            deadline = (math.floor((before_wait - phase) / period) + 1) * period + phase
            sleep(max(0.0, deadline - monotonic()))
            schedule_wait = monotonic() - before_wait
        started = perf_counter() if timed else 0.0
        thread_started = thread_time() if timed else 0.0
        process_started = process_time() if timed else 0.0
        sim.render()
        rendered = perf_counter() if timed else 0.0
        if timed:
            self.render_cpu_times = {
                "render_thread_cpu": thread_time() - thread_started,
                "render_process_cpu": process_time() - process_started,
                "render_schedule_wait": schedule_wait,
            }
        self.camera.update(0.0, force_recompute=True)
        if self.wrist_camera is not None:
            self.wrist_camera.update(0.0, force_recompute=True)
        if "distance_to_image_plane" in self.data_types:
            depth = self.camera.data.output["distance_to_image_plane"].cpu().numpy()[..., 0]
            self.depth_frame = depth if self.batch else depth[0].copy()
            if self.wrist_camera is not None:
                wrist_depth = (
                    self.wrist_camera.data.output["distance_to_image_plane"].cpu().numpy()[..., 0]
                )
                self.wrist_depth_frame = wrist_depth if self.batch else wrist_depth[0].copy()
        updated = perf_counter() if timed else 0.0
        if self.wrist_camera is not None:
            wrist = self.wrist_camera.data.output["rgb"].cpu().numpy()[..., :3]
            self.wrist_frame = wrist if self.batch else wrist[0].copy()
        pixels = self.camera.data.output["rgb"]
        if not self.batch:
            pixels = pixels[0]
        return pixels.cpu().numpy(), (started, rendered, updated)

    def _warmup(self, sim):
        """Wait for an actual RTX image without advancing the physics clock."""
        image_range = None
        for attempt in range(1, 301):
            pixels, _ = self._render_rgb(sim)
            if pixels.ndim != 3 or pixels.shape[-1] < 3:
                continue
            pixels = pixels[:, :, :3]
            image_range = (int(pixels.min()), int(pixels.max()))
            if image_range[1] - image_range[0] >= 5:
                self.warmup_render_count = attempt
                return pixels
        raise RuntimeError(
            f"RTX camera did not produce an image during 300 warmup renders: {image_range}"
        )

    def warmup_for_recording(self, sim):
        """Pre-render the reset scene, checking both views without stepping physics.

        A nonblank first image does not mean textures and temporal history are
        ready. The settling check is a bounded screening heuristic, not proof
        that every asynchronously loaded material has completed.
        """
        minimum = self.config.get("recording_warmup_renders", 0)
        if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 0:
            raise ValueError("recording_warmup_renders must be a nonnegative integer")
        if self.camera is None or self.batch or not minimum:
            return
        previous, stable = None, 0
        maximum = max(minimum + 120, 160)
        last_change = None
        for attempt in range(1, maximum + 1):
            main, _ = self._render_rgb(sim)
            views = [main[..., :3]]
            if self.wrist_enabled:
                views.append(self.wrist_frame)
            valid = all(CameraUtils.rgb_has_variation(frame) for frame in views)
            current = (
                [np.asarray(frame, dtype=np.float32).copy() for frame in views] if valid else None
            )
            if current is not None and previous is not None:
                last_change = max(
                    float(np.abs(frame - before).mean()) for frame, before in zip(current, previous)
                )
                stable = stable + 1 if last_change <= 1.0 else 0
            else:
                stable = 0
            previous = current
            if attempt >= minimum and stable >= 6:
                self.recording_warmup_report = {
                    "renders": attempt,
                    "minimum_renders": minimum,
                    "stable_comparisons": stable,
                    "maximum_view_mean_rgb_change": last_change,
                    "physics_steps": 0,
                    "criterion": "nonblank_both_views_and_six_mean_rgb_changes_at_most_1",
                }
                return
        raise RuntimeError(
            f"reset cameras did not settle before recording after {maximum} renders; "
            f"last mean RGB change={last_change}"
        )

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
                    replacement = rep.AnnotatorRegistry.get_annotator(
                        "rgb" if name == "rgba" else name, device=device, do_array_copy=False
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

            def reset_render_product(self, sim):
                """Refresh the tiled RTX product after replacing scene geometry."""
                for annotator in self._annotators.values():
                    annotator.detach(self._render_product_paths)
                self._render_product.destroy()
                sim.render()
                self._render_product = self._tiled_render_product(force_new=True)
                self._render_product_paths = [self._render_product.path]
                for annotator in self._annotators.values():
                    annotator.attach(self._render_product_paths)

            def _copy_tiles(self, raw, output):
                import torch
                import warp as wp

                if isinstance(raw, np.ndarray):
                    CameraUtils.copy_tiles(
                        raw, output, self._tiling_grid_shape()[0], executor=self._copy_pool
                    )
                    return
                tensor = wp.to_torch(raw)
                count, height, width, channels = output.shape
                columns = self._tiling_grid_shape()[0]
                rows = (count + columns - 1) // columns
                shape = (rows, columns, height, width, tensor.shape[-1] if tensor.ndim == 3 else 1)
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
                shape = (self._view.count, self.cfg.height, self.cfg.width, source.shape[-1])
                if getattr(self, "_rgb_buffer", None) is None:
                    self._rgb_buffer = np.empty(shape, dtype=np.uint8)
                    self._data.output["rgb"] = torch.from_numpy(self._rgb_buffer)[..., :3]
                self._copy_tiles(source, self._rgb_buffer)
                if "distance_to_image_plane" in self._annotators:
                    raw_depth = self._annotators["distance_to_image_plane"].get_data()
                    depth = raw_depth
                    depth = depth.reshape((depth.shape[0], depth.shape[1], 1))
                    if getattr(self, "_depth_buffer", None) is None:
                        self._depth_buffer = np.empty((*shape[:3], 1), dtype=np.float32)
                        self._data.output["distance_to_image_plane"] = torch.from_numpy(
                            self._depth_buffer
                        )
                    self._copy_tiles(depth, self._depth_buffer)

        return CpuImageTiledCamera(cfg)


class RenderProcess:
    """One bounded visual replica for a batch with ordered frame publication."""

    # Model-changing resets may leave SDK cache cleanup after the frame queue drains.
    SHUTDOWN_TIMEOUT_S = 15

    BUFFER_CAPACITY = 3
    _frame_recorder = None
    _publication_blocked = False
    _snapshot_timeout_message = "renderer snapshot age exceeded its budget"
    realtime_guard = None
    INITIAL_FRAME_TIMEOUT_S = 300.0

    view_names = ("external",)
    depth_buffers = None

    def _prepare_cache(self, snapshot):
        """Clone a completed SDK cache into this runtime; never update the source snapshot."""
        if snapshot is None:
            return None
        source = Path(snapshot).expanduser().resolve()
        destination = (self.output / "runtime/cache").resolve()
        if source == destination or source in destination.parents or destination in source.parents:
            raise ValueError("render cache snapshot and runtime output must be disjoint")
        started = monotonic()
        shutil.copytree(source, destination, dirs_exist_ok=True)
        return {"source": str(source), "copy_s": monotonic() - started}

    def __init__(
        self,
        config,
        output,
        paths,
        camera_poses,
        *,
        max_age_s,
        device_binding,
        high_priority=False,
        submission_phase_s=None,
        realtime_guard=None,
    ):
        child_config = OmegaConf.to_container(config, resolve=True)
        child_config["simulation"]["device"] = "cpu"
        child_config["rendering"]["submission_phase_s"] = CameraUtils.validate_render_phase(
            submission_phase_s, config.camera.frequency_hz
        )
        self.gpu_id = child_config["rendering"]["gpu_id"]
        child_config["rendering"]["gpu_id"] = device_binding["rtx_gpu_index"]
        self.output = Path(output)
        self.cache_snapshot = self._prepare_cache(config.rendering.get("cache_snapshot"))
        self.queue_priority = {
            "requested": "high" if high_priority else "normal",
            "effective": None if high_priority else "normal",
            "receipt": None,
        }
        render_environment = self._high_priority_environment(self.output) if high_priority else {}
        threads = os.environ.get("RBENCH_RENDER_THREADS")
        if threads is not None:
            if not threads.isdecimal() or int(threads) <= 0:
                raise ValueError("RBENCH_RENDER_THREADS must be a positive integer")
            render_environment.update(
                dict.fromkeys(
                    (
                        "RBENCH_CPU_THREADS",
                        "PXR_WORK_THREAD_LIMIT",
                        "OMP_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS",
                    ),
                    threads,
                )
            )
        self.paths = tuple(paths)
        self.max_age_s = max_age_s
        self.realtime_guard = realtime_guard
        queue_budget_s = realtime_guard.hard_image_s if realtime_guard is not None else max_age_s
        self.max_pending = max(1, math.ceil(config.camera.frequency_hz * queue_budget_s) + 1)
        self.pending = {}
        self._submitted_mesh_colors = {}
        self._submitted_visual_revs = {}
        self._submitted_obj_revs = {}
        self.image_ages_s = []
        self.max_pending_image_age_s = 0.0
        self.records = [] if config.simulation.profile_timing else None
        self.received = 0
        self.last = None
        self.sent = 0
        self.closed = False
        self.cleanup_error = None
        if config.camera.get("wrist", {}).get("enabled", False):
            self.view_names = ("external", "wrist")
        self.shape = (
            self.BUFFER_CAPACITY,
            len(camera_poses) * len(self.view_names),
            config.camera.height,
            config.camera.width,
            4,
        )
        depth = config.camera.get("depth", False)
        files = [("frames.bin", math.prod(self.shape))]
        if depth:
            files.append(("depth.bin", math.prod(self.shape[:-1]) * np.dtype(np.float32).itemsize))
        self.storage = FrameStorage(self.output, buffers=files)
        self.buffers = np.memmap(
            self.storage.path / "frames.bin", mode="r+", dtype=np.uint8, shape=self.shape
        )
        if depth:
            self.depth_buffers = np.memmap(
                self.storage.path / "depth.bin", mode="r+", dtype=np.float32, shape=self.shape[:-1]
            )
        ctx = mp.get_context("spawn")
        self.connection, child = ctx.Pipe(duplex=False)
        self._pipe_ready = _fd_readiness(self.connection.fileno()) or self.connection.poll
        self.commands = ctx.Queue(self.max_pending + self.shape[0] + 1)
        self.process = ctx.Process(
            target=RenderProcess._run,
            args=(
                child_config,
                str(self.output),
                self.paths,
                camera_poses,
                self.shape,
                child,
                self.commands,
                device_binding,
                render_environment,
            ),
            name="RBenchRenderer",
        )
        self.process.start()
        self.pid = self.process.pid
        self._exit_ready = _fd_readiness(self.process.sentinel)
        child.close()
        self.parent_pid = os.getpid()

    @staticmethod
    def _high_priority_environment(output):
        """Locate the installed layer; only the renderer child receives these settings."""
        root = Path(sys.prefix) / "share/rbench"
        library = root / "vulkan/librbench_queue_priority.so"
        manifest = root / "vulkan/implicit_layer.d/VK_LAYER_RBENCH_queue_priority.json"
        if not library.is_file() or not manifest.is_file():
            raise RuntimeError(
                f"HIGH render layer is not installed in {sys.prefix}. From the project "
                f'checkout, run: "{sys.executable}" -m scripts.install_runtime'
            )
        return {
            "XDG_DATA_HOME": str(root),
            "RBENCH_QUEUE_PRIORITY_ACTIVE": "1",
            "RBENCH_RENDER_PRIORITY_STATUS": str(Path(output).resolve() / "render-priority.json"),
        }

    @staticmethod
    def _priority_receipt(output):
        """Verify that the driver accepted HIGH when creating the renderer queues."""

        try:
            status = json.loads((output / "render-priority.json").read_text())
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"HIGH render priority has no Vulkan device receipt; see {output / 'worker.log'}"
            ) from exc
        if (
            status.get("priority") != "high"
            or status.get("result") != 0
            or status.get("queues", 0) < 1
        ):
            raise RuntimeError(
                f"HIGH render priority device creation failed: {status}; see {output / 'worker.log'}"
            )
        return status

    def submit(
        self,
        poses,
        sim_time_s,
        *,
        warmup=False,
        visuals=(),
        capacity_deadline_s=None,
        on_frame=None,
        reset_history=False,
        frame_processors=(),
    ):
        reset_visual_paths = ()
        if isinstance(poses, dict):
            reset_visual_paths = tuple(poses["reset_visual_paths"])
            poses = poses["poses"]
        if len(poses) != len(self.paths):
            raise ValueError("render snapshot does not match body paths")
        self._wait_for_capacity(capacity_deadline_s, on_frame)
        if len(self.pending) >= self.max_pending:
            raise RuntimeError(
                f"renderer bounded queue full: {len(self.pending)}/{self.max_pending} pending, "
                f"oldest snapshot {monotonic() - next(iter(self.pending.values())):.3f}s old"
            )
        snapshot = monotonic()
        message = dict(
            type="render",
            frame_id=self.sent,
            sim_time_s=sim_time_s,
            snapshot_s=snapshot,
            poses=poses,
            warmup=warmup,
        )
        if reset_visual_paths:
            message["reset_visual_paths"] = reset_visual_paths
            for rpath in reset_visual_paths:
                self._submitted_obj_revs.pop(rpath, None)
            for key in tuple(self._submitted_mesh_colors):
                if key[0] in reset_visual_paths:
                    del self._submitted_mesh_colors[key]
            for key in tuple(self._submitted_visual_revs):
                if key[0] in reset_visual_paths:
                    del self._submitted_visual_revs[key]
        if visuals:
            from rbench.env.scene.objects import _immutable_numeric_rows

            visual_updates, mesh_updates = [], {}
            for path, part, fields in visuals:
                payload = dict(fields)
                colors = payload.pop("mesh_colors", None)
                key = (path, part)
                # Built-in numeric tuples and scalars can be shared directly with the async queue.
                if (
                    "mesh_points" in payload
                    or "mesh_uvs" in payload
                    or "material_filters" in payload
                ):
                    immutable = {}
                    for name in ("mesh_points", "mesh_uvs"):
                        vertices = payload.get(name)
                        if _immutable_numeric_rows(vertices):
                            immutable[id(vertices)] = vertices
                    payload = copy.deepcopy(payload, immutable)
                else:
                    for k_val, v_val in list(payload.items()):
                        if type(v_val) is list:
                            payload[k_val] = tuple(v_val)
                        elif type(v_val) not in (int, float, str, bool, tuple, type(None)):
                            payload[k_val] = copy.deepcopy(v_val)
                if colors is not None and colors is not self._submitted_mesh_colors.get(key):
                    mesh_updates[key] = colors
                    payload["mesh_colors"] = colors
                if payload:
                    visual_updates.append((path, part, payload))
            if visual_updates:
                message["visuals"] = visual_updates
        if reset_history:
            message["reset_history"] = True
        if frame_processors:
            message["frame_processors"] = copy.deepcopy(frame_processors)
        try:
            self.send_command(message)
        except (BrokenPipeError, EOFError, OSError) as exc:
            raise RuntimeError("renderer disconnected while submitting a snapshot") from exc
        self.pending[self.sent] = snapshot
        if visuals:
            self._submitted_mesh_colors.update(mesh_updates)
        self.sent += 1

    def _wait_for_capacity(self, tick_deadline_s, on_frame):
        if tick_deadline_s is None:
            return
        guard = self.realtime_guard
        if guard is not None and (not guard.enabled or not guard.grace_s):
            guard = None
        while len(self.pending) >= self.max_pending:
            self.poll(on_frame=on_frame)
            now_s = monotonic()
            if guard is not None:
                guard.check_lag(now_s - tick_deadline_s, now_s)
            if len(self.pending) < self.max_pending:
                break
            oldest_s = next(iter(self.pending.values()))
            if guard is None:
                remaining_s = min(tick_deadline_s, oldest_s + self.max_age_s) - now_s
                if remaining_s <= 0:
                    return
            else:
                remaining_s = min(
                    tick_deadline_s + guard.hard_lag_s - now_s,
                    oldest_s + guard.hard_image_s - now_s,
                    guard.remaining_lag_grace_s(now_s),
                    guard.remaining_image_grace_s(now_s),
                )
                lag_warning_s = tick_deadline_s + guard.soft_lag_s
                image_warning_s = oldest_s + guard.soft_image_s
                if lag_warning_s >= now_s:
                    remaining_s = min(remaining_s, math.nextafter(lag_warning_s, math.inf) - now_s)
                if image_warning_s >= now_s:
                    remaining_s = min(
                        remaining_s, math.nextafter(image_warning_s, math.inf) - now_s
                    )
                # Crossing a strict bound can require one additional clock tick.
                remaining_s = max(remaining_s, math.nextafter(now_s, math.inf) - now_s)
            self.wait_for_frame(remaining_s)

    def send_command(self, message):
        try:
            self.commands.put_nowait(message)
        except queue.Full as exc:
            raise RuntimeError("renderer command queue full") from exc

    def is_alive(self):
        ready = self._exit_ready
        return (ready is not None and not ready()) or self.process.is_alive()

    def _dump_worker_stack(self):
        """Capture a stalled worker even when performance tracing is disabled."""
        try:
            os.kill(self.pid, signal.SIGUSR2)
        except ProcessLookupError:
            pass

    def bind_frame_recorder(self, recorder):
        self._frame_recorder = recorder
        if recorder is not None and hasattr(recorder, "enable_async_copy"):
            recorder.enable_async_copy()

    def _can_publish(self, on_frame):
        self._publication_blocked = (
            on_frame is not None
            and self._frame_recorder is not None
            and not self._frame_recorder.can_accept()
        )
        return not self._publication_blocked

    def wait_for_frame(self, timeout):
        if self._publication_blocked:
            return self._frame_recorder.wait_for_slot(timeout)
        return self.connection.poll(timeout)

    def check_image_age(self, *, check_age, measure_age):
        guard = self.realtime_guard
        if guard is not None and not guard.enabled:
            return
        if not self.pending and not (guard is not None and check_age):
            return
        if not check_age and (not measure_age or guard is not None):
            return
        now_s = monotonic()
        oldest_age_s = now_s - next(iter(self.pending.values())) if self.pending else 0.0
        if measure_age:
            self.max_pending_image_age_s = max(self.max_pending_image_age_s, oldest_age_s)
        if not check_age:
            return
        if guard is not None:
            try:
                guard.check_image(oldest_age_s, now_s)
            except RealtimeOverrun:
                self._dump_worker_stack()
                raise
        elif oldest_age_s > self.max_age_s:
            self._dump_worker_stack()
            raise RuntimeError(self._snapshot_timeout_message)

    def poll(self, *, check_age=True, on_frame=None, measure_age=True):
        self._publication_blocked = False
        # Check liveness before reading messages so process-exit notices cannot hide specific errors from exited workers.
        alive = self.is_alive()
        ready = self._pipe_ready
        while ready() and self._can_publish(on_frame):
            try:
                message = self.connection.recv()
            except (EOFError, OSError) as exc:
                raise RuntimeError("renderer disconnected") from exc
            if message.get("type") == "error":
                raise RuntimeError("renderer failed: " + message["error"])
            if message.get("type") != "frame" or message.get("frame_id") not in self.pending:
                raise RuntimeError("renderer returned an unknown or duplicate frame")
            if message["frame_id"] != next(iter(self.pending)):
                raise RuntimeError("renderer returned frames out of order")
            if message.get("snapshot_s") != self.pending[message["frame_id"]]:
                raise RuntimeError("renderer returned mismatched snapshot timestamp")
            index = message.get("buffer")
            if type(index) is not int or not 0 <= index < self.shape[0]:
                raise RuntimeError("renderer returned an invalid buffer")
            if self.realtime_guard is not None and check_age:
                self.check_image_age(check_age=True, measure_age=measure_age)
            if self.last is not None:
                if index == self.last["buffer"]:
                    raise RuntimeError("renderer overwrote a borrowed frame")
                if self._frame_recorder is not None and hasattr(self._frame_recorder, "flush_copy"):
                    self._frame_recorder.flush_copy()
                self.send_command(dict(type="release", buffer=self.last["buffer"]))
            self.pending.pop(message["frame_id"])
            if measure_age:
                self.image_ages_s.append(monotonic() - message["snapshot_s"])
            self.last = message
            # Keep archival metadata out of cyclic-GC scans. The current packet
            # stays live for observations; history is decoded after episode timing.
            self.received += 1
            if self.records is not None:
                self.records.append(pickle.dumps(message, protocol=5))
            if on_frame is not None:
                on_frame(message)
        if not alive:
            raise RuntimeError(
                f"renderer exited with code {self.process.exitcode}; see renderer/worker.log"
            )
        self.check_image_age(check_age=check_age, measure_age=measure_age)
        return self.frame

    @cached_property
    def _rgb_views(self):
        # Buffer layout is fixed for the renderer's lifetime; reuse borrowed views.
        return tuple(self.buffers[index, ..., :3] for index in range(len(self.buffers)))

    @property
    def frame(self):
        return (
            None
            if self.last is None
            else self._rgb_views[self.last["buffer"]][
                : self.buffers.shape[1] // len(self.view_names)
            ]
        )

    @property
    def wrist_frame(self):
        return (
            None
            if self.last is None or "wrist" not in self.view_names
            else self._rgb_views[self.last["buffer"]][
                self.buffers.shape[1] // len(self.view_names) :
            ]
        )

    def snapshot_depth(self, env_index, camera_name="external"):
        """Own metric optical-axis depth from the same slot and frame as RGB; infinity means no hit."""
        if self.depth_buffers is None:
            return None
        count = self.buffers.shape[1] // len(self.view_names)
        index = self.view_names.index(camera_name) * count + env_index
        return self.depth_buffers[self.last["buffer"], index].copy()

    @property
    def rgba_frames(self):
        """Borrow view-major RGBA until the next poll; asynchronous consumers must copy it."""
        pixels = self.buffers[self.last["buffer"]].view()
        pixels.flags.writeable = False
        return pixels

    def snapshot(self, env_index, camera_name="external"):
        """Copy one environment's latest shared RGBA frame into an owned RGB image."""
        count = self.buffers.shape[1] // len(self.view_names)
        index = self.view_names.index(camera_name) * count + env_index
        rgba = self.buffers[self.last["buffer"], index]
        # One row keeps channel packing local; no global OpenCV thread setting changes.
        rgb = cv2.cvtColor(rgba.reshape(1, -1, 4), cv2.COLOR_RGBA2RGB)
        return rgb.reshape(*rgba.shape[:2], 3)

    def borrow_batch(self, camera_name="external"):
        """Borrow aligned pixels until the next poll; consumers must finish copying first."""
        count = self.buffers.shape[1] // len(self.view_names)
        start = self.view_names.index(camera_name) * count
        index = self.last["buffer"]
        rgba = np.asarray(self.buffers[index, start : start + count])
        depth = (
            np.asarray(self.depth_buffers[index, start : start + count])
            if self.depth_buffers is not None
            else None
        )
        return rgba, depth

    def snapshot_batch(self, camera_name="external"):
        """Own one camera's RGB-D batch without copying each row before stacking."""
        return CameraUtils.observation(*self.borrow_batch(camera_name))

    def drain(self, *, on_frame=None):
        """Finish captured frames before changing episode identities or scene prims."""
        deadline = monotonic() + self.INITIAL_FRAME_TIMEOUT_S
        while self.pending:
            if monotonic() >= deadline:
                raise TimeoutError("renderer did not drain before reset")
            self.wait_for_frame(0.01)
            self.poll(check_age=False, on_frame=on_frame)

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
                if not Sdf.CopySpec(source, path, destination, path):
                    raise RuntimeError(f"could not reload render asset: {path}")

    def reload(self, stage_path, changed_paths, paths):
        """Update selected USD roots in the existing visual replica."""
        if self.pending:
            raise RuntimeError("drain renderer frames before reloading assets")
        self.paths = tuple(paths)
        self.send_command(
            dict(
                type="reload",
                stage_path=str(stage_path),
                changed_paths=sorted(changed_paths),
                paths=self.paths,
            )
        )
        self._submitted_mesh_colors.clear()
        self._submitted_visual_revs.clear()
        self._submitted_obj_revs.clear()

    def supports_incremental_visuals(self):
        return hasattr(self, "_submitted_obj_revs")

    def record_visual_revisions(self, obj_revs, part_revs):
        if hasattr(self, "_submitted_obj_revs"):
            self._submitted_obj_revs.update(obj_revs)
            self._submitted_visual_revs.update(part_revs)

    def wait_initial(
        self,
        poses,
        *,
        warmup=False,
        sim_time_s=0.0,
        visuals=(),
        reset_history=False,
        frame_processors=(),
    ):
        """Wait for a fresh image at startup or while episode time is paused for reset."""
        self.submit(
            poses,
            sim_time_s,
            warmup=warmup,
            visuals=visuals,
            reset_history=reset_history,
            frame_processors=frame_processors,
        )
        deadline = monotonic() + self.INITIAL_FRAME_TIMEOUT_S
        # The collector deadline applies to the first observation, including SDK startup.
        # Later refreshes and resets keep their bounded per-request timeout.
        if self.received == 0 and os.environ.get("RBENCH_COLLECTION_STARTUP_TIMEOUT_S"):
            deadline = float(os.environ["RBENCH_COLLECTION_STARTED_S"]) + float(
                os.environ["RBENCH_COLLECTION_STARTUP_TIMEOUT_S"]
            )
        while self.pending:
            if monotonic() >= deadline:
                detail = ""
                try:
                    phase = json.loads((self.output / "startup-phase.json").read_text())
                    self._dump_worker_stack()
                    detail = f" during {phase['phase']} (see renderer/worker.log)"
                except (OSError, ValueError, KeyError):
                    pass
                raise TimeoutError(f"renderer startup frame timed out{detail}")
            # A fatal Vulkan error may leave Kit alive without a Python reply.
            # Only startup checks the log; timed physics never performs this I/O.
            try:
                with (self.output / "worker.log").open("rb") as stream:
                    stream.seek(0, 2)
                    stream.seek(max(0, stream.tell() - 16384))
                    tail = stream.read()
            except FileNotFoundError:
                tail = b""
            if b"VkResult: ERROR_DEVICE_LOST" in tail or b"A GPU crash occurred." in tail:
                raise RuntimeError(
                    "renderer GPU device lost during startup; see renderer/worker.log"
                )
            self.connection.poll(0.05)
            self.poll(check_age=False, measure_age=False)
        if self.queue_priority["requested"] == "high" and self.queue_priority["effective"] is None:
            self.queue_priority["receipt"] = self._priority_receipt(self.output)
            self.queue_priority["effective"] = "high"
        # Warm the RGB converter before the episode clock starts.
        self.snapshot(0)
        return self.frame

    def close(self, *, abort=False, on_frame=None):
        if self.closed:
            return
        self.closed = True
        try:
            if not abort:
                deadline = monotonic() + 5
                while self.pending and monotonic() < deadline and self.process.is_alive():
                    self.wait_for_frame(0.01)
                    self.poll(check_age=False, on_frame=on_frame)
                if self.pending:
                    self.cleanup_error = "renderer did not finish the queued frames"
            if self.process.is_alive():
                self.send_command(dict(type="close"))
            self.process.join(2 if abort else self.SHUTDOWN_TIMEOUT_S)
            if self.process.is_alive():
                self.cleanup_error = "renderer shutdown timed out"
            elif self.process.exitcode and self.cleanup_error is None:
                self.cleanup_error = f"renderer exited with status {self.process.exitcode}"
        except (EOFError, OSError, RuntimeError) as exc:
            self.cleanup_error = str(exc)
        finally:
            if self.process.is_alive():
                self.process.kill()
                self.process.join(5)
            self.connection.close()
            # The consumer has exited. Drain commands so the feeder can finish even
            # after a stalled renderer was killed, then release its semaphore owners.
            while True:
                try:
                    self.commands.get(timeout=0.05)
                except queue.Empty:
                    break
            self.commands.close()
            self.commands.join_thread()
            self.commands = None
            (self.output / "result.json").write_text(
                json.dumps(
                    dict(
                        renderer_pid=self.pid,
                        parent_pid=self.parent_pid,
                        exitcode=self.process.exitcode,
                        sent=self.sent,
                        received=self.received,
                        cleanup_error=self.cleanup_error,
                        **(
                            {"frames": [pickle.loads(record) for record in self.records]}
                            if self.records is not None
                            else {}
                        ),
                        requested_gpu_id=self.gpu_id,
                        queue_priority=self.queue_priority,
                        depth_enabled=self.depth_buffers is not None,
                        depth_units="m" if self.depth_buffers is not None else None,
                    ),
                    indent=2,
                )
            )
            if not self.process.is_alive():
                self.process.close()
            self._exit_ready = None
            self.storage.close()

    @staticmethod
    def _run(
        config,
        output,
        paths,
        camera_poses,
        shape,
        connection,
        commands,
        device_binding,
        render_environment=None,
    ):
        """Own all rendering SDK calls in the child, applying only captured body poses."""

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
                        "cpu_threads": os.environ.get("RBENCH_CPU_THREADS"),
                    }
                )
            )
            phase_tmp.replace(phase_path)
            print(f"renderer startup: {phase} ({monotonic() - started_s:.3f} s)", flush=True)

        try:
            mark_startup("Kit startup")
            from rbench.env.session import SimulationSession

            config = OmegaConf.create(config)
            profiled = bool(config.simulation.profile_timing)
            render_gpu = device_binding["cuda_ordinal"]
            if render_gpu != 0:
                # Bind CUDA/Warp before SDK startup on non-default cards; separate Kit settings select RTX devices.
                import torch

                torch.cuda.set_device(render_gpu)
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
            from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics

            from rbench.env.scene.objects import SceneObject
            from rbench.env.simulation import SimulationSettings

            mark_startup("USD scene load")
            omni.usd.get_context().open_stage(str(output / "stage.usda"))
            stage = omni.usd.get_context().get_stage()
            for prim in stage.Traverse():
                if prim.IsInstanceProxy():
                    continue
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr().Set(False)
                if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
                    PhysxSchema.PhysxArticulationAPI(prim).CreateArticulationEnabledAttr().Set(
                        False
                    )
                if prim.IsA(UsdPhysics.Joint):
                    UsdPhysics.Joint(prim).CreateJointEnabledAttr().Set(False)
            mark_startup("simulation context creation")
            sim_cfg = SimulationSettings.build(config)
            sim_cfg.use_fabric = False
            sim = SimulationContext(sim_cfg)
            camera = session.own(
                CameraManager(
                    config.camera,
                    submission_phase_s=config.rendering.get("submission_phase_s"),
                )
            )
            camera.build_batch(camera_poses)
            # The parent simulates physics and supplies every body pose. Keep the
            # visual replica stopped while initializing its camera render products.
            mark_startup("camera handles")
            sensors = [
                sensor for sensor in (camera.camera, camera.wrist_camera) if sensor is not None
            ]
            for sensor in sensors:
                sensor.initialize_without_playing()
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

            def bind_transforms(body_paths):
                cache = UsdGeom.XformCache()
                values = []
                for path in body_paths:
                    prim = stage.GetPrimAtPath(path)
                    if not prim.IsValid():
                        raise ValueError(f"render body missing from exported scene: {path}")
                    scale = Gf.Transform(cache.GetLocalToWorldTransform(prim)).GetScale()
                    xform = UsdGeom.Xformable(prim)
                    op = next(
                        (
                            item
                            for item in xform.GetOrderedXformOps()
                            if item.GetOpName() == "xformOp:transform:renderSnapshot"
                        ),
                        None,
                    )
                    if op is None:
                        op = xform.AddTransformOp(opSuffix="renderSnapshot")
                    xform.SetXformOpOrder([op], resetXformStack=True)
                    transform = Gf.Transform()
                    transform.SetScale(scale)
                    values.append((op, transform))
                return values

            transforms = bind_transforms(paths)
            previous_poses = [None] * len(transforms)
            wrist_indices = (
                [paths.index(pose["wrist_parent_path"]) for pose in camera_poses]
                if camera.wrist_enabled
                else []
            )
            external_poses = [[*p["position"], *p["orientation"]] for p in camera_poses]
            free, pending = list(range(shape[0])), []
            visual_inputs, visual_state = {}, {}

            def accept(message):
                nonlocal paths, transforms, wrist_indices, previous_poses
                if message["type"] == "reload":
                    if pending:
                        raise RuntimeError("asset reload cannot overtake captured frames")
                    source = Sdf.Layer.FindOrOpen(message["stage_path"])
                    if source is None:
                        raise ValueError("asset reload stage is missing")
                    RenderProcess._replace_roots(stage, source, message["changed_paths"])
                    paths = tuple(message["paths"])
                    transforms = bind_transforms(paths)
                    previous_poses = [None] * len(transforms)
                    wrist_indices = (
                        [paths.index(pose["wrist_parent_path"]) for pose in camera_poses]
                        if camera.wrist_enabled
                        else []
                    )
                    visual_inputs.clear()
                    visual_state.clear()
                    for sensor in sensors:
                        sensor.reset_render_product(sim)
                    sleep(0.025)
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
                    running = accept(commands.get())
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
                message = pending.pop(0)
                started = monotonic()
                index = free.pop(0)
                camera.set_output_buffer(buffers[index], None if depths is None else depths[index])
                if message.get("reset_history") or message.get("reset_visual_paths"):
                    previous_poses[:] = [None] * len(transforms)
                CameraUtils.apply_poses(transforms, message["poses"], previous_poses)
                poses_applied = monotonic() if profiled else None
                for path in message.get("reset_visual_paths", ()):
                    SceneObject.restore_visual_inputs(visual_inputs.pop(path, {}))
                    for key in tuple(visual_state):
                        if key[0] == path:
                            del visual_state[key]
                if message["warmup"]:
                    # Initialize camera render products and pre-compile both fractional-opacity and
                    # opaque VisualInstanceMaterial shader permutations on initially hidden process
                    # prims (e.g. drops/vapor/meniscus) before shrinking them to 1e-6.
                    mark_startup("camera initialization")
                    camera.initialize(sim, progress=mark_startup)
                    if wrist_indices:
                        # Sweep wrist cameras across room quadrants during warmup so frustum-culled
                        # wall/floor/ceiling MDL shaders compile before the episode clock starts.
                        base_wrist = [message["poses"][i] for i in wrist_indices]
                        for dx, dy, dz, q in (
                            (0.0, 0.0, 0.0, (0.7071068, 0.0, 0.0, 0.7071068)),
                            (0.0, 0.0, 0.0, (0.0, 0.0, 0.0, 1.0)),
                            (0.0, 0.0, 0.0, (0.7071068, 0.0, 0.0, -0.7071068)),
                            (0.0, 0.0, 0.0, (0.7071068, 0.0, 0.7071068, 0.0)),
                            (0.55, 0.0, 0.25, (0.0, 1.0, 0.0, 0.0)),
                            (0.55, 0.0, 0.25, (0.0, 0.7071068, 0.7071068, 0.0)),
                        ):
                            camera.update_wrist(
                                [[p[0] + dx, p[1] + dy, p[2] + dz, *q] for p in base_wrist]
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
                        for m, pts_attr, pts_val, norm_val in orig_mesh_pts:
                            pts_attr.Set(pts_val)
                            if norm_val is not None:
                                m.GetNormalsAttr().Set(norm_val)
                        sim.render()
                    raw_visuals = message.get("visuals", ())
                    if raw_visuals:
                        expanded_visuals = []
                        has_hidden = False
                        for prim_path, part, payload in raw_visuals:
                            sc = payload.get("scale")
                            tr = payload.get("translation")
                            shrunk = sc is not None and any(abs(v) < 1e-3 for v in sc)
                            parked = tr is not None and len(tr) == 3 and tr[2] < -10.0
                            if shrunk or parked:
                                has_hidden = True
                                patched = dict(payload)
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
                                camera.update_wrist([message["poses"][i] for i in wrist_indices])
                            CameraUtils.apply_visuals(
                                stage,
                                expanded_visuals,
                                visual_inputs,
                                visual_state,
                                batch_notices=False,
                                affine_mesh_xform=True,
                            )
                            sim.render()
                CameraUtils.apply_visuals(
                    stage,
                    message.get("visuals", ()),
                    visual_inputs,
                    visual_state,
                    batch_notices=not message.get("reset_history", False),
                    affine_mesh_xform=True,
                )
                visuals_applied = monotonic() if profiled else None
                camera.set_frame_processor_snapshots(message.get("frame_processors", ()))
                if wrist_indices:
                    camera.update_wrist([message["poses"][index] for index in wrist_indices])
                posed = monotonic() if profiled else None
                capture_timings = {} if profiled else None
                reset_history = message.get("reset_history", False)
                if message["warmup"] or reset_history:
                    omni.usd.get_context().reset_renderer_accumulation()
                if message["warmup"] or reset_history:
                    is_pathtracing = (config.rendering.settings.get("carb_settings") or {}).get(
                        "/rtx/rendermode"
                    ) == "PathTracing"
                    passes = (31 if is_pathtracing else 2) if reset_history else 29
                    for pass_index in range(passes):
                        if pass_index % 5 == 0:
                            mark_startup(f"warmup render {pass_index + 1}/{passes} started")
                        sim.render()
                        if reset_history and not is_pathtracing:
                            sleep(0.030)
                    mark_startup("final warmup capture started")
                    camera.capture(sim)
                    if not reset_history:
                        camera.capture(sim, schedule=True)
                    mark_startup("final warmup capture returned")
                    if depths is not None and not all(
                        np.any(np.isfinite(view) & (view > 0)) for view in depths[index]
                    ):
                        raise RuntimeError("renderer warmup produced an empty depth view")
                else:
                    camera.capture(sim, timings=capture_timings, schedule=True)
                if message["warmup"]:
                    if not scene_frozen:
                        # The visual scene lives until this worker exits. Keep its large
                        # object graph out of timed cyclic-GC scans; new objects still
                        # participate in normal collection and reference counting.
                        gc.collect()
                        gc.freeze()
                        scene_frozen = True
                rendered = monotonic()
                cameras = {"external": {"poses": external_poses}}
                if camera.wrist_enabled:
                    cameras["wrist"] = {"poses": camera.wrist_poses}
                if profiled:
                    cameras["external"]["sensor_frames"] = camera.camera.frame.cpu().tolist()
                    if camera.wrist_enabled:
                        wrist = camera.wrist_camera
                        cameras["wrist"].update(
                            parent_poses=[message["poses"][i] for i in wrist_indices],
                            sensor_frames=wrist.frame.cpu().tolist(),
                            actual_positions=wrist.data.pos_w.cpu().tolist(),
                            actual_orientations=CameraUtils.world_to_opengl(
                                wrist.data.quat_w_world.cpu().numpy()
                            ),
                        )
                if message["warmup"]:
                    from rbench.runtime.gpu_evidence import record_runtime_gpu

                    log.flush()
                    record_runtime_gpu(output, config, kit_log=output / "worker.log")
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
            if scene_frozen:
                gc.unfreeze()
            connection.close()
            log.flush()
            if session is not None:
                session.close()


look_at_orientation = CameraUtils.look_at_orientation
resolve_orientation = CameraUtils.resolve_orientation


def look_at_vectors(position, orientation):
    """Convert an existing OpenGL wxyz pose without changing its framing or roll."""
    q = np.asarray(orientation, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError("Camera orientation must be a finite nonzero wxyz quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    forward = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    up = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])
    return (np.asarray(position) - forward).tolist(), up.tolist()
