"""Wrist view naming, mount overrides, and camera coordinate transforms."""

import math
from collections.abc import Mapping

import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from ruabench.core.types import finite_tuple


class CameraMounts:
    """Resolve single and named wrist mounts independently of the rendering SDK."""

    @staticmethod
    def clipping_range_m(mount):
        """Return the near and far planes for one resolved camera mount."""
        near, far = finite_tuple(mount.get("clipping_range_m", (0.01, 100.0)), 2)
        if not 0 < near < far:
            raise ValueError("clipping_range_m requires 0 < near < far")
        return float(near), float(far)

    @staticmethod
    def wrist_views(config):
        wrist = config.get("wrist", {})
        if not config.get("enabled", False) or not wrist.get("enabled", False):
            return ()
        arms = tuple(wrist.get("arm_ids", ()))
        if len(set(arms)) != len(arms) or any(
            not isinstance(a, str) or not a.isidentifier() for a in arms
        ):
            raise ValueError("wrist arm_ids must be distinct identifiers")
        # Single-arm configurations use the original unnamed mount. Named arms
        # opt into separate views, with per-arm overrides on the common mount.
        return tuple("wrist_" + a for a in sorted(arms)) if arms else ("wrist",)

    @staticmethod
    def wrist_mount(config, view):
        wrist = config.wrist
        values = (
            OmegaConf.to_container(wrist, resolve=True)
            if OmegaConf.is_config(wrist)
            else dict(wrist)
        )
        if view != "wrist":
            values.update(values.get("per_arm", {}).get(view.removeprefix("wrist_"), {}))
        roll = values.get("roll_degrees", 0.0)
        if (
            isinstance(roll, (bool, np.bool_))
            or not isinstance(roll, (int, float, np.integer, np.floating))
            or not math.isfinite(roll)
        ):
            raise ValueError("wrist roll_degrees must be finite")
        if roll:
            w, x, y, z = values["orientation_wxyz"]
            mount = Rotation.from_quat((x, y, z, w))
            corrected = mount * Rotation.from_euler("z", roll, degrees=True)
            values["orientation_wxyz"] = corrected.as_quat()[[3, 0, 1, 2]].tolist()
        return values

    @staticmethod
    def primary_wrist_view(config):
        arms = config.wrist.get("arm_ids", ())
        return "wrist_" + arms[0] if arms else "wrist"

    @staticmethod
    def wrist_prim_name(view):
        return "WristCamera" if view == "wrist" else "WristCamera_" + view.removeprefix("wrist_")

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

    @classmethod
    def resolve_orientation(cls, position, target, up, orientation=None):
        expected = cls.look_at_orientation(position, target, up)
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
        position = np.asarray(position)
        orientation = np.asarray(orientation)
        parents = np.asarray(parent_poses, dtype=float).reshape(-1, 7)
        rotations = Rotation.from_quat(parents[:, [4, 5, 6, 3]])
        mount = Rotation.from_quat(orientation[[1, 2, 3, 0]])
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

    COPY_WORKERS = 4

    @staticmethod
    def validate_render_phase(phase_s, frequency_hz):
        """Validate an optional SDK submission offset within one camera period."""
        if phase_s is None:
            return None
        if (
            isinstance(phase_s, (bool, np.bool_))
            or not isinstance(phase_s, (int, float, np.integer, np.floating))
            or not math.isfinite(phase_s)
            or frequency_hz <= 0
            or not 0 <= phase_s < 1 / frequency_hz
        ):
            raise ValueError(
                "rendering.submission_phase_s must be finite and within one camera period"
            )
        return float(phase_s)

    @classmethod
    def can_group_rgbd_views(cls, config, num_envs, *, has_frame_processors=False):
        if (
            num_envs != 1
            or has_frame_processors
            or not config.get("depth", False)
            or not cls.wrist_views(config)
        ):
            return False
        ext_fov = config.get("vertical_fov_degrees")
        ext_clip = cls.clipping_range_m(config)
        return all(
            (
                mount.get("width", config.width),
                mount.get("height", config.height),
                mount.get("vertical_fov_degrees", ext_fov),
                cls.clipping_range_m(mount),
            )
            == (config.width, config.height, ext_fov, ext_clip)
            for mount in (cls.wrist_mount(config, view) for view in cls.wrist_views(config))
        )

    @classmethod
    def copy_tiles(cls, source, output, columns, *, executor=None):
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
        block = (count + cls.COPY_WORKERS - 1) // cls.COPY_WORKERS if executor else count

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


class WristCameraMounts:
    """Apply physical mounts to the live and exported camera views."""

    mounts = CameraMounts

    def bind_wrist_parents(self, worlds, poses, paths, body_poses):
        """Bind the exported wrist cameras to the same links as the render worker."""
        views = self.mounts.wrist_views(self.config)
        by_path = dict(zip(paths, body_poses, strict=True))
        parent_poses = {view: [] for view in views}
        for world, pose in zip(worlds, poses, strict=True):
            parents = {}
            for view in views:
                arm = world.robot if view == "wrist" else world.robots[view.removeprefix("wrist_")]
                link = self.mounts.wrist_mount(self.config, view)["parent_frame"]
                matches = [
                    path
                    for path in paths
                    if path.startswith(arm.prim_path + "/") and path.rsplit("/", 1)[-1] == link
                ]
                if len(matches) != 1:
                    raise ValueError(f"Wrist parent link not found for {view}")
                parents[view] = matches[0]
                parent_poses[view].append(by_path[matches[0]])
            pose["wrist_parent_paths"] = parents
            pose["wrist_parent_path"] = parents[views[0]]
        self.sync_source_wrist_poses(parent_poses)

    def update_wrist(self, parent_poses):
        """Mount every wrist on its own measured link snapshot in the same frame."""
        if self.wrist_camera is None:
            return
        if not isinstance(parent_poses, Mapping):
            raise TypeError("parent_poses must be a mapping from wrist views to pose batches")
        import torch

        groups = parent_poses
        expected = self.mounts.wrist_views(self.config)
        if set(groups) != set(expected):
            raise ValueError("one measured parent pose group is required for every wrist view")
        prev_parents = getattr(self, "_prev_wrist_parents", None)
        if prev_parents is None:
            prev_parents = self._prev_wrist_parents = {}
        for view in expected:
            raw_group = groups[view]
            key_group = tuple(tuple(float(x) for x in r) for r in raw_group)
            if prev_parents.get(view) == key_group and view in self.wrist_poses_by_view:
                continue
            prev_parents[view] = key_group
            mount = self.mounts.wrist_mount(self.config, view)
            positions, orientations = self.mounts.mounted_poses(
                raw_group, mount["position_m"], mount["orientation_wxyz"]
            )
            camera = self.view_sensor(view)
            rows = self.view_rows(view)
            slots = dict(env_ids=list(range(rows.start, rows.stop))) if self.grouped_views else {}
            camera.set_world_poses(
                torch.as_tensor(positions, device=camera.device, dtype=torch.float32),
                torch.as_tensor(orientations, device=camera.device, dtype=torch.float32),
                convention="opengl",
                **slots,
            )
            self.wrist_poses_by_view[view] = np.column_stack((positions, orientations)).tolist()
        self.wrist_poses = self.wrist_poses_by_view[expected[0]]

    def sync_source_wrist_poses(self, parent_poses):
        """Publish each physical mount in source USD before exporting the visual replica."""
        if not self.wrist_enabled:
            return
        if not isinstance(parent_poses, Mapping):
            raise TypeError("parent_poses must be a mapping from wrist views to pose batches")
        import omni.usd
        from pxr import Gf, UsdGeom

        stage = omni.usd.get_context().get_stage()
        groups = parent_poses
        for view, parents in groups.items():
            mount = self.mounts.wrist_mount(self.config, view)
            positions, orientations = self.mounts.mounted_poses(
                parents, mount["position_m"], mount["orientation_wxyz"]
            )
            for index, (position, orientation) in enumerate(zip(positions, orientations)):
                prim = stage.GetPrimAtPath(
                    f"/World/envs/env_{index}/" + self.mounts.wrist_prim_name(view)
                )
                xform = UsdGeom.Xformable(prim)
                ops = {op.GetOpType(): op for op in xform.GetOrderedXformOps()}
                translate, rotate = (
                    ops[UsdGeom.XformOp.TypeTranslate],
                    ops[UsdGeom.XformOp.TypeOrient],
                )
                vector = (
                    Gf.Vec3d
                    if translate.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                    else Gf.Vec3f
                )
                quat = (
                    Gf.Quatd
                    if rotate.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                    else Gf.Quatf
                )
                qvec = (
                    Gf.Vec3d
                    if rotate.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                    else Gf.Vec3f
                )
                translate.Set(vector(*position))
                rotate.Set(quat(float(orientation[0]), qvec(*orientation[1:])))
                xform.SetResetXformStack(True)


look_at_orientation = CameraMounts.look_at_orientation
resolve_orientation = CameraMounts.resolve_orientation


def look_at_vectors(position, orientation):
    """Convert an existing OpenGL wxyz pose without changing its framing or roll."""
    q = np.asarray(orientation, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError("Camera orientation must be a finite nonzero wxyz quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    forward = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    up = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])
    return (np.asarray(position) - forward).tolist(), up.tolist()
