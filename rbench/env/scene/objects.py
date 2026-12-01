from dataclasses import dataclass, replace
from functools import cache
from math import hypot, isfinite

import numpy as np

from rbench.env.scene.assets import (
    AssetResolver,
    apply_initial_subtree_poses,
    apply_instance_physics,
    bind_reference,
    describe,
)
from rbench.env.scene.contacts import (
    PANDA_CONTACT_LINKS,
    contact_engagement_n,
    contact_source,
    hand_contact_count,
    measure_hand_contacts,
)


def _rotation_matrix(quaternion):
    w, x, y, z = quaternion
    scale = 2 / (w * w + x * x + y * y + z * z)
    return (
        (1 - scale * (y * y + z * z), scale * (x * y - z * w), scale * (x * z + y * w)),
        (scale * (x * y + z * w), 1 - scale * (x * x + z * z), scale * (y * z - x * w)),
        (scale * (x * z - y * w), scale * (y * z + x * w), 1 - scale * (x * x + y * y)),
    )


def _immutable_numeric_rows(values, width=None, *, finite=False):
    """Recognize immutable builtin rows without invoking caller array protocols."""
    if type(values) is not tuple:
        return False
    previous = None
    for row in values:
        if type(row) is not tuple:
            return False
        if row is previous:
            continue
        if width is not None and len(row) != width:
            return False
        for value in row:
            kind = type(value)
            if kind is not int and kind is not float:
                return False
            if finite and not isfinite(value):
                return False
        previous = row
    return True


def _finite_visual_rows(values, width):
    if type(values) is np.ndarray and values.ndim == 2:
        if values.dtype.kind in "bifu" and values.dtype.itemsize <= 8:
            return (
                values.shape[0] >= 3
                and values.shape[1] == width
                and bool(np.isfinite(values).all())
            )
    if len(values) < 3:
        return False
    if _immutable_numeric_rows(values, width, finite=True):
        return True
    return not any(len(row) != width or any(not isfinite(v) for v in row) for row in values)


def _visual_value_equal(value, previous):
    if isinstance(value, np.ndarray) or isinstance(previous, np.ndarray):
        return np.array_equal(value, previous)
    return value == previous


_F32_MAX = float(np.finfo(np.float32).max)
_ZERO_VEC3 = (0.0, 0.0, 0.0)


def _resolve_warp_context():
    """Return (inspectable, context_or_None) for safe Warp tape inspection across Warp versions."""
    try:
        import warp as wp
    except ImportError:
        return True, None
    wp_ctx = getattr(wp, "context", None)
    if wp_ctx is None or not hasattr(wp_ctx, "runtime"):
        wp_src = getattr(wp, "_src", None)
        wp_ctx = getattr(wp_src, "context", None)
        if wp_ctx is None and wp_src is not None:
            try:
                from warp._src import context as wp_ctx
            except (ImportError, AttributeError):
                wp_ctx = None
    if wp_ctx is None or not hasattr(wp_ctx, "runtime"):
        return False, None
    wp_rt = wp_ctx.runtime
    if wp_rt is not None and not hasattr(wp_rt, "tape"):
        return False, None
    return True, wp_ctx


def _warp_tape_inactive(wp_ctx):
    if wp_ctx is None:
        return True
    wp_rt = getattr(wp_ctx, "runtime", None)
    if wp_rt is None:
        return True
    if not hasattr(wp_rt, "tape"):
        return False
    return wp_rt.tape is None


def _apply_cpu_wrench(obj, force_n, torque_nm):
    """Apply one body's world wrench directly into a CPU WrenchComposer buffer."""
    composer = getattr(obj.body, "instantaneous_wrench_composer", None)
    if composer is None:
        return False
    cached = getattr(obj, "_cpu_wrench_command", None)
    if cached is not None and cached["composer"] is composer:
        if not _warp_tape_inactive(cached["wp_context"]):
            return False
        if (
            type(force_n) is tuple
            and type(torque_nm) is tuple
            and len(force_n) == 3
            and len(torque_nm) == 3
        ):
            f0, f1, f2 = force_n
            t0, t1, t2 = torque_nm
            if not (
                type(f0) in (int, float)
                and type(f1) in (int, float)
                and type(f2) in (int, float)
                and type(t0) in (int, float)
                and type(t1) in (int, float)
                and type(t2) in (int, float)
            ):
                return False
        elif not _immutable_numeric_rows((force_n, torque_nm), 3):
            return False
        try:
            fx, fy, fz = float(force_n[0]), float(force_n[1]), float(force_n[2])
            tx, ty, tz = float(torque_nm[0]), float(torque_nm[1]), float(torque_nm[2])
            if (
                not isfinite(fx)
                or not isfinite(fy)
                or not isfinite(fz)
                or not isfinite(tx)
                or not isfinite(ty)
                or not isfinite(tz)
                or abs(fx) > _F32_MAX
                or abs(fy) > _F32_MAX
                or abs(fz) > _F32_MAX
                or abs(tx) > _F32_MAX
                or abs(ty) > _F32_MAX
                or abs(tz) > _F32_MAX
            ):
                return False
        except OverflowError:
            return False
        env_idx = cached["env_idx"]
        num_envs = cached["num_envs"]
    else:
        import torch

        obj._cpu_wrench_command = cached = None
        num_envs = getattr(composer, "num_envs", None)
        if (
            str(getattr(composer, "device", None)) != "cpu"
            or type(num_envs) is not int
            or num_envs < 1
            or getattr(composer, "num_bodies", None) != 1
            or not _immutable_numeric_rows((force_n, torque_nm), 3)
        ):
            return False
        tape_ok, wp_ctx = _resolve_warp_context()
        if not tape_ok or not _warp_tape_inactive(wp_ctx):
            return False
        try:
            fx, fy, fz = float(force_n[0]), float(force_n[1]), float(force_n[2])
            tx, ty, tz = float(torque_nm[0]), float(torque_nm[1]), float(torque_nm[2])
            if any(not isfinite(v) or abs(v) > _F32_MAX for v in (fx, fy, fz, tx, ty, tz)):
                return False
        except OverflowError:
            return False
        env_ids = obj.body_env_ids
        if env_ids is None:
            if num_envs != 1:
                return False
            env_idx = 0
        else:
            if (
                not isinstance(env_ids, torch.Tensor)
                or env_ids.device.type != "cpu"
                or env_ids.shape != (1,)
            ):
                return False
            env_idx = int(env_ids[0].item())
            if not 0 <= env_idx < num_envs:
                return False
        force_t = getattr(composer, "composed_force_as_torch", None)
        torque_t = getattr(composer, "composed_torque_as_torch", None)
        if (
            not isinstance(force_t, torch.Tensor)
            or not isinstance(torque_t, torch.Tensor)
            or force_t.device.type != "cpu"
            or torque_t.device.type != "cpu"
            or force_t.dtype != torch.float32
            or torque_t.dtype != torch.float32
            or force_t.shape != (num_envs, 1, 3)
            or torque_t.shape != (num_envs, 1, 3)
        ):
            return False
        get_quat = getattr(composer, "_get_link_quaternion_fn", None)
        if not callable(get_quat):
            return False
        cached = obj._cpu_wrench_command = {
            "composer": composer,
            "force_np": force_t.numpy(),
            "torque_np": torque_t.numpy(),
            "get_quat": get_quat,
            "env_idx": env_idx,
            "num_envs": num_envs,
            "wp_context": wp_ctx,
        }
        obj._cpu_wrench_fast = (
            composer,
            wp_ctx,
            cached["force_np"][env_idx, 0],
            cached["torque_np"][env_idx, 0],
        )

    fast_cache = getattr(obj.body, "_rbench_fast_cache", None)
    if fast_cache is not None:
        rot = fast_cache[0][5][fast_cache[1][obj.body_index]]
        r0, r1, r2 = rot[0], rot[1], rot[2]
        r00, r01, r02 = r0[0], r0[1], r0[2]
        r10, r11, r12 = r1[0], r1[1], r1[2]
        r20, r21, r22 = r2[0], r2[1], r2[2]
    else:
        state_cache = getattr(obj.body, "_rbench_state_cache", None)
        if state_cache is not None:
            q_row = state_cache[2][obj.body_index]
            w, x, y, z = float(q_row[0]), float(q_row[1]), float(q_row[2]), float(q_row[3])
        else:
            import torch

            quaternions = cached["get_quat"]()
            if (
                not isinstance(quaternions, torch.Tensor)
                or quaternions.device.type != "cpu"
                or quaternions.dtype != torch.float32
                or quaternions.requires_grad
                or quaternions.shape != (num_envs, 1, 4)
            ):
                return False
            q_np = quaternions.numpy()
            w = float(q_np[env_idx, 0, 0])
            x = float(q_np[env_idx, 0, 1])
            y = float(q_np[env_idx, 0, 2])
            z = float(q_np[env_idx, 0, 3])
        norm2 = w * w + x * x + y * y + z * z
        if norm2 <= 1e-24:
            return False
        s = 2.0 / norm2
        r00 = 1.0 - s * (y * y + z * z)
        r01 = s * (x * y - z * w)
        r02 = s * (x * z + y * w)
        r10 = s * (x * y + z * w)
        r11 = 1.0 - s * (x * x + z * z)
        r12 = s * (y * z - x * w)
        r20 = s * (x * z - y * w)
        r21 = s * (y * z + x * w)
        r22 = 1.0 - s * (x * x + y * y)
    # Body-frame wrench = R(q)^T @ world_vector (exact equivalent of wp.quat_rotate_inv).
    f_dst = cached["force_np"][env_idx, 0]
    f_dst[0] = r00 * fx + r10 * fy + r20 * fz
    f_dst[1] = r01 * fx + r11 * fy + r21 * fz
    f_dst[2] = r02 * fx + r12 * fy + r22 * fz
    t_dst = cached["torque_np"][env_idx, 0]
    t_dst[0] = r00 * tx + r10 * ty + r20 * tz
    t_dst[1] = r01 * tx + r11 * ty + r21 * tz
    t_dst[2] = r02 * tx + r12 * ty + r22 * tz
    composer._active = True
    return True


def _apply_cpu_wrench_fast(obj, fx, fy, fz, tx, ty, tz):
    """Zero-validation fast path for finite wrenches already checked by apply_devices."""
    fast_cmd = obj._cpu_wrench_fast
    if fast_cmd is None:
        return False
    composer, wp_ctx, f_dst, t_dst = fast_cmd
    body = obj.body
    if body.instantaneous_wrench_composer is not composer:
        return False
    if wp_ctx is not None:
        wp_rt = getattr(wp_ctx, "runtime", None)
        if wp_rt is not None and (not hasattr(wp_rt, "tape") or wp_rt.tape is not None):
            return False
    fast_cache = body._rbench_fast_cache
    if fast_cache is None:
        return False
    if (
        abs(fx) > _F32_MAX
        or abs(fy) > _F32_MAX
        or abs(fz) > _F32_MAX
        or abs(tx) > _F32_MAX
        or abs(ty) > _F32_MAX
        or abs(tz) > _F32_MAX
    ):
        return False
    rot = fast_cache[0][5][fast_cache[1][obj.body_index]]
    r0, r1, r2 = rot[0], rot[1], rot[2]
    f_dst[0] = r0[0] * fx + r1[0] * fy + r2[0] * fz
    f_dst[1] = r0[1] * fx + r1[1] * fy + r2[1] * fz
    f_dst[2] = r0[2] * fx + r1[2] * fy + r2[2] * fz
    t_dst[0] = r0[0] * tx + r1[0] * ty + r2[0] * tz
    t_dst[1] = r0[1] * tx + r1[1] * ty + r2[1] * tz
    t_dst[2] = r0[2] * tx + r1[2] * ty + r2[2] * tz
    composer._active = True
    return True


def _grasped(contact, distance, finger_gap):
    """Prefer measured bilateral contact over the legacy narrow-object heuristic.

    This indicates finger engagement, not a certified stable grasp. Lift and
    transport still require physical verification from motion observations.
    """
    if contact is not None:
        return contact_engagement_n(contact) > 0.1
    return distance < 0.055 and finger_gap < 0.055


def _translate_entity_state(world_state, offset):
    x, y, z = offset
    if x or y or z:
        local = dict(world_state)
        p = local.get("position")
        if p is not None:
            local["position"] = [p[0] - x, p[1] - y, p[2] - z]
        for key in (
            "grasp_position",
            "handle_position",
            "moving_position",
            "center_of_mass_w",
        ):
            v = local.get(key)
            if v is not None:
                local[key] = [v[0] - x, v[1] - y, v[2] - z]
        fz = local.get("floor_z")
        if fz is not None:
            local["floor_z"] = fz - z
        sb = local.get("surface_bounds_w")
        if sb is not None:
            local["surface_bounds_w"] = tuple([p[0] - x, p[1] - y, p[2] - z] for p in sb)
        scp = local.get("support_contact_points_w")
        if scp is not None:
            local["support_contact_points_w"] = {
                name: [([p[0] - x, p[1] - y, p[2] - z], force) for p, force in contacts]
                for name, contacts in scp.items()
            }
        return local
    local = dict(world_state)
    for key in ("position", "grasp_position", "handle_position", "moving_position"):
        v = local.get(key)
        if v is not None and type(v) is not list:
            local[key] = list(v)
    return local


def read_shared_state(body):
    "Copy the SDK batched body state into owned rows, preserving its frame conventions."
    data = body.data
    pose = data.root_link_pose_w
    return (
        pose[:, :3].tolist(),
        data.root_vel_w.tolist(),
        pose[:, 3:7].tolist(),
        data.root_link_vel_w[:, :3].tolist(),
    )


@cache
def _scene_rigid_object_type():
    from isaaclab.assets import RigidObject

    if not (
        hasattr(RigidObject, "instantaneous_wrench_composer")
        and hasattr(RigidObject, "permanent_wrench_composer")
    ):
        return RigidObject

    class SceneRigidObject(RigidObject):
        def write_data_to_sim(self):
            # An inactive composer has already cleared its force and torque buffers.
            composers = getattr(self, "_rbench_composers", None)
            if composers is None:
                inst = self.instantaneous_wrench_composer
                perm = self.permanent_wrench_composer
                if hasattr(inst, "_active") and hasattr(perm, "_active"):
                    composers = self._rbench_composers = (inst, perm)
                else:
                    if inst.active or perm.active:
                        super().write_data_to_sim()
                    return
            else:
                inst, perm = composers
            if not (inst._active or perm._active):
                return
            if True:
                fast = getattr(self, "_rbench_cpu_inst_fast", None)
                if fast is None:
                    fast = (
                        str(getattr(inst, "device", None)) == "cpu"
                        and hasattr(inst, "composed_force_as_torch")
                        and hasattr(inst, "composed_torque_as_torch")
                        and hasattr(self, "_ALL_INDICES")
                    )
                    self._rbench_cpu_inst_fast = fast
                if fast and inst.active and not perm.active:
                    force_t = inst.composed_force_as_torch
                    torque_t = inst.composed_torque_as_torch
                    desc = getattr(self, "_rbench_wrench_desc", None)
                    if desc is None:
                        view = self.root_physx_view
                        frontend = getattr(view, "_frontend", None)
                        backend = getattr(view, "_backend", None)
                        if (
                            type(frontend).__name__ == "FrontendTorch"
                            and backend is not None
                            and force_t.device.type == "cpu"
                            and torque_t.device.type == "cpu"
                            and force_t.is_contiguous()
                            and torque_t.is_contiguous()
                            and self._ALL_INDICES.device.type == "cpu"
                        ):
                            f_view = force_t.view(-1, 3)
                            t_view = torque_t.view(-1, 3)
                            c_idx = frontend.as_contiguous_uint32(self._ALL_INDICES)
                            desc = self._rbench_wrench_desc = (
                                backend.apply_forces_and_torques_at_position,
                                frontend.get_tensor_desc(f_view),
                                frontend.get_tensor_desc(t_view),
                                frontend.get_tensor_desc(c_idx),
                                force_t.data_ptr(),
                                torque_t.data_ptr(),
                                self._ALL_INDICES,
                                f_view,
                                t_view,
                                c_idx,
                                force_t.numpy(),
                                torque_t.numpy(),
                            )
                        else:
                            desc = self._rbench_wrench_desc = False
                    if (
                        desc
                        and force_t.data_ptr() == desc[4]
                        and torque_t.data_ptr() == desc[5]
                        and self._ALL_INDICES is desc[6]
                    ):
                        if not desc[0](desc[1], desc[2], None, desc[3], False):
                            raise RuntimeError(
                                "Failed to apply forces and torques at pos in backend"
                            )
                        desc[10].fill(0.0)
                        desc[11].fill(0.0)
                        inst._active = False
                    else:
                        self.root_physx_view.apply_forces_and_torques_at_position(
                            force_data=force_t.view(-1, 3),
                            torque_data=torque_t.view(-1, 3),
                            position_data=None,
                            indices=self._ALL_INDICES,
                            is_global=False,
                        )
                        force_t.zero_()
                        torque_t.zero_()
                        inst._active = False
                else:
                    super().write_data_to_sim()

        def update(self, dt: float):
            # Opted-in bodies need fresh SDK poses for world-frame wrenches.
            if not getattr(self, "_rbench_batched", False) or getattr(
                self, "_rbench_refresh_batched_wrench_pose", False
            ):
                super().update(dt)

        def refresh_unbatched(self, dt: float):
            super().update(dt)

    return SceneRigidObject


class RigidStateBatch:
    """Read existing rigid bodies together, independent of per-environment topology."""

    def __init__(self, bodies, sensors=()):
        from isaaclab.assets.rigid_object import RigidObjectData

        self.bodies = tuple(bodies)
        for body in self.bodies:
            body._rbench_batched = True
        paths = [path for body in self.bodies for path in body.root_physx_view.prim_paths]
        self.view = self.bodies[0]._physics_sim_view.create_rigid_body_view(paths)
        rows = {path: index for index, path in enumerate(self.view.prim_paths)}
        if len(rows) != len(paths) or set(rows) != set(paths):
            raise RuntimeError("rigid state batch does not match the registered bodies")
        self.indices = tuple(
            tuple(rows[path] for path in body.root_physx_view.prim_paths) for body in self.bodies
        )
        self.data = RigidObjectData(self.view, self.bodies[0].device)
        self._num_rows = len(paths)
        self._row_halves = None
        self._row_offsets = None
        self._row_gen = 0
        groups = {}
        for sensor in sensors:
            if _instant_contact_sensor(sensor) and sensor.num_bodies == 1:
                key = (sensor.contact_physx_view.filter_count, sensor._sim_physics_dt)
                groups.setdefault(key, []).append(sensor)
        self.sensors = tuple(sensor for members in groups.values() for sensor in members)
        if self.sensors:
            import torch

            self.cfg = self.sensors[0].cfg
            self._is_visualizing = False
            # Let the SDK update all compatible sensor clocks in one tensor operation.
            for field in ("_timestamp", "_timestamp_last_update", "_is_outdated"):
                values = torch.cat([getattr(sensor, field) for sensor in self.sensors])
                setattr(self, field, values)
                start = 0
                for sensor in self.sensors:
                    count = len(getattr(sensor, field))
                    setattr(sensor, field, values[start : start + count])
                    start += count
        self.contacts = []
        for (count, dt), members in groups.items():
            if len(members) == 1:
                view = members[0].contact_physx_view
                indices = (tuple(range(len(view.sensor_paths))),)
            else:
                view = self.bodies[0]._physics_sim_view.create_rigid_contact_view(
                    [sensor.cfg.prim_path.replace(".*", "*") for sensor in members],
                    [
                        [path.replace(".*", "*") for path in sensor.cfg.filter_prim_paths_expr]
                        for sensor in members
                    ],
                )
                rows = {path: index for index, path in enumerate(view.sensor_paths)}
                paths = [
                    path for sensor in members for path in sensor.contact_physx_view.sensor_paths
                ]
                if view.filter_count != count or len(rows) != len(paths) or set(rows) != set(paths):
                    raise RuntimeError("contact state batch does not match the original sensors")
                indices = [
                    tuple(rows[path] for path in sensor.contact_physx_view.sensor_paths)
                    for sensor in members
                ]
            self.contacts.append((view, dt, tuple(zip(members, indices))))

    def update(self, dt, force_recompute=False):
        from isaaclab.sensors.sensor_base import SensorBase

        self._is_visualizing = any(sensor._is_visualizing for sensor in self.sensors)
        SensorBase.update(self, dt, force_recompute=force_recompute)

    def _update_outdated_buffers(self):
        for sensor in self.sensors:
            sensor._update_outdated_buffers()

    def reset(self, env_ids=None):
        self._prev_contact_rows = None
        for sensor in self.sensors:
            sensor.reset(env_ids)

    def _register_row(self, row_idx, half_size, offset):
        if len(half_size) == 3:
            if self._row_halves is None:
                self._row_halves = np.zeros((self._num_rows, 3), dtype=np.float64)
            self._row_halves[row_idx, 0] = half_size[0]
            self._row_halves[row_idx, 1] = half_size[1]
            self._row_halves[row_idx, 2] = half_size[2]
        if offset is not None:
            if self._row_offsets is None:
                self._row_offsets = np.zeros((self._num_rows, 3), dtype=np.float64)
            self._row_offsets[row_idx, 0] = offset[0]
            self._row_offsets[row_idx, 1] = offset[1]
            self._row_offsets[row_idx, 2] = offset[2]

    def render_poses_list(self):
        tf_np = getattr(self, "_latest_tf_np", None)
        if tf_np is not None:
            return tf_np[:, (0, 1, 2, 6, 3, 4, 5)].tolist()
        return self.data.root_link_pose_w.cpu().tolist()

    def refresh(self, dt):
        self.data.update(dt)
        self._latest_tf_np = None
        for sensor in self.sensors:
            sensor._rbench_state_cache = None
            sensor._rbench_contact_norms = None
            sensor._rbench_contact_np = None
        data = self.data
        view = getattr(self, "view", None)
        if (
            view is not None
            and getattr(data, "device", None) == "cpu"
            and hasattr(view, "get_transforms")
            and hasattr(view, "get_velocities")
        ):
            if getattr(self, "_com_check_data_id", None) != id(data):
                self._com_check_data_id = id(data)
                com = getattr(data, "body_com_pos_b", None)
                if com is not None and bool(com.abs().max().item() > 0.0):
                    self._has_nonzero_com = True
                    self._neg_com_np = -com[:, 0].numpy().astype(np.float64)
                else:
                    self._has_nonzero_com = False
                    self._neg_com_np = None
                self._rot_buf = np.empty((len(view.prim_paths), 3, 3), dtype=np.float64)
            tf_np = view.get_transforms().numpy()
            vel_np = view.get_velocities().numpy()
            self._latest_tf_np = tf_np
            qx = tf_np[:, 3].astype(np.float64)
            qy = tf_np[:, 4].astype(np.float64)
            qz = tf_np[:, 5].astype(np.float64)
            qw = tf_np[:, 6].astype(np.float64)
            s = 2.0 / (qw * qw + qx * qx + qy * qy + qz * qz)
            R_np = self._rot_buf
            if R_np.shape[0] != tf_np.shape[0]:
                R_np = self._rot_buf = np.empty((tf_np.shape[0], 3, 3), dtype=np.float64)
            xx, yy, zz = s * qx * qx, s * qy * qy, s * qz * qz
            xy, xz, yz = s * qx * qy, s * qx * qz, s * qy * qz
            wx, wy, wz = s * qw * qx, s * qw * qy, s * qw * qz
            R_np[:, 0, 0] = 1.0 - (yy + zz)
            R_np[:, 0, 1] = xy - wz
            R_np[:, 0, 2] = xz + wy
            R_np[:, 1, 0] = xy + wz
            R_np[:, 1, 1] = 1.0 - (xx + zz)
            R_np[:, 1, 2] = yz - wx
            R_np[:, 2, 0] = xz - wy
            R_np[:, 2, 1] = yz + wx
            R_np[:, 2, 2] = 1.0 - (xx + yy)
            if self._has_nonzero_com:
                r_com = np.einsum("nij,nj->ni", R_np, self._neg_com_np)
                lvel_np = vel_np[:, :3] + np.cross(vel_np[:, 3:6], r_com)
                link_velocities = lvel_np.tolist()
            else:
                link_velocities = None
            row_offsets = getattr(self, "_row_offsets", None)
            positions = None if row_offsets is not None else tf_np[:, :3].tolist()
            lin_vels = vel_np[:, :3].tolist()
            ang_vels = vel_np[:, 3:6].tolist()
            orientations = tf_np[:, (6, 3, 4, 5)].tolist()
            if link_velocities is None:
                link_velocities = lin_vels
            rotations = R_np.tolist()
            row_halves = getattr(self, "_row_halves", None)
            extents_list = (
                [tuple(r) for r in np.einsum("nij,nj->ni", np.abs(R_np), row_halves).tolist()]
                if row_halves is not None
                else None
            )
            local_positions = (
                (tf_np[:, :3] - row_offsets).tolist() if row_offsets is not None else None
            )
            self._row_gen = getattr(self, "_row_gen", 0) + 1
            fast_rows = [
                positions,
                lin_vels,
                ang_vels,
                orientations,
                link_velocities,
                rotations,
                extents_list,
                local_positions,
            ]
            for body, indices in zip(self.bodies, self.indices):
                body._rbench_fast_cache = (fast_rows, indices, self)
                body._rbench_state_cache = None
        else:
            pose = data.root_link_pose_w
            vel = data.root_vel_w
            if getattr(self, "_com_check_data_id", None) != id(data):
                self._com_check_data_id = id(data)
                self._all_moving_streak = 0
                com = getattr(data, "body_com_pos_b", None)
                self._has_nonzero_com = True if com is None else bool(com.abs().max().item() > 0.0)
            has_com = self._has_nonzero_com
            prev = (
                getattr(self, "_prev_rigid_rows", None)
                if getattr(self, "_prev_data_id", None) == id(data)
                else None
            )
            streak = getattr(self, "_all_moving_streak", 0)
            if prev is not None and streak >= 3 and (streak & 31) != 0:
                self._all_moving_streak = streak + 1
                pose_rows = pose.tolist()
                vel_rows = vel.tolist()
                lvel_rows = (
                    data.root_link_vel_w[:, :3].tolist()
                    if has_com
                    else [row[:3] for row in vel_rows]
                )
                states = (
                    [row[:3] for row in pose_rows],
                    vel_rows,
                    [row[3:7] for row in pose_rows],
                    lvel_rows,
                )
            elif prev is not None and hasattr(pose, "shape") and prev[0].shape == pose.shape:
                same = ((pose == prev[0]).all(dim=-1) & (vel == 0).all(dim=-1)).tolist()
                prev_pos, _, prev_ori, _ = prev[1]
                zero_vel = [[0.0] * 6] * len(same)
                zero_link_vel = [[0.0] * 3] * len(same)
                if all(same):
                    self._all_moving_streak = 0
                    states = (prev_pos, zero_vel, prev_ori, zero_link_vel)
                    self._prev_rigid_rows = (prev[0], states)
                else:
                    chg_idx = [i for i, s in enumerate(same) if not s]
                    if len(chg_idx) * 2 >= len(same):
                        self._all_moving_streak = streak + 1
                        pose_rows = pose.tolist()
                        vel_rows = vel.tolist()
                        lvel_rows = (
                            data.root_link_vel_w[:, :3].tolist()
                            if has_com
                            else [row[:3] for row in vel_rows]
                        )
                        states = (
                            [row[:3] for row in pose_rows],
                            vel_rows,
                            [row[3:7] for row in pose_rows],
                            lvel_rows,
                        )
                    else:
                        self._all_moving_streak = 0
                        chg_pose = pose[chg_idx].tolist()
                        chg_vel = vel[chg_idx].tolist()
                        chg_lvel = (
                            data.root_link_vel_w[chg_idx, :3].tolist()
                            if has_com
                            else [row[:3] for row in chg_vel]
                        )
                        new_pos = prev_pos.copy()
                        new_ori = prev_ori.copy()
                        for k, idx in enumerate(chg_idx):
                            pr = chg_pose[k]
                            new_pos[idx] = pr[:3]
                            new_ori[idx] = pr[3:7]
                            zero_vel[idx] = chg_vel[k]
                            zero_link_vel[idx] = chg_lvel[k]
                        states = (new_pos, zero_vel, new_ori, zero_link_vel)
                    self._prev_rigid_rows = (pose.clone(), states)
            else:
                self._all_moving_streak = 0
                pose_rows = pose.tolist()
                vel_rows = vel.tolist()
                lvel_rows = (
                    data.root_link_vel_w[:, :3].tolist()
                    if has_com
                    else [row[:3] for row in vel_rows]
                )
                states = (
                    [row[:3] for row in pose_rows],
                    vel_rows,
                    [row[3:7] for row in pose_rows],
                    lvel_rows,
                )
                if hasattr(pose, "clone"):
                    self._prev_data_id = id(data)
                    self._prev_rigid_rows = (pose.clone(), states)
            positions, velocities, orientations, link_velocities = states
            for body, indices in zip(self.bodies, self.indices):
                body._rbench_fast_cache = None
                if len(indices) == 1:
                    index = indices[0]
                    body._rbench_state_cache = (
                        [positions[index]],
                        [velocities[index]],
                        [orientations[index]],
                        [link_velocities[index]],
                    )
                else:
                    body._rbench_state_cache = tuple(
                        [rows[index] for index in indices] for rows in states
                    )
        for view, contact_dt, members in self.contacts:
            raw_matrix = view.get_contact_force_matrix(dt=contact_dt)
            raw_forces = view.get_net_contact_forces(dt=contact_dt)
            if raw_matrix.dim() == 4 and raw_matrix.shape[1] == 1:
                raw_matrix = raw_matrix.squeeze(1)
            if raw_forces.dim() == 3 and raw_forces.shape[1] == 1:
                raw_forces = raw_forces.squeeze(1)
            mat_np = raw_matrix.numpy()
            net_np = raw_forces.numpy()
            mat_sq = (mat_np * mat_np).sum(axis=-1)
            row_nz_np = mat_sq.any(axis=-1)
            row_nz = row_nz_np.tolist()
            n_rows = len(row_nz)
            net_sq = (net_np * net_np).sum(axis=-1)
            net_nz = net_sq > 0.0
            if net_nz.any():
                net_norms_np = np.zeros(n_rows, dtype=np.float64)
                net_norms_np[net_nz] = np.sqrt(net_sq[net_nz])
                net_norms = net_norms_np.tolist()
            else:
                net_norms = [0.0] * n_rows
            if row_nz_np.any():
                mat_norms = [None] * n_rows
                nz_idx = np.flatnonzero(row_nz_np)
                nz_norms = np.sqrt(mat_sq[nz_idx]).tolist()
                for k, r in enumerate(nz_idx.tolist()):
                    mat_norms[r] = nz_norms[k]
            else:
                mat_norms = None
            for sensor, indices in members:
                sensor._rbench_contact_np = (mat_np, mat_norms, net_norms, indices, row_nz)


def _instant_contact_sensor(sensor):
    cfg = sensor.cfg
    return (
        sensor.device == "cpu"
        and cfg.history_length == 0
        and cfg.update_period == 0
        and not any(
            (
                cfg.track_pose,
                cfg.track_air_time,
                cfg.track_contact_points,
                getattr(cfg, "track_friction_forces", False),
            )
        )
    )


def _shared_contact_rows(sensor):
    """Read instantaneous CPU contact forces; retain SDK updates for stateful sensors."""
    if _instant_contact_sensor(sensor):
        view = sensor.contact_physx_view
        dt = sensor._sim_physics_dt
        return (
            view.get_contact_force_matrix(dt=dt)
            .view(-1, sensor.num_bodies, view.filter_count, 3)
            .tolist(),
            view.get_net_contact_forces(dt=dt).view(-1, sensor.num_bodies, 3).tolist(),
        )
    data = sensor.data
    return data.force_matrix_w.cpu().tolist(), data.net_forces_w.cpu().tolist()


class SceneObject:
    def __init__(self, spec, sim, path, *, body=None, contact=None):
        self.spec, self.sim, self.prim_path = spec, sim, path
        self.body, self.contact = body, contact
        if body is not None and spec.parameters.get("refresh_batched_wrench_pose", False):
            body._rbench_refresh_batched_wrench_pose = True
        self.body_index = self.contact_index = 0
        self.body_batch_size = self.contact_batch_size = 1
        self.orientation = tuple(spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        self.support_names = ()
        self.support_filter_indices = {}
        self.robot_filter_count = 0
        self.visual_inputs = {}
        self.visual_state = {}
        self.part_collision_state = {}
        self._index_parts()
        self._visual_stage = None
        self._visual_prims = {}
        self._visual_xform_ops = {}
        self.defer_visual_usd = False
        self._part_visual_meta = {}
        self._visual_revision = 0
        self._part_visual_revisions = {}
        self._part_field_revisions = {}
        self._cached_half_size = self._half_size()
        self._static_state_base = None
        self._cached_quat = None
        self._cached_rotation = None
        self._cached_extent = None
        self._grasp_local_offset = self.spec.parameters.get("grasp_local_offset_m")
        self._grasp_offset_m = self.spec.parameters.get("grasp_offset_m", 0.035)
        self._place_offset_m = self.spec.parameters.get("place_offset_m", 0.06)
        self._support_height_m = self.spec.parameters.get("support_height_m")
        self._floor_half_height = self.spec.parameters.get("floor_half_height", 0.008)
        self._is_movable_container = self.spec.role == "movable_container"
        self._role = self.spec.role
        self._cached_state_pair = None
        self._cached_dyn_pair = None
        self._support_items = None
        self._zero_sup_n = None
        self._zero_sup_w = None
        self._batch_reg = None
        self._batch_reg_offset = None
        self._batch_reg_gen = -1
        self._cpu_wrench_command = None
        self._cpu_wrench_fast = None
        self._fast_row_i = -1
        self._fast_contact_row_i = -1

    def _index_parts(self):
        # Hierarchy is fixed for an object's lifetime. Keep the original mappings
        # so changes to a part's safety metadata still reach validation.
        self._flat_parts = {p["name"]: p for p in self.spec.parameters.get("parts", [])}
        self._visual_parts = dict(self._flat_parts)
        for group in ("fixed", "moving"):
            self._visual_parts.update(
                {group + "/" + p["name"]: p for p in self.spec.parameters.get(group + "_parts", [])}
            )

    @staticmethod
    def _remember_visual_property(stage, visual_inputs, prim, name):
        """Preserve the edit-layer opinion, including an absent authored property."""
        fast = visual_inputs.get(("remembered_fast", ""))
        item = (prim, name)
        if fast is not None and item in fast:
            return
        target = stage.GetEditTarget()
        index = visual_inputs.get(("original_property_index", ""))
        if index is None or index[0] != target:
            index = visual_inputs[("original_property_index", "")] = (target, set())
            fast = visual_inputs[("remembered_fast", "")] = index[1]
        elif fast is None:
            fast = visual_inputs[("remembered_fast", "")] = index[1]
        if item in index[1]:
            return
        path = target.MapToSpecPath(prim.GetPath().AppendProperty(name))
        layer = target.GetLayer()
        records = visual_inputs.setdefault(("original_properties", ""), {})
        key = (layer.identifier, str(path))
        if key in records:
            index[1].add(item)
            return
        backup = None
        if layer.GetPropertyAtPath(path):
            from pxr import Sdf

            backup = Sdf.Layer.CreateAnonymous("visual-property")
            Sdf.CreatePrimInLayer(backup, path.GetPrimPath())
            if not Sdf.CopySpec(layer, path, backup, path):
                raise RuntimeError("could not preserve visual property: " + str(path))
        records[key] = (layer, path, backup)
        index[1].add(item)

    @staticmethod
    def _remember_visual_prim(stage, visual_inputs, path):
        """Preserve a material instance root before defining or editing it."""
        from pxr import Sdf

        target = stage.GetEditTarget()
        path = target.MapToSpecPath(Sdf.Path(path))
        layer = target.GetLayer()
        records = visual_inputs.setdefault(("original_prims", ""), {})
        key = (layer.identifier, str(path))
        if key in records:
            return
        backup = None
        if layer.GetPrimAtPath(path):
            backup = Sdf.Layer.CreateAnonymous("visual-prim")
            Sdf.CreatePrimInLayer(backup, path.GetParentPath())
            if not Sdf.CopySpec(layer, path, backup, path):
                raise RuntimeError("could not preserve visual prim: " + str(path))
        ancestors = []
        parent = path.GetParentPath()
        while parent != Sdf.Path.absoluteRootPath and not stage.GetPrimAtPath(parent):
            ancestors.append(parent)
            parent = parent.GetParentPath()
        records[key] = (layer, path, backup, ancestors)

    @staticmethod
    def _remember_visual_metadata(stage, visual_inputs, prim, name):
        target = stage.GetEditTarget()
        path = target.MapToSpecPath(prim.GetPath())
        layer = target.GetLayer()
        records = visual_inputs.setdefault(("original_metadata", ""), {})
        key = (layer.identifier, str(path), name)
        if key not in records:
            spec = layer.GetPrimAtPath(path)
            value = spec.GetInfo(name) if spec and spec.HasInfo(name) else None
            records[key] = (layer, path, name, value)

    @staticmethod
    def restore_visual_inputs(visual_inputs):
        """Restore only opinions changed by visual commands in this replica."""
        from pxr import Sdf

        with Sdf.ChangeBlock():
            for layer, path, name, value in visual_inputs.get(
                ("original_metadata", ""), {}
            ).values():
                spec = layer.GetPrimAtPath(path)
                if spec:
                    if value is None:
                        spec.ClearInfo(name)
                    else:
                        spec.SetInfo(name, value)
            for layer, path, backup in visual_inputs.get(("original_properties", ""), {}).values():
                prop = layer.GetPropertyAtPath(path)
                if prop:
                    prop.owner.RemoveProperty(prop)
                if backup is not None and not Sdf.CopySpec(backup, path, layer, path):
                    raise RuntimeError("could not restore visual property: " + str(path))
            for layer, path, backup, ancestors in visual_inputs.get(
                ("original_prims", ""), {}
            ).values():
                if layer.GetPrimAtPath(path):
                    edits = Sdf.BatchNamespaceEdit()
                    edits.Add(path, Sdf.Path.emptyPath)
                    if not layer.Apply(edits):
                        raise RuntimeError(
                            "could not remove visual material instance: " + str(path)
                        )
                if backup is not None and not Sdf.CopySpec(backup, path, layer, path):
                    raise RuntimeError("could not restore visual material instance: " + str(path))
                for parent in ancestors:
                    spec = layer.GetPrimAtPath(parent)
                    if spec and not spec.nameChildren and not spec.properties:
                        edits = Sdf.BatchNamespaceEdit()
                        edits.Add(parent, Sdf.Path.emptyPath)
                        if not layer.Apply(edits):
                            raise RuntimeError(
                                "could not remove empty visual scope: " + str(parent)
                            )
        visual_inputs.clear()

    def _clear_visual_cache(self):
        if not self.defer_visual_usd and self._visual_stage is getattr(self.sim, "stage", None):
            self.restore_visual_inputs(self.visual_inputs)
        self._visual_stage = None
        self._visual_prims.clear()
        self._visual_xform_ops.clear()
        self._part_visual_meta.clear()
        self.visual_inputs.clear()
        self.visual_state.clear()
        self.part_collision_state.clear()
        self._visual_revision = 0
        self._part_visual_revisions.clear()
        self._part_field_revisions.clear()

    def _ensure_visual_stage(self):
        if self._visual_stage is not self.sim.stage:
            self._clear_visual_cache()
            self._visual_stage = self.sim.stage

    def validate_part_collision(self, command):
        parts = self._flat_parts
        allowed = self.spec.parameters.get("mutable_collision_parts", ())
        if (
            command.entity_id != self.spec.entity_id
            or not command.part_id
            or command.part_id not in allowed
            or command.part_id not in parts
            or not parts[command.part_id].get("collision", True)
            or type(command.enabled) is not bool
        ):
            raise ValueError("collision changes require an explicitly mutable collider part")

    def apply_part_collision(self, command):
        from pxr import Usd, UsdPhysics

        self.validate_part_collision(command)
        self._ensure_visual_stage()
        if self.part_collision_state.get(command.part_id) == command.enabled:
            return
        prim = self.sim.stage.GetPrimAtPath(self.prim_path + "/" + command.part_id)
        colliders = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
        if not colliders:
            raise ValueError("mutable collider part has no authored collision geometry")
        for collider in colliders:
            UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Set(command.enabled)
        self.part_collision_state[command.part_id] = command.enabled

    def validate_visual(self, command):
        if command.material_mode is not None:
            if any(
                getattr(command, field) is not None
                for field in (
                    "scale",
                    "translation",
                    "opacity",
                    "orientation_wxyz",
                    "emissive_color",
                    "mesh_points",
                    "mesh_uvs",
                    "mesh_colors",
                    "roughness",
                )
            ):
                raise ValueError(
                    "material style and geometric visual changes require separate commands"
                )
            if command.material_mode not in {"original", "source", "solid", "texture"}:
                raise ValueError("unknown material mode")
            if command.material_mode != "original" and command.color is None:
                raise ValueError("material style requires a color")
            if command.material_mode == "texture":
                from pathlib import Path

                if not command.texture_path or not Path(command.texture_path).is_file():
                    raise FileNotFoundError(command.texture_path)
        parts = self._visual_parts
        if command.part_id and command.part_id not in parts:
            raise ValueError("visual part must be declared")
        if any(
            value is not None
            for value in (
                command.scale,
                command.translation,
                command.orientation_wxyz,
                command.mesh_points,
                command.mesh_uvs,
                command.mesh_colors,
            )
        ):
            if not command.part_id or parts[command.part_id].get("collision", True):
                raise ValueError("visual transforms require a noncolliding part")
        for key in ("color", "scale", "translation", "emissive_color"):
            value = getattr(command, key)
            if value is not None and (len(value) != 3 or any(not isfinite(v) for v in value)):
                raise ValueError("visual values require finite triples")
        if command.mesh_points is not None and not _finite_visual_rows(command.mesh_points, 3):
            raise ValueError("visual mesh points require at least three finite xyz vertices")
        if command.mesh_uvs is not None and not _finite_visual_rows(command.mesh_uvs, 2):
            raise ValueError("visual UVs require finite pairs")
        colors = command.mesh_colors
        if isinstance(colors, np.ndarray):
            valid_colors = (
                colors.ndim == 2
                and colors.shape[0] >= 3
                and colors.shape[1] == 3
                and colors.dtype.kind in "bfiu"
                and np.all((colors >= 0) & (colors <= 1))
            )
        else:
            valid_colors = colors is None or (
                len(colors) >= 3
                and all(len(p) == 3 and all(isfinite(v) and 0 <= v <= 1 for v in p) for p in colors)
            )
        if not valid_colors:
            raise ValueError("visual mesh colors require finite RGB triples in [0,1]")
        if command.roughness is not None and (
            not isfinite(command.roughness) or not 0 <= command.roughness <= 1
        ):
            raise ValueError("visual roughness requires [0,1]")
        if command.orientation_wxyz is not None:
            value = command.orientation_wxyz
            if (
                len(value) != 4
                or any(not isfinite(v) for v in value)
                or sum(v * v for v in value) < 1e-12
            ):
                raise ValueError("visual orientation requires a finite nonzero wxyz quaternion")
        if command.color is not None and any(not 0 <= v <= 1 for v in command.color):
            raise ValueError("visual RGB requires [0,1]")
        if command.emissive_color is not None and min(command.emissive_color) < 0:
            raise ValueError("visual emission must be nonnegative")
        if command.scale is not None and min(command.scale) <= 0:
            raise ValueError("visual scale must be positive")
        if command.opacity is not None and (
            not isfinite(command.opacity) or not 0 <= command.opacity <= 1
        ):
            raise ValueError("visual opacity requires [0,1]")

    def apply_visual(self, command):
        self.validate_visual(command)
        self._apply_validated_visual(command)

    def _validate_deferred_visual_meta(self, command):
        """Validate stage-backed shader/mesh contracts once per part when USD writes are deferred."""
        part_id = command.part_id
        meta = self._part_visual_meta.get(part_id)
        if meta is None:
            from pxr import Usd, UsdGeom, UsdShade

            stage = self.sim.stage
            path = self.prim_path + ("/" + part_id if part_id else "")
            prim = stage.GetPrimAtPath(path)
            shader_inputs = set()
            for item in Usd.PrimRange(prim):
                if item.IsA(UsdShade.Shader):
                    sh = UsdShade.Shader(item)
                    for attr in ("diffuseColor", "opacity", "emissiveColor", "roughness"):
                        if sh.GetInput(attr):
                            shader_inputs.add(attr)
            geom_prim = stage.GetPrimAtPath(path + "/geometry")
            geom_mesh = (
                UsdGeom.Mesh(geom_prim) if geom_prim and geom_prim.IsA(UsdGeom.Mesh) else None
            )
            pts_mesh = UsdGeom.Mesh(prim) if prim and prim.IsA(UsdGeom.Mesh) else geom_mesh
            pts_count = len(pts_mesh.GetPointsAttr().Get() or ()) if pts_mesh else None
            geom_count = len(geom_mesh.GetPointsAttr().Get() or ()) if geom_mesh else None
            has_vertex_color = False
            if geom_mesh:
                disp_col = UsdGeom.PrimvarsAPI(geom_mesh).GetPrimvar("displayColor")
                has_vertex_color = bool(
                    disp_col and disp_col.GetInterpolation() == UsdGeom.Tokens.vertex
                )
            meta = {
                "shader_inputs": frozenset(shader_inputs),
                "pts_count": pts_count,
                "geom_count": geom_count,
                "has_vertex_color": has_vertex_color,
                "material_styles": {},
            }
            self._part_visual_meta[part_id] = meta

        if command.material_mode is not None:
            if command.material_mode == "original":
                return
            flt_key = tuple(command.material_filters or ())
            style_info = meta["material_styles"].get(flt_key)
            if style_info is None:
                from pxr import Usd, UsdGeom, UsdShade

                stage = self.sim.stage
                path = self.prim_path + ("/" + part_id if part_id else "")
                root = stage.GetPrimAtPath(path)
                has_opaque = False
                all_have_mesh = True
                for prim in Usd.PrimRange(root):
                    if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset)):
                        continue
                    prim_path = str(prim.GetPath())
                    if flt_key and not any(tok in prim_path for tok in flt_key):
                        continue
                    if (
                        prim.IsA(UsdGeom.Mesh)
                        and UsdGeom.Imageable(prim).ComputeVisibility() == "invisible"
                    ):
                        continue
                    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                    if not material:
                        continue
                    shader = material.ComputeSurfaceSource()[0]
                    if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
                        continue
                    opacity = shader.GetInput("opacity")
                    if opacity and opacity.Get() is not None and opacity.Get() < 0.95:
                        continue
                    has_opaque = True
                    mesh = prim if prim.IsA(UsdGeom.Mesh) else prim.GetParent()
                    while mesh and not mesh.IsA(UsdGeom.Mesh):
                        mesh = mesh.GetParent()
                    if not mesh:
                        all_have_mesh = False
                style_info = (has_opaque, all_have_mesh)
                meta["material_styles"][flt_key] = style_info
            if not style_info[0]:
                raise ValueError(
                    "No opaque PreviewSurface material selected for " + command.entity_id
                )
            if command.material_mode == "texture" and not style_info[1]:
                raise ValueError("Pattern requires mesh UVs")
            return

        inputs = meta["shader_inputs"]
        if command.color is not None and "diffuseColor" not in inputs:
            raise ValueError("visual color requires an authored PreviewSurface material")
        if command.opacity is not None and "opacity" not in inputs:
            raise ValueError("visual color requires an authored PreviewSurface material")
        if command.emissive_color is not None and "emissiveColor" not in inputs:
            raise ValueError("visual color requires an authored PreviewSurface material")
        if command.roughness is not None and "roughness" not in inputs:
            raise ValueError("visual roughness requires an authored material input")
        if command.mesh_points is not None and meta["pts_count"] != len(command.mesh_points):
            raise ValueError("visual mesh update must preserve the declared vertex count")
        if command.mesh_uvs is not None and meta["geom_count"] != len(command.mesh_uvs):
            raise ValueError("visual UV update must match the declared vertices")
        if command.mesh_colors is not None:
            if meta["geom_count"] != len(command.mesh_colors):
                raise ValueError("visual mesh colors must match the declared vertex count")
            if not meta["has_vertex_color"]:
                raise ValueError("visual mesh colors require authored vertex displayColor")

    def _apply_validated_visual(self, command):
        self._ensure_visual_stage()
        previous = self.visual_state.get(command.part_id, {})
        prev_colors = self.visual_inputs.get((command.part_id, "mesh_colors"))
        colors_changed = False
        if command.mesh_colors is not None:
            if prev_colors is None or not np.array_equal(command.mesh_colors, prev_colors):
                # The asynchronous renderer can borrow this immutable color payload.
                colors = np.array(command.mesh_colors, dtype=np.float32, order="C", copy=True)
                colors.flags.writeable = False
                command = replace(command, mesh_colors=colors)
                colors_changed = True
            else:
                command = replace(command, mesh_colors=prev_colors)
        if command.material_mode is not None:
            changed_fields = ("material_mode", "texture_path", "material_filters", "color")
        else:
            changed = [
                field
                for field in (
                    "color",
                    "scale",
                    "translation",
                    "opacity",
                    "orientation_wxyz",
                    "emissive_color",
                    "mesh_points",
                    "mesh_uvs",
                    "roughness",
                )
                if getattr(command, field) is not None
                and not _visual_value_equal(getattr(command, field), previous.get(field))
            ]
            if colors_changed:
                changed.append("mesh_colors")
            changed_fields = tuple(changed)
            if not changed_fields and command.part_id in self.visual_state:
                return
        if self.defer_visual_usd:
            self._validate_deferred_visual_meta(command)
            if command.material_mode is not None:
                self.visual_state[command.part_id] = {
                    **previous,
                    "material_mode": command.material_mode,
                    "texture_path": command.texture_path,
                    "material_filters": command.material_filters,
                    "color": command.color,
                }
            else:
                updated = dict(previous)
                for field in (
                    "color",
                    "scale",
                    "translation",
                    "opacity",
                    "orientation_wxyz",
                    "emissive_color",
                    "mesh_points",
                    "mesh_uvs",
                    "roughness",
                ):
                    val = getattr(command, field)
                    if val is not None:
                        updated[field] = val
                if command.mesh_colors is not None:
                    if colors_changed:
                        self.visual_inputs[(command.part_id, "mesh_colors")] = command.mesh_colors
                    updated["mesh_color_count"] = len(command.mesh_colors)
                self.visual_state[command.part_id] = updated
        else:
            self.visual_state[command.part_id] = self.update_visual(
                self.sim.stage,
                self.prim_path,
                command,
                self.visual_inputs,
                previous,
                xform_ops=self._visual_xform_ops,
            )
        if changed_fields:
            self._visual_revision += 1
            rev = self._visual_revision
            self._part_visual_revisions[command.part_id] = rev
            field_revs = self._part_field_revisions.setdefault(command.part_id, {})
            for field in changed_fields:
                field_revs[field] = rev

    @staticmethod
    def update_visual(stage, root_path, command, visual_inputs, previous, *, xform_ops=None):
        """Apply a validated appearance command to physics or its visual replica."""
        from pxr import Gf, Usd, UsdGeom, UsdShade

        if command.material_mode is not None:
            SceneObject.apply_material_style(
                stage,
                root_path + ("/" + command.part_id if command.part_id else ""),
                command,
                visual_inputs,
            )
            return {
                **previous,
                "material_mode": command.material_mode,
                "texture_path": command.texture_path,
                "material_filters": command.material_filters,
                "color": command.color,
            }

        updates = {
            key: getattr(command, key)
            for key in (
                "color",
                "scale",
                "translation",
                "opacity",
                "orientation_wxyz",
                "emissive_color",
                "mesh_points",
                "mesh_uvs",
                "roughness",
            )
            if getattr(command, key) is not None
        }
        colors_unchanged = command.mesh_colors is None or np.array_equal(
            command.mesh_colors, visual_inputs.get((command.part_id, "mesh_colors"))
        )
        if (
            updates
            and colors_unchanged
            and all(_visual_value_equal(value, previous.get(key)) for key, value in updates.items())
        ):
            return {**previous, **updates}
        path = root_path + ("/" + command.part_id if command.part_id else "")
        prim_cache = visual_inputs.setdefault(("part_prims", ""), {})
        prim = prim_cache.get(command.part_id)
        if prim is None:
            prim = stage.GetPrimAtPath(path)
            prim_cache[command.part_id] = prim
        for attribute, field, authored in (
            ("diffuseColor", "color", command.color),
            ("opacity", "opacity", command.opacity),
            ("emissiveColor", "emissive_color", command.emissive_color),
        ):
            if authored is None or authored == previous.get(field):
                continue
            key = (command.part_id, attribute)
            if key not in visual_inputs:
                inputs = [
                    UsdShade.Shader(p).GetInput(attribute)
                    for p in Usd.PrimRange(prim)
                    if p.IsA(UsdShade.Shader)
                ]
                inputs = [i for i in inputs if i]
                if not inputs:
                    raise ValueError("visual color requires an authored PreviewSurface material")
                visual_inputs[key] = inputs
            for value in visual_inputs[key]:
                remember_property = SceneObject._remember_visual_property
                connection = value.GetConnectedSource() if attribute == "diffuseColor" else None
                if connection:
                    texture = UsdShade.Shader(connection[0].GetPrim())
                    reference = texture.GetPrim().GetAttribute("rbench:colorReference").Get()
                    base = texture.GetPrim().GetAttribute("rbench:colorBase").Get()
                    if base:
                        darkening = tuple(
                            -min(0.7 * authored[i], max(0, base[i] - authored[i])) for i in range(3)
                        )
                        remember_property(stage, visual_inputs, texture.GetPrim(), "inputs:scale")
                        remember_property(stage, visual_inputs, texture.GetPrim(), "inputs:bias")
                        texture.GetInput("scale").Set(Gf.Vec4f(*darkening, 1))
                        texture.GetInput("bias").Set(Gf.Vec4f(*authored, 0))
                        continue
                    if reference:
                        remember_property(stage, visual_inputs, texture.GetPrim(), "inputs:scale")
                        texture.GetInput("scale").Set(
                            Gf.Vec4f(*(authored[i] / reference[i] for i in range(3)), 1)
                        )
                        continue
                remember_property(stage, visual_inputs, value.GetPrim(), value.GetAttr().GetName())
                value.Set(float(authored) if attribute == "opacity" else Gf.Vec3f(*authored))
            if attribute == "opacity":
                # RTX can retain reflections from a zero-opacity material.
                # Hide its imageable prim as well so stopped streams disappear.
                prev_opacity = previous.get("opacity")
                if prev_opacity is None or (authored == 0) != (prev_opacity == 0):
                    SceneObject._remember_visual_property(stage, visual_inputs, prim, "visibility")
                    UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(
                        UsdGeom.Tokens.invisible if authored == 0 else UsdGeom.Tokens.inherited
                    )
        if any(
            value is not None
            for value in (
                command.scale,
                command.translation,
                command.orientation_wxyz,
                command.mesh_points,
                command.mesh_uvs,
            )
        ):
            cache = (
                visual_inputs.setdefault(("xform_ops", ""), {}) if xform_ops is None else xform_ops
            )
            if command.part_id not in cache:
                ops = {}
                for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                    ops.setdefault(op.GetOpType(), op)
                cache[command.part_id] = ops
            ops = cache[command.part_id]
            for kind, name, values in (
                (UsdGeom.XformOp.TypeScale, "scale", command.scale),
                (UsdGeom.XformOp.TypeTranslate, "translation", command.translation),
                (UsdGeom.XformOp.TypeOrient, "orientation_wxyz", command.orientation_wxyz),
            ):
                if values is None:
                    continue
                if values == previous.get(name):
                    continue
                op = ops.get(kind)
                if op is None:
                    SceneObject._remember_visual_property(
                        stage, visual_inputs, prim, "xformOpOrder"
                    )
                    attr_name = {
                        "scale": "xformOp:scale",
                        "translation": "xformOp:translate",
                        "orientation_wxyz": "xformOp:orient",
                    }[name]
                    SceneObject._remember_visual_property(stage, visual_inputs, prim, attr_name)
                    xform = UsdGeom.Xformable(prim)
                    op = {
                        "scale": xform.AddScaleOp,
                        "translation": xform.AddTranslateOp,
                        "orientation_wxyz": xform.AddOrientOp,
                    }[name]()
                    ops[kind] = op
                # Bound writers and precision remain valid until this object's cache is reset.
                writer_key = (kind, "value_writer")
                writer = ops.get(writer_key)
                if writer is None:
                    double = op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                    writer = (
                        op.GetAttr().GetName(),
                        op.Set,
                        Gf.Vec3d if double else Gf.Vec3f,
                        Gf.Quatd if double else Gf.Quatf,
                    )
                    ops[writer_key] = writer
                attribute_name, write, vector, quaternion = writer
                SceneObject._remember_visual_property(stage, visual_inputs, prim, attribute_name)
                if name == "orientation_wxyz":
                    write(quaternion(values[0], vector(*values[1:])))
                else:
                    write(vector(*values))
        if command.mesh_points is not None and not _visual_value_equal(
            command.mesh_points, previous.get("mesh_points")
        ):
            # Imported parts can themselves be Mesh prims; compound parts use
            # their original /geometry child. Preserve both asset interfaces.
            from pxr import Vt

            mp_key = (command.part_id, "mesh_points_info")
            mp_info = visual_inputs.get(mp_key)
            if mp_info is None:
                mesh = UsdGeom.Mesh(
                    prim if prim.IsA(UsdGeom.Mesh) else stage.GetPrimAtPath(path + "/geometry")
                )
                declared_pts = len(mesh.GetPointsAttr().Get()) if mesh else -1
                if not mesh or declared_pts != len(command.mesh_points):
                    raise ValueError("visual mesh update must preserve the declared vertex count")
                SceneObject._remember_visual_property(
                    stage, visual_inputs, mesh.GetPrim(), "points"
                )
                SceneObject._remember_visual_property(
                    stage, visual_inputs, mesh.GetPrim(), "extent"
                )
                existing_n = mesh.GetNormalsAttr().Get()
                if not existing_n or len(existing_n) == 0:
                    # Author explicit vertex normals on normal-less deformable meshes so omni.hydra
                    # never enters its smooth-normal fallback buffer allocator on repeated point updates.
                    SceneObject._remember_visual_property(
                        stage, visual_inputs, mesh.GetPrim(), "normals"
                    )
                    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                    src_pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
                    rad = np.linalg.norm(src_pts[:, :2], axis=1, keepdims=True)
                    n_arr = np.zeros_like(src_pts)
                    mask = rad[:, 0] > 1e-6
                    n_arr[mask, :2] = src_pts[mask, :2] / rad[mask]
                    n_arr[~mask, 2] = 1.0
                    cached_normals = Vt.Vec3fArray.FromNumpy(n_arr)
                else:
                    cached_normals = existing_n
                mp_info = (mesh, declared_pts, cached_normals)
                visual_inputs[mp_key] = mp_info
            else:
                mesh, declared_pts, cached_normals = mp_info
                if declared_pts != len(command.mesh_points):
                    raise ValueError("visual mesh update must preserve the declared vertex count")

            points = Vt.Vec3fArray.FromNumpy(np.asarray(command.mesh_points, dtype=np.float32))
            mesh.GetPointsAttr().Set(points)
            if cached_normals is not None:
                mesh.GetNormalsAttr().Set(cached_normals)
            mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points))
        if command.mesh_uvs is not None and not _visual_value_equal(
            command.mesh_uvs, previous.get("mesh_uvs")
        ):
            from pxr import Sdf

            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path + "/geometry"))
            if not mesh or len(mesh.GetPointsAttr().Get()) != len(command.mesh_uvs):
                raise ValueError("visual UV update must match the declared vertices")
            SceneObject._remember_visual_property(
                stage, visual_inputs, mesh.GetPrim(), "primvars:st"
            )
            uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
            if not uv:
                uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
                )
            uv.SetInterpolation("vertex")
            uv.Set([Gf.Vec2f(*p) for p in command.mesh_uvs])
        if command.mesh_colors is not None:
            key = (command.part_id, "mesh_colors")
            mc_key = (command.part_id, "mesh_colors_info")
            mc_info = visual_inputs.get(mc_key)
            if mc_info is None:
                mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path + "/geometry"))
                declared_cnt = len(mesh.GetPointsAttr().Get()) if mesh else -1
                if not mesh or declared_cnt != len(command.mesh_colors):
                    raise ValueError("visual mesh colors must match the declared vertex count")
                colors = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor")
                if not colors or colors.GetInterpolation() != UsdGeom.Tokens.vertex:
                    raise ValueError("visual mesh colors require authored vertex displayColor")
                SceneObject._remember_visual_property(
                    stage, visual_inputs, mesh.GetPrim(), "primvars:displayColor"
                )
                mc_info = (colors, declared_cnt)
                visual_inputs[mc_key] = mc_info
            else:
                colors, declared_cnt = mc_info
                if declared_cnt != len(command.mesh_colors):
                    raise ValueError("visual mesh colors must match the declared vertex count")
            if not colors_unchanged:
                from pxr import Vt

                colors.Set(
                    Vt.Vec3fArray.FromNumpy(np.asarray(command.mesh_colors, dtype=np.float32))
                )
                visual_inputs[key] = command.mesh_colors
            # Keep recorded physical state compact; full colors remain in the USD.
            previous = {**previous, "mesh_color_count": len(command.mesh_colors)}
        if command.roughness is not None and command.roughness != previous.get("roughness"):
            found = False
            for item in Usd.PrimRange(prim):
                if item.IsA(UsdShade.Shader):
                    value = UsdShade.Shader(item).GetInput("roughness")
                    if value:
                        SceneObject._remember_visual_property(
                            stage, visual_inputs, item, value.GetAttr().GetName()
                        )
                        value.Set(float(command.roughness))
                        found = True
            if not found:
                raise ValueError("visual roughness requires an authored material input")
        return {**previous, **updates}

    @staticmethod
    def apply_material_style(stage, root_path, command, visual_inputs):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        cache_key = ("material_bindings", command.part_id)
        records = visual_inputs.get(cache_key)
        if command.material_mode == "original":
            for prim, original, *_ in records or ():
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(original)
            return
        if records is None:
            records = []
            root = stage.GetPrimAtPath(root_path)
            for prim in Usd.PrimRange(root):
                if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset)):
                    continue
                path = str(prim.GetPath())
                if command.material_filters and not any(
                    token in path for token in command.material_filters
                ):
                    continue
                if (
                    prim.IsA(UsdGeom.Mesh)
                    and UsdGeom.Imageable(prim).ComputeVisibility() == "invisible"
                ):
                    continue
                material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                if not material:
                    continue
                source = material.GetPath()
                target = Sdf.Path(
                    root_path.rsplit("/", 1)[0]
                    + "/InstanceAppearance/"
                    + root_path.rsplit("/", 1)[-1]
                    + "/m"
                    + str(len(records))
                )
                SceneObject._remember_visual_prim(stage, visual_inputs, target.GetParentPath())
                clone = UsdShade.Material.Define(stage, target)
                clone.GetPrim().GetReferences().AddInternalReference(source)
                shader = clone.ComputeSurfaceSource()[0]
                if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
                    continue
                opacity = shader.GetInput("opacity")
                if opacity and opacity.Get() is not None and opacity.Get() < 0.95:
                    continue
                diffuse = shader.GetInput("diffuseColor")
                SceneObject._remember_visual_metadata(stage, visual_inputs, prim, "apiSchemas")
                SceneObject._remember_visual_property(
                    stage, visual_inputs, prim, "material:binding"
                )
                records.append((prim, material, clone, shader, diffuse.GetConnectedSource()))
            if not records:
                raise ValueError(
                    "No opaque PreviewSurface material selected for " + command.entity_id
                )
            visual_inputs[cache_key] = records

        color = command.color
        style = command.material_mode
        for prim, original, clone, shader, source in records:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                clone, UsdShade.Tokens.strongerThanDescendants
            )
            diffuse = shader.GetInput("diffuseColor")
            diffuse.DisconnectSource()
            if style == "source":
                if source:
                    diffuse.ConnectToSource(source[0], source[1])
                    texture = UsdShade.Shader(source[0].GetPrim())
                    if texture.GetIdAttr().Get() == "UsdUVTexture":
                        SceneObject._remember_visual_property(
                            stage, visual_inputs, texture.GetPrim(), "inputs:scale"
                        )
                        texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                            Gf.Vec4f(*color, 1)
                        )
                else:
                    diffuse.Set(Gf.Vec3f(*color))
                continue
            if style == "solid":
                diffuse.Set(Gf.Vec3f(*color))
                continue
            mesh = prim if prim.IsA(UsdGeom.Mesh) else prim.GetParent()
            while mesh and not mesh.IsA(UsdGeom.Mesh):
                mesh = mesh.GetParent()
            if not mesh:
                raise ValueError("Pattern requires mesh UVs")
            api = UsdGeom.PrimvarsAPI(mesh)
            uv = api.GetPrimvar("st")
            if not uv or not uv.HasAuthoredValue():
                SceneObject._remember_visual_property(stage, visual_inputs, mesh, "primvars:st")
                points = UsdGeom.Mesh(mesh).GetPointsAttr().Get()
                lower = [min(p[i] for p in points) for i in (0, 2)]
                extent = [max(p[i] for p in points) - lower[k] for k, i in enumerate((0, 2))]
                uv = api.CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
                )
                uv.Set(
                    [
                        Gf.Vec2f(
                            (p[0] - lower[0]) / max(extent[0], 1e-6),
                            (p[2] - lower[1]) / max(extent[1], 1e-6),
                        )
                        for p in points
                    ]
                )
            reader = UsdShade.Shader.Define(stage, clone.GetPath().AppendChild("VariationUV"))
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            texture = UsdShade.Shader.Define(stage, clone.GetPath().AppendChild("VariationTexture"))
            texture.CreateIdAttr("UsdUVTexture")
            texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(command.texture_path)
            )
            texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                reader.ConnectableAPI(), "result"
            )
            for name in ("wrapS", "wrapT"):
                texture.CreateInput(name, Sdf.ValueTypeNames.Token).Set("repeat")
            texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            diffuse.ConnectToSource(texture.ConnectableAPI(), "rgb")

    def set_pose(self, position, orientation=(1, 0, 0, 0)):
        if (
            len(position) != 3
            or len(orientation) != 4
            or not all(isfinite(v) for v in (*position, *orientation))
            or sum(v * v for v in orientation) < 1e-12
        ):
            raise ValueError("pose requires finite xyz and a nonzero wxyz quaternion")
        if self.body is None:
            from pxr import Gf, UsdGeom

            prim = self.sim.stage.GetPrimAtPath(self.prim_path)
            if not prim.IsValid():
                raise ValueError("source fixture cannot be moved through an independent root")
            xform = UsdGeom.Xformable(prim)
            ops = xform.GetOrderedXformOps()
            scales = [op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeScale]
            translate = next(
                (op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeTranslate), None
            )
            orient = next((op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeOrient), None)
            if translate is None:
                translate = xform.AddTranslateOp()
            if orient is None:
                orient = xform.AddOrientOp()
            vector = (
                Gf.Vec3d
                if translate.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                else Gf.Vec3f
            )
            quaternion = (
                Gf.Quatd if orient.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Quatf
            )
            imaginary = (
                Gf.Vec3d if orient.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Vec3f
            )
            parent_inverse = (
                UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent()).GetInverse()
            )
            local_position = parent_inverse.Transform(Gf.Vec3d(*position))
            translate.Set(vector(*local_position))
            orient.Set(quaternion(orientation[0], imaginary(*orientation[1:])))
            xform.SetXformOpOrder([translate, orient, *scales])
            self.orientation = tuple(orientation)
            self.spec = replace(self.spec, position=tuple(position))
            self._static_state_base = None
            self._cached_state_pair = None
            return
        import torch

        pose = torch.tensor([(*position, *orientation)], device=self.sim.device)
        self.body.write_root_pose_to_sim(pose, env_ids=self.body_env_ids)
        self.body.write_root_velocity_to_sim(
            torch.zeros((1, 6), device=self.sim.device), env_ids=self.body_env_ids
        )
        self.body.reset(self.body_env_ids)
        if self.contact is not None:
            self.contact.reset(getattr(self, "_contact_env_ids", None))
            self.contact._rbench_state_cache = None
            self.contact._rbench_contact_np = None
        if getattr(self.body, "_rbench_batched", False) and hasattr(self.body, "refresh_unbatched"):
            self.body.refresh_unbatched(self.sim.get_physics_dt())
        else:
            self.body.update(self.sim.get_physics_dt())
        self.body._rbench_state_cache = None
        self.body._rbench_fast_cache = None
        self._cached_dyn_pair = None

    def set_velocity(self, linear, angular=(0, 0, 0)):
        """Set an initial rigid-body twist, in world meters/second and radians/second."""
        import torch

        if self.body is None:
            raise ValueError("initial velocity requires a dynamic rigid body")
        self.body.write_root_velocity_to_sim(
            torch.tensor([(*linear, *angular)], device=self.sim.device), env_ids=self.body_env_ids
        )
        if getattr(self.body, "_rbench_batched", False) and hasattr(self.body, "refresh_unbatched"):
            self.body.refresh_unbatched(self.sim.get_physics_dt())
        else:
            self.body.update(self.sim.get_physics_dt())
        self.body._rbench_state_cache = None
        self.body._rbench_fast_cache = None
        self._cached_dyn_pair = None

    def apply_wrench(self, force_n, torque_nm):
        if _apply_cpu_wrench(self, force_n, torque_nm):
            return
        import torch

        forces = torch.tensor([[force_n]], dtype=torch.float32, device=self.sim.device)
        torques = torch.tensor([[torque_nm]], dtype=torch.float32, device=self.sim.device)
        composer = getattr(self.body, "instantaneous_wrench_composer", None)
        if composer is not None:
            composer.set_forces_and_torques(
                forces=forces, torques=torques, is_global=True, env_ids=self.body_env_ids
            )
        else:
            # Isaac Lab 2.3 uses a persistent buffer. Assemble all environments once
            # so a zero wrench in one environment cannot disable another's force.
            pending = getattr(self.body, "_rbench_step_wrenches", None)
            if pending is None:
                pending = self.body._rbench_step_wrenches = []
            pending.append((self.body_env_ids, forces, torques))

    def reset(self):
        self._cpu_wrench_command = None
        self._cpu_wrench_fast = None
        self._fast_row_i = -1
        self._fast_contact_row_i = -1
        self._cached_state_pair = None
        self._cached_dyn_pair = None
        self._clear_visual_cache()
        self._index_parts()
        self.projectile_released = False
        if self.body is not None:
            self.body.reset(self.body_env_ids)
        if self.contact is not None:
            self.contact.reset(getattr(self, "_contact_env_ids", None))
            self.contact._rbench_state_cache = None
            self.contact._rbench_contact_np = None

    def write_data(self):
        if self.body is not None and self.body_index == self.body_batch_size - 1:
            pending = getattr(self.body, "_rbench_step_wrenches", None)
            if pending is not None:
                import torch

                shape = (self.body.num_instances, self.body.num_bodies, 3)
                forces = torch.zeros(shape, device=self.sim.device)
                torques = torch.zeros_like(forces)
                for ids, force, torque in pending:
                    index = slice(None) if ids is None else ids
                    forces[index] = force
                    torques[index] = torque
                self.body.set_external_force_and_torque(forces, torques, is_global=True)
                pending.clear()
            self.body.write_data_to_sim()

    def update(self, dt, *, advance_process=True):
        if self.body is not None and self.body_index == 0:
            self.body.update(dt)
            self.body._rbench_state_cache = None
            self.body._rbench_fast_cache = None
        if self.contact is not None and self.contact_index == 0:
            self.contact.update(dt)
            self.contact._rbench_state_cache = None
            self.contact._rbench_contact_np = None
        if advance_process:
            self.update_process(dt)

    def update_process(self, dt):
        """Advance object-specific state after its SDK assets have been updated."""

    def get_state(self, robot_state=None, *, _offset=None):
        half = self._cached_half_size
        obj = self.body
        if obj is None:
            if _offset is not None and not self.visual_state:
                cached = self._cached_state_pair
                if cached is not None and cached[0] == _offset:
                    return cached[2]
            base = self._static_state_base
            if base is None:
                rotation = _rotation_matrix(self.orientation)
                base = {
                    "position": self.spec.position,
                    "orientation_wxyz": self.orientation,
                    "rotation": rotation,
                    "half_size": half,
                    "floor_z": self.spec.position[2]
                    + self.spec.parameters.get("support_height_m", 0.0),
                    "velocity": (0, 0, 0),
                }
                if "placement_offset_m" in self.spec.parameters:
                    base["placement_offset_m"] = self.spec.parameters["placement_offset_m"]
                if len(half) == 3:
                    base["extents"] = tuple(
                        sum(abs(row[j]) * half[j] for j in range(3)) for row in rotation
                    )
                self._static_state_base = base
            state = dict(base)
            if self.visual_state:
                state["appearance"] = dict(self.visual_state)
            if _offset is not None:
                state["role"] = self._role
                local = _translate_entity_state(state, _offset)
                if not self.visual_state:
                    self._cached_state_pair = (_offset, state, local)
                return local
            return state
        fast = getattr(obj, "_rbench_fast_cache", None)
        if fast is not None:
            rows = fast[0]
            row_i = fast[1][self.body_index]
            batch = fast[2] if len(fast) > 2 else None
            reg_ready = (
                batch is not None
                and self._batch_reg is batch
                and batch._row_gen > self._batch_reg_gen
            )
            if not reg_ready and batch is not None and len(half) == 3:
                if self._batch_reg is not batch or (
                    _offset is not None and self._batch_reg_offset != _offset
                ):
                    batch._register_row(row_i, half, _offset)
                    self._batch_reg = batch
                    self._batch_reg_offset = _offset
                    self._batch_reg_gen = batch._row_gen
            if _offset is not None:
                ox, oy, oz = _offset
                local_pos_rows = rows[7]
                if reg_ready and local_pos_rows is not None and self._batch_reg_offset == _offset:
                    position = local_pos_rows[row_i]
                else:
                    if (
                        batch is not None
                        and self._batch_reg is batch
                        and self._batch_reg_offset != _offset
                    ):
                        batch._register_row(row_i, half, _offset)
                        self._batch_reg_offset = _offset
                        self._batch_reg_gen = batch._row_gen
                    p_rows = rows[0]
                    if p_rows is None:
                        p_rows = rows[0] = batch._latest_tf_np[:, :3].tolist()
                    p_row = p_rows[row_i]
                    position = (
                        [p_row[0] - ox, p_row[1] - oy, p_row[2] - oz]
                        if (ox or oy or oz)
                        else list(p_row)
                    )
            else:
                ox = oy = oz = 0.0
                p_rows = rows[0]
                if p_rows is None:
                    p_rows = rows[0] = batch._latest_tf_np[:, :3].tolist()
                position = list(p_rows[row_i])
            velocity = rows[1][row_i]
            angular_velocity = rows[2][row_i]
            orientation = rows[3][row_i]
            link_velocity = rows[4][row_i]
            rotation = rows[5][row_i]
            extents_rows = rows[6]
            if reg_ready and extents_rows is not None and len(half) == 3:
                extent = extents_rows[row_i]
            else:
                h0, h1, h2 = half[0], half[1], half[2]
                r0, r1, r2 = rotation[0], rotation[1], rotation[2]
                extent = (
                    abs(r0[0]) * h0 + abs(r0[1]) * h1 + abs(r0[2]) * h2,
                    abs(r1[0]) * h0 + abs(r1[1]) * h1 + abs(r1[2]) * h2,
                    abs(r2[0]) * h0 + abs(r2[1]) * h1 + abs(r2[2]) * h2,
                )
        else:
            cache = getattr(obj, "_rbench_state_cache", None)
            if cache is None:
                cache = read_shared_state(obj)
                obj._rbench_state_cache = cache
            bidx = self.body_index
            p_row = cache[0][bidx]
            if _offset is not None:
                ox, oy, oz = _offset
                position = (
                    [p_row[0] - ox, p_row[1] - oy, p_row[2] - oz]
                    if (ox or oy or oz)
                    else list(p_row)
                )
            else:
                ox = oy = oz = 0.0
                position = list(p_row)
            vel_row = cache[1][bidx]
            velocity = vel_row[:3]
            angular_velocity = vel_row[3:6]
            orientation = cache[2][bidx]
            lv_row = cache[3][bidx]
            link_velocity = lv_row if len(lv_row) == 3 else lv_row[:3]
            cq = self._cached_quat
            if cq is orientation or (
                cq is not None
                and abs(cq[0] - orientation[0])
                + abs(cq[1] - orientation[1])
                + abs(cq[2] - orientation[2])
                + abs(cq[3] - orientation[3])
                <= 1e-7
            ):
                rotation = self._cached_rotation
                extent = self._cached_extent
            else:
                rotation = _rotation_matrix(orientation)
                r0, r1, r2 = rotation[0], rotation[1], rotation[2]
                h0, h1, h2 = half[0], half[1], half[2]
                extent = (
                    abs(r0[0]) * h0 + abs(r0[1]) * h1 + abs(r0[2]) * h2,
                    abs(r1[0]) * h0 + abs(r1[1]) * h1 + abs(r1[2]) * h2,
                    abs(r2[0]) * h0 + abs(r2[1]) * h1 + abs(r2[2]) * h2,
                )
                self._cached_quat = orientation
                self._cached_rotation = rotation
                self._cached_extent = extent
        grasp_position = position
        local = self._grasp_local_offset
        if local is not None:
            lx, ly, lz = local[0], local[1], local[2]
            r0, r1, r2 = rotation[0], rotation[1], rotation[2]
            grasp_position = [
                position[0] + r0[0] * lx + r0[1] * ly + r0[2] * lz,
                position[1] + r1[0] * lx + r1[1] * ly + r1[2] * lz,
                position[2] + r2[0] * lx + r2[1] * ly + r2[2] * lz,
            ]
        dexterous_hand = (
            bool(robot_state)
            and tuple(robot_state.get("contact_link_names", PANDA_CONTACT_LINKS))
            != PANDA_CONTACT_LINKS
        )
        sensor = self.contact
        contact = None
        norms = None
        np_row_idx = -1
        mat_np = norms_row = None
        row_is_zero = False
        if sensor is not None:
            if dexterous_hand:
                contact_cache = getattr(sensor, "_rbench_state_cache", None)
                if contact_cache is None:
                    contact_cache = _shared_contact_rows(sensor)
                    sensor._rbench_state_cache = contact_cache
                    sensor._rbench_contact_norms = None
                contact_vectors = contact_cache[0][self.contact_index][0]
                force_vectors = contact_vectors
                contact = measure_hand_contacts(
                    contact_vectors,
                    contact_cache[1][self.contact_index][0],
                    robot_state,
                    robot_filter_count=self.robot_filter_count,
                )
                grasped = _grasped(
                    contact,
                    float("inf"),
                    robot_state.get("finger_gap", float("inf")) if robot_state else float("inf"),
                )
                grasped_source = contact_source(contact)
            else:
                np_cache = getattr(sensor, "_rbench_contact_np", None)
                if np_cache is not None:
                    mat_np, mat_norms, net_norms, np_indices = np_cache[:4]
                    np_row_idx = np_indices[self.contact_index]
                    row_nz_arr = np_cache[4] if len(np_cache) > 4 else None
                    if row_nz_arr is not None and not row_nz_arr[np_row_idx]:
                        row_is_zero = True
                        contact = {
                            "left_finger_n": 0.0,
                            "right_finger_n": 0.0,
                            "net_contact_n": net_norms[np_row_idx],
                        }
                        if self.robot_filter_count:
                            contact["robot_n"] = 0.0
                        grasped = False
                    else:
                        norms_row = mat_norms[np_row_idx]
                        lf = norms_row[0]
                        rf = norms_row[1]
                        contact = {
                            "left_finger_n": lf,
                            "right_finger_n": rf,
                            "net_contact_n": net_norms[np_row_idx],
                        }
                        if self.robot_filter_count:
                            contact["robot_n"] = (
                                lf + rf + sum(norms_row[-self.robot_filter_count :])
                            )
                        grasped = (lf if lf < rf else rf) > 0.1
                else:
                    contact_cache = getattr(sensor, "_rbench_state_cache", None)
                    if contact_cache is None:
                        contact_cache = _shared_contact_rows(sensor)
                        sensor._rbench_state_cache = contact_cache
                        sensor._rbench_contact_norms = None
                    contact_vectors = contact_cache[0][self.contact_index][0]
                    force_vectors = contact_vectors
                    norm_cache = getattr(sensor, "_rbench_contact_norms", None)
                    if norm_cache is not None:
                        norms = norm_cache[0][self.contact_index]
                        lf = norms[0]
                        rf = norms[1]
                        contact = {
                            "left_finger_n": lf,
                            "right_finger_n": rf,
                            "net_contact_n": norm_cache[1][self.contact_index],
                        }
                        if self.robot_filter_count:
                            contact["robot_n"] = lf + rf + sum(norms[-self.robot_filter_count :])
                    else:
                        lf = hypot(*contact_vectors[0])
                        rf = hypot(*contact_vectors[1])
                        contact = {
                            "left_finger_n": lf,
                            "right_finger_n": rf,
                            "net_contact_n": hypot(*contact_cache[1][self.contact_index][0]),
                        }
                        if self.robot_filter_count:
                            contact["robot_n"] = (
                                lf
                                + rf
                                + sum(
                                    hypot(*force)
                                    for force in contact_vectors[-self.robot_filter_count :]
                                )
                            )
                    grasped = (lf if lf < rf else rf) > 0.1
                grasped_source = "bilateral_contact"
        else:
            if dexterous_hand:
                grasped = False
                grasped_source = "unavailable"
            else:
                if robot_state and "finger_mid_position" in robot_state:
                    fm = robot_state["finger_mid_position"]
                    dx = grasp_position[0] + ox - fm[0]
                    dy = grasp_position[1] + oy - fm[1]
                    dz = grasp_position[2] + oz - fm[2]
                    grasped = (dx * dx + dy * dy + dz * dz) < 0.055 * 0.055 and robot_state.get(
                        "finger_gap", float("inf")
                    ) < 0.055
                else:
                    grasped = False
                grasped_source = "geometry_heuristic"
        state = {
            "position": position,
            "velocity": velocity,
            "link_velocity": link_velocity,
            "angular_velocity": angular_velocity,
            "orientation_wxyz": orientation,
            "rotation": rotation,
            "half_size": half,
            "extents": extent,
            "grasped": grasped,
            "grasped_source": grasped_source,
            "grasp_offset_m": self._grasp_offset_m,
            "place_offset_m": self._place_offset_m,
            "contact_force_n": contact,
        }
        if self.support_names:
            if dexterous_hand:
                support_vectors, support_forces = {}, {}
                hand_count = hand_contact_count(robot_state)
                for i, name in enumerate(self.support_names):
                    indices = self.support_filter_indices.get(name, (hand_count + i,))
                    if len(indices) == 1:
                        idx = indices[0]
                        vector = force_vectors[idx]
                        support_vectors[name] = [vector[0], vector[1], vector[2]]
                        support_forces[name] = norms[idx] if norms is not None else hypot(*vector)
                    else:
                        tx = ty = tz = 0.0
                        for index in indices:
                            fv = force_vectors[index]
                            tx += fv[0]
                            ty += fv[1]
                            tz += fv[2]
                        support_vectors[name] = [tx, ty, tz]
                        support_forces[name] = hypot(tx, ty, tz)
                state["support_contact_force_w"] = support_vectors
                state["support_contact_n"] = support_forces
            else:
                support_items = self._support_items
                if support_items is None or len(support_items) != len(self.support_names):
                    support_items = self._support_items = tuple(
                        (name, self.support_filter_indices.get(name, (2 + i,)))
                        for i, name in enumerate(self.support_names)
                    )
                    self._zero_sup_n = {name: 0.0 for name in self.support_names}
                    self._zero_sup_w = {name: _ZERO_VEC3 for name in self.support_names}
                if row_is_zero:
                    state["support_contact_n"] = self._zero_sup_n.copy()
                    state["support_contact_force_w"] = self._zero_sup_w.copy()
                else:
                    if np_row_idx >= 0:
                        support_forces = self._zero_sup_n.copy()
                        support_vectors = self._zero_sup_w.copy()
                        row_mat = mat_np[np_row_idx]
                        for name, indices in support_items:
                            if len(indices) == 1:
                                idx = indices[0]
                                n_val = norms_row[idx]
                                if n_val != 0.0:
                                    support_forces[name] = n_val
                                    v = row_mat[idx]
                                    support_vectors[name] = [float(v[0]), float(v[1]), float(v[2])]
                            else:
                                tx = ty = tz = 0.0
                                any_nz = False
                                for index in indices:
                                    if norms_row[index] != 0.0:
                                        any_nz = True
                                        v = row_mat[index]
                                        tx += float(v[0])
                                        ty += float(v[1])
                                        tz += float(v[2])
                                if any_nz:
                                    support_vectors[name] = [tx, ty, tz]
                                    support_forces[name] = hypot(tx, ty, tz)
                    else:
                        support_vectors, support_forces = {}, {}
                        for name, indices in support_items:
                            if len(indices) == 1:
                                idx = indices[0]
                                vector = force_vectors[idx]
                                support_vectors[name] = [vector[0], vector[1], vector[2]]
                                support_forces[name] = (
                                    norms[idx] if norms is not None else hypot(*vector)
                                )
                            else:
                                tx = ty = tz = 0.0
                                for index in indices:
                                    fv = force_vectors[index]
                                    tx += fv[0]
                                    ty += fv[1]
                                    tz += fv[2]
                                support_vectors[name] = [tx, ty, tz]
                                support_forces[name] = hypot(tx, ty, tz)
                    state["support_contact_force_w"] = support_vectors
                    state["support_contact_n"] = support_forces
        if local is not None:
            state["grasp_position"] = grasp_position
        if self.visual_state:
            state["appearance"] = dict(self.visual_state)
        if self._support_height_m is not None:
            state["floor_z"] = position[2] + rotation[2][2] * self._support_height_m
        elif self._is_movable_container:
            state["floor_z"] = position[2] + self._floor_half_height
        if _offset is not None:
            state["role"] = self._role
        return state

    def _get_local_state(self, robot_state, offset):
        """Low-overhead local-frame state reader for batched CPU rigid bodies."""
        obj = self.body
        if obj is None:
            if not self.visual_state:
                cached = self._cached_state_pair
                if cached is not None and (cached[0] is offset or cached[0] == offset):
                    return cached[2]
            return self.get_state(robot_state, _offset=offset)
        if (
            robot_state
            and tuple(robot_state.get("contact_link_names", PANDA_CONTACT_LINKS))
            != PANDA_CONTACT_LINKS
        ):
            return self.get_state(robot_state, _offset=offset)
        try:
            fast = obj._rbench_fast_cache
        except AttributeError:
            return self.get_state(robot_state, _offset=offset)
        if fast is None or len(fast) < 3:
            return self.get_state(robot_state, _offset=offset)
        batch = fast[2]
        if (
            self._batch_reg is not batch
            or (self._batch_reg_offset is not offset and self._batch_reg_offset != offset)
            or batch._row_gen <= self._batch_reg_gen
        ):
            return self.get_state(robot_state, _offset=offset)
        rows = fast[0]
        local_pos_rows = rows[7]
        extents_rows = rows[6]
        if local_pos_rows is None or extents_rows is None:
            return self.get_state(robot_state, _offset=offset)
        row_i = self._fast_row_i
        if row_i < 0:
            row_i = self._fast_row_i = fast[1][self.body_index]
        position = local_pos_rows[row_i]
        rotation = rows[5][row_i]
        grasp_position = position
        local = self._grasp_local_offset
        if local is not None:
            lx, ly, lz = local[0], local[1], local[2]
            r0, r1, r2 = rotation[0], rotation[1], rotation[2]
            grasp_position = [
                position[0] + r0[0] * lx + r0[1] * ly + r0[2] * lz,
                position[1] + r1[0] * lx + r1[1] * ly + r1[2] * lz,
                position[2] + r2[0] * lx + r2[1] * ly + r2[2] * lz,
            ]
        sensor = self.contact
        if sensor is not None:
            try:
                np_cache = sensor._rbench_contact_np
            except AttributeError:
                return self.get_state(robot_state, _offset=offset)
            if np_cache is None or len(np_cache) < 5:
                return self.get_state(robot_state, _offset=offset)
            np_row_idx = self._fast_contact_row_i
            if np_row_idx < 0:
                np_row_idx = self._fast_contact_row_i = np_cache[3][self.contact_index]
            if not np_cache[4][np_row_idx]:
                if self.robot_filter_count:
                    contact = {
                        "left_finger_n": 0.0,
                        "right_finger_n": 0.0,
                        "net_contact_n": np_cache[2][np_row_idx],
                        "robot_n": 0.0,
                    }
                else:
                    contact = {
                        "left_finger_n": 0.0,
                        "right_finger_n": 0.0,
                        "net_contact_n": np_cache[2][np_row_idx],
                    }
                state = {
                    "position": position,
                    "velocity": rows[1][row_i],
                    "link_velocity": rows[4][row_i],
                    "angular_velocity": rows[2][row_i],
                    "orientation_wxyz": rows[3][row_i],
                    "rotation": rotation,
                    "half_size": self._cached_half_size,
                    "extents": extents_rows[row_i],
                    "grasped": False,
                    "grasped_source": "bilateral_contact",
                    "grasp_offset_m": self._grasp_offset_m,
                    "place_offset_m": self._place_offset_m,
                    "contact_force_n": contact,
                    "role": self._role,
                }
                if self.support_names:
                    support_items = self._support_items
                    if support_items is None or len(support_items) != len(self.support_names):
                        support_items = self._support_items = tuple(
                            (name, self.support_filter_indices.get(name, (2 + i,)))
                            for i, name in enumerate(self.support_names)
                        )
                        self._zero_sup_n = {name: 0.0 for name in self.support_names}
                        self._zero_sup_w = {name: _ZERO_VEC3 for name in self.support_names}
                    state["support_contact_n"] = self._zero_sup_n.copy()
                    state["support_contact_force_w"] = self._zero_sup_w.copy()
            else:
                norms_row = np_cache[1][np_row_idx]
                lf = norms_row[0]
                rf = norms_row[1]
                if self.robot_filter_count:
                    contact = {
                        "left_finger_n": lf,
                        "right_finger_n": rf,
                        "net_contact_n": np_cache[2][np_row_idx],
                        "robot_n": lf + rf + sum(norms_row[-self.robot_filter_count :]),
                    }
                else:
                    contact = {
                        "left_finger_n": lf,
                        "right_finger_n": rf,
                        "net_contact_n": np_cache[2][np_row_idx],
                    }
                state = {
                    "position": position,
                    "velocity": rows[1][row_i],
                    "link_velocity": rows[4][row_i],
                    "angular_velocity": rows[2][row_i],
                    "orientation_wxyz": rows[3][row_i],
                    "rotation": rotation,
                    "half_size": self._cached_half_size,
                    "extents": extents_rows[row_i],
                    "grasped": (lf if lf < rf else rf) > 0.1,
                    "grasped_source": "bilateral_contact",
                    "grasp_offset_m": self._grasp_offset_m,
                    "place_offset_m": self._place_offset_m,
                    "contact_force_n": contact,
                    "role": self._role,
                }
                if self.support_names:
                    support_items = self._support_items
                    if support_items is None or len(support_items) != len(self.support_names):
                        support_items = self._support_items = tuple(
                            (name, self.support_filter_indices.get(name, (2 + i,)))
                            for i, name in enumerate(self.support_names)
                        )
                        self._zero_sup_n = {name: 0.0 for name in self.support_names}
                        self._zero_sup_w = {name: _ZERO_VEC3 for name in self.support_names}
                    support_forces = self._zero_sup_n.copy()
                    support_vectors = self._zero_sup_w.copy()
                    row_mat = np_cache[0][np_row_idx]
                    for name, indices in support_items:
                        if len(indices) == 1:
                            idx = indices[0]
                            n_val = norms_row[idx]
                            if n_val != 0.0:
                                support_forces[name] = n_val
                                v = row_mat[idx]
                                support_vectors[name] = [float(v[0]), float(v[1]), float(v[2])]
                        else:
                            tx = ty = tz = 0.0
                            any_nz = False
                            for index in indices:
                                if norms_row[index] != 0.0:
                                    any_nz = True
                                    v = row_mat[index]
                                    tx += float(v[0])
                                    ty += float(v[1])
                                    tz += float(v[2])
                            if any_nz:
                                support_vectors[name] = [tx, ty, tz]
                                support_forces[name] = hypot(tx, ty, tz)
                    state["support_contact_force_w"] = support_vectors
                    state["support_contact_n"] = support_forces
        else:
            if robot_state and "finger_mid_position" in robot_state:
                ox, oy, oz = offset
                fm = robot_state["finger_mid_position"]
                dx = grasp_position[0] + ox - fm[0]
                dy = grasp_position[1] + oy - fm[1]
                dz = grasp_position[2] + oz - fm[2]
                grasped = (dx * dx + dy * dy + dz * dz) < 0.055 * 0.055 and robot_state.get(
                    "finger_gap", float("inf")
                ) < 0.055
            else:
                grasped = False
            state = {
                "position": position,
                "velocity": rows[1][row_i],
                "link_velocity": rows[4][row_i],
                "angular_velocity": rows[2][row_i],
                "orientation_wxyz": rows[3][row_i],
                "rotation": rotation,
                "half_size": self._cached_half_size,
                "extents": extents_rows[row_i],
                "grasped": grasped,
                "grasped_source": "geometry_heuristic",
                "grasp_offset_m": self._grasp_offset_m,
                "place_offset_m": self._place_offset_m,
                "contact_force_n": None,
                "role": self._role,
            }
        if local is not None:
            state["grasp_position"] = grasp_position
        if self.visual_state:
            state["appearance"] = dict(self.visual_state)
        if self._support_height_m is not None:
            state["floor_z"] = position[2] + rotation[2][2] * self._support_height_m
        elif self._is_movable_container:
            state["floor_z"] = position[2] + self._floor_half_height
        return state

    def get_state_pair(self, robot_state, offset):
        if self.body is None and not self.visual_state:
            cached = getattr(self, "_cached_state_pair", None)
            if cached is not None and cached[0] == offset:
                return cached[1], cached[2]
            world = self.get_state(robot_state)
            world["role"] = self.spec.role
            local = _translate_entity_state(world, offset)
            self._cached_state_pair = (offset, world, local)
            return world, local
        if not self.visual_state and self.body is not None:
            fast = getattr(self.body, "_rbench_fast_cache", None)
            if fast is not None:
                world = self.get_state(robot_state)
                world["role"] = self._role
                ox, oy, oz = offset
                local = dict(world)
                if ox or oy or oz:
                    wp = world["position"]
                    local["position"] = [wp[0] - ox, wp[1] - oy, wp[2] - oz]
                    if self._grasp_local_offset is not None:
                        gp = world["grasp_position"]
                        local["grasp_position"] = [gp[0] - ox, gp[1] - oy, gp[2] - oz]
                    if "floor_z" in world:
                        local["floor_z"] = world["floor_z"] - oz
                return world, local
            cache = getattr(self.body, "_rbench_state_cache", None)
            if cache is not None:
                pos_row = cache[0][self.body_index]
                vel_row = cache[1][self.body_index]
                quat_row = cache[2][self.body_index]
                if self.contact is None:
                    cached_dyn = getattr(self, "_cached_dyn_pair", None)
                    if (
                        cached_dyn is not None
                        and cached_dyn[0] == offset
                        and (cached_dyn[1] is pos_row or cached_dyn[1] == pos_row)
                        and (cached_dyn[2] is vel_row or cached_dyn[2] == vel_row)
                        and (cached_dyn[3] is quat_row or cached_dyn[3] == quat_row)
                    ):
                        if not robot_state or "finger_gap" not in robot_state:
                            return cached_dyn[5], cached_dyn[6]
                        if robot_state["finger_gap"] >= 0.055:
                            return cached_dyn[5], cached_dyn[6]
                        gp = cached_dyn[4]
                        fm = robot_state["finger_mid_position"]
                        if (
                            abs(gp[0] - fm[0]) >= 0.055
                            or abs(gp[1] - fm[1]) >= 0.055
                            or abs(gp[2] - fm[2]) >= 0.055
                        ):
                            return cached_dyn[5], cached_dyn[6]
                    world = self.get_state(robot_state)
                    world["role"] = self.spec.role
                    local = _translate_entity_state(world, offset)
                    if not world.get("grasped", False):
                        self._cached_dyn_pair = (
                            offset,
                            pos_row,
                            vel_row,
                            quat_row,
                            world.get("grasp_position", world["position"]),
                            world,
                            local,
                        )
                    else:
                        self._cached_dyn_pair = None
                    return world, local
                np_cache = getattr(self.contact, "_rbench_contact_np", None)
                if np_cache is not None:
                    world = self.get_state(robot_state)
                    world["role"] = self.spec.role
                    ox, oy, oz = offset
                    local = dict(world)
                    if ox or oy or oz:
                        wp = world["position"]
                        local["position"] = [wp[0] - ox, wp[1] - oy, wp[2] - oz]
                        if self._grasp_local_offset is not None:
                            gp = world["grasp_position"]
                            local["grasp_position"] = [gp[0] - ox, gp[1] - oy, gp[2] - oz]
                        if "floor_z" in world:
                            local["floor_z"] = world["floor_z"] - oz
                    return world, local
                contact_cache = getattr(self.contact, "_rbench_state_cache", None)
                norm_cache = getattr(self.contact, "_rbench_contact_norms", None)
                if contact_cache is not None and norm_cache is not None:
                    c_vecs = contact_cache[0][self.contact_index][0]
                    c_net = norm_cache[1][self.contact_index]
                    cached_dyn = getattr(self, "_cached_dyn_pair", None)
                    if (
                        cached_dyn is not None
                        and cached_dyn[0] == offset
                        and (cached_dyn[1] is pos_row or cached_dyn[1] == pos_row)
                        and (cached_dyn[2] is vel_row or cached_dyn[2] == vel_row)
                        and (cached_dyn[3] is quat_row or cached_dyn[3] == quat_row)
                        and cached_dyn[4] == c_net
                        and (cached_dyn[5] is c_vecs or cached_dyn[5] == c_vecs)
                    ):
                        return cached_dyn[6], cached_dyn[7]
                    world = self.get_state(robot_state)
                    world["role"] = self.spec.role
                    local = _translate_entity_state(world, offset)
                    if not world.get("grasped", False):
                        self._cached_dyn_pair = (
                            offset,
                            pos_row,
                            vel_row,
                            quat_row,
                            c_net,
                            c_vecs,
                            world,
                            local,
                        )
                    else:
                        self._cached_dyn_pair = None
                    return world, local
        world = self.get_state(robot_state)
        world["role"] = self.spec.role
        return world, _translate_entity_state(world, offset)

    @property
    def body_env_ids(self):
        return getattr(self, "_env_ids", None)

    @staticmethod
    def share_bodies(scenes):
        """Group matching rigid prims; contact filters remain environment-local."""
        import torch

        groups = []
        for name, first in scenes[0].objects.items():
            if type(first) is not SceneObject or first.body is None:
                continue
            if not all(name in scene.objects for scene in scenes):
                continue
            objects = [scene.objects[name] for scene in scenes]
            if any(type(obj) is not SceneObject or obj.body is None for obj in objects):
                continue
            refresh = first.spec.parameters.get("refresh_batched_wrench_pose", False)
            if any(
                obj.body.cfg.prim_path
                != first.body.cfg.prim_path.replace("/env_0/", f"/env_{index}/")
                or obj.spec.parameters.get("refresh_batched_wrench_pose", False) != refresh
                for index, obj in enumerate(objects)
            ):
                continue
            cfg = first.body.cfg.copy()
            cfg.prim_path = cfg.prim_path.replace("/env_0/", "/env_.*/")
            cfg.spawn = None
            shared = _scene_rigid_object_type()(cfg)
            if refresh:
                shared._rbench_refresh_batched_wrench_pose = True
            for index, obj in enumerate(objects):
                obj._cpu_wrench_command = None
                obj.body = shared
                obj.body_index = index
                obj._env_ids = torch.tensor([index], device=obj.sim.device)
                obj.body_batch_size = len(objects)
            groups.append((shared, objects))
            SceneObject.share_contacts(objects)
        return groups

    @staticmethod
    def share_contacts(objects):
        """Read one filtered force matrix while keeping each environment's sensor row."""
        if len(objects) < 2 or any(obj.contact is None for obj in objects):
            return
        from isaaclab.sensors import ContactSensor

        cfg = objects[0].contact.cfg.copy()
        cfg.prim_path = cfg.prim_path.replace("/env_0/", "/env_.*/")
        cfg.filter_prim_paths_expr = [
            path.replace("/env_0/", "/env_.*/") for path in cfg.filter_prim_paths_expr
        ]
        for index, obj in enumerate(objects):
            expected = [
                path.replace("/env_0/", f"/env_{index}/")
                for path in objects[0].contact.cfg.filter_prim_paths_expr
            ]
            if obj.contact.cfg.filter_prim_paths_expr != expected:
                return
        shared = ContactSensor(cfg)
        for index, obj in enumerate(objects):
            obj.contact = shared
            obj.contact_index = index
            obj.contact_batch_size = len(objects)
            obj._contact_env_ids = obj.body_env_ids

    @property
    def position(self):
        if self.body is None:
            return tuple(self.spec.position)
        return tuple(self.body.data.root_pos_w[self.body_index].cpu().tolist())

    def _half_size(self):
        if self.body is None:
            half = self.spec.parameters.get(
                "half_size", (self.spec.parameters.get("half_width", 0.067),) * 2
            )
            return (half,) * 3 if isinstance(half, (int, float)) else half
        half = self.spec.parameters["half_size"]
        half = (half,) * 3 if isinstance(half, (int, float)) else tuple(half)
        if self.spec.role == "movable_container":
            half = (*half, self.spec.parameters.get("floor_half_height", 0.008))
        return half

    def bounds(self):
        half = self._half_size()
        if len(half) == 3:
            orientation = (
                self.orientation
                if self.body is None
                else self.body.data.root_quat_w[self.body_index].cpu().tolist()
            )
            rotation = _rotation_matrix(orientation)
            half = tuple(sum(abs(row[j]) * half[j] for j in range(3)) for row in rotation)
        return tuple((p - h, p + h) for p, h in zip(self.position, half))

    def close(self):
        self._clear_visual_cache()
        self.body = None
        self.contact = None


@dataclass(frozen=True)
class RigidPoint:
    local_m: tuple[float, float, float]

    def __post_init__(self):
        if len(self.local_m) != 3 or any(not isfinite(v) for v in self.local_m):
            raise ValueError("rigid point requires finite local xyz")

    def offset(self, body):
        return tuple(sum(row[j] * self.local_m[j] for j in range(3)) for row in body["rotation"])

    def position(self, body):
        return tuple(a + b for a, b in zip(body["position"], self.offset(body), strict=True))

    def velocity(self, body):
        x, y, z = self.offset(body)
        wx, wy, wz = body["angular_velocity"]
        rotation = (wy * z - wz * y, wz * x - wx * z, wx * y - wy * x)
        return tuple(a + b for a, b in zip(body["link_velocity"], rotation, strict=True))


class ObjectFactory:
    def __init__(
        self,
        sim,
        *,
        contact_paths=(),
        support_paths=None,
        support_aliases=None,
        resolver=None,
        robot_contact_paths=(),
    ):
        self.sim = sim
        self.contact_paths = tuple(contact_paths)
        self.resolver = resolver or AssetResolver()
        self.support_paths = support_paths or {}
        self.support_aliases = support_aliases or {}
        self.robot_contact_paths = tuple(robot_contact_paths)

    def finalize_support_contacts(self, objects):
        """Resolve static shapes after all entities exist, before sensor initialization."""
        from pxr import Usd, UsdPhysics

        for obj in objects:
            if not obj.support_names:
                continue
            if obj.contact is None:
                raise ValueError("named support contacts require an initialized contact sensor")
            paths = list(self.contact_paths)
            indices = {}
            for index, path in enumerate(paths):
                indices.setdefault(path, index)

            def resolve_targets(roots):
                targets = []
                for root_path in dict.fromkeys(roots):
                    root = self.sim.stage.GetPrimAtPath(root_path)
                    if not root.IsValid():
                        raise ValueError(f"support contact target does not exist: {root_path}")
                    if root.HasAPI(UsdPhysics.RigidBodyAPI) and (
                        UsdPhysics.RigidBodyAPI(root).GetRigidBodyEnabledAttr().Get() is not False
                    ):
                        targets.append(root_path)
                    else:
                        bodies = set()
                        found = []
                        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and (
                                UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
                                is not False
                            ):
                                bodies.add(prim.GetPath())
                                found.append(str(prim.GetPath()))
                            elif prim.HasAPI(UsdPhysics.CollisionAPI) and (
                                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                                is not False
                            ):
                                if not any(prim.GetPath().HasPrefix(body) for body in bodies):
                                    found.append(str(prim.GetPath()))
                        if not found:
                            raise ValueError(
                                f"support contact target has no colliders: {root_path}"
                            )
                        targets.extend(found)
                return tuple(dict.fromkeys(targets))

            original = {
                name: resolve_targets((self.support_paths[name],)) for name in obj.support_names
            }
            excluded = getattr(getattr(obj, "spec", None), "parameters", {}).get(
                "excluded_entity_collisions", ()
            )
            excluded_paths = [
                self.support_paths[name] for name in excluded if name in self.support_paths
            ]
            aliases = {
                name: tuple(
                    path
                    for path in resolve_targets(
                        self.support_aliases.get(name, ()) if name not in excluded else ()
                    )
                    if path not in original[name]
                    and not any(
                        path == root or path.startswith(root + "/") for root in excluded_paths
                    )
                )
                for name in obj.support_names
            }
            conflicted = {
                name
                for name, extra in aliases.items()
                if any(
                    set(extra).intersection((*original[other], *aliases[other]))
                    for other in original
                    if other != name
                )
            }
            groups = {}
            for name in obj.support_names:
                # Keep the original named partition for ambiguous joint queries.
                targets = (*original[name], *(() if name in conflicted else aliases[name]))
                selected = []
                for path in targets:
                    if path not in indices:
                        indices[path] = len(paths)
                        paths.append(path)
                    selected.append(indices[path])
                groups[name] = tuple(selected)
            if obj.robot_filter_count:
                paths.extend(self.robot_contact_paths)
            obj.contact.cfg.filter_prim_paths_expr = paths
            obj.support_filter_indices = groups

    def load(self, spec, *, bind_existing=False, offset=(0, 0, 0)):
        asset = self.resolver.resolve(spec)
        resolved_spec = replace(spec, parameters=asset.parameters)
        source = asset.usd_path
        obj = self._create_object(
            resolved_spec, asset, source, bind_existing=bind_existing, offset=offset
        )
        if not spec.parameters.get("reuse_prim"):
            obj.usd_asset = describe(spec, source)
        return obj

    def _create_object(self, spec, asset, source, *, bind_existing=False, offset=(0, 0, 0)):
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObjectCfg

        path = spec.prim_path or "/World/Objects/" + spec.entity_id
        dynamic = spec.role in {"movable", "movable_container"}
        contact_enabled = dynamic and bool(self.contact_paths)
        if spec.parameters.get("reuse_prim"):
            if not self.sim.stage.GetPrimAtPath(path).IsValid():
                raise ValueError(f"Declared scene fixture does not exist: {path}")
            if not dynamic:
                if spec.parameters.get("contact_target", False):
                    sim_utils.define_rigid_body_properties(
                        path, sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)
                    )
                return SceneObject(spec, self.sim, path)
        position = tuple(a - b for a, b in zip(spec.position, offset))
        if not spec.parameters.get("reuse_prim"):
            orientation = (1, 0, 0, 0)
            if (
                (dynamic and asset.kind not in {"mounted_tool", "joint_chain"})
                or asset.kind in {"slider", "hinge"}
                or spec.role == "static"
            ):
                orientation = spec.parameters.get("initial_orientation_wxyz", orientation)
            if bind_existing and self.sim.stage.GetPrimAtPath(path).IsValid():
                from rbench.env.scene.assets import transform

                transform(self.sim.stage.GetPrimAtPath(path), position, quaternion=orientation)
            else:
                bind_reference(
                    self.sim.stage, path, source, position=position, orientation=orientation
                )
        if spec.role == "static" and spec.parameters.get("contact_target", False):
            # Named contact filters resolve rigid actors, not an Xform grouping
            # several independent static shapes. Preserve every child collider.
            sim_utils.define_rigid_body_properties(
                path, sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)
            )
        apply_initial_subtree_poses(self.sim.stage, path, spec.parameters)
        apply_instance_physics(self.sim.stage, path, spec.parameters, dynamic=dynamic)
        if asset.kind == "mounted_tool":
            from rbench.env.scene.mechanisms import MountedTool

            return MountedTool.load(
                spec, self.sim, path, self.support_paths[spec.parameters["parent_entity"]]
            )
        if asset.kind == "joint_chain":
            from rbench.env.scene.mechanisms import JointChain

            return JointChain.load(
                spec, self.sim, path, self.contact_paths, support_paths=self.support_paths
            )
        if asset.kind in {"slider", "hinge"}:
            from rbench.env.scene.mechanisms import Hinge, Slider

            return (Hinge if asset.kind == "hinge" else Slider).load(
                spec, self.sim, path, self.contact_paths
            )
        passive_contacts = bool(spec.parameters.get("passive_contacts", False))
        sensor_enabled = contact_enabled and not passive_contacts
        if dynamic and sensor_enabled:
            # Sleeping bodies stop reporting contact forces needed for release/support checks.
            sim_utils.activate_contact_sensors(path)
            if not spec.parameters.get("allow_sleep", False):
                sim_utils.modify_rigid_body_properties(
                    path, sim_utils.RigidBodyPropertiesCfg(sleep_threshold=0.0)
                )
        body = (
            _scene_rigid_object_type()(
                RigidObjectCfg(
                    prim_path=path,
                    spawn=None,
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=tuple(spec.position),
                        rot=tuple(spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
                    ),
                )
            )
            if dynamic
            else None
        )
        contact = None
        support_names = (
            () if passive_contacts else tuple(spec.parameters.get("support_contacts", []))
        )
        robot_paths = (
            self.robot_contact_paths
            if spec.parameters.get("robot_contact", False) and not passive_contacts
            else ()
        )
        if support_names and not sensor_enabled:
            raise ValueError("named support contacts require contact sensors and a dynamic object")
        if sensor_enabled:
            from isaaclab.sensors import ContactSensor, ContactSensorCfg

            capacity = spec.parameters.get("max_contact_data_count_per_prim")
            if capacity is not None and (type(capacity) is not int or capacity < 0):
                raise ValueError("max_contact_data_count_per_prim must be a nonnegative integer")
            contact_options = (
                {"max_contact_data_count_per_prim": capacity} if capacity is not None else {}
            )
            contact = ContactSensor(
                ContactSensorCfg(
                    prim_path=path,
                    update_period=0,
                    **contact_options,
                    filter_prim_paths_expr=[
                        *self.contact_paths,
                        *(self.support_paths[n] for n in support_names),
                        *robot_paths,
                    ],
                )
            )
        object_type = SceneObject
        if "electric_pump" in spec.parameters:
            from rbench.env.scene.mechanisms import ElectricPipette

            if not dynamic or contact is None:
                raise ValueError("electric pipette requires a movable body and contact sensors")
            object_type = ElectricPipette
        obj = object_type(spec, self.sim, path, body=body, contact=contact)
        obj.support_names = support_names
        obj.robot_filter_count = len(robot_paths)
        if not spec.parameters.get("visible", True):
            from pxr import UsdGeom

            UsdGeom.Imageable(self.sim.stage.GetPrimAtPath(path)).MakeInvisible()
        return obj
