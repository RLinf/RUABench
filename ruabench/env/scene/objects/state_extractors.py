"""Batched and per-object rigid state extraction."""

from functools import cache
from math import hypot

import numpy as np

from ruabench.core.state import set_arm_contact_evidence
from ruabench.env.scene.objects.contacts import (
    ZERO_VEC3,
    BatchContactReader,
    shared_contact_rows,
)
from ruabench.env.scene.objects.contacts import (
    grasped as is_grasped,
)
from ruabench.env.scene.objects.cpu_rigid import rigid_rotations
from ruabench.env.scene.objects.geometry import cpu_row, rotation_matrix, translate_entity_state
from ruabench.env.scene.objects.geometry import link_velocities as link_velocity_rows
from ruabench.env.scene.objects.window_kinematics import live_kinematics, live_transform
from ruabench.env.scene.physics.contacts import (
    PANDA_CONTACT_LINKS,
    contact_source,
    hand_contact_count,
    measure_dexterous_hand_contacts_np,
    measure_hand_contacts,
    measure_sharpa_arm_contacts,
    measure_sharpa_arm_contacts_np,
    zero_dexterous_hand_contacts,
)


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
def scene_rigid_object_type():
    from isaaclab.assets import RigidObject

    if not (
        hasattr(RigidObject, "instantaneous_wrench_composer")
        and hasattr(RigidObject, "permanent_wrench_composer")
    ):
        return RigidObject

    class SceneRigidObject(RigidObject):
        def write_data_to_sim(self):
            # An inactive composer has already cleared its force and torque buffers.
            composers = getattr(self, "_ruabench_composers", None)
            if composers is None:
                inst = self.instantaneous_wrench_composer
                perm = self.permanent_wrench_composer
                if hasattr(inst, "_active") and hasattr(perm, "_active"):
                    composers = self._ruabench_composers = (inst, perm)
                else:
                    if inst.active or perm.active:
                        super().write_data_to_sim()
                    return
            else:
                inst, perm = composers
            if not (inst._active or perm._active):
                return
            if True:
                fast = getattr(self, "_ruabench_cpu_inst_fast", None)
                if fast is None:
                    fast = (
                        str(getattr(inst, "device", None)) == "cpu"
                        and hasattr(inst, "composed_force_as_torch")
                        and hasattr(inst, "composed_torque_as_torch")
                        and hasattr(self, "_ALL_INDICES")
                    )
                    self._ruabench_cpu_inst_fast = fast
                if fast and inst.active and not perm.active:
                    force_t = inst.composed_force_as_torch
                    torque_t = inst.composed_torque_as_torch
                    desc = getattr(self, "_ruabench_wrench_desc", None)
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
                            desc = self._ruabench_wrench_desc = (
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
                            desc = self._ruabench_wrench_desc = False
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
            if not getattr(self, "_ruabench_batched", False) or getattr(
                self, "_ruabench_refresh_batched_wrench_pose", False
            ):
                super().update(dt)

        def refresh_unbatched(self, dt: float):
            super().update(dt)

    return SceneRigidObject


class RigidStateBatch(BatchContactReader):
    """Read existing rigid bodies together, independent of per-environment topology."""

    def __init__(self, bodies, sensors=()):
        from isaaclab.assets.rigid_object import RigidObjectData

        self.bodies = tuple(bodies)
        for body in self.bodies:
            body._ruabench_batched = True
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
        self._init_contacts(sensors)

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
        reuse_live = bool(getattr(self, "_live_for_refresh", False))
        live_by_view = (
            {id(v): live for v, _, _, live in (getattr(self, "_all_contact_entries", None) or ())}
            if reuse_live
            else None
        )
        self.invalidate_substep_cache()
        self.data.update(dt)
        self._latest_tf_np = None
        for sensor in self.sensors:
            sensor._ruabench_state_cache = None
            sensor._ruabench_contact_norms = None
            sensor._ruabench_contact_np = None
            sensor._ruabench_peak_contact_norms = None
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
            # PhysX reuses the view buffer for live substeps between outer snapshots.
            self._latest_tf_np = tf_np.copy()
            R_np = self._rot_buf
            if R_np.shape[0] != tf_np.shape[0]:
                R_np = self._rot_buf = np.empty((tf_np.shape[0], 3, 3), dtype=np.float64)
            rigid_rotations(tf_np, R_np)
            row_offsets = getattr(self, "_row_offsets", None)
            positions = None if row_offsets is not None else tf_np[:, :3].tolist()
            lin_vels = vel_np[:, :3].tolist()
            ang_vels = vel_np[:, 3:6].tolist()
            orientations = tf_np[:, (6, 3, 4, 5)].tolist()
            link_velocities = lin_vels
            if self._has_nonzero_com:
                link_velocities = link_velocity_rows(vel_np, R_np, self._neg_com_np).tolist()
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
                body._ruabench_fast_cache = (fast_rows, indices, self)
                body._ruabench_state_cache = None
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
                body._ruabench_fast_cache = None
                if len(indices) == 1:
                    index = indices[0]
                    body._ruabench_state_cache = (
                        [positions[index]],
                        [velocities[index]],
                        [orientations[index]],
                        [link_velocities[index]],
                    )
                else:
                    body._ruabench_state_cache = tuple(
                        [rows[index] for index in indices] for rows in states
                    )
        self._refresh_contacts(live_by_view)


class ObjectStateReader:
    """State and kinematics readers for a scene object."""

    def read_substep_kinematics(self, dt):
        """Read live kinematics, preserving the SDK wrench pose on direct PhysX reads."""
        body = self.body
        idx = self.body_index
        batched = getattr(body, "_ruabench_batched", False)
        refresh_pose = getattr(body, "_ruabench_refresh_batched_wrench_pose", False)
        view = getattr(body, "root_physx_view", None)
        if batched and (
            not refresh_pose or (view is not None and getattr(body, "device", None) == "cpu")
        ):
            if view is not None:
                tf, vel = live_kinematics(body, view, idx)
                return self.decode_substep_kinematics(tf, vel)
            if hasattr(body, "refresh_unbatched"):
                body.refresh_unbatched(dt)
        else:
            body.update(dt)
        data = body.data
        pose = cpu_row(body, data.root_link_pose_w[idx])
        vel = cpu_row(body, data.root_vel_w[idx])
        pos = (float(pose[0]), float(pose[1]), float(pose[2]))
        quat = (float(pose[3]), float(pose[4]), float(pose[5]), float(pose[6]))
        rot = rotation_matrix(quat)
        lin = (float(vel[0]), float(vel[1]), float(vel[2]))
        ang = (float(vel[3]), float(vel[4]), float(vel[5]))
        self._last_substep_pos = pos
        return pos, quat, rot, lin, ang

    def decode_substep_kinematics(self, tf, vel):
        """Decode a PhysX xyzw row and register its rotation for substep wrenches."""
        body = self.body
        tf = cpu_row(body, tf)
        vel = cpu_row(body, vel)
        pos = (float(tf[0]), float(tf[1]), float(tf[2]))
        quat = (float(tf[6]), float(tf[3]), float(tf[4]), float(tf[5]))
        rot = rotation_matrix(quat)
        lin = (float(vel[0]), float(vel[1]), float(vel[2]))
        ang = (float(vel[3]), float(vel[4]), float(vel[5]))
        self._last_substep_pos = pos
        self._substep_rot = rot
        sub_objs = getattr(body, "_ruabench_substep_rot_objs", None)
        if sub_objs is None:
            body._ruabench_substep_rot_objs = [self]
        elif self not in sub_objs:
            sub_objs.append(self)
        return pos, quat, rot, lin, ang

    def read_substep_position(self, dt):
        """Lightweight XYZ-only substep position read without velocities or rotation matrix."""
        body = self.body
        idx = self.body_index
        if getattr(body, "_ruabench_batched", False):
            view = getattr(body, "root_physx_view", None)
            if view is not None:
                tf = cpu_row(body, live_transform(body, view, idx))
                pos = (float(tf[0]), float(tf[1]), float(tf[2]))
                self._last_substep_pos = pos
                return pos
        return self.read_substep_kinematics(dt)[0]

    def get_state(self, robot_state=None, *, _offset=None):
        if self._has_named_arm_contacts():
            state = self._get_named_arm_state(robot_state)
            if _offset is not None:
                state["role"] = self._role
                return translate_entity_state(state, _offset)
            return state
        half = self._cached_half_size
        obj = self.body
        if obj is None:
            if _offset is not None and not self.visual_state:
                cached = self._cached_state_pair
                if cached is not None and cached[0] == _offset:
                    return cached[2]
            base = self._static_state_base
            if base is None:
                rotation = rotation_matrix(self.orientation)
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
                local = translate_entity_state(state, _offset)
                if not self.visual_state:
                    self._cached_state_pair = (_offset, state, local)
                return local
            return state
        fast = getattr(obj, "_ruabench_fast_cache", None)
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
            cache = getattr(obj, "_ruabench_state_cache", None)
            if cache is None:
                cache = read_shared_state(obj)
                obj._ruabench_state_cache = cache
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
                rotation = rotation_matrix(orientation)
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
            np_cache = getattr(sensor, "_ruabench_contact_np", None)
            if dexterous_hand:
                if np_cache is not None:
                    mat_np, mat_norms, net_norms, np_indices = np_cache[:4]
                    np_row_idx = np_indices[self.contact_index]
                    row_nz_arr = np_cache[4] if len(np_cache) > 4 else None
                    if row_nz_arr is not None and not row_nz_arr[np_row_idx]:
                        row_is_zero = True
                        contact = zero_dexterous_hand_contacts(
                            robot_state,
                            net_norms[np_row_idx],
                            robot_filter_count=self.robot_filter_count,
                            num_filters=int(mat_np.shape[1]),
                        )
                        grasped = False
                    else:
                        norms_row = mat_norms[np_row_idx]
                        contact = measure_dexterous_hand_contacts_np(
                            mat_np[np_row_idx],
                            norms_row,
                            net_norms[np_row_idx],
                            robot_state,
                            robot_filter_count=self.robot_filter_count,
                        )
                        grasped = contact["engagement_n"] > 0.1
                    grasped_source = "multi_link_contact"
                else:
                    contact_cache = getattr(sensor, "_ruabench_state_cache", None)
                    if contact_cache is None:
                        contact_cache = shared_contact_rows(sensor)
                        sensor._ruabench_state_cache = contact_cache
                        sensor._ruabench_contact_norms = None
                    contact_vectors = contact_cache[0][self.contact_index][0]
                    force_vectors = contact_vectors
                    contact = measure_hand_contacts(
                        contact_vectors,
                        contact_cache[1][self.contact_index][0],
                        robot_state,
                        robot_filter_count=self.robot_filter_count,
                    )
                    grasped = is_grasped(
                        contact,
                        float("inf"),
                        robot_state.get("finger_gap", float("inf"))
                        if robot_state
                        else float("inf"),
                    )
                    grasped_source = contact_source(contact)
            else:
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
                    contact_cache = getattr(sensor, "_ruabench_state_cache", None)
                    if contact_cache is None:
                        contact_cache = shared_contact_rows(sensor)
                        sensor._ruabench_state_cache = contact_cache
                        sensor._ruabench_contact_norms = None
                    contact_vectors = contact_cache[0][self.contact_index][0]
                    force_vectors = contact_vectors
                    norm_cache = getattr(sensor, "_ruabench_contact_norms", None)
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
            hand_count = hand_contact_count(robot_state) if dexterous_hand else 2
            support_items = self._support_items
            if (
                support_items is None
                or len(support_items) != len(self.support_names)
                or getattr(self, "_support_items_hc", None) != hand_count
            ):
                support_items = self._support_items = tuple(
                    (name, self.support_filter_indices.get(name, (hand_count + i,)))
                    for i, name in enumerate(self.support_names)
                )
                self._support_items_hc = hand_count
                self._zero_sup_n = {name: 0.0 for name in self.support_names}
                self._zero_sup_w = {name: ZERO_VEC3 for name in self.support_names}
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
        if self.contact is not None:
            self._add_contact_window_peaks(state, robot_state)
        return state

    def _get_local_state(self, robot_state, offset):
        """Low-overhead local-frame state reader for batched CPU rigid bodies."""
        if getattr(self.contact, "_ruabench_peak_contact_norms", None) is not None:
            state = self.get_state(robot_state, _offset=offset)
            state["role"] = self.spec.role
            return state
        obj = self.body
        if obj is None:
            if not self.visual_state:
                cached = self._cached_state_pair
                if cached is not None and (cached[0] is offset or cached[0] == offset):
                    return cached[2]
            return self.get_state(robot_state, _offset=offset)
        if self._has_named_arm_contacts():
            return self.get_state(robot_state, _offset=offset)
        dexterous_hand = (
            bool(robot_state)
            and tuple(robot_state.get("contact_link_names", PANDA_CONTACT_LINKS))
            != PANDA_CONTACT_LINKS
        )
        try:
            fast = obj._ruabench_fast_cache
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
            if getattr(sensor, "_ruabench_peak_contact_norms", None) is not None:
                return self.get_state(robot_state, _offset=offset)
            try:
                np_cache = sensor._ruabench_contact_np
            except AttributeError:
                return self.get_state(robot_state, _offset=offset)
            if np_cache is None or len(np_cache) < 5:
                return self.get_state(robot_state, _offset=offset)
            np_row_idx = self._fast_contact_row_i
            if np_row_idx < 0:
                np_row_idx = self._fast_contact_row_i = np_cache[3][self.contact_index]
            if not np_cache[4][np_row_idx]:
                if dexterous_hand:
                    contact = zero_dexterous_hand_contacts(
                        robot_state,
                        np_cache[2][np_row_idx],
                        robot_filter_count=self.robot_filter_count,
                        num_filters=int(np_cache[0].shape[1]),
                    )
                    grasped_source = "multi_link_contact"
                else:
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
                    grasped_source = "bilateral_contact"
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
                    "grasped_source": grasped_source,
                    "grasp_offset_m": self._grasp_offset_m,
                    "place_offset_m": self._place_offset_m,
                    "contact_force_n": contact,
                    "contact_force_peak_n": contact,
                    "role": self._role,
                }
                if self.support_names:
                    hand_count = hand_contact_count(robot_state) if dexterous_hand else 2
                    support_items = self._support_items
                    if (
                        support_items is None
                        or len(support_items) != len(self.support_names)
                        or getattr(self, "_support_items_hc", None) != hand_count
                    ):
                        support_items = self._support_items = tuple(
                            (name, self.support_filter_indices.get(name, (hand_count + i,)))
                            for i, name in enumerate(self.support_names)
                        )
                        self._support_items_hc = hand_count
                        self._zero_sup_n = {name: 0.0 for name in self.support_names}
                        self._zero_sup_w = {name: ZERO_VEC3 for name in self.support_names}
                    sup_n = self._zero_sup_n.copy()
                    state["support_contact_n"] = sup_n
                    state["support_contact_peak_n"] = sup_n
                    state["support_contact_force_w"] = self._zero_sup_w.copy()
            else:
                norms_row = np_cache[1][np_row_idx]
                if dexterous_hand:
                    contact = measure_dexterous_hand_contacts_np(
                        np_cache[0][np_row_idx],
                        norms_row,
                        np_cache[2][np_row_idx],
                        robot_state,
                        robot_filter_count=self.robot_filter_count,
                    )
                    grasped = contact["engagement_n"] > 0.1
                    grasped_source = "multi_link_contact"
                else:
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
                    grasped = (lf if lf < rf else rf) > 0.1
                    grasped_source = "bilateral_contact"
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
                    "grasped_source": grasped_source,
                    "grasp_offset_m": self._grasp_offset_m,
                    "place_offset_m": self._place_offset_m,
                    "contact_force_n": contact,
                    "contact_force_peak_n": contact,
                    "role": self._role,
                }
                if self.support_names:
                    hand_count = hand_contact_count(robot_state) if dexterous_hand else 2
                    support_items = self._support_items
                    if (
                        support_items is None
                        or len(support_items) != len(self.support_names)
                        or getattr(self, "_support_items_hc", None) != hand_count
                    ):
                        support_items = self._support_items = tuple(
                            (name, self.support_filter_indices.get(name, (hand_count + i,)))
                            for i, name in enumerate(self.support_names)
                        )
                        self._support_items_hc = hand_count
                        self._zero_sup_n = {name: 0.0 for name in self.support_names}
                        self._zero_sup_w = {name: ZERO_VEC3 for name in self.support_names}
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
                    state["support_contact_peak_n"] = support_forces
        else:
            if dexterous_hand:
                grasped = False
                grasped_source = "unavailable"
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
                grasped_source = "geometry_heuristic"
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
                "grasped_source": grasped_source,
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
        if sensor is not None:
            self._add_contact_window_peaks(state, robot_state)
        return state

    def _get_named_arm_state(self, robot_state):
        half = self._cached_half_size
        if half is None:
            half = self._cached_half_size = self._half_size()
        if self.body is None:
            base = self._static_state_base
            if base is None:
                rotation = rotation_matrix(self.orientation)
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
            return state
        obj = self.body
        bidx = self.body_index
        fast = getattr(obj, "_ruabench_fast_cache", None)
        if fast is not None:
            rows, indices = fast[:2]
            row = indices[bidx]
            p_rows = rows[0]
            if p_rows is None:
                p_rows = rows[0] = fast[2]._latest_tf_np[:, :3].tolist()
            position = list(p_rows[row])
            velocity = rows[1][row]
            angular_velocity = rows[2][row]
            orientation = rows[3][row]
            link_velocity = rows[4][row]
            rotation = rows[5][row]
            r0, r1, r2 = rotation[0], rotation[1], rotation[2]
            h0, h1, h2 = half[0], half[1], half[2]
            extent = (
                abs(r0[0]) * h0 + abs(r0[1]) * h1 + abs(r0[2]) * h2,
                abs(r1[0]) * h0 + abs(r1[1]) * h1 + abs(r1[2]) * h2,
                abs(r2[0]) * h0 + abs(r2[1]) * h1 + abs(r2[2]) * h2,
            )
        else:
            cache = obj.__dict__.get("_ruabench_state_cache")
            if cache is None:
                cache = read_shared_state(obj)
                obj._ruabench_state_cache = cache
            position = list(cache[0][bidx])
            velocity = cache[1][bidx][:3]
            angular_velocity = cache[1][bidx][3:6]
            orientation = cache[2][bidx]
            link_velocity = cache[3][bidx][:3]
            cq = self._cached_quat
            if cq is orientation or cq == orientation:
                rotation = self._cached_rotation
                extent = self._cached_extent
            else:
                rotation = rotation_matrix(orientation)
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
        if robot_state and self.contact is None and "finger_mid_position" in robot_state:
            fm = robot_state["finger_mid_position"]
            dx, dy, dz = (
                grasp_position[0] - fm[0],
                grasp_position[1] - fm[1],
                grasp_position[2] - fm[2],
            )
            distance = (dx * dx + dy * dy + dz * dz) ** 0.5
        else:
            distance = float("inf")
        dexterous_hand = (
            bool(robot_state)
            and tuple(robot_state.get("contact_link_names", PANDA_CONTACT_LINKS))
            != PANDA_CONTACT_LINKS
        )
        contact = None
        contact_peak = None
        norms = None
        peak_norms = None
        by_arm = {}
        is_zero_dex_contact = False
        is_row_zero = False
        contact_vectors = None
        force_vectors = None
        row_mat = None
        if self.contact is not None:
            sensor = self.contact
            assigned = self.spec.parameters.get("grasp_arm_id")
            dexterous_arms = getattr(self, "dexterous_contact_arms", {})
            peak_cache = getattr(sensor, "_ruabench_peak_contact_norms", None)
            np_cache = getattr(sensor, "_ruabench_contact_np", None)
            norm_cache = None
            net_n = None
            net = None
            if np_cache is not None:
                mat_np, mat_norms, net_norms, np_indices = np_cache[:4]
                np_row_idx = np_indices[self.contact_index]
                row_nz_arr = np_cache[4] if len(np_cache) > 4 else None
                net_n = net_norms[np_row_idx]
                is_row_zero = row_nz_arr is not None and not row_nz_arr[np_row_idx]
                row_mat = mat_np[np_row_idx]
                if not is_row_zero:
                    norms = mat_norms[np_row_idx]
            else:
                contact_cache = getattr(sensor, "_ruabench_state_cache", None)
                if contact_cache is None:
                    contact_cache = shared_contact_rows(sensor)
                    sensor._ruabench_state_cache = contact_cache
                    sensor._ruabench_contact_norms = None
                    sensor._ruabench_contact_zero_rows = None
                contact_vectors = contact_cache[0][self.contact_index][0]
                force_vectors = contact_vectors
                norm_cache = getattr(sensor, "_ruabench_contact_norms", None)
                net = contact_cache[1][self.contact_index][0]
                if norm_cache is not None:
                    norms = norm_cache[0][self.contact_index]
                    net_n = norm_cache[1][self.contact_index]
                else:
                    net_n = hypot(*net)
                zr_pair = getattr(sensor, "_ruabench_contact_zero_rows", None)
                is_row_zero = (
                    zr_pair is not None
                    and zr_pair[0] is contact_cache
                    and bool(zr_pair[1][self.contact_index])
                )
            if dexterous_arms:
                is_zero_hand = is_row_zero
                if not is_zero_hand and norms is not None:
                    max_col = getattr(self, "_dexterous_hand_max_col", 0)
                    if (
                        max_col
                        and not any(norms[:max_col])
                        and (
                            not self.robot_filter_count
                            or not any(norms[-self.robot_filter_count :])
                        )
                    ):
                        is_zero_hand = True
                zero_templates = getattr(self, "_zero_dexterous_arm_templates", None)
                if is_zero_hand and zero_templates:
                    is_zero_dex_contact = True
                    by_arm = {
                        arm: {**tmpl, "net_contact_n": net_n}
                        for arm, tmpl in zero_templates.items()
                    }
                    selected = by_arm.get(assigned) or next(iter(by_arm.values()))
                    contact = {**selected, "robot_n": 0.0}
                else:
                    for arm, hand in dexterous_arms.items():
                        channels = self.arm_contact_indices[arm]
                        if (
                            norms is not None
                            and zero_templates
                            and arm in zero_templates
                            and all(norms[i] == 0.0 for i in channels)
                        ):
                            by_arm[arm] = {**zero_templates[arm], "net_contact_n": net_n}
                        elif row_mat is not None and norms is not None:
                            by_arm[arm] = measure_sharpa_arm_contacts_np(
                                row_mat, norms, channels, net_n, hand
                            )
                        else:
                            if contact_vectors is None:
                                contact_vectors = row_mat.tolist()
                                force_vectors = contact_vectors
                            if net is None:
                                net = (
                                    np_cache[5][np_row_idx].tolist()
                                    if np_cache is not None and len(np_cache) > 5
                                    else [net_n, 0.0, 0.0]
                                )
                            by_arm[arm] = measure_sharpa_arm_contacts(
                                [contact_vectors[i] for i in channels], net, hand
                            )
                    selected = by_arm.get(assigned) or max(
                        by_arm.values(), key=lambda row: row["engagement_n"]
                    )
                    robot_force = sum(row["hand_n"] for row in by_arm.values())
                    if self.robot_filter_count:
                        robot_force += (
                            sum(norms[-self.robot_filter_count :])
                            if norms is not None
                            else sum(
                                hypot(*force)
                                for force in contact_vectors[-self.robot_filter_count :]
                            )
                        )
                    contact = dict(selected, robot_n=robot_force)
                if peak_cache is not None and peak_cache is not norm_cache:
                    peak_norms = peak_cache[0][self.contact_index]
                    has_exact_agg = len(peak_cache) >= 5
                    max_col = getattr(self, "_dexterous_hand_max_col", 0) or len(
                        getattr(self, "grasp_contact_paths", ()) or ()
                    )
                    peak_hand_links = peak_norms[:max_col] if max_col else peak_norms
                    hand_peak = (
                        float(peak_cache[2][self.contact_index])
                        if has_exact_agg
                        else float(sum(peak_hand_links))
                    )
                    contact_peak = {
                        **contact,
                        "hand_n": max(contact.get("hand_n", 0.0), hand_peak),
                        "hand_max_n": float(max(peak_hand_links, default=0.0)),
                        "net_contact_n": float(peak_cache[1][self.contact_index]),
                    }
                    if self.robot_filter_count:
                        robot_peak = (
                            float(peak_cache[3][self.contact_index])
                            if has_exact_agg
                            else float(
                                sum(peak_hand_links) + sum(peak_norms[-self.robot_filter_count :])
                            )
                        )
                        contact_peak["robot_n"] = max(contact.get("robot_n", 0.0), robot_peak)
                else:
                    contact_peak = contact
            elif dexterous_hand:
                if row_mat is not None and is_row_zero:
                    contact = zero_dexterous_hand_contacts(
                        robot_state,
                        net_n,
                        robot_filter_count=self.robot_filter_count,
                        num_filters=int(row_mat.shape[0]),
                    )
                elif row_mat is not None and norms is not None:
                    contact = measure_dexterous_hand_contacts_np(
                        row_mat,
                        norms,
                        net_n,
                        robot_state,
                        robot_filter_count=self.robot_filter_count,
                    )
                else:
                    if contact_vectors is None:
                        contact_vectors = row_mat.tolist()
                        force_vectors = contact_vectors
                    if net is None:
                        net = (
                            np_cache[5][np_row_idx].tolist()
                            if np_cache is not None and len(np_cache) > 5
                            else [net_n, 0.0, 0.0]
                        )
                    contact = measure_hand_contacts(
                        contact_vectors,
                        net,
                        robot_state,
                        robot_filter_count=self.robot_filter_count,
                    )
                if peak_cache is not None and peak_cache is not norm_cache:
                    peak_norms = peak_cache[0][self.contact_index]
                    hand_count = hand_contact_count(robot_state)
                    peak_hand_links = peak_norms[:hand_count]
                    has_exact_agg = len(peak_cache) >= 5
                    hand_peak = (
                        float(peak_cache[2][self.contact_index])
                        if has_exact_agg
                        else float(sum(peak_hand_links))
                    )
                    contact_peak = {
                        **contact,
                        "hand_n": max(contact.get("hand_n", 0.0), hand_peak),
                        "hand_max_n": float(max(peak_hand_links, default=0.0)),
                        "net_contact_n": float(peak_cache[1][self.contact_index]),
                    }
                    if self.robot_filter_count:
                        robot_peak = (
                            float(peak_cache[3][self.contact_index])
                            if has_exact_agg
                            else float(
                                sum(peak_hand_links) + sum(peak_norms[-self.robot_filter_count :])
                            )
                        )
                        contact_peak["robot_n"] = max(contact.get("robot_n", 0.0), robot_peak)
                else:
                    contact_peak = contact
            else:
                finger_count = len(getattr(self, "grasp_contact_paths", ()) or ())
                if is_row_zero:
                    if finger_count < 2 or finger_count % 2:
                        finger_count = 2
                    contact = {
                        "left_finger_n": 0.0,
                        "right_finger_n": 0.0,
                        "net_contact_n": net_n,
                    }
                    by_arm = {
                        arm: {
                            "left_finger_n": 0.0,
                            "right_finger_n": 0.0,
                            "net_contact_n": net_n,
                        }
                        for arm in getattr(self, "grasp_arm_filter_indices", {})
                    }
                    if assigned in by_arm:
                        contact = by_arm[assigned]
                    if self.robot_filter_count:
                        contact["robot_n"] = 0.0
                else:
                    n_cols = len(norms) if norms is not None else len(contact_vectors)
                    if finger_count < 2 or finger_count > n_cols or finger_count % 2:
                        finger_count = 2
                    finger_forces = (
                        norms[:finger_count]
                        if norms is not None
                        else [hypot(*row) for row in contact_vectors[:finger_count]]
                    )
                    pairs = list(zip(finger_forces[0::2], finger_forces[1::2]))
                    left_n, right_n = max(pairs, key=lambda pair: min(pair))
                    contact = {
                        "left_finger_n": left_n,
                        "right_finger_n": right_n,
                        "net_contact_n": net_n,
                    }
                    by_arm = {
                        arm: {
                            "left_finger_n": finger_forces[indices[0]],
                            "right_finger_n": finger_forces[indices[1]],
                            "net_contact_n": net_n,
                        }
                        for arm, indices in getattr(self, "grasp_arm_filter_indices", {}).items()
                    }
                    if assigned in by_arm:
                        contact = by_arm[assigned]
                    if self.robot_filter_count:
                        contact["robot_n"] = sum(finger_forces) + (
                            sum(norms[-self.robot_filter_count :])
                            if norms is not None
                            else sum(
                                hypot(*force)
                                for force in contact_vectors[-self.robot_filter_count :]
                            )
                        )
                if peak_cache is not None and peak_cache is not norm_cache:
                    peak_norms = peak_cache[0][self.contact_index]
                    has_exact_agg = len(peak_cache) >= 5
                    peak_fingers = peak_norms[:finger_count]
                    p_left_n, p_right_n = max(
                        zip(peak_fingers[0::2], peak_fingers[1::2]), key=lambda pair: min(pair)
                    )
                    contact_peak = {
                        "left_finger_n": p_left_n,
                        "right_finger_n": p_right_n,
                        "net_contact_n": peak_cache[1][self.contact_index],
                    }
                    if self.robot_filter_count:
                        robot_peak = (
                            float(peak_cache[3][self.contact_index])
                            if has_exact_agg
                            else float(
                                sum(peak_fingers) + sum(peak_norms[-self.robot_filter_count :])
                            )
                        )
                        contact_peak["robot_n"] = max(contact.get("robot_n", 0.0), robot_peak)
                else:
                    contact_peak = contact
        state = {
            "position": position,
            "velocity": velocity,
            "link_velocity": link_velocity,
            "angular_velocity": angular_velocity,
            "orientation_wxyz": orientation,
            "rotation": rotation,
            "half_size": half,
            "extents": extent,
            "grasped": is_grasped(
                contact,
                distance,
                robot_state.get("finger_gap", float("inf")) if robot_state else float("inf"),
            ),
            "grasped_source": (
                contact_source(contact)
                if contact is not None
                else "unavailable"
                if dexterous_hand
                else "geometry_heuristic"
            ),
            "grasp_offset_m": self._grasp_offset_m,
            "place_offset_m": self._place_offset_m,
            "contact_force_n": contact,
        }
        if contact_peak is not None:
            state["contact_force_peak_n"] = contact_peak
        if not dexterous_hand and self.arm_contact_indices and contact is not None:
            if is_row_zero:
                state["arm_contact_force_n"] = {
                    arm: {"left_finger_n": 0.0, "right_finger_n": 0.0}
                    for arm in self.arm_contact_indices
                }
            elif norms is not None:
                state["arm_contact_force_n"] = {
                    arm: {"left_finger_n": norms[left], "right_finger_n": norms[right]}
                    for arm, (left, right) in self.arm_contact_indices.items()
                }
            else:
                state["arm_contact_force_n"] = {
                    arm: {
                        "left_finger_n": hypot(*contact_vectors[left]),
                        "right_finger_n": hypot(*contact_vectors[right]),
                    }
                    for arm, (left, right) in self.arm_contact_indices.items()
                }
            if peak_norms is not None:
                state["contact_force_peak_by_arm_n"] = {
                    arm: {
                        "left_finger_n": float(peak_norms[left]),
                        "right_finger_n": float(peak_norms[right]),
                    }
                    for arm, (left, right) in self.arm_contact_indices.items()
                }
        if self.spec.parameters.get("grasp_arm_id") and contact is not None:
            state["grasped_by"] = self.spec.parameters["grasp_arm_id"] if state["grasped"] else None
        if is_zero_dex_contact:
            state["contact_force_by_arm_n"] = by_arm
            state["grasped_by_arms"] = []
            if dexterous_hand:
                state["arm_contact_force_n"] = by_arm
            state["grasped"] = False
            state["grasped_by"] = None
        else:
            if contact is not None:
                measured = {**state.get("arm_contact_force_n", {}), **by_arm}
                if measured:
                    set_arm_contact_evidence(state, measured)
                    if dexterous_hand and by_arm:
                        state["arm_contact_force_n"] = by_arm
            if by_arm:
                state["grasped"] = bool(state["grasped_by_arms"])
                state["grasped_by"] = (
                    assigned
                    if assigned in state["grasped_by_arms"]
                    else next(iter(state["grasped_by_arms"]), None)
                )
        if self.support_names:
            support_vectors, support_forces = {}, {}
            support_peaks = {} if peak_norms is not None else None
            single_supp = getattr(self, "_compiled_support_single", None)
            if single_supp is None:
                if all(
                    name in self.support_filter_indices
                    and len(self.support_filter_indices[name]) == 1
                    for name in self.support_names
                ):
                    single_supp = tuple(
                        (name, self.support_filter_indices[name][0]) for name in self.support_names
                    )
                else:
                    single_supp = False
                self._compiled_support_single = single_supp
                if not single_supp and all(
                    name in self.support_filter_indices for name in self.support_names
                ):
                    self._compiled_support_specs = tuple(
                        (name, tuple(self.support_filter_indices[name]))
                        for name in self.support_names
                    )
                else:
                    self._compiled_support_specs = False
            if is_row_zero:
                for i, name in enumerate(self.support_names):
                    support_vectors[name] = [0.0, 0.0, 0.0]
                    support_forces[name] = 0.0
                    if support_peaks is not None:
                        indices = self.support_filter_indices.get(
                            name, (hand_contact_count(robot_state) + i,)
                        )
                        if len(indices) == 1:
                            support_peaks[name] = peak_norms[indices[0]]
                        else:
                            multi_map = peak_cache[4] if len(peak_cache) >= 5 else {}
                            if name in multi_map:
                                support_peaks[name] = float(multi_map[name][self.contact_index])
                            else:
                                support_peaks[name] = max(
                                    0.0, *(peak_norms[index] for index in indices)
                                )
            elif single_supp and norms is not None:
                for name, idx in single_supp:
                    n_val = norms[idx]
                    if n_val == 0.0:
                        support_vectors[name] = [0.0, 0.0, 0.0]
                        support_forces[name] = 0.0
                    else:
                        if row_mat is not None:
                            v = row_mat[idx]
                            support_vectors[name] = [float(v[0]), float(v[1]), float(v[2])]
                        else:
                            vector = force_vectors[idx]
                            support_vectors[name] = [vector[0], vector[1], vector[2]]
                        support_forces[name] = n_val
                    if support_peaks is not None:
                        support_peaks[name] = max(support_forces[name], peak_norms[idx])
            elif row_mat is not None and norms is not None:
                for i, name in enumerate(self.support_names):
                    indices = self.support_filter_indices.get(
                        name, (hand_contact_count(robot_state) + i,)
                    )
                    if len(indices) == 1:
                        idx = indices[0]
                        n_val = norms[idx]
                        if n_val == 0.0:
                            support_vectors[name] = [0.0, 0.0, 0.0]
                            support_forces[name] = 0.0
                        else:
                            v = row_mat[idx]
                            support_vectors[name] = [float(v[0]), float(v[1]), float(v[2])]
                            support_forces[name] = n_val
                        if support_peaks is not None:
                            support_peaks[name] = max(support_forces[name], peak_norms[idx])
                    else:
                        tx = ty = tz = 0.0
                        any_nz = False
                        for index in indices:
                            if norms[index] != 0.0:
                                any_nz = True
                                v = row_mat[index]
                                tx += float(v[0])
                                ty += float(v[1])
                                tz += float(v[2])
                        if any_nz:
                            support_vectors[name] = [tx, ty, tz]
                            support_forces[name] = hypot(tx, ty, tz)
                        else:
                            support_vectors[name] = [0.0, 0.0, 0.0]
                            support_forces[name] = 0.0
                        if support_peaks is not None:
                            multi_map = peak_cache[4] if len(peak_cache) >= 5 else {}
                            if name in multi_map:
                                support_peaks[name] = max(
                                    support_forces[name], float(multi_map[name][self.contact_index])
                                )
                            else:
                                support_peaks[name] = max(
                                    support_forces[name], *(peak_norms[index] for index in indices)
                                )
            else:
                if force_vectors is None and row_mat is not None:
                    force_vectors = row_mat.tolist()
                for i, name in enumerate(self.support_names):
                    indices = self.support_filter_indices.get(
                        name, (hand_contact_count(robot_state) + i,)
                    )
                    if len(indices) == 1:
                        idx = indices[0]
                        vector = force_vectors[idx]
                        support_vectors[name] = [vector[0], vector[1], vector[2]]
                        support_forces[name] = norms[idx] if norms is not None else hypot(*vector)
                        if support_peaks is not None:
                            support_peaks[name] = max(support_forces[name], peak_norms[idx])
                    else:
                        tx = ty = tz = 0.0
                        for index in indices:
                            fv = force_vectors[index]
                            tx += fv[0]
                            ty += fv[1]
                            tz += fv[2]
                        support_vectors[name] = [tx, ty, tz]
                        support_forces[name] = hypot(tx, ty, tz)
                        if support_peaks is not None:
                            multi_map = peak_cache[4] if len(peak_cache) >= 5 else {}
                            if name in multi_map:
                                support_peaks[name] = max(
                                    support_forces[name], float(multi_map[name][self.contact_index])
                                )
                            else:
                                support_peaks[name] = max(
                                    support_forces[name], *(peak_norms[index] for index in indices)
                                )
            state["support_contact_force_w"] = support_vectors
            state["support_contact_n"] = support_forces
            state["support_contact_peak_n"] = (
                support_peaks if support_peaks is not None else support_forces
            )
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
        if self._has_named_arm_contacts():
            world = self._get_named_arm_state(robot_state)
            world["role"] = self._role
            return world, translate_entity_state(world, offset)
        if getattr(self.contact, "_ruabench_peak_contact_norms", None) is not None:
            state = self.get_state(robot_state)
            state["role"] = self.spec.role
            return state, translate_entity_state(state, offset)
        if self.body is None and not self.visual_state:
            cached = getattr(self, "_cached_state_pair", None)
            if cached is not None and cached[0] == offset:
                return cached[1], cached[2]
            world = self.get_state(robot_state)
            world["role"] = self.spec.role
            local = translate_entity_state(world, offset)
            self._cached_state_pair = (offset, world, local)
            return world, local
        if not self.visual_state and self.body is not None:
            fast = getattr(self.body, "_ruabench_fast_cache", None)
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
            cache = getattr(self.body, "_ruabench_state_cache", None)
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
                    local = translate_entity_state(world, offset)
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
                np_cache = getattr(self.contact, "_ruabench_contact_np", None)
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
                contact_cache = getattr(self.contact, "_ruabench_state_cache", None)
                norm_cache = getattr(self.contact, "_ruabench_contact_norms", None)
                peak_cache = getattr(self.contact, "_ruabench_peak_contact_norms", None)
                has_distinct_peak = peak_cache is not None and peak_cache is not norm_cache
                if contact_cache is not None and norm_cache is not None and not has_distinct_peak:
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
                    local = translate_entity_state(world, offset)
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
                if has_distinct_peak:
                    self._cached_dyn_pair = None
        world = self.get_state(robot_state)
        world["role"] = self.spec.role
        return world, translate_entity_state(world, offset)
