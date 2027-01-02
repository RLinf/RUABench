"""Robot state reads, tactile sampling, and hand geometry."""

import math

import numpy as np

from ruabench.core import fast_flags as _FAST_FLAGS
from ruabench.core.native import load_optional

_FAST_CONTACTS = load_optional("_fast_contacts")
_FAST_KINEMATICS = load_optional("_fast_kinematics")

TACTILE_CONTACT_THRESHOLD_N = 0.05


def localize_robot_positions(row, offset):
    """Translate one owned robot reading into task coordinates, keeping directions unchanged."""
    x, y, z = offset
    for key in (
        "hand_position",
        "finger_mid_position",
        "left_finger_position",
        "right_finger_position",
    ):
        if key in row:
            p = row[key]
            row[key] = [p[0] - x, p[1] - y, p[2] - z] if x or y or z else list(p)


def rotate_vec_by_quat_inv(vec, quat_wxyz):
    """Rotate a 3D world vector into a local frame given orientation quaternion (w, x, y, z)."""
    w, x, y, z = quat_wxyz
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-12:
        return [float(vec[0]), float(vec[1]), float(vec[2])]
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    cx, cy, cz = -x, -y, -z
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    tx = 2.0 * (cy * vz - cz * vy)
    ty = 2.0 * (cz * vx - cx * vz)
    tz = 2.0 * (cx * vy - cy * vx)
    return [
        vx + w * tx + (cy * tz - cz * ty),
        vy + w * ty + (cz * tx - cx * tz),
        vz + w * tz + (cx * ty - cy * tx),
    ]


def _pad_rotations(root, pad_paths):
    """Return USD row-vector rotations from each fixed joint to its pad link."""
    from pxr import Gf, Usd, UsdPhysics

    rotations = {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdPhysics.FixedJoint):
            continue
        joint = UsdPhysics.FixedJoint(prim)
        if not joint.GetJointEnabledAttr().Get():
            continue
        for target in joint.GetBody1Rel().GetTargets():
            path = str(target)
            if path not in pad_paths:
                continue
            # A displaced joint would also require a moment-arm correction.
            if path in rotations or joint.GetLocalPos1Attr().Get().GetLength() > 1e-8:
                raise ValueError(f"expected one fixed joint at the pad origin: {path}")
            q = Gf.Quatd(joint.GetLocalRot1Attr().Get()).GetNormalized()
            rotations[path] = Gf.Matrix3d(q)
    if missing := set(pad_paths) - rotations.keys():
        raise ValueError(f"missing pad fixed joints: {sorted(missing)}")
    return np.asarray([rotations[path] for path in pad_paths], dtype=np.float32)


class RobotStateReads:
    def bind_tactile_pads(self, enabled):
        """Resolve the instrumented links once per articulation, in model order."""
        self.tactile_pads = self.profile.tactile_pads if enabled else {}
        self._pad_indices = [
            self.articulation.body_names.index(link) for link in self.tactile_pads.values()
        ]
        if self.tactile_pads:
            self._pad_rotations = _pad_rotations(
                self.sim.stage.GetPrimAtPath(self.prim_path),
                [
                    f"{self.prim_path}/{self.profile.body_paths[link]}"
                    for link in self.tactile_pads.values()
                ],
            )

    def _sensor_batch(self):
        """Read each tensor once for the environments sharing this articulation."""
        arm = list(self.arm_ids)
        joints = arm if self.supports_gripper_width else arm + list(self.hand_ids)
        velocity = self.articulation.data.joint_vel[:, joints].cpu().tolist()
        torque = loads = None
        if self.profile.has_joint_torque_sensors:
            projected = self.articulation.root_physx_view.get_dof_projected_joint_forces()
            torque = projected[:, arm].cpu().tolist()
        if self.tactile_pads:
            # Convert parent-on-child loads to pad-on-support loads in pad axes.
            incoming = self.articulation.root_physx_view.get_link_incoming_joint_force()
            pads = incoming[:, self._pad_indices].cpu().numpy()
            local = -pads.reshape(*pads.shape[:2], 2, 3) @ self._pad_rotations
            loads = local.reshape(pads.shape)
        return velocity, torque, loads

    def sensor_readings(self):
        """Return owned rows with the same lifetime boundary as the pose snapshot."""
        art = self.articulation
        # Both scene refresh and robot reset invalidate the shared pose cache.
        state = getattr(art, "_ruabench_state_cache", None)
        cached = getattr(art, "_ruabench_sensor_cache", None)
        if state is None or cached is None or cached[0] is not state:
            batch = self._sensor_batch()
            if state is not None:
                art._ruabench_sensor_cache = (state, batch)
        else:
            batch = cached[1]
        velocity, torque, loads = batch
        i = self.env_index
        n = len(self.arm_ids)
        readings = {"joint_vel": velocity[i][:n]}
        if not self.supports_gripper_width:
            readings["hand_joint_vel"] = velocity[i][n:]
        if torque is not None:
            readings["joint_torque_nm"] = torque[i].copy()
        if loads is not None:
            readings["tactile"] = dict(zip(self.tactile_pads, loads[i].tolist(), strict=True))
        return readings

    @staticmethod
    def _shared_robot_rows(
        body,
        hand_id,
        left_finger_id=None,
        right_finger_id=None,
        *,
        return_kinematics_updated=False,
    ):
        """Read actor poses without converting unused link quaternions; keep owned snapshots."""
        data = body.data
        sim_view = data._physics_sim_view
        token = getattr(sim_view, "_ruabench_kinematics_token", None)
        kin_updated = False
        if token is None or getattr(token[0], "_ruabench_state_cache", None) is not token[1]:
            sim_view.update_articulations_kinematic()
            kin_updated = True
        poses = body.root_physx_view.get_link_transforms()
        body._ruabench_link_transforms = poses
        p_np = poses.numpy()
        body._ruabench_link_transforms_np = p_np
        if p_np.shape[0] == 1:
            r0_l = p_np[0].tolist()
            body._ruabench_link_transforms_l0 = r0_l
            rh = r0_l[hand_id]
            if left_finger_id is not None and right_finger_id is not None:
                rl = r0_l[left_finger_id]
                rr = r0_l[right_finger_id]
                link_positions = (
                    [rh[:3]],
                    [rl[:3]],
                    [rr[:3]],
                )
            else:
                link_positions = [[row[:3] for row in r0_l]]
            quats = [[rh[6], rh[3], rh[4], rh[5]]]
            jpos_l = [data.joint_pos.numpy()[0].tolist()]
        else:
            body._ruabench_link_transforms_l0 = None
            if left_finger_id is not None and right_finger_id is not None:
                ee = p_np[:, [hand_id, left_finger_id, right_finger_id]].tolist()
                link_positions = (
                    [row[0][:3] for row in ee],
                    [row[1][:3] for row in ee],
                    [row[2][:3] for row in ee],
                )
                quats = [[row[0][6], row[0][3], row[0][4], row[0][5]] for row in ee]
            else:
                hands = p_np[:, hand_id, 3:].tolist()
                link_positions = p_np[:, :, :3].tolist()
                quats = [[row[3], row[0], row[1], row[2]] for row in hands]
            jpos_l = data.joint_pos.numpy().tolist()
        result = (
            link_positions,
            quats,
            jpos_l,
        )
        return (result, kin_updated) if return_kinematics_updated else result

    def read_substep_gripper_width(self):
        """Use the same finger gap as get_state(), without the frame's cached joint positions."""
        positions = self.articulation.root_physx_view.get_dof_positions()[self.env_index].tolist()
        return sum(positions[index] for index in self.finger_ids)

    def read_substep_finger_mid_position(self):
        """Read the current world-space midpoint of the gripper links, bypassing snapshot caches."""
        body = self.articulation
        if body is None or not self.supports_gripper_width:
            return None
        sim_view = getattr(body.data, "_physics_sim_view", None)
        if sim_view is not None:
            sim_view.update_articulations_kinematic()
        poses = body.root_physx_view.get_link_transforms()
        left = poses[self.env_index, self.left_finger_id, :3]
        right = poses[self.env_index, self.right_finger_id, :3]
        return tuple(((left + right) * 0.5).tolist())

    def read_substep_hand_pose(self):
        """Read current hand world position and wxyz quaternion at substep cadence."""
        body = self.articulation
        if body is None:
            return None
        data = body.data
        if body.device == "cpu":
            sim_view = getattr(data, "_physics_sim_view", None)
            if sim_view is not None:
                sim_view.update_articulations_kinematic()
            poses = body.root_physx_view.get_link_transforms()
            row = poses[self.env_index, self.hand_id].tolist()
            return (float(row[0]), float(row[1]), float(row[2])), (
                float(row[6]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
            )
        body.update(0.0)
        pos = data.body_pos_w[self.env_index, self.hand_id].cpu().tolist()
        quat = data.body_quat_w[self.env_index, self.hand_id].cpu().tolist()
        return (float(pos[0]), float(pos[1]), float(pos[2])), (
            float(quat[0]),
            float(quat[1]),
            float(quat[2]),
            float(quat[3]),
        )

    def attach_tactile_sensor(self, sensor, *, env_index=0):
        self._tactile_sensor = sensor
        self._tactile_env_index = int(env_index)
        self._tactile_link_map = None
        self._tactile_fast_plan = None
        self.reset_tactile_peaks(preserve_latest=False)
        self.set_tactile_stopped_fingers(())

    def reset_tactile_peaks(self, *, preserve_latest=True):
        """Keep pending forces across peak windows, discard them on a new sensor or episode."""
        if preserve_latest:
            self._sync_tactile_fast_state()
        else:
            self._tactile_latest_w = {}
        self._tactile_link_peaks = {ln: 0.0 for ln in self.finger_links}
        groups = self.contact_link_groups or {}
        self._tactile_group_peaks = {groups.get(ln, ln): 0.0 for ln in self.finger_links}
        self._tactile_peak_total = 0.0
        plan = getattr(self, "_tactile_fast_plan", None)
        if plan is not None:
            plan[3].fill(0.0)
            plan[4].fill(0.0)
            plan[5].fill(0.0)
        self._tactile_fast_dirty = False
        self._tactile_fast_all_zero = False

    def set_tactile_stopped_fingers(self, digits):
        self._tactile_stopped_fingers = sorted(set(digits))

    def _resolve_tactile_link_map(self):
        if self._tactile_link_map is not None:
            return self._tactile_link_map
        sensor = self._tactile_sensor
        if sensor is None:
            return ()
        body_names = getattr(sensor, "body_names", None)
        if not body_names:
            return ()
        by_path_tail = {
            self.profile.body_paths[ln].rsplit("/", 1)[-1]: ln for ln in self.finger_links
        }
        mapping = []
        for idx, bname in enumerate(body_names):
            tail = str(bname).rsplit("/", 1)[-1]
            ln = by_path_tail.get(tail)
            if ln is not None:
                mapping.append((idx, ln))
        self._tactile_link_map = tuple(mapping)
        return self._tactile_link_map

    def _read_tactile_forces_w(self):
        sensor = self._tactile_sensor
        if sensor is None:
            return {}
        view = getattr(sensor, "contact_physx_view", None)
        if view is None:
            return {}
        mapping = self._resolve_tactile_link_map()
        if not mapping:
            return {}
        filter_count = getattr(view, "filter_count", 0) or 0
        if (
            sensor.device == "cpu"
            and sensor.cfg.history_length == 0
            and sensor.cfg.update_period == 0
        ):
            dt = sensor._sim_physics_dt
            rows = view.get_net_contact_forces(dt=dt).numpy().reshape(-1, sensor.num_bodies, 3)
            env_row = rows[self._tactile_env_index]
            if filter_count > 0:
                mat = (
                    view.get_contact_force_matrix(dt=dt)
                    .numpy()
                    .reshape(-1, sensor.num_bodies, filter_count, 3)
                )
                self_sum = mat[self._tactile_env_index].sum(axis=1)
                env_row = env_row + self._tactile_self_sign * self_sum
        else:
            env_row = sensor.data.net_forces_w[self._tactile_env_index].cpu().numpy()
            if filter_count > 0 and getattr(sensor.data, "force_matrix_w", None) is not None:
                self_sum = (
                    sensor.data.force_matrix_w[self._tactile_env_index].cpu().numpy().sum(axis=1)
                )
                env_row = env_row + self._tactile_self_sign * self_sum
        if not env_row.any():
            return dict.fromkeys((ln for _, ln in mapping), (0.0, 0.0, 0.0))
        # Convert the force rows once, avoiding three NumPy scalar reads per link.
        vectors = env_row.tolist()
        result = {}
        for idx, ln in mapping:
            fx, fy, fz = vectors[idx]
            if not (fx or fy or fz):
                result[ln] = (0.0, 0.0, 0.0)
                continue
            if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
                fx = fy = fz = 0.0
            elif fx * fx + fy * fy + fz * fz < 1e-8:
                # Zero out sub-0.0001 N float32 cancellation dust from self-collision subtraction.
                fx = fy = fz = 0.0
            result[ln] = (fx, fy, fz)
        return result

    def _get_tactile_fast_plan(self):
        plan = getattr(self, "_tactile_fast_plan", None)
        if plan is not None:
            return plan
        mapping = self._resolve_tactile_link_map()
        if not mapping:
            return None
        groups = self.contact_link_groups or {}
        group_names = list(dict.fromkeys(groups.get(ln, ln) for ln in self.finger_links))
        for _, ln in mapping:
            g = groups.get(ln, ln)
            if g not in group_names:
                group_names.append(g)
        group_to_id = {g: i for i, g in enumerate(group_names)}
        link_names = tuple(ln for _, ln in mapping)
        if len(set(link_names)) != len(link_names):
            # The Python dictionary keeps the last sensor row for each link.
            return None
        link_indices = np.asarray([idx for idx, _ in mapping], dtype=np.int32)
        group_indices = np.asarray(
            [group_to_id[groups.get(ln, ln)] for ln in link_names], dtype=np.int32
        )
        link_peaks = np.asarray(
            [float(self._tactile_link_peaks.get(ln, 0.0)) for ln in link_names], dtype=np.float64
        )
        group_peaks = np.asarray(
            [float(self._tactile_group_peaks.get(g, 0.0)) for g in group_names], dtype=np.float64
        )
        out_forces = np.zeros((len(link_names), 3), dtype=np.float64)
        zero_dict = {ln: (0.0, 0.0, 0.0) for ln in link_names}
        plan = (
            link_names,
            tuple(group_names),
            link_indices,
            link_peaks,
            group_peaks,
            out_forces,
            group_indices,
            zero_dict,
        )
        self._tactile_fast_plan = plan
        return plan

    def _sync_tactile_fast_state(self):
        if not getattr(self, "_tactile_fast_dirty", False):
            return
        plan = getattr(self, "_tactile_fast_plan", None)
        self._tactile_fast_dirty = False
        if plan is None:
            return
        link_names, group_names, _, link_peaks, group_peaks, out_forces, _, zero_dict = plan
        if getattr(self, "_tactile_fast_all_zero", False):
            self._tactile_latest_w = zero_dict
        else:
            rows = out_forces.tolist()
            self._tactile_latest_w = {
                ln: (row[0], row[1], row[2]) for ln, row in zip(link_names, rows, strict=True)
            }
        lp = link_peaks.tolist()
        for ln, val in zip(link_names, lp, strict=True):
            self._tactile_link_peaks[ln] = val
        gp = group_peaks.tolist()
        for g, val in zip(group_names, gp, strict=True):
            self._tactile_group_peaks[g] = val

    def external_group_forces_n(self, *, refresh=True):
        if self._tactile_sensor is None:
            return {}
        if not refresh:
            self._sync_tactile_fast_state()
        forces_w = (
            self._read_tactile_forces_w()
            if (refresh or not self._tactile_latest_w)
            else self._tactile_latest_w
        )
        groups = self.contact_link_groups or {}
        group_n = {groups.get(ln, ln): 0.0 for ln in self.finger_links}
        for ln, vec in forces_w.items():
            mag = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
            if not math.isfinite(mag):
                mag = 0.0
            g = groups.get(ln, ln)
            group_n[g] = group_n.get(g, 0.0) + mag
        return group_n

    def record_tactile_substep(self, dt):
        """Refresh shared joint measurements and tactile readings between snapshots."""
        sensor = self._tactile_sensor
        # RobotManager.update advances a shared articulation on its first row only.
        self.update(dt)
        if self._tactile_env_index == 0 and (
            sensor.device != "cpu" or sensor.cfg.history_length or sensor.cfg.update_period
        ):
            sensor.update(dt)
        self.record_tactile_step()

    def record_tactile_step(self):
        sensor = self._tactile_sensor
        if sensor is None:
            return
        cfg = getattr(sensor, "cfg", None)
        if (
            _FAST_FLAGS.fast_tactile_cpp()
            and _FAST_CONTACTS is not None
            and hasattr(_FAST_CONTACTS, "tactile_step_reduce")
            and "_read_tactile_forces_w" not in self.__dict__
            and getattr(sensor, "device", None) == "cpu"
            and getattr(cfg, "history_length", None) == 0
            and getattr(cfg, "update_period", None) == 0
        ):
            view = getattr(sensor, "contact_physx_view", None)
            plan = self._get_tactile_fast_plan() if view is not None else None
            if view is not None and plan is not None:
                dt = sensor._sim_physics_dt
                env_idx = self._tactile_env_index
                net_np = (
                    view.get_net_contact_forces(dt=dt)
                    .numpy()
                    .reshape(-1, sensor.num_bodies, 3)[env_idx]
                )
                filter_count = getattr(view, "filter_count", 0) or 0
                mat_np = None
                if filter_count > 0:
                    mat_np = (
                        view.get_contact_force_matrix(dt=dt)
                        .numpy()
                        .reshape(-1, sensor.num_bodies, filter_count, 3)[env_idx]
                    )
                if (
                    net_np.dtype == np.float32
                    and net_np.flags.c_contiguous
                    and (
                        mat_np is None or (mat_np.dtype == np.float32 and mat_np.flags.c_contiguous)
                    )
                ):
                    _, _, link_indices, link_peaks, group_peaks, out_forces, group_indices, _ = plan
                    any_nz, new_peak_total = _FAST_CONTACTS.tactile_step_reduce(
                        net_np,
                        mat_np,
                        float(self._tactile_self_sign),
                        link_indices,
                        group_indices,
                        link_peaks,
                        group_peaks,
                        out_forces,
                        float(self._tactile_peak_total),
                    )
                    self._tactile_peak_total = new_peak_total
                    self._tactile_fast_all_zero = not any_nz
                    if not any_nz:
                        # A zero snapshot can bypass synchronization before a peak reset.
                        self._tactile_latest_w = plan[7]
                    self._tactile_fast_dirty = True
                    return
        # A fallback can occur between samples in the same window. Transfer the
        # peaks before Python updates them and rebuild from those values on re-entry.
        if getattr(self, "_tactile_fast_plan", None) is not None:
            self._sync_tactile_fast_state()
            self._tactile_fast_plan = None
        forces_w = self._read_tactile_forces_w()
        self._tactile_latest_w = forces_w
        if not forces_w or not any(x or y or z for x, y, z in forces_w.values()):
            return
        groups = self.contact_link_groups or {}
        group_n = {groups.get(ln, ln): 0.0 for ln in self.finger_links}
        total_n = 0.0
        for ln, vec in forces_w.items():
            if not (vec[0] or vec[1] or vec[2]):
                continue
            mag = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
            if not math.isfinite(mag):
                mag = 0.0
            total_n += mag
            if mag > self._tactile_link_peaks.get(ln, 0.0):
                self._tactile_link_peaks[ln] = mag
            g = groups.get(ln, ln)
            group_n[g] = group_n.get(g, 0.0) + mag
        if total_n > self._tactile_peak_total:
            self._tactile_peak_total = total_n
        for g, val in group_n.items():
            if val > self._tactile_group_peaks.get(g, 0.0):
                self._tactile_group_peaks[g] = val

    def tactile_state(self, *, frame_quat_wxyz=None, frame_name="palm", _fast_snap=None):
        fast_snap = _FAST_FLAGS.fast_snapshot_200hz() if _fast_snap is None else _fast_snap
        groups = self.contact_link_groups or {}
        if fast_snap:
            cached_go = getattr(self, "_tactile_group_order_cache", None)
            if (
                cached_go is not None
                and cached_go[0] == self.finger_links
                and cached_go[1] is self.contact_link_groups
            ):
                group_order = cached_go[2]
            else:
                group_order = tuple(dict.fromkeys(groups.get(ln, ln) for ln in self.finger_links))
                self._tactile_group_order_cache = (
                    self.finger_links,
                    self.contact_link_groups,
                    group_order,
                )
            if (
                getattr(self, "_tactile_fast_dirty", False)
                and getattr(self, "_tactile_fast_all_zero", False)
                and not self._tactile_peak_total
            ):
                result = {
                    "frame": frame_name,
                    "contact_threshold_n": TACTILE_CONTACT_THRESHOLD_N,
                    "in_contact": False,
                    "total_force_n": 0.0,
                    "peak_total_force_n": 0.0,
                    "active_fingers": [],
                    "peak_active_fingers": [],
                    "by_finger": {
                        g: {
                            "in_contact": False,
                            "force_n": 0.0,
                            "peak_force_n": 0.0,
                            "force_local_n": [0.0, 0.0, 0.0],
                        }
                        for g in group_order
                    },
                    "by_link_n": {},
                    "peak_by_link_n": {},
                }
                if self._tactile_stopped_fingers:
                    result["stopped_fingers"] = list(self._tactile_stopped_fingers)
                return result
        else:
            group_order = list(dict.fromkeys(groups.get(ln, ln) for ln in self.finger_links))
        self._sync_tactile_fast_state()
        forces_w = self._tactile_latest_w or self._read_tactile_forces_w()
        if not self._tactile_peak_total and not any(x or y or z for x, y, z in forces_w.values()):
            return {
                "frame": frame_name,
                "contact_threshold_n": TACTILE_CONTACT_THRESHOLD_N,
                "in_contact": False,
                "total_force_n": 0.0,
                "peak_total_force_n": 0.0,
                "active_fingers": [],
                "peak_active_fingers": [],
                "by_finger": {
                    g: {
                        "in_contact": False,
                        "force_n": 0.0,
                        "peak_force_n": 0.0,
                        "force_local_n": [0.0, 0.0, 0.0],
                    }
                    for g in group_order
                },
                "by_link_n": {},
                "peak_by_link_n": {},
                **(
                    {"stopped_fingers": list(self._tactile_stopped_fingers)}
                    if self._tactile_stopped_fingers
                    else {}
                ),
            }
        group_n = {g: 0.0 for g in group_order}
        group_vec_w = {g: [0.0, 0.0, 0.0] for g in group_order}
        link_n = {}
        total_n = 0.0
        for ln in self.finger_links:
            vec = forces_w.get(ln, (0.0, 0.0, 0.0))
            if not (vec[0] or vec[1] or vec[2]):
                continue
            mag = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
            if not math.isfinite(mag):
                mag = 0.0
                vec = (0.0, 0.0, 0.0)
            link_n[ln] = mag
            total_n += mag
            g = groups.get(ln, ln)
            group_n[g] += mag
            group_vec_w[g][0] += vec[0]
            group_vec_w[g][1] += vec[1]
            group_vec_w[g][2] += vec[2]
        thresh = TACTILE_CONTACT_THRESHOLD_N
        by_finger = {}
        for g in group_order:
            vec_local = (
                rotate_vec_by_quat_inv(group_vec_w[g], frame_quat_wxyz)
                if frame_quat_wxyz is not None and group_n[g] > 0.0
                else group_vec_w[g]
            )
            cur = group_n[g]
            peak = max(cur, self._tactile_group_peaks.get(g, 0.0))
            by_finger[g] = {
                "in_contact": bool(cur >= thresh),
                "force_n": round(cur, 3),
                "peak_force_n": round(peak, 3),
                "force_local_n": [round(c, 3) for c in vec_local],
            }
        peak_total = max(total_n, self._tactile_peak_total)
        peak_by_link = {}
        for ln in self.finger_links:
            peak = self._tactile_link_peaks.get(ln, 0.0)
            current = link_n.get(ln, 0.0)
            if current >= thresh or peak >= thresh:
                peak_by_link[ln] = round(max(current, peak), 3)
        return {
            "frame": frame_name,
            "contact_threshold_n": thresh,
            "in_contact": bool(total_n >= thresh),
            "total_force_n": round(total_n, 3),
            "peak_total_force_n": round(peak_total, 3),
            "active_fingers": [g for g in group_order if group_n[g] >= thresh],
            "peak_active_fingers": [
                g
                for g in group_order
                if max(group_n[g], self._tactile_group_peaks.get(g, 0.0)) >= thresh
            ],
            "by_finger": by_finger,
            "by_link_n": {ln: round(v, 3) for ln, v in link_n.items() if v >= thresh},
            "peak_by_link_n": peak_by_link,
            **(
                {"stopped_fingers": list(self._tactile_stopped_fingers)}
                if self._tactile_stopped_fingers
                else {}
            ),
        }

    def get_state(self):
        if self.articulation is None:
            return {}
        if not self.supports_gripper_width:
            return self._dexterous_state()
        data = self.articulation.data
        cache = getattr(self.articulation, "_ruabench_state_cache", None)
        if cache is None:
            kin_updated = False
            if self.articulation.device == "cpu":
                cache, kin_updated = self._shared_robot_rows(
                    self.articulation,
                    self.hand_id,
                    self.left_finger_id,
                    self.right_finger_id,
                    return_kinematics_updated=True,
                )
                at_np = data.applied_torque.numpy()
                if at_np.shape[0] == 1:
                    at_r0 = at_np[0]
                    efforts = [[float(at_r0[fi]) for fi in self.finger_ids]]
                else:
                    efforts = at_np[:, list(self.finger_ids)].tolist()
            else:
                cache = (
                    (
                        data.body_pos_w[:, self.hand_id].cpu().tolist(),
                        data.body_pos_w[:, self.left_finger_id].cpu().tolist(),
                        data.body_pos_w[:, self.right_finger_id].cpu().tolist(),
                    ),
                    data.body_quat_w[:, self.hand_id].cpu().tolist(),
                    data.joint_pos.cpu().tolist(),
                )
                efforts = data.applied_torque[:, list(self.finger_ids)].cpu().tolist()
            cache = (*cache, efforts)
            self.articulation._ruabench_state_cache = cache
            if kin_updated:
                data._physics_sim_view._ruabench_kinematics_token = (self.articulation, cache)
        env = self.env_index
        hand, left, right = cache[0][0][env], cache[0][1][env], cache[0][2][env]
        joints = cache[2][env]
        jn_l = self.__dict__.get("_jnames_list")
        if jn_l is None:
            jn_l = self._jnames_list = list(self.joint_names)
        fids = self.finger_ids
        fgap = (
            joints[fids[0]] + joints[fids[1]]
            if len(fids) == 2
            else sum(joints[index] for index in fids)
        )
        return {
            "robot_id": self.robot_id,
            "joint_names": jn_l.copy(),
            "tool_frame": self.ee_link,
            "finger_links": self.finger_links,
            "gripper_max_width_m": self.gripper_max_width_m,
            "gripper_mode": self.gripper_mode,
            "gripper_step_m": self.gripper_step_m,
            "hand_position": (hand[0], hand[1], hand[2]),
            "hand_quaternion": list(cache[1][env]),
            "finger_mid_position": (
                (left[0] + right[0]) * 0.5,
                (left[1] + right[1]) * 0.5,
                (left[2] + right[2]) * 0.5,
            ),
            "left_finger_position": list(left),
            "right_finger_position": list(right),
            "joint_pos": list(joints),
            "finger_gap": fgap,
            "gripper_closing_effort_n": self.gripper_closing_effort_n,
            "finger_applied_effort_n": list(cache[3][env]),
            **(
                {
                    "tactile": self.tactile_state(
                        frame_quat_wxyz=list(cache[1][env]), frame_name="hand"
                    )
                }
                if self._tactile_sensor is not None
                else {}
            ),
        }

    def _dexterous_state(self):
        data = self.articulation.data
        palm_id = getattr(self, "_dex_palm_id", False)
        if palm_id is False:
            palm_frame = self.model.get("palm_frame") if self.model else None
            palm_id = self.articulation.body_names.index(palm_frame) if palm_frame else None
            self._dex_palm_id = palm_id
        cache = getattr(self.articulation, "_ruabench_state_cache", None)
        link_rows = None
        if cache is None:
            kin_updated = False
            h_slice = getattr(self, "_hand_slice", None)
            if h_slice is None:
                h_slice = list(self.hand_ids)
            if self.articulation.device == "cpu":
                sim_view = data._physics_sim_view
                token = getattr(sim_view, "_ruabench_kinematics_token", None)
                if (
                    token is None
                    or getattr(token[0], "_ruabench_state_cache", None) is not token[1]
                ):
                    sim_view.update_articulations_kinematic()
                    kin_updated = True
                poses = self.articulation.root_physx_view.get_link_transforms()
                self.articulation._ruabench_link_transforms = poses
                p_np = poses.numpy()
                link_rows = p_np[self.env_index]
                # Basic indexing keeps the hand and palm reads as views even for a single slot.
                hand_rows = p_np[:, self.hand_id].tolist()
                hand_pos = [row[:3] for row in hand_rows]
                hand_quat = [[row[6], row[3], row[4], row[5]] for row in hand_rows]
                if palm_id is not None:
                    palm_rows = p_np[:, palm_id].tolist()
                    palm_pos = [row[:3] for row in palm_rows]
                    palm_quat = [[row[6], row[3], row[4], row[5]] for row in palm_rows]
                else:
                    palm_pos = None
                    palm_quat = None
                joints_all = data.joint_pos.tolist()
                efforts = data.applied_torque
                if efforts.shape[0] == 1:
                    # Collect one owned CPU row before gathering non-contiguous hand joints.
                    row = efforts.tolist()[0]
                    hand_efforts = [
                        row[h_slice] if isinstance(h_slice, slice) else [row[i] for i in h_slice]
                    ]
                else:
                    hand_efforts = efforts.numpy()[:, h_slice].tolist()
                cache = (
                    (hand_pos, palm_pos, palm_quat),
                    hand_quat,
                    joints_all,
                    hand_efforts,
                    True,
                )
            else:
                hand_pos = data.body_pos_w[:, self.hand_id].cpu().tolist()
                hand_quat = data.body_quat_w[:, self.hand_id].cpu().tolist()
                if palm_id is not None:
                    palm_pos = data.body_pos_w[:, palm_id].cpu().tolist()
                    palm_quat = data.body_quat_w[:, palm_id].cpu().tolist()
                else:
                    palm_pos = None
                    palm_quat = None
                joints_all = data.joint_pos.cpu().tolist()
                hand_efforts = data.applied_torque[:, h_slice].cpu().tolist()
                cache = (
                    (hand_pos, palm_pos, palm_quat),
                    hand_quat,
                    joints_all,
                    hand_efforts,
                    True,
                )
            self.articulation._ruabench_state_cache = cache
            if kin_updated:
                data._physics_sim_view._ruabench_kinematics_token = (self.articulation, cache)
        env = self.env_index
        joints = cache[2][env]
        h_slice = getattr(self, "_contiguous_hand_slice", None)
        hand_joint_pos = (
            joints[h_slice] if h_slice is not None else [joints[i] for i in self.hand_ids]
        )
        if len(cache) >= 5 and cache[4] is True:
            hand_pos_env = cache[0][0][env]
            palm_pos_all, palm_quat_all = cache[0][1], cache[0][2]
            hand_effort_env = list(cache[3][env])
        else:
            hand_pos_env = cache[0][env][self.hand_id]
            palm_pos_all = palm_quat_all = None
            hand_effort_env = [cache[3][env][i] for i in self.hand_ids]
        fast_snap = _FAST_FLAGS.fast_snapshot_200hz()
        if fast_snap:
            jn_cache = getattr(self, "_dex_joint_names_cache", None)
            if jn_cache is None or jn_cache[0] is not self.articulation:
                jn_cache = (
                    self.articulation,
                    list(self.articulation.joint_names),
                    list(self.joint_names),
                    list(self.hand_joint_names),
                )
                self._dex_joint_names_cache = jn_cache
            art_jn, arm_jn, hand_jn = jn_cache[1].copy(), jn_cache[2].copy(), jn_cache[3].copy()
        else:
            art_jn = list(self.articulation.joint_names)
            arm_jn = list(self.joint_names)
            hand_jn = list(self.hand_joint_names)
        state = {
            "robot_id": self.robot_id,
            "profile": self.profile.name,
            "tool_frame": self.ee_link,
            "joint_names": art_jn,
            "arm_joint_names": arm_jn,
            "hand_joint_names": hand_jn,
            "hand_joint_units": self.profile.hand_joint_units,
            "hand_joint_pos": hand_joint_pos,
            "hand_applied_effort": hand_effort_env,
            "contact_link_names": self.finger_links,
            "contact_link_groups": self.contact_link_groups,
            "finger_links": self.finger_links,
            "hand_position": tuple(hand_pos_env),
            "hand_quaternion": list(cache[1][env]),
            "joint_pos": list(joints),
        }
        if palm_id is not None:
            if palm_pos_all is not None:
                state["palm_position"] = list(palm_pos_all[env])
                state["palm_quaternion"] = list(palm_quat_all[env])
            else:
                pose = self.frame_pose(self.model["palm_frame"])
                state["palm_position"] = pose[:3]
                state["palm_quaternion"] = pose[3:]
        # Opening the hand is only one part of the task's release check.
        state["release_ready"] = all(
            abs(q - reference) <= 0.15
            for q, reference in zip(hand_joint_pos, self.profile.open_hand_positions)
        )
        if self._tactile_sensor is not None:
            quat = state.get("palm_quaternion") or state["hand_quaternion"]
            fname = (
                "palm"
                if ("palm_quaternion" in state or str(self.ee_link).endswith("_C_MC"))
                else "hand"
            )
            tac = self.tactile_state(frame_quat_wxyz=quat, frame_name=fname, _fast_snap=fast_snap)
            geom = self._dexterous_hand_geometry(
                hand_pos_env,
                hand_quat_wxyz=quat,
                quat_frame=fname,
                poses=link_rows,
                _fast_snap=fast_snap,
            )
            if geom is not None:
                tac["hand_geometry"] = geom
            state["tactile"] = tac
        return state

    # Distal rubber pad collision-sphere centers & radii in each Sharpa elastomer link frame
    # for single-arm FR3 + Sharpa (*_C_MC).
    _FR3_SHARPA_ELASTOMER_PAD = {
        "thumb": ((-0.000976, -0.026193, 0.001750), 0.007672),
        "index": ((-0.001674, -0.018084, -0.003388), 0.011122),
        "middle": ((0.000530, -0.018267, -0.004283), 0.011388),
        "ring": ((-0.000443, -0.016632, -0.003794), 0.012131),
        "pinky": ((-0.000581, -0.022997, -0.001251), 0.006447),
    }

    def _dexterous_hand_geometry(
        self,
        hand_position,
        *,
        hand_quat_wxyz=None,
        quat_frame="palm",
        poses=None,
        _fast_snap=None,
    ):
        """Estimate world-frame contact points on the Sharpa finger pads from link poses."""
        from ruabench.env.scene.objects import rotation_matrix

        use_elastomer_pad = str(self.ee_link).endswith("_C_MC")
        tip_specs = getattr(self, "_dex_tip_specs", False)
        if tip_specs is False:
            body_names = tuple(map(str, self.articulation.body_names))

            def _find_spec(digit):
                length, depth = (0.0220, 0.0068) if digit == "thumb" else (0.0195, 0.0060)
                # The fingertip pad and distal link use different local axes.
                for suffix, offset in (
                    ("elastomer", (0.0, -length, -depth)),
                    ("DP", (length, depth, 0.0)),
                    ("tip", (0.0, 0.0, 0.0)),
                ):
                    tail = f"_{digit}_{suffix}"
                    name = next((name for name in body_names if name.endswith(tail)), None)
                    if name is not None:
                        if (
                            use_elastomer_pad
                            and suffix == "elastomer"
                            and digit in self._FR3_SHARPA_ELASTOMER_PAD
                        ):
                            pad_offset, pad_radius = self._FR3_SHARPA_ELASTOMER_PAD[digit]
                            return name, body_names.index(name), pad_offset, pad_radius
                        return name, body_names.index(name), offset, 0.0
                return None

            tip_specs = {
                digit: spec
                for digit in ("thumb", "index", "middle", "ring", "pinky")
                if (spec := _find_spec(digit)) is not None
            }
            if "thumb" not in tip_specs or "index" not in tip_specs:
                tip_specs = None
            self._dex_tip_specs = tip_specs
        if tip_specs is None:
            return None

        # The CPU snapshot already fetched every link in PhysX xyzw order.
        # Read the current row once instead of looking up names in the SDK per finger.
        if poses is None and getattr(self.articulation, "_ruabench_state_cache", None) is not None:
            transforms = getattr(self.articulation, "_ruabench_link_transforms", None)
            if transforms is not None:
                poses = transforms.numpy()[self.env_index]
        fast_snap = _FAST_FLAGS.fast_snapshot_200hz() if _fast_snap is None else _fast_snap
        if (
            fast_snap
            and _FAST_KINEMATICS is not None
            and hasattr(_FAST_KINEMATICS, "dexterous_hand_geometry")
            and poses is not None
            and getattr(poses, "dtype", None) == np.float32
            and poses.ndim == 2
            and poses.shape[1] == 7
            and poses.flags.c_contiguous
        ):
            cpp_plan = getattr(self, "_dex_tip_cpp_plan", None)
            if cpp_plan is None or cpp_plan[0] is not tip_specs:
                digits = tuple(tip_specs.keys())
                tip_keys = tuple(f"{d}_tip_m" for d in digits)
                indices = tuple(tip_specs[d][1] for d in digits)
                offsets_arr = np.asarray([tip_specs[d][2] for d in digits], dtype=np.float64)
                radii_arr = np.asarray([float(tip_specs[d][3]) for d in digits], dtype=np.float64)
                thumb_i = digits.index("thumb")
                index_i = digits.index("index")
                has_middle = "middle" in tip_specs
                middle_i = digits.index("middle") if has_middle else index_i
                cpp_plan = (
                    tip_specs,
                    digits,
                    tip_keys,
                    indices,
                    offsets_arr,
                    radii_arr,
                    thumb_i,
                    index_i,
                    middle_i,
                    1 if has_middle else 0,
                )
                self._dex_tip_cpp_plan = cpp_plan
            (
                _,
                digits,
                tip_keys,
                indices,
                offsets_arr,
                radii_arr,
                thumb_i,
                index_i,
                middle_i,
                has_middle,
            ) = cpp_plan
            use_link6 = 1 if (quat_frame != "palm" and self.ee_link == "link6") else 0
            return _FAST_KINEMATICS.dexterous_hand_geometry(
                poses,
                digits,
                tip_keys,
                indices,
                offsets_arr,
                radii_arr,
                thumb_i,
                index_i,
                middle_i,
                has_middle,
                hand_position,
                hand_quat_wxyz,
                use_link6,
                round,
            )

        tips = {}
        lowest_name = None
        lowest_surf_z = math.inf
        for digit, (name, idx, offset, radius) in tip_specs.items():
            if poses is None:
                px, py, pz, *quat = map(float, self.frame_pose(name))
            else:
                px, py, pz, x, y, z, w = poses[idx].tolist()
                quat = (w, x, y, z)
            position = [px, py, pz]
            if any(offset) and 1e-9 < math.hypot(*quat) < math.inf:
                ox, oy, oz = offset
                for i, (a, b, c) in enumerate(rotation_matrix(quat)):
                    position[i] += a * ox + b * oy + c * oz
            tips[digit] = position
            surface_z = position[2] - radius
            if lowest_name is None or surface_z < lowest_surf_z:
                lowest_name, lowest_pos, lowest_surf_z = digit, position, surface_z

        thumb, index = tips["thumb"], tips["index"]
        r_thumb, r_index = tip_specs["thumb"][3], tip_specs["index"][3]
        middle = tips.setdefault("middle", index)
        r_middle = tip_specs.get("middle", tip_specs["index"])[3]
        opposed_tip = [0.5 * (a + b) for a, b in zip(index, middle, strict=True)]
        r_opposed = 0.5 * (r_index + r_middle)
        pinch_center = [0.5 * (a + b) for a, b in zip(thumb, opposed_tip, strict=True)]
        pinch_offset = [a - float(b) for a, b in zip(pinch_center, hand_position, strict=True)]
        jaw_vec = [a - b for a, b in zip(opposed_tip, thumb, strict=True)]
        center_dist = math.hypot(*jaw_vec)
        jaw_dir = [v / center_dist for v in jaw_vec] if center_dist > 1e-6 else [0.0, 0.0, 0.0]
        aperture = max(0.0, center_dist - (r_thumb + r_opposed))

        axes = {}
        if hand_quat_wxyz is not None and len(hand_quat_wxyz) == 4:
            quat = tuple(map(float, hand_quat_wxyz))
            if 1e-9 < math.hypot(*quat) < math.inf:
                x_axis, y_axis, z_axis = zip(*rotation_matrix(quat), strict=True)
                if quat_frame != "palm" and self.ee_link == "link6":
                    palm_dir = [-v for v in z_axis]
                    finger_dir = x_axis
                else:
                    palm_dir = x_axis
                    finger_dir = z_axis
                thumb_from_index = [a - b for a, b in zip(thumb, index, strict=True)]
                if sum(a * b for a, b in zip(y_axis, thumb_from_index, strict=True)) < 0.0:
                    y_axis = [-v for v in y_axis]
                axes = {
                    "palm_normal_world": [round(v, 4) for v in palm_dir],
                    "finger_dir_world": [round(v, 4) for v in finger_dir],
                    "thumb_dir_world": [round(v, 4) for v in y_axis],
                }
        return {
            "frame": "world",
            "pinch_center_m": [round(v, 4) for v in pinch_center],
            "pinch_offset_from_tool_m": [round(v, 4) for v in pinch_offset],
            **{f"{digit}_tip_m": [round(v, 4) for v in tip] for digit, tip in tips.items()},
            "lowest_tip_name": lowest_name,
            "lowest_tip_m": [round(v, 4) for v in lowest_pos],
            "lowest_surface_z_m": round(lowest_surf_z, 4),
            "pinch_aperture_m": round(aperture, 4),
            "jaw_dir_world": [round(v, 4) for v in jaw_dir],
            **axes,
        }
