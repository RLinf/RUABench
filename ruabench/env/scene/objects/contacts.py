"""Batched contact polling and object contact readers."""

from math import hypot

import numpy as np

from ruabench.core import fast_flags
from ruabench.core.state import set_arm_contact_evidence
from ruabench.env.scene.objects import cpu_contacts
from ruabench.env.scene.objects.sharpa_contacts import (
    read_sharpa_arm_contacts,
    read_sharpa_contacts,
)
from ruabench.env.scene.physics.contacts import (
    PANDA_CONTACT_LINKS,
    hand_contact_count,
    is_contact_grasped,
    measure_dexterous_hand_contacts_np,
    measure_hand_contacts,
    zero_dexterous_hand_contacts,
)

ZERO_VEC3 = (0.0, 0.0, 0.0)


def uses_gripper_contacts(robot):
    """ARX5 and Panda expose different link names for the same two finger groups."""
    if not robot:
        return True
    links = tuple(robot.get("contact_link_names", PANDA_CONTACT_LINKS))
    if links == PANDA_CONTACT_LINKS:
        return True
    groups = robot.get("contact_link_groups") or {}
    return len(links) == 2 and groups.get(links[0]) == "left" and groups.get(links[1]) == "right"


def gripper_contacts(layout, norms, net, extra, state):
    """Use the strongest bilateral pair for the legacy hand and keep all named pairs."""
    count, pairs, preferred = layout
    fingers = tuple(map(float, norms[:count])) if norms is not None else (0.0,) * count
    left, right = max(zip(fingers[::2], fingers[1::2]), key=min)
    measured = {}
    for arm, li, ri in pairs:
        measured[arm] = {"left_finger_n": fingers[li], "right_finger_n": fingers[ri]}
        if arm == preferred:
            left, right = fingers[li], fingers[ri]
    if state is not None and measured:
        set_arm_contact_evidence(state, measured)
        owners = state["grasped_by_arms"]
        state["grasped_by"] = preferred if preferred in owners else next(iter(owners), None)
    hand = {"left_finger_n": left, "right_finger_n": right, "net_contact_n": net}
    if extra:
        tail = norms[-extra:] if norms is not None else ()
        hand["robot_n"] = sum(fingers) + (
            float(tail.sum()) if isinstance(tail, np.ndarray) else sum(tail)
        )
    return hand


def grasped(contact, distance, finger_gap):
    """Prefer measured bilateral contact over the legacy narrow-object heuristic.

    This indicates finger engagement, not a certified stable grasp. Lift and
    transport still require physical verification from motion observations.
    """
    if contact is not None:
        return is_contact_grasped(contact)
    return distance < 0.055 and finger_gap < 0.055


def instant_contact_sensor(sensor):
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


def shared_contact_rows(sensor):
    """Read instantaneous CPU contact forces; retain SDK updates for stateful sensors."""
    if instant_contact_sensor(sensor):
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


class BatchContactReader:
    """Contact views, sensor clocks, and peak tracking for a rigid-state batch."""

    def _init_contacts(self, sensors):
        groups = {}
        # The SDK clocks are per environment even for multi-link hands.
        # Only single-body force views have the shape used for rigid contacts.
        self.sensors = tuple(sensor for sensor in sensors if instant_contact_sensor(sensor))
        for sensor in self.sensors:
            if sensor.num_bodies == 1:
                key = (sensor.contact_physx_view.filter_count, sensor._sim_physics_dt)
                groups.setdefault(key, []).append(sensor)
        batched_ids = {id(sensor) for sensor in self.sensors}
        self._unbatched_sensors = tuple(
            sensor
            for sensor in sensors
            if id(sensor) not in batched_ids
            and getattr(sensor, "contact_physx_view", None) is not None
            and getattr(sensor, "num_bodies", 1) == 1
        )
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
        self._window_peak_contacts = {}
        self._window_peak_aggregates = {}
        self._view_plans = {}
        self._live_views = []
        self._cpu_contact_windows = {}
        self._all_contact_entries = None
        self._live_for_refresh = False

    def _contact_entries(self):
        unbatched = getattr(self, "_unbatched_sensors", ())
        key = (len(self.contacts), unbatched)
        if getattr(self, "_entries_key", None) == key:
            return self._all_contact_entries
        self._cpu_contact_windows = {}
        entries = []
        live_views = []
        for view, contact_dt, members in self.contacts:
            live = [False] + [None] * 7
            live_views.append(live)
            for sensor, indices in members:
                sensor._ruabench_live_view = (live, indices)
            entries.append((view, contact_dt, members, live))
        for sensor in unbatched:
            n_envs = int(getattr(sensor, "num_instances", 1))
            indices = tuple(range(n_envs))
            live = [False] + [None] * 7
            live_views.append(live)
            sensor._ruabench_live_view = (live, indices)
            entries.append(
                (sensor.contact_physx_view, sensor._sim_physics_dt, ((sensor, indices),), live)
            )
        self._live_views = live_views
        self._all_contact_entries = entries
        self._entries_key = key
        return entries

    def invalidate_substep_cache(self):
        """Mark per-substep live contact view and rotation caches invalid before stepping."""
        self._live_for_refresh = False
        for live in getattr(self, "_live_views", ()):
            # refresh() still consumes this final sample after invalidating event reads.
            live[0] = False
        for body in getattr(self, "bodies", ()):
            sub_objs = getattr(body, "_ruabench_substep_rot_objs", None)
            if sub_objs:
                for obj in sub_objs:
                    obj._substep_rot = None
                sub_objs.clear()

    def update(self, dt, force_recompute=False):
        from isaaclab.sensors.sensor_base import SensorBase

        self._is_visualizing = any(sensor._is_visualizing for sensor in self.sensors)
        if not force_recompute and not self._is_visualizing and dt >= 0:
            # Every member has zero update period and no contact history.
            self._timestamp.add_(dt)
            self._is_outdated.fill_(True)
            return
        SensorBase.update(self, dt, force_recompute=force_recompute)

    def _update_outdated_buffers(self):
        for sensor in self.sensors:
            sensor._update_outdated_buffers()

    def reset(self, env_ids=None):
        self.invalidate_substep_cache()
        self._prev_contact_rows = None
        self._cpu_contact_windows = {}
        if getattr(self, "_window_peak_contacts", None) is not None:
            self._window_peak_contacts.clear()
        if getattr(self, "_window_peak_aggregates", None) is not None:
            self._window_peak_aggregates.clear()
        if getattr(self, "_view_plans", None) is not None:
            self._view_plans.clear()
        for live in getattr(self, "_live_views", ()):
            live[0] = False
            live[1] = None
            live[2] = None
            live[3] = None
            live[4:8] = (None,) * 4
        for sensor in self.sensors:
            sensor.reset(env_ids)
            sensor._ruabench_peak_contact_norms = None
        for sensor in getattr(self, "_unbatched_sensors", ()):
            sensor._ruabench_peak_contact_norms = None

    def clear_substep_contacts(self):
        """Reset per-window substep contact peak accumulators."""
        if getattr(self, "_window_peak_contacts", None) is not None:
            self._window_peak_contacts.clear()
        if getattr(self, "_window_peak_aggregates", None) is not None:
            self._window_peak_aggregates.clear()
        self.invalidate_substep_cache()

    def _get_view_plan(self, torch, vid, members, n_rows, f_cnt, device, dtype):
        plans = getattr(self, "_view_plans", None)
        if plans is None:
            plans = self._view_plans = {}
        key = (n_rows, f_cnt, device, dtype)
        plan = plans.get(vid)
        if plan is not None and plan[0] == key:
            return plan
        hand_counts = set()
        robot_counts = set()
        multi_entries = []
        row_hand = [min(2, f_cnt)] * n_rows
        row_robot = [0] * n_rows
        for sensor, indices in members:
            meta = getattr(sensor, "_ruabench_contact_meta", None)
            if meta is None:
                hc, rc, mg = min(2, f_cnt), 0, ()
            else:
                hc, rc, mg = min(meta[0], f_cnt), meta[1], meta[2]
            hand_counts.add(hc)
            robot_counts.add(rc)
            for idx in indices:
                row_hand[idx] = hc
                row_robot[idx] = rc
            if mg:
                is_single = len(indices) == 1
                row_key = indices[0] if is_single else list(indices)
                for sname, s_idx in mg:
                    multi_entries.append((sensor, is_single, row_key, sname, list(s_idx)))
        has_extra_robot = any(rc > 0 for rc in robot_counts)
        if len(hand_counts) == 1:
            uniform_hand = next(iter(hand_counts))
            hand_mask = None
        else:
            uniform_hand = None
            mask_kwargs = {}
            if device is not None:
                mask_kwargs["device"] = device
            if dtype is not None:
                mask_kwargs["dtype"] = dtype
            hand_mask = torch.zeros((n_rows, f_cnt), **mask_kwargs)
            for r, hc in enumerate(row_hand):
                if hc > 0:
                    hand_mask[r, :hc] = 1.0
        if not has_extra_robot:
            uniform_robot = None
            robot_mask = None
        elif uniform_hand is not None and len(robot_counts) == 1:
            uniform_robot = next(iter(robot_counts))
            robot_mask = None
        else:
            uniform_robot = None
            mask_kwargs = {}
            if device is not None:
                mask_kwargs["device"] = device
            if dtype is not None:
                mask_kwargs["dtype"] = dtype
            robot_mask = torch.zeros((n_rows, f_cnt), **mask_kwargs)
            for r, (hc, rc) in enumerate(zip(row_hand, row_robot)):
                if hc > 0:
                    robot_mask[r, :hc] = 1.0
                if rc > 0:
                    robot_mask[r, f_cnt - rc :] += 1.0
        plan = (
            key,
            uniform_hand,
            hand_mask,
            has_extra_robot,
            uniform_robot,
            robot_mask,
            tuple(multi_entries),
        )
        plans[vid] = plan
        return plan

    @staticmethod
    def _compute_hand_robot(plan, mat_norm):
        _, uniform_hand, hand_mask, has_extra_robot, uniform_robot, robot_mask, _ = plan
        if uniform_hand is not None:
            hand_all = mat_norm[:, :uniform_hand].sum(dim=-1)
        else:
            hand_all = (mat_norm * hand_mask).sum(dim=-1)
        if not has_extra_robot:
            return hand_all, None
        if uniform_robot is not None:
            robot_all = hand_all + mat_norm[:, -uniform_robot:].sum(dim=-1)
        else:
            robot_all = (mat_norm * robot_mask).sum(dim=-1)
        return hand_all, robot_all

    def _fold_multi_supports(self, torch, raw_matrix, multi_entries, *, row_nz=None):
        if not multi_entries:
            return
        agg = self._window_peak_aggregates
        for sensor, is_single, row_key, sname, s_idx in multi_entries:
            if row_nz is not None:
                if is_single:
                    if not row_nz[row_key]:
                        continue
                elif not row_nz[row_key].any():
                    continue
            rmat = raw_matrix[row_key : row_key + 1] if is_single else raw_matrix[row_key]
            vsum = rmat[:, s_idx, :].sum(dim=1)
            sup_sq = (vsum * vsum).sum(dim=-1)
            sid = id(sensor)
            sup_peaks = agg.get(sid)
            if sup_peaks is None:
                agg[sid] = {sname: sup_sq.clone()}
            else:
                prev_s = sup_peaks.get(sname)
                if prev_s is None:
                    sup_peaks[sname] = sup_sq.clone()
                else:
                    torch.maximum(prev_s, sup_sq, out=prev_s)

    def _has_multi_support_peak_higher(self, raw_matrix, members):
        agg = self._window_peak_aggregates
        if not agg:
            return False
        for sensor, indices in members:
            sup_peaks = agg.get(id(sensor))
            if not sup_peaks:
                continue
            meta = getattr(sensor, "_ruabench_contact_meta", None)
            if not meta or not meta[2]:
                continue
            rmat = (
                raw_matrix[indices[0] : indices[0] + 1]
                if len(indices) == 1
                else raw_matrix[list(indices)]
            )
            for sname, s_idx in meta[2]:
                prev_s = sup_peaks.get(sname)
                if prev_s is None:
                    continue
                vsum = rmat[:, list(s_idx), :].sum(dim=1)
                cur_sq = (vsum * vsum).sum(dim=-1)
                if bool((prev_s > cur_sq).any()):
                    return True
        return False

    @staticmethod
    def _sparse_cpu_mat_norm(torch, raw_matrix):
        """Return (mat_norm_tensor_or_None, mat_norm_np_or_None, mat_sq_np, row_nz_np) on CPU."""
        mat_np = raw_matrix.numpy()
        mat_sq = (mat_np * mat_np).sum(axis=-1)
        row_nz = mat_sq.any(axis=-1)
        if not row_nz.any():
            return None, None, mat_sq, row_nz
        # Zero rows stay zero. Taking one square root over this fresh array avoids
        # constructing and gathering a row index on every active physics step.
        mat_norm_np = np.sqrt(mat_sq)
        return torch.from_numpy(mat_norm_np), mat_norm_np, mat_sq, row_nz

    def populate_live_contacts(self):
        """Read final-substep contacts once for both substep event hooks and batch.refresh()."""
        entries = self._contact_entries()
        if not entries:
            return
        import torch

        for view, contact_dt, _, live in entries:
            raw_matrix = view.get_contact_force_matrix(dt=contact_dt)
            raw_forces = view.get_net_contact_forces(dt=contact_dt)
            if raw_matrix.dim() == 4 and raw_matrix.shape[1] == 1:
                raw_matrix = raw_matrix.squeeze(1)
            if raw_forces.dim() == 3 and raw_forces.shape[1] == 1:
                raw_forces = raw_forces.squeeze(1)
            live[4:8] = (None,) * 4
            if getattr(getattr(raw_matrix, "device", None), "type", None) == "cpu" and hasattr(
                raw_matrix, "numpy"
            ):
                mat_norm, norms_np, mat_sq, _ = self._sparse_cpu_mat_norm(torch, raw_matrix)
                if getattr(getattr(raw_forces, "device", None), "type", None) == "cpu" and hasattr(
                    raw_forces, "numpy"
                ):
                    live[4:8] = (raw_matrix.numpy(), raw_forces.numpy(), norms_np, mat_sq)
            elif bool(raw_matrix.any()):
                mat_norm = (raw_matrix * raw_matrix).sum(dim=-1).sqrt_()
            else:
                mat_norm = None
            live[1] = raw_matrix
            live[2] = raw_forces
            live[3] = mat_norm
            live[0] = True
        self._live_for_refresh = True

    def accumulate_substep_contacts(self):
        """Fold the current substep's instantaneous contact magnitudes into per-window peaks."""
        entries = self._contact_entries()
        if not entries:
            return
        import torch

        peaks = self._window_peak_contacts
        use_native = fast_flags.fast_acc_contacts()
        if not hasattr(self, "_cpu_contact_windows"):
            self._cpu_contact_windows = {}
        for view, contact_dt, members, live in entries:
            raw_matrix = view.get_contact_force_matrix(dt=contact_dt)
            raw_forces = view.get_net_contact_forces(dt=contact_dt)
            if raw_matrix.dim() == 4 and raw_matrix.shape[1] == 1:
                raw_matrix = raw_matrix.squeeze(1)
            if raw_forces.dim() == 3 and raw_forces.shape[1] == 1:
                raw_forces = raw_forces.squeeze(1)
            vid = id(view)
            prev = peaks.get(vid)
            is_cpu = (
                getattr(getattr(raw_matrix, "device", None), "type", None) == "cpu"
                and hasattr(raw_matrix, "numpy")
                and getattr(getattr(raw_forces, "device", None), "type", None) == "cpu"
                and hasattr(raw_forces, "numpy")
            )
            if (
                is_cpu
                and use_native
                and cpu_contacts.accumulate_native(
                    self, torch, vid, members, raw_matrix, raw_forces, live
                )
            ):
                continue
            # A changed dtype, device or flag must not discard this window's prior peaks.
            self._cpu_contact_windows.pop(vid, None)
            if is_cpu:
                cpu_contacts.accumulate_reference(
                    self, torch, vid, members, raw_matrix, raw_forces, live
                )
                continue
            live[4:8] = (None,) * 4
            has_mat = bool(raw_matrix.any())
            has_net = bool(raw_forces.any())
            if has_mat:
                mat_norm = (raw_matrix * raw_matrix).sum(dim=-1).sqrt_()
                plan = self._get_view_plan(
                    torch,
                    vid,
                    members,
                    int(mat_norm.shape[0]),
                    int(mat_norm.shape[1]),
                    getattr(mat_norm, "device", None),
                    getattr(mat_norm, "dtype", None),
                )
                hand_all, robot_all = self._compute_hand_robot(plan, mat_norm)
                if prev is None:
                    peaks[vid] = [
                        mat_norm.clone(),
                        (raw_forces * raw_forces).sum(dim=-1) if has_net else None,
                        hand_all.clone(),
                        robot_all.clone() if robot_all is not None else None,
                    ]
                else:
                    if prev[0] is None:
                        prev[0] = mat_norm.clone()
                        prev[2] = hand_all.clone()
                        prev[3] = robot_all.clone() if robot_all is not None else None
                    else:
                        torch.maximum(prev[0], mat_norm, out=prev[0])
                        if prev[2] is None:
                            prev[2] = hand_all.clone()
                        else:
                            torch.maximum(prev[2], hand_all, out=prev[2])
                        if robot_all is not None:
                            if prev[3] is None:
                                prev[3] = robot_all.clone()
                            else:
                                torch.maximum(prev[3], robot_all, out=prev[3])
                    if has_net:
                        net_sq = (raw_forces * raw_forces).sum(dim=-1)
                        if prev[1] is None:
                            prev[1] = net_sq
                        else:
                            torch.maximum(prev[1], net_sq, out=prev[1])
                if plan[6]:
                    self._fold_multi_supports(torch, raw_matrix, plan[6])
                live[1] = raw_matrix
                live[2] = raw_forces
                live[3] = mat_norm
                live[0] = True
            else:
                if has_net:
                    net_sq = (raw_forces * raw_forces).sum(dim=-1)
                    if prev is None:
                        peaks[vid] = [None, net_sq, None, None]
                    elif prev[1] is None:
                        prev[1] = net_sq
                    else:
                        torch.maximum(prev[1], net_sq, out=prev[1])
                live[1] = raw_matrix
                live[2] = raw_forces
                live[3] = None
                live[0] = True

    def _apply_window_peaks(self, torch, vid, peak_acc, raw_matrix, mat_norm, net_sq, members):
        p_mat, p_net, p_hand, p_robot = peak_acc
        mat_higher = p_mat is not None and bool(
            (p_mat > mat_norm).any() if mat_norm is not None else p_mat.any()
        )
        net_higher = p_net is not None and bool(
            (p_net > net_sq).any() if net_sq is not None else p_net.any()
        )
        multi_higher = self._has_multi_support_peak_higher(raw_matrix, members)
        if not (mat_higher or net_higher or multi_higher):
            for sensor, _ in members:
                self._window_peak_aggregates.pop(id(sensor), None)
            return
        n_rows = int(raw_matrix.shape[0])
        f_cnt = int(raw_matrix.shape[1])
        plan = self._get_view_plan(
            torch,
            vid,
            members,
            n_rows,
            f_cnt,
            getattr(raw_matrix, "device", None),
            getattr(raw_matrix, "dtype", None),
        )
        if p_mat is not None:
            if mat_norm is not None:
                torch.maximum(p_mat, mat_norm, out=p_mat)
                cur_hand, cur_robot = self._compute_hand_robot(plan, mat_norm)
                if p_hand is None:
                    p_hand = cur_hand
                else:
                    torch.maximum(p_hand, cur_hand, out=p_hand)
                if cur_robot is not None:
                    if p_robot is None:
                        p_robot = cur_robot
                    else:
                        torch.maximum(p_robot, cur_robot, out=p_robot)
                if plan[6]:
                    self._fold_multi_supports(torch, raw_matrix, plan[6])
            peak_mat_norms = p_mat.cpu().tolist()
            peak_hand_list = p_hand.cpu().tolist() if p_hand is not None else [0.0] * n_rows
            peak_robot_list = p_robot.cpu().tolist() if p_robot is not None else peak_hand_list
        elif mat_norm is not None:
            cur_hand, cur_robot = self._compute_hand_robot(plan, mat_norm)
            if plan[6]:
                self._fold_multi_supports(torch, raw_matrix, plan[6])
            peak_mat_norms = mat_norm.cpu().tolist()
            peak_hand_list = cur_hand.cpu().tolist()
            peak_robot_list = cur_robot.cpu().tolist() if cur_robot is not None else peak_hand_list
        else:
            zero_row = [0.0] * f_cnt
            peak_mat_norms = [zero_row] * n_rows
            peak_hand_list = [0.0] * n_rows
            peak_robot_list = peak_hand_list
        if p_net is not None:
            if net_sq is not None:
                torch.maximum(p_net, net_sq, out=p_net)
            peak_net_norms = p_net.sqrt_().cpu().tolist()
        elif net_sq is not None:
            peak_net_norms = net_sq.sqrt().cpu().tolist()
        else:
            peak_net_norms = [0.0] * n_rows
        self._assign_peak_norms(
            members, peak_mat_norms, peak_net_norms, peak_hand_list, peak_robot_list
        )

    def _assign_peak_norms(
        self, members, peak_mat_norms, peak_net_norms, peak_hand_list, peak_robot_list
    ):
        agg = self._window_peak_aggregates
        for sensor, indices in members:
            if len(indices) == 1:
                index = indices[0]
                mat_rows = [peak_mat_norms[index]]
                net_rows = [peak_net_norms[index]]
                hand_peaks = [peak_hand_list[index]]
                robot_peaks = [peak_robot_list[index]]
            else:
                mat_rows = [peak_mat_norms[index] for index in indices]
                net_rows = [peak_net_norms[index] for index in indices]
                hand_peaks = [peak_hand_list[index] for index in indices]
                robot_peaks = [peak_robot_list[index] for index in indices]
            sup_raw = agg.pop(id(sensor), None)
            sup_peaks = (
                {sname: t.sqrt_().cpu().tolist() for sname, t in sup_raw.items()} if sup_raw else {}
            )
            sensor._ruabench_peak_contact_norms = (
                mat_rows,
                net_rows,
                hand_peaks,
                robot_peaks,
                sup_peaks,
            )

    def _finish_contact_window(self, view, matrix, forces, members):
        view_id = id(view)
        peak = self._window_peak_contacts.pop(view_id, None)
        if peak is None:
            for sensor, _ in members:
                self._window_peak_aggregates.pop(id(sensor), None)
            return
        import torch

        mat_norm = (matrix * matrix).sum(dim=-1).sqrt_() if bool(matrix.any()) else None
        net_sq = (forces * forces).sum(dim=-1) if bool(forces.any()) else None
        self._apply_window_peaks(torch, view_id, peak, matrix, mat_norm, net_sq, members)

    def _refresh_contacts(self, live_by_view):
        reuse = fast_flags.fast_tick_20hz()
        for view, contact_dt, members in self.contacts:
            live = live_by_view.get(id(view)) if live_by_view is not None else None
            if live is not None and live[1] is not None and live[2] is not None:
                raw_matrix = live[1]
                raw_forces = live[2]
            else:
                raw_matrix = view.get_contact_force_matrix(dt=contact_dt)
                raw_forces = view.get_net_contact_forces(dt=contact_dt)
                if raw_matrix.dim() == 4 and raw_matrix.shape[1] == 1:
                    raw_matrix = raw_matrix.squeeze(1)
                if raw_forces.dim() == 3 and raw_forces.shape[1] == 1:
                    raw_forces = raw_forces.squeeze(1)
            cached_norms = None
            if reuse and live is not None and len(live) >= 8 and live[7] is not None:
                mat_np, net_np, cached_norms, mat_sq = live[4:8]
            else:
                mat_np = raw_matrix.cpu().numpy()
                net_np = raw_forces.cpu().numpy()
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
                nz_norms = (
                    cached_norms[nz_idx] if cached_norms is not None else np.sqrt(mat_sq[nz_idx])
                ).tolist()
                for k, r in enumerate(nz_idx.tolist()):
                    mat_norms[r] = nz_norms[k]
            else:
                mat_norms = None
            for sensor, indices in members:
                sensor._ruabench_contact_np = (mat_np, mat_norms, net_norms, indices, row_nz)
            self._finish_contact_window(view, raw_matrix, raw_forces, members)
        for sensor in getattr(self, "_unbatched_sensors", ()):
            sensor._ruabench_peak_contact_norms = None
            view = sensor.contact_physx_view
            if id(view) not in self._window_peak_contacts:
                self._window_peak_aggregates.pop(id(sensor), None)
                continue
            matrix = sensor.data.force_matrix_w
            forces = sensor.data.net_forces_w
            if matrix.dim() == 4 and matrix.shape[1] == 1:
                matrix = matrix.squeeze(1)
            if forces.dim() == 3 and forces.shape[1] == 1:
                forces = forces.squeeze(1)
            members = ((sensor, tuple(range(int(matrix.shape[0])))),)
            self._finish_contact_window(view, matrix, forces, members)


class ObjectContacts:
    """Shared and substep contact readers for scene objects."""

    def read_substep_contact_force(self, robot_state=None):
        """Read live contact_force_n dict for just this body on an inner physics substep."""
        sensor = self.contact
        if sensor is None:
            return None
        if getattr(self, "dexterous_contact_arms", None):
            return read_sharpa_contacts(self)[0]
        dexterous_hand = not uses_gripper_contacts(robot_state)
        live_ref = getattr(sensor, "_ruabench_live_view", None)
        if live_ref is not None and live_ref[0][0]:
            live, row_indices = live_ref
            row_idx = row_indices[self.contact_index]
            raw_m = live[1][row_idx]
            raw_n = live[2][row_idx]
            mat_norm = live[3]
            n_is_cpu = getattr(getattr(raw_n, "device", None), "type", None) == "cpu" and hasattr(
                raw_n, "numpy"
            )
            if n_is_cpu:
                rn = raw_n.numpy()
                net = hypot(float(rn[0]), float(rn[1]), float(rn[2]))
            else:
                net = float((raw_n * raw_n).sum().sqrt().item())
            if dexterous_hand:
                if mat_norm is None:
                    return zero_dexterous_hand_contacts(
                        robot_state,
                        net,
                        robot_filter_count=self.robot_filter_count,
                        num_filters=int(raw_m.shape[0]),
                    )
                if (
                    getattr(getattr(raw_m, "device", None), "type", None) == "cpu"
                    and hasattr(raw_m, "numpy")
                    and hasattr(mat_norm, "numpy")
                ):
                    row_norms = mat_norm[row_idx].numpy()
                    if not row_norms.any():
                        return zero_dexterous_hand_contacts(
                            robot_state,
                            net,
                            robot_filter_count=self.robot_filter_count,
                            num_filters=len(row_norms),
                        )
                    return measure_dexterous_hand_contacts_np(
                        raw_m.numpy(),
                        row_norms,
                        net,
                        robot_state,
                        robot_filter_count=self.robot_filter_count,
                    )
                return measure_hand_contacts(
                    raw_m.cpu().tolist(),
                    raw_n.cpu().tolist(),
                    robot_state,
                    robot_filter_count=self.robot_filter_count,
                )
            if mat_norm is None:
                norms = None
            elif getattr(getattr(mat_norm, "device", None), "type", None) == "cpu" and hasattr(
                mat_norm, "numpy"
            ):
                norms = mat_norm[row_idx].numpy()
            else:
                norms = mat_norm[row_idx].cpu().tolist()
            layout = cpu_contacts.gripper_layout(self)
            if layout:
                return gripper_contacts(layout, norms, net, self.robot_filter_count, None)
            left = float(norms[0]) if norms is not None else 0.0
            right = float(norms[1]) if norms is not None else 0.0
            contact = {"left_finger_n": left, "right_finger_n": right, "net_contact_n": net}
            if self.robot_filter_count:
                extra = norms[-self.robot_filter_count :] if norms is not None else ()
                contact["robot_n"] = (
                    left
                    + right
                    + (float(extra.sum()) if isinstance(extra, np.ndarray) else sum(extra))
                )
            return contact
        view = getattr(sensor, "contact_physx_view", None)
        if view is not None:
            dt = sensor._sim_physics_dt
            raw_m = view.get_contact_force_matrix(dt=dt)
            raw_n = view.get_net_contact_forces(dt=dt)
            if raw_m.dim() == 4:
                raw_m = raw_m[self.contact_index, 0]
            elif raw_m.dim() == 3:
                raw_m = raw_m[self.contact_index]
            if raw_n.dim() == 3:
                raw_n = raw_n[self.contact_index, 0]
            elif raw_n.dim() == 2:
                raw_n = raw_n[self.contact_index]
        else:
            raw_m = sensor.data.force_matrix_w[self.contact_index, 0]
            raw_n = sensor.data.net_forces_w[self.contact_index, 0]
        if dexterous_hand:
            if (
                getattr(getattr(raw_m, "device", None), "type", None) == "cpu"
                and hasattr(raw_m, "numpy")
                and getattr(getattr(raw_n, "device", None), "type", None) == "cpu"
                and hasattr(raw_n, "numpy")
            ):
                rn = raw_n.numpy()
                net = hypot(float(rn[0]), float(rn[1]), float(rn[2]))
                row_mat = raw_m.numpy()
                sq = (row_mat * row_mat).sum(axis=-1)
                if not sq.any():
                    return zero_dexterous_hand_contacts(
                        robot_state,
                        net,
                        robot_filter_count=self.robot_filter_count,
                        num_filters=int(row_mat.shape[0]),
                    )
                return measure_dexterous_hand_contacts_np(
                    row_mat,
                    np.sqrt(sq),
                    net,
                    robot_state,
                    robot_filter_count=self.robot_filter_count,
                )
            return measure_hand_contacts(
                raw_m.cpu().tolist(),
                raw_n.cpu().tolist(),
                robot_state,
                robot_filter_count=self.robot_filter_count,
            )
        norms = (raw_m * raw_m).sum(dim=-1).sqrt().cpu().tolist()
        net = float((raw_n * raw_n).sum().sqrt().item())
        layout = cpu_contacts.gripper_layout(self) or (2, (), None)
        return gripper_contacts(layout, norms, net, self.robot_filter_count, None)

    def read_substep_support_contact(self, support_name, robot_state=None):
        """Read the current substep's instantaneous support contact norm (N) for one support."""
        sensor = self.contact
        if sensor is None or support_name not in self.support_names:
            return 0.0
        pos_idx = self.support_names.index(support_name)
        count = getattr(self, "finger_filter_count", 2)
        if not getattr(self, "dexterous_contact_arms", None):
            count = len(getattr(self, "grasp_contact_paths", ()) or ()) or count
            if not uses_gripper_contacts(robot_state):
                count = hand_contact_count(robot_state)
        indices = self.support_filter_indices.get(support_name, (count + pos_idx,))
        live_ref = getattr(sensor, "_ruabench_live_view", None)
        if live_ref is not None and live_ref[0][0]:
            live, row_indices = live_ref
            row_idx = row_indices[self.contact_index]
            mat_norm = live[3]
            if mat_norm is None:
                return 0.0
            if len(indices) == 1:
                if len(live) > 6 and live[6] is not None:
                    return float(live[6][row_idx, indices[0]])
                return float(mat_norm[row_idx, indices[0]].item())
            vec = live[1][row_idx][list(indices)].sum(dim=0)
            return float((vec * vec).sum().sqrt().item())
        view = getattr(sensor, "contact_physx_view", None)
        if view is not None:
            raw_m = view.get_contact_force_matrix(dt=sensor._sim_physics_dt)
        else:
            data = getattr(sensor, "data", None)
            if data is None:
                return 0.0
            raw_m = data.force_matrix_w
        if raw_m.dim() == 4:
            raw_m = raw_m[self.contact_index, 0]
        elif raw_m.dim() == 3:
            raw_m = raw_m[self.contact_index]
        if len(indices) == 1:
            vec = raw_m[indices[0]]
            return float((vec * vec).sum().sqrt().item())
        vec = raw_m[list(indices)].sum(dim=0)
        return float((vec * vec).sum().sqrt().item())

    def read_substep_arm_contact_forces(self):
        """Read finger contact forces per arm without mixing hands or physics steps."""
        sensor = self.contact
        if sensor is None or not self.arm_contact_indices:
            return {}
        if getattr(self, "dexterous_contact_arms", None):
            return read_sharpa_arm_contacts(self)
        arm_pairs = [
            (arm, indices) for arm, indices in self.arm_contact_indices.items() if len(indices) == 2
        ]
        if not arm_pairs:
            return {}
        live_ref = getattr(sensor, "_ruabench_live_view", None)
        if live_ref is not None and live_ref[0][0]:
            live, row_indices = live_ref
            row_idx = row_indices[self.contact_index]
            mat_norm = live[3]
            if mat_norm is None:
                return {arm: {"left_finger_n": 0.0, "right_finger_n": 0.0} for arm, _ in arm_pairs}
            # The CPU contact batch already publishes an array for this physics step.
            if len(live) > 6 and live[6] is not None:
                norms = live[6][row_idx]
            elif getattr(getattr(mat_norm, "device", None), "type", None) == "cpu" and hasattr(
                mat_norm, "numpy"
            ):
                norms = mat_norm[row_idx].numpy()
            else:
                norms = mat_norm[row_idx].cpu().tolist()
            return {
                arm: {
                    "left_finger_n": float(norms[left]),
                    "right_finger_n": float(norms[right]),
                }
                for arm, (left, right) in arm_pairs
            }
        view = getattr(sensor, "contact_physx_view", None)
        if view is not None:
            raw_m = view.get_contact_force_matrix(dt=sensor._sim_physics_dt)
        else:
            data = getattr(sensor, "data", None)
            if data is None:
                return {}
            raw_m = data.force_matrix_w
        if raw_m.dim() == 4:
            raw_m = raw_m[self.contact_index, 0]
        elif raw_m.dim() == 3:
            raw_m = raw_m[self.contact_index]
        norms = (raw_m * raw_m).sum(dim=-1).sqrt().cpu().tolist()
        return {
            arm: {
                "left_finger_n": float(norms[left]),
                "right_finger_n": float(norms[right]),
            }
            for arm, (left, right) in arm_pairs
        }

    def read_substep_contacts(self, robot_state, *, _fast_substep=False, _state=None):
        """Return the current hand forces and named support vectors for scoring."""
        sensor = self.contact
        if sensor is None:
            return None, {}
        if getattr(self, "dexterous_contact_arms", None):
            return read_sharpa_contacts(self, support=True)
        dexterous_hand = not uses_gripper_contacts(robot_state)
        layout = None if dexterous_hand else cpu_contacts.gripper_layout(self)
        mat_norm_row = None
        ref = getattr(sensor, "_ruabench_live_view", None)
        if ref is not None and ref[0][0]:
            live, indices = ref
            row_idx = indices[self.contact_index]
            if _fast_substep and not dexterous_hand:
                result = cpu_contacts.read_row(self, live, row_idx)
                if result is not None:
                    return result
            raw_m, raw_n = live[1][row_idx], live[2][row_idx]
            if live[3] is None:
                if getattr(getattr(raw_n, "device", None), "type", None) == "cpu" and hasattr(
                    raw_n, "numpy"
                ):
                    rn = raw_n.numpy()
                    net = hypot(float(rn[0]), float(rn[1]), float(rn[2]))
                else:
                    net = float((raw_n * raw_n).sum().sqrt().item()) if bool(raw_n.any()) else 0.0
                if dexterous_hand:
                    hand = zero_dexterous_hand_contacts(
                        robot_state,
                        net,
                        robot_filter_count=self.robot_filter_count,
                        num_filters=int(raw_m.shape[0]),
                    )
                elif layout:
                    hand = gripper_contacts(layout, None, net, self.robot_filter_count, _state)
                else:
                    hand = {"left_finger_n": 0.0, "right_finger_n": 0.0, "net_contact_n": net}
                    if self.robot_filter_count:
                        hand["robot_n"] = 0.0
                return hand, {name: ZERO_VEC3 for name in self.support_names}
            mat_norm_row = live[3][row_idx]
        else:
            view = getattr(sensor, "contact_physx_view", None)
            if view is None:
                raw_m, raw_n = sensor.data.force_matrix_w, sensor.data.net_forces_w
            else:
                dt = sensor._sim_physics_dt
                raw_m = view.get_contact_force_matrix(dt=dt)
                raw_n = view.get_net_contact_forces(dt=dt)
            raw_m = raw_m[self.contact_index]
            raw_n = raw_n[self.contact_index]
            if raw_m.dim() == 3:
                raw_m = raw_m[0]
            if raw_n.dim() == 2:
                raw_n = raw_n[0]
        if (
            getattr(getattr(raw_m, "device", None), "type", None) == "cpu"
            and hasattr(raw_m, "numpy")
            and getattr(getattr(raw_n, "device", None), "type", None) == "cpu"
            and hasattr(raw_n, "numpy")
        ):
            row_mat = raw_m.numpy()
            rn = raw_n.numpy()
            net = hypot(float(rn[0]), float(rn[1]), float(rn[2]))
            if mat_norm_row is not None and hasattr(mat_norm_row, "numpy"):
                row_norms = mat_norm_row.numpy()
                row_has_nz = bool(row_norms.any())
            else:
                sq = (row_mat * row_mat).sum(axis=-1)
                row_has_nz = bool(sq.any())
                row_norms = np.sqrt(sq) if row_has_nz else None
            if not row_has_nz:
                if dexterous_hand:
                    hand = zero_dexterous_hand_contacts(
                        robot_state,
                        net,
                        robot_filter_count=self.robot_filter_count,
                        num_filters=int(row_mat.shape[0]),
                    )
                elif layout:
                    hand = gripper_contacts(layout, None, net, self.robot_filter_count, _state)
                else:
                    hand = {"left_finger_n": 0.0, "right_finger_n": 0.0, "net_contact_n": net}
                    if self.robot_filter_count:
                        hand["robot_n"] = 0.0
                return hand, {name: ZERO_VEC3 for name in self.support_names}
            if dexterous_hand:
                hand = measure_dexterous_hand_contacts_np(
                    row_mat,
                    row_norms,
                    net,
                    robot_state,
                    robot_filter_count=self.robot_filter_count,
                )
            elif layout:
                hand = gripper_contacts(layout, row_norms, net, self.robot_filter_count, _state)
            else:
                lf = float(row_norms[0])
                rf = float(row_norms[1])
                hand = {"left_finger_n": lf, "right_finger_n": rf, "net_contact_n": net}
                if self.robot_filter_count:
                    hand["robot_n"] = float(
                        lf + rf + float(row_norms[-self.robot_filter_count :].sum())
                    )
            support = {}
            if self.support_names:
                hand_count = layout[0] if layout else hand_contact_count(robot_state)
                for i, name in enumerate(self.support_names):
                    indices = self.support_filter_indices.get(name, (hand_count + i,))
                    if len(indices) == 1:
                        idx = indices[0]
                        if row_norms[idx] != 0.0:
                            v = row_mat[idx]
                            support[name] = (float(v[0]), float(v[1]), float(v[2]))
                        else:
                            support[name] = ZERO_VEC3
                    else:
                        tx = ty = tz = 0.0
                        for idx in indices:
                            if row_norms[idx] != 0.0:
                                v = row_mat[idx]
                                tx += float(v[0])
                                ty += float(v[1])
                                tz += float(v[2])
                        support[name] = (tx, ty, tz)
            return hand, support
        vectors = raw_m.tolist()
        if layout:
            hand = gripper_contacts(
                layout,
                [hypot(*v) for v in vectors],
                hypot(*raw_n.tolist()),
                self.robot_filter_count,
                _state,
            )
        else:
            hand = measure_hand_contacts(
                vectors,
                raw_n.tolist(),
                robot_state if dexterous_hand else None,
                robot_filter_count=self.robot_filter_count,
            )
        hand_count = layout[0] if layout else hand_contact_count(robot_state)
        support = {}
        for i, name in enumerate(self.support_names):
            indices = self.support_filter_indices.get(name, (hand_count + i,))
            support[name] = tuple(
                sum(vectors[index][axis] for index in indices) for axis in range(3)
            )
        return hand, support

    def _has_named_arm_contacts(self):
        return self.contact is not None and (
            self.arm_contact_indices
            or getattr(self, "grasp_arm_filter_indices", None)
            or getattr(self, "dexterous_contact_arms", None)
            or self.spec.parameters.get("grasp_arm_id")
        )

    def _add_contact_window_peaks(self, state, robot_state, *, _fast_snap=None):
        cache = getattr(self.contact, "_ruabench_peak_contact_norms", None)
        if cache is None:
            if state.get("contact_force_n") is not None:
                state["contact_force_peak_n"] = state["contact_force_n"]
            if "support_contact_n" in state:
                state["support_contact_peak_n"] = state["support_contact_n"]
            return
        index = self.contact_index
        row, net = cache[0][index], float(cache[1][index])
        current = state.get("contact_force_n") or {}
        peak = {**current, "net_contact_n": net}
        count = hand_contact_count(robot_state)
        if "by_link_n" in current:
            peak["hand_n"] = float(cache[2][index])
            peak["hand_max_n"] = max(row[:count], default=0.0)
        else:
            peak.update(left_finger_n=row[0], right_finger_n=row[1])
        if self.robot_filter_count:
            peak["robot_n"] = float(cache[3][index])
        state["contact_force_peak_n"] = peak
        if self.support_names:
            current_support = state.get("support_contact_n", {})
            aggregate = cache[4]
            fields = {}
            fast_snap = fast_flags.fast_snapshot_200hz() if _fast_snap is None else _fast_snap
            for i, name in enumerate(self.support_names):
                indices = self.support_filter_indices.get(name, (count + i,))
                if name in aggregate:
                    force = float(aggregate[name][index])
                elif fast_snap and len(indices) == 1:
                    force = row[indices[0]]
                else:
                    force = max(row[j] for j in indices)
                fields[name] = max(current_support.get(name, 0.0), force)
            state["support_contact_peak_n"] = fields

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
        meta = getattr(objects[0].contact, "_ruabench_contact_meta", None)
        if meta is not None:
            shared._ruabench_contact_meta = meta
        for index, obj in enumerate(objects):
            obj.contact = shared
            obj.contact_index = index
            obj.contact_batch_size = len(objects)
            obj._contact_env_ids = obj.body_env_ids
