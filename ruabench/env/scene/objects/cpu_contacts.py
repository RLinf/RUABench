"""CPU contact reductions for sensor views with a shared physics timestep."""

import numpy as np

from ruabench.core.native import load_optional

native = load_optional("_fast_contacts")


class ContactWindow:
    """Reuse scratch arrays per view and expose their peaks to the existing window reader."""

    def __init__(self, torch, shape, plan):
        _, hand, _, extra, robot, _, supports = plan
        rows = shape[0]
        self.shape = shape
        self.norms = np.empty(shape, dtype=np.float32)
        self.norm_tensor = torch.from_numpy(self.norms)
        self.flags = np.zeros(4, dtype=np.uint8)
        buffers = [np.empty(d, dtype=np.float32) for d in (shape, rows, rows, rows)]
        self.tensors = [torch.from_numpy(array) for array in buffers]
        self.peaks = [None] * 4
        self.args = (
            self.norms,
            np.empty(rows, dtype=np.uint8),
            *buffers,
            hand,
            robot if extra else -1,
            int(extra),
            self.flags,
        )
        self.groups = []
        if supports:
            # The kernel sums the support vectors before taking a magnitude.
            row_ids, offsets, columns = [], [0], []
            for sensor, single, indices, name, group in supports:
                start = len(row_ids)
                for row in (indices,) if single else indices:
                    row_ids.append(row)
                    columns.extend(group)
                    offsets.append(len(columns))
                self.groups.append((id(sensor), name, slice(start, len(row_ids))))
            self.support_peaks = np.zeros(len(row_ids), dtype=np.float32)
            self.valid = np.zeros(len(row_ids), dtype=np.uint8)
            self.args += (
                np.asarray(row_ids, dtype=np.int32),
                np.asarray(offsets, dtype=np.int32),
                np.asarray(columns, dtype=np.int32),
                self.support_peaks,
                self.valid,
            )
            self.groups = [
                (sid, name, self.valid[s], torch.from_numpy(self.support_peaks[s]))
                for sid, name, s in self.groups
            ]

    def start(self):
        self.flags.fill(0)
        self.peaks[:] = (None, None, None, None)
        if self.groups:
            self.valid.fill(0)
            self.support_peaks.fill(0)

    def accumulate(self, matrix, forces, aggregates):
        touched = native.accumulate_cpu_contacts_fast(matrix, forces, *self.args)
        for i in range(4):
            if self.flags[i]:
                self.peaks[i] = self.tensors[i]
        if touched:
            for sid, name, valid, values in self.groups:
                if valid.any():
                    aggregates.setdefault(sid, {})[name] = values
        return touched


_FLOAT32 = np.dtype(np.float32)


def supported(array):
    return (
        isinstance(array, np.ndarray)
        and array.dtype == _FLOAT32
        and array.flags.c_contiguous
        and array.flags.aligned
    )


def live_shape(live):
    """Return (rows, filters) for a live non-dexterous CPU view."""
    if not isinstance(live, list) or len(live) < 7 or not live[0]:
        return None
    matrix, forces, norms = live[4:7]
    if (
        not supported(matrix)
        or matrix.ndim != 3
        or matrix.shape[2] != 3
        or matrix.shape[1] < 2
        or not supported(forces)
        or forces.shape != (matrix.shape[0], 3)
        or (norms is not None and (not supported(norms) or norms.shape != matrix.shape[:2]))
    ):
        return None
    return matrix.shape[:2]


def _in_range(index, size):
    return isinstance(index, (int, np.integer)) and 0 <= index < size


def gripper_layout(obj):
    """Describe registered finger pairs, independent of robot or support order."""
    fields = vars(obj)
    arms = fields.get("arm_contact_indices")
    handoff = fields.get("grasp_arm_filter_indices")
    # Mechanisms also receive grasp_contact_paths, but may retain the
    # SceneObject default of two filters even with a second gripper.
    paths = fields.get("grasp_contact_paths")
    count = len(paths) if paths else fields.get("finger_filter_count", 2)
    if not arms and not handoff and count <= 2:
        return None
    preferred = (
        getattr(getattr(obj, "spec", None), "parameters", {}).get("grasp_arm_id")
        if handoff
        else None
    )
    cached = getattr(obj, "_gripper_layout_cache", None)
    if (
        cached is not None
        and cached[0] == arms
        and cached[1] == handoff
        and cached[2] == count
        and cached[3] == preferred
    ):
        return cached[4]
    indices = {**(arms or {}), **(handoff or {})}
    pairs = tuple((arm, int(left), int(right)) for arm, (left, right) in indices.items())
    if not paths and pairs:
        count = max(count, 1 + max(max(left, right) for _, left, right in pairs))
    if (
        count < 2
        or count % 2
        or any(
            not (0 <= left < count and 0 <= right < count and left != right)
            for _, left, right in pairs
        )
    ):
        raise ValueError("invalid gripper filter indices")
    layout = int(count), pairs, preferred if handoff and preferred in handoff else None
    obj._gripper_layout_cache = (
        arms.copy() if arms is not None else None,
        handoff.copy() if handoff is not None else None,
        count,
        preferred,
        layout,
    )
    return layout


def row_metadata(obj, live, row):
    """Check the row mapping and support filters before selecting a native reader."""
    shape = live_shape(live)
    if (
        shape is None
        or not _in_range(row, shape[0])
        or not _in_range(obj.robot_filter_count, shape[1] + 1)
    ):
        return None
    layout = gripper_layout(obj)
    if layout is not None and not hasattr(native, "gripper_layout"):
        # Older extensions only decode the first pair. Keep their single-arm path.
        return None
    fingers = layout[0] if layout else 2
    names = tuple(obj.support_names)
    # Reuse validated column mappings, never forces or sensor rows.
    cached = getattr(obj, "_contact_columns", None)
    if (
        cached is not None
        and cached[0] == shape[1]
        and cached[1] == names
        and cached[2] == obj.support_filter_indices
        and cached[3] is layout
    ):
        return cached[4]
    groups = []
    for i, name in enumerate(names):
        if not isinstance(name, str):
            return None
        group = obj.support_filter_indices.get(name, (fingers + i,))
        if not isinstance(group, (tuple, list)) or not all(
            _in_range(index, shape[1]) for index in group
        ):
            return None
        groups.append(tuple(map(int, group)))
    columns = (names, tuple(groups), layout) if layout else (names, tuple(groups))
    if all(isinstance(group, tuple) for group in obj.support_filter_indices.values()):
        obj._contact_columns = (shape[1], names, obj.support_filter_indices.copy(), layout, columns)
    return columns


def accumulate_native(reader, torch, vid, members, matrix, forces, live):
    """Use the native path only for a compatible window, without polling the SDK again."""
    if not hasattr(native, "accumulate_cpu_contacts_fast"):
        return False
    mat, net = matrix.numpy(), forces.numpy()
    if (
        not supported(mat)
        or not supported(net)
        or mat.ndim != 3
        or mat.shape[2] != 3
        or net.shape != (mat.shape[0], 3)
    ):
        return False
    windows = reader._cpu_contact_windows
    window = windows.get(vid)
    previous = reader._window_peak_contacts.get(vid)
    shape = mat.shape[:2]
    if window is None or window.shape != shape:
        if previous is not None:
            return False
        plan = reader._get_view_plan(torch, vid, members, *shape, matrix.device, matrix.dtype)
        _, hand, _, extra, robot, _, supports = plan
        rows, filters = shape
        if not _in_range(hand, filters + 1) or (extra and not _in_range(robot, filters + 1)):
            return False
        for _, single, indices, _, group in supports:
            # Longer indexed sums can use a different PyTorch reduction order.
            if len(group) > 3 or not all(_in_range(index, filters) for index in group):
                return False
            if not all(_in_range(row, rows) for row in ((indices,) if single else indices)):
                return False
        window = windows[vid] = ContactWindow(torch, shape, plan)
    if previous is None:
        window.start()
    elif previous is not window.peaks:
        return False
    touched = window.accumulate(mat, net, reader._window_peak_aggregates)
    if touched or window.flags[1]:
        reader._window_peak_contacts[vid] = window.peaks
    live[1:8] = (
        matrix,
        forces,
        window.norm_tensor if touched else None,
        mat,
        net,
        window.norms if touched else None,
        None,
    )
    live[0] = True
    return True


def read_row(obj, live, row):
    """Use cached arrays only for non-dexterous substep reads with a native row reader."""
    if not hasattr(native, "read_substep_contact_row"):
        return None
    metadata = row_metadata(obj, live, row)
    if metadata is None or live[6] is None:
        return None
    return native.read_substep_contact_row(
        live[4][row], live[6][row], live[5][row], obj.robot_filter_count, *metadata
    )


def accumulate_reference(reader, torch, vid, members, raw_matrix, raw_forces, live):
    """Preserve NumPy reduction order and sensor row mapping on the Python path."""
    peaks = reader._window_peak_contacts
    prev = peaks.get(vid)
    mat_norm, mat_norm_np, mat_sq, row_nz = reader._sparse_cpu_mat_norm(torch, raw_matrix)
    net_np = raw_forces.numpy()
    net_sq_np = (net_np * net_np).sum(axis=-1)
    has_net = bool(net_sq_np.any())
    if mat_norm is not None:
        n_rows, f_cnt = mat_norm_np.shape
        plan = reader._get_view_plan(
            torch,
            vid,
            members,
            int(n_rows),
            int(f_cnt),
            getattr(mat_norm, "device", None),
            getattr(mat_norm, "dtype", None),
        )
        _, uniform_hand, _, has_extra_robot, uniform_robot, _, multi_entries = plan
        hand_all = robot_all = None
        if uniform_hand is not None and (not has_extra_robot or uniform_robot is not None):
            hand_any = uniform_hand and mat_sq[:, :uniform_hand].any()
            extra_any = uniform_robot and mat_sq[:, -uniform_robot:].any()
            if hand_any or extra_any:
                # Match the contiguous reduction order of advanced indexing
                # even when the SDK exposes a strided force view.
                rows = np.ascontiguousarray(mat_norm_np)
                hand_np = rows[:, :uniform_hand].sum(axis=-1)
                hand_all = torch.from_numpy(hand_np)
                if has_extra_robot:
                    robot_np = hand_np.copy()
                    if extra_any:
                        robot_np += rows[:, -uniform_robot:].sum(axis=-1)
                    robot_all = torch.from_numpy(robot_np)
        else:
            hand_all, robot_all = reader._compute_hand_robot(plan, mat_norm)
        if prev is None:
            peaks[vid] = [
                torch.from_numpy(mat_norm_np.copy()),
                torch.from_numpy(net_sq_np) if has_net else None,
                hand_all,
                robot_all,
            ]
        else:
            if prev[0] is None:
                prev[0] = torch.from_numpy(mat_norm_np.copy())
            else:
                np.maximum(prev[0].numpy(), mat_norm_np, out=prev[0].numpy())
            if hand_all is not None:
                if prev[2] is None:
                    prev[2] = hand_all
                else:
                    np.maximum(prev[2].numpy(), hand_all.numpy(), out=prev[2].numpy())
                if robot_all is not None:
                    if prev[3] is None:
                        prev[3] = robot_all
                    else:
                        np.maximum(prev[3].numpy(), robot_all.numpy(), out=prev[3].numpy())
            if has_net:
                if prev[1] is None:
                    prev[1] = torch.from_numpy(net_sq_np)
                else:
                    np.maximum(prev[1].numpy(), net_sq_np, out=prev[1].numpy())
        if multi_entries:
            reader._fold_multi_supports(torch, raw_matrix, multi_entries, row_nz=row_nz)
        live[1] = raw_matrix
        live[2] = raw_forces
        live[3] = mat_norm
    else:
        if has_net:
            if prev is None:
                peaks[vid] = [None, torch.from_numpy(net_sq_np), None, None]
            elif prev[1] is None:
                prev[1] = torch.from_numpy(net_sq_np)
            else:
                np.maximum(prev[1].numpy(), net_sq_np, out=prev[1].numpy())
        live[1] = raw_matrix
        live[2] = raw_forces
        live[3] = None
    live[4:8] = (raw_matrix.numpy(), net_np, mat_norm_np, mat_sq)
    live[0] = True
