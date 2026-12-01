import json
import re
from concurrent.futures import Future
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import ceil, isfinite, pi, prod, sqrt
from pathlib import Path
from time import monotonic, perf_counter
from weakref import WeakValueDictionary

from rbench.motion.types import Pose

_FIXED_POINT_TOOL_FRAME = "rbench_fixed_tip"


def _resolve_custom_model_assets(model, model_path):
    """Resolve only project-owned model paths; SDK model semantics stay intact."""
    from copy import deepcopy

    result = deepcopy(model)
    root = Path(model_path).resolve().parent
    kinematics = result["robot_cfg"]["kinematics"]
    for key in ("urdf_path", "asset_root_path"):
        value = kinematics.get(key)
        if value is not None:
            path = Path(value).expanduser()
            kinematics[key] = str((root / path).resolve())
    urdf = kinematics.get("urdf_path")
    if urdf is not None and not Path(urdf).is_file():
        raise FileNotFoundError(f"custom robot URDF is missing: {urdf}")
    return result


def _load_robot_model(model_name):
    from curobo._src.util.config_io import join_path, resolve_config
    from curobo.content import get_robot_configs_path

    if not isinstance(model_name, str) or not model_name:
        raise ValueError("robot requires an explicit planner model")
    path = Path(model_name)
    if path.is_absolute():
        return _resolve_custom_model_assets(resolve_config(str(path)), path)
    return resolve_config(join_path(get_robot_configs_path(), model_name))


def _validated_locked_joints(model, robot, supplied):
    defaults = model["robot_cfg"]["kinematics"].get("lock_joints", {})
    values = defaults if supplied is None else supplied
    if (
        not isinstance(values, dict)
        or set(values) != set(defaults)
        or any(type(value) not in (int, float) or not isfinite(value) for value in values.values())
    ):
        raise ValueError("invalid measured locked joint state")
    # The legacy Panda path did not reject measured gripper positions here.
    # Only angular hands use the measured-state tolerance, never command limits.
    if robot.get("hand_joint_units") == "rad":
        from rbench.motion.types import clamp_measured_positions

        names = tuple(robot.get("hand_joint_names", ()))
        if len(names) != len(defaults) or set(names) != set(defaults):
            raise ValueError("measured hand joint metadata does not match the model")
        positions = clamp_measured_positions(
            (values[name] for name in names), robot.get("hand_joint_limits", ())
        )
        return dict(zip(names, positions))
    return dict(values)


def _with_fixed_point_tool(model, tool_frame):
    """Add a kinematic cost frame without altering any collision geometry."""
    from copy import deepcopy

    result = deepcopy(model)
    kinematics = result["robot_cfg"]["kinematics"]
    if _FIXED_POINT_TOOL_FRAME in kinematics.get("extra_links", {}):
        raise ValueError("reserved fixed-point tool frame already exists")
    kinematics["tool_frames"] = [tool_frame, _FIXED_POINT_TOOL_FRAME]
    kinematics.setdefault("extra_links", {})[_FIXED_POINT_TOOL_FRAME] = {
        "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
        "joint_name": "rbench_fixed_tip_joint",
        "joint_type": "FIXED",
        "link_name": _FIXED_POINT_TOOL_FRAME,
        "parent_link_name": tool_frame,
    }
    return result


def measured_carried_entities(state, held, contacts, *, recursive=False):
    """Return declared loose cargo with a measured support path to the container.

    The default retains direct-support semantics. Recursion is explicitly opted
    into by containers with nested cargo; it changes planning geometry only.
    """
    candidates = {
        name
        for name, links in contacts
        if "held_object" in links
        and state["entities"].get(name, {}).get("role") == "movable"
        and name != held
    }
    carried, supports = set(), {held}
    while True:
        added = {
            name
            for name in candidates - carried
            if any(
                state["entities"][name].get("support_contact_n", {}).get(root, 0) > 0.01
                for root in supports
            )
        }
        carried.update(added)
        if not recursive or not added:
            return carried
        supports.update(added)


def carried_robot_clearance(link_spheres, attachment_indices, cargo_ranges):
    """Check every robot link, including fingers, over linear trajectory segments.

    The SDK excludes the grasped container from finger self-collision. Cargo
    must not inherit that permission. Input spheres are restored kinematics in
    the robot base frame, before any contact masks are applied.
    """
    import numpy as np

    spheres = np.asarray(link_spheres, dtype=float)
    indices = np.asarray(attachment_indices, dtype=int).reshape(-1)
    if spheres.ndim != 4 or spheres.shape[-1] != 4 or not np.isfinite(spheres).all():
        raise ValueError("invalid restored link spheres")
    robot_indices = np.setdiff1d(np.arange(spheres.shape[2]), indices)
    if not len(robot_indices):
        raise ValueError("cargo check requires robot collision spheres")
    best = None
    for cargo in cargo_ranges:
        start, count = cargo["start"], cargo["count"]
        if type(start) is not int or type(count) is not int or start < 0 or count <= 0:
            raise ValueError("invalid carried sphere range")
        selected = indices[start : start + count]
        if len(selected) != count:
            raise ValueError("carried sphere range exceeds attachment capacity")
        a = spheres[:, :, selected]
        b = spheres[:, :, robot_indices]
        delta = a[:, :, :, None, :3] - b[:, :, None, :, :3]
        radius = a[:, :, :, None, 3] + b[:, :, None, :, 3]
        active = (a[:, :, :, None, 3] > 0) & (b[:, :, None, :, 3] > 0)
        clearance = np.where(active, np.linalg.norm(delta, axis=-1) - radius, np.inf)
        k = np.unravel_index(np.argmin(clearance), clearance.shape)
        value = float(clearance[k])
        step, own, robot = k[1:]
        if delta.shape[1] > 1:
            d0, motion = delta[:, :-1], delta[:, 1:] - delta[:, :-1]
            length2 = np.sum(motion * motion, axis=-1)
            fraction = np.clip(-np.sum(d0 * motion, axis=-1) / np.maximum(length2, 1e-30), 0, 1)
            near = d0 + fraction[..., None] * motion
            swept = np.where(
                active[:, :-1] & active[:, 1:],
                np.linalg.norm(near, axis=-1) - np.maximum(radius[:, :-1], radius[:, 1:]),
                np.inf,
            )
            j = np.unravel_index(np.argmin(swept), swept.shape)
            if float(swept[j]) < value:
                value = float(swept[j])
                step, own, robot = j[1:]
        row = dict(
            entity_id=cargo["entity_id"],
            clearance_m=value,
            trajectory_step=int(step),
            cargo_sphere_index=int(selected[own]),
            robot_sphere_index=int(robot_indices[robot]),
        )
        if best is None or value < best["clearance_m"]:
            best = row
    return best


def linear_speed_timing(points, interval_s, speed_m_s):
    """Uniform slowdown preserves the validated path and its acceleration profile."""
    if len(points) < 2 or interval_s <= 0 or not isfinite(speed_m_s) or speed_m_s <= 0:
        raise ValueError("invalid speed-limited trajectory")
    peak = max(
        sqrt(sum((a - b) ** 2 for a, b in zip(first, second))) / interval_s
        for first, second in zip(points, points[1:])
    )
    return dict(
        requested_speed_m_s=speed_m_s,
        native_peak_speed_m_s=peak,
        minimum_time_scale=max(1.0, peak / speed_m_s),
    )


def _box_spheres(lower, upper, max_radius=None, *, min_cells=None, compact=False):
    """Cover each cell completely without inflating long, thin parts into large balls."""
    if min_cells is None:
        min_cells = 1 if max_radius and compact else 2
    if type(min_cells) is not int or min_cells not in (1, 2):
        raise ValueError("attachment min_cells must be 1 or 2")
    center = [(a + b) / 2 for a, b in zip(lower, upper)]
    half = [(b - a) / 2 for a, b in zip(lower, upper)]
    spacing = max(0.02, 2 * max_radius) if max_radius else 0.02
    counts = [max(min_cells, ceil(2 * v / spacing)) for v in half]
    while max_radius and sqrt(sum((v / n) ** 2 for v, n in zip(half, counts))) > max_radius + 1e-10:
        axis = max(range(3), key=lambda i: (round(half[i] / counts[i], 7), half[i]))
        counts[axis] += 1
    radius = sqrt(sum((v / n) ** 2 for v, n in zip(half, counts)))
    return [
        [
            *(center[i] + (2 * index[i] + 1 - counts[i]) * half[i] / counts[i] for i in range(3)),
            radius,
        ]
        for index in product(*(range(n) for n in counts))
    ]


def _convex_mesh_spheres(vertices, max_radius, *, min_cells=None, compact=False):
    """Cover the convex hull while discarding grid cells proven outside it.

    Each retained sphere encloses a whole grid cell. A cell is discarded only
    if its minimum signed distance to a hull plane is positive, so this cannot
    remove any part of the collider's convex hull.
    """
    import numpy as np
    from scipy.spatial import ConvexHull

    if type(max_radius) not in (int, float) or not isfinite(max_radius) or max_radius <= 0:
        raise ValueError("convex mesh cover requires a positive finite mesh_attachment_radius_m")
    points = np.asarray(vertices, dtype=float)
    hull = ConvexHull(points)
    lower, upper = points.min(axis=0), points.max(axis=0)
    spheres = np.asarray(
        _box_spheres(lower, upper, max_radius, min_cells=min_cells, compact=compact)
    )
    counts = np.array([len(np.unique(spheres[:, axis])) for axis in range(3)])
    cell_half = (upper - lower) / (2 * counts)
    normals, offsets = hull.equations[:, :3], hull.equations[:, 3]
    minimum_distance = spheres[:, :3] @ normals.T + offsets - np.abs(normals) @ cell_half
    return spheres[np.all(minimum_distance <= 1e-9, axis=1)].tolist()


def _simplified_convex_spheres(
    vertices, max_radius=None, *, bottom=None, padding=None, min_cells=None, compact=False
):
    """Prune outside-hull cells and refine only bottom-margin-violating Z-slices."""
    import numpy as np
    from scipy.spatial import ConvexHull

    pts = np.asarray(vertices, dtype=float)
    lower, upper = pts.min(axis=0), pts.max(axis=0)
    if len(pts) < 4:
        return _box_spheres(
            lower.tolist(),
            upper.tolist(),
            max_radius=max_radius,
            min_cells=min_cells,
            compact=compact,
        )
    hull = ConvexHull(pts, qhull_options="QJ")
    normals, offsets = hull.equations[:, :3], hull.equations[:, 3]

    def _box_prune(lo, hi, r, *, mc=1, cp=True):
        raw = np.asarray(
            _box_spheres(lo.tolist(), hi.tolist(), max_radius=r, min_cells=mc, compact=cp)
        )
        cnt = np.array([len(np.unique(raw[:, axis])) for axis in range(3)])
        ch = (hi - lo) / (2 * cnt)
        md = raw[:, :3] @ normals.T + offsets - np.abs(normals) @ ch
        return raw[np.all(md <= 1e-9, axis=1)], ch

    kept, cell_half = _box_prune(lower, upper, max_radius, mc=min_cells, cp=compact)
    if padding is None or bottom is None:
        return kept.tolist()
    cells = [
        (s, np.maximum(lower, s[:3] - cell_half), np.minimum(upper, s[:3] + cell_half))
        for s in kept
    ]
    out = []
    for pass_idx in range(3):
        next_cells = []
        for s, clo, chi in cells:
            if s[2] - s[3] >= bottom - padding - 1e-12:
                out.append(s.tolist())
            else:
                hz = 0.5 * float(chi[2] - clo[2])
                if pass_idx < 2 and hz > padding:
                    z_mid = float(clo[2]) + min(hz, padding)
                    slices = [
                        (clo, np.array([chi[0], chi[1], z_mid])),
                        (np.array([clo[0], clo[1], z_mid]), chi),
                    ]
                else:
                    slices = [(clo, chi)]
                for slo, shi in slices:
                    shz = 0.5 * float(shi[2] - slo[2])
                    lim = max(1e-4, shz + padding + max(0.0, float(slo[2]) - bottom) - 1e-6)
                    eff_r = min(max_radius, lim) if max_radius else lim
                    sub, sch = _box_prune(slo, shi, eff_r, mc=1, cp=True)
                    for ss in sub:
                        if pass_idx == 2 or ss[2] - ss[3] >= bottom - padding - 1e-12:
                            out.append(ss.tolist())
                        else:
                            next_cells.append(
                                (ss, np.maximum(slo, ss[:3] - sch), np.minimum(shi, ss[:3] + sch))
                            )
        cells = next_cells
        if not cells:
            break
    return out


def _cube_spheres(transform, half, thin_radius=0.006, *, compact=False):
    """Conservatively cover cubes; assets may trade thin-wall inflation for fewer spheres."""
    if (
        type(thin_radius) not in (int, float)
        or not isfinite(thin_radius)
        or not 0 < thin_radius <= 0.03
    ):
        raise ValueError("thin_attachment_radius_m must be finite and in (0, .03]")
    from pxr import Gf

    axes = [transform.TransformDir(Gf.Vec3d(*(int(j == i) for j in range(3)))) for i in range(3)]
    scales = [axis.GetLength() for axis in axes]
    if not all(scales) or any(
        abs(sum(axes[i][k] * axes[j][k] for k in range(3))) > 1e-8 * scales[i] * scales[j]
        for i, j in ((0, 1), (0, 2), (1, 2))
    ):
        vertices = [
            transform.Transform(Gf.Vec3d(*point)) for point in product((-half, half), repeat=3)
        ]
        return _box_spheres(
            [min(p[i] for p in vertices) for i in range(3)],
            [max(p[i] for p in vertices) for i in range(3)],
        )
    extent = [half * scale for scale in scales]
    spheres = _box_spheres(
        [-v for v in extent],
        extent,
        max_radius=thin_radius if min(extent) <= 0.006 else None,
        compact=compact,
    )
    return [
        [*transform.Transform(Gf.Vec3d(*(sphere[i] / scales[i] for i in range(3)))), sphere[3]]
        for sphere in spheres
    ]


def _swept_mesh(vertices, triangles, displacement):
    import numpy as np

    unique, indices, points = {}, [], []
    for vertex in vertices:
        key = tuple(round(v, 12) for v in vertex)
        if key not in unique:
            unique[key] = len(points)
            points.append(vertex)
        indices.append(unique[key])
    triangles = [tuple(indices[i] for i in face) for face in triangles]
    triangles = [face for face in triangles if len(set(face)) == 3]
    points = np.asarray(points, dtype=float)
    faces = np.asarray(triangles, dtype=int)
    normals = np.cross(
        points[faces[:, 1]] - points[faces[:, 0]],
        points[faces[:, 2]] - points[faces[:, 0]],
    )
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-15
    if not np.all(
        np.einsum(
            "ijk,jk->ij",
            points[:, None, :] - points[faces[valid, 0]],
            normals[valid] / lengths[valid, None],
        )
        <= 1e-7
    ):
        raise ValueError("linear sweep requires convex collider geometry")
    leading = normals @ displacement > 0
    count, edges, swept_faces = len(points), {}, []
    for face, front in zip(triangles, leading, strict=True):
        swept_faces.append(tuple(i + count if front else i for i in face))
        for a, b in zip(face, (*face[1:], face[0]), strict=True):
            edges.setdefault(tuple(sorted((a, b))), []).append((front, a, b))
    for adjacent in edges.values():
        if len(adjacent) != 2:
            raise ValueError("linear sweep requires closed collider geometry")
        if adjacent[0][0] != adjacent[1][0]:
            _, a, b = next(edge for edge in adjacent if edge[0])
            swept_faces.extend(((a, b, b + count), (a, b + count, a + count)))
    swept_points = np.concatenate((points, points + displacement))
    return "".join(f"v {x} {y} {z}\n" for x, y, z in swept_points) + "".join(
        f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in swept_faces
    )


def _validate_collision_padding(padding):
    if not isinstance(padding, dict) or any(
        not isinstance(link, str)
        or not link.strip()
        or type(value) not in (int, float)
        or not isfinite(value)
        or value < 0
        for link, value in padding.items()
    ):
        raise ValueError(
            "collision_sphere_padding_m must map link names to finite nonnegative metres"
        )


def _apply_collision_padding(kinematics, padding):
    """Add conservative planning clearance without changing physical colliders."""
    _validate_collision_padding(padding)
    if not padding:
        return
    links = set(kinematics["collision_link_names"])
    if set(padding) - links:
        raise ValueError(f"unknown collision padding links: {sorted(set(padding) - links)}")
    old = kinematics.get("collision_sphere_buffer", 0.0)
    buffers = dict(old) if isinstance(old, dict) else {link: old for link in links}
    for link, value in padding.items():
        buffers[link] = buffers.get(link, 0.0) + value
    kinematics["collision_sphere_buffer"] = buffers


def validate_motion_config(config, *, require_device=True):
    keys = {
        "python",
        "cache_dir",
        "device",
        "interpolation_dt_s",
        "ik_seeds",
        "trajectory_seeds",
        "max_attempts",
        "startup_timeout_s",
        "goal_timeout_s",
        "max_start_error_rad",
        "settle_error_rad",
        "gripper_settle_s",
        "attachment_spheres",
    }
    if set(config) - {
        "trajectory_iterations",
        "trajectory_time_scale",
        "pose_position_tolerance_m",
        "pose_orientation_tolerance_rad",
        "compact_attachment_cover",
        "path_pose_cost_scale",
        "guarded_pose_local_ik",
        "guarded_pose_max_joint_delta_rad",
        "expert_velocity_feedforward",
        "expert_measured_settle",
        "nearby_ik",
        "collision_sphere_padding_m",
        "fixed_point_tcp_cost_scale",
    } != keys or not (
        config["device"] is None
        and not require_device
        or isinstance(config["device"], str)
        and re.fullmatch(r"cuda:\d+", config["device"])
    ):
        raise ValueError("invalid cuRobo configuration fields or device")
    if type(config.get("expert_velocity_feedforward", False)) is not bool:
        raise ValueError("robot.motion.expert_velocity_feedforward must be boolean")
    if type(config.get("expert_measured_settle", False)) is not bool:
        raise ValueError("robot.motion.expert_measured_settle must be boolean")
    if type(config.get("nearby_ik", False)) is not bool:
        raise ValueError("robot.motion.nearby_ik must be boolean")
    _validate_collision_padding(config.get("collision_sphere_padding_m", {}))
    if type(config.get("compact_attachment_cover", False)) is not bool:
        raise ValueError("robot.motion.compact_attachment_cover must be boolean")
    if type(config.get("guarded_pose_local_ik", False)) is not bool:
        raise ValueError("robot.motion.guarded_pose_local_ik must be boolean")
    joint_delta = config.get("guarded_pose_max_joint_delta_rad", 1.0)
    if (
        type(joint_delta) not in (int, float)
        or not isfinite(joint_delta)
        or not 0 < joint_delta <= pi
    ):
        raise ValueError(
            "robot.motion.guarded_pose_max_joint_delta_rad must be finite and in (0, pi]"
        )
    scale = config.get("trajectory_time_scale", 1.0)
    if type(scale) not in (int, float) or not isfinite(scale) or scale < 1:
        raise ValueError("robot.motion.trajectory_time_scale must be finite and >= 1")
    path_scale = config.get("path_pose_cost_scale", 1.0)
    if (
        type(path_scale) not in (int, float)
        or not isfinite(path_scale)
        or not 1 <= path_scale <= 1000
    ):
        raise ValueError("robot.motion.path_pose_cost_scale must be finite and in [1, 1000]")
    tcp_scale = config.get("fixed_point_tcp_cost_scale", 0.0)
    if type(tcp_scale) not in (int, float) or not isfinite(tcp_scale) or not 0 <= tcp_scale <= 1000:
        raise ValueError("robot.motion.fixed_point_tcp_cost_scale must be finite and in [0, 1000]")
    iterations = config.get("trajectory_iterations", 100)
    if type(iterations) is not int or iterations < 25 or iterations % 25:
        raise ValueError("robot.motion.trajectory_iterations must be a positive multiple of 25")
    for key in keys - {"python", "cache_dir", "device"}:
        value = config[key]
        if type(value) not in (int, float) or not isfinite(value) or value <= 0:
            raise ValueError(f"invalid robot.motion.{key}")
    for key in ("ik_seeds", "trajectory_seeds", "max_attempts", "attachment_spheres"):
        if type(config[key]) is not int:
            raise ValueError(f"robot.motion.{key} must be an integer")
    for key in ("pose_position_tolerance_m", "pose_orientation_tolerance_rad"):
        if key in config and (
            type(config[key]) not in (int, float) or not isfinite(config[key]) or config[key] <= 0
        ):
            raise ValueError(f"robot.motion.{key} must be positive and finite")
    for key in ("python", "cache_dir"):
        if config[key] is not None and (
            not isinstance(config[key], str) or not config[key].strip()
        ):
            raise ValueError(f"robot.motion.{key} must be a path")


class ProcessPlanner:
    """JSON worker with bounded queues; submit/poll never wait for CUDA planning."""

    # Native planning retains separately bounded planning and execution phases.
    split_phase_timeouts = True

    def __init__(self, config, robot, output_dir, *, parallel=False):
        import queue

        self.config, self.robot = dict(config), robot
        self.parallel = parallel
        self.output_dir = Path(output_dir)
        self.process = None
        self.metadata = {}
        self.log = None
        self.requests, self.replies = queue.Queue(1), queue.Queue(8)
        self.closed = False
        self.error = None
        self.threads = []
        self.trace = None
        self._receipts = {}
        self.completion_receipt = None

    worker_kind = "planner"

    def start(self, scene=None, current=None):
        import os
        import subprocess
        import threading
        import time
        from queue import Empty

        if self.process is not None or self.closed:
            raise RuntimeError("planner cannot start twice")
        if not self.config.get("python") or not Path(self.config["python"]).is_file():
            raise FileNotFoundError("robot.motion.python must name the existing cuRobo interpreter")
        cache = self.config.get("cache_dir") or str(self.output_dir / "planner-cache")
        self.config["cache_dir"] = cache
        if not cache or not str(Path(cache).resolve()).isascii():
            raise ValueError("robot.motion.cache_dir must be an ASCII directory")

        from rbench.runtime.resources import compiler_environment, temporary_paths

        environment = compiler_environment(os.environ)
        split_assignment = environment.get("RBENCH_PLANNER_GPU_ASSIGNMENT")
        if split_assignment:
            assigned = json.loads(Path(split_assignment).read_text())
            environment["CUDA_VISIBLE_DEVICES"] = str(assigned["physical_index"])
            environment["RBENCH_GPU_ASSIGNMENT"] = split_assignment
            if self.config["device"] != "cuda:0":
                raise ValueError("split planner must use logical cuda:0")
        if environment.get("RBENCH_PLANNER_TRACE") == "1":
            from rbench.motion.planner_trace import PlannerTrace

            trace_root = self.output_dir / "planner-trace"
            trace_root.mkdir(exist_ok=False)
            self.trace = PlannerTrace(trace_root, "client")
            environment["RBENCH_PLANNER_TRACE_DIR"] = str(trace_root.resolve())
        else:
            environment.pop("RBENCH_PLANNER_TRACE_DIR", None)
        self.log = (self.output_dir / "planner.log").open("w", encoding="utf-8")
        environment["PYTHONUNBUFFERED"] = "1"
        (self.output_dir / "planner-environment.json").write_text(
            json.dumps(temporary_paths(environment), indent=2) + "\n", encoding="utf-8"
        )
        if self.parallel:
            environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        environment["PYTHONPATH"] = (
            str(Path(__file__).resolve().parents[2])
            + os.pathsep
            + environment.get("PYTHONPATH", "")
        )
        # cuRobo geometry kernels still use implicit CUDA 0; mask only the new worker.
        ordinal = int(self.config["device"].split(":")[-1]) if ":" in self.config["device"] else 0
        visible = environment.get("CUDA_VISIBLE_DEVICES")
        environment["CUDA_VISIBLE_DEVICES"] = (
            str(ordinal) if visible is None else visible.split(",")[ordinal].strip()
        )
        worker_config = {**self.config, "device": "cuda:0"}
        self.process = subprocess.Popen(
            # -m normally prepends cwd ahead of PYTHONPATH. A caller launched
            # from a different checkout would then load that checkout's worker
            # instead of the package that owns this transport. Python >=3.11
            # safe-path mode honors our explicit package root without changing
            # cwd (and therefore without reinterpreting relative cache paths).
            [self.config["python"], "-P", "-m", "rbench.motion.curobo"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            encoding="utf-8",
            env=environment,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self.threads = [
            threading.Thread(target=self._write, daemon=True),
            threading.Thread(target=self._read, daemon=True),
        ]
        for thread in self.threads:
            thread.start()
        self.requests.put_nowait(
            {
                "type": "initialize",
                "worker_kind": self.worker_kind,
                "parallel": self.parallel,
                "config": worker_config,
                "robot": self.robot,
                "scene": scene,
                "identity": getattr(self, "request_identity", None),
                "current": current,
            }
        )
        deadline = time.monotonic() + self.config["startup_timeout_s"]
        while time.monotonic() < deadline:
            self._check()
            try:
                reply = self.replies.get(timeout=0.05)
            except Empty:
                continue
            if reply.get("type") != "ready":
                raise RuntimeError(reply.get("error", "planner initialization failed"))
            self.metadata = {**reply["metadata"], "requested_device": self.config["device"]}
            return
        raise TimeoutError("planner startup timeout")

    def warm_world(self, scene):
        import time
        from queue import Empty

        if scene is None or not scene.get("world"):
            return
        self._check()
        self.requests.put_nowait({"type": "warm_world", "scene": scene})
        deadline = time.monotonic() + self.config["startup_timeout_s"]
        while time.monotonic() < deadline:
            self._check()
            try:
                reply = self.replies.get(timeout=0.05)
            except Empty:
                continue
            if reply.get("type") != "warmed":
                raise RuntimeError(reply.get("error", "planner world warmup failed"))
            return
        raise TimeoutError("planner world warmup timeout")

    def _check(self):
        if (
            self.error
            or self.closed
            or (self.process is not None and self.process.poll() is not None)
        ):
            raise RuntimeError(self.error or "planner process unavailable")

    def _write(self):
        from queue import Empty

        try:
            while True:
                try:
                    packet = self.requests.get(timeout=0.1)
                except Empty:
                    continue
                if packet is None:
                    self.process.stdin.close()
                    return
                wire = json.dumps(packet, allow_nan=False) + "\n"
                trace = getattr(self, "trace", None)
                if trace:
                    trace.packet("send", wire)
                self.process.stdin.write(wire)
                self.process.stdin.flush()
                if trace:
                    trace.event("flushed", command_id=packet.get("command_id"))
        except Exception as error:
            self.error = str(error)
        finally:
            if not self.process.stdin.closed:
                self.process.stdin.close()

    def _read(self):
        from queue import Full

        try:
            for line in self.process.stdout:
                if not line.startswith("RBENCH_REPLY "):
                    self.log.write(line)
                    continue
                try:
                    trace = getattr(self, "trace", None)
                    if trace:
                        trace.packet("received", line.removeprefix("RBENCH_REPLY "))
                    reply = json.loads(line.removeprefix("RBENCH_REPLY "))
                    receipt = self._receipts.pop(reply.get("command_id"), None)
                    if receipt is not None:
                        receipt.set_result(monotonic())
                    self.replies.put_nowait(reply)
                except Full:
                    raise RuntimeError("planner reply queue full") from None
        except Exception as error:
            self.error = str(error)

    def _submit_with_receipt(self, packet):
        # Install before publishing: a fast local worker may reply immediately.
        command_id = packet["command_id"]
        receipt = Future()
        self._receipts[command_id] = receipt
        try:
            self.requests.put_nowait(packet)
        except Exception:
            self._receipts.pop(command_id, None)
            raise
        self.completion_receipt = receipt
        return receipt

    def submit(self, command_id, goal, current, scene, *, robot=None):
        from dataclasses import asdict

        from rbench.motion.types import EEGoal, JointGoal

        self._check()
        if not isinstance(goal, (EEGoal, JointGoal)):
            raise ValueError("planner accepts EE or qpos goals")
        trace = getattr(self, "trace", None)
        if trace:
            trace.event("submitted", command_id=command_id)
        return self._submit_with_receipt(
            {
                "command_id": command_id,
                "kind": "ee" if isinstance(goal, EEGoal) else "qpos",
                "robot": robot,
                "goal": asdict(goal),
                "current_positions_rad": list(current),
                "scene": scene,
                "identity": getattr(self, "request_identity", None),
            }
        )

    def poll(self):
        from queue import Empty

        self._check()
        try:
            return self.replies.get_nowait()
        except Empty:
            return None

    def close(self):
        if self.closed:
            return
        self.closed = True
        import subprocess

        try:
            if self.process is not None:
                if self.process.poll() is None:
                    # Prefer EOF so an active shared-MPS solve can finish normally.
                    self.requests.put(None, timeout=2)
                try:
                    self.process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    # The episode is already stopped. Escalate teardown below
                    # without replacing its result with a graceful-exit timeout.
                    # Failure to reap the process still propagates from finally.
                    self.metadata["shutdown_escalated"] = True
                    trace = getattr(self, "trace", None)
                    if trace:
                        trace.event("shutdown_escalated", reason="graceful_exit_timeout")
        finally:
            try:
                if self.process is not None and self.process.poll() is None:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=5)
            finally:
                if self.process is not None:
                    for stream in (self.process.stdin, self.process.stdout):
                        stream.close()
                for thread in self.threads:
                    thread.join(timeout=2)
                if self.log is not None:
                    self.log.close()


def _model_identity(robot):
    return (
        robot["robot_id"],
        robot["planner_model"],
        tuple(robot["joint_names"]),
        robot["tool_frame"],
    )


class _PooledPlanner:
    def __init__(self, pool, env_id, robot, output_dir):
        from collections import deque
        from copy import deepcopy

        self.pool, self.env_id = pool, env_id
        self.robot, self.output_dir = deepcopy(robot), Path(output_dir)
        self.group = env_id % pool.replicas
        self.closed, self.started, self.error = False, False, None
        self._generation, self._pending = 0, None
        self.completion_receipt = None
        self._replies = deque()

    @property
    def process(self):
        return self.pool._owners[self.group].transport.process

    @property
    def metadata(self):
        owner = self.pool._owners[self.group]
        return {
            **owner.transport.metadata,
            "pool_group": self.group,
            "pool_replicas": self.pool.replicas,
            "env_id": self.env_id,
        }

    def start(self, scene=None, current=None):
        if self.started or self.closed or self.pool.closed:
            raise RuntimeError("pooled planner cannot start twice or after close")
        self.pool._start(self, scene, current)
        self.started = True

    def submit(self, command_id, goal, current, scene):
        from copy import deepcopy
        from time import monotonic
        from types import SimpleNamespace

        from rbench.motion.types import EEGoal, JointGoal

        if self.closed or self.pool.closed or not self.started or self.error:
            raise RuntimeError(self.error or "pooled planner unavailable")
        if self._pending is not None:
            raise RuntimeError("one pending planner request per environment")
        if type(command_id) is not int or not isinstance(goal, (EEGoal, JointGoal)):
            raise ValueError("planner requires an integer command ID and EE/qpos goal")
        if goal.robot_id != self.robot["robot_id"]:
            raise ValueError("planner goal belongs to another robot")
        self._generation += 1
        self._pending = (self._generation, command_id)
        request = SimpleNamespace(
            handle=self,
            token=self._pending,
            goal=deepcopy(goal),
            current=list(current),
            scene=deepcopy(scene),
            queued_s=monotonic(),
        )
        self.pool._waiting.append(request)
        self.pool._record("queued", request)

    def poll(self):
        if self.closed or not self.pool._release or not self._replies:
            return None
        reply = self._replies.popleft()
        self.last_reply = reply
        self._pending = None
        return reply

    def cancel(self, command_id=None):
        from collections import deque

        if self._pending is None or (command_id is not None and self._pending[1] != command_id):
            return
        self._pending = None
        self._replies.clear()
        self.pool._waiting = deque(v for v in self.pool._waiting if v.handle is not self)
        # Let running GPU solves finish naturally; reject results by generation without interrupting the shared CUDA process.

    def close(self):
        if not self.closed:
            self.cancel()
            self.closed = True


class PlannerPool:
    """Simulation-thread scheduler over existing bounded planner transports.

    Each environment owns a handle and at most one current request; cancelled GPU
    work drains naturally. Call service once per physics tick, then poll handles.
    A worker failure affects its assigned environments while other owners continue.
    """

    def __init__(self, config, *, replicas, profile=False, parallel=True):
        from collections import deque
        from copy import deepcopy

        if type(replicas) is not int or replicas < 1:
            raise ValueError("planner replicas must be a positive integer")
        self.config, self.replicas = deepcopy(config), replicas
        self.parallel = parallel
        self.closed, self._release = False, True
        self._identity = None
        self._handles, self._owners = {}, {}
        self._waiting, self._errors = deque(), []
        self.records = [] if profile else None

    def handle(self, env_id, robot, output_dir):
        if self.closed or type(env_id) is not int or env_id < 0 or env_id in self._handles:
            raise ValueError("planner environment ID must be unique and nonnegative")
        identity = _model_identity(robot)
        if self._identity is not None and identity != self._identity:
            raise ValueError("shared planner pool requires homogeneous robot models")
        self._identity = identity
        handle = _PooledPlanner(self, env_id, robot, output_dir)
        self._handles[env_id] = handle
        return handle

    def _start(self, handle, scene, current):
        from types import SimpleNamespace

        if handle.group not in self._owners:
            transport = ProcessPlanner(
                self.config, handle.robot, handle.output_dir, parallel=self.parallel
            )
            owner = SimpleNamespace(transport=transport, active=None, serial=0, error=None)
            self._owners[handle.group] = owner
            transport.start(scene, current)
        elif self._owners[handle.group].error:
            raise RuntimeError(self._owners[handle.group].error)
        elif scene is not None and hasattr(self._owners[handle.group].transport, "warm_world"):
            self._owners[handle.group].transport.warm_world(scene)

    def _record(self, kind, request, **values):
        from time import monotonic

        if self.records is not None:
            self.records.append(
                {
                    "type": kind,
                    "env_id": request.handle.env_id,
                    "command_id": request.token[1],
                    "wall_s": monotonic(),
                    "scene_sim_time_s": request.scene.get("sim_time_s"),
                    **values,
                }
            )

    def _fail_owner(self, group, error):
        from collections import deque

        owner = self._owners[group]
        if owner.error:
            return
        owner.error, owner.active = str(error), None
        for handle in self._handles.values():
            if handle.group == group and not handle.closed:
                handle.error, handle._pending = owner.error, None
                handle._replies.clear()
                self._errors.append((handle.env_id, owner.error))
        self._waiting = deque(v for v in self._waiting if v.handle.group != group)

    def service(self, *, release=True, can_dispatch=True, max_active=None):
        from time import monotonic

        if self.closed:
            return []
        self._release = release
        ticks = getattr(self, "_service_ticks", 0) + 1
        self._service_ticks = ticks
        for group, owner in self._owners.items():
            if owner.error:
                continue
            if owner.active is None and (ticks & 15) != 1:
                continue
            try:
                owner.transport._check()
                reply = owner.transport.poll() if owner.active is not None else None
                if reply is not None:
                    request = owner.active
                    if (
                        request is None
                        or type(reply.get("command_id")) is not int
                        or reply["command_id"] != owner.serial
                    ):
                        raise RuntimeError("planner worker returned unknown or stale wire ID")
                    owner.active = None
                    self._last_completed_s = monotonic()
                    self._record("completed", request, started_s=request.started_s)
                    handle = request.handle
                    if not handle.closed and handle._pending == request.token:
                        handle._replies.append(
                            {
                                **reply,
                                "command_id": request.token[1],
                                "planner_queued_s": request.queued_s,
                                "planner_started_s": request.started_s,
                                "planner_returned_s": monotonic(),
                            }
                        )
            except (RuntimeError, OSError, ValueError) as exc:
                self._fail_owner(group, exc)
        # Busy models do not block other models; submit one request per model without waiting for the whole batch.
        ordered_waiting = sorted(
            self._waiting,
            key=lambda r: (
                0
                if isinstance(r.scene, dict) and (r.scene.get("attachment") or {}).get("entity_id")
                else 1
            ),
        )
        for request in ordered_waiting:
            handle = request.handle
            if handle.closed or handle._pending != request.token:
                self._waiting.remove(request)
                continue
            if not can_dispatch:
                continue
            if max_active is not None:
                if sum(v.active is not None for v in self._owners.values()) >= max_active:
                    break
            owner = self._owners[handle.group]
            if owner.error or owner.active is not None:
                continue
            self._waiting.remove(request)
            owner.serial += 1
            request.started_s = monotonic()
            try:
                scene_payload = (
                    {**request.scene, "_env_command_id": request.token[1]}
                    if isinstance(request.scene, dict)
                    else request.scene
                )
                handle.completion_receipt = owner.transport.submit(
                    owner.serial, request.goal, request.current, scene_payload, robot=handle.robot
                )
            except (RuntimeError, OSError, ValueError) as exc:
                self._fail_owner(handle.group, exc)
                continue
            owner.active = request
            self._record(
                "started",
                request,
                active_count=sum(v.active is not None for v in self._owners.values()),
            )
        errors, self._errors = self._errors, []
        return errors

    @property
    def metadata(self):
        return {
            "replicas": len(self._owners),
            "requested_replicas": self.replicas,
            "workers": {
                str(group): {
                    "pid": getattr(owner.transport.process, "pid", None),
                    "metadata": owner.transport.metadata,
                    "error": owner.error,
                }
                for group, owner in self._owners.items()
            },
        }

    def close(self):
        if self.closed:
            return
        self.closed = True
        for handle in self._handles.values():
            handle.close()
        self._waiting.clear()
        errors = []
        for owner in self._owners.values():
            try:
                owner.transport.close()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("planner pool cleanup failed", errors)


class ProcessIK(ProcessPlanner):
    """Independent pose-to-joints worker using the existing process transport."""

    worker_kind = "ik"

    def start(self, *, current):
        from copy import deepcopy

        self._initial_robot = deepcopy(self.robot)
        super().start(current=current)

    def submit(self, command_id, goal, current):
        from rbench.motion.types import EEGoal

        if not isinstance(goal, EEGoal):
            raise ValueError("IK accepts EE goals")
        if goal.robot_id != self.robot["robot_id"] or goal.tool_frame != self.robot["tool_frame"]:
            raise ValueError("IK goal must use the configured robot and TCP")
        self._check()
        from copy import deepcopy

        # EEGoal and Pose are frozen and own tuples; do not recursively copy their scalars.
        packet = dict(
            command_id=command_id,
            goal={**vars(goal), "pose": dict(vars(goal.pose))},
            current_positions_rad=list(current),
        )
        # The worker already owns its startup robot; retain per-request overrides when it changes.
        if self.robot != getattr(self, "_initial_robot", None):
            packet["robot"] = deepcopy(self.robot)
        return self._submit_with_receipt(packet)


class IKBackend:
    def __init__(self, config, robot):
        import curobo.runtime as runtime
        import torch
        import warp as wp
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        from curobo.types import DeviceCfg, GoalToolPose, JointState
        from curobo.types import Pose as SDKPose

        selected_device = torch.device(config["device"])
        torch.cuda.set_device(selected_device)
        self.torch, self.robot = torch, robot
        self.GoalToolPose, self.JointState, self.SDKPose = GoalToolPose, JointState, SDKPose
        self.device = DeviceCfg(device=torch.device(config["device"]))
        if config.get("cache_dir"):
            cache = Path(config["cache_dir"])
            runtime.cache_dir = str(cache / "curobo")
            wp.config.kernel_cache_dir = str(cache / "warp")
        self.model = _load_robot_model(robot["planner_model"])
        self.locked_positions = _validated_locked_joints(
            self.model, robot, robot.get("locked_joints")
        )
        self.model["robot_cfg"]["kinematics"]["lock_joints"] = self.locked_positions
        self.solver = InverseKinematics(
            InverseKinematicsCfg.create(
                robot=self.model,
                device_cfg=self.device,
                num_seeds=config["ik_seeds"],
                self_collision_check=True,
                use_cuda_graph=True,
            )
        )
        if robot["tool_frame"] not in self.solver.tool_frames:
            raise ValueError("IK model does not expose the configured native TCP")
        self.metadata = {
            "backend": "curobo_ik",
            "self_collision_check": True,
            "world_collision_check": False,
            "path_planning": False,
            "use_cuda_graph": True,
            "tool_frame": robot["tool_frame"],
            "device": config["device"],
        }

    def _update_locked_joints(self, robot):
        """Update hand geometry before solving, without rebuilding the IK solver."""
        from copy import deepcopy

        from curobo.kinematics import KinematicsCfg

        values = _validated_locked_joints(self.model, robot, robot.get("locked_joints"))
        if values == self.locked_positions:
            return
        model = deepcopy(self.model)
        model["robot_cfg"]["kinematics"]["lock_joints"] = values
        config = KinematicsCfg.from_data_dict(model, device_cfg=self.device)
        parameters = self.solver.kinematics.kinematics_config.clone()
        parameters.fixed_transforms.copy_(config.kinematics_config.fixed_transforms)
        parameters.lock_jointstate = config.kinematics_config.lock_jointstate
        models = {id(self.solver.kinematics): self.solver.kinematics}
        for rollout in self.solver.core.get_all_rollout_instances():
            kinematics = rollout.transition_model.robot_model
            models[id(kinematics)] = kinematics
        seed_solver = getattr(self.solver, "seed_ik_solver", None)
        for name in ("_robot_model", "_aux_robot_model"):
            kinematics = getattr(seed_solver, name, None)
            if kinematics is not None:
                models[id(kinematics)] = kinematics
        for kinematics in models.values():
            kinematics.update_kinematics_config(parameters)
        self.locked_positions = values

    def joints(self, positions):
        return self.JointState.from_position(
            self.torch.tensor([positions], device=self.device.device, dtype=self.device.dtype),
            joint_names=self.robot["joint_names"],
        ).reorder(self.solver.kinematics.joint_names)

    def solve(self, packet):
        if packet.get("kind", "ee") != "ee":
            raise ValueError("IK accepts only EE requests")
        robot = packet.get("robot", self.robot)
        if _model_identity(robot) != _model_identity(self.robot):
            raise ValueError("IK request changed the initialized robot model")
        self._update_locked_joints(robot)
        local = Pose(**packet["goal"]["pose"]).relative_to(Pose(**robot["base_pose"]))
        pose = self.SDKPose(
            position=self.torch.tensor(
                [local.position_m], device=self.device.device, dtype=self.device.dtype
            ),
            quaternion=self.torch.tensor(
                [local.orientation_wxyz], device=self.device.device, dtype=self.device.dtype
            ),
        )
        result = self.solver.solve_pose(
            self.GoalToolPose.from_poses({self.robot["tool_frame"]: pose}, num_goalset=1),
            current_state=self.joints(packet["current_positions_rad"]),
            return_seeds=1,
        )
        if not bool(result.success.reshape(-1)[0].item()):
            return {
                "success": False,
                "error": "IK target has no accepted solution",
                "error_code": "ik_no_solution",
            }
        solution = result.js_solution.reorder(self.robot["joint_names"])
        return {
            "success": True,
            "joint_names": self.robot["joint_names"],
            "positions_rad": solution.position.reshape(-1, len(self.robot["joint_names"]))[0]
            .cpu()
            .tolist(),
        }

    def warm(self, positions):
        local = self.solver.compute_kinematics(self.joints(positions)).tool_poses.get_link_pose(
            self.robot["tool_frame"]
        )
        world = Pose(**self.robot["base_pose"]).compose(
            Pose(
                local.position.reshape(-1, 3)[0].cpu().tolist(),
                local.quaternion.reshape(-1, 4)[0].cpu().tolist(),
            )
        )
        result = self.solve(
            {
                "goal": {
                    "pose": {
                        "position_m": world.position_m,
                        "orientation_wxyz": world.orientation_wxyz,
                    }
                },
                "current_positions_rad": positions,
            }
        )
        if not result["success"]:
            raise RuntimeError("IK warmup failed at initial joint state")

    def close(self):
        self.solver = None


class CuroboBackend:
    def __init__(self, config, robots, *, initial_scene=None, parallel=False):
        import os
        from copy import deepcopy

        import torch

        selected_device = torch.device(config["device"])
        torch.cuda.set_device(selected_device)
        from rbench.runtime.gpu_evidence import cuda_identity

        gpu_identity = cuda_identity(torch, config["device"])
        import curobo.runtime as runtime
        import warp as wp

        wp.set_device(str(selected_device))
        import curobo
        from curobo._src.geom.collision.buffer_collision import CollisionBuffer
        from curobo._src.geom.types import SceneCfg
        from curobo._src.util.config_io import join_path, resolve_config
        from curobo.kinematics import KinematicsCfg
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import DeviceCfg, GoalToolPose, JointState, ToolPoseCriteria
        from curobo.types import Pose as CuroboPose

        self.config, self.robots = config, {robot["robot_id"]: robot for robot in robots}
        self.parallel = parallel
        if parallel:
            from curobo._src import runtime as solver_runtime

            # Shared planners change goal shapes after warmup; CUDA 12 supports recapture.
            cuda_major = int((torch.version.cuda or "0").split(".")[0])
            if cuda_major >= 12:
                runtime.cuda_graph_reset = solver_runtime.cuda_graph_reset = True
        self.compact_mesh_cache = parallel and config.get("_compact_mesh_cache", False)
        self.collision_cache = {"cuboid": 256, "mesh": 256}
        if parallel and initial_scene is None:
            raise ValueError("shared planners require the complete initial collision scene")
        if initial_scene is not None:
            normalized = SceneCfg.create(initial_scene["world"]).get_collision_check_world()
            mesh_count = len(normalized.mesh or [])
            cuboid_count = len(normalized.cuboid or [])
            self.collision_cache = {
                "cuboid": max(32, 1 << (cuboid_count + 4).bit_length()),
                "mesh": (
                    mesh_count + 1
                    if self.compact_mesh_cache
                    else max(32, 1 << (mesh_count + 6).bit_length())
                ),
            }
        self.torch, self.SceneCfg, self.CollisionBuffer = torch, SceneCfg, CollisionBuffer
        self.JointState, self.CuroboPose, self.GoalToolPose = JointState, CuroboPose, GoalToolPose
        self.ToolPoseCriteria = ToolPoseCriteria
        self.device = DeviceCfg(device=torch.device(config["device"]))
        cache = Path(config["cache_dir"])
        runtime.cache_dir, wp.config.kernel_cache_dir = str(cache / "curobo"), str(cache / "warp")
        self.planners, self.models, self.locked_positions, self.planner_cache = {}, {}, {}, {}
        self.fixed_tcp_offsets = {}
        self.active_fixed_tcp = {}
        self.planner_family_diagnostics = []
        self.MotionPlanner, self.MotionPlannerCfg = MotionPlanner, MotionPlannerCfg
        self.KinematicsCfg = KinematicsCfg
        try:
            for name, robot in self.robots.items():
                model = _load_robot_model(robot["planner_model"])
                model["robot_cfg"]["kinematics"]["extra_collision_spheres"]["attached_object"] = (
                    config.get("attachment_spheres", 16)
                )
                self.models[name] = deepcopy(model)
                from curobo.content import get_task_configs_path

                transition = resolve_config(
                    join_path(get_task_configs_path(), "trajopt/transition_bspline_trajopt.yml")
                )
                # Short task primitives should not inherit the SDK's 150 ms knot
                # spacing. SDK velocity/acceleration constraints still apply.
                transition["transition_model_cfg"]["dt_traj_params"]["base_dt"] = 0.075
                optimizer = resolve_config(
                    join_path(get_task_configs_path(), "trajopt/lbfgs_bspline_trajopt.yml")
                )
                optimizer["optimizer"]["num_iters"] = config.get("trajectory_iterations", 100)
                ik_optimizer = resolve_config(join_path(get_task_configs_path(), "ik/lbfgs_ik.yml"))
                if config.get("_shared_render_gpu", False):
                    optimizer["optimizer"]["inner_iters"] = min(
                        5, optimizer["optimizer"]["num_iters"]
                    )
                    ik_optimizer["optimizer"]["inner_iters"] = min(
                        4, ik_optimizer["optimizer"].get("num_iters", 100)
                    )
                self.transition, self.optimizer = transition, optimizer
                self.ik_optimizer = ik_optimizer
                # Every reachable bucket must be warm before task time starts.
                # Warming only the minimum and limit left 512-sphere covers
                # compiling inside their first physical lift request.
                for capacity in reversed(self._attachment_capacities()):
                    self._planner_for(name, capacity)
                    if config.get("fixed_point_tcp_cost_scale", 0) > 0:
                        self._planner_for(name, capacity, fixed_tcp=True)
                # Scene warmup and ordinary moves retain the original single-tool family.
                self._planner_for(name, min(self._attachment_capacities()))
        except BaseException:
            self.close()
            raise
        properties = torch.cuda.get_device_properties(selected_device)
        self.metadata = {
            "device_index": torch.cuda.current_device(),
            "device_name": properties.name,
            "cuda_sm_count": getattr(properties, "multi_processor_count", None),
            "cuda_device_uuid": str(getattr(properties, "uuid", "")),
            "parallel_optimizations": parallel,
            "cuda_graph_reset": bool(solver_runtime.cuda_graph_reset) if parallel else False,
            "mps_active_thread_percentage": os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")
            if parallel
            else None,
            "mps_client_priority": os.environ.get("CUDA_MPS_CLIENT_PRIORITY") if parallel else None,
            "collision_cache_capacity": self.collision_cache,
            "unused_attachment_capacity": min(256, config.get("attachment_spheres", 16)),
            "backend": "curobo",
            "version": getattr(curobo, "__version__", "unknown"),
            "device": config["device"],
            "models": {name: robot["planner_model"] for name, robot in self.robots.items()},
            "planner_families": self.planner_family_diagnostics,
        }
        if gpu_identity is not None:
            self.metadata["gpu_identity"] = gpu_identity

    def prewarm_scene(self, scene, positions, robot):
        from dataclasses import asdict
        from time import monotonic

        started = monotonic()
        planner = self.planners[robot["robot_id"]]
        current = self._joints([positions], robot["joint_names"]).reorder(
            planner.kinematics.joint_names
        )
        native = planner.compute_kinematics(current).tool_poses.to_dict()[robot["tool_frame"]]
        local = Pose(
            tuple(native.position.reshape(-1, 3)[0].cpu().tolist()),
            tuple(native.quaternion.reshape(-1, 4)[0].cpu().tolist()),
        )
        target = Pose(**robot["base_pose"]).compose(local)
        value = self.plan(
            {
                "command_id": 0,
                "kind": "ee",
                "goal": {
                    "robot_id": robot["robot_id"],
                    "pose": asdict(target),
                    "tool_frame": robot["tool_frame"],
                },
                "current_positions_rad": positions,
                "scene": scene,
            }
        )
        # Prewarm linear-axis criteria, local joint-branch IK/cspace, and higher
        # attachment-sphere buckets against the actual collision world before task
        # time starts so no CUDA graph recapture stalls shared-GPU rendering.
        capacities = self._attachment_capacities()
        min_cap = min(capacities)
        attach_pose = [*local.position_m, *local.orientation_wxyz]
        attach_pt = [local.position_m[0], local.position_m[1], local.position_m[2] + 0.10, 0.001]
        for cap in capacities:
            warm_scene = {
                **scene,
                "attachment": {
                    "pose": attach_pose,
                    "spheres": [attach_pt] * cap,
                },
            }
            self.plan(
                {
                    "command_id": 0,
                    "kind": "ee",
                    "goal": {
                        "robot_id": robot["robot_id"],
                        "pose": asdict(target),
                        "tool_frame": robot["tool_frame"],
                    },
                    "current_positions_rad": positions,
                    "scene": warm_scene,
                }
            )
            self.plan(
                {
                    "command_id": 0,
                    "kind": "ee",
                    "goal": {
                        "robot_id": robot["robot_id"],
                        "pose": asdict(target),
                        "tool_frame": robot["tool_frame"],
                        "linear_axis": "z",
                    },
                    "current_positions_rad": positions,
                    "scene": warm_scene,
                }
            )
        self.plan(
            {
                "command_id": 0,
                "kind": "ee",
                "goal": {
                    "robot_id": robot["robot_id"],
                    "pose": asdict(target),
                    "tool_frame": robot["tool_frame"],
                    "local_joint_motion_limit_rad": 0.5,
                    "local_cartesian_path_tolerance_m": 0.05,
                },
                "current_positions_rad": positions,
                "scene": scene,
            }
        )
        planner = self._planner_for(robot["robot_id"], min_cap)
        if getattr(planner, "graph_planner", None) is not None:
            warm_goal = self.GoalToolPose.from_poses(
                {robot["tool_frame"]: self._pose([*local.position_m, *local.orientation_wxyz])},
                num_goalset=1,
            )
            planner._plan_pose_single(warm_goal, current, 1, 0)
        for cached_planner in self.planner_cache.values():
            cached_planner.attachment_manager.detach()
            cached_planner.reset_seed()
            if self.config.get("_shared_render_gpu", False):
                self._install_shared_gpu_pacing(cached_planner)
        self._pacing_ready = True
        self.torch.cuda.synchronize(self.device.device)
        planner.reset_seed()
        self.metadata["actual_world_pose_prewarm"] = {
            "success": value["success"],
            "elapsed_s": monotonic() - started,
            "collision_verification": value.get("collision_verification"),
            "error": value.get("error"),
        }

    def _attachment_capacity(self, attachment):
        required = max(2, len(attachment["spheres"])) if attachment else 0
        limit = self.config.get("attachment_spheres", 16)
        if required > limit:
            raise ValueError("attachment cover exceeds configured capacity")
        bucket = 1 << (required - 1).bit_length() if required else 1
        return min(limit, max(256, bucket))

    def _attachment_capacities(self):
        limit = self.config.get("attachment_spheres", 16)
        capacities = [min(256, limit)]
        while capacities[-1] < limit:
            capacities.append(min(limit, capacities[-1] * 2))
        return capacities

    def _bound_collision_queries(self, checker, *, max_elements=None):
        """Keep discrete SDK collision queries within Warp's signed index range."""
        from weakref import proxy

        torch = self.torch
        owner = proxy(checker)
        original = type(checker).get_sphere_distance
        limit = torch.iinfo(torch.int32).max if max_elements is None else max_elements

        def distance(
            scene,
            query_sphere,
            collision_buffer,
            weight,
            activation_distance,
            env_query_idx=None,
            return_loss=False,
        ):
            obstacles = max(1, max((data.max_n for data in scene.get_valid_data()), default=1))
            batches, horizon, spheres_per_pose, _ = query_sphere.shape
            if batches * horizon * spheres_per_pose * obstacles <= limit:
                return original(
                    owner,
                    scene,
                    query_sphere,
                    collision_buffer,
                    weight,
                    activation_distance,
                    env_query_idx,
                    return_loss,
                )

            # The sphere queries are independent. Keep every sample and obstacle.
            group = spheres_per_pose if spheres_per_pose * obstacles <= limit else 1
            spheres = query_sphere.reshape(-1, 1, group, 4)
            costs = collision_buffer.distance.reshape(-1, 1, group)
            gradients = collision_buffer.gradient.reshape(-1, 1, group, 4)
            environments = (
                env_query_idx.repeat_interleave(horizon * spheres_per_pose // group)
                if env_query_idx is not None
                else None
            )
            batch_size = max(1, limit // (group * obstacles))
            outputs = []
            for start in range(0, len(spheres), batch_size):
                stop = start + batch_size
                chunk = spheres[start:stop]
                buffer = type(collision_buffer).from_shape(chunk.shape, collision_buffer.device_cfg)
                envs = environments[start:stop] if environments is not None else None
                value = original(
                    owner, scene, chunk, buffer, weight, activation_distance, envs, return_loss
                )
                with torch.no_grad():
                    costs[start:stop].copy_(value)
                    gradients[start:stop].copy_(buffer.gradient)
                outputs.append(value)
            return torch.cat(outputs).reshape(batches, horizon, spheres_per_pose)

        checker.get_sphere_distance = distance

    def _install_shared_gpu_pacing(self, planner):
        """Slice GPU work into <=20ms chunks across inner_iters=5 L-BFGS replays and sub-optimizers."""
        import time as _time

        torch = self.torch
        dev = self.device.device
        owner = self
        if not hasattr(owner, "_gpu_burst_s"):
            owner._gpu_burst_s = 0.0
            owner._last_yield_s = 0.0

        def _yield_gpu(*, force=False, sleep_s=0.068):
            if force or owner._gpu_burst_s >= 0.009:
                torch.cuda.synchronize(dev)
                _time.sleep(sleep_s)
                owner._gpu_burst_s = 0.0
                owner._last_yield_s = _time.monotonic()

        owner._yield_shared_gpu = _yield_gpu

        def _wrap_chunk(fn):
            def _wrapped(*args, **kwargs):
                _yield_gpu()
                t0 = _time.monotonic()
                out = fn(*args, **kwargs)
                torch.cuda.synchronize(dev)
                owner._gpu_burst_s += _time.monotonic() - t0
                _yield_gpu()
                return out

            return _wrapped

        def _wrap_heavy_graph(fn):
            def _wrapped(*args, **kwargs):
                # Force-drain in-flight RTX frames completely before and after PRM graph search
                # (~180ms GPU) so frame age starts at 0ms and stays safely under the 250ms budget.
                _yield_gpu(force=True, sleep_s=0.085)
                out = fn(*args, **kwargs)
                _yield_gpu(force=True, sleep_s=0.085)
                return out

            return _wrapped

        def _wrap_core_dispatch(orig_dispatch):
            def _dispatched(method_name, *args, **kwargs):
                if method_name != "_opt_iters":
                    return orig_dispatch(method_name, *args, **kwargs)
                _yield_gpu()
                t0 = _time.monotonic()
                out = orig_dispatch(method_name, *args, **kwargs)
                torch.cuda.synchronize(dev)
                owner._gpu_burst_s += _time.monotonic() - t0
                _yield_gpu()
                return out

            return _dispatched

        if not getattr(owner, "_rbench_validate_paced", False):
            owner._rbench_validate_paced = True
            owner._validate_static = _wrap_chunk(owner._validate_static)
            owner._update_world = _wrap_chunk(owner._update_world)
        if not getattr(planner, "_rbench_gpu_paced", False):
            planner._rbench_gpu_paced = True
            if hasattr(planner.ik_solver, "prepare_action_seeds"):
                planner.ik_solver.prepare_action_seeds = _wrap_chunk(
                    planner.ik_solver.prepare_action_seeds
                )
            sub_opts = [
                *getattr(planner.ik_solver.optimizer, "optimizers", ()),
                *getattr(planner.trajopt_solver.optimizer, "optimizers", ()),
            ]
            seed_ik = getattr(planner.ik_solver, "seed_ik_solver", None)
            if seed_ik is not None and hasattr(seed_ik, "optimizer"):
                sub_opts.extend(getattr(seed_ik.optimizer, "optimizers", ()))
            for sub in sub_opts:
                if getattr(sub, "_rbench_sub_paced", False):
                    continue
                sub._rbench_sub_paced = True
                core = getattr(sub, "_core", None)
                if core is not None and hasattr(core, "_dispatch"):
                    core._dispatch = _wrap_core_dispatch(core._dispatch)
                elif hasattr(sub, "optimize"):
                    sub.optimize = _wrap_chunk(sub.optimize)
            if hasattr(planner, "_get_graph_seed_trajectories"):
                planner._get_graph_seed_trajectories = _wrap_heavy_graph(
                    planner._get_graph_seed_trajectories
                )

    def _make_planner(self, robot_id, capacity, *, fixed_tcp=False):
        from copy import deepcopy
        from time import monotonic

        started = monotonic()
        memory_before = self.torch.cuda.memory_allocated(self.device.device)

        model, robot = deepcopy(self.models[robot_id]), self.robots[robot_id]
        _apply_collision_padding(
            model["robot_cfg"]["kinematics"], self.config.get("collision_sphere_padding_m", {})
        )
        if fixed_tcp:
            model = _with_fixed_point_tool(model, robot["tool_frame"])
        model["robot_cfg"]["kinematics"]["extra_collision_spheres"]["attached_object"] = capacity
        planner = self.MotionPlanner(
            self.MotionPlannerCfg.create(
                robot=model,
                device_cfg=self.device,
                collision_cache=self.collision_cache,
                num_ik_seeds=self.config["ik_seeds"],
                num_trajopt_seeds=self.config["trajectory_seeds"],
                position_tolerance=self.config.get("pose_position_tolerance_m", 0.005),
                orientation_tolerance=self.config.get("pose_orientation_tolerance_rad", 0.05),
                use_cuda_graph=self.parallel,
                interpolation_dt=self.config["interpolation_dt_s"],
                ik_optimizer_configs=[deepcopy(self.ik_optimizer)],
                trajopt_transition_model=deepcopy(self.transition),
                trajopt_optimizer_configs=[deepcopy(self.optimizer)],
            )
        )
        try:
            self._bound_collision_queries(planner.scene_collision_checker.checker)
            if fixed_tcp:
                planner.update_tool_pose_criteria(
                    self._default_tool_pose_criteria(robot, fixed_tcp=True)
                )
            # Compile pose/IK and graph kernels before starting the episode clock.
            planner.warmup(enable_graph=True, num_warmup_iterations=1)
            frames = [robot["tool_frame"]]
            if fixed_tcp:
                frames.append(_FIXED_POINT_TOOL_FRAME)
            if (
                set(planner.joint_names) != set(robot["joint_names"])
                or planner.tool_frames != frames
            ):
                raise ValueError("planner model joints/tool frame do not match native robot")
            current = self.JointState.from_position(
                planner.default_joint_state.position.unsqueeze(0),
                joint_names=planner.joint_names,
            )
            warm = planner.plan_cspace(current, current, max_attempts=1)
            if warm is None or not bool(warm.success.any().item()):
                raise RuntimeError("planner warmup failed")
            if fixed_tcp:
                # Warmup/cspace sampling may re-enable all pose costs in the SDK.
                planner.update_tool_pose_criteria(
                    self._default_tool_pose_criteria(robot, fixed_tcp=True)
                )
        except BaseException:
            planner.destroy()
            raise
        self.planner_family_diagnostics.append(
            {
                "robot_id": robot_id,
                "attachment_capacity": capacity,
                "fixed_point_tcp": fixed_tcp,
                "warmup_wall_s": monotonic() - started,
                "cuda_allocated_delta_bytes": self.torch.cuda.memory_allocated(self.device.device)
                - memory_before,
                "cuda_allocated_total_bytes": self.torch.cuda.memory_allocated(self.device.device),
            }
        )
        return planner

    def _planner_for(self, robot_id, capacity, *, fixed_tcp=False):
        key = (robot_id, capacity, fixed_tcp)
        if key not in self.planner_cache:
            self.planner_cache[key] = self._make_planner(robot_id, capacity, fixed_tcp=fixed_tcp)
        planner = self.planner_cache[key]
        if getattr(self, "_pacing_ready", False) and self.config.get("_shared_render_gpu", False):
            self._install_shared_gpu_pacing(planner)
        if self.planners.get(robot_id) is not planner:
            self.models[robot_id]["robot_cfg"]["kinematics"]["extra_collision_spheres"][
                "attached_object"
            ] = capacity
            self.locked_positions.pop(robot_id, None)
            self.fixed_tcp_offsets.pop(robot_id, None)
            self.planners[robot_id] = planner
            self.active_fixed_tcp[robot_id] = fixed_tcp
        return planner

    def _tensor(self, value):
        return self.torch.tensor(value, device=self.device.device, dtype=self.torch.float32)

    def _joints(self, positions, names):
        return self.JointState.from_position(self._tensor(positions), joint_names=names)

    def _update_locked_joints(self, robot_id, description):
        from copy import deepcopy

        model = self.models[robot_id]
        values = _validated_locked_joints(
            model, self.robots[robot_id], description.get("locked_joints")
        )
        tcp_enabled = getattr(self, "active_fixed_tcp", {}).get(robot_id, False)
        point = (0.0, 0.0, 0.0)
        if tcp_enabled and description.get("fixed_point_path") is not None:
            point = tuple(description["fixed_point_path"]["specification"]["point_in_tool_m"])
        if values == self.locked_positions.get(robot_id) and (
            not tcp_enabled or point == self.fixed_tcp_offsets.get(robot_id)
        ):
            return
        updated = deepcopy(model)
        if tcp_enabled:
            updated = _with_fixed_point_tool(updated, self.robots[robot_id]["tool_frame"])
        updated["robot_cfg"]["kinematics"]["lock_joints"] = dict(values)
        if tcp_enabled:
            updated["robot_cfg"]["kinematics"]["extra_links"][_FIXED_POINT_TOOL_FRAME][
                "fixed_transform"
            ] = [*point, 1, 0, 0, 0]
        # Finger motion changes fixed transforms, not collision topology. Rebuilding
        # thousands of reserved payload spheres makes every small update quadratic.
        updated["robot_cfg"]["kinematics"]["extra_collision_spheres"]["attached_object"] = 0
        config = self.KinematicsCfg.from_data_dict(updated, device_cfg=self.device)
        planner = self.planners[robot_id]
        parameters = planner.kinematics.kinematics_config.clone()
        parameters.fixed_transforms.copy_(config.kinematics_config.fixed_transforms)
        parameters.lock_jointstate = config.kinematics_config.lock_jointstate
        rollouts = [
            *planner.ik_solver.core.get_all_rollout_instances(),
            *planner.trajopt_solver.core.get_all_rollout_instances(),
        ]
        if planner.graph_planner is not None:
            rollouts += planner.graph_planner.get_all_rollout_instances()
        models = {id(planner.kinematics): planner.kinematics}
        for rollout in rollouts:
            kinematics = rollout.transition_model.robot_model
            models[id(kinematics)] = kinematics
        if tcp_enabled or self.robots[robot_id].get("hand_joint_units") == "rad":
            seed_solver = getattr(planner.ik_solver, "seed_ik_solver", None)
            for name in ("_robot_model", "_aux_robot_model"):
                kinematics = getattr(seed_solver, name, None)
                if kinematics is not None:
                    models[id(kinematics)] = kinematics
        for kinematics in models.values():
            kinematics.update_kinematics_config(parameters)
        self.locked_positions[robot_id] = dict(values)
        if tcp_enabled:
            self.fixed_tcp_offsets[robot_id] = point

    def _pose(self, values):
        return self.CuroboPose(
            position=self._tensor([values[:3]]), quaternion=self._tensor([values[3:]])
        )

    def _reserve_collision_world(self, world):
        if not self.compact_mesh_cache:
            return
        normalized = self.SceneCfg.create(world).get_collision_check_world()
        growth = {
            kind: 1 << count.bit_length()
            for kind, capacity in self.collision_cache.items()
            if (count := len(getattr(normalized, kind) or [])) > capacity
        }
        if growth:
            # CUDA graphs retain buffer addresses. Release the old planners so the next solve
            # can build against larger buffers without accumulating obsolete capacities.
            self.close()
            self.collision_cache.update(growth)

    def _update_world(self, planner, world):
        normalized = self.SceneCfg.create(world).get_collision_check_world()
        if self.parallel:
            counts = {kind: len(getattr(normalized, kind) or []) for kind in self.collision_cache}
            if any(n > self.collision_cache[kind] for kind, n in counts.items()):
                raise RuntimeError(
                    f"complete collision world exceeds planner cache capacity: {counts}"
                )
        planner.update_world(normalized)

    def _other_robots(self, description, robot):
        world, identities = description["world"], description["obstacle_entities"]
        for name, state in description.get("other_robots", {}).items():
            other = self.robots[name]
            planner = self.planners.get(name)
            if planner is None:
                planner = self._planner_for(name, self._attachment_capacity(None))
            planner.attachment_manager.detach()
            current = self._joints(
                [
                    [
                        state["joint_pos"][state["joint_names"].index(joint)]
                        for joint in other["joint_names"]
                    ]
                ],
                other["joint_names"],
            )
            spheres = planner.compute_kinematics(current).get_link_spheres().reshape(-1, 4)
            params = planner.attachment_manager.kinematics_params
            sphere_links = {
                index: link
                for link in params.link_name_to_idx_map
                for index in params.get_sphere_index_from_link_name(link).cpu().tolist()
            }
            relative = Pose(**other["base_pose"]).relative_to(Pose(**robot["base_pose"]))
            for index, sphere in enumerate(spheres.cpu().tolist()):
                if sphere[3] <= 0:
                    continue
                key = f"robot_{name}_{index}"
                center = relative.apply(sphere[:3])
                world.setdefault("sphere", {})[key] = {
                    "pose": [*center, 1, 0, 0, 0],
                    "radius": sphere[3],
                }
                identities[key] = f"{name}/{sphere_links[index]}"

    def _validate_fixed_point(self, planner, trajectory, description):
        guard = description.get("fixed_point_path")
        if guard is None:
            return {}
        from rbench.motion.geometry import densify_joint_path, validate_fixed_point_path

        points, checked_dt = densify_joint_path(
            trajectory.position.reshape(-1, len(trajectory.joint_names)).cpu().tolist(),
            guard["trajectory_interval_s"],
        )
        joints = self._joints([points], trajectory.joint_names)
        poses = planner.compute_kinematics(joints).tool_poses.get_link_pose(guard["tool_frame"])
        return {
            **validate_fixed_point_path(
                poses.position.reshape(-1, 3).cpu().tolist(),
                poses.quaternion.reshape(-1, 4).cpu().tolist(),
                guard["specification"],
                Pose(**guard["base_pose"]),
            ),
            "fixed_point_path_sample_interval_s": checked_dt,
        }

    def _validate_static(self, planner, trajectory, description):
        fixed_point_proof = self._validate_fixed_point(planner, trajectory, description)
        params = planner.attachment_manager.kinematics_params
        permissions = {}
        for permission in description.get("permissions", []):
            permissions.setdefault(permission["entity_id"], set()).update(permission["robot_links"])
        groups = {}
        for kind, obstacles in description["world"].items():
            for name, obstacle in obstacles.items():
                links = frozenset(permissions.get(description["obstacle_entities"].get(name), ()))
                groups.setdefault(links, {}).setdefault(kind, {})[name] = obstacle
        joints = self.JointState.from_position(
            trajectory.position.reshape(1, -1, len(trajectory.joint_names)),
            joint_names=trajectory.joint_names,
        ).reorder(planner.kinematics.joint_names)
        kinematics = planner.compute_kinematics(joints)
        spheres = kinematics.get_link_spheres()
        orientation_proof = {}
        if description.get("arrival_pose"):
            from rbench.motion.local_motion import validate_arrival_endpoint

            arrival = description["arrival_pose"]
            poses = kinematics.tool_poses.get_link_pose(arrival["tool_frame"])
            orientation_proof.update(
                validate_arrival_endpoint(
                    poses.position.reshape(-1, 3)[-1].cpu().tolist(),
                    poses.quaternion.reshape(-1, 4)[-1].cpu().tolist(),
                    target_position=arrival["target_position"],
                    target_quaternion=arrival["target_quaternion"],
                    position_tolerance=arrival["position_tolerance"],
                    orientation_tolerance=arrival["orientation_tolerance"],
                )
            )
        if description.get("local_motion"):
            from rbench.motion.local_motion import validate_local_path

            limits = description["local_motion"]
            start = self._joints([limits["current"]], trajectory.joint_names).reorder(
                planner.kinematics.joint_names
            )
            initial = planner.compute_kinematics(start).tool_poses.get_link_pose(
                limits["tool_frame"]
            )
            poses = kinematics.tool_poses.get_link_pose(limits["tool_frame"])
            orientation_proof.update(
                validate_local_path(
                    trajectory.position.reshape(-1, len(trajectory.joint_names)).cpu().tolist(),
                    poses.position.reshape(-1, 3).cpu().tolist(),
                    poses.quaternion.reshape(-1, 4).cpu().tolist(),
                    current=limits["current"],
                    start_position=initial.position.reshape(-1, 3)[0].cpu().tolist(),
                    start_quaternion=initial.quaternion.reshape(-1, 4)[0].cpu().tolist(),
                    target_position=limits["target_position"],
                    joint_limit=limits["joint_limit"],
                    path_tolerance=limits["path_tolerance"],
                    target_quaternion=limits["target_quaternion"],
                    endpoint_position_tolerance=limits["arrival_position_tolerance"],
                    endpoint_orientation_tolerance=limits["arrival_orientation_tolerance"],
                )
            )
        if description.get("joint_path"):
            guard = description["joint_path"]
            current = dict(zip(guard["joint_names"], guard["current_positions_rad"], strict=True))
            start = [current[name] for name in trajectory.joint_names]
            points = trajectory.position.reshape(-1, len(start)).cpu().tolist()
            if not points or any(not isfinite(v) for point in points for v in point):
                raise ValueError("guarded pose trajectory contains no finite joint path")
            excursions = [
                max(abs(point[j] - value) for point in points) for j, value in enumerate(start)
            ]
            maximum = max(excursions)
            if maximum > guard["limit_rad"] + 1e-6:
                raise ValueError(
                    f"guarded pose trajectory violates joint path limit: {maximum:.6f} > {guard['limit_rad']:.6f} rad"
                )
            orientation_proof.update(
                maximum_joint_excursion_rad=maximum,
                joint_path_limit_rad=guard["limit_rad"],
                joint_path_excursion_by_name_rad=dict(
                    zip(trajectory.joint_names, excursions, strict=True)
                ),
            )
        if description.get("orientation_path"):
            from rbench.motion.geometry import validate_rotation_path

            guard = description["orientation_path"]
            poses = kinematics.tool_poses.get_link_pose(guard["tool_frame"])
            orientation_proof.update(
                validate_rotation_path(
                    poses.quaternion.reshape(-1, 4).cpu().tolist(), guard["tolerance_rad"]
                )
            )
            if guard.get("vertical_target_z_m") is not None:
                heights = poses.position.reshape(-1, 3)[:, 2].cpu().tolist()
                if (
                    guard["vertical_target_z_m"] > heights[0] + 0.01
                    and min(heights) < heights[0] - 0.003
                ):
                    raise ValueError("recovery lift trajectory descends below its starting height")
        cargo_clearance = None
        attachment = description.get("attachment") or {}
        if attachment.get("strict_carried_robot_contact"):
            ranges = attachment.get("carried_sphere_ranges")
            if not ranges:
                raise ValueError("strict cargo collision check requires sphere ownership")
            indices = params.get_sphere_index_from_link_name("attached_object")
            cargo_clearance = carried_robot_clearance(
                spheres.detach().cpu().numpy(),
                indices.detach().cpu().numpy(),
                ranges,
            )
            if cargo_clearance["clearance_m"] < -1e-6:
                raise ValueError(f"carried cargo collides with robot: {cargo_clearance}")
        constraints = planner.trajopt_solver.auxiliary_rollout.constraint_manager
        if not constraints.has_cost("self_collision"):
            raise ValueError("planner has no self-collision verification")
        self_collision = constraints.get_cost("self_collision")
        self_collision.setup_batch_tensors(spheres.shape[0], spheres.shape[1])
        if float(self_collision.forward(spheres).max().item()) > 0:
            raise ValueError("trajectory violates restored robot self-collision constraints")
        maximum = 0.0
        for links, world in groups.items():
            self._update_world(planner, world)
            query = spheres.clone()
            for link in links:
                native = "attached_object" if link == "held_object" else link
                indices = params.get_sphere_index_from_link_name(native)
                query[..., indices, 3] = -100.0
            buffer = self.CollisionBuffer.from_shape(query.shape, self.device)
            distances = planner.scene_collision_checker.get_swept_sphere_distance_raw(
                query.contiguous(),
                buffer,
                self._tensor([1]),
                self._tensor([0]),
                self._tensor([self.config["interpolation_dt_s"]]),
                enable_speed_metric=False,
                return_loss=False,
            )
            penetration = float(distances.max().item())
            maximum = max(maximum, penetration)
            if penetration > 1e-6:
                index = int(distances.argmax().item())
                step, sphere = divmod(index, query.shape[2])
                start = max(0, step - 1)
                sample = query[:, start : step + 1, sphere : sphere + 1].contiguous()
                collisions = []
                for kind, obstacles in world.items():
                    for name, obstacle in obstacles.items():
                        self._update_world(planner, {kind: {name: obstacle}})
                        detail_buffer = self.CollisionBuffer.from_shape(sample.shape, self.device)
                        values = planner.scene_collision_checker.get_swept_sphere_distance_raw(
                            sample,
                            detail_buffer,
                            self._tensor([1]),
                            self._tensor([0]),
                            self._tensor([self.config["interpolation_dt_s"]]),
                            enable_speed_metric=False,
                            return_loss=False,
                        )
                        if float(values.max().item()) > 1e-6:
                            collisions.append(description["obstacle_entities"].get(name, name))
                sphere_data = [round(value, 6) for value in query[0, step, sphere].cpu().tolist()]
                trace = getattr(self, "diagnostic_trace", None)
                if trace:
                    trace.event(
                        "planning_collision_pair",
                        command_id=getattr(self, "_diagnostic_command_id", None),
                        robot_sphere_index=sphere,
                        trajectory_step=step,
                        opposing_entities=sorted(set(collisions)),
                        penetration_m=penetration,
                        center_base_m=sphere_data[:3],
                        radius_m=sphere_data[3],
                    )
                raise ValueError(
                    f"trajectory violates unpermitted collision ({penetration:.6f} m); "
                    f"entities={sorted(set(collisions))}, sphere={sphere}, step={step}, "
                    f"center_base_m={sphere_data[:3]}, radius_m={sphere_data[3]}"
                )
        return {
            "unpermitted_penetration_m": maximum,
            **orientation_proof,
            **fixed_point_proof,
            "obstacle_count": sum(len(obstacles) for obstacles in description["world"].values()),
            "held_entity_id": (description.get("attachment") or {}).get("entity_id"),
            "other_robot_ids": list(description.get("other_robots", {})),
            "carried_robot_collision_check": cargo_clearance,
        }

    def _validate(self, planner, trajectory, description):
        timing, moving = description.get("timing"), description.get("dynamic_meshes")
        if not timing or not moving:
            return self._validate_static(planner, trajectory, description)
        from rbench.motion.geometry import forecast_pose

        scale = timing["trajectory_time_scale"]
        dt = self.config["interpolation_dt_s"] * scale
        duration = (trajectory.position.shape[-2] - 1) * dt
        horizon = timing["arrival_time_s"] - description["sim_time_s"]
        if not 0 <= horizon <= 8 or duration > horizon + 0.05:
            raise ValueError("timed interception trajectory cannot meet arrival deadline")
        wait = max(0, horizon - duration)
        hold_until = timing.get("hold_until_time_s", timing["arrival_time_s"])
        if not timing["arrival_time_s"] <= hold_until <= description["sim_time_s"] + 8:
            raise ValueError("invalid capture holding interval")
        checked_duration = max(wait + duration, hold_until - description["sim_time_s"])
        static = {
            **description,
            "world": {
                kind: {name: value for name, value in values.items() if name not in moving}
                for kind, values in description["world"].items()
            },
        }
        verified = self._validate_static(planner, trajectory, static)
        times = [min(i * dt, checked_duration) for i in range(ceil(checked_duration / dt) + 1)]
        indices = self._tensor(
            [max(0, min(trajectory.position.shape[-2] - 1, (t - wait) / dt)) for t in times]
        )
        low = indices.floor().long()
        high = (low + 1).clamp(max=trajectory.position.shape[-2] - 1)
        points = trajectory.position.reshape(-1, len(trajectory.joint_names))
        samples = points[low] + (points[high] - points[low]) * (indices - low).unsqueeze(-1)
        joints = self.JointState.from_position(
            samples.unsqueeze(0), joint_names=trajectory.joint_names
        )
        spheres = planner.compute_kinematics(joints).get_link_spheres()
        params = planner.attachment_manager.kinematics_params
        permissions = {}
        for permission in description.get("permissions", ()):
            permissions.setdefault(permission["entity_id"], set()).update(permission["robot_links"])
        maximum = verified["unpermitted_penetration_m"]
        for name, motion in moving.items():
            poses = [forecast_pose(motion, t) for t in times]
            translations = self._tensor([p.position_m for p in poses])[None, :, None, :]
            rotations = self._tensor([p.orientation_wxyz for p in poses])[None, :, None, :]
            query = spheres.clone()
            v = query[..., :3] - translations
            qv = -rotations[..., 1:].expand_as(v)
            cross = 2 * self.torch.linalg.cross(qv, v, dim=-1)
            query[..., :3] = (
                v + rotations[..., :1] * cross + self.torch.linalg.cross(qv, cross, dim=-1)
            )
            entity = description["obstacle_entities"][name]
            for link in permissions.get(entity, ()):
                native = "attached_object" if link == "held_object" else link
                query[..., params.get_sphere_index_from_link_name(native), 3] = -100
            obstacle = {**description["world"]["mesh"][name], "pose": [0, 0, 0, 1, 0, 0, 0]}
            self._update_world(planner, {"mesh": {name: obstacle}})
            buffer = self.CollisionBuffer.from_shape(query.shape, self.device)
            distances = planner.scene_collision_checker.get_swept_sphere_distance_raw(
                query.contiguous(),
                buffer,
                self._tensor([1]),
                self._tensor([0]),
                self._tensor([dt]),
                enable_speed_metric=False,
                return_loss=False,
            )
            penetration = float(distances.max().item())
            maximum = max(maximum, penetration)
            if penetration > 1e-6:
                step, sphere = divmod(int(distances.argmax().item()), query.shape[2])
                raise ValueError(
                    f"timed trajectory collides with {entity}; "
                    f"penetration_m={penetration:.6f}, time_s={times[step]:.3f}, sphere={sphere}"
                )
        return {
            **verified,
            "unpermitted_penetration_m": maximum,
            "obstacle_count": sum(len(v) for v in description["world"].values()),
            "timed_obstacle_count": len(moving),
            "forecast_horizon_s": horizon,
            "trajectory_duration_s": duration,
            "scheduled_wait_s": wait,
            "capture_hold_s": checked_duration - wait - duration,
        }

    def _solve_local_pose(self, planner, goal, request, current):
        """Search current-branch IK explicitly; no global/graph fallback near contact."""
        from rbench.motion.local_motion import local_ik_indices

        self._local_search_audit = []
        result = None
        limit = request["goal"]["local_joint_motion_limit_rad"]
        wanted = planner.trajopt_solver.config.num_seeds
        for _ in range(self.config["max_attempts"]):
            ik = planner.ik_solver.solve_pose(
                goal, return_seeds=self.config["ik_seeds"], current_state=current
            )
            indices, audit = local_ik_indices(
                ik.solution.detach().cpu().tolist(),
                ik.success.detach().cpu().tolist(),
                ik.feasible.detach().cpu().tolist() if ik.feasible is not None else None,
                current.position.reshape(-1, len(planner.kinematics.joint_names))[0]
                .detach()
                .cpu()
                .tolist(),
                limit,
            )
            self._local_search_audit.append(audit)
            if not indices:
                continue
            points = ik.solution.reshape(-1, len(request["current_positions_rad"]))
            chosen = [indices[i % len(indices)] for i in range(wanted)]
            seeds = points[self.torch.tensor(chosen, device=points.device)].reshape(1, wanted, -1)
            result = planner.trajopt_solver.solve_pose(
                goal,
                current,
                seed_config=seeds,
                use_implicit_goal=True,
                finetune_attempts=1,
                finetune_dt_scale=0.55,
            )
            if bool(result.success.any().item()):
                break
        return result

    def _uses_local_guarded_pose(self, request):
        return bool(
            self.config.get("guarded_pose_local_ik", False)
            and request["kind"] == "ee"
            and request["goal"].get("local_joint_motion_limit_rad") is None
            and request["goal"].get("linear_axis") is None
            and request["goal"].get("orientation_path_tolerance_rad") is not None
        )

    def _solve_local_guarded_pose(self, planner, goal, current):
        ik = planner.ik_solver
        lm = ik.seed_ik_solver
        seed_count = lm.config.num_seeds if lm is not None else ik.config.num_seeds
        seeds = current.position.view(1, 1, -1).repeat(1, seed_count, 1)
        result = ik.solve_pose(
            goal, current_state=current, seed_config=seeds, return_seeds=ik.config.num_seeds
        )
        dimension = current.position.shape[-1]
        solutions = result.solution.reshape(-1, dimension)
        start = current.position.reshape(-1).cpu().tolist()
        candidates = []
        limit = self.config.get("guarded_pose_max_joint_delta_rad", 1.0)
        for index, (point, success) in enumerate(
            zip(solutions.cpu().tolist(), result.success.reshape(-1).cpu().tolist(), strict=True)
        ):
            delta = [abs(a - b) for a, b in zip(point, start, strict=True)]
            if success and all(isfinite(v) for v in delta) and max(delta) <= limit:
                candidates.append((sum(v * v for v in delta), index))
        if not candidates:
            self._local_guard_failure_reason = (
                f"guarded pose has no successful local IK within {limit:.6f} rad per joint"
            )
            return None
        _, index = min(candidates)
        target = self.JointState.from_position(
            solutions[index].reshape(1, -1), joint_names=planner.kinematics.joint_names
        )
        self._local_guard_failure_reason = "guarded pose local joint-space trajectory was rejected"
        return planner.plan_cspace(target, current, max_attempts=1, enable_graph_attempt=99)

    def _default_tool_pose_criteria(self, robot, *, fixed_tcp=None):
        criteria = {robot["tool_frame"]: self.ToolPoseCriteria(device_cfg=self.device)}
        if fixed_tcp is None:
            fixed_tcp = getattr(self, "active_fixed_tcp", {}).get(robot.get("robot_id"), False)
        if fixed_tcp:
            criteria[_FIXED_POINT_TOOL_FRAME] = self.ToolPoseCriteria(
                terminal_pose_axes_weight_factor=[0.0] * 6,
                non_terminal_pose_axes_weight_factor=[0.0] * 6,
                device_cfg=self.device,
            )
        return criteria

    def _solve(self, planner, robot, request, current):
        if request["kind"] == "ee":
            local = Pose(**request["goal"]["pose"]).relative_to(Pose(**robot["base_pose"]))
            target = self._pose([*local.position_m, *local.orientation_wxyz])
            poses = {robot["tool_frame"]: target}
            tcp_scale = (
                self.config.get("fixed_point_tcp_cost_scale", 0.0)
                if getattr(self, "active_fixed_tcp", {}).get(robot.get("robot_id"), False)
                else 0.0
            )
            fixed_point = request["goal"].get("fixed_point_path")
            if tcp_scale > 0:
                position = (
                    Pose(**robot["base_pose"]).inverse().apply(fixed_point["anchor_world_m"])
                    if fixed_point is not None
                    else local.position_m
                )
                poses[_FIXED_POINT_TOOL_FRAME] = self._pose([*position, 1, 0, 0, 0])
            goal = self.GoalToolPose.from_poses(poses, num_goalset=1)
            if request["goal"].get("local_joint_motion_limit_rad") is not None:
                return self._solve_local_pose(planner, goal, request, current)
            if self._uses_local_guarded_pose(request):
                return self._solve_local_guarded_pose(planner, goal, current)
            position_cost = request["goal"].get("path_position_cost_scale", 0.0)
            # The nearby solver builds a single-tool goal and does not install
            # fixed-tip or additional hand-position costs. Use the full solver
            # for these opt-in constraints, preserving the ordinary fast path.
            if (
                self.config.get("nearby_ik", False)
                and fixed_point is None
                and position_cost == 0
                and tcp_scale == 0
            ):
                from rbench.motion.local_motion import nearby_pose

                result = nearby_pose(
                    self,
                    planner,
                    robot,
                    request,
                    current,
                    self._nearby_full_spheres,
                    self._nearby_optimization_world,
                )
                if result is not None:
                    return result
            axis = request["goal"].get("linear_axis")
            orientation_guard = request["goal"].get("orientation_path_tolerance_rad")
            if axis is None and orientation_guard is None and position_cost == 0 and tcp_scale == 0:
                return planner.plan_pose(goal, current, max_attempts=self.config["max_attempts"])
            weights = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0] if axis is None else [1.0] * 6
            if axis is not None:
                weights["xyz".index(axis)] = 0.0
            path_scale = (
                self.config.get("path_pose_cost_scale", 1.0)
                if orientation_guard is not None
                else 1.0
            )
            weights = [w * path_scale for w in weights]
            if position_cost > 0:
                weights[:3] = [position_cost] * 3
                if axis is None and orientation_guard is None:
                    weights[3:] = [0.0] * 3
            # SDK linear-motion criteria, explicitly allocated on this planner's device.
            criteria = self._default_tool_pose_criteria(robot)
            if axis is not None or orientation_guard is not None or position_cost > 0:
                criteria[robot["tool_frame"]] = self.ToolPoseCriteria(
                    non_terminal_pose_axes_weight_factor=weights,
                    project_distance_to_goal=False,
                    device_cfg=self.device,
                )
            if tcp_scale > 0 and fixed_point is not None:
                criteria[_FIXED_POINT_TOOL_FRAME] = self.ToolPoseCriteria(
                    terminal_pose_axes_weight_factor=[0.0] * 6,
                    non_terminal_pose_axes_weight_factor=[tcp_scale] * 3 + [0.0] * 3,
                    project_distance_to_goal=False,
                    device_cfg=self.device,
                )
            planner.update_tool_pose_criteria(criteria)
            try:
                return planner.plan_pose(goal, current, max_attempts=self.config["max_attempts"])
            finally:
                planner.update_tool_pose_criteria(self._default_tool_pose_criteria(robot))
        data = request["goal"]
        target = self._joints([data["positions_rad"]], data["joint_names"]).reorder(
            planner.kinematics.joint_names
        )
        return planner.plan_cspace(target, current, max_attempts=self.config["max_attempts"])

    @staticmethod
    def _contact_scenes(description):
        world = description["world"]
        identities = description["obstacle_entities"]
        present = set(identities.values())
        permissions = [p for p in description.get("permissions", ()) if p["entity_id"] in present]
        excluded = {p["entity_id"] for p in permissions}
        links = frozenset(link for p in permissions for link in p["robot_links"])
        candidates = []
        if excluded:
            filtered = {
                kind: {
                    name: value
                    for name, value in obstacles.items()
                    if identities.get(name) not in excluded
                }
                for kind, obstacles in world.items()
            }
            candidates.append((frozenset(), excluded, {k: v for k, v in filtered.items() if v}))
        for mask in dict.fromkeys((links & {"held_object"}, links)):
            candidates.append((mask, set(), world))
        return tuple(candidates)

    def plan(self, request):
        if self.config.get("fixed_point_tcp_cost_scale", 0) == 0:
            return self._plan(request)
        robot_id = request["goal"]["robot_id"]
        try:
            return self._plan(request)
        finally:
            if robot_id in self.planners:
                try:
                    self.planners[robot_id].update_tool_pose_criteria(
                        self._default_tool_pose_criteria(self.robots[robot_id])
                    )
                finally:
                    # Restore the inactive virtual frame even on failed verification
                    # or solver exceptions; preserve the last valid measured fingers.
                    self._update_locked_joints(
                        robot_id,
                        {
                            "locked_joints": self.locked_positions.get(
                                robot_id,
                                self.models[robot_id]["robot_cfg"]["kinematics"].get(
                                    "lock_joints", {}
                                ),
                            )
                        },
                    )

    def _plan(self, request):
        if self.config.get("_shared_render_gpu", False):
            import time as _time

            yield_fn = getattr(self, "_yield_shared_gpu", None)
            if (
                yield_fn is not None
                and _time.monotonic() - getattr(self, "_last_yield_s", 0.0) > 0.025
            ):
                yield_fn(force=True)
        if getattr(self, "diagnostic_trace", None):
            self._diagnostic_command_id = request.get("command_id")
        robot_id = request["goal"]["robot_id"]
        robot = self.robots[robot_id]
        description = request["scene"]
        arrival_position = request["goal"].get("arrival_position_tolerance_m")
        arrival_orientation = request["goal"].get("arrival_orientation_tolerance_rad")
        if arrival_position is not None or arrival_orientation is not None:
            arrival_goal = Pose(**request["goal"]["pose"]).relative_to(Pose(**robot["base_pose"]))
            description = {
                **description,
                "arrival_pose": {
                    "target_position": arrival_goal.position_m,
                    "target_quaternion": arrival_goal.orientation_wxyz,
                    "position_tolerance": arrival_position,
                    "orientation_tolerance": arrival_orientation,
                    "tool_frame": robot["tool_frame"],
                },
            }
        local_limit = request["goal"].get("local_joint_motion_limit_rad")
        if local_limit is not None:
            local_goal = Pose(**request["goal"]["pose"]).relative_to(Pose(**robot["base_pose"]))
            description = {
                **description,
                "local_motion": {
                    "current": request["current_positions_rad"],
                    "target_position": local_goal.position_m,
                    "target_quaternion": local_goal.orientation_wxyz,
                    "arrival_position_tolerance": (
                        request["goal"].get("arrival_position_tolerance_m")
                        or self.config.get("pose_position_tolerance_m", 0.005)
                    ),
                    "arrival_orientation_tolerance": (
                        request["goal"].get("arrival_orientation_tolerance_rad")
                        or self.config.get("pose_orientation_tolerance_rad", 0.05)
                    ),
                    "tool_frame": robot["tool_frame"],
                    "joint_limit": local_limit,
                    "path_tolerance": request["goal"]["local_cartesian_path_tolerance_m"],
                },
            }
        local_guarded_pose = self._uses_local_guarded_pose(request)
        if local_guarded_pose:
            description = {
                **description,
                "joint_path": {
                    "joint_names": robot["joint_names"],
                    "current_positions_rad": request["current_positions_rad"],
                    "limit_rad": self.config.get("guarded_pose_max_joint_delta_rad", 1.0),
                },
            }
        orientation_guard = request["goal"].get("orientation_path_tolerance_rad")
        if orientation_guard is not None:
            guard = {"tool_frame": robot["tool_frame"], "tolerance_rad": orientation_guard}
            if request["goal"].get("linear_axis") == "z":
                guard["vertical_target_z_m"] = (
                    Pose(**request["goal"]["pose"])
                    .relative_to(Pose(**robot["base_pose"]))
                    .position_m[2]
                )
            description = {**description, "orientation_path": guard}
        if "world" not in description:
            description = {"world": description, "obstacle_entities": {}}
        if request["goal"].get("fixed_point_path") is not None:
            from rbench.motion.types import fixed_point_path_spec

            description = {
                **description,
                "fixed_point_path": {
                    "specification": fixed_point_path_spec(request["goal"]["fixed_point_path"]),
                    "tool_frame": robot["tool_frame"],
                    "base_pose": robot["base_pose"],
                    "trajectory_interval_s": self.config["interpolation_dt_s"]
                    * self.config.get("trajectory_time_scale", 1.0)
                    * request["goal"].get("time_scale", 1.0),
                },
            }
        attachment = description.get("attachment")
        self._other_robots(description, robot)
        self._reserve_collision_world(description["world"])
        if (
            self.config.get("fixed_point_tcp_cost_scale", 0) > 0
            and request["goal"].get("fixed_point_path") is not None
        ):
            planner = self._planner_for(
                robot_id, self._attachment_capacity(attachment), fixed_tcp=True
            )
        else:
            planner = self._planner_for(robot_id, self._attachment_capacity(attachment))
        if isinstance(request.get("scene"), dict) and request["scene"].get("_env_command_id") == 1:
            planner.reset_seed()
        planner.attachment_manager.detach()
        self._update_locked_joints(robot_id, description)
        current = self._joints([request["current_positions_rad"]], robot["joint_names"]).reorder(
            planner.kinematics.joint_names
        )
        if attachment:
            spheres = self._tensor(attachment["spheres"])
            # cuRobo squeezes away a singleton sphere axis during its pose transform.
            # Duplicating the sphere preserves the covered geometry and its radius.
            if spheres.shape[0] == 1:
                spheres = spheres.repeat(2, 1)
            planner.attachment_manager.update(
                spheres,
                current,
                world_objects_pose_offset=self._pose(attachment["pose"]),
            )
        params = planner.attachment_manager.kinematics_params
        original = params.link_spheres.clone()
        self._nearby_full_spheres = original.clone()
        try:
            reason = "collision or motion constraints rejected the plan"
            attempts = []
            optimization_description = description
            if description.get("timing") and description.get("dynamic_meshes"):
                from rbench.motion.geometry import forecast_world

                horizon = description["timing"]["arrival_time_s"] - description["sim_time_s"]
                optimization_description = {
                    **description,
                    "world": forecast_world(description, max(0, horizon)),
                }
            scenes = self._contact_scenes(optimization_description)
            cost_modes = (
                (True, False)
                if (
                    orientation_guard is not None
                    and request["goal"].get("linear_axis") is None
                    and not local_guarded_pose
                )
                else (True,)
            )
            candidates = (
                (mask, excluded, world, orientation_cost)
                for mask, excluded, world in scenes
                for orientation_cost in cost_modes
            )
            for mask, excluded, optimization_world, orientation_cost in candidates:
                if attempts and self.config.get("_shared_render_gpu", False):
                    import time as _time

                    self.torch.cuda.synchronize(self.device.device)
                    _time.sleep(0.045)
                solve_request = request
                if not orientation_cost:
                    solve_request = {
                        **request,
                        "goal": {**request["goal"], "orientation_path_tolerance_rad": None},
                    }
                attempt = {
                    "contact_links": sorted(mask),
                    "contact_entities": sorted(excluded),
                }
                if orientation_guard is not None:
                    attempt["orientation_search_cost"] = orientation_cost
                attempts.append(attempt)
                params.link_spheres.copy_(original)
                self._update_world(planner, optimization_world)
                self._nearby_optimization_world = optimization_world
                planner.disable_link_collision(
                    ["attached_object" if link == "held_object" else link for link in mask]
                )
                trace = getattr(self, "diagnostic_trace", None)
                if trace:
                    import time

                    solve_started = time.monotonic_ns()
                    trace.event(
                        "solve_started",
                        command_id=request["command_id"],
                        attempt=len(attempts),
                        contact_links=sorted(mask),
                        contact_entities=sorted(excluded),
                        permissions=description.get("permissions", []),
                        linear_axis=request["goal"].get("linear_axis"),
                    )
                try:
                    from rbench.motion.planner_trace import sdk_timings

                    self._local_guard_failure_reason = None
                    with sdk_timings(trace, planner, request.get("command_id"), len(attempts)):
                        result = self._solve(planner, robot, solve_request, current)
                finally:
                    if trace:
                        trace.event(
                            "solve_finished",
                            command_id=request["command_id"],
                            attempt=len(attempts),
                            solve_wall_s=(time.monotonic_ns() - solve_started) / 1e9,
                        )
                params.link_spheres.copy_(original)
                if local_limit is not None:
                    attempt["local_motion_search"] = self._local_search_audit
                if result is None or not bool(result.success.any().item()):
                    attempt["error"] = (
                        (
                            "No successful IK solution within the local joint branch"
                            if local_limit is not None
                            else self._local_guard_failure_reason
                            if local_guarded_pose and self._local_guard_failure_reason
                            else "IK search returned no feasible solution"
                        )
                        if result is None
                        else "trajectory optimizer rejected the goal or path"
                    )
                    if local_guarded_pose:
                        reason = attempt["error"]
                    if trace:
                        trace.event(
                            "solve_rejected",
                            command_id=request["command_id"],
                            attempt=len(attempts),
                            reason=attempt["error"],
                        )
                    continue
                trajectory = result.get_interpolated_plan().reorder(robot["joint_names"])
                positions = trajectory.position
                if (
                    positions.shape[-1] != len(robot["joint_names"])
                    or prod(positions.shape[:-2]) != 1
                ):
                    raise ValueError(
                        "planner returned multiple trajectories or unknown joint shape"
                    )
                points = None
                if trace:
                    points = positions.reshape(-1, len(robot["joint_names"])).cpu().tolist()
                    trace.packet(
                        f"candidate-{len(attempts)}",
                        json.dumps(
                            {
                                "command_id": request["command_id"],
                                "identity": request.get("identity"),
                                "scope": "solver candidate before restored collision validation; NOT accepted execution",
                                "trajectory": {
                                    "robot_id": robot_id,
                                    "joint_names": robot["joint_names"],
                                    "times_s": [
                                        i * self.config["interpolation_dt_s"]
                                        for i in range(positions.shape[-2])
                                    ],
                                    "positions_rad": points,
                                },
                            },
                            allow_nan=False,
                        )
                        + "\n",
                    )
                timing = {}
                speed = request["goal"].get("linear_speed_m_s")
                if speed is not None:
                    joints = self._joints(
                        trajectory.position.reshape(1, -1, len(trajectory.joint_names)),
                        trajectory.joint_names,
                    )
                    poses = planner.compute_kinematics(joints).tool_poses.get_link_pose(
                        robot["tool_frame"]
                    )
                    tool_points = poses.position.reshape(-1, 3).cpu().tolist()
                    timing = linear_speed_timing(
                        tool_points, self.config["interpolation_dt_s"], speed
                    )
                    timing["first_tool_position_m"] = Pose(**robot["base_pose"]).apply(
                        tool_points[0]
                    )
                validation_description = description
                if timing and description.get("fixed_point_path") is not None:
                    # Match the executor's final slowdown before choosing FK
                    # samples, so the fixed-point guard checks every <=5ms of
                    # executed time even when a linear-speed cap dominates.
                    guard = description["fixed_point_path"]
                    validation_description = {
                        **description,
                        "fixed_point_path": {
                            **guard,
                            "trajectory_interval_s": max(
                                guard["trajectory_interval_s"],
                                self.config["interpolation_dt_s"] * timing["minimum_time_scale"],
                            ),
                        },
                    }
                try:
                    verification = self._validate(planner, trajectory, validation_description)
                except ValueError as error:
                    reason = str(error)
                    attempt["error"] = reason
                    if trace:
                        trace.event(
                            "collision_rejected",
                            command_id=request["command_id"],
                            attempt=len(attempts),
                            reason=reason,
                            held_entity=(description.get("attachment") or {}).get("entity_id"),
                        )
                    continue
                attempt["verified"] = True
                if points is None:
                    points = positions.reshape(-1, len(robot["joint_names"])).cpu().tolist()
                return {
                    "success": True,
                    "optimization_contact_links": sorted(mask),
                    "optimization_contact_entities": sorted(excluded),
                    "attempts": attempts,
                    "collision_verification": verification,
                    **({"linear_timing": timing} if timing else {}),
                    "trajectory": {
                        "robot_id": robot_id,
                        "joint_names": robot["joint_names"],
                        "times_s": [
                            i * self.config["interpolation_dt_s"] for i in range(len(points))
                        ],
                        "positions_rad": points,
                    },
                }
            return {"success": False, "error": reason, "attempts": attempts}
        finally:
            params.link_spheres.copy_(original)
            self._update_world(planner, description["world"])

    def close(self):
        planners, self.planners = self.planners, {}
        cached, self.planner_cache = self.planner_cache, {}
        errors = []
        unique = {id(planner): planner for planner in (*planners.values(), *cached.values())}
        for planner in unique.values():
            try:
                planner.destroy()
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup("cuRobo cleanup failed", errors)


@dataclass(frozen=True)
class _ColliderGeometry:
    vertices: tuple
    faces: tuple
    bounds: tuple | None
    spheres: tuple


class PlanningGeometryCache:
    """Share owned, immutable collider data while live planning scenes reference it."""

    def __init__(self, directory, *, persistent_directory=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.colliders = WeakValueDictionary()
        self.hits = self.misses = self.exports = self.disk_hits = 0
        self.persistent_directory = None
        if persistent_directory is not None:
            from importlib.metadata import version

            fingerprint = sha256(Path(__file__).read_bytes())
            for package in ("numpy", "scipy", "trimesh"):
                fingerprint.update(f"{package}={version(package)}".encode())
            self.persistent_directory = Path(persistent_directory) / fingerprint.hexdigest()
            self.persistent_directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def signature(prim, relative, cover):
        import numpy as np
        from pxr import UsdGeom, UsdPhysics

        digest = sha256()
        digest.update(str(prim.GetTypeName()).encode())
        digest.update(np.asarray(relative, dtype="<f8").tobytes())
        digest.update(json.dumps(cover, sort_keys=True, separators=(",", ":")).encode())
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            for value in (
                mesh.GetPointsAttr().Get(),
                mesh.GetFaceVertexCountsAttr().Get(),
                mesh.GetFaceVertexIndicesAttr().Get(),
            ):
                array = np.asarray(value)
                digest.update(str((array.dtype.str, array.shape)).encode())
                digest.update(array.tobytes())
            digest.update(str(mesh.GetOrientationAttr().Get()).encode())
            digest.update(
                str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()).encode()
            )
        else:
            for name in ("size", "radius", "height", "axis"):
                attribute = prim.GetAttribute(name)
                digest.update(repr(attribute.Get() if attribute else None).encode())
        return digest.digest()

    def get(self, key):
        value = self.colliders.get(key)
        if value is None and self.persistent_directory is not None:
            file = self.persistent_directory / (key.hex() + ".npz")
            if file.exists():
                import numpy as np

                with np.load(file, allow_pickle=False) as arrays:
                    value = _ColliderGeometry(
                        tuple(map(tuple, arrays["vertices"].tolist())),
                        tuple(map(tuple, arrays["faces"].tolist())),
                        tuple(map(tuple, arrays["bounds"].tolist()))
                        if arrays["bounds"].size
                        else None,
                        tuple(map(tuple, arrays["spheres"].tolist())),
                    )
                self.colliders[key] = value
                self.disk_hits += 1
        if value is None:
            self.misses += 1
        else:
            self.hits += 1
        return value

    def store(self, key, vertices, faces, bounds, spheres):
        value = _ColliderGeometry(
            tuple(tuple(float(v) for v in p) for p in vertices),
            tuple(tuple(int(v) for v in face) for face in faces),
            tuple(tuple(p) for p in bounds) if bounds is not None else None,
            tuple(tuple(p) for p in spheres),
        )
        self.colliders[key] = value
        if self.persistent_directory is not None:
            import tempfile

            import numpy as np

            file = self.persistent_directory / (key.hex() + ".npz")
            with tempfile.NamedTemporaryFile(
                dir=self.persistent_directory, suffix=".npz", delete=False
            ) as stream:
                temporary = Path(stream.name)
                try:
                    np.savez(
                        stream,
                        vertices=np.asarray(value.vertices, dtype="<f8").reshape(-1, 3),
                        faces=np.asarray(value.faces, dtype="<i8").reshape(-1, 3),
                        bounds=np.asarray(
                            value.bounds if value.bounds is not None else (), dtype="<f8"
                        ).reshape(-1, 3),
                        spheres=np.asarray(value.spheres, dtype="<f8").reshape(-1, 4),
                    )
                except BaseException:
                    temporary.unlink(missing_ok=True)
                    raise
            temporary.replace(file)
        return value

    def export(self, vertices, triangles):
        import numpy as np

        digest = sha256(np.asarray(vertices, dtype="<f8").tobytes())
        digest.update(np.asarray(triangles, dtype="<i8").tobytes())
        file = self.directory / (digest.hexdigest() + ".obj")
        if not file.exists():
            content = "".join(f"v {x} {y} {z}\n" for x, y, z in vertices)
            content += "".join(f"f {a} {b} {c}\n" for a, b, c in triangles)
            temporary = file.with_suffix(".obj.tmp")
            temporary.write_text(content, encoding="ascii")
            temporary.replace(file)
            self.exports += 1
        return file


class PlanningScene:
    """Export authored colliders, retaining dynamic root transforms and entity identities."""

    def __init__(self, world, output_dir, *, compact_attachment_cover=False, geometry_cache=None):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        self.world, self.Gf = world, Gf
        self.compact_attachment_cover = compact_attachment_cover
        self.parts = []
        self.covers = {}
        self.bounds = {}
        self.collider_meshes = {}
        self.joint_edges = []
        self.support_contacts = {}
        self._contact_top_cache = {}
        self.mounted = {
            name
            for name, obj in world.scene.objects.items()
            if obj.spec.parameters.get("parent_entity") == world.robot.robot_id
        }
        directory = Path(output_dir) / "planning_geometry"
        directory.mkdir(parents=True, exist_ok=True)
        self.geometry_dir = directory
        started = perf_counter()
        geometry_cache = geometry_cache or PlanningGeometryCache(directory)
        self.geometry_cache = geometry_cache
        self._geometry_refs = []
        previous = (geometry_cache.hits, geometry_cache.misses, geometry_cache.exports)
        geometry_s = 0.0
        cache = UsdGeom.XformCache()
        roots = {
            name: obj.prim_path
            + (
                "/fixed"
                if name in self.mounted
                else "/moving"
                if obj.spec.role == "mechanism"
                else ""
            )
            for name, obj in world.scene.objects.items()
        }
        # Contact permissions can apply to a support without also permitting its guards.
        self.part_owners = {}
        collision_groups = {}
        for name, obj in world.scene.objects.items():
            for group, children in obj.spec.parameters.get("planning_collision_groups", {}).items():
                identity = f"{name}/{group}"
                roots[identity] = roots[name]
                self.part_owners[identity] = name
                collision_groups.update(((name, child), identity) for child in children)
        loader = getattr(world.scene, "loader", None)
        namespace = getattr(loader, "namespace", None)
        layout = getattr(loader, "data", {})
        for role, description in layout.get("roles", {}).items():
            body = description.get("bodies", {}).get("root")
            if body and body not in roots.values():
                roots[f"fixture:{role}"] = body
        support_path = (namespace + "/Static" if namespace else "/World") + "/Workcell/TableSupport"
        if (
            world.sim.stage.GetPrimAtPath(support_path).IsValid()
            and support_path not in roots.values()
        ):
            roots["fixture:table_support"] = support_path
        if namespace:
            root = world.sim.stage.GetPrimAtPath(namespace)
            if not root.IsValid():
                raise ValueError(f"planning scene namespace does not exist: {namespace}")
            prims = Usd.PrimRange(root, Usd.TraverseInstanceProxies())
        else:
            prims = Usd.PrimRange.Stage(world.sim.stage, Usd.TraverseInstanceProxies())
        groups = {}
        for prim in prims:
            if prim.IsA(UsdPhysics.Joint):
                joint = UsdPhysics.Joint(prim)
                names = []
                for relation in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                    targets = relation.GetTargets()
                    names.append(
                        next(
                            (
                                name
                                for name, root in roots.items()
                                if targets and str(targets[0]) == root
                            ),
                            None,
                        )
                    )
                if all(names) and names[0] != names[1]:
                    self.joint_edges.append((*names, joint))
                continue
            path = str(prim.GetPath())
            robot_part = path.startswith(world.robot.prim_path + "/") and not any(
                path.startswith(roots[name] + "/") for name in self.mounted
            )
            if robot_part or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                continue
            name = next(
                (n for n, p in roots.items() if path == p or path.startswith(p + "/")),
                "environment",
            )
            # Authored part names can own a subtree of collision meshes.
            owner = name
            child = prim
            while child and str(child.GetPath()) != roots.get(owner):
                group = collision_groups.get((owner, child.GetName()))
                if group:
                    name = group
                    break
                child = child.GetParent()
            root_path = roots.get(name, path)
            root = world.sim.stage.GetPrimAtPath(root_path)
            transform = cache.GetLocalToWorldTransform(prim)
            root_transform = cache.GetLocalToWorldTransform(root)
            root_pose = self._pose(root_transform)
            rigid = Gf.Transform()
            rigid.SetTranslation(Gf.Vec3d(*root_pose.position_m))
            rigid.SetRotation(
                Gf.Rotation(
                    Gf.Quatd(
                        root_pose.orientation_wxyz[0], Gf.Vec3d(*root_pose.orientation_wxyz[1:])
                    )
                )
            )
            # Preserve authored root scale in mesh vertices, not in a rigid pose.
            relative = transform * rigid.GetMatrix().GetInverse()
            geometry_started = perf_counter()
            owner = self.part_owners.get(name, name)
            obj = world.scene.objects.get(owner)
            parameters = obj.spec.parameters if obj is not None else {}
            thin_radius = parameters.get("thin_attachment_radius_m", 0.006)
            collider = str(prim.GetPath().MakeRelativePath(root.GetPath()))
            thin_radius = parameters.get("thin_attachment_radius_by_collider_m", {}).get(
                collider, thin_radius
            )
            is_simplified = bool(
                parameters.get("simplify_concave_collider", False)
                or parameters.get("simplify_convex_collider", False)
            )
            cover = {
                "enabled": name in roots,
                "compact": self.compact_attachment_cover,
                "thin_radius": thin_radius,
                **({"simplified_convex_cover": True} if is_simplified else {}),
                **{
                    key: parameters.get(key)
                    for key in (
                        "mesh_attachment_radius_m",
                        "mesh_attachment_min_cells",
                        "mesh_attachment_bottom_margin_m",
                        "mesh_attachment_bottom_z_m",
                        "mesh_attachment_convex_cells",
                        "mesh_attachment_clip_cells",
                    )
                },
            }
            key = geometry_cache.signature(prim, relative, cover)
            geometry = geometry_cache.get(key)
            if geometry is None:
                spheres = ()
                lower = upper = None
                points, faces = [], []
                if prim.IsA(UsdGeom.Mesh):
                    mesh = UsdGeom.Mesh(prim)
                    points = list(mesh.GetPointsAttr().Get())
                    counts, indices = (
                        mesh.GetFaceVertexCountsAttr().Get(),
                        mesh.GetFaceVertexIndicesAttr().Get(),
                    )
                    cursor = 0
                    for count in counts:
                        for i in range(1, count - 1):
                            faces.append(
                                (indices[cursor], indices[cursor + i], indices[cursor + i + 1])
                            )
                        cursor += count
                    if mesh.GetOrientationAttr().Get() == "leftHanded":
                        faces = [(a, c, b) for a, b, c in faces]
                    if (
                        UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
                        == "convexHull"
                    ):
                        # PhysX cooks a hull, not the raw (possibly concave) authored surface.
                        # Preserve that declared approximation in planning and motion sweeps.
                        import numpy as np
                        from scipy.spatial import ConvexHull

                        vertices = np.asarray(points, dtype=float)
                        hull = ConvexHull(vertices)
                        triangles = vertices[hull.simplices]
                        normals = np.cross(
                            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
                        )
                        faces = []
                        for face, equation, normal in zip(
                            hull.simplices, hull.equations, normals, strict=True
                        ):
                            a, b, c = (int(index) for index in face)
                            faces.append((a, c, b) if normal @ equation[:3] < 0 else (a, b, c))
                elif prim.IsA(UsdGeom.Cube):
                    half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
                    points = [
                        Gf.Vec3d(x * half, y * half, z * half)
                        for x, y, z in (
                            (-1, -1, -1),
                            (1, -1, -1),
                            (1, 1, -1),
                            (-1, 1, -1),
                            (-1, -1, 1),
                            (1, -1, 1),
                            (1, 1, 1),
                            (-1, 1, 1),
                        )
                    ]
                    faces = [
                        (0, 2, 1),
                        (0, 3, 2),
                        (4, 5, 6),
                        (4, 6, 7),
                        (0, 1, 5),
                        (0, 5, 4),
                        (1, 2, 6),
                        (1, 6, 5),
                        (2, 3, 7),
                        (2, 7, 6),
                        (3, 0, 4),
                        (3, 4, 7),
                    ]
                elif (
                    prim.IsA(UsdGeom.Capsule)
                    or prim.IsA(UsdGeom.Cylinder)
                    or prim.IsA(UsdGeom.Sphere)
                ):
                    from math import cos, pi, sin

                    shape = (
                        UsdGeom.Capsule(prim)
                        if prim.IsA(UsdGeom.Capsule)
                        else UsdGeom.Cylinder(prim)
                        if prim.IsA(UsdGeom.Cylinder)
                        else UsdGeom.Sphere(prim)
                    )
                    radius = shape.GetRadiusAttr().Get()
                    height = 0 if prim.IsA(UsdGeom.Sphere) else shape.GetHeightAttr().Get() / 2
                    axis = "Z" if prim.IsA(UsdGeom.Sphere) else shape.GetAxisAttr().Get()
                    scale = 1 / (cos(pi / 16) * cos(pi / 16))
                    if prim.IsA(UsdGeom.Cylinder):
                        rings = [(radius * scale, -height), (radius * scale, height)]
                    else:
                        rings = [
                            (
                                radius * scale * sin(i * pi / 8),
                                radius * scale * cos(i * pi / 8) + (height if i <= 4 else -height),
                            )
                            for i in range(9)
                        ]
                        if height:
                            rings.insert(5, (radius * scale, -height))
                    for r, z in rings:
                        for i in range(16):
                            p = [r * cos(i * pi / 8), r * sin(i * pi / 8), z]
                            if axis == "X":
                                p = [p[2], p[0], p[1]]
                            elif axis == "Y":
                                p = [p[0], p[2], p[1]]
                            points.append(Gf.Vec3d(*p))
                    for j in range(len(rings) - 1):
                        for i in range(16):
                            a, b = j * 16 + i, j * 16 + (i + 1) % 16
                            faces.extend(((a, b, b + 16), (a, b + 16, a + 16)))
                    if prim.IsA(UsdGeom.Cylinder):
                        faces.extend((0, i + 1, i) for i in range(1, 15))
                        faces.extend((16, 16 + i, 17 + i) for i in range(1, 15))
                    if (not prim.IsA(UsdGeom.Cylinder)) != (axis == "Y"):
                        faces = [(a, c, b) for a, b, c in faces]
                else:
                    raise ValueError(
                        f"unsupported planning collider: {path} ({prim.GetTypeName()})"
                    )
                if not points or not faces:
                    raise ValueError(f"empty planning collider: {path}")
                vertices = [relative.Transform(Gf.Vec3d(*p)) for p in points]
                if name in roots:
                    lower = [min(p[i] for p in vertices) for i in range(3)]
                    upper = [max(p[i] for p in vertices) for i in range(3)]
                    if prim.IsA(UsdGeom.Sphere):
                        import numpy as np

                        # A rolling sphere must not inherit an inflated, rotating box cover.
                        linear = np.asarray(relative, dtype=float)[:3, :3]
                        radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get() * np.linalg.norm(
                            linear, 2
                        )
                        spheres = [[*relative.Transform(Gf.Vec3d(0)), float(radius)]]
                    elif prim.IsA(UsdGeom.Cube):
                        spheres = _cube_spheres(
                            relative,
                            UsdGeom.Cube(prim).GetSizeAttr().Get() / 2,
                            thin_radius,
                            compact=self.compact_attachment_cover,
                        )
                    else:
                        radius = (
                            obj.spec.parameters.get("mesh_attachment_radius_m") if obj else None
                        )
                        spheres = _box_spheres(
                            lower,
                            upper,
                            max_radius=radius,
                            min_cells=obj.spec.parameters.get("mesh_attachment_min_cells")
                            if obj
                            else None,
                            compact=self.compact_attachment_cover,
                        )
                        convex_cells = (
                            obj.spec.parameters.get("mesh_attachment_convex_cells", False)
                            if obj
                            else False
                        )
                        if type(convex_cells) is not bool:
                            raise ValueError("mesh_attachment_convex_cells must be boolean")
                        is_simplified = obj is not None and bool(
                            obj.spec.parameters.get("simplify_concave_collider", False)
                            or obj.spec.parameters.get("simplify_convex_collider", False)
                        )
                        if convex_cells:
                            spheres = _convex_mesh_spheres(
                                vertices,
                                radius,
                                min_cells=obj.spec.parameters.get("mesh_attachment_min_cells"),
                                compact=self.compact_attachment_cover,
                            )
                        clip_cells = (
                            obj.spec.parameters.get("mesh_attachment_clip_cells", False)
                            if obj
                            else False
                        )
                        if type(clip_cells) is not bool:
                            raise ValueError("mesh_attachment_clip_cells must be boolean")
                        if clip_cells:
                            if not convex_cells:
                                raise ValueError("clipped cells require a convex mesh cover")
                            from rbench.motion.attachment_cover import clipped_cover

                            spheres, _ = clipped_cover(vertices, spheres)
                            spheres = spheres.tolist()
                        padding = (
                            obj.spec.parameters.get("mesh_attachment_bottom_margin_m")
                            if obj
                            else None
                        )
                        bottom = None
                        if padding is not None:
                            bottom = obj.spec.parameters.get("mesh_attachment_bottom_z_m")
                            if (
                                type(padding) not in (int, float)
                                or not isfinite(padding)
                                or not 0 < padding <= 0.02
                                or type(bottom) not in (int, float)
                                or not isfinite(bottom)
                                or bottom > lower[2] + 1e-6
                            ):
                                raise ValueError(
                                    "invalid declared mesh attachment bottom or margin"
                                )
                            if (
                                not is_simplified
                                and min(s[2] - s[3] for s in spheres) < bottom - padding
                            ):
                                limit = padding + lower[2] - bottom
                                spheres = _box_spheres(
                                    lower,
                                    upper,
                                    max_radius=min(radius, limit) if radius else limit,
                                    min_cells=obj.spec.parameters.get("mesh_attachment_min_cells")
                                    if obj
                                    else None,
                                    compact=self.compact_attachment_cover,
                                )
                        if is_simplified and not convex_cells and not clip_cells:
                            spheres = _simplified_convex_spheres(
                                vertices,
                                max_radius=radius,
                                bottom=bottom,
                                padding=padding,
                                min_cells=obj.spec.parameters.get("mesh_attachment_min_cells")
                                if obj
                                else None,
                                compact=self.compact_attachment_cover,
                            )
                if relative.GetDeterminant() < 0:
                    faces = [(a, c, b) for a, b, c in faces]
                geometry = geometry_cache.store(
                    key, vertices, faces, (lower, upper) if name in roots else None, spheres
                )
            self._geometry_refs.append(geometry)
            if name in roots:
                lower, upper = (list(v) for v in geometry.bounds)
                for identity in {name, owner}:
                    self.covers.setdefault(identity, []).extend(list(p) for p in geometry.spheres)
                    group_lower, group_upper = lower, upper
                    if identity in self.bounds:
                        old_lower, old_upper = self.bounds[identity]
                        group_lower = [min(a, b) for a, b in zip(lower, old_lower)]
                        group_upper = [max(a, b) for a, b in zip(upper, old_upper)]
                    self.bounds[identity] = (group_lower, group_upper)
                self.collider_meshes.setdefault(name, []).append(
                    (list(geometry.vertices), list(geometry.faces))
                )
            vertices, triangles, origin = groups.setdefault(
                name, ([], [], root_pose if name in roots else Pose((0, 0, 0)))
            )
            offset = len(vertices)
            vertices.extend(
                geometry.vertices
                if name in roots
                else (root_pose.apply(p) for p in geometry.vertices)
            )
            triangles.extend(tuple(v + 1 + offset for v in face) for face in geometry.faces)
            geometry_s += perf_counter() - geometry_started
        merge_started = perf_counter()
        # Geometry stays root-local for each entity, preserving measured instance poses.
        self.parts = []
        self.supports = {}
        self.surface_ids = set()
        for name, (vertices, triangles, origin) in groups.items():
            file = geometry_cache.export(vertices, triangles)
            self.parts.append((name, file, origin))
            obj = world.scene.objects.get(name)
            if obj is not None and obj.spec.role == "static":
                self.surface_ids.add(name)
            if (obj is not None and obj.spec.role == "conveyor") or name in {
                "fixture:table_slab",
                "fixture:table_support",
                "table_support",
            }:
                points = [origin.apply(point) for point in vertices]
                self.supports[name] = (
                    [min(p[i] for p in points) for i in range(3)],
                    [max(p[i] for p in points) for i in range(3)],
                )

        self._support_tracked_names = tuple(
            name for name, obj in world.scene.objects.items() if getattr(obj, "support_names", ())
        )
        self.timings = {
            "collider_prepare_s": geometry_s,
            "merge_export_s": perf_counter() - merge_started,
            "total_s": perf_counter() - started,
            "collider_hits": geometry_cache.hits - previous[0],
            "collider_misses": geometry_cache.misses - previous[1],
            "new_mesh_exports": geometry_cache.exports - previous[2],
            "live_cache_entries": len(geometry_cache.colliders),
        }

    def observe_support_contacts(self, state):
        if not hasattr(self, "support_contacts"):
            self.support_contacts = {}
        bounds = self.bounds
        entities = state["entities"]
        names = getattr(self, "_support_tracked_names", None)
        for name in names if names is not None else entities:
            item = entities.get(name)
            if item is None:
                continue
            sc = item.get("support_contact_n")
            if not sc:
                continue
            for support, force in sc.items():
                if force > 0.01 and support in bounds:
                    self.support_contacts.setdefault(name, set()).add(support)

    def support_permissions(self, held, state):
        item = state["entities"][held]
        p = item["position"]
        if held in self.bounds:
            pose = self._object_pose(item)
            lower, upper = self.bounds[held]
            bottom = min(pose.apply(point)[2] for point in product(*zip(lower, upper)))
        else:
            half = item.get("extents", item["half_size"])
            bottom = p[2] - half[2]
        supports = dict(self.supports)
        measured_supports = {
            name
            for name, force in item.get("support_contact_n", {}).items()
            if force > 0.01 and name in self.bounds
        }
        remembered = getattr(self, "support_contacts", {}).get(held, set())
        measured_supports |= remembered
        for name in self.surface_ids | measured_supports:
            surface = state["entities"].get(name, {})
            if "floor_z" not in surface:
                continue
            center, size = surface["position"], surface.get("extents", surface["half_size"])
            supports[name] = (
                [center[i] - size[i] for i in (0, 1)] + [surface["floor_z"]],
                [center[i] + size[i] for i in (0, 1)] + [surface["floor_z"]],
            )
        permissions = tuple(
            (name, ("held_object",))
            for name, (lower, upper) in supports.items()
            if abs(bottom - upper[2]) < 0.025 and all(lower[i] <= p[i] <= upper[i] for i in (0, 1))
        )
        remembered.intersection_update(name for name, _ in permissions)
        return permissions

    def _pose(self, transform):
        value = self.Gf.Transform(transform)
        q = value.GetRotation().GetQuat()
        return Pose(tuple(value.GetTranslation()), (q.GetReal(), *q.GetImaginary()))

    def _object_pose(self, item):
        rotation = item.get("rotation")
        if rotation is None:
            return Pose(tuple(item["position"]))
        # USD matrices use row vectors; snapshot rotation uses column vectors.
        matrix = self.Gf.Matrix3d(*[rotation[j][i] for i in range(3) for j in range(3)])
        q = matrix.ExtractRotation().GetQuat()
        return Pose(tuple(item["position"]), (q.GetReal(), *q.GetImaginary()))

    def contact_tops(self, state):
        """Measured body pose plus authored colliders supplies missing vertical dimensions."""
        entities = state["entities"]
        names = getattr(self, "_contact_top_names", None)
        if names is None:
            names = self._contact_top_names = tuple(
                name
                for name, item in entities.items()
                if name in self.bounds and len(item.get("half_size", ())) == 2
            )
        if not names:
            return {}
        tops = {}
        for name in names:
            item = entities.get(name)
            if item is not None:
                lower, upper = self.bounds[name]
                rotation = item.get("rotation")
                row = rotation[2] if rotation is not None else (0.0, 0.0, 1.0)
                # The maximum affine height over a box occurs at its signed corner.
                tops[name] = item["position"][2] + sum(
                    coefficient * (hi if coefficient >= 0 else lo)
                    for coefficient, lo, hi in zip(row, lower, upper)
                )
        return tops

    def __call__(self, state, contacts=(), held=None):
        index = getattr(self.world.robot, "env_index", 0)
        base = Pose(
            tuple(self.world.robot.articulation.data.root_pos_w[index].cpu().tolist()),
            tuple(self.world.robot.articulation.data.root_quat_w[index].cpu().tolist()),
        )
        carried = set()
        obj = self.world.scene.objects.get(held) if held else None
        if obj and obj.spec.parameters.get("carry_jointed_links", False):
            connected = {held}
            while True:
                before = len(connected)
                for first, second, joint in self.joint_edges:
                    if joint.GetJointEnabledAttr().Get() is not False and (
                        first in connected or second in connected
                    ):
                        connected.update((first, second))
                if len(connected) == before:
                    break
            carried.update(connected - {held})
        if obj and obj.spec.parameters.get("carry_supported_objects", False):
            carried |= measured_carried_entities(
                state,
                held,
                contacts,
                recursive=bool(obj.spec.parameters.get("carry_support_chains", False)),
            )
        meshes, identities, dynamic = {}, {}, {}
        prediction = state.get("free_loop", {}).get("motion_prediction")
        for index, (name, file, initial) in enumerate(self.parts):
            owner = self.part_owners.get(name, name)
            if owner == held or owner in self.mounted or owner in carried:
                continue
            item = state["entities"].get(owner)
            pose = self._object_pose(item) if item and "position" in item else initial
            pose = pose.relative_to(base)
            key = f"part_{index}"
            meshes[key] = {
                "file_path": str(file),
                "pose": [*pose.position_m, *pose.orientation_wxyz],
            }
            identities[key] = name
            if prediction and owner in prediction["centers_local"] and item:
                from dataclasses import asdict

                dynamic[key] = {
                    "geometry": prediction["geometry"],
                    "pose_world": asdict(self._object_pose(item)),
                    "center_local": prediction["centers_local"][owner],
                    "velocity_world_m_s": item.get("velocity", (0, 0, 0)),
                    "angular_velocity_world_rad_s": item.get("angular_velocity", (0, 0, 0)),
                    "base_pose": asdict(base),
                }
                # Optional task model for bodies constrained by a measured
                # support. Other entities retain their raw measured motion.
                override = prediction.get("motion_overrides", {}).get(owner, {})
                for field in ("velocity_world_m_s", "angular_velocity_world_rad_s"):
                    if field in override:
                        dynamic[key][field] = override[field]
            horizon = state.get("_obstacle_horizon_s", 0)
            velocity = item.get("velocity", (0, 0, 0)) if item else (0, 0, 0)
            if horizon and sum(v * v for v in velocity) > 1e-6 and item:
                body_pose = self._object_pose(item)
                movement = [v * horizon for v in velocity]
                if all(
                    key in item
                    for key in (
                        "axis",
                        "travel_m",
                        "displacement_m",
                        "joint_velocity_m_s",
                    )
                ):
                    # A slider's transient velocity cannot take its body beyond the rail.
                    current = item["displacement_m"]
                    endpoint = max(
                        0,
                        min(
                            item["travel_m"],
                            current + item["joint_velocity_m_s"] * horizon,
                        ),
                    )
                    movement = [v * (endpoint - current) for v in item["axis"]]
                delta = body_pose.inverse().apply(
                    tuple(body_pose.position_m[i] + movement[i] for i in range(3))
                )
                for collider_index, (vertices, faces) in enumerate(self.collider_meshes[name]):
                    contents = _swept_mesh(vertices, faces, delta)
                    digest = sha256(contents.encode("ascii")).hexdigest()[:16]
                    sweep_key = f"sweep_{index}_{collider_index}_{digest}"
                    sweep_file = self.geometry_dir / f"{sweep_key}.obj"
                    if not sweep_file.exists():
                        sweep_file.write_text(contents, encoding="ascii")
                    meshes[sweep_key] = {
                        "file_path": str(sweep_file),
                        "pose": [*pose.position_m, *pose.orientation_wxyz],
                    }
                    identities[sweep_key] = name
        attachment = None
        if held or self.mounted:
            if held and self.mounted:
                raise ValueError(
                    "simultaneous mounted tool and grasped object needs a combined model"
                )
            held = held or next(iter(self.mounted))
            item = state["entities"][held]
            forces = item.get("contact_force_n") or {}
            if (
                held not in self.mounted
                and min(forces.get("left_finger_n", 0), forces.get("right_finger_n", 0)) <= 0.1
            ):
                raise ValueError("attachment requires measured two-finger contact")
            pose = self._object_pose(item).relative_to(base)
            half = item["half_size"]
            attachment = {
                "entity_id": held,
                "pose": [*pose.position_m, *pose.orientation_wxyz],
                "spheres": self.covers[held]
                if held in self.covers
                else _box_spheres([-v for v in half], half),
            }
            if carried:
                attachment["spheres"] = list(attachment["spheres"])
                attachment["carried_entities"] = sorted(carried)
                strict_cargo = bool(
                    obj and obj.spec.parameters.get("forbid_carried_robot_contact", False)
                )
                if strict_cargo:
                    attachment["strict_carried_robot_contact"] = True
                    attachment["carried_sphere_ranges"] = []
                root_pose = self._object_pose(item)
                for name in sorted(carried):
                    cargo = state["entities"][name]
                    relative = self._object_pose(cargo).relative_to(root_pose)
                    half = cargo["half_size"]
                    spheres = (
                        self.covers[name]
                        if name in self.covers
                        else _box_spheres([-v for v in half], half)
                    )
                    if strict_cargo:
                        attachment["carried_sphere_ranges"].append(
                            dict(
                                entity_id=name, start=len(attachment["spheres"]), count=len(spheres)
                            )
                        )
                    attachment["spheres"].extend(
                        [*relative.apply(sphere[:3]), sphere[3]] for sphere in spheres
                    )
        permissions = []
        for name, links in contacts:
            obj = self.world.scene.objects.get(name)
            group = obj.spec.parameters.get("planning_contact_group") if obj else None
            identity = f"{name}/{group}" if group else name
            if group and self.part_owners.get(identity) != name:
                raise ValueError(f"unknown contact collision group: {identity}")
            permissions.append({"entity_id": identity, "robot_links": list(links)})
        description = {
            "world": {"mesh": meshes},
            "obstacle_entities": identities,
            "permissions": permissions,
            "attachment": attachment,
            "sim_time_s": state["sim_time_s"],
        }
        if dynamic:
            description["dynamic_meshes"] = dynamic
        locked_positions = getattr(self.world.robot, "planning_locked_positions", None)
        if locked_positions is not None and "robot" in state:
            description["locked_joints"] = locked_positions(state)
        return description


def worker_main():
    import os
    import sys
    import tempfile

    from rbench.motion.planner_trace import worker_trace
    from rbench.runtime.resources import temporary_paths

    # stderr only: stdout is the planner protocol. This executes before importing
    # torch/cuRobo/Warp and their compiler subprocesses inherit these variables.
    print(
        "RBENCH_COMPILER_ENV "
        + json.dumps({**temporary_paths(os.environ), "gettempdir": tempfile.gettempdir()}),
        file=sys.stderr,
        flush=True,
    )

    backend, parallel_mode = None, False
    trace = worker_trace()

    def reply(value):
        wire = json.dumps(value, allow_nan=False)
        if trace:
            trace.packet("reply", wire + "\n")
        print("RBENCH_REPLY " + wire, flush=True)

    try:
        for line in sys.stdin:
            packet = json.loads(line)
            if trace:
                import time

                trace.packet("received", line)
                request_started = time.monotonic_ns()
                trace.event("request_started", command_id=packet.get("command_id"))
            try:
                if packet.get("type") == "initialize":
                    if packet.get("worker_kind") == "ik":
                        backend = IKBackend(packet["config"], packet["robot"])
                        backend.warm(packet["current"])
                        reply({"type": "ready", "metadata": backend.metadata})
                        continue
                    parallel_mode = packet.get("parallel", False)
                    if parallel_mode:
                        import torch

                        torch.set_num_threads(1)
                        torch.set_num_interop_threads(1)
                    backend = CuroboBackend(
                        packet["config"],
                        [packet["robot"]],
                        initial_scene=packet.get("scene"),
                        parallel=parallel_mode,
                    )
                    backend.diagnostic_trace = trace
                    if packet.get("scene") is not None:
                        planner = next(iter(backend.planners.values()))
                        backend._update_world(planner, packet["scene"]["world"])
                        joints = backend._joints(
                            [packet["current"]], packet["robot"]["joint_names"]
                        ).reorder(planner.kinematics.joint_names)
                        warm = planner.plan_cspace(joints, joints, max_attempts=1)
                        if warm is None or not bool(warm.success.any().item()):
                            raise RuntimeError("scene warmup rejected current robot state")
                    if parallel_mode:
                        backend.prewarm_scene(packet["scene"], packet["current"], packet["robot"])
                        backend.metadata.update(
                            torch_threads=backend.torch.get_num_threads(),
                            torch_interop_threads=backend.torch.get_num_interop_threads(),
                        )
                    reply({"type": "ready", "metadata": backend.metadata})
                elif packet.get("type") == "warm_world":
                    if backend is None:
                        raise RuntimeError("planner not initialized")
                    if not isinstance(backend, IKBackend) and packet.get("scene") is not None:
                        normalized = backend.SceneCfg.create(
                            packet["scene"]["world"]
                        ).get_collision_check_world()
                        for cached_planner in backend.planner_cache.values():
                            cached_planner.update_world(normalized)
                        backend.torch.cuda.synchronize(backend.device.device)
                    reply({"type": "warmed"})
                else:
                    if backend is None:
                        raise RuntimeError("planner not initialized")
                    if isinstance(backend, IKBackend):
                        reply({**backend.solve(packet), "command_id": packet["command_id"]})
                        continue
                    if packet.get("robot") is not None:
                        robot = packet["robot"]
                        if _model_identity(robot) != _model_identity(
                            backend.robots[robot["robot_id"]]
                        ):
                            raise ValueError("planner request changed the initialized robot model")
                        backend.robots[robot["robot_id"]] = robot
                    import os
                    import time

                    test_delay = float(os.environ.get("RBENCH_PLANNER_TEST_DELAY_S", "0"))
                    if not isfinite(test_delay) or not 0 <= test_delay <= 2:
                        raise ValueError("planner test delay must be in 0..2 seconds")
                    if test_delay:
                        if trace:
                            trace.event(
                                "test_delay_started",
                                command_id=packet["command_id"],
                                requested_delay_s=test_delay,
                            )
                        time.sleep(test_delay)
                        if trace:
                            trace.event("test_delay_finished", command_id=packet["command_id"])
                    reply(
                        {
                            **backend.plan(packet),
                            "command_id": packet["command_id"],
                            "identity": packet.get("identity"),
                        }
                    )
            except Exception as error:
                import traceback

                traceback.print_exc(file=sys.stderr)
                reply(
                    {
                        "success": False,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                        "command_id": packet.get("command_id"),
                        "identity": packet.get("identity"),
                    }
                )
            finally:
                if trace:
                    trace.event(
                        "request_finished",
                        command_id=packet.get("command_id"),
                        request_wall_s=(time.monotonic_ns() - request_started) / 1e9,
                    )
    finally:
        if backend:
            if backend.torch.cuda.is_initialized():
                backend.torch.cuda.synchronize(backend.device.device)
            backend.close()


if __name__ == "__main__":
    worker_main()
