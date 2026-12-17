"""Collision geometry, trajectory timing, and the planner geometry cache."""

import json
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import ceil, isfinite, sqrt
from pathlib import Path
from weakref import WeakValueDictionary

import numpy as np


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
        if (
            isinstance(start, (bool, np.bool_))
            or not isinstance(start, (int, np.integer))
            or isinstance(count, (bool, np.bool_))
            or not isinstance(count, (int, np.integer))
            or start < 0
            or count <= 0
        ):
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


def box_spheres(lower, upper, max_radius=None, *, min_cells=None, compact=False):
    """Cover each cell completely without inflating long, thin parts into large balls."""
    if min_cells is None:
        min_cells = 1 if max_radius and compact else 2
    if (
        isinstance(min_cells, (bool, np.bool_))
        or not isinstance(min_cells, (int, np.integer))
        or min_cells not in (1, 2)
    ):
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


def convex_mesh_spheres(vertices, max_radius, *, min_cells=None, compact=False):
    """Cover the convex hull while discarding grid cells proven outside it.

    Each retained sphere encloses a whole grid cell. A cell is discarded only
    if its minimum signed distance to a hull plane is positive, so this cannot
    remove any part of the collider's convex hull.
    """
    import numpy as np
    from scipy.spatial import ConvexHull

    if (
        isinstance(max_radius, (bool, np.bool_))
        or not isinstance(max_radius, (int, float, np.integer, np.floating))
        or not isfinite(max_radius)
        or max_radius <= 0
    ):
        raise ValueError("convex mesh cover requires a positive finite mesh_attachment_radius_m")
    points = np.asarray(vertices, dtype=float)
    hull = ConvexHull(points)
    lower, upper = points.min(axis=0), points.max(axis=0)
    spheres = np.asarray(
        box_spheres(lower, upper, max_radius, min_cells=min_cells, compact=compact)
    )
    counts = np.array([len(np.unique(spheres[:, axis])) for axis in range(3)])
    cell_half = (upper - lower) / (2 * counts)
    normals, offsets = hull.equations[:, :3], hull.equations[:, 3]
    minimum_distance = spheres[:, :3] @ normals.T + offsets - np.abs(normals) @ cell_half
    return spheres[np.all(minimum_distance <= 1e-9, axis=1)].tolist()


def simplified_convex_spheres(
    vertices, max_radius=None, *, bottom=None, padding=None, min_cells=None, compact=False
):
    """Prune outside-hull cells and refine only bottom-margin-violating Z-slices."""
    import numpy as np
    from scipy.spatial import ConvexHull

    pts = np.asarray(vertices, dtype=float)
    lower, upper = pts.min(axis=0), pts.max(axis=0)
    if len(pts) < 4:
        return box_spheres(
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
            box_spheres(lo.tolist(), hi.tolist(), max_radius=r, min_cells=mc, compact=cp)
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


def cube_spheres(transform, half, thin_radius=0.006, *, compact=False):
    """Conservatively cover cubes; assets may trade thin-wall inflation for fewer spheres."""
    if (
        isinstance(thin_radius, (bool, np.bool_))
        or not isinstance(thin_radius, (int, float, np.integer, np.floating))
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
        return box_spheres(
            [min(p[i] for p in vertices) for i in range(3)],
            [max(p[i] for p in vertices) for i in range(3)],
        )
    extent = [half * scale for scale in scales]
    spheres = box_spheres(
        [-v for v in extent],
        extent,
        max_radius=thin_radius if min(extent) <= 0.006 else None,
        compact=compact,
    )
    return [
        [*transform.Transform(Gf.Vec3d(*(sphere[i] / scales[i] for i in range(3)))), sphere[3]]
        for sphere in spheres
    ]


def swept_mesh(vertices, triangles, displacement):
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


@dataclass(frozen=True)
class ColliderGeometry:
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
                    value = ColliderGeometry(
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
        value = ColliderGeometry(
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
