"""Measured insert and recess geometry shared by assembly tasks."""

from collections import Counter
from functools import lru_cache
from math import cos, sin

import numpy as np

RECESS_MIN_PROJECTED_OVERLAP = 0.95


def rotate(xy, yaw):
    x, y = xy
    return [cos(yaw) * x - sin(yaw) * y, sin(yaw) * x + cos(yaw) * y]


def inside(points, polygon, tolerance_m=0.0):
    """Vectorized even/odd test, used for the actual transformed mesh silhouette."""
    result = np.zeros(len(points), dtype=bool)
    x, y = points[:, 0], points[:, 1]
    for a, b in zip(polygon, (*polygon[1:], polygon[0])):
        if a[1] == b[1]:
            continue
        result ^= ((a[1] > y) != (b[1] > y)) & (
            x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]
        )
    if tolerance_m > 0 and not result.all():
        boundary = np.asarray(polygon, dtype=float)
        edge = np.roll(boundary, -1, axis=0) - boundary
        outside = points[~result, :2]
        delta = outside[:, None, :] - boundary[None, :, :]
        fraction = np.clip((delta * edge).sum(2) / np.maximum((edge * edge).sum(1), 1e-20), 0, 1)
        distance = np.linalg.norm(delta - fraction[:, :, None] * edge, axis=2).min(1)
        result[~result] = distance <= tolerance_m
    return result


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def recess_mesh(prim, transform):
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    points = np.asarray([list(transform.Transform(p)) for p in mesh.GetPointsAttr().Get()])
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    triangles, at = [], 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        face = indices[at : at + count]
        triangles.extend((face[0], face[k], face[k + 1]) for k in range(1, count - 1))
        at += count
    return points, np.asarray(triangles, dtype=int)


def recess_opening(points, triangles):
    top = float(points[:, 2].max())
    cap = triangles[np.all(np.abs(points[triangles, 2] - top) < 1e-7, axis=1)]
    counts = Counter()
    for face in cap:
        for i, j in zip(face, np.roll(face, -1)):
            a, b = tuple(np.round(points[i, :2], 8)), tuple(np.round(points[j, :2], 8))
            counts[tuple(sorted((a, b)))] += 1
    adjacent = {}
    for (a, b), count in counts.items():
        if count == 1 and a != b:
            adjacent.setdefault(a, []).append(b)
            adjacent.setdefault(b, []).append(a)
    if not adjacent or any(len(v) != 2 for v in adjacent.values()):
        raise ValueError("Recess top must have closed mesh boundary loops")
    remaining, loops = set(adjacent), []
    while remaining:
        start = min(remaining)
        loop, previous, current = [], None, start
        while current in remaining:
            loop.append(current)
            remaining.remove(current)
            following = next(p for p in adjacent[current] if p != previous)
            previous, current = current, following
        polygon = np.asarray(loop)
        area = abs(_cross(polygon, np.roll(polygon, -1, axis=0)).sum()) / 2
        loops.append((area, polygon))
    if len(loops) != 2:
        raise ValueError("Expected one real opening in the matched insert")
    return min(loops, key=lambda pair: pair[0])[1], top


@lru_cache(maxsize=12)
def recess_geometry(workpiece_usd, receiver_usd):
    from pxr import Usd, UsdGeom, UsdPhysics

    def meshes(stage):
        cache = UsdGeom.XformCache()
        inverse = cache.GetLocalToWorldTransform(stage.GetDefaultPrim()).GetInverse()
        for prim in stage.Traverse():
            if (
                prim.IsA(UsdGeom.Mesh)
                and UsdGeom.Imageable(prim).ComputeVisibility() != "invisible"
            ):
                yield prim, cache.GetLocalToWorldTransform(prim) * inverse

    def contact_skin(stage):
        values = [
            p.GetAttribute("physxCollision:contactOffset").Get()
            for p in stage.Traverse()
            if p.GetAttribute("physxCollision:contactOffset").HasAuthoredValueOpinion()
        ]
        return max(values, default=0.02)

    workpiece = Usd.Stage.Open(workpiece_usd)
    receiver = Usd.Stage.Open(receiver_usd)
    rim_colliders = []
    moving = receiver.GetDefaultPrim().GetChild("moving")
    if moving:
        body_floor = moving.GetChild("body_floor")
        lining = body_floor.GetChild("Lining") if body_floor else None
        if lining:
            # Tool trays nest their original shell under body_floor. Its walls
            # rise above the lining, while any original floor is below it.
            bounds = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], False, True
            )
            lining_top = (
                bounds.ComputeRelativeBound(lining, moving).ComputeAlignedRange().GetMax()[2]
            )
            for prim in Usd.PrimRange(body_floor):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                    continue
                top = bounds.ComputeRelativeBound(prim, moving).ComputeAlignedRange().GetMax()[2]
                if top > lining_top:
                    rim_colliders.append(str(prim.GetPath().MakeRelativePath(moving.GetPath())))
        else:
            # The L-piece tray exposes its outer basket walls separately from
            # the bottom tiles and the shaped insert.
            for prim in Usd.PrimRange(moving):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                path = str(prim.GetPath().MakeRelativePath(moving.GetPath()))
                if (
                    path.startswith("basket_")
                    and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                ):
                    rim_colliders.append(path)

    vertices, faces = [], []
    offset = 0
    for prim, transform in meshes(workpiece):
        points, triangles = recess_mesh(prim, transform)
        vertices.append(points)
        faces.append(triangles + offset)
        offset += len(points)
    points, triangles = np.concatenate(vertices), np.concatenate(faces)
    for prim, transform in meshes(receiver):
        if prim.GetName() in ("MatchedInsert", "insert_visual"):
            opening, rim = recess_opening(*recess_mesh(prim, transform))
            return RecessGeometry(
                points,
                triangles,
                opening,
                rim,
                contact_skin(workpiece) + contact_skin(receiver),
                rim_colliders=rim_colliders,
            )
    raise ValueError(f"No visible matched insert in {receiver_usd}")


class RecessGeometry:
    def __init__(self, points, triangles, opening, rim, contact_skin=0, *, rim_colliders=()):
        self.points, self.opening, self.rim = points, opening, rim
        self.contact_skin = contact_skin
        self.rim_colliders = frozenset(rim_colliders)
        faces = points[triangles]
        self.normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        directed_edges = np.stack((triangles, np.roll(triangles, -1, axis=1)), axis=-1).reshape(
            -1, 2
        )
        edges = np.sort(directed_edges, axis=1)
        # Join coincident USD vertices before finding the projected silhouette.
        _, vertex_ids, indices = np.unique(
            np.round(points, 9), axis=0, return_index=True, return_inverse=True
        )
        keys = indices[edges]
        keys.sort(axis=1)
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        self.edges, self.edge_faces = edges[order], np.repeat(np.arange(len(triangles)), 3)[order]
        sorted_keys = keys[order]
        self.starts = np.r_[0, np.flatnonzero(np.any(np.diff(sorted_keys, axis=0), axis=1)) + 1]
        self.counts = np.diff(np.r_[self.starts, len(edges)])
        forward = indices[directed_edges[:, 0]] < indices[directed_edges[:, 1]]
        self._edge_directions = np.where(forward[order], 1, -1).astype(np.int8)
        self._area_edges = vertex_ids[sorted_keys[self.starts]]
        self._opening_edges = np.stack((opening, np.roll(opening, -1, axis=0)), axis=1)
        self._overlap_cache = None
        self._projection_cache = {}
        from scipy.spatial import ConvexHull, QhullError

        try:
            self.support = points[ConvexHull(points).vertices]
        except QhullError:
            self.support = points
        self.radius = float(np.linalg.norm(points, axis=1).max())

    @staticmethod
    def _scan_crossings(edges, winding, pitch):
        """Return signed intersections with the horizontal scanline at each cell center."""
        a, b = edges.transpose(1, 0, 2)
        dy = b[:, 1] - a[:, 1]
        first, stop = np.ceil(
            np.stack((np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1]))) / pitch - 0.5
        ).astype(int)
        counts = stop - first
        selected = np.repeat(np.arange(len(edges)), counts)
        offsets = np.cumsum(counts) - counts
        rows = first[selected] + np.arange(len(selected)) - offsets[selected]
        weights = np.where(dy < 0, winding, -winding)
        x = a[selected, 0] + (((rows + 0.5) * pitch - a[selected, 1]) / dy[selected]) * (
            b[selected, 0] - a[selected, 0]
        )
        return rows, x, weights[selected]

    @lru_cache(maxsize=24)
    def _opening_crossings(self, pitch):
        return self._scan_crossings(
            self._opening_edges, np.ones(len(self.opening), dtype=int), pitch
        )

    def _scan_overlap(self, edges, winding, pitch):
        rows, x, weights = self._scan_crossings(edges, winding, pitch)
        slot_rows, slot_x, slot_weights = self._opening_crossings(pitch)
        rows, x = np.r_[rows, slot_rows], np.r_[x, slot_x]
        order = np.lexsort((x, rows))
        part = np.cumsum(np.r_[weights, np.zeros_like(slot_weights)][order])[:-1]
        slot = np.cumsum(np.r_[np.zeros_like(weights), slot_weights][order])[:-1]
        widths = np.diff(x[order])
        covered = (part > 0) & (np.diff(rows[order]) == 0)
        total = widths[covered].sum()
        return float(widths[covered & (slot != 0)].sum() / total) if total > 0 else 0.0

    def projected_overlap(self, item, receiver):
        """Return the fraction of the tool silhouette inside the slot, and its lowest Z."""
        slot_rotation = np.asarray(receiver["rotation"])
        rotation = np.asarray(item["rotation"]).T @ slot_rotation
        position = (np.asarray(item["position"]) - receiver["position"]) @ slot_rotation
        bottom = float((self.support @ rotation[:, 2]).min() + position[2])
        pose = (*rotation[:, :2].ravel(), *position[:2])
        quant_pose = (
            round(float(rotation[0, 0]), 4),
            round(float(rotation[0, 1]), 4),
            round(float(rotation[1, 0]), 4),
            round(float(rotation[1, 1]), 4),
            round(float(rotation[2, 0]), 4),
            round(float(rotation[2, 1]), 4),
            round(float(position[0]), 4),
            round(float(position[1]), 4),
        )
        if self._overlap_cache is not None:
            cached_exact, cached_quant, cached_overlap = self._overlap_cache
            if cached_exact == pose:
                return cached_overlap, bottom
            if (
                abs(cached_overlap - RECESS_MIN_PROJECTED_OVERLAP) > 0.015
                and cached_quant == quant_pose
            ):
                return cached_overlap, bottom
        # Reuse the containment check's certified clearance for fully seated tools.
        if self.project(item, receiver)[0]:
            self._overlap_cache = (pose, quant_pose, 1.0)
            return 1.0, bottom

        # Each projected triangle contributes positive winding to its interior.
        # Welded interior edges cancel, and any positive winding counts once,
        # including where visible surfaces overlap in the projection.
        faces = np.sign(np.einsum("ij,j->i", self.normals, rotation[:, 2])).astype(np.int8)
        winding = np.add.reduceat(
            faces[self.edge_faces] * self._edge_directions, self.starts, dtype=np.int32
        )
        active = winding != 0
        edges = self.points[self._area_edges[active]] @ rotation[:, :2] + position[:2]
        overlap = self._scan_overlap(edges, winding[active], 0.0001)
        if abs(overlap - RECESS_MIN_PROJECTED_OVERLAP) <= 0.002:
            overlap = self._scan_overlap(edges, winding[active], 0.000025)
        self._overlap_cache = (pose, quant_pose, overlap)
        return overlap, bottom

    def _opening_edge_distances(self, points):
        a = self.opening
        d = np.roll(a, -1, axis=0) - a
        delta = points[:, None, :] - a[None, :, :]
        u = np.clip((delta * d).sum(2) / (d * d).sum(1), 0, 1)
        return np.linalg.norm(delta - u[:, :, None] * d, axis=2)

    def _distance_torecess_opening(self, points):
        return self._opening_edge_distances(points).min(axis=1)

    def _signed_opening_distance(self, points):
        distance = self._distance_torecess_opening(points)
        return np.where(inside(points, self.opening), -distance, distance)

    def _fits_with_outline_tolerance(self, boundary, edge_indices, tolerance_m):
        distances = self._signed_opening_distance(boundary)
        if distances.max() > tolerance_m:
            return False, float(distances.max() - tolerance_m)
        a, b = boundary[edge_indices[:, 0]], boundary[edge_indices[:, 1]]
        da, db = distances[edge_indices[:, 0]], distances[edge_indices[:, 1]]
        margin = float("inf")
        while True:
            length = np.linalg.norm(b - a, axis=1)
            # Signed distance is 1-Lipschitz. The two endpoint bounds
            # certify whole edges, including edges crossing a concave corner.
            upper = (da + db + length) * 0.5
            uncertain = upper > tolerance_m
            if uncertain.any():
                # Distance to any one wall segment is convex along the tool edge.
                # This also certifies long edges parallel to a wall at the limit.
                wall_bound = np.maximum(
                    self._opening_edge_distances(a[uncertain]),
                    self._opening_edge_distances(b[uncertain]),
                ).min(axis=1)
                upper[uncertain] = np.minimum(upper[uncertain], wall_bound)
                uncertain = upper > tolerance_m
            margin = min(
                margin, float(np.min(tolerance_m - upper, where=~uncertain, initial=np.inf))
            )
            if not uncertain.any():
                return True, margin
            a, b, da, db = a[uncertain], b[uncertain], da[uncertain], db[uncertain]
            middle = (a + b) * 0.5
            dm = self._signed_opening_distance(middle)
            if dm.max() > tolerance_m:
                return False, float(dm.max() - tolerance_m)
            # Reject unresolved tangencies at nanometre precision.
            if length[uncertain].min() <= 1e-9:
                return False, 0.0
            a, b = np.concatenate((a, middle)), np.concatenate((middle, b))
            da, db = np.r_[da, dm], np.r_[dm, db]

    def project(self, item, receiver, *, outline_tolerance_m=0.0):
        rotation = np.asarray(item["rotation"]).T @ np.asarray(receiver["rotation"])
        position = (np.asarray(item["position"]) - receiver["position"]) @ np.asarray(
            receiver["rotation"]
        )
        key = (outline_tolerance_m, *rotation.ravel(), *position)
        # The overlap fast path and overhang check use different tolerances.
        tolerance_bucket = outline_tolerance_m > 0
        cached = self._projection_cache.get(tolerance_bucket)
        bottom = float((self.support @ rotation[:, 2]).min() + position[2])
        if cached is not None and cached[0][0] == outline_tolerance_m:
            old_key, old_result, old_rotation, old_position, old_margin = cached
            if key == old_key:
                return old_result
            displacement = np.linalg.norm(position[:2] - old_position[:2])
            displacement += self.radius * np.linalg.norm(rotation[:, :2] - old_rotation[:, :2])
            # Every mesh point moves by at most this bound; no boundary can be crossed.
            if displacement < old_margin:
                return old_result[0], bottom
        points = self.points @ rotation + position
        signs = (self.normals @ rotation[:, 2])[self.edge_faces]
        low, high = np.minimum.reduceat(signs, self.starts), np.maximum.reduceat(signs, self.starts)
        silhouette = ((low <= 0) & (high > 0)) | ((low < 0) & (high >= 0)) | (self.counts == 1)
        edges = self.edges[self.starts[silhouette]]
        xy = points[:, :2]
        # One micrometre only resolves floating-point boundary equality.
        vertex_ids = np.unique(edges)
        boundary = xy[vertex_ids]
        contained = inside(boundary, self.opening, 1e-6)
        fits = bool(len(edges) and contained.all())
        margin = 0.0
        if len(edges) and not contained.all():
            # An outside mesh vertex remains an outside witness within this distance.
            margin = max(
                0.0, float(self._distance_torecess_opening(boundary[~contained]).max()) - 1e-6
            )
        if fits:
            a, b = xy[edges[:, 0]], xy[edges[:, 1]]
            separation = float("inf")
            for c, d in zip(self.opening, np.roll(self.opening, -1, axis=0)):
                cd = d - c
                for endpoint in (a, b):
                    u = np.clip(((endpoint - c) * cd).sum(1) / (cd @ cd), 0, 1)
                    separation = min(
                        separation,
                        float(np.linalg.norm(endpoint - c - u[:, None] * cd, axis=1).min()),
                    )
                ab = b - a
                u = np.clip(((c - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-30), 0, 1)
                separation = min(
                    separation, float(np.linalg.norm(c - a - u[:, None] * ab, axis=1).min())
                )
                candidates = np.all(np.minimum(a, b) < np.maximum(c, d), axis=1) & np.all(
                    np.maximum(a, b) > np.minimum(c, d), axis=1
                )
                aa, bb = a[candidates], b[candidates]
                ab, cd = bb - aa, d - c
                crossed = (_cross(ab, c - aa) * _cross(ab, d - aa) < -1e-18) & (
                    _cross(cd, aa - c) * _cross(cd, bb - c) < -1e-18
                )
                if crossed.any():
                    fits = False
                    break
            if fits:
                margin = max(0.0, separation - 1e-6)
        if not fits and len(edges) and outline_tolerance_m > 0.0:
            fits, margin = self._fits_with_outline_tolerance(
                boundary, np.searchsorted(vertex_ids, edges), outline_tolerance_m
            )
        answer = fits, bottom
        self._projection_cache[tolerance_bucket] = key, answer, rotation, position, margin
        return answer
