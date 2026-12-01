"""Sphere clearance against a measured, star-shaped open receiver mesh.

The central horizontal segment establishes which side of the finite walls the
sphere center is on. Triangle distance then checks the actual sphere envelope,
including curved walls and the floor. This is opt-in routing-bin geometry.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np


class SphereCavity:
    def __init__(self, triangles, radius, tolerance):
        self.triangles = np.asarray(triangles, dtype=float)
        if (
            self.triangles.ndim != 3
            or self.triangles.shape[1:] != (3, 3)
            or not len(self.triangles)
            or not np.all(np.isfinite(self.triangles))
            or not np.isfinite(radius)
            or radius <= 0
            or not np.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError("invalid receiver collision mesh or sphere")
        self.radius, self.tolerance = radius, tolerance
        self.low = self.triangles.min(axis=1)
        self.high = self.triangles.max(axis=1)
        self.bounds = (self.low.min(axis=0), self.high.max(axis=0))
        self.cell_m = 0.02
        self.segment_cell_m = np.array([0.02, 0.02, 0.001])
        # Instance-local bounded caches avoid rescanning the complete mesh at
        # every physics step, and do not retain destroyed task instances.
        self._nearby = lru_cache(maxsize=256)(self._nearby)
        self._segment_candidates = lru_cache(maxsize=256)(self._segment_candidates)

    def _segment_candidates(self, cell):
        low = np.asarray(cell) * self.segment_cell_m
        high = low + self.segment_cell_m
        low[:2] = np.minimum(low[:2], 0.0)
        high[:2] = np.maximum(high[:2], 0.0)
        return self.triangles[
            np.all(self.low <= high + 1e-12, axis=1) & np.all(self.high >= low - 1e-12, axis=1)
        ]

    def _nearby(self, cell):
        low = np.asarray(cell) * self.cell_m
        high = low + self.cell_m
        reach = self.radius + self.tolerance + 1e-9
        selected = np.all(self.low <= high + reach, axis=1) & np.all(
            self.high >= low - reach, axis=1
        )
        return self.triangles[selected], self.low[selected], self.high[selected]

    def _inside(self, center, floor_m, rim_m):
        if np.any(center[:2] < self.bounds[0][:2]) or np.any(center[:2] > self.bounds[1][:2]):
            return False
        # The receiver has an open top. An in-bin bounce can put the sphere's
        # center above the rim; classify its XY position at the upper cavity.
        inset = min(0.0005, (rim_m - floor_m) / 4)
        z = np.clip(center[2], floor_m + inset, rim_m - inset)
        origin = np.array([0.0, 0.0, z])
        direction = np.array([center[0], center[1], 0.0])
        if np.linalg.norm(direction) < 1e-12:
            return True
        cell = tuple(
            np.floor(np.array([center[0], center[1], z]) / self.segment_cell_m).astype(int)
        )
        tri = self._segment_candidates(cell)
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        edge1, edge2 = b - a, c - a
        h = np.cross(direction, edge2)
        det = np.einsum("ij,ij->i", edge1, h)
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=np.abs(det) > 1e-18)
        s = origin - a
        u = inv * np.einsum("ij,ij->i", s, h)
        q = np.cross(s, edge1)
        v = inv * (q @ direction)
        t = inv * np.einsum("ij,ij->i", edge2, q)
        crossing = (
            (np.abs(det) > 1e-18)
            & (u >= -1e-9)
            & (v >= -1e-9)
            & (u + v <= 1 + 1e-9)
            & (t > 1e-9)
            & (t <= 1 + 1e-9)
        )
        return not bool(np.any(crossing))

    def margin(self, center, floor_m, rim_m):
        center = np.asarray(center, dtype=float)
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            return float("nan")
        if not self._inside(center, floor_m, rim_m):
            return -float("inf")
        return min(self.surface_clearance(center), self.tolerance)

    def surface_clearance(self, center):
        """Sphere-to-collider gap, without clipping distant points to tolerance.

        Containment alone cannot distinguish an in-bin flight from a ball
        resting on the sloped wall. Positive infinity means no surface is
        within the sphere's contact neighborhood, rather than measured touch.
        """
        center = np.asarray(center, dtype=float)
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            return float("nan")
        tri, low, high = self._nearby(tuple(np.floor(center / self.cell_m).astype(int)))
        delta = np.maximum(np.maximum(low - center, center - high), 0)
        tri = tri[np.einsum("ij,ij->i", delta, delta) <= (self.radius + self.tolerance + 1e-9) ** 2]
        if not len(tri):
            return float("inf")
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, ac, ap = b - a, c - a, center - a
        normal = np.cross(ab, ac)
        normal2 = np.einsum("ij,ij->i", normal, normal)
        d00 = np.einsum("ij,ij->i", ab, ab)
        d01 = np.einsum("ij,ij->i", ab, ac)
        d11 = np.einsum("ij,ij->i", ac, ac)
        d20 = np.einsum("ij,ij->i", ap, ab)
        d21 = np.einsum("ij,ij->i", ap, ac)
        denominator = d00 * d11 - d01 * d01
        v = np.divide(
            d11 * d20 - d01 * d21,
            denominator,
            out=np.full_like(denominator, np.inf),
            where=denominator > 1e-24,
        )
        w = np.divide(
            d00 * d21 - d01 * d20,
            denominator,
            out=np.full_like(denominator, np.inf),
            where=denominator > 1e-24,
        )
        plane = np.divide(
            np.einsum("ij,ij->i", ap, normal) ** 2,
            normal2,
            out=np.full_like(normal2, np.inf),
            where=normal2 > 1e-24,
        )
        best = np.where((v >= 0) & (w >= 0) & (v + w <= 1), plane, np.inf)
        for start, end in ((a, b), (b, c), (c, a)):
            edge = end - start
            length2 = np.einsum("ij,ij->i", edge, edge)
            t = np.clip(
                np.divide(
                    np.einsum("ij,ij->i", center - start, edge),
                    length2,
                    out=np.zeros_like(length2),
                    where=length2 > 1e-24,
                ),
                0,
                1,
            )
            delta = center - (start + t[:, None] * edge)
            best = np.minimum(best, np.einsum("ij,ij->i", delta, delta))
        return float(np.sqrt(best.min())) - self.radius


@lru_cache(maxsize=8)
def load_cavity(path, radius, tolerance):
    """Read the authored collider once; no Isaac startup or mesh approximation."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(Path(path)))
    if stage is None:
        raise ValueError(f"cannot open receiver collision asset: {path}")
    cache = UsdGeom.XformCache()
    triangles = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        if not prim.IsA(UsdGeom.Mesh):
            raise ValueError("routing receiver requires its measured triangle collider")
        mesh = UsdGeom.Mesh(prim)
        if set(mesh.GetFaceVertexCountsAttr().Get()) != {3}:
            raise ValueError("routing receiver collider must be triangulated")
        transform = cache.GetLocalToWorldTransform(prim)
        points = np.asarray([transform.Transform(v) for v in mesh.GetPointsAttr().Get()])
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        triangles.extend(points[indices])
    return SphereCavity(triangles, radius, tolerance)
