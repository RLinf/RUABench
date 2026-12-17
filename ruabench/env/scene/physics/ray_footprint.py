"""Adaptive witness rays for a vertical rectangular liquid stream.

OBB projection only chooses rays: a native nearest-collider hit must confirm
wetting. Witnesses cover an unobstructed convex parcel intersection even when it
is much narrower than a fixed ray grid. Arbitrary tiny gaps in a separate
occluder can still fall between witnesses; this is not an exact fluid solver.
"""

from itertools import product
from math import isfinite


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _hull(points):
    points = sorted(set(points))
    if len(points) < 3:
        return []
    halves = []
    for row in (points, points[::-1]):
        half = []
        for point in row:
            while len(half) >= 2 and _cross(half[-2], half[-1], point) <= 0:
                half.pop()
            half.append(point)
        halves.append(half[:-1])
    return halves[0] + halves[1]


def _clip(polygon, axis, boundary, sign):
    output = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        da, db = sign * (a[axis] - boundary), sign * (b[axis] - boundary)
        if da <= 0:
            output.append(a)
        if (da < 0 < db) or (db < 0 < da):
            t = da / (da - db)
            output.append(tuple(a[i] + t * (b[i] - a[i]) for i in range(2)))
    return output


def witness_origins(origin, half_xy, distance_m, target):
    """Return world-space ray origins inside stream/target XY overlap."""
    center, rotation, half = target["position"], target["rotation"], target["half_size"]
    if (
        len(origin) != 3
        or len(half_xy) != 2
        or len(center) != 3
        or len(half) != 3
        or len(rotation) != 3
        or any(len(row) != 3 for row in rotation)
    ):
        raise ValueError("ray footprint requires xyz vectors and a 3x3 rotation")
    values = (*origin, *half_xy, distance_m, *center, *half, *(v for row in rotation for v in row))
    if not all(isfinite(v) for v in values) or any(v <= 0 for v in (*half, *half_xy, distance_m)):
        raise ValueError("ray footprint target requires finite positive box geometry")
    vertices = [
        tuple(
            center[i] + sum(rotation[i][j] * half[j] * signs[j] for j in range(3)) for i in range(3)
        )
        for signs in product((-1, 1), repeat=3)
    ]
    if (
        min(p[2] for p in vertices) >= origin[2]
        or max(p[2] for p in vertices) <= origin[2] - distance_m
    ):
        return ()
    if any(
        min(p[i] for p in vertices) >= origin[i] + half_xy[i]
        or max(p[i] for p in vertices) <= origin[i] - half_xy[i]
        for i in range(2)
    ):
        return ()
    polygon = _hull([p[:2] for p in vertices])
    for axis in range(2):
        for sign in (-1, 1):
            polygon = _clip(polygon, axis, origin[axis] + sign * half_xy[axis], sign)
            if len(polygon) < 3:
                return ()
    area = abs(sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(polygon, polygon[1:] + polygon[:1])))
    if area <= 1e-18:
        return ()
    center_xy = tuple(sum(p[i] for p in polygon) / len(polygon) for i in range(2))
    points = [center_xy]
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        for point in (a, tuple((a[i] + b[i]) / 2 for i in range(2))):
            # Avoid exact mesh-edge ray degeneracy, including sub-mm overlaps.
            points.append(tuple(point[i] + 1e-5 * (center_xy[i] - point[i]) for i in range(2)))
    return tuple((p[0], p[1], origin[2]) for p in dict.fromkeys(points))
