"""Right-handed geometry in meters and radians with scalar-first (wxyz) quaternions."""

from math import atan2, cos, dist, hypot, sin, sqrt, ulp

import numpy as np

from .config import as_float, as_quat_wxyz, as_vec2, as_vec3


def normalize_quat(q) -> tuple[float, float, float, float]:
    q = as_quat_wxyz(q, "quaternion")
    scale = max(map(abs, q))
    if scale == 0.0:
        raise ValueError("quaternion must have nonzero norm")
    scaled = tuple(v / scale for v in q)
    norm = hypot(*scaled)
    return tuple(v / norm for v in scaled)


def quat_to_rot(q) -> np.ndarray:
    """Return the active rotation matrix for a nonzero wxyz quaternion."""
    w, x, y, z = normalize_quat(q)
    return np.array(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        )
    )


def rot_to_quat(rotation) -> tuple[float, float, float, float]:
    """Convert a proper 3×3 rotation, using the largest component near half-turns."""
    r = np.asarray(rotation, dtype=float)
    if (
        r.shape != (3, 3)
        or not np.isfinite(r).all()
        or not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-7)
        or np.linalg.det(r) <= 0
    ):
        raise ValueError("rotation must be a proper 3x3 rotation matrix")
    xx, yy, zz = r.diagonal()
    candidates = (1 + xx + yy + zz, 1 + xx - yy - zz, 1 - xx + yy - zz, 1 - xx - yy + zz)
    index = max(range(4), key=candidates.__getitem__)
    a = 2 * sqrt(candidates[index])
    w = (r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1])
    xy, xz, yz = r[0, 1] + r[1, 0], r[0, 2] + r[2, 0], r[1, 2] + r[2, 1]
    if index == 0:
        q = (a / 4, w[0] / a, w[1] / a, w[2] / a)
    elif index == 1:
        q = (w[0] / a, a / 4, xy / a, xz / a)
    elif index == 2:
        q = (w[1] / a, xy / a, a / 4, yz / a)
    else:
        q = (w[2] / a, xz / a, yz / a, a / 4)
    return normalize_quat(q)


def quat_from_yaw(yaw) -> tuple[float, float, float, float]:
    half = as_float(yaw, "yaw") / 2
    return cos(half), 0.0, 0.0, sin(half)


def quat_to_yaw(q) -> float:
    w, x, y, z = normalize_quat(q)
    return atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_mul(a, b) -> tuple[float, float, float, float]:
    """Hamilton product. For rotations, apply b first, then a."""
    w, x, y, z = as_quat_wxyz(a, "a")
    v, i, j, k = as_quat_wxyz(b, "b")
    return (
        w * v - x * i - y * j - z * k,
        w * i + x * v + y * k - z * j,
        w * j - x * k + y * v + z * i,
        w * k + x * j - y * i + z * v,
    )


def xy_distance(a, b) -> float:
    """Distance in the XY plane. Accepts XY or XYZ points."""
    return dist(as_vec2(a[:2], "a"), as_vec2(b[:2], "b"))


def xyz_distance(a, b) -> float:
    return dist(as_vec3(a, "a"), as_vec3(b, "b"))


def upright_cos(q) -> float:
    """Cosine between local Z and world Z."""
    _, x, y, _ = normalize_quat(q)
    return max(-1.0, 1 - 2 * (x * x + y * y))


def point_in_aabb(point, lower, upper) -> bool:
    """Test membership in a closed 3D axis-aligned box."""
    p, lo, hi = as_vec3(point, "point"), as_vec3(lower, "lower"), as_vec3(upper, "upper")
    return all(a <= v <= b for v, a, b in zip(p, lo, hi))


def rotate_2d(points, yaw) -> np.ndarray:
    """Rotate an XY vector or a batch of XY row vectors about the origin."""
    yaw = as_float(yaw, "yaw")
    c, s = cos(yaw), sin(yaw)
    return np.asarray(points, dtype=float) @ np.array(((c, s), (-s, c)))


def obb_corners_2d(center, half_extents, yaw=0.0) -> np.ndarray:
    """Return the four XY corners in counterclockwise order."""
    hx, hy = _half_extents(half_extents)
    return rotate_2d(((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)), yaw) + as_vec2(center, "center")


def _half_extents(half_extents) -> tuple[float, float]:
    hx, hy = as_vec2(half_extents, "half_extents")
    if hx < 0 or hy < 0:
        raise ValueError("half_extents must be non-negative")
    return hx, hy


def obb_overlaps_2d(center_a, half_a, yaw_a, center_b, half_b, yaw_b, *, clearance=0.0) -> bool:
    """Test four separating axes. Boundary contact at the requested gap is allowed."""
    ax, ay = as_vec2(center_a, "center_a")
    bx, by = as_vec2(center_b, "center_b")
    ahx, ahy = _half_extents(half_a)
    bhx, bhy = _half_extents(half_b)
    clearance = as_float(clearance, "clearance", non_negative=True)
    yaw_a, yaw_b = as_float(yaw_a, "yaw_a"), as_float(yaw_b, "yaw_b")
    ca, sa, cb, sb = cos(yaw_a), sin(yaw_a), cos(yaw_b), sin(yaw_b)
    c, s = abs(ca * cb + sa * sb), abs(ca * sb - sa * cb)
    dx, dy = bx - ax, by - ay
    axes = (
        (dx * ca + dy * sa, ahx + bhx * c + bhy * s),
        (-dx * sa + dy * ca, ahy + bhx * s + bhy * c),
        (dx * cb + dy * sb, bhx + ahx * c + ahy * s),
        (-dx * sb + dy * cb, bhy + ahx * s + ahy * c),
    )
    for separation, radius in axes:
        limit = radius + clearance
        # A few rounding units keep analytically touching rotated boxes separate.
        if abs(separation) >= limit - 8 * ulp(limit):
            return False
    return True


def aabb_overlaps_2d(center_a, half_a, center_b, half_b, *, clearance=0.0) -> bool:
    """Axis-aligned specialization with the same gap and contact convention."""
    return obb_overlaps_2d(center_a, half_a, 0.0, center_b, half_b, 0.0, clearance=clearance)
