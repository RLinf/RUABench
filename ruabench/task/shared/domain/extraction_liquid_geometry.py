"""Volume-preserving display geometry, independent of extraction process state.

The cavity is a closed rendering envelope (including a virtual rim), not an
open-cup equilibrium model. A finite-rate pour can temporarily retain liquid
beyond hydrostatic capacity; this helper deliberately renders that current
volume, including upside-down orientations. It never computes retained capacity.
All returned coordinates are dimensional cup-local metres. Parent transforms
must therefore not apply the old liquid-height scaling to these points.
"""

import math
from functools import lru_cache

import numpy as np

TRIANGLE_SLOTS = 2048
CYLINDER_SIDES = 64
PROFILE_SIDES = 64
VOLUME_TOLERANCE_ML = 0.05


def _polygon_area_radius_scale(sides: int) -> float:
    return 1.0 / math.sqrt(math.sin(2 * math.pi / sides) / (2 * math.pi / sides))


@lru_cache(maxsize=32)
def cavity(radius, half_extents, floor, rim, profile):
    if profile is not None:
        angles = np.arange(PROFILE_SIDES) * (2 * math.pi / PROFILE_SIDES)
        scale = _polygon_area_radius_scale(PROFILE_SIDES)
        circle = np.column_stack((np.cos(angles), np.sin(angles))) * scale
        rings = [np.column_stack((circle * r, np.full(PROFILE_SIDES, z))) for z, r in profile]
        analytic_capacity = sum(
            math.pi * (z1 - z0) * (r0 * r0 + r0 * r1 + r1 * r1) / 3
            for (z0, r0), (z1, r1) in zip(profile, profile[1:])
        )
        faces = [rings[0][::-1], rings[-1]]
        for lower, upper in zip(rings, rings[1:]):
            faces.extend(
                np.array(
                    [
                        lower[i],
                        lower[(i + 1) % PROFILE_SIDES],
                        upper[(i + 1) % PROFILE_SIDES],
                        upper[i],
                    ]
                )
                for i in range(PROFILE_SIDES)
            )
    elif radius is not None:
        angles = np.arange(CYLINDER_SIDES) * (2 * math.pi / CYLINDER_SIDES)
        r_eff = radius * _polygon_area_radius_scale(CYLINDER_SIDES)
        xy = np.column_stack((r_eff * np.cos(angles), r_eff * np.sin(angles)))
        analytic_capacity = math.pi * radius**2 * (rim - floor)
    else:
        x, y = half_extents
        xy = np.array([[-x, -y], [x, -y], [x, y], [-x, y]])
        analytic_capacity = 4 * x * y * (rim - floor)
    if profile is None:
        bottom = np.column_stack((xy, np.full(len(xy), floor)))
        top = np.column_stack((xy, np.full(len(xy), rim)))
        faces = [bottom[::-1], top]
        faces.extend(
            np.array([bottom[i], bottom[(i + 1) % len(xy)], top[(i + 1) % len(xy)], top[i]])
            for i in range(len(xy))
        )
    triangles = np.array(
        [[face[0], face[i], face[i + 1]] for face in faces for i in range(1, len(face) - 1)]
    )
    crosses = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    six_tetra = np.einsum("ij,ij->i", triangles[:, 0], crosses)
    capacity = float(six_tetra.sum() / 6)
    return faces, triangles, crosses, six_tetra, capacity, analytic_capacity


def plane_solver(triangles, crosses, six_tetra, normal, target):
    """Integrate clipped face areas; the cap contributes zero about its plane.

    A linear coordinate on a triangle has a quadratic area CDF. This avoids
    constructing/clipping hundreds of polygons at every bisection iteration.
    Equal vertex heights (upright, horizontal and inverted cups) are handled
    by masks, with no division by the normal's z component.
    """
    heights = np.sort(triangles @ normal, axis=1)
    low, middle, high = heights.T
    below_factor = np.zeros(len(low))
    above_factor = np.zeros(len(low))
    lower_nondegenerate = middle > low
    upper_nondegenerate = high > middle
    below_factor[lower_nondegenerate] = 1 / (
        (middle[lower_nondegenerate] - low[lower_nondegenerate])
        * (high[lower_nondegenerate] - low[lower_nondegenerate])
    )
    above_factor[upper_nondegenerate] = 1 / (
        (high[upper_nondegenerate] - middle[upper_nondegenerate])
        * (high[upper_nondegenerate] - low[upper_nondegenerate])
    )
    normal_crosses = crosses @ normal
    left, right = float(low.min()), float(high.max())
    for _ in range(36):
        plane = (left + right) / 2
        fraction = np.zeros(len(low))
        fraction[plane >= high] = 1
        lower = (plane > low) & (plane < middle)
        upper = (plane >= middle) & (plane < high)
        fraction[lower] = (plane - low[lower]) ** 2 * below_factor[lower]
        fraction[upper] = 1 - (high[upper] - plane) ** 2 * above_factor[upper]
        volume = float(np.dot(six_tetra - plane * normal_crosses, fraction) / 6)
        if volume < target:
            left = plane
        else:
            right = plane
    return (left + right) / 2


def clipped_faces(faces, normal, plane):
    clipped, intersections = [], []
    # Prism walls all have four vertices: clip them in one vectorized batch.
    # This matters at shallow tilt, when every wall intersects the free surface.
    walls = np.asarray(faces[2:])
    heights = walls @ normal - plane
    inside = heights <= 0
    crossing = inside != np.roll(inside, -1, axis=1)
    fraction = np.divide(
        heights,
        heights - np.roll(heights, -1, axis=1),
        out=np.zeros_like(heights),
        where=crossing,
    )
    cut_points = walls + (np.roll(walls, -1, axis=1) - walls) * fraction[:, :, None]
    candidates = np.empty((len(walls), 8, 3))
    candidates[:, ::2] = walls
    candidates[:, 1::2] = cut_points
    keep = np.empty((len(walls), 8), dtype=bool)
    keep[:, ::2] = inside
    keep[:, 1::2] = crossing
    selected = np.flatnonzero(keep.sum(axis=1) >= 3)
    clipped.extend(candidates[i, keep[i]] for i in selected)
    intersections.extend(cut_points[crossing])
    # The floor and rim can have hundreds of vertices; process those two once.
    for face in faces[:2]:
        heights = face @ normal - plane
        inside = heights <= 0
        if inside.all():
            clipped.append(face)
            continue
        if not inside.any():
            continue
        polygon = []
        for i, point in enumerate(face):
            j = (i + 1) % len(face)
            if inside[i]:
                polygon.append(point)
            if inside[i] != inside[j]:
                crossing_point = point + (face[j] - point) * (
                    heights[i] / (heights[i] - heights[j])
                )
                polygon.append(crossing_point)
                intersections.append(crossing_point)
        if len(polygon) >= 3:
            clipped.append(np.asarray(polygon))
    if intersections:
        points = np.array(intersections)
        # Adjacent faces compute the same shared edge intersection independently.
        _, indices = np.unique(np.round(points, decimals=12), axis=0, return_index=True)
        points = points[np.sort(indices)]
        if len(points) >= 3:
            center = points.mean(axis=0)
            seed = np.eye(3)[np.argmin(np.abs(normal))]
            u = np.cross(seed, normal)
            u /= np.linalg.norm(u)
            v = np.cross(normal, u)
            relative = points - center
            angle = np.arctan2(relative @ v, relative @ u)
            ordered = points[np.argsort(angle)]  # outward cap normal is +normal
            # An interior fan preserves every shared boundary segment. A fan
            # anchored at a boundary vertex can erase collinear ring vertices
            # with zero-area triangles and leave T-junctions in the triangle soup.
            clipped.extend(
                np.array([center, point, ordered[(i + 1) % len(ordered)]])
                for i, point in enumerate(ordered)
            )
    return clipped


def triangulate_faces(faces):
    """Fan each polygon in input order, batching polygons with equal vertex counts."""
    sizes = np.fromiter((len(face) for face in faces), dtype=np.intp, count=len(faces))
    offsets = np.concatenate(([0], np.cumsum(sizes - 2)))
    triangles = np.empty((offsets[-1], 3, 3))
    for size in np.unique(sizes):
        indices = np.flatnonzero(sizes == size)
        vertices = np.stack([faces[i] for i in indices])
        rows = offsets[indices, None] + np.arange(size - 2)
        triangles[rows, 0] = vertices[:, None, 0]
        triangles[rows, 1] = vertices[:, 1:-1]
        triangles[rows, 2] = vertices[:, 2:]
    return triangles


def liquid_mesh_points(
    volume_ml,
    rotation,
    *,
    radius=None,
    floor,
    rim,
    triangle_slots=TRIANGLE_SLOTS,
    half_extents=None,
    profile=None,
    as_array=False,
):
    """Return ``triangle_slots * 3`` triangle-soup vertices in cup-local metres.

    ``rotation`` is the proper 3x3 cup-to-world rotation. Supply either cylinder
    ``radius`` or box ``half_extents=(inner_half_x, inner_half_y)``. Floor/rim are
    local z coordinates. Optional ``profile=((z0,r0),...)`` supplies a convex
    axisymmetric visual cavity and takes precedence over radius/floor/rim;
    physical process floor/rim may differ and never clip that visual envelope.
    Profiles have 2..7 increasing-z rings, positive radii and nonincreasing
    radius-vs-z slopes; 144 angular segments fit the fixed triangle budget.
    The 256-sided inscribed cylinder never crosses the
    circular wall. Its full-capacity discretization deficit must be <=0.05mL;
    larger cavities are rejected explicitly rather than losing visible volume.

    as_array returns an owned read-only float64 array for visual transport;
    the default retains immutable tuple rows with identical coordinates.

    Invalid/overfull inputs raise ValueError. No orientation-dependent volume
    clamp is applied. Unused triangle slots collapse at an interior point.
    """
    volume_ml, floor, rim = float(volume_ml), float(floor), float(rim)
    if not all(math.isfinite(x) for x in (volume_ml, floor, rim)) or rim <= floor:
        raise ValueError("finite volume/floor/rim and rim > floor are required")
    if volume_ml < 0:
        raise ValueError("volume must not be negative")
    if profile is not None:
        profile = tuple(tuple(float(x) for x in row) for row in profile)
        if not 2 <= len(profile) <= 7 or any(
            len(row) != 2 or not all(math.isfinite(x) for x in row) or row[1] <= 0
            for row in profile
        ):
            raise ValueError("profile must contain 2..7 finite (z, positive radius) pairs")
        heights = np.diff([row[0] for row in profile])
        if not np.all(heights > 0):
            raise ValueError("profile z coordinates must strictly increase")
        slopes = np.diff([row[1] for row in profile]) / heights
        if np.any(np.diff(slopes) > 1e-8):
            raise ValueError("profile must describe a convex cavity (nonincreasing slopes)")
    elif (radius is None) == (half_extents is None):
        raise ValueError("supply exactly one of cylinder radius or box half_extents")
    if radius is not None:
        radius = float(radius)
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive")
    elif half_extents is not None:
        half_extents = tuple(float(x) for x in half_extents)
        if len(half_extents) != 2 or not all(math.isfinite(x) and x > 0 for x in half_extents):
            raise ValueError("box half_extents must be two finite positive dimensions")
    if not isinstance(triangle_slots, int) or triangle_slots <= 0:
        raise ValueError("triangle_slots must be a positive integer")
    rotation = np.asarray(rotation, dtype=float)
    if (
        rotation.shape != (3, 3)
        or not np.isfinite(rotation).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-6)
        or not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-6)
    ):
        raise ValueError("rotation must be a finite proper orthonormal 3x3 matrix")
    faces, triangles, crosses, six_tetra, capacity, analytic_capacity = cavity(
        radius, half_extents, floor, rim, profile
    )
    if (analytic_capacity - capacity) * 1e6 > VOLUME_TOLERANCE_ML:
        raise ValueError("cavity is too large for the cylinder discretization volume tolerance")
    target = volume_ml * 1e-6
    if target > analytic_capacity + 1e-12:
        raise ValueError("process volume exceeds the entire cavity capacity")
    normal = rotation[2]  # R.T @ world_up, valid even when normal.z is zero or negative
    if target == 0:
        anchor = triangles.reshape(-1, 3)[np.argmin(triangles.reshape(-1, 3) @ normal)]
        if as_array:
            points = np.empty((triangle_slots * 3, 3))
            points[:] = anchor
            points.flags.writeable = False
            return points
        return (tuple(anchor.tolist()),) * (triangle_slots * 3)
    else:
        # Only the bounded polygon's sub-.05mL approximation of a *full* circle
        # is accepted here; this is unrelated to a tilted cup's retention limit.
        if target >= capacity:
            polygons = faces
        else:
            plane = plane_solver(triangles, crosses, six_tetra, normal, target)
            polygons = clipped_faces(faces, normal, plane)
        occupied = triangulate_faces(polygons).reshape(-1, 3)
        if len(occupied) > triangle_slots * 3:
            raise ValueError("triangle_slots is insufficient for the clipped cavity")
        anchor = occupied.mean(axis=0)
        if as_array:
            points = np.empty((triangle_slots * 3, 3))
            points[: len(occupied)] = occupied
            points[len(occupied) :] = anchor
            points.flags.writeable = False
            return points
        # Immutable padding tuples can be shared: no per-slot allocation or
        # geometry jitter, and the renderer still receives exactly N points.
        padding = (tuple(anchor.tolist()),) * (triangle_slots * 3 - len(occupied))
        return tuple(map(tuple, occupied.tolist())) + padding


def mesh_volume_ml(points):
    """Signed volume of outward-wound triangle soup (degenerate slots add zero)."""
    triangles = np.asarray(points, dtype=float).reshape(-1, 3, 3)
    # Shift to a nearby reference to avoid cancellation for translated cavities.
    triangles = triangles - triangles.reshape(-1, 3).mean(axis=0)
    return float(
        np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum()
        * (1e6 / 6)
    )
