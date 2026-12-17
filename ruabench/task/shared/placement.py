"""Measured placement evidence, independent of the robot's hand model.

These helpers are opt-in: historical task predicates keep their own contracts.
Geometry uses the declared collision primitives in the receiver's local frame,
not an enclosing box rotated around an otherwise round object.
"""

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from itertools import product
from math import isfinite, sqrt

import numpy as np

_IDENTITY_ROTATION = np.eye(3)


@lru_cache(maxsize=512)
def _measured_rotation(q) -> np.ndarray:
    if len(q) != 4:
        raise ValueError("expected finite numeric values")
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    if not (isfinite(w) and isfinite(x) and isfinite(y) and isfinite(z)):
        raise ValueError("expected finite numeric values")
    norm = sqrt(w * w + x * x + y * y + z * z)
    if abs(norm - 1.0) > 1e-4:
        raise ValueError("quaternion must have unit norm")
    inv = 1.0 / norm
    w *= inv
    x *= inv
    y *= inv
    z *= inv
    matrix = np.array(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
            (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
            (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )
    matrix.setflags(write=False)
    return matrix


def _finite_vec3(values) -> np.ndarray:
    if len(values) != 3:
        raise ValueError("expected finite numeric values")
    x, y, z = float(values[0]), float(values[1]), float(values[2])
    if not (isfinite(x) and isfinite(y) and isfinite(z)):
        raise ValueError("expected finite numeric values")
    return np.array((x, y, z), dtype=np.float64)


@lru_cache(maxsize=128)
def _measured_reference_frame(position, orientation):
    origin = _finite_vec3(position)
    origin.setflags(write=False)
    return origin, _measured_rotation(orientation).T


def relative_quaternion_transform(item, reference) -> tuple[np.ndarray, np.ndarray]:
    """Place a measured item in a reference frame, reusing exact pose inputs."""
    pos = _finite_vec3(item["position"])
    identity = (1.0, 0.0, 0.0, 0.0)
    origin, frame = _measured_reference_frame(
        tuple(map(float, reference["position"])),
        tuple(map(float, reference.get("orientation_wxyz", identity))),
    )
    rotation = _measured_rotation(tuple(map(float, item.get("orientation_wxyz", identity))))
    return frame @ (pos - origin), frame @ rotation


def measure_robot_contacts(definitions, item_ids):
    """A release predicate needs the palm/arm filters, not only two fingers."""
    return tuple(
        replace(spec, parameters={**spec.parameters, "robot_contact": True})
        if spec.entity_id in item_ids
        else spec
        for spec in definitions
    )


def hand_contact_force(contact):
    contact = contact or {}
    values = [contact.get(k, 0.0) for k in ("left_finger_n", "right_finger_n", "hand_max_n")]
    values.extend(contact.get("by_link_n", {}).values())
    values = [float(v) for v in values]
    return max(values, default=0.0) if all(isfinite(v) and v >= 0 for v in values) else 0.0


def robot_contact_force(item):
    current = item.get("contact_force_n") or {}
    peak = item.get("contact_force_peak_n") or {}
    return max(_robot_force(current), _robot_force(peak) if "robot_n" in peak else 0.0)


def _robot_force(contact):
    # The opt-in tasks enable full robot filters at scene construction. Missing
    # the total is missing evidence, even if individual fingertips report zero.
    if "robot_n" not in contact:
        return float("inf")
    keys = ("robot_n", "hand_n", "hand_max_n", "left_finger_n", "right_finger_n")
    values = [float(contact[k]) for k in keys if k in contact]
    values.extend(float(v) for v in contact.get("by_link_n", {}).values())
    if not values or any(not isfinite(v) or v < 0 for v in values):
        return float("inf")
    return max(values)


def released(item, threshold_n=0.1, *, force_n=None):
    grasped = item.get("grasped", True)
    return not grasped and (robot_contact_force(item) if force_n is None else force_n) < threshold_n


def rotation(wxyz):
    w, x, y, z = wxyz
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


@dataclass(frozen=True)
class Primitive:
    shape: str
    center: np.ndarray
    half: np.ndarray
    rotation: np.ndarray

    @cached_property
    def polyhedron(self):
        if self.shape == "cylinder":
            # Circumscribe the circle so clipping never hides a protrusion.
            # At 256 sides the conservative radial error is below 3 microns
            # for the authored cup floor, far below contact tolerance.
            count = 256
            angles = np.arange(count) * (2 * np.pi / count)
            radius = self.half[0] / np.cos(np.pi / count)
            xy = np.column_stack((np.cos(angles), np.sin(angles))) * radius
            vertices = np.vstack(
                [np.column_stack((xy, np.full(count, z))) for z in (-self.half[2], self.half[2])]
            )
            edges = [(i, (i + 1) % count) for i in range(count)]
            edges += [(a + count, b + count) for a, b in edges]
            edges += [(i, i + count) for i in range(count)]
        elif self.shape == "box":
            vertices = BOX_CORNERS * self.half
            edges = BOX_EDGES
        else:
            raise ValueError("height-dependent containment requires box or cylinder primitives")
        return vertices @ self.rotation.T + self.center, np.asarray(edges)


BOX_CORNERS = np.asarray(list(product((-1, 1), repeat=3)))
BOX_EDGES = np.asarray(
    [
        (a, b)
        for a in range(8)
        for b in range(a + 1, 8)
        if np.sum(BOX_CORNERS[a] != BOX_CORNERS[b]) == 1
    ]
)


def box_vertices(item):
    return (BOX_CORNERS * np.asarray(item["half_size"])) @ np.asarray(item["rotation"]).T + item[
        "position"
    ]


def vertical_slice(vertices, edges, low, high):
    """Vertices of a convex polyhedron intersected by a horizontal slab."""
    vertices = np.asarray(vertices)
    if not np.all(np.isfinite(vertices)):
        return np.empty((0, 3))
    height = vertices[:, 2]
    selected = [vertices[(height >= low) & (height <= high)]]
    a_indices, b_indices = edges[:, 0], edges[:, 1]
    a_height, b_height = height[a_indices], height[b_indices]
    for z in (low, high):
        if not isfinite(z):
            continue
        selected.append(_edge_plane_cut(vertices, a_indices, b_indices, a_height, b_height, z))
    return np.vstack(selected)


def _edge_plane_cut(vertices, a_indices, b_indices, a_height, b_height, z):
    crosses = (a_height < z) & (b_height > z) | (a_height > z) & (b_height < z)
    start, end = vertices[a_indices[crosses]], vertices[b_indices[crosses]]
    t = (z - start[:, 2]) / (end[:, 2] - start[:, 2])
    return start + t[:, None] * (end - start)


def _receiver_section_slices(vertices, edges, sections):
    height = vertices[:, 2]
    low_z, high_z = np.min(height), np.max(height)
    sections = [
        section
        for section in sections
        if not (section["min_z_m"] > high_z or section["max_z_m"] < low_z)
    ]
    if not sections:
        return
    if (
        vertices.dtype != np.dtype(float)
        or not np.isfinite(vertices).all()
        or any(
            section[bound].__class__ is not float
            for section in sections
            for bound in ("min_z_m", "max_z_m")
        )
    ):
        for section in sections:
            yield section, vertical_slice(vertices, edges, section["min_z_m"], section["max_z_m"])
        return

    a_indices, b_indices = edges[:, 0], edges[:, 1]
    a_height, b_height = height[a_indices], height[b_indices]
    # Adjacent sections share the same interpolated plane. Keep its exact
    # vertices for this single measured pose, and keep low/high output order.
    cuts = {}
    for section in sections:
        low, high = section["min_z_m"], section["max_z_m"]
        if low <= low_z and high_z <= high:
            yield section, vertices
            continue
        selected = [vertices[(height >= low) & (height <= high)]]
        for z in (low, high):
            if not low_z < z < high_z:
                continue
            if z not in cuts:
                cuts[z] = _edge_plane_cut(vertices, a_indices, b_indices, a_height, b_height, z)
            selected.append(cuts[z])
        yield section, np.vstack(selected)


def footprint_distance(point, vertices, *, cap=float("inf")):
    """Distance to the actual convex horizontal footprint, limited by cap."""
    return _footprint_distance(point, map(tuple, np.asarray(vertices)[:, :2]), cap)


def box_slice_distance(point, vertices, low, high, *, cap=float("inf")):
    """Distance to a measured box clipped by a horizontal slab."""
    if not (
        vertices.shape == (8, 3)
        and vertices.dtype == np.dtype(float)
        and all(value.__class__ is float for value in (*point, low, high, cap))
        and np.isfinite(vertices).all()
    ):
        return footprint_distance(point, vertical_slice(vertices, BOX_EDGES, low, high), cap=cap)

    # A box has only twelve edges. With binary64 inputs, scalar clipping
    # follows the same rounding and edge order without intermediate arrays.
    # Distance in the horizontal projection only needs X and Y.
    box = vertices.tolist()
    points = [(x, y) for x, y, z in box if low <= z <= high]
    edges = BOX_EDGES.tolist()
    for plane in (low, high):
        if not isfinite(plane):
            continue
        for i, j in edges:
            ax, ay, az = box[i]
            bx, by, bz = box[j]
            if az < plane < bz or bz < plane < az:
                t = (plane - az) / (bz - az)
                points.append((ax + t * (bx - ax), ay + t * (by - ay)))
    return _footprint_distance(point, points, cap)


def _footprint_distance(point, xy, cap):
    points = sorted(set(xy))
    if not points:
        return cap

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    halves = []
    for ordered in (points, points[::-1]):
        half = []
        for value in ordered:
            while len(half) >= 2 and cross(half[-2], half[-1], value) <= 0:
                half.pop()
            half.append(value)
        halves.append(half)
    hull = halves[0][:-1] + halves[1][:-1] if len(points) > 1 else points
    edges = list(zip(hull, hull[1:] + hull[:1]))
    if len(hull) >= 3 and all(cross(a, b, point) >= -1e-15 for a, b in edges):
        return 0.0
    # Preserve the tolerant inside test above, even for a very small slice.
    # Outside the hull, any one-axis separation already bounds segment distance.
    if isfinite(cap):
        x, y = point
        bound = cap + 1e-10
        if x < points[0][0] - bound or x > points[-1][0] + bound:
            return cap
        if y < min(p[1] for p in points) - bound or y > max(p[1] for p in points) + bound:
            return cap
    px, py = float(point[0]), float(point[1])
    result = cap
    for a, b in edges:
        ax, ay = float(a[0]), float(a[1])
        sx, sy = float(b[0]) - ax, float(b[1]) - ay
        length2 = sx * sx + sy * sy
        if length2:
            t = ((px - ax) * sx + (py - ay) * sy) / length2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
        else:
            t = 0.0
        dx = px - ax - t * sx
        dy = py - ay - t * sy
        d = (dx * dx + dy * dy) ** 0.5
        if d < result:
            result = d
    return result


def footprint_intersects_disc(point, vertices, radius):
    """Test strict disc overlap with the measured convex footprint."""
    return footprint_distance(point, vertices) < radius


class CollisionGeometry(tuple):
    @cached_property
    def polyhedron(self):
        vertices, edges, offset = [], [], 0
        for part in self:
            points, segments = part.polyhedron
            vertices.append(points)
            edges.append(segments + offset)
            offset += len(points)
        return np.vstack(vertices), np.vstack(edges)

    @cached_property
    def _batch_arrays(self):
        return (
            np.asarray([part.rotation for part in self]),
            np.asarray([part.center for part in self])[:, :, None],
            np.asarray([part.half for part in self])[:, :, None],
            tuple((i, part.shape, part.half) for i, part in enumerate(self) if part.shape != "box"),
        )


def collision_geometry(parameters):
    """Compile once per selected asset. Decorative parts do not bound a cube."""
    parts = [p for p in parameters.get("parts", ()) if p.get("collision", True)]
    if not parts:
        parts = [{"half_size": parameters["half_size"]}]
    return CollisionGeometry(
        Primitive(
            p.get("shape", "box"),
            np.asarray(p.get("position", (0, 0, 0)), dtype=float),
            np.asarray(p["half_size"], dtype=float),
            rotation(p.get("orientation_wxyz", (1, 0, 0, 0))),
        )
        for p in parts
    )


def local_bounds(item, target, geometry=None):
    frame = np.asarray(target.get("rotation", _IDENTITY_ROTATION), dtype=float).T
    relative = frame @ np.asarray(item.get("rotation", _IDENTITY_ROTATION), dtype=float)
    center = frame @ (np.asarray(item["position"]) - np.asarray(target["position"]))
    return _local_bounds(item, geometry, relative, center)


def _local_bounds(item, geometry, relative, center):
    if geometry is None:
        extent = np.abs(relative) @ np.asarray(item["half_size"])
        return center - extent, center + extent
    if isinstance(geometry, CollisionGeometry) and len(geometry) > 1:
        # Use the same matrix products per primitive, in authored part order.
        # The many box walls of measured vessels benefit from one batch.
        part_rots, part_offsets, part_halves, non_boxes = geometry._batch_arrays
        orientations = relative @ part_rots
        origins = center + (relative @ part_offsets)[:, :, 0]
        extents = (np.abs(orientations) @ part_halves)[:, :, 0]
        for i, shape, half in non_boxes:
            if shape == "cylinder":
                orient = orientations[i]
                extents[i] = half[2] * np.abs(orient[:, 2]) + half[0] * np.linalg.norm(
                    orient[:, :2], axis=1
                )
            elif shape == "sphere":
                extents[i] = max(half)
        return np.min(origins - extents, axis=0), np.max(origins + extents, axis=0)
    lows, highs = [], []
    for part in geometry:
        orient = relative @ part.rotation
        origin = center + relative @ part.center
        if part.shape == "cylinder":
            extent = part.half[2] * np.abs(orient[:, 2]) + part.half[0] * np.linalg.norm(
                orient[:, :2], axis=1
            )
        elif part.shape == "sphere":
            extent = np.full(3, max(part.half))
        else:
            extent = np.abs(orient) @ part.half
        lows.append(origin - extent)
        highs.append(origin + extent)
    return np.min(lows, axis=0), np.max(highs, axis=0)


def _placement_envelope(
    item,
    target,
    frame,
    measured_rotation,
    geometry,
    inner_half,
    inner_sections,
    full_containment,
    cache,
):
    item_position, target_position = np.asarray(item["position"]), np.asarray(target["position"])
    key = None
    if cache is not None:
        pose = (item_position, target_position, measured_rotation, frame)
        if all(not array.dtype.hasobject for array in pose):
            key = tuple(
                (array.dtype.str, array.shape, array.strides, array.tobytes()) for array in pose
            )
            previous = cache.get("last")
            if previous is not None and previous[0] == key:
                return previous[1]
    relative = frame.T @ np.asarray(measured_rotation, dtype=float)
    center = frame.T @ (item_position - target_position)
    low, high = _local_bounds(item, geometry, relative, center)
    if inner_sections is None:
        half = np.asarray(inner_half if inner_half is not None else target["half_size"][:2])
        margin = (
            float(min(np.min(low[:2] + half), np.min(half - high[:2])))
            if full_containment
            else float(np.min(half - np.abs(center[:2])))
        )
    else:
        # An open container constrains only geometry at its wall heights. The
        # exposed cup above the rim may extend farther without hitting a wall.
        sections_margins = []
        # Preserve the original clipping precision for nonstandard array types.
        if measured_rotation.dtype != np.dtype(float):
            relative = frame.T @ measured_rotation
        # Edges retain their primitive membership. Batch the rigid transform
        # and clipping rather than repeat dozens of tiny operations each tick.
        vertices, edges = geometry.polyhedron
        vertices = vertices @ relative.T + center
        for section, clipped in _receiver_section_slices(vertices, edges, inner_sections):
            if len(clipped):
                half = np.asarray(section["half_size_m"])
                sections_margins.append(float(np.min(half - np.abs(clipped[:, :2]))))
        margin = min(sections_margins, default=float("nan"))
    result = margin, low[2]
    if key is not None:
        cache["last"] = key, result
    return result


def placement_checks(
    item,
    target,
    target_id,
    *,
    geometry=None,
    inner_half=None,
    floor_m=None,
    inner_sections=None,
    full_containment=True,
    speed_m_s=0.08,
    angular_speed_rad_s=0.3,
    tolerance_m=0.001,
    envelope_cache=None,
):
    """Containment or supported pad placement, with separate auditable evidence.

    Pads allow a stable overhang: the object's center must remain over the pad.
    Containers require the entire collision envelope inside their opening.
    A contact vector, when available, must actually support the object upward.
    An optional cache belongs to one fixed geometry and receiver calibration.
    """
    frame = np.asarray(target.get("rotation", _IDENTITY_ROTATION), dtype=float)
    measured_rotation = np.asarray(item.get("rotation", _IDENTITY_ROTATION))
    margin, measured_bottom = _placement_envelope(
        item,
        target,
        frame,
        measured_rotation,
        geometry,
        inner_half,
        inner_sections,
        full_containment,
        envelope_cache,
    )
    if floor_m is None:
        floor_m = (target.get("floor_z", target["position"][2]) - target["position"][2]) / frame[
            2, 2
        ]
    bottom_error = float(measured_bottom - floor_m)
    velocity = np.asarray(item["velocity"]) - np.asarray(target.get("velocity", (0, 0, 0)))
    angular = np.asarray(item.get("angular_velocity", (0, 0, 0))) - np.asarray(
        target.get("angular_velocity", (0, 0, 0))
    )
    speed, spin = float(np.linalg.norm(velocity)), float(np.linalg.norm(angular))
    support = float(item.get("support_contact_n", {}).get(target_id, 0.0))
    vector = item.get("support_contact_force_w", {}).get(target_id)
    upward = float(np.dot(vector, frame[:, 2])) if vector is not None else float("nan")
    force = robot_contact_force(item)
    return dict(
        inside=bool(isfinite(margin) and margin >= -tolerance_m),
        at_floor=bool(isfinite(bottom_error) and abs(bottom_error) <= 0.012),
        supported=bool(isfinite(support) and isfinite(upward) and support > 0.01 and upward > 0.01),
        released=bool(released(item, force_n=force)),
        stable=bool(
            isfinite(speed) and isfinite(spin) and speed < speed_m_s and spin < angular_speed_rad_s
        ),
        margin_m=margin,
        bottom_error_m=bottom_error,
        support_n=support,
        upward_support_n=upward,
        robot_contact_n=force,
        speed_m_s=speed,
        angular_speed_rad_s=spin,
    )


def placement_ready(checks):
    return all(checks[k] for k in ("inside", "at_floor", "supported", "released", "stable"))


def delivery_metrics(checks):
    # JSON-safe diagnostic sentinel for unavailable/nonfinite measurements.
    return {
        f"{name}_{key}": float(value) if isfinite(float(value)) else -1.0
        for name, evidence in checks.items()
        for key, value in evidence.items()
    }
