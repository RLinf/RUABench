"""Measured placement evidence, independent of the robot's hand model.

These helpers are opt-in: historical task predicates keep their own contracts.
Geometry uses the declared collision primitives in the receiver's local frame,
not an enclosing box rotated around an otherwise round object.
"""

from dataclasses import dataclass, replace
from functools import cached_property
from itertools import product
from math import isfinite

import numpy as np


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
    contact = item.get("contact_force_n") or {}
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


def released(item, threshold_n=0.1):
    return not item.get("grasped", True) and robot_contact_force(item) < threshold_n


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
    selected = [vertices[(vertices[:, 2] >= low) & (vertices[:, 2] <= high)]]
    a, b = vertices[edges[:, 0]], vertices[edges[:, 1]]
    for z in (low, high):
        if not isfinite(z):
            continue
        crosses = (a[:, 2] < z) & (b[:, 2] > z) | (a[:, 2] > z) & (b[:, 2] < z)
        start, end = a[crosses], b[crosses]
        t = (z - start[:, 2]) / (end[:, 2] - start[:, 2])
        selected.append(start + t[:, None] * (end - start))
    return np.vstack(selected)


def footprint_distance(point, vertices):
    """Distance to the actual convex horizontal footprint, including edges."""
    points = sorted(set(map(tuple, np.asarray(vertices)[:, :2])))
    if not points:
        return float("inf")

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
    result = float("inf")
    for a, b in edges:
        a, b = np.asarray(a), np.asarray(b)
        segment = b - a
        length2 = float(segment @ segment)
        t = np.clip((np.asarray(point) - a) @ segment / length2, 0, 1) if length2 else 0.0
        result = min(result, float(np.linalg.norm(np.asarray(point) - a - t * segment)))
    return result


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
    frame = np.asarray(target.get("rotation", np.eye(3)), dtype=float).T
    relative = frame @ np.asarray(item.get("rotation", np.eye(3)), dtype=float)
    center = frame @ (np.asarray(item["position"]) - np.asarray(target["position"]))
    if geometry is None:
        extent = np.abs(relative) @ np.asarray(item["half_size"])
        return center - extent, center + extent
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
):
    """Containment or supported pad placement, with separate auditable evidence.

    Pads allow a stable overhang: the object's center must remain over the pad.
    Containers require the entire collision envelope inside their opening.
    A contact vector, when available, must actually support the object upward.
    """
    low, high = local_bounds(item, target, geometry)
    frame = np.asarray(target.get("rotation", np.eye(3)), dtype=float)
    center = frame.T @ (np.asarray(item["position"]) - np.asarray(target["position"]))
    half = np.asarray(inner_half if inner_half is not None else target["half_size"][:2])
    margin = (
        float(min(np.min(low[:2] + half), np.min(half - high[:2])))
        if full_containment
        else float(np.min(half - np.abs(center[:2])))
    )
    if inner_sections is not None:
        # An open container constrains only geometry at its wall heights. The
        # exposed cup above the rim may extend farther without hitting a wall.
        sections_margins = []
        relative = frame.T @ np.asarray(item["rotation"])
        # Edges retain their primitive membership. Batch the rigid transform
        # and clipping rather than repeat dozens of tiny operations each tick.
        vertices, edges = geometry.polyhedron
        vertices = vertices @ relative.T + center
        for section in inner_sections:
            half = np.asarray(section["half_size_m"])
            clipped = vertical_slice(vertices, edges, section["min_z_m"], section["max_z_m"])
            if len(clipped):
                sections_margins.append(float(np.min(half - np.abs(clipped[:, :2]))))
        margin = min(sections_margins, default=float("nan"))
    if floor_m is None:
        floor_m = (target.get("floor_z", target["position"][2]) - target["position"][2]) / frame[
            2, 2
        ]
    bottom_error = float(low[2] - floor_m)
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
        released=bool(released(item)),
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
