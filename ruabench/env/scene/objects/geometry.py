"""Rigid-object coordinate transforms and local landmarks."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


def cpu_row(body, row):
    """Read just one CPU row without constructing a tensor per scalar."""
    if not hasattr(row, "tolist"):
        return row
    device = getattr(row, "device", None)
    if device is None:
        device = getattr(body, "device", None)
    return row.tolist() if getattr(device, "type", device) == "cpu" else row


def link_velocities(velocities, rotations, offsets):
    """Convert batched center-of-mass velocities to link velocities for 3D rows."""
    x, y, z = np.einsum("nij,nj->ni", rotations, offsets).T
    wx, wy, wz = velocities[:, 3:6].T
    delta = np.column_stack((wy * z - wz * y, wz * x - wx * z, wx * y - wy * x))
    return velocities[:, :3] + delta


def immutable_numeric_rows(values, width=None, *, finite=False):
    """Recognize builtin tuple rows of real numbers without invoking caller array protocols."""
    if values.__class__ is not tuple:
        return False
    previous = None
    for row in values:
        if row.__class__ is not tuple:
            return False
        if row is previous:
            continue
        if width is not None and len(row) != width:
            return False
        for value in row:
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                return False
            if finite and not isfinite(value):
                return False
        previous = row
    return True


def rotation_matrix(quaternion):
    w, x, y, z = quaternion
    scale = 2 / (w * w + x * x + y * y + z * z)
    return (
        (1 - scale * (y * y + z * z), scale * (x * y - z * w), scale * (x * z + y * w)),
        (scale * (x * y + z * w), 1 - scale * (x * x + z * z), scale * (y * z - x * w)),
        (scale * (x * z - y * w), scale * (y * z + x * w), 1 - scale * (x * x + y * y)),
    )


def translate_entity_state(world_state, offset):
    x, y, z = offset
    if x or y or z:
        local = dict(world_state)
        p = local.get("position")
        if p is not None:
            local["position"] = [p[0] - x, p[1] - y, p[2] - z]
        for key in (
            "grasp_position",
            "handle_position",
            "moving_position",
            "center_of_mass_w",
        ):
            v = local.get(key)
            if v is not None:
                local[key] = [v[0] - x, v[1] - y, v[2] - z]
        fz = local.get("floor_z")
        if fz is not None:
            local["floor_z"] = fz - z
        sb = local.get("surface_bounds_w")
        if sb is not None:
            local["surface_bounds_w"] = tuple([p[0] - x, p[1] - y, p[2] - z] for p in sb)
        scp = local.get("support_contact_points_w")
        if scp is not None:
            local["support_contact_points_w"] = {
                name: [([p[0] - x, p[1] - y, p[2] - z], force) for p, force in contacts]
                for name, contacts in scp.items()
            }
        return local
    local = dict(world_state)
    for key in ("position", "grasp_position", "handle_position", "moving_position"):
        v = local.get(key)
        if v is not None and not isinstance(v, list):
            local[key] = list(v)
    return local


@dataclass(frozen=True)
class RigidPoint:
    local_m: tuple[float, float, float]

    def __post_init__(self):
        if len(self.local_m) != 3 or any(not isfinite(v) for v in self.local_m):
            raise ValueError("rigid point requires finite local xyz")

    def offset(self, body):
        return tuple(sum(row[j] * self.local_m[j] for j in range(3)) for row in body["rotation"])

    def position(self, body):
        return tuple(a + b for a, b in zip(body["position"], self.offset(body), strict=True))

    def velocity(self, body):
        x, y, z = self.offset(body)
        wx, wy, wz = body["angular_velocity"]
        rotation = (wy * z - wz * y, wz * x - wx * z, wx * y - wy * x)
        return tuple(a + b for a, b in zip(body["link_velocity"], rotation, strict=True))
