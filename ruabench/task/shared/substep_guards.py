"""Lightweight substep geometry/drop guards for 20Hz evaluation parity.

Called inside ``Task.step_substep_events(scene, dt, sim_time_s)`` to latch
transient sub-50ms drops or out-of-bounds failures using XYZ-only reads
(``read_substep_position``) without allocating full state snapshots.
"""

from __future__ import annotations


def substep_local_position(scene, entity_id: str, dt: float):
    """Return local (x, y, z) position for an entity during a physics substep, or None."""
    try:
        obj = scene.get(entity_id)
    except KeyError:
        return None
    if obj is None or getattr(obj, "body", True) is None:
        return None
    if hasattr(obj, "read_substep_position"):
        pos = obj.read_substep_position(dt)
    elif hasattr(obj, "read_substep_kinematics"):
        pos = obj.read_substep_kinematics(dt)[0]
    else:
        return None
    return local_position(scene, pos)


def local_position(scene, pos):
    """Localize an already sampled world position without reading the sensor again."""
    loader = getattr(scene, "loader", None)
    ox, oy, oz = getattr(loader, "offset", (0.0, 0.0, 0.0))
    return (pos[0] - ox, pos[1] - oy, pos[2] - oz)


def check_substep_min_z(scene, entity_ids, min_z: float, dt: float) -> str | None:
    """Return the first entity_id whose local z drops below ``min_z``, else None."""
    for entity_id in entity_ids:
        pos = substep_local_position(scene, entity_id, dt)
        if pos is not None and pos[2] < min_z:
            return entity_id
    return None
