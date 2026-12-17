"""Geometry-only flame compression underneath an actually enclosing snuffer.

The task still burns and heats until its physical cap-contact dwell expires.
This display approximation prevents the reused static flame meshes protruding
through the cap roof. A partial/sideways cap does not hide the whole flame.
The points in both source flame meshes use absolute lamp-local coordinates,
so compression must preserve their wick-side base rather than the lamp origin.
The blue outer flame uses a constant36.4mm nominal height (source52mm),
calibrated as a display shape to leave clearance during lateral cap approach;
this does not alter burner power or the contact-based extinction dwell.

Use ``snuffer_flame_meshes`` for runtime rendering. The scale/translation pairs
are affine calculation results, not safe USD commands: USD's authored transform
order can be S*T instead of T*S. Vertex deformation with identity node transforms
preserves the wick anchor independently of that order.
"""

from functools import lru_cache
from math import hypot, isfinite

import numpy as np

FLAMES = (
    ("Visuals/BlueFlame", 0.103, 0.155, 0.008),
    ("Visuals/FlameInner", 0.104, 0.134, 0.004),
)


def snuffer_flame_visuals(
    cap_position,
    cap_rotation,
    lamp_position,
    flame_on,
    *,
    inner_radius_m=0.0204,
    roof_local_z_m=0.032,
    roof_clearance_m=0.0008,
    radial_clearance_m=0.001,
):
    """Return visual scale/translation only; never mutate combustion or score.

    For a nearly upright cap, the roof-plane height is bounded over the entire
    flame cross section. Both ends of the vertical flame bounding cylinder
    must fit inside the cap's radial cavity; convexity then contains the
    intervening section. If that conservative containment fails, retain the
    original flame and its exposed portions instead of an early off shortcut.
    """
    if not isinstance(flame_on, (bool, np.bool_)):
        raise ValueError("flame_on must be the actual combustion boolean")
    if len(cap_position) != 3 or len(lamp_position) != 3 or len(cap_rotation) != 3:
        raise ValueError("expected xyz positions and 3x3 cap rotation")
    if any(len(row) != 3 for row in cap_rotation):
        raise ValueError("expected 3x3 cap rotation")
    values = (
        *cap_position,
        *lamp_position,
        *(v for row in cap_rotation for v in row),
        inner_radius_m,
        roof_local_z_m,
        roof_clearance_m,
        radial_clearance_m,
    )
    if not all(isfinite(float(v)) for v in values):
        raise ValueError("flame geometry must be finite")
    if (
        inner_radius_m <= radial_clearance_m
        or roof_local_z_m <= roof_clearance_m
        or min(roof_clearance_m, radial_clearance_m) < 0
    ):
        raise ValueError("invalid snuffer cavity or clearance")
    n = tuple(float(cap_rotation[i][2]) for i in range(3))
    xy_delta = tuple(float(lamp_position[i]) - float(cap_position[i]) for i in (0, 1))
    far_xy = abs(xy_delta[0]) > 0.06 or abs(xy_delta[1]) > 0.06
    result = []
    for name, base, top, radius in FLAMES:
        scale = 0.70 if name == "Visuals/BlueFlame" else 1.0
        if not flame_on:
            # As before, an actually extinguished mesh is collapsed away.
            result.append({"name": name, "scale": (1e-6,) * 3, "translation": (0.0, 0.0, 0.0)})
            continue
        if not far_xy and n[2] >= 0.985:
            roof_world_z = (
                float(cap_position[2])
                + (
                    roof_local_z_m
                    - roof_clearance_m
                    - n[0] * xy_delta[0]
                    - n[1] * xy_delta[1]
                    - radius * hypot(n[0], n[1])
                )
                / n[2]
            )
            clipped_top = min(float(lamp_position[2]) + base + scale * (top - base), roof_world_z)
            base_world = float(lamp_position[2]) + base
            fits = True
            for z in (base_world, max(base_world, clipped_top)):
                delta = (*xy_delta, z - float(cap_position[2]))
                local_xy = tuple(
                    sum(float(cap_rotation[j][i]) * delta[j] for j in range(3)) for i in (0, 1)
                )
                fits = fits and hypot(*local_xy) + radius <= inner_radius_m - radial_clearance_m
            if fits and clipped_top > base_world:
                scale = max(1e-6, min(scale, (clipped_top - base_world) / (top - base)))
        result.append(
            {
                "name": name,
                "scale": (1.0, 1.0, scale),
                "translation": (0.0, 0.0, base * (1.0 - scale)),
            }
        )
    return tuple(result)


@lru_cache(maxsize=32)
def _validate_immutable_points(points):
    if len(points) < 3 or any(
        len(p) != 3 or not all(isfinite(float(v)) for v in p) for p in points
    ):
        raise ValueError("expected finite frozen source mesh vertices")
    return True


@lru_cache(maxsize=256)
def _deform_immutable_points(points, base, sx, sy, sz):
    return tuple(
        (float(p[0]) * sx, float(p[1]) * sy, base + (float(p[2]) - base) * sz) for p in points
    )


def snuffer_flame_meshes(source_points, cap_position, cap_rotation, lamp_position, flame_on):
    """Deform immutable source vertices directly; reset all node transforms.

    Each frame starts from the frozen USD points, never the previous frame's
    deformed mesh. Flame-off collapses to a microscopic mesh at the wick base.
    The shared visual API supports both direct Mesh and /geometry-child assets.
    """
    transforms = snuffer_flame_visuals(cap_position, cap_rotation, lamp_position, flame_on)
    result = []
    for transform, (name, base, _, _) in zip(transforms, FLAMES):
        points = source_points[name]
        sx, sy, sz = transform["scale"]
        hashable = True
        try:
            hash(points)
        except TypeError:
            hashable = False
        if hashable:
            _validate_immutable_points(points)
            deformed = _deform_immutable_points(points, base, sx, sy, sz)
        else:
            if len(points) < 3 or any(
                len(p) != 3 or not all(isfinite(float(v)) for v in p) for p in points
            ):
                raise ValueError("expected finite frozen source mesh vertices")
            deformed = tuple(
                (float(p[0]) * sx, float(p[1]) * sy, base + (float(p[2]) - base) * sz)
                for p in points
            )
        result.append(
            {
                "name": name,
                "scale": (1.0, 1.0, 1.0),
                "translation": (0.0, 0.0, 0.0),
                "mesh_points": deformed,
            }
        )
    return tuple(result)
