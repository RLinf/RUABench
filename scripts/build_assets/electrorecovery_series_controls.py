"""Five authored enclosure forms for each electrorecovery control asset.

PASCO-style insulating mounting plates and RIGOL-style bench instrument boxes
inform these original designs; they are not five manufacturer product models.
Only the fixed knife base / PSU housing changes. Operational interfaces and
moving-body mass, COM, inertia, joint settings and contact parts are cloned.

Some convex outlines use a single visible surface over hidden box/cylinder
colliders. The surface equals their union boundary (32-sided corner cylinders),
preventing coplanar surfaces from overlapping. No old full box remains behind a
rounded or chamfered outline. Mounting ears are solid pads, not drilled holes.
"""

from copy import deepcopy
from math import cos, pi, sin, sqrt
from pathlib import Path

DESIGNS = {
    "knife_switch": ["flatplate", "rounded_plate", "chamfer_plate", "mount_ears", "ribbed_base"],
    "dc_supply": ["flat", "round_corner", "stepped_shell", "protective_corners", "side_ribs"],
}


def _part(name, half, position, source, *, shape="box", orientation=None):
    result = {
        "name": name,
        "half_size": list(half),
        "position": list(position),
        "color": list(source["color"]),
        "collision": True,
    }
    for field in ("physics_material", "contact_offset_m", "opacity"):
        if field in source:
            result[field] = deepcopy(source[field])
    if shape != "box":
        result["shape"] = shape
    if orientation is not None:
        result["orientation_wxyz"] = list(orientation)
    return result


def _rounded_outline(cx, cy, hx, hy, radius, *, rear_only=False):
    if rear_only:
        points = [(cx - hx, cy - hy), (cx + hx, cy - hy)]
        corners = [
            (cx + hx - radius, cy + hy - radius, 0),
            (cx - hx + radius, cy + hy - radius, pi / 2),
        ]
    else:
        corners = [
            (cx + hx - radius, cy + hy - radius, 0),
            (cx - hx + radius, cy + hy - radius, pi / 2),
            (cx - hx + radius, cy - hy + radius, pi),
            (cx + hx - radius, cy - hy + radius, 3 * pi / 2),
        ]
        points = []
    for x, y, start in corners:
        points.extend(
            (x + radius * cos(start + i * pi / 16), y + radius * sin(start + i * pi / 16))
            for i in range(9)
        )
    return points


def _knife_parts(design, source):
    cx, cy, cz = source["position"]
    hx, hy, hz = source["half_size"]
    if any(
        abs(a - b) > 1e-8
        for a, b in zip((cx, cy, cz, hx, hy, hz), (0.080, 0, -0.0525, 0.110, 0.075, 0.0125))
    ):
        raise ValueError("Knife design dimensions require the reviewed 220x150x25 mm base")

    def part(name, half, pos, **kw):
        return _part("base_" + name, half, pos, source, **kw)

    outline = None
    if design in {"rounded_plate", "chamfer_plate"}:
        radius = 0.012
        result = [
            part("long_web", (hx - radius, hy, hz), (cx, cy, cz)),
            part("cross_web", (hx, hy - radius, hz), (cx, cy, cz)),
        ]
        for ix in (-1, 1):
            for iy in (-1, 1):
                if design == "rounded_plate":
                    half, extra = (radius, radius, hz), {"shape": "cylinder"}
                else:
                    half = (radius / sqrt(2), radius / sqrt(2), hz)
                    extra = {"orientation": (cos(pi / 8), 0, 0, sin(pi / 8))}
                result.append(
                    part(
                        f"corner_{'n' if ix < 0 else 'p'}{'n' if iy < 0 else 'p'}",
                        half,
                        (cx + ix * (hx - radius), cy + iy * (hy - radius), cz),
                        **extra,
                    )
                )
        if design == "rounded_plate":
            outline = _rounded_outline(cx, cy, hx, hy, radius)
        else:
            outline = [
                (cx - hx + radius, cy - hy),
                (cx + hx - radius, cy - hy),
                (cx + hx, cy - hy + radius),
                (cx + hx, cy + hy - radius),
                (cx + hx - radius, cy + hy),
                (cx - hx + radius, cy + hy),
                (cx - hx, cy + hy - radius),
                (cx - hx, cy - hy + radius),
            ]
    elif design == "mount_ears":
        # Full-height central support includes pivot x=-.020 and both binding mounts.
        result = [part("body", (0.100, 0.059, hz), (cx, cy, cz))]
        for ix in (-1, 1):
            for iy in (-1, 1):
                result.append(
                    part(
                        f"ear_{'n' if ix < 0 else 'p'}{'n' if iy < 0 else 'p'}",
                        (0.015, 0.015, 0.004),
                        (cx + ix * 0.095, cy + iy * 0.060, cz - hz + 0.004),
                        shape="cylinder",
                    )
                )
    elif design == "ribbed_base":
        # Continuous upper plate; lower core and lateral fins touch at common faces.
        result = [
            part("top", (hx, hy, 0.004), (cx, cy, -0.044)),
            part("core", (0.097, 0.060, 0.0085), (cx, cy, -0.0565)),
        ]
        for ix in (-1, 1):
            for i, y in enumerate((-0.052, -0.026, 0, 0.026, 0.052)):
                result.append(
                    part(
                        f"rib_{'n' if ix < 0 else 'p'}_{i}",
                        (0.0065, 0.005, 0.0085),
                        (cx + ix * 0.1035, y, -0.0565),
                    )
                )
    else:
        raise ValueError(design)
    return result, outline, (cz - hz, cz + hz)


def _supply_parts(design, source):
    cx, cy, cz = source["position"]
    hx, hy, hz = source["half_size"]
    if any(
        abs(a - b) > 1e-8
        for a, b in zip((cx, cy, cz, hx, hy, hz), (0, 0, 0.075, 0.105, 0.075, 0.065))
    ):
        raise ValueError("Supply designs require the reviewed 210x150x130 mm housing")

    def part(name, half, pos, **kw):
        return _part("housing_" + name, half, pos, source, **kw)

    # Full-width/full-height 23 mm front band maintains all original face interfaces.
    front = part("front_band", (hx, 0.0115, hz), (0, -0.0635, cz))
    outline = None
    if design == "round_corner":
        radius = 0.012
        result = [
            part("center_web", (hx - radius, hy, hz), (0, 0, cz)),
            part("front_web", (hx, hy - radius / 2, hz), (0, -radius / 2, cz)),
        ]
        for ix in (-1, 1):
            result.append(
                part(
                    f"rear_corner_{'n' if ix < 0 else 'p'}",
                    (radius, radius, hz),
                    (ix * (hx - radius), hy - radius, cz),
                    shape="cylinder",
                )
            )
        outline = _rounded_outline(0, 0, hx, hy, radius, rear_only=True)
    elif design == "stepped_shell":
        result = [front, part("rear_step", (0.095, 0.0635, 0.059), (0, 0.0115, 0.069))]
    elif design == "protective_corners":
        result = [front, part("rear_core", (0.099, 0.0635, hz), (0, 0.0115, cz))]
        for ix in (-1, 1):
            for iy, y in enumerate((-0.040, 0.063)):
                for iz, z in enumerate((0.020, 0.130)):
                    result.append(
                        part(
                            f"guard_{'n' if ix < 0 else 'p'}_{iy}_{iz}",
                            (0.003, 0.012, 0.010),
                            (ix * 0.102, y, z),
                        )
                    )
    elif design == "side_ribs":
        result = [front, part("rear_core", (0.099, 0.0635, hz), (0, 0.0115, cz))]
        for ix in (-1, 1):
            for i, y in enumerate((-0.035, -0.010, 0.015, 0.040, 0.065)):
                result.append(
                    part(
                        f"rib_{'n' if ix < 0 else 'p'}_{i}",
                        (0.003, 0.0035, 0.055),
                        (ix * 0.102, y, cz),
                    )
                )
    else:
        raise ValueError(design)
    return result, outline, (cz - hz, cz + hz)


def _single_outline_surface(stage, parent, items, outline, limits):
    """Exact union exterior; hidden colliders retain the real decomposed shapes."""
    from pxr import Gf, UsdGeom, UsdShade

    for item in items:
        UsdGeom.Imageable(
            stage.GetPrimAtPath(parent + "/" + item["name"] + "/geometry")
        ).MakeInvisible()
    first = items[0]
    base = parent + "/" + first["name"]
    x, y, z = first["position"]
    # The first part has no orientation; mesh vertices are in that part's frame.
    vertices = [Gf.Vec3f(px - x, py - y, pz - z) for pz in limits for px, py in outline]
    count = len(outline)
    indices = list(reversed(range(count))) + list(range(count, 2 * count))
    for i in range(count):
        j = (i + 1) % count
        indices.extend((i, j, j + count, i + count))
    mesh = UsdGeom.Mesh.Define(stage, base + "/outline_surface")
    mesh.CreatePointsAttr(vertices)
    mesh.CreateFaceVertexCountsAttr([count, count] + [4] * count)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        UsdShade.Material(stage.GetPrimAtPath(base + "/Material"))
    )


def appearance_parts(entity, parameters):
    """Relative part roots eligible for enclosure color/material selection only."""
    if entity == "knife_switch":
        if any(item["name"] == "base_long_web" for item in parameters["fixed_parts"]):
            return ["fixed/base_long_web"]
        return [
            "fixed/" + item["name"]
            for item in parameters["fixed_parts"]
            if item["name"] == "base" or item["name"].startswith("base_")
        ]
    if entity == "dc_supply":
        if any(item["name"] == "housing_center_web" for item in parameters["parts"]):
            return ["housing_center_web"]
        return [
            item["name"]
            for item in parameters["parts"]
            if item["name"] == "housing" or item["name"].startswith("housing_")
        ]
    raise ValueError(entity)


APPEARANCE_PARTS = appearance_parts


def build_design(entity, design, destination: Path):
    """Clone one R4 asset, replace only its reviewed enclosure and save asset.usd."""
    from pxr import UsdPhysics

    from scripts.build_assets.electrorecovery_series_common import clone_stage
    from scripts.build_assets.geometry import parts, validate_parts

    if entity not in DESIGNS or design not in DESIGNS[entity]:
        raise ValueError(f"Unsupported control design: {entity}/{design}")
    stage, parameters = clone_stage(entity, Path(destination))
    original = deepcopy(parameters)
    group, old_name, parent = (
        ("fixed_parts", "base", "/Model/fixed")
        if entity == "knife_switch"
        else ("parts", "housing", "/Model")
    )
    source = next(item for item in parameters[group] if item["name"] == old_name)
    if design not in {"flatplate", "flat"}:
        replacements, outline, limits = (
            _knife_parts if entity == "knife_switch" else _supply_parts
        )(design, source)
        validate_parts(replacements)
        stage.RemovePrim(parent + "/" + old_name)
        parameters[group] = [
            item for item in parameters[group] if item["name"] != old_name
        ] + replacements
        parts(stage, parent, replacements, bottle_colliders=True)
        if outline is not None:
            _single_outline_surface(stage, parent, replacements, outline, limits)
        elif design == "mount_ears":
            # Give the rounded solid pads textureable display meshes too.
            for item in replacements:
                if item.get("shape") == "cylinder":
                    x, y, z = item["position"]
                    radius, _, half_z = item["half_size"]
                    perimeter = [
                        (x + radius * cos(i * pi / 16), y + radius * sin(i * pi / 16))
                        for i in range(32)
                    ]
                    _single_outline_surface(
                        stage, parent, [item], perimeter, (z - half_z, z + half_z)
                    )
        # Every declared replacement really has collision geometry; the obsolete
        # full enclosure prim must be gone, not merely invisible behind the new shape.
        assert not stage.GetPrimAtPath(parent + "/" + old_name)
        for item in replacements:
            from pxr import Usd

            root = stage.GetPrimAtPath(parent + "/" + item["name"])
            assert any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(root))
    for key, value in original.items():
        if key not in {group, "usd_path"}:
            assert parameters[key] == value, f"Protected parameter changed: {key}"
    protected = [item for item in original[group] if item["name"] != old_name]
    assert all(item in parameters[group] for item in protected)
    parameters["usd_path"] = "asset.usd"
    stage.GetRootLayer().Save()
    return parameters
