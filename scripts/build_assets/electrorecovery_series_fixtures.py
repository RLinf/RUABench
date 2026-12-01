"""Static dry fixture variants; the frozen R4 wet parts stay untouched.

These are original engineering support arrangements, not vendor replicas or
removable electrode mechanisms. Units are metres. No Isaac/GPU dependency.
"""

from copy import deepcopy
from math import cos, pi, sin
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

from scripts.build_assets import electrorecovery_series_common as common
from scripts.build_assets.geometry import parts as author_parts
from scripts.build_assets.geometry import validate_parts

DESIGNS = {
    "cell": ("rim_frame", "side_posts", "rear_posts", "corner_posts", "side_clamps"),
    "cathode": ("shoulder", "annular_mount", "twin_tabs", "split_mount", "locating_wings"),
}
FAMILIES = {"cell": "electrolytic_cell_fixture", "cathode": "electrode_carrier"}
_CELL_OLD = {"support_front", "support_rear", "bridge_left", "bridge_right"}
_CATHODE_OLD = {"carrier_shoulder"}
_COLOR = (0.72, 0.75, 0.75)


def _box(name, half, position, yaw=0.0):
    return dict(
        name="fixture_" + name,
        half_size=list(half),
        position=list(position),
        color=list(_COLOR),
        collision=True,
        orientation_wxyz=[cos(yaw / 2), 0.0, 0.0, sin(yaw / 2)],
    )


def _cell_parts(design, original):
    old = [deepcopy(p) for p in original if p["name"] in _CELL_OLD]
    if design == "rim_frame":
        return old
    # The electrode support interfaces remain identical in all five designs.
    out = [p for p in old if p["name"].startswith("support_")]
    if design == "side_posts":
        for s, label in [(-1, "left"), (1, "right")]:
            out += [
                _box(label + "_foot", (0.010, 0.035, 0.003), (s * 0.162, 0, 0.003)),
                _box(label + "_post", (0.006, 0.009, 0.1205), (s * 0.162, 0, 0.1265)),
                _box(label + "_crosshead", (0.014, 0.032, 0.005), (s * 0.154, 0, 0.247)),
            ]
    elif design == "rear_posts":
        for s, label in [(-1, "left"), (1, "right")]:
            out += [
                _box(label + "_rear_foot", (0.020, 0.013, 0.003), (s * 0.125, 0.105, 0.003)),
                _box(label + "_rear_post", (0.006, 0.006, 0.1205), (s * 0.125, 0.105, 0.1265)),
                _box(label + "_cantilever", (0.006, 0.074, 0.005), (s * 0.125, 0.037, 0.247)),
            ]
    elif design == "corner_posts":
        for sx, xname in [(-1, "left"), (1, "right")]:
            for sy, yname in [(-1, "front"), (1, "rear")]:
                name = xname + "_" + yname
                out += [
                    _box(name + "_foot", (0.010, 0.012, 0.003), (sx * 0.162, sy * 0.100, 0.003)),
                    _box(name + "_post", (0.006, 0.006, 0.1205), (sx * 0.162, sy * 0.100, 0.1265)),
                ]
            out.append(_box(xname + "_side_beam", (0.006, 0.106, 0.005), (sx * 0.162, 0, 0.247)))
            for sy, label in [(-1, "front"), (1, "rear")]:
                out.append(
                    _box(
                        xname + "_" + label + "_tie",
                        (0.014, 0.006, 0.005),
                        (sx * 0.154, sy * 0.026, 0.247),
                    )
                )
    elif design == "side_clamps":
        # Four inverted-U saddles, open underneath. The 7 mm slot is x=144..151
        # against a 5 mm wall at x=145..150, with 1 mm clearance on each face.
        # The inside leg is above the liquid, outside both electrode envelopes.
        # Fixed geometry: no claim of spring clamping or adjustable screws.
        for sx, xname in [(-1, "left"), (1, "right")]:
            for sy, yname in [(-1, "front"), (1, "rear")]:
                name = xname + "_" + yname
                y = sy * 0.026
                out += [
                    _box(name + "_saddle_top", (0.010, 0.009, 0.005), (sx * 0.148, y, 0.245)),
                    _box(name + "_outer_leg", (0.003, 0.009, 0.011), (sx * 0.154, y, 0.229)),
                    _box(name + "_inner_leg", (0.0025, 0.009, 0.011), (sx * 0.1415, y, 0.229)),
                ]
    return out


def _cathode_parts(design, original):
    if design == "shoulder":
        return [deepcopy(p) for p in original if p["name"] in _CATHODE_OLD]
    if design == "annular_mount":
        # Each box has an inner tangent face at r=10.5 mm, matching the unchanged
        # insulator. This is an actual open polygonal ring, not a solid disk.
        return [
            _box(
                "annular_%02d" % i,
                (0.01275, 0.0072, 0.006),
                (0.02325 * cos(i * pi / 8), 0.02325 * sin(i * pi / 8), 0.258),
                i * pi / 8,
            )
            for i in range(16)
        ]
    if design == "twin_tabs":
        return [
            _box("tab_hub", (0.017, 0.017, 0.006), (0, 0, 0.258)),
            _box("tab_front", (0.010, 0.010, 0.006), (0, -0.024, 0.258)),
            _box("tab_rear", (0.010, 0.010, 0.006), (0, 0.024, 0.258)),
        ]
    if design == "split_mount":
        return [
            _box("split_left", (0.0045, 0.032, 0.006), (-0.015, 0, 0.258)),
            _box("split_right", (0.0045, 0.032, 0.006), (0.015, 0, 0.258)),
            _box("split_front_tie", (0.026, 0.004, 0.006), (0, -0.026, 0.258)),
            _box("split_rear_tie", (0.026, 0.004, 0.006), (0, 0.026, 0.258)),
        ]
    if design == "locating_wings":
        out = [_box("wing_hub", (0.017, 0.017, 0.006), (0, 0, 0.258))]
        for sx, xname in [(-1, "left"), (1, "right")]:
            for sy, yname in [(-1, "front"), (1, "rear")]:
                # Rotated arms and flat seating pads form a visibly four-lobed
                # flange; pads contact the same two rails, without hanging ears.
                out += [
                    _box(
                        xname + "_" + yname + "_wing",
                        (0.015, 0.005, 0.006),
                        (sx * 0.016, sy * 0.016, 0.258),
                        sx * sy * pi / 4,
                    ),
                    _box(
                        xname + "_" + yname + "_seat",
                        (0.008, 0.006, 0.006),
                        (sx * 0.024, sy * 0.026, 0.258),
                    ),
                ]
        return out
    raise ValueError(design)


def appearance_parts(entity, params):
    """USD component roots eligible for dry surface maps and colours only."""
    if entity not in DESIGNS:
        raise ValueError(entity)
    old = _CELL_OLD if entity == "cell" else _CATHODE_OLD
    return [
        "/Model/" + p["name"]
        for p in params["parts"]
        if p["name"] in old or p["name"].startswith("fixture_")
    ]


APPEARANCE_PARTS = appearance_parts


def _clip_face(poly, normal, offset, inside):
    """Clip a convex 3-D face; a boundary alone is not an outside polygon."""
    if not poly:
        return []
    signed = [float(np.dot(p, normal) - offset) for p in poly]
    eps = 1e-10
    if not inside and max(signed) <= eps:
        return []
    result = []
    last, dl = poly[-1], signed[-1]
    last_in = dl <= eps if inside else dl >= -eps
    for point, dp in zip(poly, signed):
        current_in = dp <= eps if inside else dp >= -eps
        if current_in != last_in:
            result.append(last + (point - last) * (dl / (dl - dp)))
        if current_in:
            result.append(point)
        last, dl, last_in = point, dp, current_in
    # Reject duplicate-edge or zero-area remnants before triangulation.
    clean = []
    for p in result:
        if not clean or np.linalg.norm(p - clean[-1]) > eps:
            clean.append(p)
    if len(clean) > 1 and np.linalg.norm(clean[0] - clean[-1]) <= eps:
        clean.pop()
    if len(clean) < 3:
        return []
    area = sum(
        (np.cross(clean[i] - clean[0], clean[i + 1] - clean[0]) for i in range(1, len(clean) - 1)),
        np.zeros(3),
    )
    return clean if np.linalg.norm(area) > 1e-14 else []


def _box_frame(p):
    q = p.get("orientation_wxyz", (1, 0, 0, 0))
    c, s = 1 - 2 * q[3] ** 2, 2 * q[0] * q[3]
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _union_surfaces(stage, items):
    """Exact planar box-union boundary, partitioned by original part material.

    Subtract every other convex box from each source face. Coplanar exterior
    patches belong to the first part only, avoiding per-part UV competition.
    Original boxes remain hidden collision shapes; no hole is filled and no
    single convex hull is used for the annular mount's visual or collision.
    """
    if len(items) < 2:
        return
    records = []
    for p in items:
        center, half, rotation = np.array(p["position"]), np.array(p["half_size"]), _box_frame(p)
        planes = [
            (sign * rotation[:, axis], float(np.dot(sign * rotation[:, axis], center) + half[axis]))
            for axis in range(3)
            for sign in (-1, 1)
        ]
        vertices = np.array(
            [
                center + rotation @ (half * np.array([x, y, z]))
                for x in (-1, 1)
                for y in (-1, 1)
                for z in (-1, 1)
            ]
        )
        records.append((center, half, rotation, planes, vertices))
    for index, (p, record) in enumerate(zip(items, records)):
        center, half, rotation, _, _ = record
        points, faces, normals = [], [], []
        for axis in range(3):
            a, b = [i for i in range(3) if i != axis]
            for sign in (-1, 1):
                normal = sign * rotation[:, axis]
                poly = []
                for va, vb in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                    v = np.zeros(3)
                    v[axis] = sign * half[axis]
                    v[a], v[b] = va * half[a], vb * half[b]
                    poly.append(center + rotation @ v)
                if np.dot(np.cross(poly[1] - poly[0], poly[2] - poly[0]), normal) < 0:
                    poly.reverse()
                pieces = [poly]
                offset = float(np.dot(poly[0], normal))
                for other_index, (_, _, _, planes, vertices) in enumerate(records):
                    if other_index == index:
                        continue
                    distances = vertices @ normal - offset
                    if distances.min() > 1e-10 or distances.max() < -1e-10:
                        continue
                    # Same outward boundary: keep its first material assignment.
                    if distances.max() <= 1e-10 and other_index > index:
                        continue
                    remaining = []
                    for piece in pieces:
                        inside = piece
                        for n, d in planes:
                            outside = _clip_face(inside, n, d, False)
                            if outside:
                                remaining.append(outside)
                            inside = _clip_face(inside, n, d, True)
                            if not inside:
                                break
                    pieces = remaining
                    if not pieces:
                        break
                for piece in pieces:
                    # Faces remain convex after half-space subtraction, so a fan
                    # is exact; disconnected patches and holes stay disconnected.
                    local = [(v - center) @ rotation for v in piece]
                    start = len(points)
                    points.extend(local)
                    for k in range(1, len(local) - 1):
                        if (
                            np.linalg.norm(np.cross(local[k] - local[0], local[k + 1] - local[0]))
                            <= 1e-14
                        ):
                            continue
                        faces.append((start, start + k, start + k + 1))
                        normals.append(normal @ rotation)
        base = "/Model/" + p["name"]
        # Native rounded baseline parts already have a separate collider. New
        # cubes use geometry for collision: preserve that cube before replacing.
        old = stage.GetPrimAtPath(base + "/geometry")
        collision_path = base + "/collision_geometry"
        if old.HasAPI(UsdPhysics.CollisionAPI) and not stage.GetPrimAtPath(collision_path):
            Sdf.CopySpec(stage.GetRootLayer(), old.GetPath(), stage.GetRootLayer(), collision_path)
        if stage.GetPrimAtPath(collision_path):
            UsdGeom.Imageable(stage.GetPrimAtPath(collision_path)).MakeInvisible()
        stage.RemovePrim(base + "/geometry")
        mesh = UsdGeom.Mesh.Define(stage, base + "/geometry")
        mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in points])
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
        mesh.CreateNormalsAttr([Gf.Vec3f(*n) for n in normals])
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
        mesh.CreateSubdivisionSchemeAttr("none")
        material = UsdShade.Material(stage.GetPrimAtPath(base + "/Material"))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def _xy_corners(p):
    q = p.get("orientation_wxyz", (1, 0, 0, 0))
    c, s = 1 - 2 * q[3] ** 2, 2 * q[0] * q[3]
    x, y = p["position"][:2]
    hx, hy = p["half_size"][:2]
    return [
        (x + c * a - s * b, y + s * a + c * b)
        for a, b in [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    ]


def _clip(poly, axis, bound, above):
    if not poly:
        return []
    result = []
    last = poly[-1]
    last_in = (last[axis] >= bound) if above else (last[axis] <= bound)
    for point in poly:
        inside = (point[axis] >= bound) if above else (point[axis] <= bound)
        if inside != last_in:
            t = (bound - last[axis]) / (point[axis] - last[axis])
            result.append(tuple(last[k] + t * (point[k] - last[k]) for k in range(2)))
        if inside:
            result.append(point)
        last, last_in = point, inside
    return result


def support_contacts(params):
    """Per-piece seating patches on the fixed rails, in cathode local mm².

    Areas are individual patches, not a union: adjacent components can overlap.
    This proves material seating rather than merely overlapping bounding boxes.
    """
    paths = set(appearance_parts("cathode", params))
    contacts = []
    # Cell x limits translated by the unchanged cathode x offset of +84 mm.
    for p in params["parts"]:
        if "/Model/" + p["name"] not in paths:
            continue
        if abs(p["position"][2] - p["half_size"][2] - 0.252) > 1e-9:
            raise ValueError("Carrier seat bottom must remain z=.252: " + p["name"])
        for sign, rail in [(-1, "front"), (1, "rear")]:
            poly = _xy_corners(p)
            for axis, lower, upper in [
                (0, -0.237, 0.069),
                (1, sign * 0.026 - 0.006, sign * 0.026 + 0.006),
            ]:
                poly = _clip(_clip(poly, axis, lower, True), axis, upper, False)
            area = (
                abs(sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(poly, poly[1:] + poly[:1]))) / 2
            )
            if area > 1e-12:
                contacts.append(
                    dict(
                        part=p["name"],
                        rail=rail,
                        area_mm2=area * 1e6,
                        polygon_mm=[[x * 1000, y * 1000] for x, y in poly],
                    )
                )
    for rail in ("front", "rear"):
        if not any(c["rail"] == rail for c in contacts):
            raise ValueError("No actual carrier material seated on " + rail + " rail")
    return contacts


def build_design(entity, design, destination: Path) -> dict:
    """Write destination/asset.usd and return its complete compound parameters."""
    if entity not in DESIGNS or design not in DESIGNS[entity]:
        raise ValueError((entity, design))
    stage, params = common.clone_stage(entity, Path(destination))
    original = deepcopy(params["parts"])
    targets = _CELL_OLD if entity == "cell" else _CATHODE_OLD
    replacement = (_cell_parts if entity == "cell" else _cathode_parts)(design, original)
    baseline = design == DESIGNS[entity][0]
    if not baseline:
        for name in targets:
            if not stage.GetPrimAtPath("/Model/" + name):
                raise ValueError("Frozen R4 fixture missing " + name)
            stage.RemovePrim("/Model/" + name)
        author_parts(stage, "/Model", replacement)
        params["parts"] = [p for p in original if p["name"] not in targets] + replacement
    # Only the nominated dry components can differ from frozen R4.
    assert [
        p
        for p in params["parts"]
        if p["name"] not in targets and not p["name"].startswith("fixture_")
    ] == [p for p in original if p["name"] not in targets]
    validate_parts(params["parts"])
    if entity == "cathode":
        support_contacts(params)
    appearance = set(appearance_parts(entity, params))
    _union_surfaces(stage, [p for p in params["parts"] if "/Model/" + p["name"] in appearance])
    # Compound extents are conservative about the original entity origin, which
    # is at table height. Include unchanged terminal boots as well as new feet.
    bounds = [0.0, 0.0, 0.0]
    for p in params["parts"]:
        for x, y in _xy_corners(p):
            bounds[0] = max(bounds[0], abs(x))
            bounds[1] = max(bounds[1], abs(y))
        bounds[2] = max(bounds[2], abs(p["position"][2]) + p["half_size"][2])
    params["half_size"] = bounds
    params["usd_path"] = "asset.usd"
    stage.GetRootLayer().Save()
    return params
