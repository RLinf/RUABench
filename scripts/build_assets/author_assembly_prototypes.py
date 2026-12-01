"""Independent geometry/mechanism proposals for five conflicting task designs.

These USDs are not replacements for the legacy tasks and have no scoring hook.
Dimensions are explicit CAD proposals, not approved fits or measured contacts.
"""

import argparse
import math
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.author_mechanical_designs import (
    ROOT,
    box,
    cad_bounds,
    cylinder,
    material_finish,
)
from scripts.build_assets.geometry import author, parts, rigid, transform
from scripts.build_assets.package import refresh_dependencies, write_json

PROTOTYPES = {
    "W-U01": "d_shaft_knob",
    "W-U02": "filter_tool_press",
    "W-U03": "captive_fastener",
    "W-U13": "keyed_plug_socket",
    "W-U14": "lever_press_linkage",
}


def contact_records(stage):
    records = []
    static_components = {
        p.GetPath()
        for p in stage.GetDefaultPrim().GetChildren()
        if p.IsA(UsdGeom.Xform) and any(q.HasAPI(UsdPhysics.CollisionAPI) for q in Usd.PrimRange(p))
    }
    actions = {
        "valve_fixture": "shaft_contact",
        "knob": "grasp_align_lower_release",
        "housing": "guide_to_stop",
        "cartridge": "grasp_insert",
        "press_rod": "grasp_press_withdraw",
        "tool_rack": "park_tool",
        "bracket": "align_seat",
        "captive_screw": "bit_engagement_and_coupling_proposal",
        "driver": "grasp_engage_rotate_withdraw",
        "socket": "key_guide_and_stop",
        "plug": "align_insert_release",
        "lever": "push_handle",
        "connecting_rod": "constraint_transmission",
        "ram": "pin_press_contact",
        "pin": "align_depth_release",
        "frame": "fixture_support",
    }
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetPath() not in static_components:
            continue
        owner = str(prim.GetPath())
        colliders = [
            str(p.GetPath()) for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)
        ]
        records.append(
            dict(
                owner=owner,
                parts=colliders,
                frame="current owner local; metres; WXYZ",
                contact_surface="declared component surfaces; see source.json",
                action=actions.get(prim.GetName(), "component_contact_proposal"),
                stage="design_review",
                position_m=None,
                orientation_wxyz=None,
                approach_axis=None,
                tolerance={"position_m": None, "angle_rad": None},
                consumer=None,
            )
        )
    return records


def profile(radius, *, flat=None, count=48):
    return [
        (
            min(radius, flat / math.cos(a)) * math.cos(a),
            min(radius, flat / math.cos(a)) * math.sin(a),
        )
        if flat is not None and math.cos(a) > flat / radius
        else (radius * math.cos(a), radius * math.sin(a))
        for a in (i * math.tau / count for i in range(count))
    ]


def ring(name, outer, inner, height, bottom=0):
    """Explicit convex wedges; no convex hull ever fills the complete bore."""
    result = []
    for i in range(len(inner)):
        j = (i + 1) % len(inner)
        polygon = [inner[i], outer[i], outer[j], inner[j]]
        lo = [min(p[k] for p in polygon) for k in (0, 1)]
        hi = [max(p[k] for p in polygon) for k in (0, 1)]
        item = box(
            f"{name}_{i}",
            [hi[0] - lo[0], hi[1] - lo[1], height],
            [(hi[0] + lo[0]) / 2, (hi[1] + lo[1]) / 2, bottom + height / 2],
        )
        item["polygon_xy"] = polygon
        result.append(item)
    return result


def prism(stage, path, polygon, height, bottom):
    """Polygon is in asset XY; authored nominal owner transform is cleared."""
    if polygon[-1] == polygon[0]:
        polygon = polygon[:-1]
    prim = stage.GetPrimAtPath(path)
    parent = prim.GetParent()
    UsdGeom.Xformable(parent).ClearXformOpOrder()
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.ClearXformOpOrder()
    n = len(polygon)
    points = [Gf.Vec3f(x, y, z) for z in (bottom, bottom + height) for x, y in polygon]
    faces = [list(reversed(range(n))), list(range(n, 2 * n))] + [
        [i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)
    ]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(
        [
            Gf.Vec3f(min(p[0] for p in polygon), min(p[1] for p in polygon), bottom),
            Gf.Vec3f(max(p[0] for p in polygon), max(p[1] for p in polygon), bottom + height),
        ]
    )
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")


def proposed_mass(name, items):
    total = 0.0
    for item in items:
        h = item["half_size"]
        if "polygon_xy" in item:
            poly = item["polygon_xy"]
            area = (
                abs(
                    sum(
                        a[0] * b[1] - b[0] * a[1]
                        for a, b in zip(poly, poly[1:] + poly[:1], strict=True)
                    )
                )
                / 2
            )
            volume = area * 2 * h[2]
        elif item.get("shape") == "cylinder":
            volume = math.pi * h[0] ** 2 * 2 * h[2]
        else:
            volume = 8 * h[0] * h[1] * h[2]
        polymer = name in ("knob", "cartridge", "plug", "socket") or any(
            s in item["name"] for s in ("handle", "grip")
        )
        total += volume * (1200 if polymer else 7800)
    return max(total, 0.001)


def component(folder, name, items, role, mass=None):
    mass = proposed_mass(name, items) if mass is None else mass
    nominal = [
        {**{k: v for k, v in item.items() if k != "polygon_xy"}, "contact_offset_m": 0.0002}
        for item in items
    ]
    p = dict(parts=nominal, mass_kg=mass, usd_path=name + ".usd")
    path = folder / (name + ".usd")
    author(path, EntitySpec(name, role, "template/compound", (0, 0, 0), p), "compound")
    stage = Usd.Stage.Open(str(path))
    for item in items:
        if "polygon_xy" in item:
            prism(
                stage,
                "/Model/" + item["name"] + "/geometry",
                item["polygon_xy"],
                item["half_size"][2] * 2,
                item["position"][2] - item["half_size"][2],
            )
    material_finish(stage, component_context=name)
    stage.GetRootLayer().Save()
    return {"name": name, "file": name + ".usd", "role": role, "parts": items, "mass_kg": mass}


def recipes(kind):
    if kind == "d_shaft_knob":
        shaft = ring("shaft", profile(0.006, flat=0.004), [(0, 0)] * 48, 0.018, 0.020)
        # Solid shaft uses center triangles (degenerate inner wedge removed).
        for item in shaft:
            item["polygon_xy"] = item["polygon_xy"][:3]
        return [
            (
                "valve_fixture",
                [cylinder("body", 0.020, 0.020, [0, 0, 0.010])] + shaft,
                "static",
                (0, 0, 0),
            ),
            (
                "knob",
                ring("bore", profile(0.020), profile(0.0065, flat=0.0045), 0.018)
                + [cylinder("cap", 0.020, 0.006, [0, 0, 0.021])],
                "movable",
                (0.065, 0, 0),
            ),
        ]
    if kind == "filter_tool_press":
        return [
            (
                "housing",
                [cylinder("floor", 0.027, 0.004, [0, 0, 0.002])]
                + ring("guide", profile(0.027), profile(0.019), 0.040, 0.004),
                "static",
                (0, 0, 0),
            ),
            (
                "cartridge",
                [
                    cylinder("body", 0.018, 0.040, [0, 0, 0.020]),
                    cylinder("grip", 0.012, 0.008, [0, 0, 0.044]),
                ],
                "movable",
                (0.075, 0, 0),
            ),
            (
                "press_rod",
                [
                    cylinder("foot", 0.008, 0.006, [0, 0, 0.003]),
                    cylinder("shaft", 0.006, 0.064, [0, 0, 0.038]),
                    cylinder("grip", 0.014, 0.026, [0, 0, 0.083]),
                ],
                "movable",
                (0.130, 0, 0),
            ),
            (
                "tool_rack",
                [
                    box("base", [0.065, 0.050, 0.006], [0, 0, 0.003]),
                    box("back", [0.065, 0.006, 0.070], [0, 0.022, 0.041]),
                    box("shelf_left", [0.018, 0.040, 0.008], [-0.022, 0, 0.072]),
                    box("shelf_right", [0.018, 0.040, 0.008], [0.022, 0, 0.072]),
                ],
                "static",
                (0.190, 0, 0),
            ),
        ]
    if kind == "captive_fastener":
        return [
            (
                "bracket",
                ring("bore", profile(0.018), profile(0.0035), 0.006)
                + [box("upright", [0.012, 0.036, 0.032], [-0.012, 0, 0.022])],
                "movable",
                (0, 0, 0),
            ),
            (
                "captive_screw",
                [cylinder("shank", 0.0028, 0.024, [0, 0, 0.012])]
                + ring("head", profile(0.007, count=6), profile(0.0034, count=6), 0.007, 0.024)
                + [cylinder("socket_floor", 0.007, 0.002, [0, 0, 0.025])],
                "movable",
                (0.055, 0, 0),
            ),
            (
                "driver",
                ring("bit", profile(0.003, count=6), [(0, 0)] * 6, 0.012)
                + [
                    cylinder("shaft", 0.003, 0.040, [0, 0, 0.032]),
                    cylinder("handle", 0.014, 0.050, [0, 0, 0.077]),
                ],
                "movable",
                (0.095, 0, 0),
            ),
            (
                "tool_rack",
                [
                    box("base", [0.050, 0.040, 0.006], [0, 0, 0.003]),
                    box("left_post", [0.010, 0.030, 0.052], [-0.018, 0, 0.032]),
                    box("right_post", [0.010, 0.030, 0.052], [0.018, 0, 0.032]),
                ],
                "static",
                (0.145, 0, 0),
            ),
        ]
    if kind == "keyed_plug_socket":
        walls = [
            box("floor", [0.050, 0.040, 0.004], [0, 0, 0.002]),
            box("back", [0.040, 0.0076, 0.024], [0, -0.0122, 0.016]),
            box("front", [0.040, 0.0076, 0.024], [0, 0.0122, 0.016]),
            box("left", [0.0076, 0.0168, 0.024], [-0.0162, 0, 0.016]),
            box("right_lower", [0.0076, 0.010, 0.024], [0.0162, -0.0034, 0.016]),
            box("key_wall", [0.0036, 0.0068, 0.024], [0.0182, 0.005, 0.016]),
        ]
        return [
            ("socket", walls, "static", (0, 0, 0)),
            (
                "plug",
                [
                    box("nose", [0.024, 0.016, 0.024], [0, 0, 0.012]),
                    box("key", [0.004, 0.006, 0.024], [0.014, 0.005, 0.012]),
                    box("grip", [0.040, 0.030, 0.020], [0, 0, 0.034]),
                ],
                "movable",
                (0.070, 0, 0),
            ),
        ]
    raise ValueError(kind)


def press(stage):
    """True four-body constrained slider-crank; native stability not yet tested."""
    definitions = {
        "frame": (
            (0, 0, 0),
            [
                box("base", [0.160, 0.120, 0.012], [0.040, 0, 0.006]),
                box("upright_left", [0.024, 0.016, 0.180], [0, -0.045, 0.102]),
                box("upright_right", [0.024, 0.016, 0.180], [0, 0.045, 0.102]),
                box("crossbar", [0.024, 0.106, 0.020], [0, 0, 0.200]),
            ],
            None,
        ),
        "lever": (
            (0, 0, 0.180),
            [
                box("arm", [0.150, 0.018, 0.018], [0.060, 0, 0]),
                cylinder(
                    "grip",
                    0.010,
                    0.065,
                    [0.130, 0, 0],
                    orientation_wxyz=[math.sqrt(0.5), math.sqrt(0.5), 0, 0],
                ),
            ],
            0.20,
        ),
        "connecting_rod": (
            (0.045, 0, 0.150),
            [box("link", [0.012, 0.016, 0.060], [0, 0, 0])],
            0.05,
        ),
        "ram": (
            (0.045, 0, 0.120),
            [
                cylinder("body", 0.010, 0.045, [0, 0, 0]),
                box("foot", [0.026, 0.026, 0.006], [0, 0, -0.0225]),
            ],
            0.12,
        ),
    }
    for name, (position, items, mass) in definitions.items():
        prim = UsdGeom.Xform.Define(stage, "/Model/" + name).GetPrim()
        transform(prim, position)
        parts(stage, str(prim.GetPath()), items)
        if mass is not None:
            rigid(prim, {"mass_kg": mass})
        else:
            rigid(prim, {"mass_kg": 2.0}, kinematic=True)
    guides = ring("pin_guide", profile(0.014), profile(0.0046), 0.048, 0.012)
    for item in guides:
        item["position"][0] += 0.045
        item["polygon_xy"] = [(x + 0.045, y) for x, y in item["polygon_xy"]]
    parts(
        stage,
        "/Model/frame",
        [{k: v for k, v in item.items() if k != "polygon_xy"} for item in guides],
    )
    for item in guides:
        prism(stage, "/Model/frame/" + item["name"] + "/geometry", item["polygon_xy"], 0.048, 0.012)
    pin = UsdGeom.Xform.Define(stage, "/Model/pin").GetPrim()
    transform(pin, (0.045, 0, 0.0495))
    parts(stage, "/Model/pin", [cylinder("body", 0.004, 0.045, [0, 0, 0.0225])])
    rigid(pin, {"mass_kg": 0.020})
    for name, a, b, pa, pb, axis, limits in [
        ("handle_pivot", "frame", "lever", [0, 0, 0.180], [0, 0, 0], "Y", [0, 35]),
        ("crank_pin", "lever", "connecting_rod", [0.045, 0, 0], [0, 0, 0.030], "Y", [-90, 90]),
        ("ram_pin", "connecting_rod", "ram", [0, 0, -0.030], [0, 0, 0], "Y", [-90, 90]),
        ("ram_guide", "frame", "ram", [0.045, 0, 0.120], [0, 0, 0], "Z", [-0.040, 0]),
    ]:
        cls = UsdPhysics.PrismaticJoint if name == "ram_guide" else UsdPhysics.RevoluteJoint
        joint = cls.Define(stage, "/Model/" + name)
        joint.CreateBody0Rel().SetTargets(["/Model/" + a])
        joint.CreateBody1Rel().SetTargets(["/Model/" + b])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*pa))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*pb))
        joint.CreateAxisAttr(axis)
        joint.CreateLowerLimitAttr(limits[0])
        joint.CreateUpperLimitAttr(limits[1])
        joint.CreateCollisionEnabledAttr(False)
    # Frame is a static world anchor, not an animated handle->pin teleport.


def build(task, kind, root=ROOT):
    folder = Path(root) / f"assets/models/mechanisms/assembly_prototypes/variants/{kind}/v1"
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True)
    stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    parent = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(parent)
    source = []
    if kind == "lever_press_linkage":
        press(stage)
        source = [
            {
                "dimensions": "45mm crank, 60mm rod, 130mm handle; 0..35deg lever, 40mm ram guide",
                "limitation": "pin guide/retention and insertion-resistance model remain unresolved; linkage is not a completed pin-install task",
            }
        ]
    else:
        for name, items, role, offset in recipes(kind):
            record = component(folder, name, items, role)
            source.append(record)
            prim = UsdGeom.Xform.Define(stage, "/Model/" + name).GetPrim()
            prim.GetReferences().AddReference(name + ".usd")
            UsdGeom.Xformable(prim).AddTranslateOp(opSuffix="staging").Set(Gf.Vec3d(*offset))
        if kind == "captive_fastener":
            source.append(
                {
                    "limitation": "geometry/bit engagement only; captive constraint and helical rotation/translation coupling not implemented"
                }
            )
    material_finish(stage)
    stage.GetRootLayer().Save()
    acceptance = dict.fromkeys(("collision_overlay", "functions", "robot_video"), "not_checked")
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(
            {"asset_id": "template/compound", "parameters": {"usd_path": "asset.usd"}},
            sort_keys=False,
        )
    )
    write_json(folder / "source.json", source)
    write_json(
        folder / "metadata.json",
        {
            "geometry": {
                **cad_bounds(stage),
                "design": kind,
                "frame": "asset and component local; metres; +Z up; WXYZ",
                "dimensions_status": "explicit CAD proposal; not approved production tolerances",
                "source": "source.json and author script",
            },
            "physics": {
                "status": "not_checked",
                "scope": "independent collision/component/constraint proposal, no task integration",
            },
            "visual": {
                "attributes": {
                    "design": kind,
                    "texture": "uniform material intent",
                    "color": "component intent",
                }
            },
            "active": {
                "contact_records": contact_records(stage),
                "contacts": {
                    "owner": "/Model",
                    "position_m": None,
                    "orientation_wxyz": None,
                    "tolerance_m": None,
                    "consumer": None,
                },
            },
            "passive": {
                "limits": [
                    "Legacy task scorer/expert unchanged; no docking/occupancy controller is supplied by this asset.",
                    "No retention, frictional thread torque, interference fit, indicator wiring or native task success claimed.",
                ]
            },
            "acceptance": acceptance,
            "intended_task": task,
            "integration": "not_integrated",
            "license": "Apache-2.0",
        },
    )
    write_json(
        folder / "asset.json",
        {
            "schema": "rbench.asset.v2",
            "asset_id": kind,
            "category": "mechanisms",
            "version": 1,
            "units": "m_kg_s",
            "usd": "asset.usd",
            "parameters": "parameters.yaml",
            "metadata": "metadata.json",
            "files": [p.name for p in folder.iterdir() if p.is_file()],
            "author_script": "scripts/build_assets/author_assembly_prototypes.py",
            "license": "Apache-2.0",
            "provenance": {
                "source": "Original RBench procedural CAD proposal",
                "license": "Apache-2.0",
            },
            "acceptance": acceptance,
        },
    )
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    targets = [
        ROOT / f"assets/models/mechanisms/assembly_prototypes/variants/{kind}/v1"
        for kind in PROTOTYPES.values()
    ]
    if any(p.exists() for p in targets):
        raise FileExistsError("prototype already exists; choose explicit new versions")
    for task, kind in PROTOTYPES.items():
        print(build(task, kind))


if __name__ == "__main__":
    main()
