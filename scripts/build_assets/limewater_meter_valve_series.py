"""Package compatible rotameter frames and passive laboratory valve variants."""

import argparse
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.assets import AssetResolver
from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import parts as author_parts
from scripts.build_assets.limewater_asset_surfaces import (
    FINISHES,
    apply_surface,
    write_variant,
)

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "assets/models/laboratory/limewater_hardware/variants"
METER = ROOT / "assets/models/tools/gas_rotameter"
VALVE = ROOT / "assets/models/mechanisms/laboratory_gas_valve"
METER_DESIGNS = (
    "rectangular_bezel",
    "rounded_bezel",
    "twin_rail",
    "panel_flange",
    "guarded_pedestal",
)
VALVE_DESIGNS = (
    "straight_lever",
    "rounded_lever",
    "tapered_lever",
    "waisted_lever",
    "stepped_lever",
)
COLOR_KEYS = ("white", "graphite", "blue", "green", "red")
FRONT = np.array([0.68, -0.733, 0.0])
FRONT /= np.linalg.norm(FRONT)
TANGENT = np.array([-FRONT[1], FRONT[0], 0.0])
UP = np.array([0.0, 0.0, 1.0])
SOURCES = (
    {
        "url": "https://cdn.brooksinstrument.com/~/media/brooks/documentation/products/legacy%20products/brooks/variable-area-flow-meter-data-sheet-1350e-1355e.pdf",
        "use": "Glass metering tube, protected readable scale, metal frame and bench/panel mounting.",
    },
    {
        "url": "https://assets.dwyeromega.com/spec/VF_Datasheet.pdf",
        "use": "Vertical direct-reading float instrument with a contrasting white background; no manufacturer CO2 calibration is claimed.",
    },
    {
        "url": "https://www.swagelok.com/downloads/webcatalogs/EN/MS-02-331.PDF",
        "use": "Single-lever instrumentation isolation valve and practical handle/mounting forms, not a branded product replica.",
    },
)


def relative(path, folder):
    return os.path.relpath(path, folder).replace("\\", "/")


def stage_with_reference(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    root.GetReferences().AddReference(relative(source, path.parent), "/Model")
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    return stage


def deactivate(stage, path):
    if stage.GetPrimAtPath(path):
        stage.OverridePrim(path).SetActive(False)


def rounded_rectangle(width, height, radius, segments=5):
    radius = min(radius, width / 2, height / 2)
    result = []
    for x, y, start in (
        (width / 2 - radius, height / 2 - radius, 0),
        (-width / 2 + radius, height / 2 - radius, 90),
        (-width / 2 + radius, -height / 2 + radius, 180),
        (width / 2 - radius, -height / 2 + radius, 270),
    ):
        for angle in np.linspace(start, start + 90, segments + 1):
            a = math.radians(angle)
            result.append((x + radius * math.cos(a), y + radius * math.sin(a)))
    return result


def circle(radius, count=48):
    return [
        (radius * math.cos(t), radius * math.sin(t))
        for t in np.linspace(0, 2 * math.pi, count, endpoint=False)
    ]


def clean_polygon(points):
    result = []
    for p in points:
        if not result or np.linalg.norm(np.asarray(p) - result[-1]) > 1e-9:
            result.append(tuple(p))
    if np.linalg.norm(np.asarray(result[0]) - result[-1]) < 1e-9:
        result.pop()
    while len(result) > 3:
        for i, p in enumerate(result):
            a = np.asarray(p) - result[i - 1]
            b = np.asarray(result[(i + 1) % len(result)]) - p
            if abs(a[0] * b[1] - a[1] * b[0]) < 1e-13 and np.dot(a, b) >= 0:
                result.pop(i)
                break
        else:
            break
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(result, result[1:] + result[:1]))
    return result if area > 0 else list(reversed(result))


def triangles(points):
    """Ear clipping also handles the shallow concave valve-shoulder profiles."""
    p = np.asarray(points, dtype=float)
    left, result = list(range(len(points))), []

    def cross(a, b):
        return float(a[0] * b[1] - a[1] * b[0])

    while len(left) > 3:
        for j, b in enumerate(left):
            a, c = left[j - 1], left[(j + 1) % len(left)]
            if cross(p[b] - p[a], p[c] - p[b]) <= 1e-13:
                continue
            others = [i for i in left if i not in (a, b, c)]
            if any(
                min(
                    cross(p[b] - p[a], p[i] - p[a]),
                    cross(p[c] - p[b], p[i] - p[b]),
                    cross(p[a] - p[c], p[i] - p[c]),
                )
                >= -1e-13
                for i in others
            ):
                continue
            result.append((a, b, c))
            left.pop(j)
            break
        else:
            raise ValueError("Cannot triangulate asset outline")
    return result + [tuple(left)]


def inward(points, amount):
    p = np.asarray(points, dtype=float)
    output = []
    for i, point in enumerate(p):
        a = point - p[i - 1]
        b = p[(i + 1) % len(p)] - point
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        na, nb = np.array([-a[1], a[0]]), np.array([-b[1], b[0]])
        output.append(point + amount * (na + nb) / max(0.1, 1 + np.dot(na, nb)))
    return output


def prism(
    stage, path, polygon, center, depth, u=(1, 0, 0), v=(0, 1, 0), *, collide=True, bevel=0.00045
):
    """A solid outlined prism with a small real bevel and matching convex pieces."""
    polygon = clean_polygon(polygon)
    u, v, center = np.asarray(u), np.asarray(v), np.asarray(center)
    normal = np.cross(u, v)
    bevel = min(bevel, depth / 4)
    layers = (
        [
            (-depth / 2, inward(polygon, bevel)),
            (-depth / 2 + bevel, polygon),
            (depth / 2 - bevel, polygon),
            (depth / 2, inward(polygon, bevel)),
        ]
        if bevel
        else [(-depth / 2, polygon), (depth / 2, polygon)]
    )
    points = [center + a * u + b * v + z * normal for z, ring in layers for a, b in ring]
    count = len(polygon)
    faces = [tuple(reversed(t)) for t in triangles(layers[0][1])]
    faces += [tuple(i + (len(layers) - 1) * count for i in t) for t in triangles(layers[-1][1])]
    for layer in range(len(layers) - 1):
        for i in range(count):
            j = (i + 1) % count
            faces.append(
                (
                    layer * count + i,
                    layer * count + j,
                    (layer + 1) * count + j,
                    (layer + 1) * count + i,
                )
            )
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*center))
    mesh = UsdGeom.Mesh.Define(stage, path + "/geometry")
    mesh.CreatePointsAttr([Gf.Vec3f(*(p - center)) for p in points])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(False)
    # Convex meshes are used for all frames. Concave handle appearance is
    # separate from its preserved core and decomposed exterior collision.
    if collide:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        mesh.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        mesh.GetPrim().CreateAttribute(
            "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
        ).Set(0.0004)
        mesh.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(
            0.0
        )
        mat = UsdShade.Material.Define(stage, path + "/Physics")
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(1.1)
        api.CreateDynamicFrictionAttr(0.9)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat, materialPurpose="physics")
    arr = np.asarray(points)
    low, high = arr.min(axis=0), arr.max(axis=0)
    record = {
        "name": path.rsplit("/", 1)[-1],
        "shape": "box",
        "position": ((low + high) / 2).tolist(),
        "half_size": ((high - low) / 2).tolist(),
        "collision": collide,
        "visible": False,
        "color": [0.5, 0.55, 0.58],
        "contact_offset_m": 0.0004,
        "physics_material": {"static_friction": 1.1, "dynamic_friction": 0.9},
    }
    return prim, record


def neutral(
    stage, paths, color=(0.56, 0.59, 0.61), metallic=0.9, material_path="/Model/FixtureMetal"
):
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.36)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for path in paths:
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(material)


def source_parameters(name, version):
    return yaml.safe_load((BASE / name / version / "parameters.yaml").read_text())["parameters"]


def meter_design(design):
    folder = METER / "designs" / design / "v1"
    stage = stage_with_reference(folder / "asset.usd", BASE / "flowmeter/v2/asset.usd")
    p = source_parameters("flowmeter", "v2")
    removed = {"base", "pedestal", "end_block_0_062", "end_block_0_281"}
    for name in removed:
        deactivate(stage, "/Model/" + name)
        deactivate(stage, "/Model/visual/flowmeter_" + name)
    p["parts"] = [q for q in p["parts"] if q["name"] not in removed]
    targets, records = [], []

    def frame(name, polygon, center, depth, u=TANGENT, v=UP):
        _, item = prism(stage, "/Model/" + name, polygon, center, depth, u, v)
        records.append(item)
        targets.append("/Model/" + name + "/geometry")

    roundness = 0.008 if design in ("rounded_bezel", "guarded_pedestal") else 0.002
    for z in (0.062, 0.281):
        frame(
            "frame_cap_" + str(round(z * 1000)),
            rounded_rectangle(0.076, 0.018, roundness),
            (0, 0, z),
            0.031,
        )
    if design == "rounded_bezel":
        foot = [(x, y * 0.78) for x, y in circle(0.042)]
    elif design == "guarded_pedestal":
        foot = circle(0.041)
    else:
        foot = rounded_rectangle(0.080, 0.075, 0.006 if design == "panel_flange" else 0.002)
    frame("frame_foot", foot, (0, 0, 0.009), 0.008, (1, 0, 0), (0, 1, 0))
    if design in ("rounded_bezel", "guarded_pedestal"):
        frame("frame_pedestal", circle(0.014), (0, 0, 0.033), 0.040, (1, 0, 0), (0, 1, 0))
    else:
        frame(
            "frame_pedestal",
            rounded_rectangle(0.032, 0.025, 0.002),
            (0, 0, 0.033),
            0.040,
            (1, 0, 0),
            (0, 1, 0),
        )
    if design == "twin_rail":
        for side in (-1, 1):
            frame(
                "frame_rail_" + ("left" if side < 0 else "right"),
                rounded_rectangle(0.005, 0.220, 0.002),
                TANGENT * side * 0.038 + UP * 0.172 - FRONT * 0.008,
                0.012,
            )
    elif design == "panel_flange":
        for side in (-1, 1):
            frame(
                "frame_flange_" + str(side).replace("-", "minus"),
                rounded_rectangle(0.008, 0.271, 0.003),
                TANGENT * side * 0.038 + UP * 0.194 - FRONT * 0.016,
                0.005,
            )
            for z in (0.078, 0.310):
                frame(
                    "frame_ear_" + str(side).replace("-", "minus") + "_" + str(round(z * 1000)),
                    rounded_rectangle(0.014, 0.021, 0.003),
                    TANGENT * side * 0.035 + UP * z - FRONT * 0.020,
                    0.007,
                )
    else:
        width = 0.006 if design == "guarded_pedestal" else 0.007
        for side in (-1, 1):
            frame(
                "frame_side_" + ("left" if side < 0 else "right"),
                rounded_rectangle(width, 0.228, width / 2 - 0.0005),
                TANGENT * side * 0.037 + UP * 0.172 - FRONT * 0.016,
                0.010,
            )
    tube = {
        "name": "meter_tube_shell",
        "shape": "cylinder",
        "position": [0, 0, 0.173],
        "half_size": [0.008, 0.008, 0.1025],
        "collision": True,
        "visible": False,
        "color": [0.5, 0.55, 0.58],
        "contact_offset_m": 0.0004,
        "physics_material": {"static_friction": 1.1, "dynamic_friction": 0.9},
    }
    author_parts(stage, "/Model", [tube])
    p["parts"] += [*records, tube]
    # A neutral initial coat keeps the design USD independently viewable.
    neutral(stage, targets, (0.91, 0.93, 0.92), 0)
    stage.GetRootLayer().Save()
    return folder, p, targets


WIDTHS = {
    "straight_lever": [(0.022, 0.008), (0.052, 0.008)],
    "rounded_lever": [
        (0.022, 0.008),
        (0.025, 0.0105),
        (0.030, 0.012),
        (0.039, 0.012),
        (0.046, 0.0105),
        (0.052, 0.008),
    ],
    "tapered_lever": [(0.022, 0.008), (0.030, 0.0095), (0.042, 0.0115), (0.052, 0.008)],
    "waisted_lever": [
        (0.022, 0.008),
        (0.027, 0.013),
        (0.033, 0.013),
        (0.039, 0.009),
        (0.045, 0.0105),
        (0.052, 0.008),
    ],
    "stepped_lever": [
        (0.022, 0.008),
        (0.025, 0.0135),
        (0.034, 0.0135),
        (0.037, 0.0105),
        (0.045, 0.0105),
        (0.050, 0.008),
    ],
}


def valve_design(design):
    folder = VALVE / "designs" / design / "v1"
    stage = stage_with_reference(folder / "asset.usd", BASE / "quarter_turn_valve/v1/asset.usd")
    p = source_parameters("quarter_turn_valve", "v1")
    # Original hidden core collisions (especially the finger-contact band) stay
    # byte-for-byte unchanged. Only the old rendered coating is replaced.
    deactivate(stage, "/Model/moving/visual/valve_moving_red_grip")
    widths = WIDTHS[design]
    upper = widths + [(0.088, 0.008)]
    polygon = [(x, -w) for x, w in upper] + list(reversed(upper))
    prism(stage, "/Model/moving/coated_grip", polygon, (0, 0, 0.006), 0.007, collide=False)
    targets = ["/Model/moving/coated_grip/geometry"]
    # Add collision only for the new shoulders OUTSIDE the old core. Avoid
    # duplicate contact surfaces at the grasp station and all protected faces.
    if design != "straight_lever":
        upper_wing = [(widths[0][0], 0.008), (widths[-1][0], 0.008)] + list(reversed(widths))
        for side in (-1, 1):
            poly = clean_polygon([(x, side * y) for x, y in upper_wing])
            for i, tri in enumerate(triangles(poly)):
                path = "/Model/moving/shoulder_" + str(side).replace("-", "minus") + "_" + str(i)
                _, item = prism(stage, path, [poly[j] for j in tri], (0, 0, 0.006), 0.007, bevel=0)
                UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
                p["moving_parts"].append(item)
    for name in ("base", "mount"):
        deactivate(stage, "/Model/fixed/" + name)
        deactivate(stage, "/Model/fixed/visual/valve_fixed_" + name)
    p["fixed_parts"] = [q for q in p["fixed_parts"] if q["name"] not in ("base", "mount")]
    metal_paths = []

    def fixture(name, polygon, center, depth, u=(1, 0, 0), v=(0, 1, 0)):
        _, item = prism(stage, "/Model/fixed/" + name, polygon, center, depth, u, v)
        p["fixed_parts"].append(item)
        metal_paths.append("/Model/fixed/" + name + "/geometry")

    if design == "rounded_lever":
        fixture("fixture_round_foot", circle(0.055), (0, 0, -0.0905), 0.009)
        fixture("fixture_collar", circle(0.015), (0, 0, -0.070), 0.030)
    elif design == "tapered_lever":
        for side in (-1, 1):
            fixture(
                "fixture_skid_" + str(side).replace("-", "minus"),
                rounded_rectangle(0.106, 0.028, 0.004),
                (0, side * 0.029, -0.0905),
                0.009,
            )
        fixture("fixture_bridge", rounded_rectangle(0.070, 0.066, 0.003), (0, 0, -0.082), 0.008)
        fixture("fixture_mount", rounded_rectangle(0.024, 0.028, 0.002), (0, 0, -0.067), 0.026)
    elif design == "waisted_lever":
        fixture("fixture_foot", rounded_rectangle(0.106, 0.088, 0.007), (0, 0, -0.0905), 0.009)
        fixture("fixture_u_bridge", rounded_rectangle(0.046, 0.032, 0.002), (0, 0, -0.0845), 0.005)
        for side in (-1, 1):
            fixture(
                "fixture_u_arm_" + str(side).replace("-", "minus"),
                rounded_rectangle(0.008, 0.028, 0.001),
                (side * 0.018, 0, -0.073),
                0.025,
            )
    elif design == "stepped_lever":
        fixture("fixture_foot", rounded_rectangle(0.106, 0.086, 0.010), (0, 0, -0.0905), 0.009)
        for sx in (-1, 1):
            for sy in (-1, 1):
                fixture(
                    "fixture_post_" + ("l" if sx < 0 else "r") + ("f" if sy < 0 else "b"),
                    circle(0.005),
                    (sx * 0.024, sy * 0.018, -0.077),
                    0.018,
                )
        fixture("fixture_saddle", rounded_rectangle(0.062, 0.045, 0.003), (0, 0, -0.065), 0.008)
    else:
        fixture("fixture_foot", rounded_rectangle(0.110, 0.090, 0.003), (0, 0, -0.0905), 0.009)
        fixture("fixture_mount", rounded_rectangle(0.024, 0.028, 0.002), (0, 0, -0.070), 0.030)
    neutral(stage, metal_paths)
    neutral(stage, targets, (0.68, 0.055, 0.035), 0, "/Model/DefaultCoating")
    stage.GetRootLayer().Save()
    return folder, p, targets


@lru_cache(maxsize=10)
def design_dimensions(family, design):
    directory = VALVE if family == "laboratory_gas_valve" else METER
    stage = Usd.Stage.Open(str(directory / "designs" / design / "v1/asset.usd"))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = cache.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedBox()
    low, high = np.array(bounds.GetMin()), np.array(bounds.GetMax())
    return {
        "bounds_local_m": {"min": low.tolist(), "max": high.tolist()},
        "dimensions_m": (high - low).tolist(),
        "reference_pose": "Valve open at angle0; meter fixed at its authored origin",
    }


def metadata(family, design, targets):
    valve = family == "laboratory_gas_valve"
    return {
        "geometry": {
            "units": "m",
            "size_options": "one calibrated size",
            "design": design,
            **design_dimensions(family, design),
        },
        "visual": {
            "appearance_targets": targets,
            "fixed_parts": "Reading faces, scale, float, glass and uncoated hardware are not recolored.",
        },
        "physics": {
            "approximation": "Existing contact-driven rigid hardware; new frame meshes use convex colliders. Original valve grip core is unchanged; new shoulders have decomposed collision outside it."
            if valve
            else "Fixed solid instrument exterior. The glass measuring tube has an8mm-radius outer collision; float is visual only."
        },
        "passive": {
            "annotations": {
                "handle_frame" if valve else "float_zero": {
                    "owner_link": "/Model/moving" if valve else "/Model",
                    "position_m": [0.068, 0, 0.006] if valve else [0, 0, 0.080],
                    "quaternion_wxyz": [1, 0, 0, 0],
                    "meaning": "Handle frame: X along lever, Y across grip, Z along hinge. Not a fixed robot wrist pose."
                    if valve
                    else "Float center at zero flow; all designs retain this local scale.",
                    "approach_axis_local": [0, 0, 1] if valve else None,
                    "finger_closing_axis_local": [0, 1, 0] if valve else None,
                    "consumer": "HingeDefinition.handle_offset_m and turn_handle compute the gripper pose."
                    if valve
                    else "limewater_process_trial.Task.update applies the float translation.",
                }
            },
            "interfaces": {
                "handle_offset_m": [0.068, 0, 0.006],
                "axis": [0, 0, 1],
                "angle_limits_rad": [-math.pi / 2, 0],
                "protected_grip_band_x_m": [0.056, 0.080],
            }
            if valve
            else {
                "float_part": "float",
                "zero_height_m": 0.080,
                "full_scale_height_m": 0.250,
                "scale_ml_min": [0, 100],
            },
        },
        "reuse": {
            "source": "assets/models/laboratory/limewater_hardware/variants/"
            + ("quarter_turn_valve/v1" if valve else "flowmeter/v2"),
            "generator": "scripts/build_assets/limewater_meter_valve_series.py",
        },
    }


def build(output):
    records, defaults, designs = [], {}, {}
    for family, directory, category, ids, generator, kind, default_color in (
        ("gas_rotameter", METER, "tools", METER_DESIGNS, meter_design, "compound", "white"),
        ("laboratory_gas_valve", VALVE, "mechanisms", VALVE_DESIGNS, valve_design, "hinge", "red"),
    ):
        designs[family] = []
        for design in ids:
            source, parameters, targets = generator(design)
            (source / "interfaces.json").write_text(
                json.dumps(metadata(family, design, targets), indent=2) + "\n"
            )
            for texture in FINISHES:
                for color in COLOR_KEYS:
                    attributes = {"design": design, "texture": texture, "color": color}
                    folder = directory / "variants" / "_".join(attributes.values()) / "v1"
                    stage = stage_with_reference(folder / "asset.usd", source / "asset.usd")
                    apply_surface(stage, targets, texture, color)
                    stage.GetRootLayer().Save()
                    record = write_variant(
                        folder,
                        parameters,
                        metadata(family, design, targets),
                        family=family,
                        category=category,
                        attributes=attributes,
                        kind=kind,
                        sources=SOURCES,
                        functions=(
                            "passive quarter-turn gas isolation",
                            "physical grasp, open and close",
                        )
                        if kind == "hinge"
                        else ("fixed support", "read0–100mL/min float position"),
                    )
                    record["family"] = family
                    record["parameters"] = str(folder / "parameters.yaml")
                    records.append(record)
                    if texture == "smooth_enamel" and color == default_color:
                        designs[family].append(record)
                        if design == ids[0]:
                            defaults[family] = record
    audit = cpu_audit(records)
    payload = {
        "records": records,
        "default": defaults,
        "designs": designs,
        "five_design_configs": [
            {
                "index": i + 1,
                "flowmeter": designs["gas_rotameter"][i]["parameters"],
                "valve": designs["laboratory_gas_valve"][i]["parameters"],
            }
            for i in range(5)
        ],
        "cpu_audit": audit,
        "scope": "250 selectable authored variants. CPU checks only; native robot runs and human acceptance remain root's integration steps.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def cpu_audit(records):
    physics_by_design, appearance_hashes, geometry_by_family = {}, set(), {}
    resolver = AssetResolver()
    original = source_parameters("quarter_turn_valve", "v1")
    core = {
        k: original[k]
        for k in (
            "axis",
            "angle_limits_rad",
            "mass_kg",
            "inertia_diagonal_kg_m2",
            "center_of_mass_m",
            "joint_stiffness",
            "joint_damping",
            "effort_limit_nm",
            "handle_offset_m",
        )
    }
    for record in records:
        folder = Path(record["path"])
        p = yaml.safe_load((folder / "parameters.yaml").read_text())["parameters"]
        kind = "hinge" if record["family"] == "laboratory_gas_valve" else "compound"
        resolver.validate(
            (
                EntitySpec(
                    "asset_probe",
                    "mechanism" if kind == "hinge" else "static",
                    "template/" + kind,
                    (0, 0, 0),
                    parameters={**p, "usd_path": str(folder / "asset.usd")},
                ),
            ),
            files=True,
        )
        key = (record["family"], record["attributes"]["design"])
        physical = json.dumps({k: v for k, v in p.items() if k != "usd_path"}, sort_keys=True)
        assert physics_by_design.setdefault(key, physical) == physical
        stage = Usd.Stage.Open(str(folder / "asset.usd"))
        assert stage and not stage.GetCompositionErrors()
        shader = UsdShade.Shader(stage.GetPrimAtPath("/Model/Appearance/Shader"))
        assert shader.GetPrim()
        fingerprint = [
            record["family"],
            record["attributes"]["design"],
            str(shader.GetInput("diffuseColor").Get()),
        ]
        fingerprint += [
            str(
                stage.GetPrimAtPath("/Model/Appearance/" + channel)
                .GetAttribute("inputs:file")
                .Get()
            )
            for channel in ("diffuseColor", "roughness")
        ]
        appearance_hashes.add(json.dumps(fingerprint))
        if record["family"] == "gas_rotameter":
            assert stage.GetPrimAtPath("/Model/float")
            for path in (
                "/Model/visual/flowmeter_scale_back",
                "/Model/visual/flowmeter_header",
                "/Model/visual/flowmeter_meter_tube",
            ):
                prim = stage.GetPrimAtPath(path)
                for child in Usd.PrimRange(prim):
                    if child.IsA(UsdGeom.Gprim):
                        mat = UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial()[0]
                        assert mat and str(mat.GetPath()) != "/Model/Appearance"
            tube = next(q for q in p["parts"] if q["name"] == "meter_tube_shell")
            assert tube["half_size"] == [0.008, 0.008, 0.1025]
            assert tube["position"] == [0, 0, 0.173]
            unchanged = next(q for q in p["parts"] if q["name"] == "float")
            assert unchanged["position"] == [0, 0, 0.08] and not unchanged["collision"]
        else:
            assert {k: p[k] for k in core} == core
            for name in ("red_grip", "steel_lever", "stem_nut"):
                assert next(q for q in p["moving_parts"] if q["name"] == name) == next(
                    q for q in original["moving_parts"] if q["name"] == name
                )
            for child in Usd.PrimRange(
                stage.GetPrimAtPath("/Model/fixed/visual/valve_fixed_gas_body")
            ):
                if child.IsA(UsdGeom.Gprim):
                    assert (
                        str(UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial()[0].GetPath())
                        != "/Model/Appearance"
                    )
        design_file = (
            (METER if record["family"] == "gas_rotameter" else VALVE)
            / "designs"
            / record["attributes"]["design"]
            / "v1/asset.usd"
        )
        geometry_by_family.setdefault(record["family"], {})[record["attributes"]["design"]] = (
            hashlib.sha256(design_file.read_bytes()).hexdigest()
        )
        manifest = json.loads((folder / "asset.json").read_text())
        assert manifest["acceptance"] == {
            "collision_overlay": "not_checked",
            "functions": "not_checked",
            "robot_video": "not_checked",
        }
    assert len(records) == 250 and len(appearance_hashes) == 250
    assert all(len(set(values.values())) == 5 for values in geometry_by_family.values())
    return {
        "variants": 250,
        "unique_appearance_combinations": len(appearance_hashes),
        "geometry_designs_per_family": {k: len(v) for k, v in geometry_by_family.items()},
        "all_composed_stages_valid": True,
        "measurement_faces_untinted": True,
        "valve_core_contact_and_physics_unchanged": True,
        "tube_collision_added": True,
        "native_asset_resolver_files_validation": 250,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.output)
    print(json.dumps(result["cpu_audit"], indent=2))
