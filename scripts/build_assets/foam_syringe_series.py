"""Selectable calibrated manual syringes and grounded laboratory support stands.

Reuses the reviewed v5 slider, barrel, seals and clamp assembly. Only fixed finger
wings, support plates/feet and their declared appearance selections are new.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from scripts.build_assets.geometry import finish_surface as finish
from scripts.build_assets.geometry import parts
from scripts.build_assets.mixing_assets import part
from scripts.build_assets.package import refresh_dependencies

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/foam-assets"
SYRINGE = ROOT / "assets/models/mechanisms/manual_syringe"
STAND = ROOT / "assets/models/furniture/manual_syringe_stand"
SOURCE_VARIANT = "variants/vertical_laboratory_white/v5"
SYRINGE_DESIGNS = ("flat_wings", "oval_wings", "broad_wings", "swept_wings", "crescent_wings")
STAND_DESIGNS = ("rectangular_plate", "round_plate", "triangular_plate", "h_foot", "u_foot")
COLORS = {
    "white": [0.91, 0.93, 0.92],
    "graphite": [0.16, 0.19, 0.20],
    "blue": [0.04, 0.20, 0.38],
    "green": [0.17, 0.42, 0.30],
    "orange": [0.75, 0.31, 0.10],
}
# All are coatings on the same rigid steel base. Existing generated normal and
# roughness maps are reused; bare steel rods and rubber clamp liners stay fixed.
TEXTURES = {
    "smooth_enamel": "molded_polymer",
    "textured_acrylic": "pebbled_polymer",
    "powder_coat": "powder_coat",
    "satin_enamel": "satin_enamel",
    "directional_coat": "brushed_metal",
}
TABLE_Z = 0.8000000004
SOURCES = [
    {
        "url": "https://www.hamiltoncompany.com/syringes/82570",
        "use": "25 mL 1025: nominal 23.0 mm bore, 27.1 mm OD, glass/PTFE fluid path; calibration stays at the reviewed v5 values.",
    },
    {
        "url": "https://www.bd.com/en-za/products-and-solutions/products/product-families/bd-emerald-3-piece-syringe",
        "use": "Finger-flange size/shape and textured thumb press are ergonomic syringe features; these are engineered wing variants, not five branded product replicas.",
    },
    {
        "url": "https://www.fishersci.co.uk/webfiles/uk/web-docs/2013_EN_LAB_1421.PDF",
        "use": "Painted steel rectangular and tripod/triangular laboratory support bases, rubber feet, metal rods.",
    },
    {
        "url": "https://www.ika.com/en/Products-LabEq/R-2722-H-Stand-1412000/",
        "use": "H-shaped laboratory stand base; U-foot is an open-front derivative with the same rear load path.",
    },
]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def signed_area(poly):
    poly = np.asarray(poly, float)
    return float(
        np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]) / 2
    )


def triangles(poly):
    """Ear-clip a simple polygon, preserving concave H/U cavities."""
    p = np.asarray(poly, float)
    ids = list(range(len(p)))
    if signed_area(p) < 0:
        ids.reverse()
    result = []

    def cross(a, b, c):
        ab, ac = b - a, c - a
        return ab[0] * ac[1] - ab[1] * ac[0]

    while len(ids) > 3:
        clipped = False
        for k, current in enumerate(ids):
            before, after = ids[k - 1], ids[(k + 1) % len(ids)]
            a, b, c = p[before], p[current], p[after]
            if cross(a, b, c) < 1e-12:
                continue
            inside = False
            for j in ids:
                if j in (before, current, after):
                    continue
                q = p[j]
                if min(cross(a, b, q), cross(b, c, q), cross(c, a, q)) >= -1e-12:
                    inside = True
                    break
            if not inside:
                result.append([before, current, after])
                ids.pop(k)
                clipped = True
                break
        if not clipped:
            raise ValueError("Cannot triangulate footprint")
    result.append(ids)
    return np.asarray(result, int)


def extrude(stage, path, polygon, half_height):
    poly = np.asarray(polygon, float)
    if signed_area(poly) < 0:
        poly = poly[::-1]
    n = len(poly)
    top = triangles(poly)
    v = np.concatenate(
        [np.c_[poly, np.full(n, -half_height)], np.c_[poly, np.full(n, half_height)]]
    )
    faces = [list(reversed(t)) for t in top] + [(t + n).tolist() for t in top]
    for i in range(n):
        j = (i + 1) % n
        faces += [[i, j, n + j], [i, n + j, n + i]]
    faces = np.asarray(faces, int)
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(v.astype(np.float32).tolist())
    m.CreateFaceVertexCountsAttr([3] * len(faces))
    m.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    normal = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    m.CreateNormalsAttr(np.repeat(normal, 3, axis=0).astype(np.float32).tolist())
    m.SetNormalsInterpolation("faceVarying")
    uv = []
    for face, norm in zip(faces, normal):
        omit = int(np.argmax(np.abs(norm)))
        axes = [i for i in range(3) if i != omit]
        uv.extend((v[face][:, axes] / 0.04).tolist())
    UsdGeom.PrimvarsAPI(m).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set(uv)
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("none")
    m.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
    m.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(
        0.00005
    )
    m.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0)
    parent = str(m.GetPath().GetParentPath())
    material = UsdShade.Material(stage.GetPrimAtPath(parent + "/Material"))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material, materialPurpose="physics")
    return m


def rounded_rectangle(hx, hy, r):
    p = []
    for cx, cy, start in [
        (hx - r, hy - r, 0),
        (-hx + r, hy - r, 90),
        (-hx + r, -hy + r, 180),
        (hx - r, -hy + r, 270),
    ]:
        for a in np.linspace(start, start + 90, 9):
            a = math.radians(float(a))
            p.append([cx + r * math.cos(a), cy + r * math.sin(a)])
    return np.asarray(p)


def wing_polygon(design):
    # Local X points away from the barrel for both mirrored finger wings.
    if design == "flat_wings":
        return rounded_rectangle(0.0065, 0.008, 0.002)
    if design == "oval_wings":
        a = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        return np.c_[0.007 * np.cos(a), 0.011 * np.sin(a)]
    if design == "broad_wings":
        return rounded_rectangle(0.0085, 0.012, 0.004)
    if design == "swept_wings":
        # Wider outside edge with softly rounded corners, shaped for a finger pad.
        p = np.array(
            [
                [-0.0075, -0.007],
                [-0.0025, -0.011],
                [0.0075, -0.013],
                [0.010, -0.006],
                [0.010, 0.006],
                [0.0075, 0.013],
                [-0.0025, 0.011],
                [-0.0075, 0.007],
            ]
        )
        for _ in range(2):
            p = np.stack(
                [
                    0.85 * p + 0.15 * np.roll(p, -1, axis=0),
                    0.15 * p + 0.85 * np.roll(p, -1, axis=0),
                ],
                axis=1,
            ).reshape(-1, 2)
        return p
    if design == "crescent_wings":
        # Curved finger flange, kept entirely outside the calibrated central bore.
        theta = np.linspace(-0.80, 0.80, 25)
        outside = np.c_[0.024 * np.cos(theta) - 0.017, 0.024 * np.sin(theta)]
        inside = np.c_[0.013 * np.cos(theta[::-1]) - 0.017, 0.013 * np.sin(theta[::-1])]
        return np.r_[outside, inside]
    raise ValueError(design)


def footprint(design):
    if design == "rectangular_plate":
        return rounded_rectangle(0.075, 0.075, 0.008), [
            [-0.060, -0.060],
            [0.060, -0.060],
            [-0.060, 0.060],
            [0.060, 0.060],
        ]
    if design == "round_plate":
        a = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        p = np.c_[0.085 * np.cos(a), 0.085 * np.sin(a)]
        a = np.deg2rad([90, 210, 330])
        return p, np.c_[0.068 * np.cos(a), 0.068 * np.sin(a)].tolist()
    if design == "triangular_plate":
        p = np.array([[-0.085, -0.070], [0.085, -0.070], [0, 0.100]])
        nxt = np.roll(p, -1, axis=0)
        p = np.stack([0.94 * p + 0.06 * nxt, 0.06 * p + 0.94 * nxt], axis=1).reshape(-1, 2)
        return p, [[-0.065, -0.054], [0.065, -0.054], [0, 0.078]]
    if design == "h_foot":
        return np.array(
            [
                [-0.08, -0.08],
                [-0.05, -0.08],
                [-0.05, -0.044],
                [0.05, -0.044],
                [0.05, -0.08],
                [0.08, -0.08],
                [0.08, 0.08],
                [0.05, 0.08],
                [0.05, -0.016],
                [-0.05, -0.016],
                [-0.05, 0.08],
                [-0.08, 0.08],
            ]
        ), [[-0.065, -0.062], [0.065, -0.062], [-0.065, 0.062], [0.065, 0.062]]
    if design == "u_foot":
        return np.array(
            [
                [-0.08, -0.08],
                [0.08, -0.08],
                [0.08, 0.08],
                [0.05, 0.08],
                [0.05, -0.016],
                [-0.05, -0.016],
                [-0.05, 0.08],
                [-0.08, 0.08],
            ]
        ), [[-0.065, -0.062], [0.065, -0.062], [-0.065, 0.062], [0.065, 0.062]]
    raise ValueError(design)


def coating(stage, folder, texture, color):
    material = UsdShade.Material.Define(stage, "/Model/BaseCoating")
    shader = UsdShade.Shader.Define(stage, "/Model/BaseCoating/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*COLORS[color]))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    reader = UsdShade.Shader.Define(stage, "/Model/BaseCoating/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    for channel, kind, output in [
        ("normal", Sdf.ValueTypeNames.Normal3f, "rgb"),
        ("roughness", Sdf.ValueTypeNames.Float, "r"),
    ]:
        tex = UsdShade.Shader.Define(stage, "/Model/BaseCoating/" + channel)
        tex.CreateIdAttr("UsdUVTexture")
        source = (
            ROOT
            / "assets/models/containers/receptacle/surfaces"
            / f"{TEXTURES[texture]}_{channel}.png"
        )
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(os.path.relpath(source, folder))
        )
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        if channel == "normal":
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        tex.CreateOutput(
            output, Sdf.ValueTypeNames.Float3 if output == "rgb" else Sdf.ValueTypeNames.Float
        )
        shader.CreateInput(channel, kind).ConnectToSource(tex.ConnectableAPI(), output)
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/Model/base/geometry")).Bind(material)


def package(folder, family, p, attributes, original, functions):
    p = copy.deepcopy(p)
    p["usd_path"] = "asset.usd"
    role = "mechanism" if family == "manual_syringe" else "static"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(
            {
                "asset_id": "template/slider" if role == "mechanism" else "template/compound",
                "parameters": p,
            },
            sort_keys=False,
        )
    )
    meta = copy.deepcopy(original)
    meta["visual"]["attributes"] = attributes
    meta["sources"] = SOURCES[:2] if role == "mechanism" else SOURCES[2:]
    meta["passive"]["functions"] = functions
    meta["geometry"].update(
        nominal_capacity_ml=25 if role == "mechanism" else None,
        design_description="Engineered ergonomic fixed finger flange"
        if role == "mechanism"
        else "Steel support plate with grounded rubber feet",
    )
    dump(folder / "metadata.json", meta)
    variant = "_".join(attributes.values())
    source = {
        "references": meta["sources"],
        "reuse": "Reviewed v5 manual syringe/stand, current worktree source assets; original moving geometry retained.",
        "source_bundle": str(
            ((SYRINGE if role == "mechanism" else STAND) / SOURCE_VARIANT).relative_to(
                ROOT / "assets"
            )
        ),
        "scope": "Engineering variations following the referenced construction; not branded product replicas.",
    }
    dump(folder / "source.json", source)
    manifest = {
        "asset_id": family + "_" + variant,
        "family": family,
        "version": 1,
        "variant": variant,
        "category": "mechanisms" if role == "mechanism" else "furniture",
        "units": "m_kg_s",
        "usd": "asset.usd",
        "parameters": "parameters.yaml",
        "metadata": "metadata.json",
        "source": "source.json",
        "files": ["asset.usd", "parameters.yaml", "metadata.json", "source.json"],
        "license": "Apache-2.0",
        "author_script": "scripts/build_assets/foam_syringe_series.py",
        "acceptance": {
            "collision_overlay": "not_checked",
            "functions": "not_checked",
            "robot_video": "not_checked",
        },
    }
    dump(folder / "asset.json", manifest)
    refresh_dependencies(folder / "asset.json")
    return {
        "path": str(folder),
        "attributes": attributes,
        "asset_id": manifest["asset_id"],
        "version": 1,
    }


def stage_signature(stage, root, ignore_appearance=False):
    result = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        path = str(prim.GetPath())
        if any(x in path for x in ["/Material", "/Surface", "/Finish", "/BaseCoating"]):
            continue
        data = {}
        for prop in prim.GetProperties():
            name = prop.GetName()
            if ignore_appearance and (
                name.startswith("material:binding") or name.startswith("primvars:display")
            ):
                continue
            data[name] = (
                str(prop.Get()) if isinstance(prop, Usd.Attribute) else str(prop.GetTargets())
            )
        result[path] = data
    return result


def build_syringe(design, color):
    old = SYRINGE / SOURCE_VARIANT
    folder = SYRINGE / "variants" / f"{design}_clear_glass_{color}" / "v1"
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(old, folder)
    p = yaml.safe_load((old / "parameters.yaml").read_text())["parameters"]
    meta = json.loads((old / "metadata.json").read_text())
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    polygon = wing_polygon(design)
    # Set the inboard edge no nearer than 13 mm from the axis, leaving the bore open.
    offset = 0.013 - float(polygon[:, 0].min())
    for item in p["fixed_parts"]:
        if item["name"] not in ("finger_wing_left", "finger_wing_right"):
            continue
        sign = -1 if item["name"].endswith("left") else 1
        a = math.radians(20)
        item["position"][:2] = [sign * offset * math.cos(a), sign * offset * math.sin(a)]
        item["orientation_wxyz"] = [math.cos(a / 2), 0, 0, math.sin(a / 2)]
        shape = polygon.copy()
        shape[:, 0] *= sign
        half = np.max(np.abs(shape), axis=0)
        item["half_size"] = [float(half[0]), float(half[1]), 0.002]
        item["color"] = COLORS[color]
        path = "/Model/fixed/" + item["name"]
        stage.RemovePrim(path)
        parts(stage, "/Model/fixed", [item])
        stage.RemovePrim(path + "/geometry")
        extrude(stage, path + "/geometry", shape, 0.002)
        finish(stage, path, COLORS[color], 0.32)
    # Fixed flange colour follows the same ergonomic polymer grip. Glass, scale,
    # seal and all moving collision/drive/mass attributes remain unchanged.
    for item in p["fixed_parts"]:
        if item["name"] == "flange":
            item["color"] = COLORS[color]
    finish(stage, "/Model/fixed/flange", COLORS[color], 0.32)
    cap = next(i for i in p["moving_parts"] if i["name"] == "cap")
    cap["color"] = COLORS[color]
    finish(stage, "/Model/moving/cap", COLORS[color], 0.32)
    original = Usd.Stage.Open(str(old / "asset.usd"))
    if stage_signature(original, "/Model/moving", True) != stage_signature(
        stage, "/Model/moving", True
    ):
        raise ValueError("Moving physical geometry changed")
    for key in [
        "axis",
        "travel_m",
        "mass_kg",
        "handle_offset_m",
        "joint_stiffness",
        "joint_damping",
        "effort_limit_n",
        "initial_position_m",
    ]:
        if p[key] != yaml.safe_load((old / "parameters.yaml").read_text())["parameters"][key]:
            raise ValueError(key)
    stage.GetRootLayer().Save()
    return package(
        folder,
        "manual_syringe",
        p,
        {"design": design, "texture": "clear_glass", "color": color},
        meta,
        [
            "calibrated25mL cavity",
            "passive contact-driven plunger",
            "visible5to25mL graduations",
            "fixed ergonomic finger flanges",
        ],
    )


def build_stand(design, texture, color):
    old = STAND / SOURCE_VARIANT
    folder = STAND / "variants" / f"{design}_{texture}_{color}" / "v1"
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(old, folder)
    p = yaml.safe_load((old / "parameters.yaml").read_text())["parameters"]
    meta = json.loads((old / "metadata.json").read_text())
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    poly, feet = footprint(design)
    base = next(i for i in p["parts"] if i["name"] == "base")
    base["half_size"] = [
        float(np.max(np.abs(poly[:, 0]))),
        float(np.max(np.abs(poly[:, 1]))),
        0.007,
    ]
    base["color"] = COLORS[color]
    stage.RemovePrim("/Model/base")
    parts(stage, "/Model", [base])
    stage.RemovePrim("/Model/base/geometry")
    extrude(stage, "/Model/base/geometry", poly, 0.007)
    # The reviewed plate bottom is at .806 m. Rubber feet make the actual table
    # contact at .800 m without shifting any clamp/post/syringe reference frame.
    for i, (x, y) in enumerate(feet):
        foot = part(
            f"rubber_foot{i}",
            [0.006, 0.006, (0.806 - TABLE_Z) / 2],
            [-0.20 + x, -0.25 + y, (0.806 + TABLE_Z) / 2],
            color=[0.055, 0.06, 0.06],
            shape="cylinder",
            physics_material={"static_friction": 1, "dynamic_friction": 1},
            contact_offset_m=0.00005,
        )
        parts(stage, "/Model", [foot])
        p["parts"].append(foot)
        finish(stage, "/Model/" + foot["name"], foot["color"], 0.7)
    coating(stage, folder, texture, color)
    stage.GetRootLayer().Save()
    return package(
        folder,
        "manual_syringe_stand",
        p,
        {"design": design, "texture": texture, "color": color},
        meta,
        [
            "two-point25mL barrel clamp",
            "clear full manual plunger stroke",
            "grounded steel base and rubber feet",
        ],
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    families = {}
    for family, designs, textures, folder in [
        ("manual_syringe", SYRINGE_DESIGNS, ["clear_glass"], SYRINGE),
        ("manual_syringe_stand", STAND_DESIGNS, list(TEXTURES), STAND),
    ]:
        records = []
        representatives = []
        for design in designs:
            for texture, color in itertools.product(textures, COLORS):
                record = (
                    build_syringe(design, color)
                    if family == "manual_syringe"
                    else build_stand(design, texture, color)
                )
                records.append(record)
                if texture == textures[0] and color == "white":
                    representatives.append(record["path"])
                    print("REPRESENTATIVE_READY", family, design, record["path"], flush=True)
        families[family] = {
            "family": family,
            "root_relative_to_assets": str(folder.relative_to(ROOT / "assets")),
            "designs": list(designs),
            "textures": textures,
            "colors": list(COLORS),
            "bundles": records,
            "representatives": representatives,
        }
    result = {
        "families": families,
        "manual_syringe": {
            "cap_radius_m": 0.017,
            "cap_half_height_m": 0.003,
            "nominal_capacity_ml": 25,
            "bore_diameter_m": 0.02303,
            "nominal_stroke_m": 25e-6 / (math.pi * (0.02303 / 2) ** 2),
        },
        "source_references": SOURCES,
        "table_surface_z_m": TABLE_Z,
        "scope": "CPU-generated selectable series; native robot and functional verification remains with root.",
    }
    dump(OUTPUT / "syringe-stand-series.json", result)
    print(json.dumps({k: len(v["bundles"]) for k, v in families.items()}), flush=True)


if __name__ == "__main__":
    main()
