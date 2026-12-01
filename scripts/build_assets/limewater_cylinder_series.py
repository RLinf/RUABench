"""Build five engineered CO2 supply designs and 125 concrete appearances.

Invoke as a module in the CPU USD authoring environment. Existing laboratory
hardware v3 and its visual sources are referenced without modification.
"""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.assets import AssetResolver
from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import parts as author_parts
from scripts.build_assets.geometry import physx
from scripts.build_assets.limewater_asset_surfaces import (
    FINISHES,
    apply_surface,
    ensure_uv,
    write_variant,
)
from scripts.build_assets.limewater_cylinder_collision import PROFILE, profile_mesh

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "assets/models/laboratory/limewater_hardware/variants/cylinder/v3"
FAMILY = ROOT / "assets/models/objects/carbon_dioxide_supply"
FRONT = np.asarray((0.68, -0.733, 0.0))
FRONT /= np.linalg.norm(FRONT)
TANGENT = np.asarray((-FRONT[1], FRONT[0], 0))
COLORS = {
    "graphite": [0.10, 0.125, 0.14],
    "medium_gray": [0.30, 0.32, 0.34],
    "off_white": [0.72, 0.73, 0.71],
    "muted_navy": [0.12, 0.20, 0.29],
    "muted_green": [0.15, 0.27, 0.23],
}
STEEL, BRASS, RUBBER = [0.56, 0.59, 0.61], [0.56, 0.37, 0.13], [0.018, 0.023, 0.026]
REFERENCES = [
    "https://www.catalinacylinders.com/markets/beverage/",
    "https://www.catalinacylinders.com/wp-content/uploads/2023/09/01-CO2-Cylinder-Specifications_English.pdf",
    "https://rotarex.com/product/diaphragm-single-stage-high-pressure-regulator-with-cartridge-sc280-sc380",
    "https://www.linde-gas.com/products-and-services/specialty-equipment/baseline-cylinder-regulators",
]
PROFILES = {
    "laboratory_baseline": PROFILE,
    "metal_crown_ring_foot": PROFILE[:5]
    + [(0.042, 0.269), (0.037, 0.288), (0.027, 0.306), (0.014, 0.314), (0.013, 0.325), (0, 0.325)],
    "open_neck_collar": PROFILE[:5]
    + [(0.043, 0.258), (0.038, 0.272), (0.020, 0.291), (0.013, 0.300), (0.013, 0.325), (0, 0.325)],
    "carrying_guard": PROFILE[:5]
    + [(0.042, 0.263), (0.038, 0.278), (0.025, 0.301), (0.013, 0.312), (0.013, 0.325), (0, 0.325)],
    "round_diaphragm_regulator": PROFILE[:5]
    + [(0.040, 0.270), (0.030, 0.291), (0.016, 0.310), (0.013, 0.316), (0.013, 0.325), (0, 0.325)],
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def topology(points, faces):
    edges, directions = Counter(), Counter()
    volume = 0.0
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            edges[tuple(sorted((a, b)))] += 1
            directions[(a, b)] += 1
        a = np.asarray(points[face[0]])
        for i in range(1, len(face) - 1):
            volume += float(a @ np.cross(points[face[i]], points[face[i + 1]])) / 6
    result = {
        "vertices": len(points),
        "faces": len(faces),
        "edges": len(edges),
        "closed": all(v == 2 for v in edges.values()),
        "consistent_winding": all(directions[(a, b)] == directions[(b, a)] for a, b in edges),
        "euler_characteristic": len(points) - len(edges) + len(faces),
        "volume_m3": volume,
    }
    assert result["closed"] and result["consistent_winding"] and volume > 0
    return result


def axis_quaternion(axis):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    if axis[2] < -0.99999:
        return [0, 1, 0, 0]
    q = np.array([1 + axis[2], -axis[1], axis[0], 0])
    return (q / np.linalg.norm(q)).tolist()


def material(stage, path, color, metallic=0.9, roughness=0.28):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    for name, kind, value in (
        ("diffuseColor", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*color)),
        ("metallic", Sdf.ValueTypeNames.Float, metallic),
        ("roughness", Sdf.ValueTypeNames.Float, roughness),
    ):
        shader.CreateInput(name, kind).Set(value)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def add_mesh(stage, path, points, faces, *, color=STEEL, collision=False, visible=True):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateOrientationAttr("rightHanded")
    normals = np.zeros((len(points), 3))
    array = np.asarray(points)
    for f in faces:
        normal = np.cross(array[f[1]] - array[f[0]], array[f[2]] - array[f[0]])
        for i in f:
            normals[i] += normal
    lengths = np.linalg.norm(normals, axis=1)
    normals[lengths > 0] /= lengths[lengths > 0, None]
    mesh.CreateNormalsAttr([Gf.Vec3f(*n) for n in normals])
    mesh.SetNormalsInterpolation("vertex")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        material(stage, path + "Material", color)
    )
    if not visible:
        UsdGeom.Imageable(mesh).MakeInvisible()
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
        physx(
            mesh.GetPrim(),
            "PhysxCollisionAPI",
            {
                "physxCollision:contactOffset": (Sdf.ValueTypeNames.Float, 0.0004),
                "physxCollision:restOffset": (Sdf.ValueTypeNames.Float, 0),
            },
        )
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
            UsdShade.Material(stage.GetPrimAtPath("/Model/neck/Material")),
            materialPurpose="physics",
        )
    return mesh


def annulus(inner, outer, low, high, angle0=0, angle1=2 * math.pi, count=64):
    complete = abs(angle1 - angle0 - 2 * math.pi) < 1e-8
    points = []
    sections = count if complete else count + 1
    for i in range(sections):
        angle = angle0 + (angle1 - angle0) * i / count
        for radius, height in ((inner, low), (outer, low), (outer, high), (inner, high)):
            points.append((radius * math.cos(angle), radius * math.sin(angle), height))
    faces = []
    for i in range(count):
        a = i * 4
        b = ((i + 1) % sections) * 4
        for j in range(4):
            faces.append((a + j, b + j, b + (j + 1) % 4, a + (j + 1) % 4))
    if not complete:
        faces.extend(((0, 1, 2, 3), tuple(reversed(range((sections - 1) * 4, sections * 4)))))
    return points, faces


def deactivate(stage, params, names):
    for name in names:
        stage.OverridePrim("/Model/" + name).SetActive(False)
        stage.OverridePrim("/Model/visual/cylinder_" + name).SetActive(False)
    params["parts"] = [p for p in params["parts"] if p["name"] not in names]


def add_part(stage, params, name, radius, length, position, axis=(0, 0, 1), color=STEEL):
    p = {
        "name": name,
        "shape": "cylinder",
        "position": [float(v) for v in position],
        "half_size": [radius, radius, length / 2],
        "orientation_wxyz": axis_quaternion(axis),
        "collision": True,
        "visible": True,
        "color": color,
        "contact_offset_m": 0.0004,
        "physics_material": {"static_friction": 1.1, "dynamic_friction": 0.9},
    }
    author_parts(stage, "/Model", [p])
    params["parts"].append(p)
    shader = UsdShade.Shader(stage.GetPrimAtPath("/Model/" + name + "/Material/Shader"))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0 if color == RUBBER else 0.9)
    shader.GetInput("roughness").Set(0.68 if color == RUBBER else 0.28)


def add_box(stage, params, name, half, position, color=BRASS):
    p = {
        "name": name,
        "shape": "box",
        "position": [float(v) for v in position],
        "half_size": list(half),
        "collision": True,
        "visible": True,
        "color": color,
        "contact_offset_m": 0.0004,
        "physics_material": {"static_friction": 1.1, "dynamic_friction": 0.9},
    }
    author_parts(stage, "/Model", [p])
    params["parts"].append(p)
    UsdShade.Shader(stage.GetPrimAtPath("/Model/" + name + "/Material/Shader")).CreateInput(
        "metallic", Sdf.ValueTypeNames.Float
    ).Set(0.88)


def new_stage(path, reference):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    stage = Usd.Stage.Open(Sdf.Layer.CreateNew(str(path), args={"format": "usdc"}))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    root.GetReferences().AddReference(os.path.relpath(reference, path.parent), "/Model")
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    return stage


def baseline_coating_subset(stage):
    path = "/Model/visual/cylinder_gas_bottle/gas_bottle"
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())
    points = [matrix.Transform(Gf.Vec3d(p)) for p in mesh.GetPointsAttr().Get()]
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    selected = []
    offset = 0
    for face, count in enumerate(mesh.GetFaceVertexCountsAttr().Get()):
        if max(points[i][2] for i in indices[offset : offset + count]) <= 0.253001:
            selected.append(face)
        offset += count
    subset = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).CreateMaterialBindSubset(
        "BodyCoating", selected
    )
    return str(subset.GetPath()), path


def physics_hash(stage):
    cache = UsdGeom.XformCache()
    records = []
    for p in stage.Traverse():
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        row = {
            "path": str(p.GetPath()),
            "type": p.GetTypeName(),
            "transform": [list(v) for v in cache.GetLocalToWorldTransform(p)],
        }
        row["collision_enabled"] = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
        row["contact_offset_m"] = p.GetAttribute("physxCollision:contactOffset").Get()
        row["rest_offset_m"] = p.GetAttribute("physxCollision:restOffset").Get()
        bound, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")
        row["physics_material"] = (
            {
                k: bound.GetPrim().GetAttribute("physics:" + k).Get()
                for k in ("staticFriction", "dynamicFriction", "restitution")
            }
            if bound
            else None
        )
        if p.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(p)
            row.update(
                points=[list(v) for v in m.GetPointsAttr().Get()],
                counts=list(m.GetFaceVertexCountsAttr().Get()),
                indices=list(m.GetFaceVertexIndicesAttr().Get()),
                approximation=UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get(),
            )
        elif p.IsA(UsdGeom.Cylinder):
            m = UsdGeom.Cylinder(p)
            row.update(
                radius=m.GetRadiusAttr().Get(),
                height=m.GetHeightAttr().Get(),
                axis=m.GetAxisAttr().Get(),
            )
        elif p.IsA(UsdGeom.Cube):
            row["size"] = UsdGeom.Cube(p).GetSizeAttr().Get()
        records.append(row)
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(), len(records)


def interface_hash(stage):
    cache = UsdGeom.XformCache()
    records = []
    for p in stage.Traverse():
        path = str(p.GetPath())
        if not p.IsA(UsdGeom.Mesh) or not (
            "/cylinder_outlet_barb/" in path or "/cylinder_gauge_" in path
        ):
            continue
        records.append(
            {
                "path": path,
                "points": [list(v) for v in UsdGeom.Mesh(p).GetPointsAttr().Get()],
                "transform": [list(v) for v in cache.GetLocalToWorldTransform(p)],
            }
        )
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def build_design(name, base_params):
    folder = FAMILY / "designs" / name / "v1"
    stage = new_stage(folder / "asset.usd", SOURCE / "asset.usd")
    params = deepcopy(base_params)
    mesh_audits = {}
    if name == "laboratory_baseline":
        target, mesh_path = baseline_coating_subset(stage)
        targets = [target]
        uv = [mesh_path]
    else:
        stage.OverridePrim("/Model/visual/cylinder_gas_bottle").SetActive(False)
        stage.OverridePrim("/Model/bottle_profile").SetActive(False)
        params["collision_meshes"] = []
        profile = PROFILES[name]
        full_points, full_faces = profile_mesh(profile, 96)
        mesh_audits["bottle_profile"] = topology(full_points, full_faces)
        add_mesh(
            stage,
            "/Model/series_bottle_profile/geometry",
            full_points,
            full_faces,
            collision=True,
            visible=False,
        )
        params["collision_meshes"].append(
            {
                "name": "series_bottle_profile",
                "prim_path": "/Model/series_bottle_profile/geometry",
                "profile_rz_m": [list(p) for p in profile],
                "radial_segments": 96,
                "approximation": "none",
                "collision": True,
                "visible": False,
            }
        )
        lower = profile[:5] + [(0, 0.253)]
        upper = [(0, 0.253)] + profile[4:]
        add_mesh(
            stage,
            "/Model/series_painted_body/geometry",
            *profile_mesh(lower, 96),
            color=COLORS["graphite"],
        )
        add_mesh(stage, "/Model/series_metal_crown/geometry", *profile_mesh(upper, 96), color=STEEL)
        targets = ["/Model/series_painted_body/geometry"]
        uv = targets[:]
    if name == "metal_crown_ring_foot":
        deactivate(
            stage,
            params,
            [
                "securing_base",
                "rear_bracket",
                "retaining_band",
                *(f"rubber_foot_{i}" for i in range(4)),
            ],
        )
        points, faces = annulus(0.029, 0.055, 0.003, 0.016)
        mesh_audits["foot_ring"] = topology(points, faces)
        path = "/Model/series_foot_ring/geometry"
        add_mesh(stage, path, points, faces, collision=True)
        params["collision_meshes"].append(
            {
                "name": "series_foot_ring",
                "prim_path": path,
                "kind": "annular_ring",
                "inner_radius_m": 0.029,
                "outer_radius_m": 0.055,
                "z_range_m": [0.003, 0.016],
                "approximation": "none",
            }
        )
        for i in range(3):
            a = i * 2 * math.pi / 3
            add_part(
                stage,
                params,
                f"series_foot_{i}",
                0.007,
                0.003,
                (0.045 * math.cos(a), 0.045 * math.sin(a), 0.0015),
                color=RUBBER,
            )
    if name == "open_neck_collar":
        points, faces = annulus(0.0128, 0.0255, 0.312, 0.325, math.pi / 4, 7 * math.pi / 4, 48)
        mesh_audits["neck_collar"] = topology(points, faces)
        path = "/Model/series_neck_collar/geometry"
        add_mesh(stage, path, points, faces, collision=True)
        params["collision_meshes"].append(
            {
                "name": "series_neck_collar",
                "prim_path": path,
                "kind": "open_annular_collar",
                "inner_radius_m": 0.0128,
                "outer_radius_m": 0.0255,
                "z_range_m": [0.312, 0.325],
                "angle_range_rad": [math.pi / 4, 7 * math.pi / 4],
                "approximation": "none",
            }
        )
    if name == "carrying_guard":
        center = np.array([0.012, 0, 0]) - FRONT * 0.036
        for i, sign in enumerate((-1, 1)):
            xy = center + sign * TANGENT * 0.052
            add_part(stage, params, f"series_guard_post_{i}", 0.004, 0.332, [xy[0], xy[1], 0.289])
            mount = xy.copy()
            mount[2] = 0.122
            inner = mount.copy()
            inner[:2] *= 0.044 / np.linalg.norm(inner[:2])
            delta = mount - inner
            add_part(
                stage,
                params,
                f"series_guard_mount_{i}",
                0.003,
                float(np.linalg.norm(delta)),
                ((mount + inner) / 2).tolist(),
                axis=delta,
            )
        add_part(
            stage,
            params,
            "series_guard_handle",
            0.005,
            0.112,
            [center[0], center[1], 0.455],
            axis=TANGENT,
        )
    if name == "round_diaphragm_regulator":
        deactivate(stage, params, ["regulator_body", "adjustment_knob"])
        center = np.array([0.015, 0, 0.347])
        add_part(
            stage, params, "series_round_housing", 0.025, 0.028, center, axis=FRONT, color=BRASS
        )
        add_part(
            stage,
            params,
            "series_adjustment_shaft",
            0.006,
            0.012,
            center + FRONT * 0.017,
            axis=FRONT,
            color=BRASS,
        )
        add_part(
            stage,
            params,
            "series_axial_handwheel",
            0.017,
            0.016,
            center + FRONT * 0.028,
            axis=FRONT,
            color=RUBBER,
        )
        add_box(stage, params, "series_port_bridge", [0.012, 0.009, 0.008], [0.036, 0, 0.336])
    # Keep the full gas identity visible beside the foreground rotameter.
    label = UsdGeom.Xformable(stage.GetPrimAtPath("/Model/visual/cylinder_gas_name"))
    matrix = Gf.Matrix4d(label.GetLocalTransformation())
    turn = Gf.Matrix4d(1)
    turn.SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), -22))
    matrix = matrix * turn
    for row in range(3):
        for column in range(3):
            matrix[row, column] *= 0.82
    label.MakeMatrixXform().Set(matrix)
    for path in uv:
        ensure_uv(stage.GetPrimAtPath(path))
    for record in params.get("collision_meshes", []):
        record.setdefault("collision", True)
        record.setdefault("visible", record["name"] != "series_bottle_profile")
        record.setdefault("contact_offset_m", 0.0004)
        record.setdefault(
            "physics_material", {"static_friction": 1.1, "dynamic_friction": 0.9, "restitution": 0}
        )
    stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/compound", "parameters": params}, sort_keys=False)
    )
    physical, count = physics_hash(stage)
    bounds = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
        .ComputeWorldBound(stage.GetDefaultPrim())
        .ComputeAlignedRange()
    )
    return {
        "design": name,
        "path": str(folder / "asset.usd"),
        "parameters": params,
        "coating_targets": targets,
        "uv_meshes": uv,
        "physics_hash": physical,
        "colliders": count,
        "mesh_topology": mesh_audits,
        "bounds_m": [list(bounds.GetMin()), list(bounds.GetMax())],
        "actual_size_m": list(bounds.GetMax() - bounds.GetMin()),
        "fixed_interface_hash": interface_hash(stage),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_hashes = {p: sha(p) for p in SOURCE.iterdir() if p.is_file()}
    params = yaml.safe_load((SOURCE / "parameters.yaml").read_text())["parameters"]
    designs = [build_design(name, params) for name in PROFILES]
    records = []
    resolver = AssetResolver()
    original_interface = interface_hash(Usd.Stage.Open(str(SOURCE / "asset.usd")))
    assert len({d["physics_hash"] for d in designs}) == 5
    assert all(d["fixed_interface_hash"] == original_interface for d in designs)
    for design in designs:
        for texture in FINISHES:
            for color, rgb in COLORS.items():
                attributes = {"design": design["design"], "texture": texture, "color": color}
                folder = FAMILY / "variants" / ("_".join(attributes.values())) / "v1"
                stage = new_stage(folder / "asset.usd", Path(design["path"]))
                apply_surface(stage, design["coating_targets"], texture, rgb, metallic=0.28)
                if color == "off_white":
                    label = stage.GetPrimAtPath("/Model/visual/cylinder_gas_name/gas_name")
                    UsdShade.MaterialBindingAPI.Apply(label).Bind(
                        material(stage, "/Model/LabelInk", [0.025, 0.028, 0.03], 0, 0.5)
                    )
                stage.GetRootLayer().Save()
                physical, count = physics_hash(stage)
                assert physical == design["physics_hash"] and count == design["colliders"]
                meta = {
                    "geometry": {
                        "actual_bounds_m": design["bounds_m"],
                        "barrel_radius_m": 0.043,
                        "fixed_outlet_m": [0.045, 0, 0.324],
                        "fixed_gauge_center_m": [0.012, 0, 0.394],
                    },
                    "physics": {
                        "collision_hash": physical,
                        "collision_meshes": design["parameters"].get("collision_meshes", []),
                    },
                    "visual": {
                        "appearance_targets": design["coating_targets"],
                        "protected_components": ["crown", "gauge", "fittings", "knobs"],
                    },
                    "engineering": {
                        "reference_scope": "Engineered structural variations; not manufacturer model CAD.",
                        "upstream_regulator": "preset; no new robot operation",
                    },
                }
                record = write_variant(
                    folder,
                    design["parameters"],
                    meta,
                    family="carbon_dioxide_supply",
                    category="objects",
                    attributes=attributes,
                    sources=REFERENCES,
                    functions=[
                        "fixed CO2 source",
                        "preset pressure regulator",
                        "readable outlet gauge",
                    ],
                )
                resolved = deepcopy(design["parameters"])
                resolved["usd_path"] = str(folder / "asset.usd")
                resolver.validate(
                    [
                        EntitySpec(
                            "cylinder", "static", "template/compound", (-0.34, -0.25, 0.8), resolved
                        )
                    ],
                    files=True,
                )
                assert interface_hash(stage) == original_interface
                record["physics_hash"] = physical
                records.append(record)
        print("DESIGN_READY", design["design"], flush=True)
    assert len(records) == 125 and all(sha(p) == h for p, h in source_hashes.items())
    defaults = next(
        r
        for r in records
        if r["attributes"]
        == {"design": "laboratory_baseline", "texture": "smooth_enamel", "color": "graphite"}
    )
    for design in designs:
        design["default_variant_path"] = next(
            r["path"]
            for r in records
            if r["attributes"]
            == {"design": design["design"], "texture": "smooth_enamel", "color": "graphite"}
        )
    result = {
        "family": "carbon_dioxide_supply",
        "count": len(records),
        "records": records,
        "defaults": defaults,
        "designs": designs,
        "source_v3_hashes_unchanged": True,
        "appearance_binding_scope": {
            "color": "lower cylinder body only",
            "light_body_label": "dark CO2 ink",
            "fixed": [
                "metal crown",
                "regulator fittings",
                "black knobs",
                "gauge face",
                "gauge scale and0.2bar pointer",
            ],
            "textures": list(FINISHES),
            "colors": COLORS,
        },
        "validation": {
            "physics_hashes_shared_by25appearances_per_design": True,
            "five_distinct_physics_hashes": True,
            "all125_asset_parameters_validate": True,
            "all125_preserve_gauge_and_outlet_geometry": True,
            "native_robot_runs": "pending root integration",
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("CYLINDER_SERIES_READY", len(records), flush=True)


if __name__ == "__main__":
    main()
