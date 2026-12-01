"""Compose the repository conveyor, source trays and the complete H02 rack for Task 49."""

import copy
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils
from scipy.spatial import ConvexHull, QhullError

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.build_scenes import assemble
from scripts.build_assets.geometry import author
from scripts.build_assets.hanging_cup_assets import (
    add_hull,
    clean_visual,
    hull_data,
    physics_material,
)
from scripts.build_assets.package import refresh_dependencies

ROOT = Path(__file__).resolve().parents[2]
INTAKE = ROOT / "outputs/task49-workcell-intake"
FAMILY = ROOT / "assets/models/containers/source_tray"
CARRIERS = ROOT / "assets/models/mechanisms/source_rack_carrier/variants"
RACK = ROOT / "assets/models/mechanisms/robodojo_cup_rack/variants/cup_holder_00001/v4"
SELECTED = {
    "T01": ("robodojo", "Geometry_basket_00002", None, True, 1.8),
    "T02": ("artvip", "Letter disk", "/root/E_tray001_72", True, 0.3),
    "T03": ("artvip", "Storage box01", "/root/E_tray01_58", False, 0.4),
}


def source_mesh(stage, selected=None):
    meshes = [
        UsdGeom.Mesh(p)
        for p in stage.Traverse()
        if p.IsA(UsdGeom.Mesh)
        and (
            str(p.GetPath()).startswith(selected + "/")
            if selected
            else "/visual/" in str(p.GetPath())
        )
    ]
    if not meshes:
        raise ValueError("No selected visual mesh")
    all_points, all_faces = [], []
    offset = 0
    cache = UsdGeom.XformCache()
    for mesh in meshes:
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        matrix = np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim()))
        points = np.c_[points, np.ones(len(points))].dot(matrix)[:, :3]
        ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        faces, start = [], 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            polygon = ids[start : start + count]
            faces.extend((polygon[0], polygon[i], polygon[i + 1]) for i in range(1, count - 1))
            start += count
        assert start == len(ids)
        all_points.append(points)
        all_faces.append(np.asarray(faces, dtype=int) + offset)
        offset += len(points)
    return np.concatenate(all_points), np.concatenate(all_faces)


def height_at(vertices, faces, xy):
    triangles = vertices[faces]
    a, b, c = (triangles[:, i] for i in range(3))
    v0, v1, v2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], np.asarray(xy) - a[:, :2]
    determinant = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    valid = np.abs(determinant) > 1e-12
    u = np.divide(
        v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1], determinant, out=np.zeros(len(a)), where=valid
    )
    v = np.divide(
        v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1], determinant, out=np.zeros(len(a)), where=valid
    )
    valid &= (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)
    heights = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
    if not np.any(valid):
        raise ValueError(f"Source tray has no support at {xy}")
    return float(heights[valid].max())


def support_height(vertices, faces):
    samples = [[0, 0]] + [
        [r * np.cos(t), r * np.sin(t)]
        for r in [0.03, 0.0615]
        for t in np.linspace(0, 2 * np.pi, 32, endpoint=False)
    ]
    heights = [height_at(vertices, faces, xy) for xy in samples]
    if max(heights) - min(heights) > 0.002:
        raise ValueError(f"Source support is not flat under H02: {min(heights)}, {max(heights)}")
    return max(heights), {
        "sample_count": len(samples),
        "radius_m": 0.0615,
        "minimum_z_m": min(heights),
        "maximum_z_m": max(heights),
    }


def source_hulls(vertices, floor_height):
    bottom = vertices[vertices[:, 2] <= floor_height + 0.0002]
    floor = hull_data(bottom)
    groups = {}
    lo, hi = vertices.min(0), vertices.max(0)
    for point in vertices[vertices[:, 2] > floor_height + 0.0002]:
        side = int(np.argmax(np.abs(point[:2] / np.maximum((hi - lo)[:2] / 2, 1e-5))))
        key = (
            side,
            int(point[side] > 0),
            int(np.floor(point[1 - side] / 0.02)),
            int(np.floor(point[2] / 0.02)),
        )
        groups.setdefault(key, []).append(point)
    good, pending = [], []
    for key, points in groups.items():
        points = np.asarray(points)
        try:
            if ConvexHull(points).volume < 1e-13:
                raise ValueError("flat")
            good.append([key, points])
        except (QhullError, ValueError):
            pending.append((key, points))
    for key, points in pending:
        choices = [x for x in good if x[0][:2] == key[:2]] or good
        if not choices:
            raise ValueError("No volumetric source wall")
        nearest = min(choices, key=lambda x: np.linalg.norm(x[1].mean(0) - points.mean(0)))
        nearest[1] = np.concatenate([nearest[1], points])
    return [("body_floor", *floor)] + [
        (f"tray_wall_{i:03d}", *hull_data(points)) for i, (_, points) in enumerate(good)
    ]


def portable_visual(source, target, selected, archive=None):
    if archive:
        clean_visual(archive, target)
        return
    original = Usd.Stage.Open(str(source))
    stage = Usd.Stage.Open(original.Flatten())
    root = stage.GetDefaultPrim()
    keep = selected.split("/")[2]
    for prim in list(root.GetChildren()):
        if prim.GetName() not in [keep, "materials"]:
            stage.RemovePrim(prim.GetPath())
    for prim in list(stage.Traverse()):
        for attr in list(prim.GetAttributes()):
            if attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                source_attr = original.GetPrimAtPath(prim.GetPath()).GetAttribute(attr.GetName())
                asset = source_attr.Get() if source_attr else attr.Get()
                if asset and asset.resolvedPath:
                    attr.Set(Sdf.AssetPath(os.path.relpath(asset.resolvedPath, target.parent)))
            if attr.GetName().startswith(("physics:", "physx")):
                prim.RemoveProperty(attr.GetName())
        for rel in list(prim.GetRelationships()):
            if rel.GetName().startswith(("physics:", "physx")):
                prim.RemoveProperty(rel.GetName())
        prim.SetMetadata(
            "apiSchemas",
            Sdf.TokenListOp.CreateExplicit(
                [x for x in prim.GetAppliedSchemas() if not x.startswith(("Physics", "Physx"))]
            ),
        )
    stage.GetRootLayer().Export(str(target))


def fix_repeat(stage):
    changes = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Shader) and UsdShade.Shader(prim).GetIdAttr().Get() == "UsdUVTexture":
            shader = UsdShade.Shader(prim)
            for axis in ["wrapS", "wrapT"]:
                shader.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("repeat")
            changes += 1
    return changes


def tray(code):
    provider, model, selected, rotate_xy, mass = SELECTED[code]
    design = FAMILY / "designs" / code
    if provider == "robodojo":
        source = INTAKE / "source" / model
    else:
        source = INTAKE / "artvip-source" / model
    shutil.copytree(source, design, dirs_exist_ok=True)
    archive = design / "object.usdz" if provider == "robodojo" else None
    source = archive or next(design.glob("model*.usd"))
    stage = Usd.Stage.Open(str(source))
    vertices, faces = source_mesh(stage, selected)
    angle = np.pi / 2 if rotate_xy else 0.0
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    transformed = vertices.dot(rotation.T)
    center = (transformed.min(0) + transformed.max(0)) / 2
    shift = np.array([-center[0], -center[1], -transformed.min(0)[2]])
    points = transformed + shift
    floor, support = support_height(points, faces)
    parts = source_hulls(points, floor)
    folder = FAMILY / "variants" / code.lower() / "v1"
    folder.mkdir(parents=True, exist_ok=True)
    portable_visual(source, folder / "visual.usdc", selected, archive)
    visual_stage = Usd.Stage.Open(str(folder / "visual.usdc"))
    fix_repeat(visual_stage)
    visual_stage.GetRootLayer().Save()
    provenance = (
        json.loads((design / "source.json").read_text())
        if provider == "robodojo"
        else {
            "source_revision": "d22f2095bc9db29fdd4b60f4a3c4f8177e1f5e9e",
            "source_url": "https://huggingface.co/datasets/X-Humanoid/ArtVIP/tree/d22f2095bc9db29fdd4b60f4a3c4f8177e1f5e9e/Articulated_objects/household_items/stationery/letter_tray/"
            + model,
            "selected_source_prim": selected,
            "license_declared": "Apache-2.0",
            "source_files_sha256": {
                str(p.relative_to(design)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in design.rglob("*")
                if p.is_file()
            },
        }
    )
    record = {
        "review_id": code,
        "provider": provider,
        "source_model": model,
        "source_selected_prim": selected,
        "source_yaw_rad": angle,
        "source_translation_m": shift.tolist(),
        "source_scale_xyz": [1, 1, 1],
        "extents_m": np.ptp(points, axis=0).tolist(),
        "floor_height_m": floor,
        "rack_support": support,
        "mass_kg": mass,
        "mass_origin": "source nominal"
        if provider == "robodojo"
        else "explicit unmeasured engineering estimate; source has no mass",
        "friction": 0.45,
        "friction_origin": "source nominal"
        if provider == "robodojo"
        else "unmeasured engineering estimate",
        "source_vertices": len(points),
        "source_triangles": len(faces),
        "source_geometry_sha256": hashlib.sha256(points.tobytes() + faces.tobytes()).hexdigest(),
        "collider_count": len(parts),
        "collision_method": "source bottom hull and 20 mm wall sectors, no original full-object convex cap",
        "provenance": provenance,
    }
    native = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(native, 1)
    UsdGeom.SetStageUpAxis(native, "Z")
    root = UsdGeom.Xform.Define(native, "/Model")
    native.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(mass)
    physical = physics_material(native, "/Model", 0.45)
    records = [
        add_hull(native, "/Model", name, verts, triangles, physical, direct=True)
        for name, verts, triangles in parts
    ]
    visual = UsdGeom.Xform.Define(native, "/Model/visual")
    UsdGeom.Xform.Define(native, "/Model/visual/source").GetPrim().GetReferences().AddReference(
        "visual.usdc"
    )
    visual.AddTranslateOp().Set(Gf.Vec3d(*shift))
    visual.AddRotateZOp().Set(angle * 180 / np.pi)
    native.GetRootLayer().Export(str(folder / "asset.usd"))
    params = {
        "parts": records,
        "half_size": (np.ptp(points, axis=0) / 2).tolist(),
        "mass_kg": mass,
        "support_height_m": floor,
        "collider_contacts": True,
        "usd_path": "asset.usd",
    }
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/compound", "parameters": params}, sort_keys=False)
    )
    (folder / "asset.json").write_text(
        json.dumps(
            {
                "schema": "rbench.asset.v2",
                "asset_id": "task49_source_tray_" + code.lower(),
                "category": "containers",
                "version": 1,
                "units": "m_kg_s",
                "usd": "asset.usd",
                "parameters": "parameters.yaml",
                "files": ["asset.usd", "visual.usdc", "metadata.json", "parameters.yaml"],
                "recipe": {"kind": "compound", "role": "movable", "parameters": params},
                "provenance": provenance,
            },
            indent=2,
        )
    )
    missing = UsdUtils.ComputeAllDependencies(str(folder / "asset.usd"))[2]
    if missing:
        raise ValueError(str(missing))
    (folder / "metadata.json").write_text(json.dumps(record, indent=2))
    (folder / "source-points.json").write_text(
        json.dumps({"minimum": points.min(0).tolist(), "maximum": points.max(0).tolist()})
    )
    print(
        code,
        "floor",
        floor,
        "support",
        support,
        "extents",
        record["extents_m"],
        "colliders",
        len(parts),
        flush=True,
    )
    return folder, record, parts


def carrier(code, tray_folder, info, tray_parts):
    folder = CARRIERS / (code.lower() + "_h02") / "v1"
    folder.mkdir(parents=True, exist_ok=True)
    original = yaml.safe_load((RACK / "parameters.yaml").read_text())["parameters"]
    meta = json.loads((RACK / "metadata.json").read_text())
    delta = info["floor_height_m"] + 0.00025 - 0.008
    params = {
        k: copy.deepcopy(v)
        for k, v in original.items()
        if k not in ["moving_parts", "usd_path", "planning_collision_groups"]
    }
    params["mass_kg"] = info["mass_kg"] + 0.16
    params["support_height_m"] = info["floor_height_m"]
    params["half_size"] = [info["extents_m"][0] / 2, info["extents_m"][1] / 2]
    # The initial authoring floor is replaced immediately with its source hull.
    params["moving_parts"] = [
        {
            "name": "body_floor",
            "color": [0.5, 0.5, 0.5],
            "half_size": [0.01, 0.01, 0.001],
            "position": [0, 0, 0],
            "collision": True,
            "visible": False,
        }
    ]
    author(
        folder / "asset.usd",
        EntitySpec("carrier0", "mechanism", "template/slider", (0, 0, 0), params),
        "slider",
    )
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    stage.RemovePrim("/Model/moving/body_floor")
    material = physics_material(stage, "/Model/moving", 0.45)
    records = []
    for name, points, faces in tray_parts:
        records.append(add_hull(stage, "/Model/moving", name, points, faces, material, direct=True))
    tray_visual = UsdGeom.Xform.Define(stage, "/Model/moving/tray_visual")
    UsdGeom.Xform.Define(
        stage, "/Model/moving/tray_visual/source"
    ).GetPrim().GetReferences().AddReference(os.path.relpath(tray_folder / "visual.usdc", folder))
    tray_visual.AddTranslateOp().Set(Gf.Vec3d(*info["source_translation_m"]))
    tray_visual.AddRotateZOp().Set(info["source_yaw_rad"] * 180 / np.pi)
    rack_material = physics_material(stage, "/Model/moving/RackPhysics", 0.5)
    rack_stage = Usd.Stage.Open(str(RACK / "asset.usd"))
    for name in meta["rack_colliders"]:
        source_prim = rack_stage.GetPrimAtPath("/Model/moving/" + name)
        mesh = UsdGeom.Mesh(source_prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        points[:, 2] += delta
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        records.append(
            add_hull(stage, "/Model/moving", name, points, faces, rack_material, direct=True)
        )
    shutil.copy2(RACK / "visual.usdc", folder / "rack_visual.usdc")
    visual = UsdGeom.Xform.Define(stage, "/Model/moving/rack_visual")
    UsdGeom.Xform.Define(
        stage, "/Model/moving/rack_visual/source"
    ).GetPrim().GetReferences().AddReference("rack_visual.usdc")
    shift = meta["source_to_asset_translation_m"][:]
    shift[2] += delta
    visual.AddTranslateOp().Set(Gf.Vec3d(*shift))
    vs = Usd.Stage.Open(str(folder / "rack_visual.usdc"))
    old_visual = Usd.Stage.Open(str(RACK / "visual.usdc"))
    for prim in vs.Traverse():
        for attr in prim.GetAttributes():
            if attr.GetTypeName() == Sdf.ValueTypeNames.Asset and attr.Get():
                old_attr = old_visual.GetPrimAtPath(prim.GetPath()).GetAttribute(attr.GetName())
                old = old_attr.Get()
                if old and old.resolvedPath:
                    target = old.resolvedPath
                    if "[" in target:
                        archive_path, suffix = target.split("[", 1)
                        relative = os.path.relpath(archive_path, folder) + "[" + suffix
                    else:
                        relative = os.path.relpath(target, folder)
                    attr.Set(Sdf.AssetPath(relative))
    fix_repeat(vs)
    vs.GetRootLayer().Save()
    params["moving_parts"] = records
    params["planning_collision_groups"] = {
        "peg": ["rack_target_peg"],
        "rack": [r["name"] for r in records if r["name"] != "rack_target_peg"],
    }
    meta = copy.deepcopy(meta)
    for peg in meta["all_pegs"]:
        for k in ["start_m", "tip_m"]:
            peg[k][2] += delta
    meta["target_peg"] = next(p for p in meta["all_pegs"] if p["collider"] == "rack_target_peg")
    meta.update(
        tray_code=code,
        tray=info,
        tray_colliders=[p[0] for p in tray_parts],
        rack_mass_kg=0.16,
        rack_mass_origin="unmeasured wood-density estimate; source reports zero mass",
        rack_translation_delta_z_m=delta,
    )
    stage.GetRootLayer().Save()
    recipe = {"asset_id": "template/slider", "parameters": {**params, "usd_path": "asset.usd"}}
    (folder / "parameters.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
    (folder / "asset.json").write_text(
        json.dumps(
            {
                "schema": "rbench.asset.v2",
                "asset_id": "task49_" + code.lower() + "_h02",
                "category": "mechanisms",
                "version": 1,
                "units": "m_kg_s",
                "usd": "asset.usd",
                "parameters": "parameters.yaml",
                "files": ["asset.usd", "rack_visual.usdc", "parameters.yaml", "metadata.json"],
                "recipe": {
                    "kind": "slider",
                    "role": "mechanism",
                    "parameters": recipe["parameters"],
                },
                "provenance": {"rack": meta["provenance"], "tray": info["provenance"]},
            },
            indent=2,
        )
    )
    missing = UsdUtils.ComputeAllDependencies(str(folder / "asset.usd"))[2]
    if missing:
        raise ValueError(str(missing))
    return folder


def workcell():
    configs = ROOT / "assets/scenes/warehouse/configs"
    profile = yaml.safe_load((configs / "warehouse_workcell.yaml").read_text())
    for name in ["infeed", "chute"]:
        profile["fixtures"].pop(name)
    profile["fixtures"]["conveyor"]["position_m"][0] = 0.15
    profile["usd_scene"] = "scenes/warehouse/task49_conveyor"
    (configs / "task49_workcell.yaml").write_text(yaml.safe_dump(profile, sort_keys=False))
    folder = ROOT / "assets/scenes/warehouse/task49_conveyor"
    folder.mkdir(exist_ok=True)
    stage = Usd.Stage.CreateInMemory()
    resolved = copy.deepcopy(profile)
    resolved["asset_library"] = str(ROOT / "assets")
    bindings = assemble(stage, resolved, conveyor=True)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.GetRootLayer().Export(str(folder / "asset.usd"))
    selected = {
        k: {"asset": v["asset"], "position_m": v["position_m"]}
        for k, v in profile["fixtures"].items()
    }
    (folder / "asset.json").write_text(
        json.dumps(
            {
                "schema": "rbench.asset.v2",
                "asset_id": "task49_conveyor_workcell",
                "version": 1,
                "usd": "asset.usd",
                "source_prim": "/World/Workcell",
                "fixtures": selected,
                "bindings": bindings,
            },
            indent=2,
        )
    )
    scene = {
        "schema": "rbench.scene_template.v1",
        "instance": {
            "kind": "warehouse",
            "workcell_path": "task49_workcell.yaml",
            "entities": [
                {
                    "entity_id": "conveyor",
                    "role": "conveyor",
                    "asset_id": "template/cuboid",
                    "position": [0.15, 0, 0.82],
                    "parameters": {
                        "half_size": [0.14, 2.05, 0.02],
                        "reuse_prim": True,
                        "speed_m_s": 0.009,
                    },
                }
            ],
        },
    }
    (configs / "task49_conveyor.yaml").write_text(yaml.safe_dump(scene, sort_keys=False))


def main():
    workcell()
    refresh_dependencies(ROOT / "assets/scenes/warehouse/task49_conveyor/asset.json")
    for code in SELECTED:
        folder, info, parts = tray(code)
        carrier_folder = carrier(code, folder, info, parts)
        refresh_dependencies(folder / "asset.json")
        refresh_dependencies(carrier_folder / "asset.json")


if __name__ == "__main__":
    main()
