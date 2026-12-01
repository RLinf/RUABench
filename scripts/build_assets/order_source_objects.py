"""Integrate whole RoboDojo objects, keeping source topology and proportions."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from scripts.build_assets.geometry import author
from scripts.build_assets.source_object_assets import (
    Builder,
    box,
    cell_points,
    hulls,
    source_points,
    source_triangles,
    write_json,
)

SELECTIONS = [
    ("bottle59", "order_bottle_A", 0.090, 0.085),
    ("can", "order_can_B", 0.075, 0.071),
    ("box_flat", "order_box_C", 0.060, 0.036),
]
VERSION = 7


def activate(repo):
    """Select the whole-object family; retain previous variants as legacy options."""
    directory = repo / "rbench/task/config/W-U14"
    path = directory / "task_open_everyday.yaml"
    if not path.exists():
        return
    (directory / "task_open_assets.yaml").write_bytes(path.read_bytes())
    root = repo / "assets/models/mechanisms/catch_assembly"
    family = json.loads((repo / "assets/models/objects/order_items/category_pool.json").read_text())
    objects = {f"part{i}": x["asset"] for i, x in enumerate(family["objects"])}
    pool = json.loads((root / "category_pool.json").read_text())
    legacy = {k: v for k, v in pool["order_sets"].items() if k != "everyday"}
    if legacy:
        pool["legacy_order_sets"] = legacy
    pool["order_sets"] = {"everyday": objects}
    pool["variants"] = [x for x in pool["variants"] if "/W-U14/" not in x]
    pool["variants"].extend(
        str((directory / f"task_{v}.yaml").relative_to(repo))
        for v in ["open_assets", "open_everyday"]
    )
    pool["activation"] = (
        "opt-in; Task52 uses whole everyday objects; acceptance is recorded per revision in outputs/task51-53-execution"
    )
    write_json(root / "category_pool.json", pool)
    coverage = json.loads((root / "coverage.json").read_text())
    coverage["52"].update(objects)
    write_json(root / "coverage.json", coverage)


def prepare_source(folder, destination):
    manifest = json.loads((folder / "intake_manifest.json").read_text())
    destination.mkdir(parents=True, exist_ok=True)
    for filename, record in manifest["files"].items():
        raw = (folder / filename).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record["sha256"], filename
        target = destination / filename
        if target.exists():
            assert target.read_bytes() == raw, target
        else:
            target.write_bytes(raw)
    if folder.resolve() != destination.resolve():
        shutil.copyfile(folder / "intake_manifest.json", destination / "intake_manifest.json")
    original = Usd.Stage.Open(str(destination / "object.usdz"))
    selected = [
        p
        for p in original.Traverse()
        if p.IsA(UsdGeom.Mesh)
        and "visual" in str(p.GetPath())
        and "collision" not in str(p.GetPath())
    ]
    assert selected
    points = np.concatenate([source_points(original, p) for p in selected])
    triangles = source_triangles(original, selected)
    visual = destination / "portable_visual.usdc"
    if not visual.exists():
        stage = Usd.Stage.Open(original.Flatten())
        keep = {str(p.GetPath()) for p in selected}
        for p in list(stage.Traverse()):
            if not p:
                continue
            for attr in p.GetAttributes():
                if attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                    value = attr.Get()
                    if value and value.resolvedPath:
                        attr.Set(Sdf.AssetPath(os.path.relpath(value.resolvedPath, destination)))
                if attr.GetName().startswith(("physics:", "physx")):
                    p.RemoveProperty(attr.GetName())
            for rel in p.GetRelationships():
                if rel.GetName().startswith(("physics:", "physx")):
                    p.RemoveProperty(rel.GetName())
            p.SetMetadata(
                "apiSchemas",
                Sdf.TokenListOp.CreateExplicit(
                    [a for a in p.GetAppliedSchemas() if not a.startswith(("Physics", "Physx"))]
                ),
            )
            if (p.IsA(UsdGeom.Mesh) and str(p.GetPath()) not in keep) or p.IsA(UsdPhysics.Joint):
                stage.RemovePrim(p.GetPath())
        # Use the source albedo in a portable material when source MDL needs an external library.
        # Preview roughness is nominal; source texture/topology are unchanged.
        for p in list(stage.Traverse()):
            if not p or not p.IsA(UsdShade.Material):
                continue
            old = stage.GetPrimAtPath(str(p.GetPath()) + "/baseColorTex")
            if not old:
                continue
            texture = old.GetAttribute("inputs:texture").Get()
            if not texture:
                continue
            mp = str(p.GetPath())
            shader = UsdShade.Shader.Define(stage, mp + "/PortablePreview")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
            uv = UsdShade.Shader.Define(stage, mp + "/PortableUV")
            uv.CreateIdAttr("UsdPrimvarReader_float2")
            uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            tex = UsdShade.Shader.Define(stage, mp + "/PortableAlbedo")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                uv.ConnectableAPI(), "result"
            )
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                tex.ConnectableAPI(), "rgb"
            )
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            UsdShade.Material(p).CreateSurfaceOutput().ConnectToSource(
                shader.ConnectableAPI(), "surface"
            )
            # Source MDL refers to gltf/pbr.mdl outside the archive. The source
            # archive is retained unchanged; the adapter uses its source albedo
            # with a portable preview shader, with nominal roughness .5.
            for child in list(p.GetChildren()):
                if not child.GetName().startswith("Portable"):
                    stage.RemovePrim(child.GetPath())
            for attr in p.GetAttributes():
                if attr.GetName().startswith("outputs:mdl:"):
                    p.RemoveProperty(attr.GetName())
        stage.GetRootLayer().Export(str(visual))
    return visual, points, triangles, manifest


def build(repo, intake):
    builder = Builder(repo, intake)
    builder.root = repo / "assets/models/objects/order_items"
    builder.root.mkdir(parents=True, exist_ok=True)
    recipe = []
    for source, name, extent, grasp_z in SELECTIONS:
        destination = builder.root / "sources" / source
        source_folder = intake / source if (intake / source).exists() else destination
        visual, points, triangles, manifest = prepare_source(source_folder, destination)
        lo, hi = points.min(0), points.max(0)
        scale = np.full(3, extent / max(hi - lo))
        target_size = (hi - lo) * scale
        scale = target_size / (hi - lo)
        shift = -(hi + lo) / 2 * scale
        shift[2] = -0.018 - lo[2] * scale[2]
        transformed = points * scale + shift
        folder = builder.root / "variants" / name / f"v{VERSION}"
        visual_stage = Usd.Stage.Open(str(visual))
        entry = dict(
            id=name,
            asset=str((folder / "parameters.yaml").relative_to(repo)),
            source=manifest["path"],
            revision=manifest["revision"],
            source_meshes=sum(p.IsA(UsdGeom.Mesh) for p in visual_stage.Traverse()),
            size_m=(transformed.max(0) - transformed.min(0)).tolist(),
            bottom_z_m=float(transformed[:, 2].min()),
        )
        if (folder / "asset.usd").exists():
            entry["collision_hulls"] = json.loads((folder / "asset.json").read_text())[
                "adaptations"
            ][0]["collision_hulls"]
            recipe.append(entry)
            continue
        builder.sources[source] = visual, points, manifest
        builder.triangles[source] = triangles
        # Slice the original triangle surface before convex cooking. This retains
        # bottle neck/shoulders and can rims, without a single hull bridging them.
        groups = []
        if source == "box_flat":
            for xsign in [-1.0, 1.0]:
                for ysign in [-1.0, 1.0]:
                    clipped = cell_points(
                        triangles * scale + shift,
                        [
                            (np.array([xsign, 0.0, 0.0]), 0.00002),
                            (np.array([0.0, ysign, 0.0]), 0.00002),
                        ],
                    )
                    groups.extend(hulls(clipped))
        else:
            zs = np.linspace(-0.018, transformed[:, 2].max(), 17)
            for z0, z1 in zip(zs[:-1], zs[1:]):
                clipped = cell_points(
                    triangles * scale + shift,
                    [(np.array([0.0, 0.0, -1.0]), -z0), (np.array([0.0, 0.0, 1.0]), z1)],
                )
                if len(clipped):
                    groups.extend(hulls(clipped))
        key = (source, tuple(scale), tuple(shift), False, False, None)
        builder.collision_cache[key] = groups
        params = dict(
            support_contacts=["carrier0", "carrier1", "carrier2"],
            robot_contact=True,
            collider_contacts=True,
            half_size=np.abs(transformed).max(0).tolist(),
            grasp_local_offset_m=[0.0, 0.0, grasp_z],
            grasp_offset_m=grasp_z,
            place_offset_m=0.026,
            mass_kg=0.07,
            center_of_mass_m=((transformed.min(0) + transformed.max(0)) / 2).tolist(),
            mesh_attachment_min_cells=1,
        )
        folder.mkdir(parents=True, exist_ok=True)
        params["parts"] = [box("temporary", [0.01] * 3)]
        stage = author(
            folder / "asset.usd", SimpleNamespace(parameters=params, role="movable"), "compound"
        )
        for child in list(stage.GetDefaultPrim().GetChildren()):
            stage.RemovePrim(child.GetPath())
        model = dict(
            name=name,
            folder=folder,
            kind="compound",
            role="movable",
            p=params,
            stage=stage,
            parent="/Model",
            parts=[],
            sources=[],
            operations=[],
        )
        model["p"]["center_of_mass_m"] = params["center_of_mass_m"]
        builder.add(model, "whole_object", source, target_size=target_size, shift=shift)
        # Keep the source root transform below the normalization transform.
        # Some bottle sources carry a translated/oriented default prim.
        visual_parent = UsdGeom.Xformable(stage.GetPrimAtPath("/Model/whole_object/visual"))
        visual_parent.GetPrim().GetReferences().ClearReferences()
        matrix = Gf.Matrix4d(1).SetScale(Gf.Vec3d(*scale)) * Gf.Matrix4d(1).SetTranslate(
            Gf.Vec3d(*shift)
        )
        visual_parent.MakeMatrixXform().Set(matrix)
        UsdGeom.Xform.Define(
            stage, "/Model/whole_object/visual/Source"
        ).GetPrim().GetReferences().AddReference(os.path.relpath(visual, folder))
        assert len(model["parts"]) == len(groups)
        assert max(len(v) for v, _ in groups) <= 255
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                prim.AddAppliedSchema("PhysxConvexHullCollisionAPI")
                prim.CreateAttribute(
                    "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int
                ).Set(255)
                prim.CreateAttribute(
                    "physxConvexHullCollision:minThickness", Sdf.ValueTypeNames.Float
                ).Set(0.00001)
        model["operations"][-1].update(
            collision_method="4_xy_source_triangle_clipped_hulls"
            if source == "box_flat"
            else "16_height_clipped_source_triangle_convex_hulls",
            uniform_scale=True,
            visual_topology="unchanged",
            cooking=dict(hull_vertex_limit=255, min_thickness_m=0.00001),
            limitation="convexification fills local surface indentations within each cell",
        )
        builder.finish(model)
        meta_path = folder / "asset.json"
        metadata = json.loads(meta_path.read_text())
        metadata["version"] = VERSION
        metadata["installation"] = (
            "Copy the complete open_task52_everyday directory, including shared sources"
        )
        write_json(meta_path, metadata)
        entry["collision_hulls"] = len(groups)
        recipe.append(entry)
    write_json(
        builder.root / "category_pool.json",
        dict(
            task=52,
            family="everyday",
            objects=recipe,
            instructions={
                "initial": ["bottle", "can"],
                "revised": ["bottle", "box"],
                "return": "can",
            },
            physics="nominal scaled rigid objects, not measured physical replicas",
        ),
    )
    directory = repo / "rbench/task/config/W-U14"
    data = yaml.safe_load((directory / "task_open_square.yaml").read_text())
    for row in data["asset_overrides"]:
        if row["entity_id"] in ["part0", "part1", "part2"]:
            index = int(row["entity_id"][-1])
            row["asset"] = "../../../../" + recipe[index]["asset"]
    data["overrides"]["robot"]["motion"].update(trajectory_seeds=2, trajectory_iterations=100)
    for step in data["expert"]["steps"][0]["repeat"]["steps"]:
        step["settings"].update(
            transport_height_m=1.035,
            retreat_height_m=1.035,
            placement_yaw_rad=None,
            placement_tolerance_m=0.012,
            approach_clearance_m=0.07,
        )
    (directory / "task_open_everyday.yaml").write_text(yaml.safe_dump(data, sort_keys=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--intake",
        type=Path,
        default=Path("outputs/task51-53-execution/task52-material-candidates"),
    )
    args = parser.parse_args()
    build(args.repo.resolve(), args.intake.resolve())
