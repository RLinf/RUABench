"""Add measured containment geometry without changing source models or physics."""

import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import yaml
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull

from scripts.build_assets.package import refresh_dependencies, write_json


def build_one(root, recipe):
    original = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    source = recipe.parent
    variant = source.parent.name + "_packing"
    target = source.parent.parent / variant / "v1"
    target.mkdir(parents=True, exist_ok=False)
    source_usd = source / original["parameters"]["usd_path"]
    stage = Usd.Stage.Open(str(source_usd))
    vertices = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0))
        vertices.append(points @ matrix[:3, :3] + matrix[3, :3])
    if not vertices:
        raise ValueError(f"No visible mesh to measure: {source_usd}")
    points = np.unique(np.concatenate(vertices), axis=0)
    points = points[ConvexHull(points).vertices]
    # A convex carton cavity contains the complete source mesh exactly when it
    # contains its convex hull. Preserve source floating-point coordinates.
    np.savez_compressed(target / "containment.npz", vertices=points)
    output = Usd.Stage.CreateNew(str(target / "asset.usd"))
    UsdGeom.SetStageUpAxis(output, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(output, 1)
    model = UsdGeom.Xform.Define(output, "/Model")
    output.SetDefaultPrim(model.GetPrim())
    model.GetPrim().GetReferences().AddReference(
        os.path.relpath(source_usd, target).replace("\\", "/"), stage.GetDefaultPrim().GetPath()
    )
    output.GetRootLayer().Save()
    parameters = copy.deepcopy(original)
    parameters["parameters"].update(usd_path="asset.usd", containment_geometry="containment.npz")
    (target / "parameters.yaml").write_text(yaml.safe_dump(parameters, sort_keys=False))
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    metadata.setdefault(
        "visual",
        {
            "source_bundle": os.path.relpath(source, target).replace("\\", "/"),
            "description": "Unchanged source meshes, materials and textures",
        },
    )
    metadata.setdefault(
        "active",
        {
            "functions": [],
            "validation": "not_checked",
            "note": "No active functions declared by the source; measurement-only derivative",
        },
    )
    metadata.setdefault("passive", {})["containment"] = {
        "vertices": "containment.npz",
        "frame": "asset root",
        "method": "Exact convex hull of visible source meshes in authored asset coordinates",
    }
    write_json(target / "metadata.json", metadata)
    prior = json.loads((source / "asset.json").read_text(encoding="utf-8"))
    family = source.parents[2].name
    write_json(
        target / "asset.json",
        {
            "asset_id": f"{family}_{variant}",
            "version": 1,
            "category": source.parents[3].name,
            "family": family,
            "variant": variant,
            "units": "m_kg_s",
            "usd": "asset.usd",
            "parameters": "parameters.yaml",
            "metadata": "metadata.json",
            "files": [
                "asset.json",
                "asset.usd",
                "parameters.yaml",
                "metadata.json",
                "containment.npz",
            ],
            "provenance": {
                "source_bundle": os.path.relpath(source, target).replace("\\", "/"),
                "source": prior.get("provenance", prior.get("source", {})),
                "license": prior.get(
                    "license", prior.get("provenance", {}).get("license", "See source notices")
                ),
                "adaptation": "USD reference only; geometry, transforms, mass, collisions and materials unchanged. Added containment measurement.",
                "builder": "scripts.build_assets.build_track_packing_geometry",
            },
            "provenance_dependencies": [
                os.path.relpath(source / name, target).replace("\\", "/")
                for name in prior.get("files", ())
                if name.lower().endswith((".json", ".yaml", ".txt", ".md"))
            ],
            "runtime_dependencies": prior.get("runtime_dependencies", []),
            "acceptance": dict.fromkeys(
                ("collision_overlay", "functions", "robot_video"), "not_checked"
            ),
        },
    )
    refresh_dependencies(target / "asset.json")
    return target


def source_recipes(config):
    found = set()

    def walk(value):
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str) and value.endswith("parameters.yaml"):
            if (
                "models/objects/" in value or "models/containers/" in value
            ) and "/storage_box/" not in value:
                found.add(value)

    walk(yaml.safe_load(config.read_text(encoding="utf-8")))
    return sorted((config.parent / p).absolute() for p in found)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--task-config", type=Path, required=True)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    targets = [build_one(args.asset_root, p) for p in source_recipes(args.task_config)]
    if args.register:
        from rbench.env.scene.assets import AssetLibrary
        from scripts.build_assets.package import register

        library = AssetLibrary(args.asset_root)
        for target in targets:
            relative = target.resolve().relative_to(library.root).as_posix()
            register(library, relative, library.verify_bundle(target))
    print(f"Measured {len(targets)} source assets; source meshes and physics unchanged")
