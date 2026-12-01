"""Make a graspable receiver from the existing ArtVIP open laboratory cup."""

import argparse
import json
import math
import os
import shutil
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from scripts.build_assets.package import refresh_dependencies, write_json


def build(root):
    root = Path(root)
    source = root / "models/tools/beaker/variants/artvip_straight/v1"
    target = root / "models/containers/laboratory_receiver/variants/artvip_clear_63mm/v1"
    target.mkdir(parents=True, exist_ok=False)
    scale = 0.75
    radius, inner, height, floor = (v * scale for v in (0.041875, 0.040, 0.1275, 0.004))
    stage = Usd.Stage.CreateNew(str(target / "asset.usd"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    model = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(model.GetPrim())
    reference = os.path.relpath(source / "asset.usd", target).replace("\\", "/")
    model.GetPrim().GetReferences().AddReference(reference, "/Model")
    UsdPhysics.RigidBodyAPI.Apply(model.GetPrim()).CreateKinematicEnabledAttr(False)
    UsdPhysics.MassAPI.Apply(model.GetPrim()).CreateMassAttr(0.12 * scale**3)
    # Keep the source wall and its 64 open annular colliders. The old mixing
    # visuals contain grains and coloured solution; receivers start empty.
    for prim in tuple(model.GetPrim().GetChildren()):
        if prim.GetName().startswith(("liquid_", "grain_")) or prim.GetName() == "floor":
            stage.OverridePrim(prim.GetPath()).SetActive(False)
        elif UsdGeom.Xformable(prim):
            transform = UsdGeom.Xformable(prim)
            matrix = transform.GetLocalTransformation()
            transform.ClearXformOpOrder()
            transform.AddTransformOp(opSuffix="receiver_size").Set(
                matrix * Gf.Matrix4d().SetScale(Gf.Vec3d(scale))
            )
    bottom = UsdGeom.Xform.Define(stage, "/Model/collision_floor")
    bottom.GetPrim().GetReferences().AddReference(reference, "/Model/floor")
    matrix = bottom.GetLocalTransformation()
    bottom.ClearXformOpOrder()
    bottom.AddTransformOp(opSuffix="receiver_size").Set(
        matrix * Gf.Matrix4d().SetScale(Gf.Vec3d(scale))
    )
    liquid = UsdGeom.Xform.Define(stage, "/Model/liquid")
    liquid.AddTranslateOp().Set(Gf.Vec3d(0, 0, floor + 0.00005))
    cylinder = UsdGeom.Cylinder.Define(stage, "/Model/liquid/geometry")
    cylinder.CreateRadiusAttr(inner)
    cylinder.CreateHeightAttr(0.0001)
    cylinder.CreateAxisAttr("Z")
    material = UsdShade.Material.Define(stage, "/Model/liquid/ReceiverLiquid")
    shader = UsdShade.Shader.Define(stage, "/Model/liquid/ReceiverLiquid/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.5, 0.75, 0.85))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.15)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(cylinder.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    vessel = {
        "shape": "cylinder",
        "inner_radius_m": inner,
        "floor_m": floor,
        "rim_m": height,
        "section_area_m2": math.pi * inner**2,
    }
    parameters = {
        "half_size": [radius, radius, height / 2],
        "mass_kg": 0.12 * scale**3,
        "kinematic": False,
        "support_height_m": floor,
        "grasp_local_offset_m": [0, 0, 0.075],
        "grasp_offset_m": 0.075,
        "place_offset_m": 0.075,
        "liquid_vessel": vessel,
        "parts": [
            {
                "name": "collision_floor",
                "half_size": [radius, radius, floor / 2],
                "position": [0, 0, floor / 2],
                "shape": "cylinder",
            },
            {
                "name": "liquid",
                "half_size": [inner, inner, 0.00005],
                "position": [0, 0, floor + 0.00005],
                "shape": "cylinder",
                "collision": False,
            },
        ],
        "usd_path": "asset.usd",
    }
    (target / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/compound", "parameters": parameters}, sort_keys=False)
    )
    provenance = json.loads((source / "metadata.json").read_text())["source"]
    provenance["adaptation"] = (
        "Uniform scale 0.75 of the existing ArtVIP cup wall, floor and colliders; "
        "dynamic receiver, source mixing visuals hidden, noncolliding level display added."
    )
    write_json(
        target / "metadata.json",
        {
            "geometry": {"units": "m", "bbox_m": [2 * radius, 2 * radius, height]},
            "physics": {
                "rigid_bodies": ["/Model"],
                "joints": [],
                "collision": "source open annulus and floor",
            },
            "visual": {
                "source": "ArtVIP straight laboratory cup",
                "material": "Inherited source glass; wall binding restored in version 2",
                "liquid_display": "Noncolliding level surface driven by the task",
            },
            "active": {"functions": ["grasp", "receive_liquid"], "validation": "not_checked"},
            "passive": {
                "interior": vessel,
                "functional": {
                    "grasp": {
                        "base_link": "/Model",
                        "frame": [[0, 0, 0.075, 1, 0, 0, 0]],
                    }
                },
            },
            "source": provenance,
        },
    )
    (target / "SOURCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
    shutil.copyfile(
        root / "shared/burette_provenance/v1/LICENSE.Apache-2.0", target / "LICENSE.txt"
    )
    write_json(
        target / "asset.json",
        {
            "asset_id": "laboratory_receiver_artvip_clear_63mm",
            "version": 1,
            "category": "containers",
            "family": "laboratory_receiver",
            "variant": "artvip_clear_63mm",
            "units": "m_kg_s",
            "usd": "asset.usd",
            "parameters": "parameters.yaml",
            "metadata": "metadata.json",
            "license": "Apache-2.0",
            "license_file": "LICENSE.txt",
            "source": "SOURCE.json",
            "provenance": provenance,
            "author_script": "scripts/build_assets/build_composed_receiver.py",
            "acceptance": dict.fromkeys(
                ("collision_overlay", "functions", "robot_video"), "not_checked"
            ),
            "files": [
                "asset.json",
                "asset.usd",
                "parameters.yaml",
                "metadata.json",
                "SOURCE.json",
                "LICENSE.txt",
            ],
            "dependencies": [os.path.relpath(source / "asset.usd", target).replace("\\", "/")],
            "provenance_dependencies": [
                os.path.relpath(source / name, target).replace("\\", "/")
                for name in (
                    "asset.json",
                    "metadata.json",
                    "parameters.yaml",
                    "source/provenance.json",
                    "source/ArtVIP-dataset-card.md",
                )
            ]
            + [
                os.path.relpath(
                    root / "shared/burette_provenance/v1/LICENSE.Apache-2.0", target
                ).replace("\\", "/")
            ],
        },
    )
    refresh_dependencies(target / "asset.json")
    return target


def build_glass_binding(root):
    """Preserve the source glass on the active wall in receiver version 2."""
    source = Path(root) / "models/containers/laboratory_receiver/variants/artvip_clear_63mm/v1"
    target = source.parent / "v2"
    target.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.CreateNew(str(target / "asset.usd"))
    model = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(model.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    model.GetPrim().GetReferences().AddReference("../v1/asset.usd", "/Model")
    material = UsdShade.Material(stage.GetPrimAtPath("/Model/collision_floor/Material"))
    if not material:
        raise ValueError("Source receiver has no floor glass material")
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/Model/wall")).Bind(material)
    stage.GetRootLayer().Save()
    for name in ("parameters.yaml", "metadata.json", "SOURCE.json", "LICENSE.txt"):
        shutil.copy2(source / name, target / name)
    meta = json.loads((source / "asset.json").read_text())
    meta.update(
        asset_id="laboratory_receiver_artvip_clear_63mm_v2",
        version=2,
        author_script="scripts/build_assets/build_composed_receiver.py",
    )
    meta["acceptance"] = dict.fromkeys(
        ("collision_overlay", "functions", "robot_video"), "not_checked"
    )
    write_json(target / "asset.json", meta)
    refresh_dependencies(target / "asset.json")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--through-version", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    packages = [build(args.asset_root)]
    if args.through_version >= 2:
        packages.append(build_glass_binding(args.asset_root))
    if args.through_version >= 3:
        from scripts.build_assets.build_composed_receiver_floor import build as build_floor

        packages.append(build_floor(args.asset_root))
    if args.register:
        from rbench.env.scene.assets import AssetLibrary
        from scripts.build_assets.package import register

        library = AssetLibrary(args.asset_root)
        for package in packages:
            register(
                library,
                package.resolve().relative_to(library.root).as_posix(),
                library.verify_bundle(package),
            )
    print(packages[-1])
