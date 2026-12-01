"""Adapt the selected LabUtopia HeatingPlate without changing its visual source."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml
from pxr import Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "assets/models/laboratory/heating_plate/variants/labutopia/v1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", type=Path, required=True, help="Downloaded Instruments/HeatingPlate directory"
    )
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    shutil.copytree(args.source, DEST / "source", dirs_exist_ok=True)
    original = Usd.Stage.Open(str(DEST / "source/HeatingPlate.usd"))
    cache = UsdGeom.BBoxCache(0, ["default", "render", "proxy"], False, True)
    bounds = cache.ComputeWorldBound(original.GetDefaultPrim()).ComputeAlignedRange()
    unit = UsdGeom.GetStageMetersPerUnit(original)
    bottom = bounds.GetMin()[2] * unit
    top = bounds.GetMax()[2] * unit - bottom
    surface = cache.ComputeWorldBound(
        original.GetPrimAtPath("/World/group_002/group_001/mesh_001")
    ).ComputeAlignedRange()
    center = [(surface.GetMin()[i] + surface.GetMax()[i]) * 0.5 * unit for i in (0, 1)]
    stage = Usd.Stage.CreateNew(str(DEST / "asset.usda"))
    model = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(model.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    body = UsdPhysics.RigidBodyAPI.Apply(model.GetPrim())
    body.CreateKinematicEnabledAttr(True)
    source = UsdGeom.Xform.Define(stage, "/Model/Source")
    source.GetPrim().GetReferences().AddReference("source/HeatingPlate.usd")
    source.AddTranslateOp().Set((0, 0, -bottom))
    source.AddScaleOp().Set((unit, unit, unit))
    collision_paths = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
            collision_paths.append(str(prim.GetPath()))
    stage.GetRootLayer().Save()
    params = {
        "half_size": [
            (bounds.GetMax()[0] - bounds.GetMin()[0]) * unit * 0.5,
            (bounds.GetMax()[1] - bounds.GetMin()[1]) * unit * 0.5,
            top * 0.5,
        ],
        "usd_path": "asset.usda",
        "contact_target": True,
        "support_height_m": top,
        "physics_material": {"static_friction": 0.7, "dynamic_friction": 0.5, "restitution": 0},
    }
    (DEST / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/cuboid", "parameters": params}, sort_keys=False)
    )
    meta = {
        "physics": {
            "role": "static kinematic fixture",
            "collision": "Original mesh triangles; no convex hull enclosing controls",
            "collision_paths": collision_paths,
        },
        "visual": {"source": "LabUtopia HeatingPlate original MDL/textures"},
        "geometry": {
            "units": "m",
            "source_units": "cm",
            "half_size_m": list(params["half_size"]),
            "hot_surface_center_local_m": [*center, top],
        },
        "active": {},
        "passive": {
            "hot_surface": {
                "position_m": [*center, top],
                "radius_m": 0.065,
                "consumer": "thermal process heating contact region",
            }
        },
        "limitations": [
            "Source controls are static geometry, not operable joints.",
            "Original panel is a texture, not a calibrated measured temperature.",
            "Heating uses benchmark reduced thermal dynamics, not thermal PDE/CFD.",
            "Source MDL references missing Texture_033.JPG and Texture_030.JPG; original URLs return 404. Native appearance is not full material acceptance.",
        ],
    }
    (DEST / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    source_url = "https://huggingface.co/datasets/Ruinwalker/LabUtopia-Dataset/tree/e622f0ec8123c9098d913ea56a4116fd83a29662/Instruments/HeatingPlate"
    manifest = {
        "schema": "rbench.asset.v2",
        "asset_id": "labutopia_heating_plate",
        "family": "heating_plate",
        "variant": "labutopia",
        "version": 1,
        "usd": "asset.usda",
        "provenance": {
            "source": source_url,
            "revision": "e622f0ec8123c9098d913ea56a4116fd83a29662",
            "license": "CC-BY-NC-4.0",
            "author": "LabUtopia dataset contributors / Ruinwalker",
            "author_script": "scripts/build_assets/labutopia_hotplate.py",
            "changes": "Centimetres to metres; base placed at z=0; static original-mesh triangle collision.",
        },
        "source_sha256": {
            str(p.relative_to(DEST / "source")): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (DEST / "source").rglob("*")
            if p.is_file()
        },
    }
    (DEST / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (DEST / "LICENSE.txt").write_text(
        "# LabUtopia source asset\n\nCC BY-NC 4.0 (noncommercial), as declared by the source dataset. Original visual mesh/MDL/textures retain that license; not Apache/MIT relicensed.\n\nSource: "
        + source_url
        + "\n\nLicense: https://creativecommons.org/licenses/by-nc/4.0/\n\nChanges: centimetre-to-metre conversion, origin normalization, static triangle collision; original appearance retained.\n"
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
