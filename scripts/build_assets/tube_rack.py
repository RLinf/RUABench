"""Derive a 24 mm guide-hole rack from the existing five-hole wooden asset."""

import json
from pathlib import Path

import yaml
from pxr import Usd, UsdGeom, UsdPhysics

from scripts.build_assets.package import refresh_dependencies


def main():
    root = Path(__file__).resolve().parents[2]
    base = root / "assets/models/tools/stirring_stand/variants"
    out = base / "task18_tube_24mm/v1"
    out.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out / "asset.usda"))
    model = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(model.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    body = UsdGeom.Xform.Define(stage, "/Model/rack")
    body.GetPrim().GetReferences().AddReference("../../wooden_five_hole/v1/asset.usd")
    body.AddScaleOp().Set((1.5, 1.5, 1.0))
    # Named support sensors filter the entity root, so keep one kinematic body
    # there instead of an inherited nested body at /rack.
    body.GetPrim().RemoveAPI(UsdPhysics.RigidBodyAPI)
    body.GetPrim().RemoveAPI(UsdPhysics.MassAPI)
    UsdPhysics.RigidBodyAPI.Apply(model.GetPrim()).CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(model.GetPrim()).CreateMassAttr(1.0)
    stage.GetRootLayer().Save()
    params = {
        "asset_id": "template/cuboid",
        "parameters": {
            "usd_path": "asset.usda",
            "half_size": [0.195, 0.06, 0.07],
            "support_height_m": 0.026,
            "contact_target": True,
        },
    }
    (out / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    metadata = {
        "source": {"reuse": "wooden_five_hole/v1", "license": "Apache-2.0"},
        "geometry": {
            "units": "m",
            "guide_hole_diameter_m": 0.024,
            "tube_diameter_m": 0.01894674,
            "tip_support_z_m": 0.026,
            "modification": "XY scale 1.5; original solid guide sectors and textures retained.",
        },
        "physics": {
            "role": "static",
            "collision": "Inherited individual convex guide sectors, base and sides",
        },
        "passive": {
            "tube_parking": {
                "frame": "asset",
                "position_m": [0, 0, 0.10250681934],
                "consumer": "thermal process dest1 placement and real-support delivery predicate",
            }
        },
        "limitations": [
            "Cooling remains task19 reduced cold-station model; wood is not claimed to refrigerate the sample.",
            "New tube fit and insertion require their own physical acceptance; old rod success is not inherited.",
        ],
        "author_script": "scripts/build_assets/tube_rack.py",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (out / "asset.json").write_text(
        json.dumps(
            {
                "asset_id": "task18_tube_rack",
                "version": 1,
                "usd": "asset.usda",
                "parameters": "parameters.yaml",
                "metadata": "metadata.json",
                "license": "Apache-2.0",
                "author_script": "scripts/build_assets/tube_rack.py",
            },
            indent=2,
        )
        + "\n"
    )
    refresh_dependencies(out / "asset.json")
    print(out)


if __name__ == "__main__":
    main()
