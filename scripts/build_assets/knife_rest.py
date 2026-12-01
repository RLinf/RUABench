"""Add matching convex collision to the authored physical wooden knife cradle."""

import argparse
import json
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics


def build_flat():
    root = Path(__file__).resolve().parents[2]
    dest = root / "assets/models/containers/utensil_rest/variants/knife_flat_cradle/v1"
    stage = Usd.Stage.CreateNew(str(dest / "asset.usda"))
    model = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(model)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    model.GetReferences().AddReference("geometry.usda")
    UsdPhysics.RigidBodyAPI.Apply(model).CreateKinematicEnabledAttr(True)
    colliders = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh) and str(prim.GetPath()).startswith("/Model/Collision"):
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            UsdGeom.Imageable(prim).MakeInvisible()
            colliders.append(str(prim.GetPath()))
    assert len(colliders) == 7
    stage.GetRootLayer().Save()
    design = json.loads((dest / "design.json").read_text())
    (dest / "parameters.yaml").write_text(
        yaml.safe_dump(
            {
                "asset_id": "template/cube",
                "parameters": {
                    "usd_path": "asset.usda",
                    "half_size": [0.11, 0.04, 0.083],
                    "support_height_m": 0.075,
                    "contact_target": True,
                },
            },
            sort_keys=False,
        )
    )
    (dest / "metadata.json").write_text(
        json.dumps(
            {
                "geometry": design,
                "physics": {"kind": "static", "colliders": colliders},
                "passive": {
                    "functional": {
                        "support_rest": {
                            "frame": [[-0.095, 0, 0.075, 1, 0, 0, 0], [0.065, 0, 0.075, 1, 0, 0, 0]]
                        }
                    }
                },
                "provenance": {
                    "wood_source": design["wood_source"],
                    "wood_author": design["wood_author"],
                    "wood_license": design["wood_license"],
                    "author_scripts": [
                        "scripts/build_assets/knife_rest_meshes.py",
                        "scripts/build_assets/knife_rest.py",
                    ],
                },
            },
            indent=2,
        )
    )
    (dest / "asset.json").write_text(
        json.dumps(
            {
                "asset_id": "knife_flat_cradle",
                "version": 1,
                "usd": "asset.usda",
                "parameters": "parameters.yaml",
                "metadata": "metadata.json",
            },
            indent=2,
        )
    )


def build_upright():
    repo = Path(__file__).resolve().parents[2]
    base = repo / "assets/models/containers/utensil_rest/variants"
    out = base / "knife_upright_cradle/v3"
    out.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out / "asset.usda"))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    root.GetReferences().AddReference("../../knife_flat_cradle/v1/asset.usda")
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    for i, x in enumerate([-0.095, 0.065]):
        for j, y in enumerate([-0.017, 0.017] if i == 0 else [-0.009, 0.009]):
            cube = UsdGeom.Cube.Define(stage, f"/Model/UprightGuide{i}_{j}")
            cube.CreateSizeAttr(1)
            cube.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.0795 if i == 0 else 0.088))
            cube.AddScaleOp().Set(Gf.Vec3f(0.012, 0.010, 0.009 if i == 0 else 0.026))
            cube.CreateDisplayColorAttr([(0.16, 0.07, 0.025)])
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.GetRootLayer().Save()
    params = yaml.safe_load((base / "knife_flat_cradle/v1/parameters.yaml").read_text())
    params["parameters"]["half_size"] = [0.11, 0.04, 0.101]
    (out / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "physics": {
                    "kind": "static",
                    "parameters_source": "parameters.yaml",
                    "colliders": "Original cradle plus two 12x10x9 mm handle guides and two 12x10x26 mm blade guides",
                },
                "visual": {"usd": "asset.usda"},
                "geometry": {
                    "units": "m",
                    "up_axis": "Z",
                    "blade_slot_width_m": 0.008,
                    "handle_slot_width_m": 0.024,
                },
                "active": {"functions": ["support_upright_knife"]},
                "passive": {},
                "provenance": {
                    "source": "../../knife_flat_cradle/v1",
                    "author_script": "scripts/build_assets/knife_rest.py",
                    "changes": "Original layout/wooden cradle retained with physical upright blade guides.",
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upright", action="store_true", help="add upright guides to the prepared flat cradle"
    )
    (build_upright if parser.parse_args().upright else build_flat)()
