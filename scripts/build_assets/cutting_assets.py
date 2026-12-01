"""Package the approved task45 source meshes with real collision and contact metadata."""

import argparse
import json
import shutil
from pathlib import Path

import yaml
from pxr import Usd, UsdGeom, UsdPhysics

CATALOG = {
    "banana_left": ("objects/banana/variants/robocasa_two_piece_left/v1", 0.06),
    "banana_right": ("objects/banana/variants/robocasa_two_piece_right/v1", 0.06),
    "knife": ("tools/knife/variants/robocasa_22_upright/v1", 0.12),
    "board": ("fixtures/cutting_board/variants/robocasa_0/v1", 1.0),
    "apple": ("objects/apple/variants/robocasa_1/v1", 0.1),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    index = {}
    for name, (relative, mass) in CATALOG.items():
        source = args.geometry / name
        data = json.loads((source / "geometry.json").read_text())
        dest = root / "assets/models" / relative
        dest.mkdir(parents=True, exist_ok=True)
        for path in source.iterdir():
            if path.is_dir():
                shutil.copytree(path, dest / path.name, dirs_exist_ok=True)
            elif path.name != "geometry.json":
                shutil.copy2(path, dest / path.name)
        stage = Usd.Stage.CreateNew(str(dest / "asset.usda"))
        model = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
        stage.SetDefaultPrim(model)
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        model.GetReferences().AddReference("geometry.usda")
        if name == "board":
            UsdPhysics.RigidBodyAPI.Apply(model).CreateKinematicEnabledAttr(True)
        if name != "board":
            UsdPhysics.RigidBodyAPI.Apply(model)
            UsdPhysics.MassAPI.Apply(model).CreateMassAttr(mass)
        colliders = []
        blade = []
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh) and str(prim.GetPath()).startswith("/Model/Collision"):
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
                UsdGeom.Imageable(prim).MakeInvisible()
                colliders.append(str(prim.GetPath()).removeprefix("/Model/"))
                if name == "knife" and "Collision_0_" in str(prim.GetPath()):
                    blade.append(colliders[-1])
        if not colliders:
            raise ValueError(name + " missing source colliders")
        stage.GetRootLayer().Save()
        params = {
            "usd_path": "asset.usda",
            "half_size": data["half_size"],
            "mass_kg": mass,
            "collider_contacts": True,
            "robot_contact": True,
            "physics_material": {
                "static_friction": 0.7,
                "dynamic_friction": 0.55,
                "restitution": 0,
            },
        }
        active = {}
        passive = {}
        if name.startswith("banana"):
            offset = data["whole_center_offset_m"]
            params["whole_center_offset_m"] = offset
            params["seam_local_m"] = [-offset[0], 0.0365 - offset[1], -offset[2]]
            params["grasp_local_offset_m"] = [0, 0.0148 if name.endswith("left") else -0.0022, 0]
            passive = {
                "functional": {
                    "cut_seam": {
                        "frame": [[*params["seam_local_m"], 1, 0, 0, 0]],
                        "normal": [1, 0, 0],
                        "description": "Pre-cut seam, physically fixed to sibling until real knife-edge contact release",
                    }
                }
            }
        elif name == "knife":
            params["grasp_local_offset_m"] = [-0.065, 0, 0.008]
            params["blade_colliders"] = blade
            params["blade_contact_local_m"] = [0.04, 0, -0.014]
            active = {
                "functional": {
                    "handle_grasp": {"frame": [[-0.065, 0, 0.008, 1, 0, 0, 0]]},
                    "blade_edge": {"frame": [[0.04, 0, -0.014, 1, 0, 0, 0]], "colliders": blade},
                }
            }
        elif name == "board":
            params["support_height_m"] = data["half_size"][2]
            params["contact_target"] = True
        (dest / "parameters.yaml").write_text(
            yaml.safe_dump({"asset_id": "template/cube", "parameters": params}, sort_keys=False)
        )
        provenance = {
            "source": "https://github.com/robocasa/robocasa",
            "source_path": "assets/objects/objaverse/" + data["source_category"],
            "license": "CC-BY-4.0 (RoboCasa assets distribution)",
            "original_creator": "Not supplied by downloaded RoboCasa object folder; retain upstream attribution requirements",
            "author_scripts": [
                "scripts/build_assets/cutting_meshes.py",
                "scripts/build_assets/cutting_assets.py",
            ],
            "changes": data["scope"],
        }
        metadata = {
            "geometry": {"units": "m", "half_size": data["half_size"]},
            "physics": {
                "colliders": colliders,
                "mass_kg": mass,
                "kind": "static" if name == "board" else "rigid",
            },
            "visual": {"source_materials": True},
            "active": active,
            "passive": passive,
            "provenance": provenance,
        }
        (dest / "metadata.json").write_text(json.dumps(metadata, indent=2))
        (dest / "asset.json").write_text(
            json.dumps(
                {
                    "asset_id": name + "_task45",
                    "version": 1,
                    "usd": "asset.usda",
                    "parameters": "parameters.yaml",
                    "metadata": "metadata.json",
                    "provenance": provenance,
                },
                indent=2,
            )
        )
        index[name] = relative
    print(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
