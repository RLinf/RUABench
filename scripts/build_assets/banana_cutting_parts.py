"""Derive a 209 mm banana, preserving source visual, collision and physical cut seam."""

import copy
import json
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[2]
SCALE = 1.35


def main():
    for side in ("left", "right"):
        family = ROOT / "assets/models/objects/banana/variants"
        source = family / f"robocasa_two_piece_{side}/v1"
        target = family / f"robocasa_large_two_piece_{side}/v1"
        target.mkdir(parents=True, exist_ok=True)
        data = yaml.safe_load((source / "parameters.yaml").read_text())
        parameters = data["parameters"]
        for key in ("half_size", "whole_center_offset_m", "seam_local_m", "grasp_local_offset_m"):
            parameters[key] = [value * SCALE for value in parameters[key]]
        if side == "left":
            parameters["grasp_local_offset_m"] = [0.025, 0.03, 0.0]
        else:
            parameters["grasp_local_offset_m"] = [0.025, -0.025, 0.0]
        parameters["mass_kg"] *= SCALE**3
        parameters["mesh_attachment_radius_m"] = 0.004 * SCALE
        parameters["usd_path"] = "asset.usda"
        stage = Usd.Stage.CreateNew(str(target / "asset.usda"))
        model = UsdGeom.Xform.Define(stage, "/Model")
        model.GetPrim().GetReferences().AddReference(
            f"../../robocasa_two_piece_{side}/v1/asset.usda"
        )
        model.AddScaleOp().Set(Gf.Vec3f(SCALE, SCALE, SCALE))
        stage.SetDefaultPrim(model.GetPrim())
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        mass = UsdPhysics.MassAPI.Apply(model.GetPrim())
        mass.CreateMassAttr(parameters["mass_kg"])
        # Zero inertia and automatic COM request PhysX integration of the scaled convex shapes.
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(float("-inf")))
        stage.GetRootLayer().Save()
        (target / "parameters.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
        metadata = json.loads((source / "metadata.json").read_text())
        metadata["geometry"]["half_size"] = parameters["half_size"]
        metadata["physics"]["mass_kg"] = parameters["mass_kg"]
        metadata["physics"]["inertia_policy"] = (
            "automatic from scaled native convex collision and explicit mass"
        )
        metadata["upstream_provenance"] = copy.deepcopy(metadata.get("provenance", {}))
        metadata["provenance"] = {
            "source": f"../../robocasa_two_piece_{side}/v1",
            "scale_xyz": [SCALE] * 3,
            "mass_kg": parameters["mass_kg"],
            "inertia": "PhysX integrates scaled native convex shapes and explicit density-preserving mass",
            "author_script": "scripts/build_assets/banana_cutting_parts.py",
        }
        for group in ("active", "passive"):
            for points in metadata.get(group, {}).values():
                if isinstance(points, dict):
                    for point in points.values():
                        if isinstance(point, dict):
                            for frame in point.get("frame", []):
                                frame[:3] = [v * SCALE for v in frame[:3]]
        metadata.setdefault("active", {}).setdefault("functional", {})["grasp"] = {
            "frame": [[*parameters["grasp_local_offset_m"], 1, 0, 0, 0]],
            "reference": "/Model",
            "consumer": "BaseObject grasp_position -> Manipulation grasp",
            "description": "Calibrated broad-body grasp points; right half uses a 90-degree hand yaw",
        }
        metadata["acceptance"] = {
            "collision_overlay": "pending",
            "functions": "pending",
            "robot_video": "Native W-U01 seed-0 success (large-banana-full09, 64.606 s); human review pending. See docs/source/development/asset-search-reports/task-45-expert-continuation.md.",
        }
        (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (target / "asset.json").write_text(
            json.dumps(
                {
                    "asset_id": f"banana_large_{side}_task45",
                    "version": 1,
                    "usd": "asset.usda",
                    "parameters": "parameters.yaml",
                    "metadata": "metadata.json",
                    "dependencies": [f"../../robocasa_two_piece_{side}/v1/asset.usda"],
                    "author_script": "scripts/build_assets/banana_cutting_parts.py",
                },
                indent=2,
            )
            + "\n"
        )
        print(side, parameters["half_size"], parameters["mass_kg"])


if __name__ == "__main__":
    main()
