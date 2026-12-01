"""Reuse approved Aullwen trays and three existing product samples for task52."""

import json
import os
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "assets/selected_user_work/assembly/assets/models"


def manifest(dest, identity, params, provenance):
    (dest / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/cube", "parameters": params}, sort_keys=False)
    )
    meta = {
        "physics": {"mode": "rigid-body contact"},
        "provenance": provenance,
        "passive": {
            "grasp": {
                "frame": "Model",
                "position_m": params.get("grasp_local_offset_m"),
                "consumer": "grasp skill",
            },
            "support": {"consumer": "order contact-pair predicates"},
        },
        "acceptance": "pending native verification",
    }
    (dest / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (dest / "asset.json").write_text(
        json.dumps(
            {
                "asset_id": identity,
                "version": 1,
                "usd": "asset.usda",
                "parameters": "parameters.yaml",
                "metadata": "metadata.json",
                "provenance": provenance,
            },
            indent=2,
        )
        + "\n"
    )
    (dest / "SOURCE.md").write_text(
        "# Reused task52 asset\n\nSource: `"
        + provenance["source"]
        + "`. Original source attribution/license is retained there. Changes: "
        + provenance["changes"]
        + ". Reproduce with `python -m scripts.build_assets.order_samples`.\n"
    )


def main():
    tray = BASE / "open_assets_task45_46/nest_carrier_belt/v1"
    for variant, static in [("aullwen_blue", False), ("aullwen_return", True)]:
        dest = BASE / f"containers/order_carrier/variants/{variant}/v1"
        dest.mkdir(parents=True, exist_ok=True)
        stage = Usd.Stage.CreateNew(str(dest / "asset.usda"))
        root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
        stage.SetDefaultPrim(root)
        root.GetReferences().AddReference(os.path.relpath(tray / "asset.usd", dest))
        UsdPhysics.RigidBodyAPI(root).CreateKinematicEnabledAttr(static)
        stage.GetRootLayer().Save()
        p = yaml.safe_load((tray / "parameters.yaml").read_text())["parameters"]
        p["usd_path"] = "asset.usda"
        if static:
            p.pop("support_contacts")
            p["contact_target"] = True
        manifest(
            dest,
            "order_carrier_" + variant,
            p,
            {
                "source": str(tray.relative_to(BASE)),
                "author_script": "scripts/build_assets/order_samples.py",
                "license": "CC BY 4.0 / Aullwen",
                "changes": "Independent reference of validated 230x152x25mm tray; fixed return station"
                if static
                else "Independent reference of validated 230x152x25mm free tray; no geometry changes",
            },
        )
    specs = [
        (
            "carton_a",
            "objects/shipping_carton/variants/polyprops_kraft_red/v1",
            [0.03, 0.03, 0.03],
            0.07,
            0.045,
        ),
        (
            "spray_b",
            "objects/spray_can/variants/robodojo_00000_horizontal/v1",
            [0.024687665, 0.024687665, 0.068993727],
            0.32,
            0.045,
        ),
        (
            "bottle_c",
            "open_assets_task45_46/distractor_bottle_00005/v2",
            [0.03125, 0.03125, 0.087],
            0.12,
            0.065,
        ),
    ]
    for name, rel, half, mass, grasp in specs:
        source = BASE / rel
        dest = BASE / f"objects/order_sample/variants/{name}/v1"
        dest.mkdir(parents=True, exist_ok=True)
        stage = Usd.Stage.CreateNew(str(dest / "asset.usda"))
        root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
        stage.SetDefaultPrim(root)
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, "Z")
        content = UsdGeom.Xform.Define(stage, "/Model/Content")
        content.GetPrim().GetReferences().AddReference(os.path.relpath(source / "asset.usd", dest))
        for prim in list(stage.Traverse()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
            if prim.HasAPI(UsdPhysics.MassAPI):
                prim.RemoveAPI(UsdPhysics.MassAPI)
        if name == "bottle_c":
            content.ClearXformOpOrder()
            content.AddTranslateOp(opSuffix="center").Set(Gf.Vec3d(0, 0, -0.087))
        elif name == "spray_b":
            content.ClearXformOpOrder()
            content.AddRotateYOp(opSuffix="upright").Set(-90)
        UsdPhysics.RigidBodyAPI.Apply(root)
        m = UsdPhysics.MassAPI.Apply(root)
        m.CreateMassAttr(mass)
        # Preserve source inertial properties, transforming the bottle COM and principal axes.
        original = Usd.Stage.Open(str(source / "asset.usd"))
        for attr in ["diagonalInertia", "centerOfMass", "principalAxes"]:
            val = original.GetDefaultPrim().GetAttribute("physics:" + attr).Get()
            if val is None:
                continue
            if name == "bottle_c" and attr == "centerOfMass":
                val = Gf.Vec3f(float(val[0]), float(val[1]), float(val[2]) - 0.087)
            if name == "spray_b" and attr == "centerOfMass":
                val = Gf.Vec3f(-float(val[2]), float(val[1]), float(val[0]))
            if name == "spray_b" and attr == "principalAxes":
                val = Gf.Quatf(0.70710678, Gf.Vec3f(0, -0.70710678, 0)) * val
            root.CreateAttribute(
                "physics:" + attr,
                original.GetDefaultPrim().GetAttribute("physics:" + attr).GetTypeName(),
            ).Set(val)
        stage.GetRootLayer().Save()
        p = {
            "usd_path": "asset.usda",
            "half_size": half,
            "mass_kg": mass,
            "collider_contacts": True,
            "robot_contact": True,
            "support_contacts": ["carrier0", "carrier1", "carrier2"],
            "grasp_local_offset_m": [0, 0, grasp],
            "grasp_offset_m": grasp,
            "place_offset_m": grasp,
            "physics_material": {
                "static_friction": 0.7,
                "dynamic_friction": 0.55,
                "restitution": 0,
            },
        }
        manifest(
            dest,
            "order_sample_" + name,
            p,
            {
                "source": rel,
                "author_script": "scripts/build_assets/order_samples.py",
                "changes": "Original appearance and collision reused; geometric-center upright bottle datum; COM translated consistently"
                if name == "bottle_c"
                else "Original appearance, size, collision and mass reused; spray can rotated upright with matching inertial frame; task-only contact metadata",
            },
        )


if __name__ == "__main__":
    main()
