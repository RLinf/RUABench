"""Adapt the approved ArtVIP cabinet to the existing passive Slider interface.

Retains source visual meshes, materials and convex collision meshes. Each drawer
is a separate passive mechanism; no timed or motor-driven drawer animation.
Run with a Python environment providing pxr and PyYAML.
"""

import argparse
import json
import os
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT / "assets/models/furniture/three_drawer_cabinet"
SOURCE = FAMILY / "variants/artvip_original_bay/v1/asset.usda"
OUT = FAMILY / "variants/artvip_passive_sliders/v1"
# Source-space interior-floor centres; floor height measured from original board.
DRAWERS = {
    "bottom": ("E_drawer_29", 0.1002583),
    "middle": ("E_drawer_22", 0.2847583),
    "top": ("E_drawer_1", 0.4702583),
}


def source_part(stage, path, keep, centre):
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    prim.GetReferences().AddReference(os.path.relpath(SOURCE, OUT))
    UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*(-v for v in centre)))
    for child in list(prim.GetChildren()):
        if child.GetName().startswith("E_") and child.GetName() != keep:
            child.SetActive(False)
    for item in list(Usd.PrimRange(prim)):
        if item.IsA(UsdPhysics.Joint):
            item.SetActive(False)
        for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.ArticulationRootAPI, UsdPhysics.MassAPI):
            if item.HasAPI(api):
                item.RemoveAPI(api)
    return prim


def stage_for(name):
    path = OUT / (name + ".usda")
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    return stage


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--damping", type=float, default=100.0)
    parser.add_argument("--version", type=int, default=1)
    args = parser.parse_args()
    if args.damping < 0 or args.version < 1:
        parser.error("Damping must be nonnegative and version positive")
    OUT = OUT.parent / f"v{args.version}"
    OUT.mkdir(parents=True, exist_ok=True)
    stage = stage_for("housing")
    source_part(stage, "/Model/Source", "E_body_8", (-0.65, 0.21, 0.006716))
    stage.GetRootLayer().Save()
    (OUT / "housing.yaml").write_text(
        yaml.safe_dump(
            dict(
                asset_id="template/cube",
                parameters=dict(usd_path="housing.usda", half_size=[0.224, 0.318, 0.33]),
            ),
            sort_keys=False,
        )
    )
    metadata = dict(
        source="../../artvip_original_bay/v1",
        author_script=f"python -m scripts.build_assets.drawer_cabinet --damping {args.damping} --version {args.version}",
        passive_damping_ns_m=args.damping,
        status="integration_pending_physics_acceptance",
        drawers={},
    )
    for label, (body, floor) in DRAWERS.items():
        centre = (-0.66, 0.21, floor)
        stage = stage_for(label)
        moving = UsdGeom.Xform.Define(stage, "/Model/moving").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(moving)
        UsdPhysics.MassAPI.Apply(moving).CreateMassAttr(2.0)
        source_part(stage, "/Model/moving/Source", body, centre)
        joint = UsdPhysics.PrismaticJoint.Define(stage, "/Model/slide")
        joint.CreateBody1Rel().SetTargets(["/Model/moving"])
        joint.CreateAxisAttr("X")
        joint.CreateLocalPos0Attr(Gf.Vec3f(0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateLocalRot0Attr(Gf.Quatf(1))
        joint.CreateLocalRot1Attr(Gf.Quatf(1))
        joint.CreateLowerLimitAttr(0.0)
        joint.CreateUpperLimitAttr(0.3)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(args.damping)
        drive.CreateMaxForceAttr(25.0)
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateTargetVelocityAttr(0.0)
        stage.GetRootLayer().Save()
        params = dict(
            usd_path=label + ".usda",
            axis=[1, 0, 0],
            travel_m=0.3,
            mass_kg=2.0,
            half_size=[0.221, 0.296],
            support_height_m=0.0,
            handle_offset_m=[0.23636, -0.02001, 0.08415],
            joint_stiffness=0.0,
            joint_damping=args.damping,
            effort_limit_n=25.0,
            moving_parts=[
                dict(
                    name="source_envelope",
                    half_size=[0.221, 0.296, 0.0914],
                    position=[0, 0, 0.079],
                    color=[0.8, 0.75, 0.6],
                    visible=False,
                    collision=False,
                )
            ],
        )
        (OUT / (label + ".yaml")).write_text(
            yaml.safe_dump(dict(asset_id="template/slider", parameters=params), sort_keys=False)
        )
        metadata["drawers"][label] = dict(
            source_body=body,
            source_floor_center_m=centre,
            local_interior_half_size_m=[0.195, 0.265],
            local_handle_m=params["handle_offset_m"],
            consumer="Slider.get_state / HandleSkill / task26 drawer containment",
            physics="Original convex colliders retained; passive prismatic travel 0.3 m, mass 2 kg. Not yet accepted.",
        )
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (OUT / "SOURCE.md").write_text(
        "Derived from ../../artvip_original_bay/v1. Inherits its source and licence records.\n"
        "Original meshes, material paths and convex collision shapes are referenced, not regenerated.\n"
        "Changes: independent passive Slider wrappers, floor-centred frames, measured handle points; 2 kg moving mass.\n"
        "This integration requires physical and robot acceptance; no success is claimed by asset generation.\n"
    )
    manifest = dict(
        schema="rbench.asset.v2",
        asset_id="artvip_passive_three_drawer_bundle",
        version=args.version,
        metadata="metadata.json",
        status="integration_pending_physics_acceptance",
        files=[
            "housing.usda",
            "housing.yaml",
            "bottom.usda",
            "bottom.yaml",
            "middle.usda",
            "middle.yaml",
            "top.usda",
            "top.yaml",
            "SOURCE.md",
            "metadata.json",
        ],
        source="../../artvip_original_bay/v1/asset.json",
    )
    (OUT / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
