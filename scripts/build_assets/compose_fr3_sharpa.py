"""Compose the genuine Isaac Sim FR3 arm with the pinned Sharpa Wave01 hand.

The source layers stay unmodified. The composition removes the stock parallel
gripper and attaches Wave01 to the FR3 flange using an explicit fixed joint.
Run after fetch_fr3_sharpa, using a Python environment with pxr installed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics


def compose(directory: Path) -> Path:
    output = directory / "FR3_Sharpa_right.usd"
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = stage.DefinePrim("/franka_sharpa_right", "Xform")
    root.GetReferences().AddReference("./official_fr3/fr3.usd", "/fr3")
    stage.SetDefaultPrim(root)
    # These bodies belong to the removed stock gripper. Joint8 is removed too:
    # the new fixed joint directly attaches the hand at link7's flange frame.
    for path in (
        "fr3_link7/fr3_joint8",
        "fr3_link8",
        "fr3_hand",
        "fr3_leftfinger",
        "fr3_rightfinger",
        "fr3_hand_tcp",
    ):
        stage.OverridePrim(root.GetPath().AppendPath(path)).SetActive(False)
    hand = stage.DefinePrim(root.GetPath().AppendChild("sharpa_hand"), "Xform")
    hand.GetReferences().AddReference(
        "./official_wave_01/right_sharpa_wave/right_sharpa_wave_with_flange/"
        "right_sharpa_wave_with_flange.usd"
    )
    stage.OverridePrim(hand.GetPath().AppendChild("root_joint")).SetActive(False)
    # User-selected v2 display mount: yaw -45 degrees and dorsal pitch -90.
    # This is the original RBench assembly, not a coaxial physical wrist.
    mount_rotation = Gf.Quatf(0.6532815, -0.27059805, -0.6532815, -0.27059805)
    mount = Gf.Matrix4d(1.0)
    mount.SetRotate(Gf.Quatd(mount_rotation))
    mount.SetTranslateOnly(Gf.Vec3d(0, 0, 0.107))
    link7 = stage.GetPrimAtPath(root.GetPath().AppendChild("fr3_link7"))
    world = UsdGeom.Xformable(link7).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    xf = UsdGeom.Xformable(hand)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(mount * world)
    joint = UsdPhysics.FixedJoint.Define(
        stage, root.GetPath().AppendPath("joints/sharpa_mount_joint")
    )
    joint.CreateBody0Rel().SetTargets([link7.GetPath()])
    joint.CreateBody1Rel().SetTargets([hand.GetPath().AppendChild("right_hand_flange")])
    joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.107))
    joint.CreateLocalRot0Attr(mount_rotation)
    joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1))
    # Restore the two exclusions in the original rigid mounting assembly.
    # Both pairs are linked exclusively by fixed joints; moving parts and
    # hand-environment contacts retain collision detection.
    mount_filter = UsdPhysics.FilteredPairsAPI.Apply(link7).CreateFilteredPairsRel()
    for body in ("right_hand_wrist", "right_hand_C_MC"):
        mount_filter.AddTarget(hand.GetPath().AppendChild(body))
    # The thumb's two-axis CMC bearing inserts a collision-free virtual link
    # between the palm and metacarpal. PhysX only filters directly connected
    # links, so it otherwise collides the two sides of this same bearing:
    # their source convex hulls overlap by 2.17 mm even at the rest pose.
    # Filter only this mechanical-neighbor pair; retain all other self-contact,
    # including thumb/finger contact, and every hand/environment contact.
    palm = stage.GetPrimAtPath(hand.GetPath().AppendChild("right_hand_C_MC"))
    thumb = hand.GetPath().AppendChild("right_thumb_MC")
    UsdPhysics.FilteredPairsAPI.Apply(palm).CreateFilteredPairsRel().AddTarget(thumb)
    stage.GetRootLayer().customLayerData = {
        "armSource": "NVIDIA Isaac Sim 5.1 FrankaRobotics/FrankaFR3/fr3.usd",
        "handSourceRevision": "6eea427eb24189519f32b9f21674cd534d3f973c",
        "frankaFlangeYawDeg": -45.0,
        "sharpaDorsalPitchDeg": -90.0,
    }
    if stage.GetCompositionErrors():
        raise ValueError("incomplete FR3/Sharpa composition")
    stage.GetRootLayer().Save()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-directory", type=Path, required=True)
    args = parser.parse_args()
    print(compose(args.asset_directory))


if __name__ == "__main__":
    main()
