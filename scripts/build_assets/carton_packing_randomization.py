"""Prepare task-local stable-pose and native-texture alternatives for packing."""

import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from scripts.build_assets.asset_paths import authoring_library
from scripts.build_assets.carton_packing_assets import containment, dump, manifest
from scripts.build_assets.package import refresh_dependencies


def side_pose(root, family):
    old = root / f"assets/models/objects/{family}/variants/robodojo_00000/v1"
    new = old.parents[1] / "robodojo_00000_side" / "v1"
    if new.exists():
        raise FileExistsError(new)
    new.mkdir(parents=True)
    stage = Usd.Stage.Open(str(old / "asset.usd"))
    stage.GetRootLayer().Export(str(new / "asset.usd"))
    stage = Usd.Stage.Open(str(new / "asset.usd"))
    item = UsdGeom.Xformable(stage.GetPrimAtPath("/Model/source"))
    item.GetPrim().GetReferences().ClearReferences()
    design = old.parents[2] / "designs/robodojo/00000/object.usdz"
    item.GetPrim().GetReferences().AddReference(os.path.relpath(design, new))
    matrix = item.GetLocalTransformation() * Gf.Matrix4d().SetRotate(
        Gf.Rotation(Gf.Vec3d(0, 1, 0), 90)
    )
    item.MakeMatrixXform().Set(matrix)
    bound = (
        UsdGeom.BBoxCache(0, ["default", "render"])
        .ComputeWorldBound(item.GetPrim())
        .ComputeAlignedRange()
    )
    lo, hi = np.asarray(bound.GetMin()), np.asarray(bound.GetMax())
    shift = -(lo + hi) / 2
    shift[2] = -lo[2]
    item.MakeMatrixXform().Set(matrix * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*shift)))
    stage.GetRootLayer().Save()
    size = hi - lo
    data = yaml.safe_load((old / "parameters.yaml").read_text())
    p = data["parameters"]
    p.update(half_size=(size / 2).tolist(), grasp_local_offset_m=[0, 0, float(size[2]) + 0.0216])
    p["parts"] = [
        dict(
            name="source_bounds",
            position=[0, 0, float(size[2] / 2)],
            half_size=(size / 2).tolist(),
            visible=False,
            collision=False,
            color=[0.4, 0.4, 0.4],
        )
    ]
    dump(new / "parameters.yaml", data)
    count = containment(stage, new)
    source = json.loads((old / "asset.json").read_text())["provenance"]["source"]
    manifest(
        new,
        family,
        "robodojo_00000_side",
        source,
        [
            "Original mesh, textures and collision shapes rigidly rotated together by 90 degrees about Y.",
            "Root re-centered on the support plane; bounds, grasp anchor and containment geometry recomputed.",
            "Side pose is a candidate until native settle and grasp checks pass.",
        ],
    )
    meta = json.loads((new / "metadata.json").read_text())
    meta.update(
        source_dimensions_m=size.tolist(),
        features={
            "grasp_point_local_m": p["grasp_local_offset_m"],
            "grasp_frame": "Panda finger_mid; local metres",
        },
        stable_pose="side_candidate",
        containment={
            "file": "containment.npz",
            "outer_vertices": count,
            "conservative_padding_m": 0.000087,
        },
    )
    for key in ("physics", "visual", "geometry", "active", "passive"):
        meta.setdefault(key, {})
    dump(new / "metadata.json", meta)
    asset = json.loads((new / "asset.json").read_text())
    asset["files"].append("containment.npz")
    dump(new / "asset.json", asset)
    refresh_dependencies(new / "asset.json")
    return new


def white_tray(root):
    family = root / "assets/models/containers/shipping_tray"
    old = family / "variants/robodojo_packing/v1"
    new = family / "variants/robodojo_packing_white/v1"
    if new.exists():
        raise FileExistsError(new)
    new.mkdir(parents=True)
    stage = Usd.Stage.CreateNew(str(new / "asset.usd"))
    model = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(model.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    model.GetPrim().GetReferences().AddReference("../../robodojo_white/v2/asset.usd")
    model.AddScaleOp(opSuffix="packing").Set(Gf.Vec3f(1.5, 1.5, 1))
    mass = UsdPhysics.MassAPI.Apply(model.GetPrim())
    mass.CreateMassAttr(0.5175)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0))
    stage.GetRootLayer().Save()
    for name in ["parameters.yaml", "asset.json", "metadata.json"]:
        data = (
            json.loads((old / name).read_text())
            if name.endswith(".json")
            else yaml.safe_load((old / name).read_text())
        )
        if name == "asset.json":
            data.update(
                asset_id="shipping_tray_robodojo_packing_white", variant="robodojo_packing_white"
            )
            data["acceptance"] = dict(
                collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
            )
            data["provenance"] = copy.deepcopy(
                json.loads((family / "variants/robodojo_white/v2/asset.json").read_text())[
                    "provenance"
                ]
            )
            data["provenance"]["adaptation"] = [
                "Native white appearance; XY scale 1.5, Z scale 1, matching packing tray cavity and fitted colliders."
            ]
        elif name == "metadata.json":
            data.pop("native_task_evidence", None)
            data["acceptance"] = dict(collision="not_checked", native="not_checked")
        if name == "asset.json":
            data.setdefault("units", "m_kg_s")
            data.setdefault("metadata", "metadata.json")
        elif name == "metadata.json":
            for key in ("physics", "visual", "geometry", "active", "passive"):
                data.setdefault(key, {})
        dump(new / name, data)
    refresh_dependencies(new / "asset.json")
    return new


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        required=True,
        help="Staging tree containing assets/; never the production checkout",
    )
    args = parser.parse_args()
    try:
        root = authoring_library(args.library, Path(__file__).resolve().parents[2])
    except ValueError as error:
        parser.error(str(error))
    for family in ["spray_can"]:
        print(side_pose(root, family))
    print(white_tray(root))
