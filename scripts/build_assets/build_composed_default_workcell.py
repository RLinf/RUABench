"""Keep the default main workbench and add two separate source-finish side tables."""

import argparse
import copy
import json
import os
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from scripts.build_assets.package import refresh_dependencies, write_json

SIDE_CENTERS = ((-0.62, -0.55), (-0.62, 0.55))


def build(root):
    root = Path(root)
    source = root / "scenes/robodojo/packing_conveyor/v1"
    target = root / "scenes/composed/default_main_side_workcell/v1"
    target.mkdir(parents=True, exist_ok=True)
    if (target / "asset.json").exists():
        raise FileExistsError(target)
    meta = json.loads((source / "asset.json").read_text())
    profile = yaml.safe_load(
        (root / "scenes/robodojo/configs/workcell_packing_conveyor.yaml").read_text()
    )
    stage = Usd.Stage.CreateNew(str(target / "asset.usd"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    ref = os.path.relpath(source / "asset.usd", target).replace("\\", "/")
    stage.DefinePrim("/World/Workcell", "Xform").GetReferences().AddReference(
        ref, meta["source_prim"]
    )
    # The source has two coincident floor boxes. Retain the same main floor shape
    # once in the named contact actor, including the side-table support surfaces.
    support = UsdGeom.Xform.Define(stage, "/World/Workcell/TableSupport")
    support.ClearXformOpOrder()
    support.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.775))
    UsdPhysics.CollisionAPI.Apply(support.GetPrim()).CreateCollisionEnabledAttr(False)
    UsdPhysics.CollisionAPI(
        stage.GetPrimAtPath("/World/Workcell/table_slab/root/slab_collision")
    ).CreateCollisionEnabledAttr(False)
    parts = [
        dict(
            name="main",
            half_size=[0.4, 1.75, 0.025],
            position=[0, 0, 0],
            collision=True,
            visible=False,
        )
    ]
    for i, (x, y) in enumerate(SIDE_CENTERS):
        for role in ("table_slab", "table_frame"):
            prim = stage.DefinePrim(f"/World/Workcell/side{i}_{role}", "Xform")
            prim.GetReferences().AddReference(ref, f"/World/Workcell/{role}")
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp(opSuffix="side").Set(
                Gf.Vec3d(x, y, 0.75 if role == "table_slab" else 0)
            )
            xf.AddScaleOp(opSuffix="side").Set(Gf.Vec3f(0.5, 0.7 / 3.5, 1))
            if role == "table_slab":
                UsdPhysics.CollisionAPI(
                    stage.GetPrimAtPath(str(prim.GetPath()) + "/root/slab_collision")
                ).CreateCollisionEnabledAttr(False)
        parts.append(
            dict(
                name=f"side{i}",
                half_size=[0.2, 0.35, 0.025],
                position=[x, y, 0],
                collision=True,
                visible=False,
            )
        )
    for part in parts:
        c = UsdGeom.Cube.Define(stage, "/World/Workcell/TableSupport/" + part["name"])
        c.CreateSizeAttr(2)
        c.AddTranslateOp().Set(Gf.Vec3d(*part["position"]))
        c.AddScaleOp().Set(Gf.Vec3f(*part["half_size"]))
        c.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(c.GetPrim()).CreateCollisionEnabledAttr(True)
    stage.GetRootLayer().Save()
    meta.update(
        asset_id="composed_default_main_side_workcell",
        scene_group="composed",
        scene_name="default_main_side_workcell",
        files=["asset.usd", "asset.json", "layout.json", "support_regions.json"],
    )
    meta["provenance"].update(
        builder="scripts.build_assets.build_composed_default_workcell",
        source_workcell="scenes/robodojo/packing_conveyor/v1",
        adaptation="Default 0.8 x 3.5 m main tabletop/frame, robot, pedestal and conveyor preserved. Add two separate 0.4 x 0.7 m source-finish side tables with a 0.4 m clear interval around the pedestal. Consolidate coincident floor collision boxes into one named contact actor; each physical surface matches its visible tabletop.",
    )
    meta["task_local_adaptations"] = [meta["provenance"]["adaptation"]]
    meta["provenance_dependencies"] = [
        os.path.relpath(path, target).replace("\\", "/")
        for path in (
            source / "asset.json",
            root / "shared/sources/robodojo/DATASET_CARD.md",
            root / "shared/licenses/Apache-2.0.txt",
        )
    ]
    meta["acceptance"] = dict.fromkeys(
        ("collision_overlay", "functions", "robot_video"), "not_checked"
    )
    meta["bindings"]["roles"]["table_slab"]["colliders"] = []
    meta["bindings"]["roles"]["table_support"] = dict(
        asset=meta["asset_id"],
        asset_version=1,
        bodies={"root": "/World/Workcell/TableSupport"},
        joints={},
        sites={},
        colliders=["/World/Workcell/TableSupport/" + p["name"] for p in parts],
    )
    write_json(target / "asset.json", meta)
    write_json(target / "layout.json", copy.deepcopy(meta["bindings"]))
    write_json(
        target / "support_regions.json",
        dict(parts=parts, main_unchanged=True, side_centers_xy_m=SIDE_CENTERS),
    )
    refresh_dependencies(target / "asset.json")
    profile["usd_scene"] = "scenes/composed/default_main_side_workcell/v1"
    profile["sources"]["builder"] = "scripts.build_assets.build_composed_default_workcell"
    configs = root / "scenes/composed/configs"
    (configs / "workcell_default_main_sides.yaml").write_text(
        yaml.safe_dump(profile, sort_keys=False)
    )
    scene = yaml.safe_load((root / "scenes/robodojo/configs/packing_conveyor.yaml").read_text())
    scene["instance"]["workcell_path"] = "workcell_default_main_sides.yaml"
    (configs / "default_main_sides.yaml").write_text(yaml.safe_dump(scene, sort_keys=False))
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset-root", type=Path, required=True)
    build(p.parse_args().asset_root)
