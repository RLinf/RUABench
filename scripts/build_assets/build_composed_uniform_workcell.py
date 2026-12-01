"""Uniformly scale the complete source conveyor around its belt contact plane."""

import argparse
import json
import os
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom

from scripts.build_assets.package import refresh_dependencies, write_json

SCALE = 0.9
CENTER_X = 0.21


def build(root, *, with_sides):
    root = Path(root)
    source = root / "scenes/composed/default_main_side_workcell/v1"
    name = "uniform_conveyor_090_" + ("sides" if with_sides else "main")
    target = root / "scenes/composed" / name / "v2"
    target.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.CreateNew(str(target / "asset.usd"))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    world.GetPrim().GetReferences().AddReference(
        os.path.relpath(source / "asset.usd", target).replace("\\", "/"), "/World"
    )
    adaptation = (
        Gf.Matrix4d().SetTranslate(Gf.Vec3d(-0.1, 0, -0.84))
        * Gf.Matrix4d().SetScale(SCALE)
        * Gf.Matrix4d().SetTranslate(Gf.Vec3d(CENTER_X, 0, 0.84))
    )
    for role in ("conveyor", "infeed", "chute"):
        assembly = UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/Workcell/{role}"))
        matrix = assembly.GetLocalTransformation() * adaptation
        assembly.ClearXformOpOrder()
        assembly.AddTransformOp(opSuffix="uniform").Set(matrix)
    if not with_sides:
        for index in (0, 1):
            for role in ("table_slab", "table_frame"):
                stage.OverridePrim(f"/World/Workcell/side{index}_{role}").SetActive(False)
            stage.OverridePrim(f"/World/Workcell/TableSupport/side{index}").SetActive(False)
    stage.GetRootLayer().Save()
    metadata = json.loads((source / "asset.json").read_text())
    metadata.update(asset_id=name, version=2, scene_name=name)
    metadata["provenance"].update(
        builder="scripts.build_assets.build_composed_uniform_workcell",
        adaptation="Uniform XYZ scale 0.9 on the source conveyor, infeed and outfeed chute as one assembly; all descendant local transforms, meshes, materials and collision definitions retain their source values. Translate the whole assembly to keep the belt at Z=0.84 m and centre X=0.21 m. Robot, pedestal and main table unchanged.",
    )
    metadata["fixtures"]["conveyor"]["position_m"] = [CENTER_X, 0, 0.84 - 0.04 * SCALE]
    for role in ("infeed", "chute"):
        metadata["fixtures"][role]["position_m"] = list(
            adaptation.Transform(Gf.Vec3d(*metadata["fixtures"][role]["position_m"]))
        )
    metadata["acceptance"] = dict.fromkeys(
        ("collision_overlay", "functions", "robot_video"), "not_checked"
    )
    if not with_sides:
        metadata["bindings"]["roles"]["table_support"]["colliders"] = [
            "/World/Workcell/TableSupport/main"
        ]
    metadata["files"] = [
        "asset.usd",
        "asset.json",
        "layout.json",
        "support_regions.json",
        "adaptation.json",
    ]
    write_json(target / "asset.json", metadata)
    write_json(target / "layout.json", metadata["bindings"])
    regions = json.loads((source / "support_regions.json").read_text())
    if not with_sides:
        regions["parts"] = [p for p in regions["parts"] if p["name"] == "main"]
        regions["side_centers_xy_m"] = []
    write_json(target / "support_regions.json", regions)
    write_json(
        target / "adaptation.json",
        dict(
            scale_xyz=[SCALE] * 3,
            belt_width_m=0.42 * SCALE,
            belt_length_m=4.1 * SCALE,
            belt_top_m=0.84,
            center_x_m=CENTER_X,
            per_part_overrides=False,
        ),
    )
    refresh_dependencies(target / "asset.json")
    configs = root / "scenes/composed/configs"
    profile = yaml.safe_load((configs / "workcell_default_main_sides.yaml").read_text())
    profile["usd_scene"] = f"scenes/composed/{name}/v2"
    for role in ("conveyor", "infeed", "chute"):
        profile["fixtures"][role]["position_m"] = metadata["fixtures"][role]["position_m"]
    profile["sources"]["builder"] = "scripts.build_assets.build_composed_uniform_workcell"
    (configs / f"workcell_{name}_v2.yaml").write_text(yaml.safe_dump(profile, sort_keys=False))
    scene = yaml.safe_load((configs / "default_main_sides.yaml").read_text())
    scene["instance"]["workcell_path"] = f"workcell_{name}_v2.yaml"
    belt = next(e for e in scene["instance"]["entities"] if e["entity_id"] == "conveyor")
    belt["position"] = [CENTER_X, 0, 0.84 - 0.02 * SCALE]
    belt["parameters"]["half_size"] = [0.21 * SCALE, 2.05 * SCALE, 0.02 * SCALE]
    belt["parameters"]["support_height_m"] = 0.02 * SCALE
    (configs / f"{name}_v2.yaml").write_text(yaml.safe_dump(scene, sort_keys=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", required=True, type=Path)
    root = parser.parse_args().asset_root
    for with_sides in (True, False):
        build(root, with_sides=with_sides)
