"""Derive complete board width variants and a movable cup variant without editing the source package."""

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path

import yaml


def source_dependencies(base, folder):
    manifest = json.loads((base / "asset.json").read_text())
    return sorted(
        {
            os.path.relpath((base / name).resolve(), folder)
            for name in [*manifest["files"], *manifest.get("dependencies", [])]
        }
    )


def build(root):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from rbench.env.scene.assets import AssetLibrary
    from scripts.build_assets.package import register

    root = Path(root).resolve()
    base = root / "models/objects/rebound_board/variants/curved/v2"
    original = yaml.safe_load((base / "parameters.yaml").read_text())
    metadata = json.loads((base / "metadata.json").read_text())
    variants = []
    for name, width in (("small", 0.12), ("medium", 0.17), ("large", 0.22)):
        ratio = width / 0.17
        folder = base.parents[1] / ("width_" + name) / "v1"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "asset.usd"
        stage = Usd.Stage.CreateNew(str(path))
        model = UsdGeom.Xform.Define(stage, "/Model")
        model.GetPrim().GetReferences().AddReference("../../curved/v2/asset.usd", "/Model")
        UsdGeom.Xformable(model).AddScaleOp().Set(Gf.Vec3f(1, ratio, 1))
        UsdPhysics.MassAPI.Apply(model.GetPrim()).CreateMassAttr(
            original["parameters"]["mass_kg"] * ratio
        )
        stage.SetDefaultPrim(model.GetPrim())
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        stage.GetRootLayer().Save()
        data = deepcopy(original)
        data["asset_id"] = "rebound_board_width_" + name
        p = data["parameters"]
        p["half_size"][1] *= ratio
        p["mass_kg"] *= ratio
        for part in p["parts"]:
            part["position"][1] *= ratio
            part["half_size"][1] *= ratio
        for bounds in p.get("wind_blocking_boxes_m", []):
            for corner in bounds:
                corner[1] *= ratio
        p["usd_path"] = "asset.usd"
        if name == "small":
            p["rebound_yaw_bias_rad"] = 0.10471975511965977
        (folder / "parameters.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
        meta = deepcopy(metadata)
        meta["geometry"].update(width_scale_y=ratio, nominal_panel_width_m=width)
        meta["visual"]["attributes"]["variant"] = "width_" + name
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        asset = dict(
            asset_id=data["asset_id"],
            version=1,
            category="objects",
            family="rebound_board",
            variant="width_" + name,
            units="m_kg_s",
            usd="asset.usd",
            parameters="parameters.yaml",
            metadata="metadata.json",
            files=["asset.usd", "asset.json", "metadata.json", "parameters.yaml"],
            dependencies=source_dependencies(base, folder),
            provenance=dict(
                derived_from="../../curved/v2/asset.json",
                note="Retains source model, materials and notices through the source package.",
                adaptation="Scale complete visual and collision along local Y; preserve height and friction; scale mass by volume.",
            ),
            acceptance=dict(functions="not_checked", robot_video="not_checked"),
        )
        (folder / "asset.json").write_text(json.dumps(asset, indent=2) + "\n")
        register(AssetLibrary(root), str(folder.relative_to(root)), asset)
        variants.append(folder)
    return variants


def dynamic_cup(root):
    from pxr import Usd, UsdGeom, UsdPhysics

    from rbench.env.scene.assets import AssetLibrary
    from scripts.build_assets.package import register

    root = Path(root).resolve()
    base = root / "models/containers/drinking_cup/variants/ivory_blue/v2"
    folder = base.parents[1] / "ivory_blue_dynamic/v1"
    folder.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
    model = UsdGeom.Xform.Define(stage, "/Model")
    model.GetPrim().GetReferences().AddReference("../../ivory_blue/v2/asset.usd", "/Model")
    UsdPhysics.RigidBodyAPI.Apply(model.GetPrim()).CreateKinematicEnabledAttr(False)
    stage.SetDefaultPrim(model.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.GetRootLayer().Save()
    data = yaml.safe_load((base / "parameters.yaml").read_text())
    data["asset_id"] = "drinking_cup_ivory_blue_dynamic"
    (folder / "parameters.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    (folder / "metadata.json").write_bytes((base / "metadata.json").read_bytes())
    asset = dict(
        asset_id=data["asset_id"],
        version=1,
        category="containers",
        family="drinking_cup",
        variant="ivory_blue_dynamic",
        units="m_kg_s",
        usd="asset.usd",
        parameters="parameters.yaml",
        metadata="metadata.json",
        files=["asset.usd", "parameters.yaml", "metadata.json", "asset.json"],
        dependencies=source_dependencies(base, folder),
        provenance=dict(
            derived_from="../../ivory_blue/v2/asset.json",
            adaptation="Change only kinematicEnabled to false; retain geometry, mass, material and collision.",
            note="Source records and notices remain in the referenced source package.",
        ),
        acceptance=dict(functions="not_checked", robot_video="not_checked"),
    )
    (folder / "asset.json").write_text(json.dumps(asset, indent=2) + "\n")
    register(AssetLibrary(root), str(folder.relative_to(root)), asset)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets", type=Path, default=Path(__file__).resolve().parents[2] / "assets"
    )
    args = parser.parse_args()
    for path in [*build(args.assets), dynamic_cup(args.assets)]:
        print(path)
