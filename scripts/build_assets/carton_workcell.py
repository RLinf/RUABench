"""Rebuild the carton workcell: python -m scripts.build_assets.carton_workcell."""

import json
from pathlib import Path

import yaml
from pxr import Usd, UsdGeom

from scripts.build_assets.build_scenes import assemble
from scripts.build_assets.package import refresh_dependencies

REPO = Path(__file__).resolve().parents[2]


# Visual meshes and their real collision shapes receive the same scale.
FIXTURE_SCALES = {
    "conveyor": (1.5, 1, 1),
    "infeed": (2.5, 1, 1),
    "chute": (2.5, 1, 1),
    "feed_wall": (1.8, 1, 1),
    "table_slab": (1.05, 1, 1),
}


def main():
    profile_path = (
        REPO
        / "assets/selected_user_work/transport/assets/scenes/warehouse/configs/carton_workcell.yaml"
    )
    profile = yaml.safe_load(profile_path.read_text())
    profile["asset_library"] = str((profile_path.parent / profile["asset_library"]).resolve())
    output = Path(profile["asset_library"]) / profile["usd_scene"]
    output.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output / "asset.usda"))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    bindings = assemble(stage, profile, conveyor=True)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    for fixture, scale in FIXTURE_SCALES.items():
        prim = stage.GetPrimAtPath(f"/World/Workcell/{fixture}/root")
        if not prim.IsValid():
            raise ValueError(f"Missing workcell fixture: {fixture}")
        UsdGeom.Xformable(prim).AddScaleOp().Set(scale)
    stage.GetRootLayer().Save()
    metadata = {
        "schema": "rbench.asset.v2",
        "asset_id": "task1_horizontal_baskets",
        "category": "environment",
        "version": 1,
        "units": "m_kg_s",
        "files": ["asset.usda", "layout.json"],
        "provenance": {
            "source": "Independent task1 layout from existing approved workcell",
            "license": "Per referenced asset",
            "authoring_script": "scripts/build_assets/carton_workcell.py",
        },
        "usd": "asset.usda",
        "source_prim": "/World/Workcell",
        "fixtures": {
            name: {"asset": item["asset"], "position_m": item["position_m"]}
            for name, item in profile["fixtures"].items()
        },
        "fixture_scales": FIXTURE_SCALES,
        "bindings": bindings,
    }
    (output / "asset.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "layout.json").write_text(json.dumps(bindings, indent=2) + "\n")
    refresh_dependencies(output / "asset.json")
    print(output)


if __name__ == "__main__":
    main()
