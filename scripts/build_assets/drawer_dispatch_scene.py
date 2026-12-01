"""Compose the DRAWER-DISPATCH-01 workcell from existing assets, without changing shared scenes."""

from pathlib import Path

import yaml
from pxr import Sdf, Usd, UsdGeom

from scripts.build_assets.build_scenes import assemble
from scripts.build_assets.package import refresh_dependencies, write_json


def main():
    root = Path(__file__).resolve().parents[2]
    profile_path = root / "assets/scenes/warehouse/configs/drawer_dispatch_workcell.yaml"
    profile = yaml.safe_load(profile_path.read_text())
    profile["asset_library"] = str(root / "assets")
    folder = root / "assets" / profile["usd_scene"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    if path.exists():
        layer = Sdf.Layer.FindOrOpen(str(path))
        layer.Clear()
        stage = Usd.Stage.Open(layer)
    else:
        stage = Usd.Stage.Open(Sdf.Layer.CreateNew(str(path), args={"format": "usdc"}))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    result = assemble(stage, profile, conveyor=True)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.GetRootLayer().Save()
    write_json(folder / "layout.json", result)
    write_json(
        folder / "asset.json",
        {
            "schema": "rbench.asset.v2",
            "asset_id": "drawer_dispatch_workcell",
            "category": "environment",
            "version": 1,
            "units": "m_kg_s",
            "usd": "asset.usd",
            "source_prim": "/World/Workcell",
            "files": ["asset.usd", "layout.json"],
            "fixtures": {
                k: {"asset": v["asset"], "position_m": v["position_m"]}
                for k, v in profile["fixtures"].items()
            },
            "bindings": result,
            "provenance": {
                "source": "Existing RBench warehouse assets",
                "license": "Per referenced asset; see dependency manifests",
                "author_script": "scripts/build_assets/drawer_dispatch_scene.py",
            },
        },
    )
    refresh_dependencies(folder / "asset.json")


if __name__ == "__main__":
    main()
