"""Rebuild the isolated warehouse composition used by selected tasks 45/46/52."""

import argparse
from pathlib import Path

import yaml
from pxr import Sdf, Usd, UsdGeom

from scripts.build_assets.build_scenes import assemble
from scripts.build_assets.package import refresh_dependencies, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    library = root / "assets/selected_user_work/assembly/assets"
    profile = yaml.safe_load(
        (library / "scenes/warehouse/configs/warehouse_workcell.yaml").read_text()
    )
    profile["asset_library"] = str(library)
    for conveyor in (False, True):
        folder = library / "scenes/warehouse" / ("conveyor" if conveyor else "closed")
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "asset.usda"
        if target.exists():
            if not args.replace:
                raise FileExistsError(target)
            layer = Sdf.Layer.FindOrOpen(str(target))
            layer.Clear()
            layer.Save()
        if not target.exists():
            stage = Usd.Stage.Open(Sdf.Layer.CreateNew(str(target)))
        else:
            stage = Usd.Stage.Open(str(target))
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        bindings = assemble(stage, profile, conveyor=conveyor)
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        stage.GetRootLayer().Save()
        write_json(folder / "layout.json", bindings)
        fixtures = {
            key: {"asset": value["asset"], "position_m": value["position_m"]}
            for key, value in profile["fixtures"].items()
            if conveyor or key not in {"conveyor", "infeed", "chute"}
        }
        write_json(
            folder / "asset.json",
            {
                "schema": "rbench.asset.v2",
                "asset_id": folder.name + "_workcell",
                "category": "environment",
                "version": 1,
                "units": "m_kg_s",
                "files": ["asset.usda", "layout.json"],
                "provenance": {
                    "source": "Selected warehouse workcell composition",
                    "license": "Per referenced asset",
                },
                "usd": "asset.usda",
                "source_prim": "/World/Workcell",
                "fixtures": fixtures,
                "bindings": bindings,
            },
        )
        refresh_dependencies(folder / "asset.json")


if __name__ == "__main__":
    main()
