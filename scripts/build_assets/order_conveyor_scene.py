"""Select the repository conveyor for Task 52 without the cuboid outfeed housing."""

import copy
import json
from pathlib import Path

import yaml
from pxr import Sdf, Usd, UsdGeom

from scripts.build_assets.build_scenes import assemble
from scripts.build_assets.package import refresh_dependencies, write_json

REMOVED = {"window_rail", "outfeed_roof", "outfeed_left", "outfeed_right"}
VARIANTS = ["open_assets", "open_square", "open_round", "open_rectangle"]


def activate(repo):
    configs = repo / "assets/scenes/warehouse/configs"
    if not (configs / "task52_conveyor.yaml").exists():
        return build(repo)
    for variant in VARIANTS:
        path = repo / "rbench/task/config/W-U14" / f"task_{variant}.yaml"
        data = yaml.safe_load(path.read_text())
        data.setdefault("defaults", {})["scene"] = (
            "../../../../assets/scenes/warehouse/configs/task52_conveyor.yaml"
        )
        data["asset_overrides"] = [
            row for row in data["asset_overrides"] if row["entity_id"] not in REMOVED
        ]
        path.write_text(yaml.safe_dump(data, sort_keys=False))
    path = repo / "assets/models/mechanisms/catch_assembly/coverage.json"
    data = json.loads(path.read_text())
    data["52"] = {k: v for k, v in data["52"].items() if k not in REMOVED}
    write_json(path, data)


def build(repo):
    configs = repo / "assets/scenes/warehouse/configs"
    folder = repo / "assets/scenes/warehouse/task52_conveyor/v1"
    folder.mkdir(parents=True, exist_ok=False)
    profile = yaml.safe_load((configs / "warehouse_workcell.yaml").read_text())
    for role in ["infeed", "chute"]:
        profile["fixtures"].pop(role, None)
    profile["fixtures"]["conveyor"]["position_m"] = [0.15, 0, 0.78]
    profile["usd_scene"] = "scenes/warehouse/task52_conveyor/v1"
    (configs / "task52_workcell.yaml").write_text(yaml.safe_dump(profile, sort_keys=False))
    stage = Usd.Stage.Open(Sdf.Layer.CreateNew(str(folder / "asset.usd"), args={"format": "usdc"}))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    resolved = copy.deepcopy(profile)
    resolved["asset_library"] = str(repo / "assets")
    bindings = assemble(stage, resolved, conveyor=True)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.GetRootLayer().Save()
    write_json(
        folder / "asset.json",
        dict(
            schema="rbench.asset.v2",
            asset_id="task52_repository_conveyor_workcell",
            category="environment",
            version=1,
            units="m_kg_s",
            usd="asset.usd",
            source_prim="/World/Workcell",
            bindings=bindings,
            fixtures={
                k: {"asset": v["asset"], "position_m": v["position_m"]}
                for k, v in profile["fixtures"].items()
            },
            provenance=dict(
                source="Existing repository warehouse fixtures",
                conveyor="wc_modular_conveyor_low_graphite@5",
                scope="running surface-velocity conveyor with the original two guided carriers; not free-tray transport",
            ),
        ),
    )
    refresh_dependencies(folder / "asset.json")
    scene = dict(
        schema="rbench.scene_template.v1",
        instance=dict(
            kind="warehouse",
            workcell_path="task52_workcell.yaml",
            entities=[
                dict(
                    entity_id="conveyor",
                    role="conveyor",
                    asset_id="template/cuboid",
                    position=[0.15, 0, 0.80],
                    parameters=dict(
                        half_size=[0.14, 2.05, 0.02],
                        reuse_prim=True,
                        speed_m_s=0.009,
                        direction=[0, 1, 0],
                    ),
                )
            ],
        ),
    )
    (configs / "task52_conveyor.yaml").write_text(yaml.safe_dump(scene, sort_keys=False))
    activate(repo)


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[2])
