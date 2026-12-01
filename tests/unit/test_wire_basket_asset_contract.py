"""Optional real-USD measurement contract, with explicit missing-dependency skips."""

import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from rbench.task.shared.wire_basket import WIRE_BASKET_RIM_Z_M
from scripts.build_assets.measure_wire_basket import measure


def test_installed_wire_basket_matches_task_capsules():
    pytest.importorskip("pxr.Usd", reason="Wire basket measurement requires usd-core")
    root = Path(__file__).resolve().parents[2]
    asset_root = Path(os.environ.get("RBENCH_USD_ASSETS", root / "assets"))
    source = asset_root / "models/containers/ball_basket/variants/wire/v2/asset.usd"
    if not source.is_file():
        pytest.skip(f"External wire/v2 USD is not installed: {source}")
    result = measure(source)
    config = yaml.safe_load((root / "rbench/task/config/CUP-BOUNCE-01/task.yaml").read_text())
    collector = next(entity for entity in config["entities"] if entity["entity_id"] == "collector")
    assert np.array_equal(
        result["interior_wire_capsules_m"], collector["parameters"]["interior_wire_capsules_m"]
    )
    assert result["maximum_uncovered_distance_m"] <= 1e-12

    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(source))
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
    rails = [
        prim
        for prim in stage.Traverse()
        if "BasketRail" in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.CollisionAPI)
    ]
    assert rails
    rim_top = max(cache.ComputeWorldBound(prim).ComputeAlignedRange().GetMax()[2] for prim in rails)
    assert rim_top == pytest.approx(WIRE_BASKET_RIM_Z_M, abs=1e-8)
