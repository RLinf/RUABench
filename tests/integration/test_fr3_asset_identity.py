"""Optional checks of installed robot assets, including the arm model identity."""

import hashlib
import os
from pathlib import Path

import pytest

from scripts.build_assets.fetch_fr3_sharpa import FR3_FILES

Usd = pytest.importorskip("pxr.Usd")
UsdPhysics = pytest.importorskip("pxr.UsdPhysics")

pytestmark = pytest.mark.skipif(
    os.environ.get("RBENCH_RUN_ASSET_TESTS") != "1",
    reason="requires separately installed FR3/Wave01 assets and pxr",
)
ASSET = Path(__file__).parents[2] / "assets/models/robots/fr3_sharpa/v2"


@pytest.fixture
def stage():
    return Usd.Stage.Open(str(ASSET / "FR3_Sharpa_right.usd"))


def test_arm_source_is_verified_fr3_not_renamed_panda():
    for name, expected in FR3_FILES.items():
        assert hashlib.sha256((ASSET / "official_fr3" / name).read_bytes()).hexdigest() == expected


def test_composed_robot_has_fr3_inertia_limits_and_independent_hand(stage):
    prefix = "/franka_sharpa_right"
    assert not stage.GetPrimAtPath(prefix + "/panda_link0")
    link1 = stage.GetPrimAtPath(prefix + "/fr3_link1")
    assert UsdPhysics.MassAPI(link1).GetMassAttr().Get() == pytest.approx(2.927465, abs=1e-6)
    joint6 = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(prefix + "/fr3_link5/fr3_joint6"))
    assert joint6.GetLowerLimitAttr().Get() == pytest.approx(31.19755, abs=1e-4)
    assert joint6.GetUpperLimitAttr().Get() == pytest.approx(258.79929, abs=1e-4)
    movable = [p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    assert len(movable) == 29
    assert sum(name.startswith("right_") for name in movable) == 22
    assert not stage.GetPrimAtPath(prefix + "/fr3_hand").IsActive()


def test_assembly_filters_are_narrow_and_hand_colliders_remain(stage):
    prefix = "/franka_sharpa_right/sharpa_hand/"
    pairs = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            pairs.extend(
                (str(prim.GetPath()), str(target))
                for target in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
            )
    arm = "/franka_sharpa_right/fr3_link7"
    assert set(pairs) == {
        (prefix + "right_hand_C_MC", prefix + "right_thumb_MC"),
        (arm, prefix + "right_hand_wrist"),
        (arm, prefix + "right_hand_C_MC"),
    }
    assert len(pairs) == 3
    # Both mounting exclusions cross fixed joints only: no movable joint may
    # be hidden by treating a flexible part as an assembly shell.
    expected_chain = {
        (arm, prefix + "right_hand_flange"),
        (prefix + "right_hand_flange", prefix + "right_hand_wrist"),
        (prefix + "right_hand_wrist", prefix + "right_hand_C_MC"),
    }
    found = set()
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        parent, child = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        pair = (str(parent[0]), str(child[0])) if parent and child else None
        if pair in expected_chain:
            assert prim.IsA(UsdPhysics.FixedJoint)
            found.add(pair)
    assert found == expected_chain
    colliders = [
        p
        for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
        if str(p.GetPath()).startswith(prefix) and p.HasAPI(UsdPhysics.CollisionAPI)
    ]
    assert len(colliders) == 27
    assert all(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() for p in colliders)
