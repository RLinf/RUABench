"""Keep copied composite candidate lists aligned without changing frozen replay."""

from pathlib import Path

import pytest
import yaml

CONFIG = Path(__file__).resolve().parents[2] / "rbench/task/config"


def definition(task_id):
    return yaml.safe_load((CONFIG / task_id / "task.yaml").read_text())


def entity(task, name):
    return next(item for item in task["entities"] if item["entity_id"] == name)


@pytest.mark.parametrize("composite_id,atomic_id", [("ball", "ball0"), ("reflector", "reflector")])
def test_composite_candidates_match_atomic_ball_and_board_pools(composite_id, atomic_id):
    composite = definition("CUP-BOUNCE-01")
    atomic = definition("BALL-REFLECT-01")
    # Ordered equality catches changes that would alter seeded asset selection,
    # not just missing or extra asset families.
    assert (
        entity(composite, composite_id)["asset_choices"]
        == entity(atomic, atomic_id)["asset_choices"]
    )


def test_ball_pool_recipes_and_explicit_singletons_match_atomic_choices():
    composite = definition("CUP-BOUNCE-01")["asset_pool"]["ball"]
    atomic = definition("BALL-REFLECT-01")["asset_pool"]["ball0"]
    assert set(composite) == set(atomic)
    for name, entry in composite.items():
        actual = entry["entities"]["ball"]
        expected = atomic[name]["entities"]["ball0"]
        assert actual["asset"] == expected["asset"]
        assert actual.get("asset_choices") == expected.get("asset_choices")
    assert composite["current"]["entities"]["ball"]["asset_choices"]
    for name in ("ball_baseball", "ball_sphere"):
        assert not composite[name]["entities"]["ball"].get("asset_choices")


def test_explicit_aliases_keep_the_atomic_choice_after_ball_id_remapping():
    composite = definition("CUP-BOUNCE-01")["asset_aliases"]
    atomic = definition("BALL-REFLECT-01")["asset_aliases"]
    assert composite == {name: {"ball": selection["ball0"]} for name, selection in atomic.items()}
