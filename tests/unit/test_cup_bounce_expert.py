"""Reference-policy handoff regressions; task scoring is not patched."""

from copy import deepcopy

import pytest

from tests.unit.test_cup_bounce_stages import body, scene


@pytest.mark.parametrize("shift", [(0, 0, 0), (0.01, -0.01, 0)])
def test_loading_target_matches_sampled_ramp_without_lateral_offset(shift):
    task, state = scene()
    task.loading_position = [a + b for a, b in zip(task.loading_position, shift)]
    target = task.expert_target("loading_site", state, {}, {})
    assert tuple(target["position"]) == tuple(task.loading_position)
    assert target["floor_z"] + state["entities"]["ball"]["half_size"][2] == pytest.approx(
        task.loading_position[2]
    )


def test_round_ball_delivery_preserves_observed_grasp_orientation():
    task, state = scene()
    state["entities"]["ball"]["orientation_wxyz"] = (0.5, 0.5, 0.5, 0.5)
    step = {"skill": "move", "target_query": "ball_side_entry"}
    before = deepcopy(step)
    command = task.expert_step(step, state)
    assert command["orientation_wxyz"] == (0.5, 0.5, 0.5, 0.5)
    assert command["orientation_tolerance_rad"] > 3.14159
    assert step == before


@pytest.mark.parametrize("parked", [(), (0,), (1,), (0, 1)])
def test_remaining_cups_include_the_unsearched_cup_and_skip_parked_cups(parked):
    task, state = scene()
    for i in parked:
        pad = f"pad{i}"
        state["entities"][f"cup{i}"].update(
            body([*state["entities"][pad]["position"][:2], 0.83], pad)
        )
    targets, ready = task.expert_targets("remaining_cups", state, set(), {})
    assert ready
    assert {(t["object_id"], t["target_id"]) for t in targets} == {
        (f"cup{i}", f"pad{i}") for i in range(2) if i not in parked
    }
