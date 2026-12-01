"""Low-obstacle relocation uses production geometry, support and score predicates."""

from itertools import product
from math import pi
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_track_pack_stages import body, observe, scene


def boxed_low(count=3):
    task, state = scene(count)
    task.parts["low"] = NS(parameters={})
    task.cargo_corners["low"] = np.asarray(list(product([-0.01, 0.01], repeat=3)))
    state["entities"]["low"] = body([0.08, 0.2, 0.835], "base")
    return task, state


@pytest.mark.parametrize("count", [3, 4])
def test_low_in_carton_is_optional_and_can_complete(count):
    task, state = boxed_low(count)
    before = task.cargo_ids
    assert task.track.low_obstacles_in_place(state)
    assert task.track.placement_intact(state)
    assert task.low_inside_carton("low", state)
    assert not task.cargo_inside("low", state)
    task.track.travel = 2 * pi
    for now in (0, 0.21, 2.01):
        result = observe(task, state, now)
    assert result.status == TaskStatus.SUCCESS
    assert result.score == 100 and result.metrics["score_packed"] == 40
    assert task.cargo_ids == before and len(task.credited_cargo) == count


@pytest.mark.parametrize(
    "fault",
    [
        "unknown_support",
        "floor",
        "air",
        "held",
        "robot",
        "missing_robot",
        "outside",
        "above",
        "below",
        "motion",
        "side",
        "down",
        "no_vector",
        "nan_force",
        "nan_position",
    ],
)
def test_invalid_low_destination_never_satisfies_low_score_or_final(fault):
    task, state = boxed_low()
    low = state["entities"]["low"]
    if fault in {"unknown_support", "floor", "air"}:
        low["support_contact_n"] = {fault: 1}
        low["support_contact_force_w"] = {fault: [0, 0, 1]}
    elif fault == "held":
        low["grasped"] = True
    elif fault == "robot":
        low["contact_force_n"]["robot_n"] = 0.1
    elif fault == "missing_robot":
        del low["contact_force_n"]
    elif fault == "outside":
        low["position"][0] = 0.13
    elif fault == "above":
        low["position"][2] = 1.0
    elif fault == "below":
        low["position"][2] = 0.81
    elif fault == "motion":
        low["velocity"][0] = 0.1
    elif fault == "side":
        low["support_contact_force_w"]["base"] = [1, 0, 0]
    elif fault == "down":
        low["support_contact_force_w"]["base"] = [0, 0, -1]
    elif fault == "no_vector":
        del low["support_contact_force_w"]
    elif fault == "nan_force":
        low["support_contact_n"]["base"] = float("nan")
    else:
        low["position"][0] = float("nan")
    assert not task.track.low_obstacles_in_place(state)
    assert not task.track.placement_intact(state)
    task.track.travel = 2 * pi
    for now in (0, 0.21, 2.01):
        result = observe(task, state, now)
    assert result.status != TaskStatus.SUCCESS
    assert result.metrics["score_low_safe"] == 0


def test_real_support_chain_accepts_low_stacked_on_contained_high():
    task, state = boxed_low()
    low, high = state["entities"]["low"], state["entities"]["high0"]
    low["position"] = [-0.06, 0.2, 0.855]
    high["position"][2] = 0.835
    low["support_contact_n"] = {"high0": 1}
    low["support_contact_force_w"] = {"high0": [0, 0, 1]}
    high["support_contact_n"] = {"base": 2}
    high["support_contact_force_w"] = {"base": [0, 0, 2]}
    assert task.low_inside_carton("low", state)
    high["grasped"] = True
    assert not task.low_inside_carton("low", state)
    high["grasped"] = False
    high["position"][0] = -0.4
    assert not task.low_inside_carton("low", state)


def test_unrooted_support_cycle_is_not_carton_support():
    task, state = boxed_low()
    low, high = state["entities"]["low"], state["entities"]["high0"]
    low["support_contact_n"] = {"high0": 1}
    low["support_contact_force_w"] = {"high0": [0, 0, 1]}
    high["support_contact_n"] = {"low": 1}
    high["support_contact_force_w"] = {"low": [0, 0, 1]}
    assert not task.low_inside_carton("low", state)


def test_boxed_low_uses_carton_local_geometry_and_relative_velocity():
    task, state = boxed_low()
    rotation = np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    base = state["entities"]["base"]
    base["rotation"] = rotation.tolist()
    low = state["entities"]["low"]
    low["rotation"] = rotation.tolist()
    low["position"] = (np.asarray(base["position"]) + rotation @ [0.105, 0.06, 0.015]).tolist()
    for n in ("base", "low"):
        state["entities"][n]["velocity"] = [0, 0.1, 0]
    assert task.low_inside_carton("low", state)
    # World-space origin checks or world-speed limits would reject this.
    for n in task.cargo_ids:
        state["entities"][n]["velocity"] = [0, 0.1, 0]
    # Contact-gap placement uses the same low predicate; test highs separately.
    low["velocity"] = [0, 0.14, 0]
    assert not task.low_inside_carton("low", state)


def test_low_lost_after_patrol_completion_remains_a_live_requirement():
    task, state = boxed_low()
    task.track.travel = 2 * pi
    state["entities"]["east"]["angle"] = 0.7
    for now in (0, 0.21, 0.51):
        observe(task, state, now)
    assert task.track_complete
    state["entities"]["low"]["support_contact_n"] = {"table": 1}
    state["entities"]["east"]["angle"] = 0
    observe(task, state, 1)
    result = observe(task, state, 3.01)
    assert result.status != TaskStatus.SUCCESS and result.metrics["score_low_safe"] == 0


def test_missing_high_cannot_be_replaced_by_optional_low():
    task, state = boxed_low()
    state["entities"]["high0"]["position"][0] = -0.4
    for now in (0, 0.21):
        result = observe(task, state, now)
    assert task.low_inside_carton("low", state)
    assert result.metrics["score_packed"] == 26
    assert "low" not in task.credited_cargo


def test_light_low_asset_support_is_not_rejected_by_heavy_cargo_threshold():
    task, state = boxed_low()
    low = state["entities"]["low"]
    low["support_contact_n"]["base"] = 0.004
    low["support_contact_force_w"]["base"] = [0, 0, 0.004]
    assert task.low_inside_carton("low", state)
    low["support_contact_n"]["base"] = 0.0005
    low["support_contact_force_w"]["base"] = [0, 0, 0.0005]
    assert not task.low_inside_carton("low", state)


def test_stale_upward_contact_cannot_keep_an_airborne_low_in_box():
    task, state = boxed_low()
    assert task.low_inside_carton("low", state)
    state["entities"]["low"]["position"][2] += 0.02
    # The entire mesh is still inside, and the prior contact record remains.
    assert not task.low_inside_carton("low", state)


@pytest.mark.parametrize("count", [3, 4])
def test_low_on_table_scores_without_becoming_required_cargo(count):
    task, state = boxed_low(count)
    task.track.recovery_vertices = {"low": task.cargo_corners["low"]}
    state["entities"]["table_support"] = {"floor_z": 0.8}
    state["entities"]["low"] = body([0.3, -0.3, 0.81], "table_support")
    assert task.track.low_obstacles_in_place(state)
    assert task.track.placement_intact(state)
    assert not task.cargo_inside("low", state)
    task.track.travel = 2 * pi
    for now in (0, 0.21, 2.01):
        result = observe(task, state, now)
    assert result.status == TaskStatus.SUCCESS
    assert result.metrics["score_low_safe"] == 10
    assert result.metrics["score_packed"] == 40
    assert len(task.credited_cargo) == count


@pytest.mark.parametrize("fault", ["held", "moving", "side_contact", "floating", "no_contact"])
def test_table_low_must_be_released_and_really_settled(fault):
    task, state = boxed_low()
    task.track.recovery_vertices = {"low": task.cargo_corners["low"]}
    state["entities"]["table_support"] = {"floor_z": 0.8}
    low = state["entities"]["low"] = body([0.3, -0.3, 0.81], "table_support")
    if fault == "held":
        low["grasped"] = True
    elif fault == "moving":
        low["velocity"][0] = 0.03
    elif fault == "side_contact":
        low["support_contact_force_w"]["table_support"] = [1, 0, 0]
    elif fault == "floating":
        low["position"][2] += 0.02
    else:
        low["support_contact_n"] = {}
    assert not task.track.low_obstacles_in_place(state)
    assert not task.track.placement_intact(state)
    task.track.travel = 2 * pi
    for now in (0, 0.21, 2.01):
        result = observe(task, state, now)
    assert result.status != TaskStatus.SUCCESS
    assert result.metrics["score_low_safe"] == 0
