"""Relocated low parts may score; live support and patrol safety still apply.

These tests supply measured states to production predicates, not native physics.
"""

from math import pi
from types import SimpleNamespace

import pytest

from rbench.task.base import TaskStatus
from rbench.task.tasks.track_pack import _RecoveryTrack
from tests.unit.test_track_clear_scoring import make_episode, recover


def ready_episode():
    task, state = make_episode(3)
    for name in task.remove_ids:
        recover(state, name)
    task.travel = task._supported_travel = 2 * pi
    return task, state


@pytest.mark.parametrize(
    "position",
    [
        (0.2, 0.008, 0.82),
        (0.2, 0.008001, 0.82),
        (0.2, 0.02, 0.82),
        (0.0, 0.2, 0.82),
        (-0.2, 0.0, 0.82),
    ],
)
def test_relocated_supported_low_part_earns_credit_and_final_success(position):
    task, state = ready_episode()
    state["entities"]["low"]["position"] = position
    assert task.low_obstacles_in_place(state)
    assert task.placement_intact(state)
    result = task.evaluate(state)
    assert result.metrics["score_low_in_place"] == 10
    assert result.score == 90 and result.status == TaskStatus.RUNNING
    state["sim_time_s"] = 0.49
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 0.5
    result = task.evaluate(state)
    assert result.status == TaskStatus.SUCCESS and result.score == 100


@pytest.mark.parametrize(
    "change",
    [
        {"grasped": True},
        {"contact_force_n": {"left_finger_n": 0.08}},
        {"contact_force_n": {"right_finger_n": 0.08}},
        {"velocity": (0.025, 0.0, 0.0)},
        {"support_contact_n": {}},
        {"support_contact_n": {"recovery": 1.0}},
        {"support_contact_n": {"track": 0.005}},
        {"position": (0.4, 0.0, 0.82)},
        {"position": (0.2, 0.02, 0.85)},
        {"position": (float("nan"), 0.02, 0.82)},
        {"position": (0.2, float("inf"), 0.82)},
    ],
)
def test_removing_origin_limit_preserves_live_placement_requirements(change):
    task, state = ready_episode()
    low = state["entities"]["low"]
    low["position"] = (0.2, 0.02, 0.82)
    low.update(change)
    assert not task.low_obstacles_in_place(state)
    for now in (0.0, 0.5, 1.0):
        state["sim_time_s"] = now
        result = task.evaluate(state)
        assert result.status != TaskStatus.SUCCESS
        assert result.metrics["score_low_in_place"] == 0


def test_relocated_part_support_gap_keeps_grace_but_restarts_final_dwell():
    task, state = ready_episode()
    low = state["entities"]["low"]
    low["position"] = (0.2, 0.02, 0.82)
    assert task.evaluate(state).score == 90
    low["support_contact_n"] = {}
    state["sim_time_s"] = 0.4
    assert task.placement_intact(state)  # Contact-gap guard has no origin limit either.
    assert task.evaluate(state).score == 80
    low["support_contact_n"] = {"track": 1.0}
    for now, expected in [
        (0.5, TaskStatus.RUNNING),
        (0.99, TaskStatus.RUNNING),
        (1.0, TaskStatus.SUCCESS),
    ]:
        state["sim_time_s"] = now
        assert task.evaluate(state).status == expected


@pytest.mark.parametrize("fault", ["train_hit_obstacle", "cart_manually_carried", "cart_derailed"])
def test_relocated_low_parts_do_not_bypass_patrol_failures(fault):
    task, state = ready_episode()
    state["entities"]["low"]["position"] = (0.2, 0.02, 0.82)
    cart = state["entities"]["cart"]
    if fault == "train_hit_obstacle":
        cart["support_contact_n"] = {"low": 0.1}
    elif fault == "cart_manually_carried":
        cart["grasped"] = True
    else:
        cart["position"][0] = 0.4
    result = task.evaluate(state)
    assert (result.status, result.reason) == (TaskStatus.FAILURE, fault)


@pytest.mark.parametrize("offset,accepted", [(0.004, True), (0.02, True)])
def test_composite_also_allows_supported_low_obstacle_motion(offset, accepted):
    task, state = make_episode(3, _RecoveryTrack)
    task.carton = SimpleNamespace(cargo_inside=lambda name, state: True)
    task.recovery_complete = True
    task.travel = 2 * pi
    state["entities"]["low"]["position"] = (0.2, offset, 0.82)
    assert task.low_obstacles_in_place(state) == accepted
    assert task.placement_intact(state) == accepted
    task.evaluate(state)
    state["sim_time_s"] = 0.5
    result = task.evaluate(state)
    assert (result.status == TaskStatus.SUCCESS) == accepted
