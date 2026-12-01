"""Optional low obstacles can be safely released on the table."""

import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_track_clear_low_destinations import boxed_episode


def table_episode():
    task, state = boxed_episode()
    state["entities"]["table_support"] = {"floor_z": 0.8}
    state["entities"]["low"].update(
        position=[-0.4, -0.3, 0.804],
        support_contact_n={"table_support": 0.01},
        support_contact_force_w={"table_support": [0, 0, 0.01]},
    )
    return task, state


def test_table_low_receives_same_ten_points_and_allows_final_success():
    task, state = table_episode()
    assert task.low_obstacles_in_place(state)
    assert task.placement_intact(state)
    assert task.evaluate(state).metrics["score_low_in_place"] == 10
    state["sim_time_s"] = 0.5
    result = task.evaluate(state)
    assert result.status == TaskStatus.SUCCESS and result.score == 100
    assert "low" not in task.remove_ids


@pytest.mark.parametrize(
    "change",
    [
        {"grasped": True},
        {"grasped": None},
        {"contact_force_n": {}},
        {"contact_force_n": {"robot_n": 0.05}},
        {"velocity": [0.025, 0, 0]},
        {"support_contact_n": {}},
        {"support_contact_n": {"table_support": float("inf")}},
        {"support_contact_force_w": {"table_support": [0.01, 0, 0]}},
        {"support_contact_force_w": {"table_support": [0, 0, -0.01]}},
        {"support_contact_force_w": {"table_support": [0, 0, float("nan")]}},
        {"position": [-0.4, -0.3, 0.85]},  # Stale force cannot validate free flight.
        {"position": [-0.4, -0.3, 0.79]},
    ],
)
def test_table_permission_still_requires_released_supported_rest(change):
    task, state = table_episode()
    state["entities"]["low"].update(change)
    assert not task.low_obstacles_in_place(state)
    assert task.evaluate(state).metrics["score_low_in_place"] == 0


def test_table_contact_loss_restarts_final_dwell_but_can_recover():
    task, state = table_episode()
    task.evaluate(state)
    state["sim_time_s"] = 0.4
    state["entities"]["low"]["support_contact_n"] = {}
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["entities"]["low"]["support_contact_n"] = {"table_support": 0.01}
    for now, expected in [
        (0.5, TaskStatus.RUNNING),
        (0.99, TaskStatus.RUNNING),
        (1.0, TaskStatus.SUCCESS),
    ]:
        state["sim_time_s"] = now
        assert task.evaluate(state).status == expected


def test_table_permission_never_waives_train_collision():
    task, state = table_episode()
    task.collisions = 1
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "train_hit_obstacle"


def test_high_obstacle_on_table_still_fails_required_recovery():
    task, state = table_episode()
    high = state["entities"][task.remove_ids[0]]
    high.update(position=[-0.4, 0.3, 0.82], support_contact_n={"table_support": 1.0})
    for now in (0, 0.5, 1):
        state["sim_time_s"] = now
        assert task.evaluate(state).status != TaskStatus.SUCCESS
