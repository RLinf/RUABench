from math import cos, radians, sin
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.storage import ColdRetrieveTask


@pytest.fixture
def episode():
    # Observed geometry and forces for predicate tests, without a physics rollout.
    task = ColdRetrieveTask.__new__(ColdRetrieveTask)
    task.config = OmegaConf.create(
        {
            "target_id": "food0",
            "retained_ids": ["food1"],
            "required_dwell_s": 0.5,
            "temperature_limit_c": 10,
            "door_closed_angle_rad": 0.05,
            "door_open_angle_rad": 0.5,
        }
    )
    task.open_time_s = 0
    task.temperatures = {"food0": 4, "food1": 4}
    task.peak_temperatures = dict(task.temperatures)
    task.since = None
    task.definitions = (SimpleNamespace(entity_id="cabinet", parameters={}),)
    state = {
        "sim_time_s": 0,
        "entities": {
            "food0": {
                "position": (0, 0, 0.87),
                "half_size": (0.0186, 0.0186, 0.07),
                "rotation": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
                "velocity": (0, 0, 0),
                "support_contact_n": {"delivery": 1},
            },
            "delivery": {
                "position": (0, 0, 0.8),
                "floor_z": 0.8,
                "half_size": (0.0528, 0.066, 0.002),
            },
            "cabinet": {"position": (0, 0, 0.8)},
            "cold_door": {"angle_rad": 0},
            "food1": {"position": (0, 0, 0.85), "support_contact_n": {"cabinet": 1}},
        },
    }
    return task, state


def test_cold_score_keeps_milestones_and_uses_live_success_window(episode):
    task, state = episode
    state["entities"]["cabinet"]["position"] = (0.3, 0, 0.8)
    state["entities"]["food1"]["position"] = (0.3, 0, 0.85)
    target = state["entities"]["food0"]
    target.update(position=(0.3, 0, 0.87), support_contact_n={"cabinet": 1})
    assert task.evaluate(state).score == 0
    state["entities"]["cold_door"]["angle_rad"] = 0.6
    assert task.evaluate(state).score == 10
    target.update(position=(0.15, 0, 0.87), support_contact_n={})
    assert task.evaluate(state).score == 45
    target.update(position=(0, 0, 0.87), support_contact_n={"delivery": 1})
    assert task.evaluate(state).score == 75
    state["entities"]["cold_door"]["angle_rad"] = 0
    assert task.evaluate(state).score == 90
    target["velocity"] = (0.04, 0, 0)
    state["sim_time_s"] = 0.4
    result = task.evaluate(state)
    assert result.score == 90
    assert not result.metrics["current_subtask_r3"]
    assert task.since is None
    target["velocity"] = (0, 0, 0)
    state["sim_time_s"] = 0.5
    task.evaluate(state)
    state["sim_time_s"] = 0.999
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 1
    assert task.evaluate(state).score == 100


def test_overheating_retains_previously_earned_cold_score(episode):
    task, state = episode
    state["entities"]["cabinet"]["position"] = (0.3, 0, 0.8)
    state["entities"]["food1"]["position"] = (0.3, 0, 0.85)
    state["entities"]["cold_door"]["angle_rad"] = 0.6
    assert task.evaluate(state).score == 75
    task.peak_temperatures["food1"] = 10.001
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "remaining_food_overheated"
    assert result.score == 75
    assert not result.metrics["current_subtask_r5"]


def test_cold_reset_clears_credit_and_thermal_history(episode):
    task, state = episode
    task.config.initial_temperature_c = 4
    state["entities"]["cold_door"]["angle_rad"] = 0.6
    task.evaluate(state)
    task.reset_state()
    state["entities"]["cold_door"]["angle_rad"] = 0
    state["entities"]["food0"]["support_contact_n"] = {}
    assert task.evaluate(state).score == 0


def set_bottle_tilt(bottle, degrees):
    c, s = cos(radians(degrees)), sin(radians(degrees))
    x, y, z = bottle["half_size"]
    extent_z = abs(s) * y + abs(c) * z
    bottle.update(
        position=(*bottle["position"][:2], 0.8 + extent_z),
        rotation=((1, 0, 0), (0, c, -s), (0, s, c)),
        extents=(x, abs(c) * y + abs(s) * z, extent_z),
    )


@pytest.mark.parametrize(
    ("local_xy", "accepted"),
    [
        ((0, 0.04), True),
        ((0.0328, 0.046), True),
        ((-0.0328, -0.046), True),
        ((0.033, 0), False),
        ((0, -0.0461), False),
    ],
)
def test_delivery_region_follows_actual_pad_rotation_and_size(episode, local_xy, accepted):
    task, state = episode
    c, s = cos(0.5), sin(0.5)
    x, y = local_xy
    state["entities"]["delivery"].update(
        position=(0.3, -0.4, 0.8), rotation=((c, -s, 0), (s, c, 0), (0, 0, 1))
    )
    state["entities"]["food0"]["position"] = (0.3 + c * x - s * y, -0.4 + s * x + c * y, 0.8725)
    assert task.delivered(state) == accepted


@pytest.mark.parametrize(
    ("degrees", "accepted"), [(0, True), (10, True), (10.1, False), (90, False), (180, False)]
)
def test_delivery_requires_bottle_upward_even_with_valid_contact(episode, degrees, accepted):
    task, state = episode
    set_bottle_tilt(state["entities"]["food0"], degrees)
    assert task.delivered(state) == accepted
    assert task.expert_condition("food_delivered", state, None, None) == accepted


@pytest.mark.parametrize(
    "change",
    [
        {"grasped": True},
        {"support_contact_n": {"delivery": 0}},
        {"contact_force_n": {"left_finger_n": 0.1}},
        {"velocity": (0.02, 0.02, 0.02)},
        {"position": (0, 0, 0.9)},
    ],
)
def test_upright_bottle_still_requires_delivery_guards(episode, change):
    task, state = episode
    state["entities"]["food0"].update(change)
    assert not task.delivered(state)


def test_going_sideways_restarts_success_dwell(episode):
    task, state = episode
    bottle = state["entities"]["food0"]
    bottle["position"] = (0, 0.04, 0.8725)
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 0.4
    set_bottle_tilt(bottle, 90)
    assert task.evaluate(state).status == TaskStatus.RUNNING
    assert task.since is None
    state["sim_time_s"] = 0.5
    set_bottle_tilt(bottle, 0)
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 0.999
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 1
    assert task.evaluate(state).status == TaskStatus.SUCCESS
