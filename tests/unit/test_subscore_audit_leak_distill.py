"""Adversarial score review: known failures, malformed end frames, and reset."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_distill_scoring_stress import episode as distill_episode
from tests.unit.test_leak_scoring_stress import episode as episode
from tests.unit.test_leak_scoring_stress import observe


@pytest.mark.parametrize("reason", ["snuffer_lost", "boiler_dry", "excess_distillate"])
@pytest.mark.parametrize(
    "damaged_field",
    [
        "snuffer_missing",
        "lamp_missing",
        "rotation_missing",
        "velocity_missing",
        "position_nan",
        "rotation_nan",
    ],
)
def test_known_distill_failure_survives_incomplete_final_pose(reason, damaged_field):
    task, state = distill_episode()
    task._score_history = {"snuffer_picked_up": True}
    task.latest["flame_on"] = True
    if reason == "snuffer_lost":
        task.failure = reason
    elif reason == "excess_distillate":
        task.latest["receiver_ml"] = 2.3
    else:
        task.latest["failure"] = reason
    cap = state["entities"]["snuffer"]
    if damaged_field == "snuffer_missing":
        del state["entities"]["snuffer"]
    elif damaged_field == "lamp_missing":
        del state["entities"]["lamp"]
    elif damaged_field == "rotation_missing":
        del cap["rotation"]
    elif damaged_field == "velocity_missing":
        del cap["velocity"]
    elif damaged_field == "position_nan":
        cap["position"][0] = float("nan")
    else:
        cap["rotation"][0][0] = float("nan")
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == reason
    assert result.score == 10
    assert result.metrics["score_snuffer_picked_up"] == 10
    assert result.metrics["score_snuffer_released"] == 0


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1.0])
def test_distill_invalid_hand_force_cannot_award_pickup_or_release(invalid):
    task, state = distill_episode()
    cap = state["entities"]["snuffer"]
    task.origins = {"snuffer": [0, 0, cap["position"][2] - 0.1]}
    cap["grasped"] = True
    cap["contact_force_n"]["robot_n"] = invalid
    task.latest["flame_on"] = True
    assert task.evaluate(state).score == 0
    cap["grasped"] = False
    assert task.evaluate(state).score == 0


def test_distill_reset_clears_partial_and_uses_same_root_origin_as_pose():
    task, state = distill_episode(xy=0.1)
    cap = state["entities"]["snuffer"]
    origin = (0.1, 0.0, cap["position"][2] - 0.03)
    task.origins = {"snuffer": origin}
    task.definitions = [
        SimpleNamespace(entity_id="snuffer", role="movable", position=origin, parameters={})
    ]
    task._score_history = {"snuffer_picked_up": True}
    poses = {}
    task.reset(
        SimpleNamespace(set_initial_pose=lambda name, pos, quat: poses.update({name: pos})), None
    )
    assert poses["snuffer"] == task.origins["snuffer"]
    cap["position"] = list(poses["snuffer"])
    cap["grasped"] = True
    cap["contact_force_n"]["robot_n"] = 0.3
    assert task.evaluate(state).score == 0
    cap["position"][2] += 0.03
    assert task.evaluate(state).metrics["score_snuffer_picked_up"] == 10


def test_leak_repeated_evaluation_is_inventory_pure_and_score_does_not_accumulate(episode):
    task, state = episode
    result = observe(task, state, 0.0)
    inventory = deepcopy(task.model.observe())
    for _ in range(8):
        repeated = task.evaluate(state)
        assert repeated.score == result.score == 80
        assert repeated.status == TaskStatus.RUNNING
        assert task.model.observe() == inventory


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -0.1])
def test_leak_invalid_contact_drops_only_affected_parcel_credit(episode, invalid):
    task, state = episode
    observe(task, state, 0.0)
    state["entities"]["work0"]["contact_force_n"]["robot_n"] = invalid
    result = task.evaluate(state)
    assert result.score == 50
    assert result.metrics["score_parcel0_delivered_dry"] == 0
    assert result.metrics["score_parcel1_delivered_dry"] == 30
    assert result.metrics["score_valve_closed"] == 20


def test_known_distill_failure_preserves_both_independent_valid_history_items():
    task, state = distill_episode()
    task._score_history = {"snuffer_picked_up": True}
    task.failure = "snuffer_lost"
    state["entities"].clear()
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "snuffer_lost"
    assert result.score == 30
    assert result.metrics["score_snuffer_picked_up"] == 10
    assert result.metrics["score_flame_extinguished"] == 20
    assert result.metrics["score_snuffer_released"] == 0


def test_running_distill_with_missing_cap_does_not_hide_schema_error():
    task, state = distill_episode()
    del state["entities"]["snuffer"]
    with pytest.raises(KeyError):
        task.evaluate(state)


@pytest.mark.parametrize("flame", [None, 0, "", float("nan")])
def test_missing_or_invalid_flame_evidence_does_not_award_extinction_credit(flame):
    task, state = distill_episode(xy=0.1)
    task.latest["flame_on"] = flame
    assert task.evaluate(state).metrics["score_flame_extinguished"] == 0


def test_known_distill_failure_does_not_advance_completion_timer():
    task, state = distill_episode()
    task.since = 0.2
    task.failure = "snuffer_lost"
    state["sim_time_s"] = 1.0
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert task.since == 0.2
