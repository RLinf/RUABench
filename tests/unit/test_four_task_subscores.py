"""Chronological partial-credit contracts; scripted observations, not native rollouts."""

from copy import deepcopy
from itertools import permutations
from types import SimpleNamespace

import pytest

from rbench.runtime.environment import RBenchEnvironment
from rbench.task.base import TaskResult, TaskStatus
from rbench.task.shared.subscores import score_subtasks
from rbench.task.tasks.distillation_shutdown_model import DistillationShutdownModel
from tests.unit.test_distill_scoring_stress import episode as distill_episode
from tests.unit.test_fill_scoring_stress import make_task as fill_task
from tests.unit.test_fill_scoring_stress import state as fill_state
from tests.unit.test_fill_state_chains import advance as fill_advance
from tests.unit.test_fill_state_chains import controls, filled_stopped_task, under_stream
from tests.unit.test_leak_first_contact import in_pool
from tests.unit.test_leak_scoring_stress import episode as episode
from tests.unit.test_leak_scoring_stress import observe as leak_observe
from tests.unit.test_leak_scoring_stress import puddle_scene
from tests.unit.test_routing_retention import actual_press_episode


def assert_score(result, expected, status=TaskStatus.RUNNING):
    assert result.status == status
    assert type(result.score) is int and result.score == expected
    assert sum(v for k, v in result.metrics.items() if k.startswith("score_")) == expected
    assert (result.score == 100) == (result.status == TaskStatus.SUCCESS)


@pytest.mark.parametrize("target", [-1, 1])
def test_route_once_correct_then_changed_and_lost_keeps_both_milestones(target):
    task, state = actual_press_episode()
    task.target_branch = target
    state["entities"]["diverter"] = {"angle_rad": -target * 0.45}
    assert_score(task.evaluate(state), 50)
    # A later wrong selection is observable, but does not erase this event.
    state["entities"]["diverter"]["angle_rad"] *= -1
    assert_score(task.evaluate(state), 50)
    state["entities"]["ball"]["position"][2] = 0.5
    result = task.evaluate(state)
    assert_score(result, 50, TaskStatus.FAILURE)
    assert result.reason == "missed_route"
    assert task.evaluate(state) == result


@pytest.mark.parametrize("angle", [0.0, -0.45, 0.2, float("nan"), float("inf")])
def test_route_command_or_invalid_measurement_does_not_earn_measured_route_points(angle):
    task, state = actual_press_episode()
    task.angle_target = 0.45
    state["entities"]["diverter"] = {"angle_rad": angle}
    assert_score(task.evaluate(state), 20)


def test_route_repeated_presses_and_entry_before_dwell_do_not_add_extra_points():
    task, state = actual_press_episode()
    state["entities"]["diverter"] = {"angle_rad": 0.45}
    for count in range(1, 20):
        task.press_count = count
        assert_score(task.evaluate(state), 50)
    state["sim_time_s"] += 0.49
    assert_score(task.evaluate(state), 50)
    state["sim_time_s"] += 0.02
    assert_score(task.evaluate(state), 100, TaskStatus.SUCCESS)


def test_route_success_without_observed_route_milestone_still_gets_100():
    task, state = actual_press_episode()
    assert_score(task.evaluate(state), 20)
    state["sim_time_s"] += 0.6
    result = task.evaluate(state)
    assert_score(result, 100, TaskStatus.SUCCESS)
    assert result.metrics["score_correct_route_seen"] == 0
    assert result.metrics["score_completion"] == 80


def test_route_reset_clears_observed_milestones():
    task, state = actual_press_episode()
    task._scored_result(state, TaskResult(TaskStatus.RUNNING))
    assert task._score_history["button_triggered"]
    task.reset(SimpleNamespace(entity_specs={}), None)
    assert not any(task._score_history.values())


def test_fill_stopped_in_range_then_spilled_keeps_60_and_fails():
    task = fill_task()
    assert_score(fill_advance(task, under_stream(task, 0), 20.0), 20)
    assert_score(fill_advance(task, under_stream(task, 1), 0.1), 20)
    assert task.model.flow > 0
    assert_score(fill_advance(task, under_stream(task), 0.4), 60)
    assert task.model.flow == 0
    spilled = fill_advance(task, controls(fill_state(tilt=90)), 0.01)
    assert_score(spilled, 60, TaskStatus.FAILURE)
    assert task.model.items[0]["volume"] < task.model.minimum
    assert spilled.metrics["score_fill_stopped"] == 40
    assert spilled.metrics["score_cup_delivered"] == 0


@pytest.mark.parametrize("duration", [10.0, 17.0, 22.0])
def test_fill_stopping_outside_amount_range_does_not_earn_fill_credit(duration):
    task = fill_task()
    assert_score(fill_advance(task, under_stream(task, 0), duration), 20)
    result = fill_advance(task, under_stream(task, 1), 0.5)
    assert_score(result, 20)
    assert result.metrics["score_fill_stopped"] == 0


def test_fill_reopening_or_repeating_evaluation_does_not_erase_or_duplicate_stop_credit():
    task = filled_stopped_task()
    assert_score(fill_advance(task, under_stream(task, 0), 0.01), 60)
    assert task.model.on and not task.model.valid_stop
    sample = under_stream(task)
    sample["sim_time_s"] = task.model.time
    for _ in range(10):
        assert_score(task.evaluate(sample), 60)


def test_fill_empty_delivery_no_credit_and_real_delivery_can_be_lost_then_recovered():
    task = fill_task()
    assert_score(fill_advance(task, controls(fill_state()), 0.01), 0)
    task = filled_stopped_task()
    assert_score(fill_advance(task, controls(fill_state(0.06, 0.06)), 0.01), 80)
    airborne = controls(fill_state(0.06, 0.06))
    airborne["entities"]["work0"]["position"][2] += 0.1
    airborne["entities"]["work0"]["support_contact_n"] = {}
    airborne["entities"]["work0"]["support_contact_force_w"] = {}
    assert_score(fill_advance(task, airborne, 0.01), 60)
    assert_score(fill_advance(task, controls(fill_state(0.06, 0.06)), 0.01), 80)
    assert_score(fill_advance(task, controls(fill_state(0.06, 0.06)), 0.5), 100, TaskStatus.SUCCESS)


def test_fill_reset_clears_history_without_changing_thresholds():
    task = filled_stopped_task()
    assert all(task._score_history.values())
    task._reset_process(0)
    assert not any(task._score_history.values())
    assert_score(fill_advance(task, controls(fill_state()), 0.01), 0)
    assert (task.model.minimum, task.model.maximum) == (176.0, 208.0)


@pytest.mark.parametrize("order", list(permutations((0, 1, "valve"))))
def test_leak_subtasks_are_independent_of_order(episode, order):
    task, state = episode
    good = deepcopy(state)
    state["entities"]["valve"]["angle_rad"] = 0.0
    for i in (0, 1):
        state["entities"][f"work{i}"]["grasped"] = True
    assert_score(leak_observe(task, state, 0.005), 0)
    expected = 0
    for step, action in enumerate(order, 1):
        if action == "valve":
            state["entities"]["valve"] = deepcopy(good["entities"]["valve"])
            expected += 20
        else:
            state["entities"][f"work{action}"] = deepcopy(good["entities"][f"work{action}"])
            expected += 30
        assert_score(leak_observe(task, state, step * 0.02), expected)
    assert_score(leak_observe(task, state, 0.7), 100, TaskStatus.SUCCESS)


@pytest.mark.parametrize("wet_index", [0, 1])
def test_leak_first_wetting_fails_but_other_dry_delivery_and_closed_valve_keep_credit(
    episode, wet_index
):
    task, state = episode
    assert_score(leak_observe(task, state, 0.005), 80)
    puddle_scene(task, state)
    in_pool(task, state, wet_index)
    result = leak_observe(task, state, 0.01)
    assert_score(result, 50, TaskStatus.FAILURE)
    assert result.reason == "quality_failure"
    assert result.metrics[f"score_parcel{wet_index}_delivered_dry"] == 0
    assert result.metrics[f"score_parcel{1 - wet_index}_delivered_dry"] == 30


def test_leak_displaced_parcel_and_reopened_valve_lose_current_state_credit(episode):
    task, state = episode
    assert_score(leak_observe(task, state, 0.005), 80)
    state["entities"]["work0"]["grasped"] = True
    assert_score(leak_observe(task, state, 0.01), 50)
    state["entities"]["valve"]["angle_rad"] = 0.0
    assert_score(leak_observe(task, state, 0.015), 30)


def test_distill_real_extinction_then_excess_volume_keeps_operation_credit():
    task, state = distill_episode()
    cap = state["entities"]["snuffer"]
    task.origins = {"snuffer": [0, 0, cap["position"][2] - 0.03]}
    task.model = DistillationShutdownModel()
    task.latest = task.model.observe()
    cap["grasped"] = True
    cap["contact_force_n"]["robot_n"] = 0.3
    assert_score(task.evaluate(state), 10)
    covered = bool(task._current_seating(state)["covered"])
    assert covered
    task.latest = task.model.advance(0.1, covered=covered)
    assert_score(task.evaluate(state), 10)  # Covered, but flame has not gone out.
    task.latest = task.model.advance(0.21, covered=covered)
    assert_score(task.evaluate(state), 30)
    cap["grasped"] = False
    cap["contact_force_n"]["robot_n"] = 0.0
    assert_score(task.evaluate(state), 40)
    task.latest["receiver_ml"] = 2.3
    result = task.evaluate(state)
    assert_score(result, 40, TaskStatus.FAILURE)
    assert result.reason == "excess_distillate"


def test_distill_touch_without_lift_is_not_pickup_with_insufficient_collection():
    task, state = distill_episode(xy=0.1)
    cap = state["entities"]["snuffer"]
    task.origins = {"snuffer": list(cap["position"])}
    task.latest["flame_on"] = True
    task.latest["receiver_ml"] = 1.0
    cap["grasped"] = True
    cap["contact_force_n"]["robot_n"] = 0.3
    assert_score(task.evaluate(state), 0)
    cap["position"][2] += 0.03
    assert_score(task.evaluate(state), 10)
    cap["position"][2] = 0.5
    cap["grasped"] = False
    task.failure = "snuffer_lost"
    assert_score(task.evaluate(state), 10, TaskStatus.FAILURE)


def test_distill_releasing_without_upward_support_cannot_earn_placement_credit():
    task, state = distill_episode(support=0)
    assert_score(task.evaluate(state), 20)
    assert task.evaluate(state).metrics["score_snuffer_released"] == 0


def test_distill_success_without_pickup_history_is_full_and_reset_clears_history():
    task, state = distill_episode()
    assert_score(task.evaluate(state), 30)
    state["sim_time_s"] = 0.71
    result = task.evaluate(state)
    assert_score(result, 100, TaskStatus.SUCCESS)
    assert result.metrics["score_snuffer_picked_up"] == 0
    assert result.metrics["score_completion"] == 20
    task._score_history["snuffer_picked_up"] = True
    task.reset_state()
    assert not task._score_history["snuffer_picked_up"]


@pytest.mark.parametrize(
    "points",
    [
        {"a": 20, "b": 30},
        {"a": 20, "b": 40, "c": 20},
        {"a": 30, "b": 30, "c": 20},
        {"a": 50, "b": 10, "c": 20, "d": 10},
    ],
)
def test_success_is_authoritative_even_when_no_subtask_was_observed(points):
    result = score_subtasks(TaskResult(TaskStatus.SUCCESS), dict.fromkeys(points, False), points)
    assert_score(result, 100, TaskStatus.SUCCESS)
    assert result.metrics["score_completion"] == 100


@pytest.mark.parametrize("previous_score", [0, 20, 50, 60, 80])
def test_expert_abort_preserves_partial_score_and_metrics(previous_score, monkeypatch):
    previous = TaskResult(
        TaskStatus.RUNNING, metrics={"score_operation": previous_score}, score=previous_score
    )
    slot = SimpleNamespace(
        task=SimpleNamespace(retain_partial_score_on_expert_failure=True),
        result=previous,
        expert=SimpleNamespace(failure="planner_failed"),
        motion=SimpleNamespace(status="failed"),
    )
    env = RBenchEnvironment.__new__(RBenchEnvironment)
    outcomes = []
    monkeypatch.setattr(env, "event", lambda *a, **k: None)
    monkeypatch.setattr(env, "finish_slot", lambda _, outcome: outcomes.append(outcome))
    env._check_expert_failure(slot, 0.5)
    assert_score(slot.result, previous_score, TaskStatus.FAILURE)
    assert slot.result.metrics == previous.metrics
    assert outcomes == ["expert_failed"]


def test_route_observed_without_button_still_earns_route_partial_but_cannot_succeed():
    task, state = actual_press_episode(pressed=False)
    state["entities"]["diverter"] = {"angle_rad": 0.45}
    assert_score(task.evaluate(state), 30)
    state["sim_time_s"] += 1.0
    assert_score(task.evaluate(state), 30)
    state["entities"]["ball"]["position"][2] = 0.5
    assert_score(task.evaluate(state), 30, TaskStatus.FAILURE)


def test_control_error_cannot_replace_already_verified_success(monkeypatch):
    result = TaskResult(TaskStatus.SUCCESS, metrics={"score_completion": 100})
    slot = SimpleNamespace(
        task=SimpleNamespace(retain_partial_score_on_expert_failure=True),
        result=result,
        expert=SimpleNamespace(failure="late_control_error"),
        motion=SimpleNamespace(status="failed"),
    )
    env = RBenchEnvironment.__new__(RBenchEnvironment)
    outcomes = []
    monkeypatch.setattr(env, "event", lambda *a, **k: None)
    monkeypatch.setattr(env, "finish_slot", lambda _, outcome: outcomes.append(outcome))
    env._check_expert_failure(slot, 0.5)
    assert slot.result == result
    assert_score(slot.result, 100, TaskStatus.SUCCESS)
    assert outcomes == ["success"]


def test_control_error_before_any_observation_has_zero_score(monkeypatch):
    slot = SimpleNamespace(
        task=SimpleNamespace(),
        result=None,
        expert=SimpleNamespace(failure="planner_failed"),
        motion=SimpleNamespace(status="failed"),
    )
    env = RBenchEnvironment.__new__(RBenchEnvironment)
    monkeypatch.setattr(env, "event", lambda *a, **k: None)
    monkeypatch.setattr(env, "finish_slot", lambda *a: None)
    env._check_expert_failure(slot, 0.0)
    assert_score(slot.result, 0, TaskStatus.FAILURE)
