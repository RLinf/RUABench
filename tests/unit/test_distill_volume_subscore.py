"""One observed-liquid predicate feeds both partial credit and task completion."""

from copy import deepcopy

import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_distill_scoring_stress import episode


def at(task, state, time, **observed):
    state["sim_time_s"] = time
    task.latest.update(observed)
    return task.evaluate(state)


def confirm(task, state, **observed):
    at(task, state, 0.0, **observed)
    return at(task, state, 0.71)


@pytest.mark.parametrize(
    "received,expected",
    [
        (1.799999, 0),
        (1.8, 50),
        (2.0, 50),
        (2.2, 50),
        (2.200001, 0),
        (float("nan"), 0),
        (float("inf"), 0),
    ],
)
def test_actual_volume_boundaries_after_observed_stability(received, expected):
    task, state = episode(xy=0.1)
    result = confirm(task, state, receiver_ml=received)
    assert result.metrics["score_distillate_in_range"] == expected
    assert result.status != TaskStatus.SUCCESS  # Cap is not placed.


@pytest.mark.parametrize("pending", [0.0, 0.3, 10.0, -1.0, float("nan"), float("inf")])
@pytest.mark.parametrize("legacy_settled", [False, True])
def test_forecasts_never_gate_either_volume_credit_or_success(pending, legacy_settled):
    task, state = episode()
    result = confirm(task, state, pending_ml_upper_bound=pending, settled=legacy_settled)
    assert result.metrics["score_distillate_in_range"] == 50
    assert result.status == TaskStatus.SUCCESS
    assert result.score == 100


@pytest.mark.parametrize("flow", [0.001001, 0.01, -0.1, float("nan"), float("inf")])
def test_flowing_or_invalid_tail_cannot_earn_liquid_score(flow):
    task, state = episode()
    result = confirm(task, state, flow_ml_s=flow)
    assert result.metrics["score_distillate_in_range"] == 0
    assert result.status == TaskStatus.RUNNING


def test_flow_threshold_is_inclusive_and_two_windows_run_concurrently():
    task, state = episode()
    first = at(task, state, 0.0, flow_ml_s=0.001)
    assert first.score == 30
    assert at(task, state, 0.69).status == TaskStatus.RUNNING
    result = at(task, state, 0.71)
    assert result.status == TaskStatus.SUCCESS
    assert result.metrics["collection_complete"]
    assert result.metrics["overall_dwell_s"] == 0.71


def test_short_pause_then_real_drip_resets_confirmation():
    task, state = episode()
    at(task, state, 0)
    assert at(task, state, 0.6).metrics["score_distillate_in_range"] == 0
    assert at(task, state, 0.61, flow_ml_s=0.02).metrics["collection_dwell_s"] == 0
    at(task, state, 0.62, flow_ml_s=0)
    assert at(task, state, 1.31).status == TaskStatus.RUNNING
    assert at(task, state, 1.33).status == TaskStatus.SUCCESS


def test_volume_jump_blocks_success_even_if_flow_channel_claims_zero():
    task, state = episode()
    at(task, state, 0)
    result = at(task, state, 0.71, receiver_ml=2.01)
    assert not result.metrics["collection_complete"]
    assert result.status == TaskStatus.RUNNING
    assert at(task, state, 1.42).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("received", [1.7, 2.21])
def test_invalid_actual_volume_revokes_liquid_score_and_keeps_valid_operations(received):
    task, state = episode()
    task._score_history = {"snuffer_picked_up": True}
    assert confirm(task, state).score == 100
    result = at(task, state, 0.72, receiver_ml=received)
    assert result.score == 40
    assert result.metrics["score_distillate_in_range"] == 0
    assert result.status == (TaskStatus.FAILURE if received > 2.2 else TaskStatus.RUNNING)


def test_resumed_flow_revokes_confirmation_before_any_actual_overshoot():
    task, state = episode()
    confirm(task, state)
    result = at(task, state, 0.72, flow_ml_s=0.01)
    assert result.score == 30
    assert result.status == TaskStatus.RUNNING


def test_liquid_is_independent_of_cap_and_other_failure_after_confirmation():
    task, state = episode(xy=0.1)
    result = confirm(task, state)
    assert result.score == 70
    assert result.status == TaskStatus.RUNNING
    task.failure = "snuffer_lost"
    result = at(task, state, 0.72)
    assert result.status == TaskStatus.FAILURE
    assert result.score == 70


def test_flame_must_be_off_for_success_even_with_confirmed_liquid():
    task, state = episode()
    result = confirm(task, state, flame_on=True)
    assert result.metrics["score_distillate_in_range"] == 50
    assert result.score == 60
    assert result.status == TaskStatus.RUNNING


def test_repeated_same_frame_reads_do_not_create_observation_time_or_change_inventory():
    task, state = episode()
    before = deepcopy(task.latest)
    for _ in range(100):
        result = at(task, state, 0)
        assert result.metrics["collection_dwell_s"] == 0
        assert result.score == 30
    assert task.latest == before
    assert len(task._collection_samples) == 1


def test_reset_and_clock_rewind_cannot_reuse_old_liquid_confirmation():
    task, state = episode()
    confirm(task, state)
    assert at(task, state, 0).metrics["score_distillate_in_range"] == 0
    task.reset_state()
    assert not task._collection_samples


def test_configured_volume_interval_is_used():
    task, state = episode()
    task.config.receiver_min_ml, task.config.receiver_max_ml = 3.8, 4.2
    assert confirm(task, state).metrics["score_distillate_in_range"] == 0
    at(task, state, 1, receiver_ml=4.0)
    assert at(task, state, 1.71).status == TaskStatus.SUCCESS


def test_samples_are_bounded_and_small_continuous_drift_uses_rolling_window():
    task, state = episode(xy=0.1)
    for step in range(2001):
        result = at(
            task, state, step * 0.005, receiver_ml=2.0 + step * 0.005 * 0.0005, flow_ml_s=0.0005
        )
    assert result.metrics["score_distillate_in_range"] == 50
    assert len(task._collection_samples) <= 142


@pytest.mark.parametrize("forecast", [None, "unavailable", "missing"])
def test_absent_or_unusable_forecast_diagnostics_do_not_block_success(forecast):
    task, state = episode()
    task.latest["settled"] = None
    if forecast == "missing":
        del task.latest["pending_ml_upper_bound"]
    else:
        task.latest["pending_ml_upper_bound"] = forecast
    result = confirm(task, state)
    assert result.status == TaskStatus.SUCCESS
    assert result.metrics["score_distillate_in_range"] == 50
