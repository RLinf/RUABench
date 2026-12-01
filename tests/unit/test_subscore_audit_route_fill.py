"""Adversarial route/fill score sequences, including pre/post-physics boundaries.

These tests drive production samplers and liquid integration with scripted states;
they are not native rollouts. Expected credit is fixed by the approved milestones.
"""

from copy import deepcopy
from math import inf, nan

import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_fill_scoring_stress import make_task, rotation
from tests.unit.test_fill_state_chains import advance, under_stream
from tests.unit.test_routing_retention import actual_press_episode


def stop_at_physics_boundary(task, dt, tilt):
    """Finish the stop tail using the old pose, then provide the new measured pose."""
    advance(task, under_stream(task, 0), 20.0)
    result = advance(task, under_stream(task, 1), 0.5 - dt)
    assert result.score == 20
    assert task.model.flow > 0
    before_physics = under_stream(task)
    task.model.advance(dt, task.sample(before_physics, detect_presses=True))
    after_physics = deepcopy(before_physics)
    after_physics["entities"]["work0"]["rotation"] = rotation(tilt=tilt).tolist()
    after_physics["sim_time_s"] = task.model.time
    return after_physics


@pytest.mark.parametrize("dt", [0.001, 0.005, 0.02])
@pytest.mark.parametrize("tilt", [45, 60, 90])
def test_first_stopped_fill_credit_uses_post_physics_retained_capacity(dt, tilt):
    task = make_task()
    sample = stop_at_physics_boundary(task, dt, tilt)
    capacity = task.sample(sample)["items"][0]["capacity_ml"]
    assert capacity < task.model.minimum
    assert task.model.flow == 0 and task.model.valid_stop
    assert task.model.items[0]["volume"] == pytest.approx(194.4)
    result = task.evaluate(sample)
    assert result.status == TaskStatus.RUNNING
    assert result.metrics["score_water_received"] == 20
    assert result.metrics["score_fill_stopped"] == 0
    assert result.score == 20
    # The following integration detects the real capacity loss. Never having
    # qualified for the stop milestone, this run must retain only receipt credit.
    failed = advance(task, sample, dt)
    assert failed.status == TaskStatus.FAILURE and failed.reason == "spilled"
    assert failed.score == 20


@pytest.mark.parametrize("dt", [0.001, 0.005, 0.02])
@pytest.mark.parametrize("tilt", [0, 15, 30])
def test_tilt_with_sufficient_capacity_can_earn_stopped_fill_credit(dt, tilt):
    task = make_task()
    sample = stop_at_physics_boundary(task, dt, tilt)
    assert task.sample(sample)["items"][0]["capacity_ml"] >= 194.4
    result = task.evaluate(sample)
    assert result.status == TaskStatus.RUNNING
    assert result.score == 60


@pytest.mark.parametrize("dt", [0.001, 0.005, 0.02])
def test_previously_qualified_stop_survives_a_later_tipped_physics_frame(dt):
    task = make_task()
    sample = stop_at_physics_boundary(task, dt, 0)
    assert task.evaluate(sample).score == 60
    sample["entities"]["work0"]["rotation"] = rotation(tilt=90).tolist()
    assert task.evaluate(sample).score == 60
    failed = advance(task, sample, dt)
    assert failed.status == TaskStatus.FAILURE
    assert failed.score == 60


@pytest.mark.parametrize("button", [0, 1])
@pytest.mark.parametrize("bad_q", [inf, -inf, nan])
def test_nonfinite_dispenser_button_position_cannot_create_a_real_press(button, bad_q):
    task = make_task()
    if button == 1:
        assert advance(task, under_stream(task, 0), 20.0).score == 20
    sample = under_stream(task, button)
    sample["entities"][f"button{button}"]["displacement_m"] = bad_q
    measured = task.sample(sample, detect_presses=True)
    assert measured["presses"] == []
    task.model.advance(0.5, measured)
    sample["sim_time_s"] = task.model.time
    result = task.evaluate(sample)
    assert not task.model.valid_stop
    assert result.metrics["score_fill_stopped"] == 0
    assert result.score == (20 if button == 1 else 0)


@pytest.mark.parametrize("dt", [0.001, 0.005, 0.02])
@pytest.mark.parametrize(
    "target_volume,qualified",
    [
        (175.99, False),
        (176.0, True),
        (176.01, True),
        (207.99, True),
        (208.0, True),
        (208.01, False),
    ],
)
def test_stopped_volume_boundaries_and_tail_tick_partition(dt, target_volume, qualified):
    task = make_task()
    # A linear 0.5 s tail contributes 2.4 mL at the default 9.6 mL/s.
    start_seconds = (target_volume - 2.4) / 9.6
    assert advance(task, under_stream(task, 0), start_seconds).score == 20
    result = advance(task, under_stream(task, 1), dt)
    elapsed = dt
    while elapsed < 0.5 - 1e-9:
        step = min(dt, 0.5 - elapsed)
        result = advance(task, under_stream(task), step)
        elapsed += step
    assert task.model.items[0]["volume"] == pytest.approx(target_volume)
    assert task.model.flow == 0
    assert result.score == (60 if qualified else 20)
    before = deepcopy(task._score_history)
    snapshot = under_stream(task)
    snapshot["sim_time_s"] = task.model.time
    for _ in range(3):
        duplicate = task.evaluate(snapshot)
        assert duplicate.score == result.score
        assert task._score_history == before


@pytest.mark.parametrize("target", [-1, 1])
@pytest.mark.parametrize("good_angle", [0.200001, 0.45])
def test_one_correct_route_frame_survives_nonfinite_and_wrong_later_observations(
    target, good_angle
):
    task, state = actual_press_episode()
    task.target_branch = target
    state["entities"]["diverter"] = {"angle_rad": -target * good_angle}
    assert task.evaluate(state).score == 50
    for later in (nan, inf, -inf, 0.0, target * 0.45):
        state["entities"]["diverter"]["angle_rad"] = later
        assert task.evaluate(state).score == 50
    state["entities"]["ball"]["position"][2] = 0.5
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.score == 50


def test_sparse_evaluation_still_observes_a_current_valid_stop():
    task = make_task()
    for pressed, dt in ((0, 20.0), (1, 0.5)):
        sample = under_stream(task, pressed)
        task.model.advance(dt, task.sample(sample, detect_presses=True))
    sample = under_stream(task)
    sample["sim_time_s"] = task.model.time
    result = task.evaluate(sample)
    assert result.score == 60
    assert result.metrics["score_water_received"] == 20
    assert result.metrics["score_fill_stopped"] == 40


def test_legacy_continuous_fill_path_does_not_receive_dispenser_subscores():
    task = make_task()
    task.config.water_dispenser = None
    task._reset_process(0)
    result = task.evaluate(under_stream(task))
    assert result.status == TaskStatus.RUNNING
    assert result.score == 0
    assert not any(key.startswith("score_") for key in result.metrics)


def test_fill_histories_are_owned_by_each_episode_instance():
    first = make_task()
    sample = stop_at_physics_boundary(first, 0.005, 0)
    assert first.evaluate(sample).score == 60
    second = make_task()
    sample = under_stream(second)
    assert second.evaluate(sample).score == 0
    assert not any(second._score_history.values())
    assert first._score_history == {"water_received": True, "fill_stopped": True}


def test_fill_completion_sample_is_reused_without_advancing_the_liquid_model(monkeypatch):
    task = make_task()
    sample = stop_at_physics_boundary(task, 0.005, 30)
    before = deepcopy(task.model.observe())
    pre_physics_capacity = task.model.last_sample["items"][0]["capacity_ml"]
    samples = []
    original_sample = task.sample

    def counted_sample(*args, **kwargs):
        current = original_sample(*args, **kwargs)
        samples.append(current)
        return current

    def forbidden_advance(*args, **kwargs):
        raise AssertionError("evaluate must not integrate liquid a second time")

    monkeypatch.setattr(task, "sample", counted_sample)
    monkeypatch.setattr(task.model, "advance", forbidden_advance)
    for index in range(3):
        result = task.evaluate(sample)
        assert result.score == 60
        assert len(samples) == index + 1
        assert task._score_sample is samples[-1]
        assert task._score_sample["items"][0]["capacity_ml"] < pre_physics_capacity
        assert task.model.observe() == before
