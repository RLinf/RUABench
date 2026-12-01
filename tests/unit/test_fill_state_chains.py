"""Measured state chains for the current fill/stop/no-spill contract.

All controls are detected through Task.sample; no direct model volume seeding.
These are scorer input sequences, not native physics trajectories.
"""

from copy import deepcopy

import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_fill_scoring_stress import (
    FLOOR,
    collision_vertices,
    make_task,
    rotation,
    state,
)


def controls(sample, press=None):
    for index in range(2):
        sample["entities"][f"button{index}"] = dict(
            displacement_m=0.008 if press == index else 0.0,
            contact_force_n={"left_finger_n": 0.2 if press == index else 0.0},
        )
    return sample


def under_stream(task, press=None):
    sample = state()
    origin = task.config.flow_origin_m
    cup = sample["entities"]["work0"]
    cup.update(
        position=[origin[0], origin[1], 0.9],
        grasped=True,
        support_contact_n={"dest0": 0.0},
        support_contact_force_w={"dest0": [0, 0, 0]},
        contact_force_n={"robot_n": 3.3, "left_finger_n": 1.0, "right_finger_n": 1.0},
    )
    sample["rays"]["supply"] = dict(
        entity_id="work0",
        part_id="collision_floor",
        position=[origin[0], origin[1], 0.9 + task.vessel_geometry("work0")["floor_m"]],
    )
    return controls(sample, press)


def advance(task, sample, dt):
    sample = deepcopy(sample)
    measured = task.sample(sample, detect_presses=True)
    task.model.advance(dt, measured)
    sample["sim_time_s"] = task.model.time
    return task.evaluate(sample)


def filled_stopped_task():
    task = make_task()
    assert advance(task, under_stream(task, 0), 20.0).status == TaskStatus.RUNNING
    assert advance(task, under_stream(task, 1), 0.5).status == TaskStatus.RUNNING
    assert task.model.items[0]["volume"] == pytest.approx(194.4)
    return task


def test_underfilled_temporary_delivery_then_refilling_can_complete():
    task = make_task()
    advance(task, under_stream(task, 0), 12.0)
    assert advance(task, controls(state()), 2.0).status == TaskStatus.RUNNING
    assert not task.model.failure
    advance(task, under_stream(task), 8.0)
    advance(task, under_stream(task, 1), 0.5)
    assert task.model.items[0]["volume"] == pytest.approx(194.4)
    assert advance(task, controls(state()), 0.1).status == TaskStatus.RUNNING
    assert advance(task, controls(state()), 0.5).status == TaskStatus.SUCCESS


def test_pickup_at_last_dwell_frame_requires_fresh_release_dwell():
    task = filled_stopped_task()
    advance(task, controls(state()), 0.1)
    assert advance(task, controls(state()), 0.49).status == TaskStatus.RUNNING
    picked_up = controls(state())
    picked_up["entities"]["work0"].update(
        grasped=True, contact_force_n={"robot_n": 3.3}, velocity=[0, 0, 0.1]
    )
    assert advance(task, picked_up, 0.01).status == TaskStatus.RUNNING
    assert task.since is None
    assert advance(task, controls(state(0.06, 0.06)), 0.2).status == TaskStatus.RUNNING
    assert advance(task, controls(state(0.06, 0.06)), 0.49).status == TaskStatus.RUNNING
    assert advance(task, controls(state(0.06, 0.06)), 0.01).status == TaskStatus.SUCCESS


def test_stop_then_move_away_counts_tail_as_runoff_not_cup_spill():
    task = make_task()
    advance(task, under_stream(task, 0), 20.0)
    # Current contract permits moving off-stream while tail decays. Readiness
    # still waits for the actual flow to end; this does not assert a policy change.
    assert advance(task, controls(state(), 1), 0.1).status == TaskStatus.RUNNING
    assert task.model.flow > 0
    assert task.since is None
    assert advance(task, controls(state()), 0.4).status == TaskStatus.RUNNING
    assert task.model.missed_stream_ml == pytest.approx(2.4)
    assert task.model.cup_spill_ml == 0
    assert task.model.items[0]["volume"] == pytest.approx(192.0)
    assert advance(task, controls(state()), 0.5).status == TaskStatus.SUCCESS


def test_exhausted_supply_is_recoverable_by_explicit_stop():
    task = make_task()
    advance(task, under_stream(task, 0), 20.0)
    assert advance(task, controls(state()), 10.0).status == TaskStatus.RUNNING
    assert task.model.flow == 0 and task.model.on
    assert not task.model.valid_stop
    assert not task.model.failure
    assert advance(task, controls(state(), 1), 0.01).status == TaskStatus.RUNNING
    assert task.model.valid_stop and not task.model.on
    assert advance(task, controls(state()), 0.5).status == TaskStatus.SUCCESS


def test_small_slow_rocking_without_capacity_loss_can_settle():
    task = filled_stopped_task()
    for index in range(6):
        tilt = 0.3 if index % 2 else -0.3
        sample = controls(state(tilt=tilt))
        vertices = collision_vertices() @ rotation(tilt=tilt).T
        cup = sample["entities"]["work0"]
        cup["position"][2] = FLOOR - float(vertices[:, 2].min())
        cup["angular_velocity"] = [0, 0.105 if index % 2 else -0.105, 0]
        result = advance(task, sample, 0.1)
        if index < 5:
            assert result.status == TaskStatus.RUNNING
    assert result.status == TaskStatus.SUCCESS
    assert task.model.cup_spill_ml == 0


def test_capacity_change_on_last_frame_cannot_reuse_previous_dwell():
    task = filled_stopped_task()
    advance(task, controls(state()), 0.1)
    advance(task, controls(state()), 0.49)
    sample = controls(state(tilt=60))
    vertices = collision_vertices() @ rotation(tilt=60).T
    sample["entities"]["work0"]["position"][2] = FLOOR - float(vertices[:, 2].min())
    sample["sim_time_s"] = task.model.time + 0.01
    # Scoring may observe a pose before the next fluid integration. It must
    # reject insufficient capacity now, without fabricating prior liquid loss.
    assert task.evaluate(sample).status == TaskStatus.RUNNING
    assert task.since is None
    assert not task.model.failure
    assert advance(task, controls(state()), 0.02).status == TaskStatus.RUNNING
    assert advance(task, controls(state()), 0.49).status == TaskStatus.RUNNING
    assert advance(task, controls(state()), 0.01).status == TaskStatus.SUCCESS
