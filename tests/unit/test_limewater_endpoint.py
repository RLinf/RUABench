from math import pi
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.limewater_clean_endpoint import Task


@pytest.fixture
def task():
    config_path = (
        Path(__file__).resolve().parents[2] / "rbench/task/config/L-CARBONATE-01/task.yaml"
    )
    task = Task(OmegaConf.load(config_path).parameters)
    task.process.step(1.0, 20.0)
    task.process.step(0.0, 10.0)
    return task


def state(now, gap, distance=0.16, left=0.0, right=0.0):
    return {
        "sim_time_s": now,
        "robot": {"finger_mid_position": (distance, 0, 0), "finger_gap": gap},
        "entities": {
            "valve": {
                "position": (0, 0, 0),
                "angle_rad": -pi / 2,
                "contact_force_n": {"left_finger_n": left, "right_finger_n": right},
            }
        },
    }


@pytest.mark.parametrize("final_gap", [0.0, 0.06, 0.08])
def test_withdrawn_hand_can_change_aperture_during_observation(task, final_gap):
    assert task.evaluate(state(30, 0.08)).status == TaskStatus.RUNNING
    assert task.evaluate(state(33, final_gap)).status == TaskStatus.RUNNING
    assert task.evaluate(state(34, final_gap)).status == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    ("distance", "left", "right"),
    [(0.05, 0.0, 0.0), (0.16, 0.2, 0.0), (0.16, 0.0, 0.2), (0.16, 0.2, 0.2)],
)
def test_contact_or_incomplete_withdrawal_restarts_observation(task, distance, left, right):
    assert task.evaluate(state(30, 0.08)).status == TaskStatus.RUNNING
    assert task.evaluate(state(34, 0.08, distance, left, right)).status == TaskStatus.RUNNING
    assert task.evaluate(state(35, 0.08)).status == TaskStatus.RUNNING
    assert task.evaluate(state(39, 0.08)).status == TaskStatus.SUCCESS


def process_frame(now, angle, distance=0.05, left=0.3, right=0.3):
    s = state(now, 0.04, distance, left, right)
    s["robot"]["hand_quaternion"] = [1, 0, 0, 0]
    s["entities"]["valve"].update(angle_rad=angle, handle_position=(0, 0, 0.04))
    return s


def test_no_idle_credit_then_real_inlet_and_solid(task):
    task._reset_fields()
    idle = task.evaluate(state(0, 0.08))
    assert idle.score == 0 and idle.status == TaskStatus.RUNNING
    assert all(v == 0 for k, v in idle.metrics.items() if k.startswith("score_"))
    opening = process_frame(1, 0.0)
    task.update(opening, 0.05)
    bubbling = task.evaluate(opening)
    assert bubbling.metrics["score_gas_and_solid"] == 15
    assert bubbling.score == 15 and bubbling.metrics["score_closed_and_settled"] == 0
    withdrawn = task.evaluate(process_frame(2, 0.0, distance=0.12, left=0.0, right=0.0))
    assert withdrawn.score == 30
    assert task.evaluate(process_frame(2.1, 0.0, distance=0.119, left=0.0, right=0.0)).score == 15
    task._reset_fields()
    assert task.evaluate(state(0, 0.08)).score == 0


def test_retained_bound_tail_and_timeout_subscores(task):
    task.opened_seen = True
    task.gas_and_solid_seen = True
    task.process.solid = task.config.target_solid_mmol + 0.01
    task.process.pending = 0.02
    assert task.evaluate(state(30, 0, left=0.2)).score == 15
    task.process.pending = 0.0
    task.process.outlet_flow_ml_s = 0.0
    task.solid_rate = 0.0
    settled = task.evaluate(state(31, 0, left=0.2))
    assert settled.score == 75
    assert settled.metrics["score_retained_solid"] == 35
    assert settled.metrics["score_closed_and_settled"] == 25
    task.process.solid = 0.0
    failed = task.evaluate(state(90, 0, left=0.2))
    assert failed.status == TaskStatus.FAILURE and failed.score == 40
    assert failed.metrics["score_retained_solid"] == 0
    assert failed.metrics["score_gas_and_solid"] == 15


@pytest.mark.parametrize(
    "outlet,pending,rate",
    [(0.00501, 0.0, 0.0), (0.0, 0.00101, 0.0), (0.0, 0.0, 0.000101)],
)
def test_each_tail_limit_blocks_close_credit(task, outlet, pending, rate):
    task.opened_seen = True
    task.process.outlet_flow_ml_s = outlet
    task.process.pending = pending
    task.solid_rate = rate
    assert task.evaluate(state(20, 0.08)).metrics["score_closed_and_settled"] == 0
    task.process.outlet_flow_ml_s = task.config.closed_flow_ml_s
    task.process.pending = task.config.pending_carbon_limit_mmol
    task.solid_rate = task.config.solid_rate_limit_mmol_s
    assert task.evaluate(state(21, 0.08)).metrics["score_closed_and_settled"] == 25


def test_native_success_overrides_missing_historical_events(task):
    task.evaluate(state(30, 0.08))
    result = task.evaluate(state(34, 0.08))
    assert result.status == TaskStatus.SUCCESS and result.score == 100
    assert result.metrics["score_native"] == 10 and result.metrics["score_gas_and_solid"] == 0
    assert result.metrics["subtask_gas_and_solid"] is False
    assert result.metrics["subtask_native"] is True
    subtotal = sum(result.metrics[f"score_{key}"] for key in task.subtask_weights)
    assert result.metrics["score_completion_adjustment"] == 100 - subtotal > 0
    assert sum(v for k, v in result.metrics.items() if k.startswith("score_")) == result.score


def test_open_close_and_observe_complete_physical_cycle(task):
    task._reset_fields()
    for step in range(1, 401):
        now = step / 10
        if now <= 20:
            current = process_frame(now, 0.0)
        else:
            current = process_frame(now, -pi / 2, distance=0.16, left=0.0, right=0.0)
        task.update(current, 0.1)
        result = task.evaluate(current)
        if result.status == TaskStatus.SUCCESS:
            break
    assert result.status == TaskStatus.SUCCESS and result.score == 100
    assert [
        result.metrics[k]
        for k in (
            "score_gas_and_solid",
            "score_retained_solid",
            "score_closed_and_settled",
            "score_withdrawn",
            "score_native",
        )
    ] == [15, 35, 25, 15, 10]
