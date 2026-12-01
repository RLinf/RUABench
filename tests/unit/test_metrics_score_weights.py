"""Test the fixed bounds and completion flags exported from native task scores."""

import pytest

from rbench.evaluation.summary import summarize
from rbench.task.base import TaskResult, TaskStatus
from rbench.task.registry import tasks
from rbench.task.shared.scoring import task_score_weights
from rbench.task.shared.scoring.settlement_adapter import WEIGHTS
from rbench.task.shared.subscores import score_subtasks
from rbench.task.tasks.w_u12 import Task as RouteTask
from tests.unit.test_evaluation_metrics import episode, plan


@pytest.mark.parametrize("task_id", WEIGHTS)
def test_native_ledger_bounds_reject_excess_points(task_id):
    task = object.__new__(tasks()[task_id])
    weights = task_score_weights(task)
    assert weights == WEIGHTS[task_id]
    forged = TaskResult(TaskStatus.FAILURE, score=95, metrics={"score_r1": 95})
    record = episode(task=task_id, result=forged, weights=weights)
    with pytest.raises(ValueError, match="points 95 exceed weight"):
        summarize([plan(record)], [record])


def test_native_completion_can_fill_unobserved_milestones():
    task = object.__new__(RouteTask)
    checks = dict.fromkeys(task.subtask_points, False)
    result = score_subtasks(TaskResult(TaskStatus.SUCCESS), checks, task.subtask_points)
    record = episode(task=task.task_id, result=result, weights=task_score_weights(task))
    score = record["task_score"]
    assert score["weights"] == {"button_triggered": 20, "correct_route_seen": 30}
    assert score["points"]["completion"] == score["total"] == 100
    assert summarize([plan(record)], [record])["tasks"][0]["successes"] == 1


@pytest.mark.parametrize(
    "task_id, weights",
    [
        ("W-U02", {"large_bowl": 20, "middle_bowl": 35, "small_bowl": 35, "completion": 10}),
        ("CARTON-SHIP-01", {"r1": 40, "r2": 20, "r3": 30, "native": 10}),
        (
            "DRAWER-DISPATCH-01",
            dict.fromkeys(
                (
                    "carton_3_loaded",
                    "cylinder_loaded",
                    "correct_cargo_loaded",
                    "shipment_dispatched",
                ),
                25,
            ),
        ),
    ],
)
def test_task_specific_component_weights(task_id, weights):
    task = object.__new__(tasks()[task_id])
    if task_id == "CARTON-SHIP-01":
        task.cargo_ids = ("cargo0", "cargo1", "cargo2", "cargo3")
    assert task_score_weights(task) == weights


def test_fractional_component_progress_is_not_a_boolean_check():
    result = TaskResult(
        TaskStatus.FAILURE,
        score=50,
        metrics={"score_step": 50, "subtask_step": 0.5, "current_subtask_step": 0.25},
    )
    record = episode(result=result, weights={"step": 100})
    assert record["task_score"]["checks"] == record["task_score"]["current_checks"] == {}
    report = summarize([plan(record)], [record])["tasks"][0]["task_scores"]
    assert report["points"]["step"]["mean"] == 50
    assert report["checks"]["step"]["missing"] == 1
