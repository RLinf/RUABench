"""The shared scoring/reporting layers do not depend on the five task ids."""

import pytest

from rbench.task.base import TaskResult, TaskStatus
from rbench.task.shared.subtask_score import WeightedSubtaskScore
from scripts.reports.task_subtasks import native_score_breakdown


class ExampleScore(WeightedSubtaskScore):
    subtask_weights = {"arbitrary_stage": 40, "finish": 10}
    _score_metrics = {"measurement": 0.5}


@pytest.mark.parametrize(
    "status,total,adjustment",
    [
        (TaskStatus.RUNNING, 40, 0),
        (TaskStatus.FAILURE, 40, 0),
        (TaskStatus.SUCCESS, 100, 60),
    ],
)
def test_shared_aggregation_for_arbitrary_subtask_ids(status, total, adjustment):
    task = ExampleScore()
    score, metrics = task.calculate_score({"arbitrary_stage": True, "finish": False}, status)
    assert score == total
    assert metrics["score_completion_adjustment"] == adjustment
    assert task._score_metrics == {"measurement": 0.5}
    result = TaskResult(status, metrics=metrics, score=score)
    rows = native_score_breakdown(result, task.subtask_weights)
    assert rows["arbitrary_stage"]["score"] == 40
    assert not rows["finish"]["passed"]


def test_partial_score_override_does_not_force_pass_flag():
    class PartialScore(ExampleScore):
        def _subtask_points(self, subtasks):
            points = super()._subtask_points(subtasks)
            points["arbitrary_stage"] = 17
            return points

    task = PartialScore()
    score, metrics = task.calculate_score(
        {"arbitrary_stage": False, "finish": False}, TaskStatus.RUNNING
    )
    result = TaskResult(TaskStatus.RUNNING, metrics=metrics, score=score)
    assert score == 17
    assert native_score_breakdown(result, task.subtask_weights)["arbitrary_stage"] == {
        "weight": 40,
        "passed": False,
        "score": 17,
    }


def test_report_rejects_a_mismatched_native_breakdown():
    result = TaskResult(
        TaskStatus.RUNNING,
        score=4,
        metrics={
            "subtask_any": False,
            "score_any": 3,
            "score_completion_adjustment": 0,
        },
    )
    with pytest.raises(ValueError, match="disagree with total"):
        native_score_breakdown(result, {"any": 10})
