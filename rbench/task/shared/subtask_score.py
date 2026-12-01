"""Current-condition weighted scores using the TaskResult integer contract."""

from collections.abc import Mapping
from typing import Any

from rbench.task.base import TaskStatus


class WeightedSubtaskScore:
    """Mix into a task with check_subtasks/verify and task-owned weights.

    Checks are current flags, not accumulated rewards. Native success always
    earns 100, even when a progress-only milestone is missing.
    Override _subtask_points for task-specific partial credit; the shared layer
    knows no task ids, thresholds, geometry or completion timing.
    """

    # Populated by each task; check_subtasks refreshes diagnostics before scoring.
    subtask_weights: Mapping[str, int]
    _score_metrics: Mapping[str, Any]

    def calculate_score(
        self, subtasks: Mapping[str, bool], status: TaskStatus
    ) -> tuple[int, Mapping[str, Any]]:
        points = self._subtask_points(subtasks)
        subtotal = sum(points.values())
        score = 100 if status == TaskStatus.SUCCESS else subtotal
        metrics = dict(self._score_metrics)
        metrics.update({f"subtask_{key}": bool(subtasks[key]) for key in points})
        metrics.update({f"score_{key}": value for key, value in points.items()})
        metrics["score_completion_adjustment"] = score - subtotal
        return score, metrics

    def _subtask_points(self, subtasks: Mapping[str, bool]) -> dict[str, int]:
        return {key: weight if subtasks[key] else 0 for key, weight in self.subtask_weights.items()}
