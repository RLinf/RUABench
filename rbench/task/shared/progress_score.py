"""Report task-owned checks and partial points from the same physics sample."""

from collections.abc import Mapping

from rbench.task.base import TaskStatus


def weighted_score(
    status: TaskStatus,
    weights: Mapping[str, int],
    checks: Mapping[str, bool],
    partial_points: Mapping[str, int] | None = None,
) -> tuple[int, dict[str, int | bool]]:
    """Keep earned points and pass flags separate, including at native success."""
    partial_points = partial_points or {}
    metrics = {}
    subtotal = 0
    for key, weight in weights.items():
        passed = bool(checks[key])
        points = partial_points.get(key, weight if passed else 0)
        metrics[f"subtask_{key}"] = passed
        metrics[f"score_{key}"] = points
        subtotal += points
    total = 100 if status == TaskStatus.SUCCESS else subtotal
    metrics["score_completion_adjustment"] = total - subtotal
    return total, metrics
