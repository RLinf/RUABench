"""Task-owned component weights, partial credit and measured fractions."""

from collections.abc import Mapping
from dataclasses import replace
from functools import wraps
from math import isfinite
from typing import Any

from ruabench.core.config import as_bool, as_float
from ruabench.task.base import TaskStatus

from .settlement import score_details


def fact_number(facts, key, missing, default=0.0):
    if key not in facts:
        missing.add(key)
        return default
    try:
        return as_float(facts[key], key, non_negative=True)
    except ValueError:
        raise ValueError(key + " must be a finite nonnegative native value") from None


def fact_boolean(facts, key, missing):
    if key not in facts:
        missing.add(key)
        return False
    try:
        return as_bool(facts[key], key)
    except ValueError:
        raise ValueError(key + " must be a native boolean") from None


def fraction(value, target):
    """Measured completion, with unknown and invalid evidence earning zero."""
    if target <= 0 or not isfinite(value):
        return 0.0
    return min(1.0, max(0.0, value / target))


def progress_result(result, stages):
    """Keep the native outcome and grade each measured stage without evaluating it again."""
    if stages is None:
        return result
    success = result.status == TaskStatus.SUCCESS
    remaining = 100 - sum(weight for weight, _ in stages.values())
    if remaining <= 0:
        raise ValueError("progress stages must leave points for native success")
    progress = {name: fraction(value, 1) for name, (_, value) in stages.items()}
    points = {name: int(weight * progress[name] + 1e-9) for name, (weight, _) in stages.items()}
    passed = {name: value == 1 for name, value in progress.items()}
    points["native"] = remaining if success else 0
    passed["native"] = success
    score = 100 if success else sum(points.values())
    return replace(
        result, score=score, metrics=score_details(result.metrics, passed, points, score)
    )


def measured_progress(evaluate):
    """Attach subtask scores to an existing native evaluator, once per snapshot."""

    @wraps(evaluate)
    def evaluate_with_progress(task, state, *args, **kwargs):
        result = evaluate(task, state, *args, **kwargs)
        stages = task.subtask_progress(state, result)
        return progress_result(result, stages)

    return evaluate_with_progress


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
        return score, score_details(self._score_metrics, subtasks, points, score)

    def _subtask_points(self, subtasks: Mapping[str, bool]) -> dict[str, int]:
        return {key: weight if subtasks[key] else 0 for key, weight in self.subtask_weights.items()}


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
