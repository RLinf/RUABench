"""Report task milestones without using partial credit to decide success."""

from dataclasses import replace

from rbench.task.base import TaskStatus


def score_subtasks(result, checks, points, *, history=None):
    """Latch only named historical events; other checks describe the current state.

    Success is authoritative, including when an earlier milestone was not observed.
    The completion component fills the remaining points so reported parts always
    add up to the total. Failure never discards previously observed valid events.
    """
    passed = {name: bool(checks[name]) for name in points}
    if history is not None:
        for name, achieved in history.items():
            history[name] = passed[name] = achieved or passed[name]
    metrics = dict(result.metrics)
    partial = 0
    for name, weight in points.items():
        value = weight if passed[name] else 0
        partial += value
        metrics[f"subtask_{name}"] = float(passed[name])
        metrics[f"score_{name}"] = value
    if not 0 <= partial < 100:
        raise ValueError("partial task scores must leave points for overall completion")
    metrics["score_completion"] = 100 - partial if result.status == TaskStatus.SUCCESS else 0
    return replace(result, score=partial + metrics["score_completion"], metrics=metrics)
