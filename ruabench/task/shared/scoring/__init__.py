"""Public scoring API. Native evaluation runs exactly once per snapshot."""

from . import progress
from .progress import (
    CumulativeSubtaskScore,
    LedgerRule,
    ProgressLedger,
    collect_native_facts,
    reset_scoring,
    score_subtasks,
)
from .score import (
    WeightedSubtaskScore,
    fact_boolean,
    fact_number,
    fraction,
    measured_progress,
    progress_result,
    weighted_score,
)
from .settlement import ZERO_SCORE_EVENTS, EpisodeSettlement, ViolationEvent, score_details

__all__ = [
    "CumulativeSubtaskScore",
    "EpisodeSettlement",
    "LedgerRule",
    "ProgressLedger",
    "ViolationEvent",
    "WeightedSubtaskScore",
    "ZERO_SCORE_EVENTS",
    "collect_native_facts",
    "fact_boolean",
    "fact_number",
    "fraction",
    "measured_progress",
    "progress_result",
    "reset_scoring",
    "score_details",
    "score_subtasks",
    "scored_evaluation",
    "task_score_weights",
    "weighted_score",
]


def task_score_weights(task):
    """Only fixed bounds participate in the anytime trace."""
    weights = getattr(task, "subtask_weights", None)
    if weights is not None:
        return weights
    rule = getattr(task, "ledger_rule", None) or progress.ledger_rule(
        getattr(task, "task_id", None)
    )
    if rule is not None:
        return rule.weights
    return getattr(task, "subtask_points", None)


def _read_facts(task, state):
    # Resolve the public hook on each call, including after the ledger is created.
    return collect_native_facts(task, state)


def scored_evaluation(method):
    """Attach the declared task rubric to one native evaluation."""
    return progress.scored_evaluation(method, read_facts=_read_facts)
