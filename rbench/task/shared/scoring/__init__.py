"""Task-owned scoring published through the native TaskResult.score contract.

The wrappers call each existing native evaluator exactly once. They do not
advance physics, process models or task timers, or change the SDK reward.
"""

from dataclasses import replace
from functools import wraps

from .native_progress import collect_native_facts, native_violation_events
from .settlement_adapter import WEIGHTS, ProgressLedger


def task_score_weights(task):
    """Return fixed component weights declared by the concrete task or its scorer."""
    weights = getattr(task, "subtask_weights", None)
    if weights is None:
        weights = WEIGHTS.get(getattr(task, "task_id", None))
    if weights is None:
        # score_subtasks assigns completion the actual remainder at success.
        # Only its named milestones have fixed weights.
        weights = getattr(task, "subtask_points", None)
    return weights


def reset_scoring(method):
    """Clear task-local history before a reset or a new episode sample."""

    @wraps(method)
    def reset(self, *args, **kwargs):
        self.__dict__.pop("_native_score_ledger", None)
        self.__dict__.pop("_native_scored_terminal", None)
        self.__dict__.pop("_native_score_report", None)
        return method(self, *args, **kwargs)

    return reset


def scored_evaluation(method):
    """Use one original evaluation, then report its current task-owned points."""

    @wraps(method)
    def evaluate(self, state):
        if self.task_id not in WEIGHTS and self.task_id != "W-U17":
            return method(self, state)
        terminal = self.__dict__.get("_native_scored_terminal")
        if terminal is not None:
            return terminal
        result = method(self, state)
        ledger = self.__dict__.get("_native_score_ledger")
        episode_id = "native-task-episode"
        if ledger is None:
            if self.task_id == "W-U17":
                from rbench.task.tasks.w_u17 import WU17Scorer

                ledger = WU17Scorer(episode_id)
            else:
                ledger = ProgressLedger(self.task_id, episode_id)
            self._native_score_ledger = ledger
        source = "native:evaluate"
        if self.task_id == "W-U17":
            ledger.observe_native(self, state, episode_id=episode_id, source=source)
        else:
            ledger.observe(collect_native_facts(self, state), source=source, episode_id=episode_id)
        violations = native_violation_events(self)
        report = ledger.settle(result.status, reason=result.reason, violations=violations)
        if self.task_id == "R-IRON-OXYGEN-01" and getattr(self, "handling", None) is not None:
            report["violation_detection"] = (
                "Native held-wire/lid-opening detector plus external certificates."
            )
        metrics = {
            **result.metrics,
            **{"score_" + key: float(value) for key, value in report["components"].items()},
            "score_total": float(report["score"]),
            "score_adjustment": float(report["settlement_adjustment"]),
        }
        scored = replace(result, score=report["score"], metrics=metrics)
        self._native_score_report = report
        if result.status != "running":
            self._native_scored_terminal = scored
        return scored

    return evaluate
