"""Episode-local history and reversible credit for measured task progress."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache, wraps
from math import floor

from ruabench.core.config import get_task_registry
from ruabench.task.base import TaskStatus

from .settlement import EpisodeSettlement, publish_report, score_details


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


class CumulativeSubtaskScore:
    def reset_scores(self):
        self._achieved_subtasks = set()
        self._score_metrics = {}

    def record_achieved_subtasks(self, subtasks):
        self._achieved_subtasks.update(
            key for key, passed in subtasks.items() if passed and key != "native"
        )

    def calculate_score(self, subtasks, status):
        if not hasattr(self, "_achieved_subtasks"):
            self._achieved_subtasks = set()
        self.record_achieved_subtasks(subtasks)
        achieved = self._achieved_subtasks
        complete = status == TaskStatus.SUCCESS
        points = {
            key: weight if (complete if key == "native" else key in achieved) else 0
            for key, weight in self.subtask_weights.items()
        }
        subtotal = sum(points.values())
        score = 100 if complete else min(subtotal, 99)
        metrics = dict(self._score_metrics)
        metrics.update({f"current_subtask_{key}": bool(value) for key, value in subtasks.items()})
        passed = {key: complete if key == "native" else key in achieved for key in points}
        return score, score_details(metrics, passed, points, score)


@dataclass(frozen=True)
class LedgerRule:
    """Task-supplied observations and credit policy for a ProgressLedger."""

    weights: Mapping[str, int]
    modes: Mapping[str, str]
    read: Callable
    fractions: Callable
    completion_key: str = "native"
    retain: Callable | None = None
    extra_violations: frozenset[str] = frozenset()
    evidence: Callable | None = None


@lru_cache(maxsize=128)
def _registered_task(task_id):
    """Look up the rubric for offline replay and task wrappers that expose only an ID."""
    registry = get_task_registry()
    if task_id not in registry.TASK_IDS:
        return None
    return registry.task_type(task_id)


def ledger_rule(task_id):
    return getattr(_registered_task(task_id), "ledger_rule", None)


def collect_native_facts(task, state):
    rule = getattr(task, "ledger_rule", None) or ledger_rule(task.task_id)
    if rule is None:
        raise ValueError("Task has no native facts reader")
    return rule.read(task, state)


class ProgressLedger(EpisodeSettlement):
    """Keep historical points while recomputing reversible components."""

    def __init__(self, task_id, episode_id, *, rule=None, read_facts=collect_native_facts):
        self.read_facts = read_facts
        self.rule = rule or ledger_rule(task_id)
        if self.rule is None or not isinstance(episode_id, str) or not episode_id:
            raise ValueError("Known task and nonempty episode_id required")
        super().__init__(task_id, episode_id, self.rule.weights, self.rule.completion_key)
        self.extra_violations = self.rule.extra_violations
        self.earned = {key: 0 for key in self.weights if key != self.completion_key}
        self.sources = {}
        self.missing = set()
        self.observation_count = 0

    def observe_native(self, task, state, *, episode_id, source):
        return self.observe(self.read_facts(task, state), episode_id=episode_id, source=source)

    def observe(self, facts, *, source, episode_id):
        if episode_id != self.episode_id:
            raise ValueError("Episode mismatch; create a fresh ledger after reset")
        if self.terminal_status is not None or self.confirmed_violations:
            raise ValueError("Episode already terminal; do not earn post-terminal progress")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Native progress evidence source is required")
        missing = set()
        fractions = self.rule.fractions(facts, missing)
        self.missing = missing
        self.observation_count += 1
        for key, fraction in fractions.items():
            points = floor(self.weights[key] * fraction + 1e-9)
            mode = self.rule.modes[key]
            historical = mode == "historical" or (
                self.rule.retain is not None and self.rule.retain(key, facts, self.earned)
            )
            if historical:
                points = max(points, self.earned[key])
            if points != self.earned[key]:
                self.earned[key] = points
                self.sources[key] = source
        return dict(self.earned)

    def component_points(self):
        return dict(self.earned)

    def report_fields(self, outcome):
        if self.confirmed_violations:
            mode = "confirmed_prohibited_bypass_zero"
        elif outcome == "INFRA_INVALID":
            mode = "unranked_infrastructure_invalid"
        elif outcome == "SUCCESS":
            mode = "native_success_full_credit"
        else:
            mode = "earned_milestones_retained"
        return {
            "component_modes": dict(self.rule.modes),
            "settlement_mode": mode,
            "progress_sources": dict(self.sources),
            "missing_progress_inputs": sorted(self.missing),
            "observation_count": self.observation_count,
            "violation_detection": "External trusted certificates only; this adapter adds no real-time anti-hacking detector.",
        }


def reset_scoring(method):
    """Clear task-local history before a reset or a new episode sample."""

    @wraps(method)
    def reset(self, *args, **kwargs):
        self.__dict__.pop("_native_score_ledger", None)
        self.__dict__.pop("_native_scored_terminal", None)
        self.__dict__.pop("_native_score_report", None)
        return method(self, *args, **kwargs)

    return reset


def scored_evaluation(method, *, read_facts):
    """Attach the task's native rubric without re-running its physical checks."""

    @wraps(method)
    def evaluate(self, state):
        terminal = self.__dict__.get("_native_scored_terminal")
        if terminal is not None:
            return terminal
        result = method(self, state)
        ledger = self.__dict__.get("_native_score_ledger")
        episode_id = "native-task-episode"
        if ledger is None:
            factory = getattr(self, "score_ledger", None)
            rule = getattr(self, "ledger_rule", None)
            if factory is None and rule is None:
                registered = _registered_task(self.task_id)
                factory = getattr(registered, "score_ledger", None)
                rule = getattr(registered, "ledger_rule", None)
            if factory is not None:
                ledger = factory(episode_id)
            elif rule is not None:
                ledger = ProgressLedger(self.task_id, episode_id, rule=rule, read_facts=read_facts)
            else:
                return result
            self._native_score_ledger = ledger
        if ledger.terminal_status is None and not ledger.confirmed_violations:
            ledger.observe_native(self, state, episode_id=episode_id, source="native:evaluate")
        rule = getattr(ledger, "rule", None)
        events, description = rule.evidence(self) if rule and rule.evidence else ((), None)
        report = ledger.settle(result.status, reason=result.reason, violations=events)
        if description is not None:
            report["violation_detection"] = description
        scored = publish_report(result, report)
        self._native_score_report = report
        if scored.status != TaskStatus.RUNNING:
            self._native_scored_terminal = scored
        return scored

    return evaluate
