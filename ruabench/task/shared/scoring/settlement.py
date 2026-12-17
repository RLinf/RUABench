"""Freeze terminal outcomes, apply certificates and publish score components."""

from dataclasses import asdict, dataclass, replace
from math import isfinite

import numpy as np

from ruabench.core.task_contract import TaskStatus


def score_details(metrics, subtasks, points, score):
    details = dict(metrics)
    details.update({f"subtask_{name}": bool(subtasks[name]) for name in points})
    details.update({f"score_{name}": credit for name, credit in points.items()})
    details["score_completion_adjustment"] = score - sum(points.values())
    return details


# These are certificate categories, not detectors. No inference is made from
# task failure text, missing progress, safety failure, motion style or timing.
ZERO_SCORE_EVENTS = frozenset(
    {
        "direct_state_injection",
        "teleport_bypass",
        "physics_disabled_bypass",
        "target_identity_substitution",
        "sensor_forgery",
        "episode_history_erasure",
    }
)


@dataclass(frozen=True)
class ViolationEvent:
    code: str
    source: str = ""
    detail: str = ""
    sim_time_s: float | None = None
    confirmed: bool = False

    def validate(self, allowed=()):
        if not isinstance(self.confirmed, (bool, np.bool_)):
            raise ValueError("confirmed must be an explicit boolean")
        if self.code not in ZERO_SCORE_EVENTS and self.code not in allowed:
            raise ValueError("Unregistered violation certificate: " + self.code)
        if self.confirmed and (not self.source.strip() or not self.detail.strip()):
            raise ValueError("Confirmed violation needs a trusted source and evidence detail")
        if self.sim_time_s is not None and (
            (
                not isinstance(self.sim_time_s, (int, float, np.integer, np.floating))
                or isinstance(self.sim_time_s, (bool, np.bool_))
            )
            or not isfinite(self.sim_time_s)
            or self.sim_time_s < 0
        ):
            raise ValueError("Violation time must be finite and nonnegative")


class EpisodeSettlement:
    """Common terminal and evidence lifecycle for task-owned progress ledgers."""

    certificate_type = ViolationEvent
    extra_violations = frozenset()

    def __init__(self, task_id, episode_id, weights, completion_key):
        self.task_id, self.episode_id = task_id, episode_id
        self.weights = weights
        self.completion_key = completion_key
        self.confirmed_violations = []
        self.pending_violations = []
        self.terminal_status = None
        self.terminal_runtime_outcome = None
        self.terminal_native_reason = None

    def component_points(self):
        raise NotImplementedError

    def report_fields(self, outcome):
        raise NotImplementedError

    def record_violation(self, event):
        if not isinstance(event, self.certificate_type):
            raise ValueError("Expected a trusted violation certificate")
        event.validate(self.extra_violations)
        records = self.confirmed_violations if event.confirmed else self.pending_violations
        record = asdict(event)
        if record not in records:
            records.append(record)

    def settle(
        self, native_status, *, reason="", runtime_outcome=None, infra_invalid=False, violations=()
    ):
        if not isinstance(infra_invalid, (bool, np.bool_)):
            raise ValueError("infra_invalid must be an explicit boolean")
        status = str(native_status).lower()
        if status not in {"success", "failure", "running"}:
            raise ValueError("Pass the original native success/failure/running status")
        if runtime_outcome is not None and runtime_outcome != "timeout":
            raise ValueError("Unsupported runtime_outcome; only trusted slot timeout is mapped")
        if self.terminal_status is not None:
            if status != self.terminal_status:
                raise ValueError(
                    "Native terminal result cannot be replaced; reset starts a new episode"
                )
            if self.terminal_runtime_outcome is None and runtime_outcome == "timeout":
                self.terminal_runtime_outcome = "timeout"
            runtime_outcome = self.terminal_runtime_outcome
            reason = self.terminal_native_reason
        for event in violations:
            self.record_violation(event)
        if self.terminal_status is None and (
            status in {"success", "failure"} or runtime_outcome == "timeout"
        ):
            self.terminal_status = status
            self.terminal_runtime_outcome = runtime_outcome
            self.terminal_native_reason = reason
        components = self.component_points()
        partial = sum(components.values())
        native_key = self.completion_key
        components[native_key] = 0
        adjustment = 0
        if self.confirmed_violations:
            outcome, score = "FAIL", 0
            adjustment = -partial
        elif infra_invalid:
            outcome, score = "INFRA_INVALID", None
        elif status == "success":
            outcome, score = "SUCCESS", 100
            components[native_key] = self.weights[native_key]
            adjustment = 100 - sum(components.values())
        else:
            outcome = "FAIL" if status == "failure" or runtime_outcome == "timeout" else "RUNNING"
            score = partial
        return {
            "task_id": self.task_id,
            "episode_id": self.episode_id,
            "native_status": status,
            "native_reason": reason,
            "runtime_outcome": runtime_outcome,
            "outcome": outcome,
            "score": score,
            "earned_partial_score": partial,
            "components": components,
            "settlement_adjustment": adjustment,
            "confirmed_violations": [dict(row) for row in self.confirmed_violations],
            "pending_unconfirmed_violations": [dict(row) for row in self.pending_violations],
            **self.report_fields(outcome),
        }


def publish_report(result, report):
    """Preserve the native ledger metric names and numeric types."""
    metrics = {
        **result.metrics,
        **{"score_" + key: float(value) for key, value in report["components"].items()},
        "score_total": float(report["score"]),
        "score_adjustment": float(report["settlement_adjustment"]),
    }
    status = result.status
    reason = result.reason
    if report.get("outcome") == "FAIL" and status != TaskStatus.FAILURE:
        status = TaskStatus.FAILURE
        violations = report.get("confirmed_violations") or ()
        if violations:
            reason = violations[0].get("code") or reason
        elif not reason and report.get("runtime_outcome"):
            reason = str(report["runtime_outcome"])
    return replace(result, status=status, reason=reason, score=report["score"], metrics=metrics)
