"""An episode's final native result, local monotonic timing and model usage."""

import hashlib
import json
import math
import os
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .anytime import ProgressTrace, calculate, wall_horizon
from .usage import TokenLedger, resolve_method_kind, unmetered_token_status

_NUMERIC_TYPES = (int, float, np.integer, np.floating)
_BOOLEAN_TYPES = (bool, np.bool_)

TASK_TERMINALS = frozenset({"success", "failure", "timeout", "agent_finished"})


def write_json_atomic(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with temporary as stream:
            json.dump(record, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return path


def _subtask_checks(result, weights):
    """Use the same completion evidence for first observations and final reports."""
    checks, current = {}, {}
    if result is None:
        return checks, current
    metrics = result.metrics
    for key, value in metrics.items():
        if key.startswith("subtask_"):
            name = key.removeprefix("subtask_")
            target = checks
        elif key.startswith("current_subtask_"):
            name = key.removeprefix("current_subtask_")
            target = current
        else:
            continue
        if isinstance(value, _BOOLEAN_TYPES):
            target[name] = bool(value)
        elif (
            isinstance(value, _NUMERIC_TYPES)
            and value in (0, 1)
            and (name in weights or f"score_{name}" in metrics)
        ):
            target[name] = bool(value)

    # Score-only rubrics complete a stage at its full fixed weight. Never
    # override a native flag, including a fractional progress measurement.
    for name, weight in weights.items():
        if f"subtask_{name}" in metrics or f"current_subtask_{name}" in metrics:
            continue
        points = metrics.get(f"score_{name}")
        if (
            isinstance(points, _NUMERIC_TYPES)
            and not isinstance(points, _BOOLEAN_TYPES)
            and 0 <= points <= weight
            and weight > 0
        ):
            checks[name] = bool(points == weight)

    # Milestone rubrics award the variable remainder only on native success.
    if (
        "score_completion" in metrics
        and "completion" not in weights
        and "subtask_completion" not in metrics
        and "current_subtask_completion" not in metrics
    ):
        checks["completion"] = result.status == "success"
    return checks, current


def _resolve_completion_adjustment(metrics):
    completion_adj = metrics.get("score_completion_adjustment")
    score_adj = metrics.get("score_adjustment")
    if completion_adj is not None and score_adj is not None:
        if (
            isinstance(completion_adj, _BOOLEAN_TYPES)
            or isinstance(score_adj, _BOOLEAN_TYPES)
            or not isinstance(completion_adj, _NUMERIC_TYPES)
            or not isinstance(score_adj, _NUMERIC_TYPES)
            or not math.isfinite(float(completion_adj))
            or not math.isfinite(float(score_adj))
            or not math.isclose(float(completion_adj), float(score_adj), abs_tol=1e-6)
        ):
            raise ValueError(
                "Conflicting score adjustment fields: "
                f"score_completion_adjustment={completion_adj!r}, "
                f"score_adjustment={score_adj!r}"
            )
        return completion_adj
    return completion_adj if completion_adj is not None else score_adj


def task_score(result, weights=None):
    metrics = result.metrics if result is not None else {}
    weights = dict(weights or {})
    score_metadata = {
        "score_total",
        "score_max",
        "score_subtotal",
        "score_adjustment",
        "score_completion_adjustment",
    }
    points = {
        k.removeprefix("score_"): v
        for k, v in metrics.items()
        if k.startswith("score_") and k not in score_metadata
    }
    checks, current = _subtask_checks(result, weights)
    return {
        "total": result.score if result is not None else None,
        "weights": weights,
        "points": points,
        "checks": checks,
        "current_checks": current,
        "completion_adjustment": _resolve_completion_adjustment(metrics),
    }


@dataclass
class EpisodeMetrics:
    controller: str | None = None
    start: float | None = None
    stop: float | None = None
    drained: float | None = None
    first_success: float | None = None
    outstanding: int | None = None
    unconfirmed_plan: bool = False
    plan_receipts: tuple[Future, ...] = ()
    unconfirmed_policy_work: bool = False
    method_failure: bool = False
    method_kind: str = "unclassified"
    ledger: TokenLedger = field(init=False)
    track_subtasks: bool = False
    progress_trace: ProgressTrace = field(default_factory=ProgressTrace)
    subtask_times: dict = field(default_factory=dict)
    model_requests: dict = field(default_factory=dict)

    def policy_requested(self, request_id, sim_s):
        self.outstanding = request_id
        if self.method_kind in {"vla", "wam"}:
            self.model_requests[self.outstanding] = {
                "request_id": self.outstanding,
                "observation_sim_s": sim_s,
                "status": "unconfirmed",
                "model_request_wall_s": None,
                "model_inference_s": None,
            }

    def observe_subtasks(self, result, sim_s, now, weights):
        if self.start is None or result is None:
            return
        if self.track_subtasks:
            self.progress_trace.observe(result, now - self.start, sim_s, weights)
        for checks in _subtask_checks(result, weights or {}):
            for name, done in checks.items():
                self.subtask_times.setdefault(name, None)
                if done and self.subtask_times[name] is None:
                    self.subtask_times[name] = {
                        "first_sim_s": sim_s,
                        "first_wall_s": now - self.start,
                    }

    def __post_init__(self):
        self.method_kind = resolve_method_kind(self.method_kind)
        self.ledger = TokenLedger(enabled=self.method_kind == "agent")

    def policy_returned(self, reply):
        if self.outstanding != reply["request_id"]:
            return
        request = self.model_requests.get(self.outstanding)
        if request is not None:
            start, end = reply.get("inference_started_s"), reply["returned_s"]
            request.update(
                status="completed" if reply["type"] == "reply" else "error",
                worker_started_monotonic_s=start,
                worker_returned_monotonic_s=end,
                model_request_wall_s=end - start if start is not None else None,
                model_inference_s=reply.get("model_inference_s"),
            )
            for timing_key in ("world_rollout_s", "action_decode_s"):
                if timing_key in reply:
                    request[timing_key] = reply[timing_key]
        self.outstanding = None
        if reply.get("remote_work_unconfirmed"):
            self.unconfirmed_policy_work = True
        if self.ledger.enabled:
            entries = reply.get("model_usage") or [
                {
                    "request_id": f"policy:{reply['request_id']}",
                    "model": "unknown",
                    "module": "policy",
                    "stage": "online_unattributed",
                    "status": "failed" if reply["type"] == "error" else "completed",
                }
            ]
            for entry in entries:
                self.ledger.record_usage(**entry)
        if self.drained is not None:
            self.drained = max(self.drained, reply["returned_s"])

    def record(
        self,
        *,
        episode_id,
        task,
        scene,
        seed,
        method,
        instruction,
        budget,
        result,
        outcome,
        valid,
        infrastructure_error,
        observed,
        controller=None,
        weights=None,
        checkpoint=None,
        execution=None,
    ):
        incomplete = outcome in {"reset", "running", "client_aborted"} or self.start is None
        if infrastructure_error or (not valid and not self.method_failure):
            status = "infra_invalid"
        elif incomplete:
            status = "unresolved"
        elif result is not None and result.status == "success":
            status = "success"
        elif result is not None or self.method_failure or outcome in {"timeout", "agent_finished"}:
            status = "failure"
        else:
            status = "unresolved"
        verdict = {"success": True, "failure": False}.get(status)

        def elapsed(t):
            return None if self.start is None or t is None else t - self.start

        ledger = self.ledger.to_dict()
        if self.ledger.enabled and self.outstanding is not None:
            ledger["entries"].append(
                dict(
                    request_id=f"policy:{self.outstanding}",
                    model="unknown",
                    module="policy",
                    stage="online_unattributed",
                    provider=None,
                    tokenizer=None,
                    modality=None,
                    status="unconfirmed",
                    granularity="request",
                    coverage="unknown",
                    input_tokens=None,
                    output_tokens=None,
                    raw_usage={},
                )
            )
            observed_usage = any(
                entry["input_tokens"] is not None or entry["output_tokens"] is not None
                for entry in ledger["entries"]
            )
            ledger["coverage"] = "partial" if observed_usage else "unknown"
        unresolved_work = self.outstanding is not None or self.unconfirmed_plan
        local_end = None if unresolved_work else self.drained
        if local_end is not None:
            for receipt in self.plan_receipts:
                if not receipt.done():
                    local_end = None
                    break
                local_end = max(local_end, receipt.result())
        end = None if self.unconfirmed_policy_work else local_end
        task_status = str(result.status) if result is not None and self.start is not None else None
        source = None
        if verdict is not None:
            if self.method_failure and not verdict:
                source = "RUABench.method_failure"
            elif task_status in {"success", "failure"}:
                source = "RUABench.TaskResult.status"
            else:
                source = "RUABench.runtime_outcome"
        score = task_score(result if self.start is not None else None, weights)
        if self.track_subtasks:
            score["subtask_first_completion"] = dict(self.subtask_times)
            score["without_completion_flag"] = sorted(
                (score["weights"].keys() | score["points"].keys()) - self.subtask_times.keys()
            )
        if status == "infra_invalid":
            score["total"] = None
        anytime = {}
        if (
            self.track_subtasks
            and execution is not None
            and execution.get("time_scale") is not None
        ):
            horizon = wall_horizon(budget, execution["time_scale"])
            anytime["anytime_progress"] = calculate(
                self.progress_trace.events, score["weights"], horizon, verdict
            )
        return {
            **anytime,
            "schema_version": 1,
            "environment": "ruabench",
            "run_id": episode_id,
            "trial_id": f"{task}/{scene}/{seed}",
            "method": method,
            "method_kind": self.method_kind,
            "task": task,
            "scene": scene,
            "seed": seed,
            "checkpoint": checkpoint,
            "budget": budget,
            "mode": budget.get("mode"),
            **({"execution": execution} if execution is not None else {}),
            "instruction_version": hashlib.sha256(instruction.encode()).hexdigest(),
            "status": status,
            "stop_reason": outcome,
            "manual_intervention": False,
            "native_verdict": verdict,
            "native_task_status": task_status,
            "native_task_reason": result.reason if task_status is not None else None,
            "verdict_source": source,
            "task_score": score,
            "token_ledger": ledger
            if self.ledger.enabled
            else unmetered_token_status(self.method_kind),
            "timing": {
                "scope": "ruabench_executor",
                **({"executor_run_s": elapsed(local_end)} if self.unconfirmed_policy_work else {}),
                "run_s": elapsed(end),
                "success_s": elapsed(self.first_success) if verdict is True else None,
                "stop_s": elapsed(self.stop),
                "tail_s": end - self.stop
                if self.start is not None and end is not None and self.stop is not None
                else None,
                "observed_s": elapsed(end if end is not None else observed),
            },
        }
