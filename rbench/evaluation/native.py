"""An episode's final native result, local monotonic timing and model usage."""

import hashlib
import json
import os
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

from .usage import TokenLedger, resolve_method_kind, unmetered_token_status

TASK_TERMINALS = frozenset({"success", "failure", "timeout", "expert_failed", "agent_finished"})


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


def _subtask_checks(metrics, prefix, components):
    checks = {}
    for key, value in metrics.items():
        if not key.startswith(prefix):
            continue
        name = key.removeprefix(prefix)
        if isinstance(value, bool):
            checks[name] = value
        elif name in components and type(value) in (int, float) and value in (0, 1):
            # Some native scorers publish completion flags as float(complete).
            checks[name] = bool(value)
    return checks


def task_score(result, weights=None):
    metrics = result.metrics if result is not None else {}
    weights = dict(weights or {})
    score_metadata = {"score_total", "score_max", "score_adjustment", "score_completion_adjustment"}
    points = {
        k.removeprefix("score_"): v
        for k, v in metrics.items()
        if k.startswith("score_") and k not in score_metadata
    }
    components = points.keys() | weights.keys()
    before_failure = {
        k.removeprefix("before_expert_failure_"): v
        for k, v in metrics.items()
        if k.startswith("before_expert_failure_")
    }
    return {
        **({"points_before_expert_failure": before_failure} if before_failure else {}),
        "total": result.score if result is not None else None,
        "weights": weights,
        "points": points,
        "checks": _subtask_checks(metrics, "subtask_", components),
        "current_checks": _subtask_checks(metrics, "current_subtask_", components),
        "completion_adjustment": metrics.get(
            "score_completion_adjustment", metrics.get("score_adjustment")
        ),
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

    def __post_init__(self):
        self.method_kind = resolve_method_kind(self.method_kind)
        self.ledger = TokenLedger(enabled=self.method_kind == "agent")

    def policy_returned(self, reply):
        if self.outstanding != reply["request_id"]:
            return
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
        controller,
        instruction,
        budget,
        result,
        outcome,
        valid,
        infrastructure_error,
        observed,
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
        elif (
            result is not None
            or self.method_failure
            or outcome in {"timeout", "expert_failed", "agent_finished"}
        ):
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
                source = "RBench.method_failure"
            elif task_status in {"success", "failure"}:
                source = "RBench.TaskResult.status"
            else:
                source = "RBench.runtime_outcome"
        score = task_score(result if self.start is not None else None, weights)
        if status == "infra_invalid":
            score["total"] = None
        return {
            "schema_version": 1,
            "environment": "rbench",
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
                "scope": "rbench_executor",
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
