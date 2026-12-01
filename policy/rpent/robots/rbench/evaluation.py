"""Join the pinned RPent controller's evidence to the native RBench episode."""

import json
from pathlib import Path
from uuid import UUID

from rpent.evaluation import write_json_atomic


def planner_usage(context):
    raw = {k: v for k, v in context.stats.items() if k.startswith("total_") and "tokens" in k}
    observed = context.stats.get("usage_observed")
    measured = observed is True or (observed is None and any(raw.values()))
    inp = raw.get("total_input_tokens") if measured else None
    out = raw.get("total_output_tokens") if measured else None
    if context.planner == "claude_code" and inp is not None:
        inp += (raw.get("total_cache_read_input_tokens") or 0) + (
            raw.get("total_cache_creation_input_tokens") or 0
        )
    # The pinned planner reports session totals without request or stage attribution.
    coverage = "partial" if inp is not None or out is not None else "unknown"
    return {
        "coverage": coverage,
        "entries": [
            {
                "request_id": "planner-session",
                "module": "planner",
                "provider": context.planner,
                "model": context.model or "unknown",
                "tokenizer": None,
                "modality": None,
                "stage": "online_unattributed",
                "granularity": "session",
                "coverage": coverage,
                "status": "failed" if context.agent_error else "completed",
                "input_tokens": inp,
                "output_tokens": out,
                "raw_usage": raw,
            }
        ],
    }


def write_controller_metrics(context):
    evidence = context.environment_metrics
    record = evidence.get("native_evaluation")
    run_id = evidence.get("episode_id")
    if run_id is None or (record is None and context.task_desc.get("endpoint")):
        return  # Without final evidence the planned trial remains unresolved.
    if UUID(run_id).hex != run_id:
        raise ValueError("native metrics do not match the connected RBench episode")
    output = Path(context.output_dir)
    if context.task_desc.get("endpoint"):
        path = output / "episodes" / run_id / "episode_metrics.json"
    else:
        path = output / "environment" / "env_0" / "episodes" / run_id / "episode_metrics.json"
        if path.exists():
            # An owned server can finish writing after the last RPC.
            record = json.loads(path.read_text())
    if record is None:
        return  # Borrowed episodes without a final record remain unresolved.
    if record["run_id"] != run_id:
        raise ValueError("native metrics do not match the connected RBench episode")
    record = dict(record)
    record["method_kind"] = "agent"
    record["method"] = context.task_desc.get("evaluation_method") or (
        f"rpent/{context.planner}/{context.model or 'unknown'}"
    )
    if context.model:
        record["checkpoint"] = context.model
    record["budget"] = {
        **record["budget"],
        "max_turns": context.max_turns,
        "planner_timeout_s": context.planner_timeout_s,
    }
    native = record.get("native_executor_timing", record["timing"])
    record["native_executor_timing"] = native
    stop = native["stop_s"]
    ack = evidence["drain_observed_s"]
    samples = [value for value in (ack, native["observed_s"]) if value is not None]
    observed = max(samples, default=None)
    # A failed planner can leave a remote request running. Do not certify a drain.
    drained = not context.agent_error and native["run_s"] is not None and ack is not None
    record["timing"] = {
        **native,
        "scope": "rpent_controller",
        "run_s": observed if drained else None,
        "observed_s": observed,
        "tail_s": observed - stop if drained and stop is not None else None,
    }
    record["manual_intervention"] = bool(evidence.get("manual_intervention"))
    record["token_ledger"] = planner_usage(context)
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_json_atomic(path, record)
