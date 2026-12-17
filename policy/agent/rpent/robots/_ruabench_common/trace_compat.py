"""Post-episode Codex v2 import for the pinned RPent capture API.

Raw traces are never rewritten. RPent's existing import helpers supply the record
and correlation semantics after explicit schema/field checks. This module is
called only after the environment has ended, before RPent exports its task.
"""

import argparse
import json
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

from rpent.evaluation import write_json_atomic
from rpent.session import EnvState, Payload
from rpent.session.codex_capture import _import_codex_planners, _import_codex_tools
from rpent.utils.logging import get_logger

logger = get_logger("ruabench_trace")

_FIELDS = {
    "inference_started": ("inference_call_id", "request_payload"),
    "inference_completed": ("inference_call_id",),
    "inference_failed": ("inference_call_id",),
    "inference_cancelled": ("inference_call_id",),
    "tool_call_started": ("tool_call_id", "requester", "kind", "summary"),
    "tool_call_ended": ("tool_call_id", "status"),
    "code_cell_started": ("runtime_cell_id", "model_visible_call_id"),
    "mcp_tool_call_correlation_assigned": ("tool_call_id", "mcp_call_id"),
}


def _read_events(path):
    events, versions, sequences = [], set(), set()
    for line in path.read_text().splitlines():
        event = json.loads(line)
        version = event["schema_version"]
        if version not in (1, 2):
            raise ValueError(f"unsupported Codex trace schema {version}")
        versions.add(version)
        if not isinstance(event["seq"], int) or event["seq"] in sequences:
            raise ValueError("duplicate or invalid event sequence")
        sequences.add(event["seq"])
        for key in ("wall_time_unix_ms", "rollout_id", "thread_id", "payload"):
            if key not in event:
                raise ValueError(f"missing event field {key}")
        payload = event["payload"]
        kind = payload["type"]
        for key in _FIELDS.get(kind, ()):
            if key not in payload:
                raise ValueError(f"{kind}: missing {key}")
        if kind == "tool_call_started":
            requester = payload["requester"]
            if requester.get("type") not in ("model", "code_cell"):
                raise ValueError("unsupported tool requester")
            if requester["type"] == "code_cell":
                if "runtime_cell_id" not in requester or "code_mode_runtime_tool_id" not in payload:
                    raise ValueError("incomplete code-cell tool identity")
        # Check referenced payload semantics as well as the envelope version.
        if kind in _FIELDS:
            for key in (
                "request_payload",
                "response_payload",
                "partial_response_payload",
                "invocation_payload",
                "result_payload",
            ):
                reference = payload.get(key)
                if reference is None:
                    continue
                target = (path.parent / reference["path"]).resolve()
                if not target.is_relative_to(path.parent.resolve()):
                    raise ValueError("payload path escapes trace bundle")
                # Missing files are represented as incomplete by the official importer.
                if not target.exists():
                    continue
                value = json.loads(target.read_text())
                if not isinstance(value, dict):
                    raise ValueError("payload must be an object")
                if key == "request_payload" and not isinstance(value.get("input"), list):
                    raise ValueError("inference request has no input list")
                if (
                    kind.startswith("inference_")
                    and key in {"response_payload", "partial_response_payload"}
                    and not isinstance(value.get("output_items"), list)
                ):
                    raise ValueError("inference response has no output_items list")
        events.append(event)
    if len(versions) != 1:
        raise ValueError("empty trace or mixed schema versions in one bundle")
    return sorted(events, key=lambda item: item["seq"]), versions.pop()


class _VersionedState:
    """Preserve native schema provenance when reusing the pinned importer helpers."""

    def __init__(self, state, version):
        self.state = state
        self.version = str(version)

    def __getattr__(self, name):
        return getattr(self.state, name)

    def _arguments(self, kwargs):
        result = dict(kwargs)
        for key, value in result.items():
            if isinstance(value, Payload) and value.format.startswith("codex."):
                result[key] = replace(value, format_version=self.version)
        result["source_ids"] = {
            **result.get("source_ids", {}),
            "ruabench.codex_schema_version": self.version,
        }
        return result

    def register_planner(self, **kwargs):
        return self.state.register_planner(**self._arguments(kwargs))

    def update_planner(self, planner_id, **kwargs):
        return self.state.update_planner(planner_id, **self._arguments(kwargs))

    def register_tool_call(self, **kwargs):
        return self.state.register_tool_call(**self._arguments(kwargs))

    def update_tool_call(self, tool_id, **kwargs):
        return self.state.update_tool_call(tool_id, **self._arguments(kwargs))


def import_traces(state, trace_root):
    """Import unprocessed bundles without changing existing observed tool records."""
    stats = dict(
        bundles=0,
        skipped_bundles=0,
        planners=0,
        tool_calls=0,
        linked_tool_calls=0,
        unmatched_mcp_calls=0,
        errors=[],
    )
    tools = [c for c in state.tool_call_records() if "codex_bridge_mcp_call_id" in c.source_ids]
    by_id = {c.source_ids["codex_bridge_mcp_call_id"]: c for c in tools}
    if len(by_id) != len(tools):
        raise ValueError("duplicate captured MCP correlation IDs")
    seen = {p.source_ids.get("codex.rollout_id") for p in state.planner_records()}
    for path in sorted(Path(trace_root).rglob("trace.jsonl")):
        try:
            events, version = _read_events(path)
            rollouts = {e["rollout_id"] for e in events}
            if rollouts & seen:
                stats["skipped_bundles"] += 1
                continue
            proxy = _VersionedState(state, version)
            ids = _import_codex_planners(proxy, events, path, stats)
            _import_codex_tools(proxy, events, ids, by_id, path, stats)
            seen.update(rollouts)
            stats["bundles"] += 1
        except (ValueError, KeyError, TypeError, OSError) as exc:
            stats["errors"].append(f"{path}: {type(exc).__name__}: {exc}")
    calls = state.tool_call_records()
    stats["unlinked_tool_calls"] = sum(c.planner_id is None for c in calls)
    stats["unlinked_mcp_calls"] = sum(
        c.planner_id is None for c in calls if "codex_bridge_mcp_call_id" in c.source_ids
    )
    stats["planner_statuses"] = dict(Counter(p.status for p in state.planner_records()))
    stats["tool_statuses"] = dict(Counter(c.status for c in calls))
    stats["association_complete"] = (
        bool(stats["bundles"] or stats["skipped_bundles"])
        and not stats["errors"]
        and not stats["unlinked_tool_calls"]
        and not stats["unmatched_mcp_calls"]
    )
    stats["complete"] = (
        stats["association_complete"]
        and all(c.status not in {"unknown", "running", "requested"} for c in calls)
        and not any(
            p.status == "open"
            or p.missing
            or p.request is None
            or p.response is None
            or p.request.completeness != "complete"
            or p.response.completeness != "complete"
            for p in state.planner_records()
        )
        and not stats["unmatched_mcp_calls"]
    )
    return stats


def finalize_capture(state):
    """Repair live task records after episode finish; errors stay separate from score."""
    task = state.get_task()
    if task is None or task.status != "running":
        return None
    root = state.trajectory_dir / "codex"
    if not root.exists():
        return None
    try:
        report = import_traces(state, root)
    except Exception as exc:
        report = {"complete": False, "errors": [f"{type(exc).__name__}: {exc}"]}
    try:
        write_json_atomic(state.trajectory_dir / "codex-compat.json", report)
    except OSError:
        logger.exception("Could not write Codex compatibility report")
    return report


def audit_saved(trajectory, output):
    """Check old unlinked recordings offline, writing only a separate ID-link audit.

    This is not a replacement trajectory: images/actions stay in the source. New
    evaluations repair the live EnvState and use RPent's normal full export.
    """
    trajectory, output = Path(trajectory).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(trajectory):
        raise ValueError("audit output must be new and outside the source trajectory")
    with tempfile.TemporaryDirectory(prefix="ruabench-trace-audit-") as folder:
        state = EnvState(folder)
        state.start_task(instruction="Offline correlation audit", config=Payload("audit", {}))
        originals = {}
        for line in (trajectory / "unlinked_tool_calls.jsonl").read_text().splitlines():
            old = json.loads(line)
            new = state.register_tool_call(
                planner_id=None,
                name=old["name"],
                status=old["status"],
                arguments=Payload("audit.reference", {"source_tool_call_id": old["tool_call_id"]}),
                source_ids=old["source_ids"],
            )
            originals[new] = old["tool_call_id"]
        stats = import_traces(state, trajectory / "codex")
        report = {
            "kind": "offline_correlation_audit",
            "source": str(trajectory),
            "stats": stats,
            "links": [
                {
                    "original_tool_call_id": originals[c.tool_call_id],
                    "name": c.name,
                    "planner_id": c.planner_id,
                    "source_ids": c.source_ids,
                }
                for c in state.tool_call_records()
                if c.tool_call_id in originals
            ],
        }
        write_json_atomic(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_saved(args.trajectory, args.output)["stats"], indent=2))


if __name__ == "__main__":
    main()
