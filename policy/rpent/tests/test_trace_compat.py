"""Versioned trace correlation, source preservation, and incomplete-run reporting."""

import hashlib
import json

import pytest
from robots.rbench.trace_compat import finalize_capture, import_traces
from rpent.session import EnvState, Payload


def fixture_trace(tmp_path, version=2, terminal=True):
    bundle = tmp_path / "trace"
    bundle.mkdir()

    def ref(name, data):
        (bundle / name).write_text(json.dumps(data))
        return {"path": name}

    request = ref("request.json", {"input": []})
    response = ref("response.json", {"output_items": [{"call_id": "m1", "type": "function_call"}]})
    invocation = ref("invoke.json", {"tool_name": "exec"})
    events = [
        {"type": "inference_started", "inference_call_id": "i1", "request_payload": request},
        {"type": "inference_completed", "inference_call_id": "i1", "response_payload": response},
        {
            "type": "tool_call_started",
            "tool_call_id": "exec1",
            "model_visible_call_id": "m1",
            "requester": {"type": "model"},
            "kind": {"type": "other"},
            "summary": {"label": "exec"},
            "invocation_payload": invocation,
        },
        {"type": "code_cell_started", "runtime_cell_id": "cell1", "model_visible_call_id": "m1"},
        {
            "type": "tool_call_started",
            "tool_call_id": "tool1",
            "model_visible_call_id": None,
            "requester": {"type": "code_cell", "runtime_cell_id": "cell1"},
            "code_mode_runtime_tool_id": "runtime1",
            "kind": {"server": "rpent"},
            "summary": {"label": "observe"},
        },
        {
            "type": "mcp_tool_call_correlation_assigned",
            "tool_call_id": "tool1",
            "mcp_call_id": "bridge1",
        },
        {"type": "tool_call_ended", "tool_call_id": "tool1", "status": "completed"},
    ]
    if terminal:
        events.append(
            {
                "type": "tool_call_ended",
                "tool_call_id": "exec1",
                "status": "completed",
                "result_payload": ref("result.json", {"response_item": {}}),
            }
        )
    rows = [
        {
            "schema_version": version,
            "seq": i,
            "wall_time_unix_ms": 1000 + i,
            "rollout_id": "rollout1",
            "thread_id": "thread1",
            "payload": e,
        }
        for i, e in enumerate(events)
    ]
    (bundle / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in rows))
    state = EnvState(tmp_path / "state")
    state.start_task(instruction="test", config=Payload("test", {}))
    tid = state.register_tool_call(
        planner_id=None,
        name="observe",
        status="completed",
        arguments=Payload("test", {"preserve": True}),
        feedback=Payload("test", {"frame_id": 17}),
        source_ids={"codex_bridge_mcp_call_id": "bridge1"},
    )
    return state, bundle, tid


@pytest.mark.parametrize("version", [1, 2])
def test_correlates_nested_tools_without_rewriting_source_or_feedback(tmp_path, version):
    state, bundle, tid = fixture_trace(tmp_path, version)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}
    result = import_traces(state, bundle)
    assert result["complete"] and result["linked_tool_calls"] == 1
    tool = next(c for c in state.tool_call_records() if c.tool_call_id == tid)
    assert tool.planner_id is not None and tool.origin == "program"
    assert tool.arguments.data == {"preserve": True}
    assert tool.feedback.data == {"frame_id": 17}
    planner = state.planner_records()[0]
    assert planner.request.format_version == str(version)
    assert planner.response.format_version == str(version)
    assert len(planner.tool_calls) == 2
    assert hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}
    again = import_traces(state, bundle)
    assert again["skipped_bundles"] == 1 and len(state.planner_records()) == 1


def test_missing_terminal_event_is_linked_but_incomplete(tmp_path):
    state, bundle, _ = fixture_trace(tmp_path, terminal=False)
    report = import_traces(state, bundle)
    assert report["association_complete"] and not report["complete"]
    assert report["tool_statuses"]["unknown"] == 1


@pytest.mark.parametrize("mutation", ["version", "escape", "request", "duplicate_sequence"])
def test_rejects_incompatible_or_corrupt_bundle_without_importing(tmp_path, mutation):
    state, bundle, _ = fixture_trace(tmp_path)
    path = bundle / "trace.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    if mutation == "version":
        events[0]["schema_version"] = 99
    elif mutation == "escape":
        events[0]["payload"]["request_payload"]["path"] = "../outside.json"
    elif mutation == "request":
        (bundle / "request.json").write_text('{"unexpected": []}')
    else:
        events[1]["seq"] = events[0]["seq"]
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    report = import_traces(state, bundle)
    assert report["errors"] and not report["complete"]
    assert not state.planner_records()


def test_unmatched_mcp_identity_is_not_linked_by_order(tmp_path):
    state, bundle, _ = fixture_trace(tmp_path)
    path = bundle / "trace.jsonl"
    path.write_text(path.read_text().replace('"bridge1"', '"different-bridge"'))
    report = import_traces(state, bundle)
    assert report["unmatched_mcp_calls"] == 1
    assert report["unlinked_mcp_calls"] == 1
    assert not report["association_complete"]


def test_compatibility_records_use_official_trajectory_export(tmp_path):
    state, bundle, tid = fixture_trace(tmp_path)
    codex = state.trajectory_dir / "codex"
    codex.mkdir(parents=True)
    bundle.rename(codex / "bundle")
    report = finalize_capture(state)
    assert report["complete"]
    state.end_task(status="completed", stop_reason="finish", result=Payload("test", {}))
    exported = state.save_planner_trajectory()
    planners = [json.loads(line) for line in (exported / "planners.jsonl").read_text().splitlines()]
    assert len(planners) == 1
    assert any(call["tool_call_id"] == tid for call in planners[0]["tool_calls"])
    assert json.loads((exported / "task.json").read_text())["schema_version"] == 5
    assert json.loads((exported / "codex-compat.json").read_text())["complete"]
