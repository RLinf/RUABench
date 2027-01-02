"""Deterministic tests for the static HTML trace viewer."""

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "ruabench/runner/evaluation/report/trace_viewer.py"
MODULE = "ruabench.runner.evaluation.report.trace_viewer"
ATTACK = "</script><img src=x onerror=alert(1)>"

# Importing by file keeps these tests independent of the simulator dependencies.
_spec = importlib.util.spec_from_file_location("ruabench_trace_viewer", SOURCE)
viewer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(viewer)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def episode(
    run_id, status="success", score=100, task="pick_cube", mode="realtime", seed=0, **extra
):
    verdict = {"success": True, "failure": False}.get(status)
    record = {
        "schema_version": 1,
        "environment": "ruabench",
        "run_id": run_id,
        "trial_id": f"{task}/kitchen/{seed}",
        "method": "agent/demo",
        "method_kind": "agent",
        "task": task,
        "scene": "kitchen",
        "seed": seed,
        "budget": {"mode": mode, "max_sim_time_s": 20.0, "max_env_steps": 1000},
        "mode": mode,
        "execution": {"time_scale": 0.5 if mode == "realtime" else None, "max_lag_s": 0.2},
        "status": status,
        "stop_reason": status,
        "native_verdict": verdict,
        "native_task_status": status if verdict is not None else None,
        "native_task_reason": "cube placed" if verdict else None,
        "task_score": {
            "total": score,
            "weights": {"grasp": 40, "place": 60},
            "points": {"grasp": 40, "place": 60 if verdict else 0},
            "checks": {"grasp": True, "place": bool(verdict)},
            "current_checks": {"grasp": False},
            "completion_adjustment": None,
        },
        "token_ledger": {
            "coverage": "partial",
            "entries": [
                {"request_id": "a", "input_tokens": 120, "output_tokens": 30},
                {"request_id": "b", "input_tokens": 80, "output_tokens": None},
            ],
        },
        "timing": {
            "scope": "ruabench_executor",
            "run_s": 12.0,
            "success_s": 11.0 if verdict else None,
            "stop_s": 11.0,
            "tail_s": 1.0,
            "observed_s": 12.0,
            "terminal_sim_s": 5.5,
            "success_sim_s": 5.5 if verdict else None,
        },
    }
    record.update(extra)
    return record


def progress():
    def event(wall, status, score, points, height):
        return {
            "wall_s": wall,
            "sim_s": wall / 2,
            "native_status": status,
            "native_score": score,
            "points": points,
            "progress": height,
        }

    return {
        "schema": "ruabench.anytime-progress.v1",
        "t_max_wall_s": 40.0,
        "events": [
            event(0.5, "running", 0, {"grasp": 0, "place": 0}, 0.0),
            event(4.0, "running", 40, {"grasp": 40, "place": 0}, 40.0),
            event(11.0, "success", 100, {"grasp": 40, "place": 60}, 100.0),
        ],
        "area_wall_s": 3180.0,
        "at_score": 79.5,
    }


def write_trace(folder, payloads, *, start=1_700_000_000_000):
    """Write a bundle from (offset_ms, payload) pairs."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "schema_version": 2,
                "seq": seq,
                "wall_time_unix_ms": start + offset,
                "rollout_id": "rollout",
                "thread_id": "thread",
                "payload": payload,
            }
        )
        for seq, (offset, payload) in enumerate(payloads)
    ]
    path = folder / "trace.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def reference(path):
    return {"raw_payload_id": "raw", "kind": {"type": "other"}, "path": path}


def metrics_path(root, run_id, trial="trial"):
    return root / trial / "environment/episodes" / run_id / "episode_metrics.json"


@pytest.fixture
def run_dir(tmp_path):
    root = tmp_path / "run"
    passing = episode("pass-1", anytime_progress=progress())
    passing["task_score"]["subtask_first_completion"] = {
        "grasp": {"first_wall_s": 4.0, "first_sim_s": 2.0},
        "place": {"first_wall_s": 11.0, "first_sim_s": 5.5},
    }
    write_json(metrics_path(root, "pass-1", "trial-pass"), passing)
    codex = root / "trial-pass/trajectories/task-1/codex/bundle"
    write_json(codex / "payloads/request.json", {"input": [{"role": "user", "content": "go"}]})
    write_json(codex / "payloads/response.json", {"output_items": [{"text": "grasp"}]})
    write_json(codex / "payloads/invocation.json", {"tool": "move", "arguments": {"x": 1}})
    write_json(codex / "payloads/result.json", {"ok": True})
    write_trace(
        codex,
        [
            (
                0,
                {
                    "type": "inference_started",
                    "inference_call_id": "i1",
                    "model": "demo-model",
                    "request_payload": reference("payloads/request.json"),
                },
            ),
            (
                4000,
                {
                    "type": "inference_completed",
                    "inference_call_id": "i1",
                    "response_payload": reference("payloads/response.json"),
                },
            ),
            (
                4000,
                {"type": "code_cell_started", "runtime_cell_id": "c", "model_visible_call_id": "m"},
            ),
            (
                5000,
                {
                    "type": "tool_call_started",
                    "tool_call_id": "t1",
                    "requester": {"type": "model"},
                    "kind": {"type": "mcp", "server": "robot", "tool": "move"},
                    "summary": {"type": "generic", "label": "move arm"},
                    "invocation_payload": reference("payloads/invocation.json"),
                },
            ),
            (
                5100,
                {
                    "type": "mcp_tool_call_correlation_assigned",
                    "tool_call_id": "t1",
                    "mcp_call_id": "mcp-1",
                },
            ),
            (
                8000,
                {
                    "type": "tool_call_ended",
                    "tool_call_id": "t1",
                    "status": "completed",
                    "result_payload": reference("payloads/result.json"),
                },
            ),
            (
                9000,
                {
                    "type": "inference_started",
                    "inference_call_id": "i2",
                    "request_payload": reference("payloads/request.json"),
                },
            ),
            (10000, {"type": "inference_cancelled", "inference_call_id": "i2", "reason": "stop"}),
        ],
    )
    write_json(
        metrics_path(root, "fail-1", "trial-fail"),
        episode("fail-1", "failure", 40, seed=1, native_task_reason="cube dropped"),
    )
    write_json(
        metrics_path(root, "timeout-1", "trial-timeout"),
        episode("timeout-1", "failure", 0, task="open_drawer", stop_reason="timeout"),
    )
    write_json(
        metrics_path(root, "infra-1", "trial-infra"),
        episode(
            "infra-1",
            "infra_invalid",
            None,
            task="open_drawer",
            seed=1,
            stop_reason="infrastructure_invalid",
            infrastructure_reason="realtime_clock_overrun",
            token_ledger={"coverage": "unknown", "entries": []},
        ),
    )
    write_json(
        metrics_path(root, "unresolved-1", "trial-unresolved"),
        episode("unresolved-1", "unresolved", None, task="stack", stop_reason="reset", timing={}),
    )
    write_json(
        root / "offline/episodes/offline-1/episode_metrics.json",
        episode(
            "offline-1", task="stack", seed=1, mode="offline", token_ledger="-", method_kind="vla"
        ),
    )
    write_json(
        root / "summary.json",
        {
            "scope": {"method": "agent/demo", "mode": "realtime", "difficulty": "medium"},
            "performance": {"planned": 7, "valid": 4, "mean_score": 60.0},
            "anytime_progress": {"planned": 7, "scored": 1, "mean_at_score": 79.5},
            "layout_condition": {"name": "fixed"},
            "cells": ["not needed by the viewer"],
        },
    )
    return root


def by_id(bundle):
    return {item["run_id"]: item for item in bundle["episodes"]}


def embedded(page):
    match = re.search(
        r'<script id="ruabench-trace-data" type="application/json">(.*?)</script>', page, re.S
    )

    def reject(value):
        raise AssertionError(f"non-standard JSON constant {value}")

    return json.loads(match.group(1), parse_constant=reject)


def single(tmp_path, payloads, limit=8000, **extra):
    root = tmp_path / "run"
    folder = root / "episodes/one"
    write_json(folder / "episode_metrics.json", episode("one", **extra))
    write_trace(folder / "codex", payloads)
    return root, viewer.load_run_bundle(root, limit)


def test_bundle_classifies_and_orders_episodes(run_dir):
    bundle = viewer.load_run_bundle(run_dir)
    episodes = by_id(bundle)
    assert {key: value["outcome"] for key, value in episodes.items()} == {
        "pass-1": "success",
        "fail-1": "failure",
        "timeout-1": "timeout",
        "infra-1": "infra",
        "unresolved-1": "unresolved",
        "offline-1": "success",
    }
    order = [item["outcome"] for item in bundle["episodes"]]
    assert set(order[:3]) == {"failure", "timeout", "infra"}
    assert order[3:] == ["unresolved", "success", "success"]
    totals = bundle["totals"]
    assert (totals["episodes"], totals["success"], totals["timeout"]) == (6, 2, 1)
    assert totals["mean_score"] == pytest.approx(60)
    assert totals["mean_at_score"] == pytest.approx(79.5)
    assert {key for key, value in episodes.items() if value["timed_out"]} == {
        "timeout-1",
        "infra-1",
    }
    assert {key for key, value in episodes.items() if value["high_variance"]} == {
        "pass-1",
        "fail-1",
    }
    assert bundle["warnings"] == []


def test_bundle_extracts_summary_and_optional_fields(run_dir):
    bundle = viewer.load_run_bundle(run_dir)
    (summary,) = bundle["summaries"]
    assert set(summary) == {
        "path",
        "scope",
        "performance",
        "anytime_progress",
        "layout_condition",
    }
    episodes = by_id(bundle)
    assert episodes["pass-1"]["tokens"] == {
        "coverage": "partial",
        "input": 200,
        "output": 30,
        "entries": 2,
    }
    assert episodes["offline-1"]["tokens"]["coverage"] == "not_applicable"
    assert episodes["infra-1"]["tokens"]["input"] is None
    assert "anytime_progress" not in episodes["offline-1"]["metrics"]
    assert episodes["offline-1"]["trace"] is None
    assert episodes["unresolved-1"]["breakdown"] is None
    assert episodes["fail-1"]["breakdown"] == {
        "source": "timing",
        "window_s": 12.0,
        "active_s": 11.0,
        "tail_s": 1.0,
    }
    assert {"name": "time_scale", "value": 0.5} in episodes["pass-1"]["flags"]


def test_trace_events_payloads_and_breakdown(run_dir):
    item = by_id(viewer.load_run_bundle(run_dir))["pass-1"]
    events = item["trace"]["events"]
    assert [event["seq"] for event in events] == list(range(8))
    assert events[1]["duration_s"] == pytest.approx(4)
    assert events[5]["duration_s"] == pytest.approx(3)
    assert "robot move" in events[3]["summary"]
    assert events[7]["status"] == "cancelled"
    fields = [(p["field"], p["status"]) for event in events for p in event["payloads"]]
    assert fields == [
        ("request_payload", "ok"),
        ("response_payload", "ok"),
        ("invocation_payload", "ok"),
        ("result_payload", "ok"),
        ("request_payload", "ok"),
    ]
    assert item["trace"]["warnings"] == []
    assert item["breakdown"] == {
        "source": "trace",
        "window_s": pytest.approx(10),
        "inference_s": pytest.approx(5),
        "tool_s": pytest.approx(3),
        "overhead_s": pytest.approx(2),
        "unclosed_spans": 0,
    }


def test_overlapping_and_unclosed_spans_are_not_double_counted(tmp_path):
    _, bundle = single(
        tmp_path,
        [
            (0, {"type": "inference_started", "inference_call_id": "a"}),
            (1000, {"type": "tool_call_started", "tool_call_id": "t"}),
            (2000, {"type": "inference_completed", "inference_call_id": "a"}),
            (3000, {"type": "tool_call_ended", "tool_call_id": "t", "status": "completed"}),
            (3500, {"type": "inference_started", "inference_call_id": "never-ended"}),
            (4000, {"type": "note"}),
        ],
    )
    breakdown = bundle["episodes"][0]["breakdown"]
    assert breakdown["inference_s"] == pytest.approx(2)
    assert breakdown["tool_s"] == pytest.approx(1)
    assert breakdown["overhead_s"] == pytest.approx(1)
    assert breakdown["unclosed_spans"] == 1


def test_recorded_model_requests_provide_a_breakdown_without_a_trace(tmp_path):
    timing = {"run_s": 10.0, "model_request_wall_s": {"count": 4, "mean": 0.5}}
    write_json(tmp_path / "episode_metrics.json", episode("vla", timing=timing))
    breakdown = viewer.load_run_bundle(tmp_path)["episodes"][0]["breakdown"]
    assert breakdown["source"] == "model_requests"
    assert breakdown["inference_s"] == pytest.approx(2)
    assert breakdown["tool_s"] is None


def test_ambiguous_trace_is_reported_instead_of_guessed(tmp_path):
    for name in ("one", "two"):
        write_json(tmp_path / "episodes" / name / "episode_metrics.json", episode(name))
    write_trace(tmp_path / "codex", [(0, {"type": "note"})])
    write_trace(tmp_path / "trajectories/two/codex", [(0, {"type": "note"})])
    bundle = viewer.load_run_bundle(tmp_path)
    episodes = by_id(bundle)
    assert episodes["one"]["trace"] is None
    assert episodes["two"]["trace"]["sources"] == ["trajectories/two/codex/trace.jsonl"]
    assert len(bundle["warnings"]) == 1
    assert "does not match a single episode" in bundle["warnings"][0]


def test_trace_of_an_unrecorded_trial_is_not_given_to_another(tmp_path):
    write_json(metrics_path(tmp_path, "one", "trial-a"), episode("one"))
    write_trace(tmp_path / "trial-b/trajectories/x/codex", [(0, {"type": "note"})])
    bundle = viewer.load_run_bundle(tmp_path)
    assert bundle["episodes"][0]["trace"] is None
    assert len(bundle["warnings"]) == 1


def test_missing_and_empty_directories_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Missing run directory"):
        viewer.load_run_bundle(tmp_path / "absent")
    with pytest.raises(ValueError, match="No episode_metrics.json files"):
        viewer.load_run_bundle(tmp_path)


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_payload_limit_is_rejected(tmp_path, limit):
    with pytest.raises(ValueError, match="max_payload_chars"):
        viewer.load_run_bundle(tmp_path, limit)


def test_directory_cycles_and_aliases_are_visited_once(run_dir):
    (run_dir / "trial-pass/loop").symlink_to(run_dir, target_is_directory=True)
    (run_dir / "alias").symlink_to(run_dir / "trial-fail", target_is_directory=True)
    assert viewer.load_run_bundle(run_dir)["totals"]["episodes"] == 6


def test_malformed_artifacts_become_warnings(run_dir):
    bad = metrics_path(run_dir, "bad", "trial-bad")
    bad.parent.mkdir(parents=True)
    bad.write_text("{", encoding="utf-8")
    deep = metrics_path(run_dir, "deep", "trial-deep")
    deep.parent.mkdir(parents=True)
    deep.write_text('{"a":' + "[" * 500 + "]" * 500 + "}", encoding="utf-8")
    (run_dir / "trial-pass/summary.json").write_text("nope", encoding="utf-8")
    trace = run_dir / "trial-pass/trajectories/task-1/codex/bundle/trace.jsonl"
    trace.write_text(trace.read_text() + "{broken\n[]\n", encoding="utf-8")
    bundle = viewer.load_run_bundle(run_dir)
    assert bundle["totals"]["episodes"] == 6
    assert len(bundle["warnings"]) == 3
    assert len(by_id(bundle)["pass-1"]["trace"]["warnings"]) == 2


def test_markup_in_artifacts_cannot_leave_the_data_block(tmp_path):
    folder = tmp_path / "run/episodes/one"
    record = episode(
        "one", "failure", 0, task=ATTACK, stop_reason=ATTACK, native_task_reason=ATTACK
    )
    record["task_score"]["points"][ATTACK] = 1
    write_json(folder / "episode_metrics.json", record)
    write_json(folder / "codex/payloads/1.json", {"input": [ATTACK, "\u2028\u2029&"]})
    write_trace(
        folder / "codex",
        [
            (
                0,
                {
                    "type": "inference_started",
                    "inference_call_id": ATTACK,
                    "request_payload": reference("payloads/1.json"),
                },
            )
        ],
    )
    page = viewer.render_trace_viewer_html(viewer.load_run_bundle(tmp_path / "run"))
    assert ATTACK not in page
    assert "<img" not in page
    assert page.count("</script>") == page.count("<script") == 2
    raw = page.split('type="application/json">', 1)[1].split("</script>", 1)[0]
    assert not set("<>&\u2028\u2029") & set(raw)
    item = embedded(page)["episodes"][0]
    assert item["task"] == item["metrics"]["stop_reason"] == ATTACK
    assert ATTACK in item["trace"]["events"][0]["payloads"][0]["text"]


def test_page_is_self_contained_and_never_parses_markup(run_dir):
    page = viewer.render_trace_viewer_html(viewer.load_run_bundle(run_dir))
    code = page.replace("http://www.w3.org/2000/svg", "")
    assert not re.search(r"https?://|<link|\bsrc=|@import|url\(", code)
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(", page)
    assert "default-src 'none'" in page
    assert str(run_dir) not in page


@pytest.mark.parametrize("kind", ["parent", "absolute", "inside_parent", "symlink", "folder_link"])
def test_unsafe_payload_paths_are_never_read(tmp_path, monkeypatch, kind):
    secret = tmp_path / "outside/secret.json"
    write_json(secret, {"token": "TOP-SECRET-VALUE"})
    codex = tmp_path / "run/episodes/one/codex"
    codex.mkdir(parents=True)
    path = {
        "parent": "../../../../outside/secret.json",
        "absolute": str(secret),
        "inside_parent": "payloads/../payloads/ok.json",
        "symlink": "link.json",
        "folder_link": "payloads/secret.json",
    }[kind]
    if kind == "symlink":
        (codex / "link.json").symlink_to(secret)
    elif kind == "folder_link":
        (codex / "payloads").symlink_to(secret.parent, target_is_directory=True)

    original = Path.read_text

    def guarded(self, *args, **kwargs):
        assert self.resolve() != secret.resolve(), "read a file outside the trace bundle"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded)
    root, bundle = single(
        tmp_path,
        [(0, {"type": "tool_call_ended", "tool_call_id": "t", "result_payload": reference(path)})],
    )
    (payload,) = bundle["episodes"][0]["trace"]["events"][0]["payloads"]
    assert payload["status"] == "blocked"
    assert "unsafe" in payload["reason"]
    assert "text" not in payload
    assert "TOP-SECRET-VALUE" not in viewer.render_trace_viewer_html(bundle)


def test_system_path_reference_is_blocked(tmp_path):
    _, bundle = single(
        tmp_path,
        [(0, {"type": "inference_started", "request_payload": reference("../../etc/passwd")})],
    )
    assert bundle["episodes"][0]["trace"]["events"][0]["payloads"][0]["status"] == "blocked"


def test_linked_trace_file_outside_its_bundle_is_blocked(tmp_path):
    outside = write_trace(tmp_path / "outside", [(0, {"type": "SECRET-EVENT"})])
    folder = tmp_path / "run/episodes/one"
    write_json(folder / "episode_metrics.json", episode("one"))
    (folder / "trace.jsonl").symlink_to(outside)
    trace = viewer.load_run_bundle(tmp_path / "run")["episodes"][0]["trace"]
    assert trace["events"] == []
    assert "blocked" in trace["warnings"][0]


def test_missing_and_malformed_payload_references(tmp_path):
    payload = {
        "type": "inference_failed",
        "request_payload": reference("gone.json"),
        "response_payload": {"no_path": True},
        "partial_response_payload": reference("bad\0name"),
    }
    _, bundle = single(tmp_path, [(0, payload)])
    statuses = [p["status"] for p in bundle["episodes"][0]["trace"]["events"][0]["payloads"]]
    assert statuses == ["missing", "error", "blocked"]


def test_large_payloads_are_truncated_with_their_original_size(tmp_path):
    value = {"input": ["x" * 5000]}
    codex = tmp_path / "run/episodes/one/codex"
    write_json(codex / "big.json", value)
    write_json(codex / "small.json", {"output_items": []})
    event = {
        "type": "inference_started",
        "request_payload": reference("big.json"),
        "response_payload": reference("small.json"),
    }
    _, bundle = single(tmp_path, [(0, event)], limit=100)
    big, small = bundle["episodes"][0]["trace"]["events"][0]["payloads"]
    assert big["truncated"] is True
    assert len(big["text"]) == 100
    assert big["original_chars"] == len(json.dumps(value, indent=2))
    assert small["truncated"] is False


def test_non_finite_numbers_become_null(tmp_path):
    record = episode("one", score=float("nan"))
    record["timing"].update(run_s=float("inf"), observed_s=float("-inf"))
    record["seed"] = 10**400
    record["anytime_progress"] = {"at_score": float("nan"), "events": [], "t_max_wall_s": 1}
    folder = tmp_path / "episodes/one"
    write_json(folder / "episode_metrics.json", record)
    write_trace(folder, [(0, {"type": "note", "value": float("nan")}), (10**400, {"type": "note"})])
    bundle = viewer.load_run_bundle(tmp_path)
    item = embedded(viewer.render_trace_viewer_html(bundle))["episodes"][0]
    assert item["score"] is item["at_score"] is None
    assert item["metrics"]["timing"]["run_s"] is None
    assert '"value": null' in item["trace"]["events"][0]["detail"]["text"]
    assert item["trace"]["events"][1]["time_s"] is None


def test_main_writes_a_deterministic_page(run_dir, tmp_path, capsys):
    out = tmp_path / "nested/view.html"
    viewer.main([str(run_dir), "--out", str(out), "--max-payload-chars", "10"])
    first = out.read_bytes()
    assert "Wrote" in capsys.readouterr().out
    data = embedded(first.decode())
    assert data["schema"] == viewer.BUNDLE_SCHEMA
    assert data["max_payload_chars"] == 10
    assert viewer.generate_trace_viewer(run_dir, out, max_payload_chars=10) == out
    assert out.read_bytes() == first
    assert [path.name for path in out.parent.iterdir()] == ["view.html"]


def test_main_reports_invalid_input(tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        viewer.main([str(tmp_path), "--out", str(tmp_path / "view.html")])
    assert stopped.value.code == 2
    assert "No episode_metrics.json files" in capsys.readouterr().err
    assert not (tmp_path / "view.html").exists()


@pytest.mark.parametrize("command", ["module", "file"])
def test_command_line_execution(run_dir, tmp_path, command):
    if command == "module" and importlib.util.find_spec("omegaconf") is None:
        # Importing the parent ruabench.runner package requires OmegaConf.
        pytest.skip("RUABench package dependencies are not installed")
    out = tmp_path / "view.html"
    target = ["-m", MODULE] if command == "module" else [str(SOURCE)]
    result = subprocess.run(
        [sys.executable, *target, str(run_dir), "--out", str(out)],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert embedded(out.read_text(encoding="utf-8"))["totals"]["episodes"] == 6


def headline(bundle):
    return bundle["totals"]["mean_score"], bundle["totals"]["mean_at_score"]


def with_progress(run_id, **extra):
    return episode(run_id, anytime_progress=progress(), **extra)


def write_episodes(root, *records):
    for record in records:
        write_json(root / "episodes" / record["run_id"] / "episode_metrics.json", record)
    return viewer.load_run_bundle(root)


# Headline eligibility


def test_ineligible_attempts_do_not_reach_headline_statistics(tmp_path):
    invalid = episode("infra", "infra_invalid", 10, seed=2)
    unresolved = episode("unresolved", "unresolved", 20, seed=3)
    for record in (invalid, unresolved):
        record["anytime_progress"] = {**progress(), "at_score": 1.0}
    bundle = write_episodes(
        tmp_path,
        with_progress("scored"),
        episode("assisted", "failure", 0, seed=1, manual_intervention=True),
        invalid,
        unresolved,
    )
    assert headline(bundle) == (100, 79.5)
    assert (bundle["totals"]["eligible"], bundle["totals"]["assisted"]) == (1, 1)
    assert not any(item["high_variance"] for item in bundle["episodes"])
    episodes = by_id(bundle)
    assert episodes["scored"]["exclusion"] is None
    assert episodes["assisted"]["exclusion"] == "manual intervention"
    assert episodes["assisted"]["score"] == 0


def test_unscored_attempts_with_valid_curves_are_excluded_without_warnings(tmp_path):
    record = with_progress("open", status="unresolved", score=None)
    record["anytime_progress"].update(area_wall_s=None, at_score=None)
    bundle = write_episodes(tmp_path, record)
    assert bundle["warnings"] == []
    assert headline(bundle) == (None, None)
    assert bundle["episodes"][0]["exclusion"] == "unresolved"


# Trace ownership


@pytest.mark.parametrize("folder", ["rpent-trial-b", "codex", "trial-b/trajectories/x/codex"])
def test_trace_in_a_sibling_directory_is_unattached(tmp_path, folder):
    write_json(metrics_path(tmp_path, "one", "trial-a"), episode("one"))
    write_trace(tmp_path / folder, [(0, {"type": "note"})])
    bundle = viewer.load_run_bundle(tmp_path)
    assert bundle["episodes"][0]["trace"] is None
    (warning,) = bundle["warnings"]
    assert warning.startswith(f"{folder}/trace.jsonl: unattached")


@pytest.mark.parametrize("layout", ["environment/env_0/episodes", "environment/episodes"])
def test_trace_in_the_own_trial_directory_is_attached(tmp_path, layout):
    write_json(tmp_path / "trial" / layout / "one/episode_metrics.json", episode("one"))
    write_trace(tmp_path / "trial/trajectories/t/codex", [(0, {"type": "note"})])
    assert viewer.load_run_bundle(tmp_path)["episodes"][0]["trace"] is not None


@pytest.mark.parametrize("extra", ["task", "episode"])
def test_shared_trial_directory_with_an_unrecorded_attempt_is_ambiguous(tmp_path, extra):
    write_json(metrics_path(tmp_path, "one"), episode("one"))
    write_trace(tmp_path / "trial/trajectories/a/codex", [(0, {"type": "note"})])
    if extra == "task":
        write_trace(tmp_path / "trial/trajectories/b/codex", [(0, {"type": "note"})])
    else:
        unreadable = metrics_path(tmp_path, "two")
        unreadable.parent.mkdir()
        unreadable.write_text("{", encoding="utf-8")
    bundle = viewer.load_run_bundle(tmp_path)
    assert bundle["episodes"][0]["trace"] is None
    assert any("unattached" in warning for warning in bundle["warnings"])


def test_trace_matches_an_explicit_trial_id(tmp_path):
    write_json(tmp_path / "metrics/one/episode_metrics.json", episode("one"))
    write_trace(tmp_path / "traces/pick_cube/kitchen/0", [(0, {"type": "note"})])
    write_trace(tmp_path / "traces/pick_cube/kitchen/01", [(0, {"type": "note"})])
    bundle = viewer.load_run_bundle(tmp_path)
    assert bundle["episodes"][0]["trace"]["sources"] == ["traces/pick_cube/kitchen/0/trace.jsonl"]
    assert len(bundle["warnings"]) == 1


@pytest.mark.parametrize(
    "unrecorded", ["easy/pick_cube/kitchen/0", "hard/pick_cube/kitchen/0.incomplete-1"]
)
def test_other_attempts_at_a_trial_id_are_unattached(tmp_path, unrecorded):
    trial = tmp_path / "hard/pick_cube/kitchen/0"
    write_json(trial / "environment/env_0/episodes/one/episode_metrics.json", episode("one"))
    write_trace(trial / "trajectories/t/codex", [(0, {"type": "note"})])
    write_trace(tmp_path / unrecorded / "trajectories/t/codex", [(0, {"type": "note"})])
    bundle = viewer.load_run_bundle(tmp_path)
    assert bundle["episodes"][0]["trace"]["sources"] == [
        "hard/pick_cube/kitchen/0/trajectories/t/codex/trace.jsonl"
    ]
    assert len(bundle["warnings"]) == 1


# Trace validation


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"schema_version": 1}, "mixed schema_version"),
        ({"schema_version": 3}, "unsupported schema_version 3"),
        ({"schema_version": True}, "unsupported schema_version"),
        ({"schema_version": ...}, "missing event field schema_version"),
        ({"seq": 0}, "duplicate event sequence"),
        ({"seq": "1"}, "invalid event sequence"),
        ({"seq": ...}, "invalid event sequence"),
        ({"rollout_id": ...}, "missing event field rollout_id"),
        ({"thread_id": ...}, "missing event field thread_id"),
        ({"wall_time_unix_ms": ...}, "missing event field wall_time_unix_ms"),
        ({"payload": ...}, "missing event field payload"),
        ({"payload": []}, "event payload must be an object"),
        ({"payload": {}}, "missing event payload type"),
        ({"payload": {"type": "tool_call_ended", "tool_call_id": "t"}}, "missing status"),
        (
            {
                "payload": {
                    "type": "tool_call_started",
                    "tool_call_id": "t",
                    "requester": {"type": "code_cell"},
                    "kind": {},
                    "summary": {},
                }
            },
            "incomplete code-cell tool identity",
        ),
    ],
)
def test_invalid_trace_envelopes_are_reported(tmp_path, changes, expected):
    folder = tmp_path / "episodes/one"
    write_json(folder / "episode_metrics.json", episode("one"))
    path = write_trace(folder, [(0, {"type": "note"}), (1, {"type": "note"})])
    first, second = path.read_text(encoding="utf-8").splitlines()
    event = {**json.loads(second), **changes}
    event = {key: value for key, value in event.items() if value is not ...}
    path.write_text(f"{first}\n{json.dumps(event)}\n", encoding="utf-8")
    trace = viewer.load_run_bundle(tmp_path)["episodes"][0]["trace"]
    assert len(trace["events"]) == 2
    assert any(expected in warning for warning in trace["warnings"])


def test_repeated_trace_problems_share_one_warning(tmp_path):
    payload = {"type": "inference_completed"}
    _, bundle = single(tmp_path, [(i, payload) for i in range(4)])
    (warning,) = bundle["episodes"][0]["trace"]["warnings"]
    assert warning.endswith("inference_completed: missing inference_call_id (line 1 and 3 more)")


@pytest.mark.parametrize(
    ("field", "content", "reason"),
    [
        ("request_payload", "{broken", "not valid JSON"),
        ("request_payload", "[]", "payload must be an object"),
        ("request_payload", "{}", "no input list"),
        ("response_payload", '{"output_items": {}}', "no output_items list"),
        ("partial_response_payload", "{}", "no output_items list"),
    ],
)
def test_invalid_payload_content_is_marked_and_reported(tmp_path, field, content, reason):
    codex = tmp_path / "run/episodes/one/codex"
    codex.mkdir(parents=True)
    (codex / "payload.json").write_text(content, encoding="utf-8")
    event = {"type": "inference_failed", "inference_call_id": "i", field: reference("payload.json")}
    _, bundle = single(tmp_path, [(0, event)])
    trace = bundle["episodes"][0]["trace"]
    (payload,) = trace["events"][0]["payloads"]
    assert payload["status"] == "invalid"
    assert reason in payload["reason"]
    assert payload["text"]
    (warning,) = trace["warnings"]
    assert field in warning and reason in warning


# Metric validation


@pytest.mark.parametrize("version", [2, None, True, "1"])
def test_unsupported_episode_schema_is_excluded(tmp_path, version):
    bundle = write_episodes(
        tmp_path,
        with_progress("good"),
        episode("bad", "failure", 0, seed=1, schema_version=version),
    )
    assert headline(bundle) == (100, 79.5)
    assert not any(item["high_variance"] for item in bundle["episodes"])
    (warning,) = bundle["warnings"]
    assert "episodes/bad/" in warning and "schema_version" in warning


def _change_progress(**changes):
    return lambda record: record["anytime_progress"].update(changes)


def _change_height(record):
    record["anytime_progress"]["events"][1]["progress"] = 50.0


def _change_timing(**changes):
    return lambda record: record["timing"].update(changes)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (_change_progress(schema="other.v1"), "unsupported schema"),
        (_change_progress(at_score=99.0), "differs from the recomputed curve"),
        (_change_progress(area_wall_s=1.0), "differs from the recomputed curve"),
        (_change_progress(t_max_wall_s=20.0), "differs from the recomputed curve"),
        (_change_progress(events=[{}]), "missing field wall_s"),
        (_change_progress(events=7), "malformed record"),
        (_change_height, "differs from the recomputed curve"),
        (_change_timing(terminal_sim_s=1.0), "differs from the native episode"),
        (_change_timing(success_s=10.0), "success time differs"),
    ],
)
def test_inconsistent_progress_is_excluded(tmp_path, change, expected):
    bad = with_progress("bad", seed=1)
    change(bad)
    bundle = write_episodes(tmp_path, with_progress("good"), bad)
    assert headline(bundle) == (100, 79.5)
    assert bundle["totals"]["eligible"] == 1
    (warning,) = bundle["warnings"]
    assert "episodes/bad/" in warning and expected in warning
    assert expected in by_id(bundle)["bad"]["exclusion"]


def test_legacy_progress_schema_is_supported(tmp_path):
    record = with_progress("old", environment="rbench")
    record["anytime_progress"]["schema"] = "rbench.anytime-progress.v1"
    bundle = write_episodes(tmp_path, record)
    assert headline(bundle) == (100, 79.5)
    assert bundle["warnings"] == []


@pytest.mark.parametrize("changes", [{"native_verdict": False}, {"score": 60}, {"score": 101}])
def test_contradictory_verdicts_and_scores_are_excluded(tmp_path, changes):
    bundle = write_episodes(tmp_path, episode("bad", **changes))
    assert headline(bundle) == (None, None)
    assert len(bundle["warnings"]) == 1


# Spans, tokens and output


def test_long_call_ids_are_correlated_without_truncation(tmp_path):
    first, second = "x" * 500 + "a", "x" * 500 + "b"
    payloads = [
        (0, {"type": "tool_call_started", "tool_call_id": first}),
        (1000, {"type": "tool_call_started", "tool_call_id": second}),
        (3000, {"type": "tool_call_ended", "tool_call_id": first}),
        (7000, {"type": "tool_call_ended", "tool_call_id": second}),
        (8000, {"type": "inference_started", "inference_call_id": "a  b"}),
        (9000, {"type": "inference_completed", "inference_call_id": "a b"}),
    ]
    _, bundle = single(tmp_path, payloads)
    events = bundle["episodes"][0]["trace"]["events"]
    assert [event["duration_s"] for event in events] == [None, None, 3, 6, None, None]
    assert bundle["episodes"][0]["breakdown"]["unclosed_spans"] == 1
    assert len(events[0]["summary"]) < 200


def usage(request_id, inputs, outputs, **extra):
    return {
        "request_id": request_id,
        "input_tokens": inputs,
        "output_tokens": outputs,
        **extra,
    }


def test_repeated_token_exports_are_counted_once(tmp_path):
    entries = [
        usage("a", 100, 10, provider="p", module="planner"),
        usage("a", 100, 10, provider="p", module="planner"),
        usage("a", 7, 3, provider="p", module="perception"),
    ]
    ledger = {"coverage": "complete", "entries": entries}
    bundle = write_episodes(tmp_path, episode("one", token_ledger=ledger))
    assert bundle["episodes"][0]["tokens"] == {
        "coverage": "complete",
        "input": 107,
        "output": 13,
        "entries": 2,
    }
    assert bundle["warnings"] == []


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        ([usage("a", 1, 1), usage("a", 2, 1)], "conflicting token snapshots"),
        ([usage(None, 1, 1), usage(None, 1, 1)], "require request_id"),
        ([usage("a", -1, 1)], "nonnegative integers"),
        (["text"], "must be objects"),
    ],
)
def test_untrustworthy_token_ledgers_have_no_totals(tmp_path, entries, expected):
    ledger = {"coverage": "complete", "entries": entries}
    bundle = write_episodes(tmp_path, episode("one", token_ledger=ledger))
    tokens = bundle["episodes"][0]["tokens"]
    assert tokens["input"] is tokens["output"] is None
    (warning,) = bundle["warnings"]
    assert expected in warning
    assert bundle["totals"]["mean_score"] == 100


def test_writer_preserves_existing_temporary_files(run_dir, tmp_path):
    out = tmp_path / "out/view.html"
    out.parent.mkdir()
    other = out.with_name("view.html.tmp")
    other.write_text("another writer", encoding="utf-8")
    viewer.generate_trace_viewer(run_dir, out)
    assert other.read_text(encoding="utf-8") == "another writer"
    assert sorted(path.name for path in out.parent.iterdir()) == ["view.html", "view.html.tmp"]


def test_failed_write_keeps_the_previous_page_and_cleans_up(run_dir, tmp_path, monkeypatch):
    out = tmp_path / "out/view.html"
    out.parent.mkdir()
    out.write_text("previous", encoding="utf-8")

    def fail(source, target):
        assert Path(source).parent == out.parent
        raise OSError("disk error")

    monkeypatch.setattr(viewer.os, "replace", fail)
    with pytest.raises(OSError, match="disk error"):
        viewer.generate_trace_viewer(run_dir, out)
    assert out.read_text(encoding="utf-8") == "previous"
    assert list(out.parent.iterdir()) == [out]


def test_missing_curve_copy_does_not_generalize_about_offline_episodes(run_dir):
    page = viewer.render_trace_viewer_html(viewer.load_run_bundle(run_dir))
    assert "No anytime_progress curve was recorded for this episode." in page
    assert "Offline episodes do not" not in page
