import asyncio
import json

import pytest

from rbench.evaluation import record_model_usage
from rbench.evaluation.native import EpisodeMetrics, write_json_atomic
from rbench.evaluation.summary import main, summarize
from rbench.evaluation.usage import TokenLedger, capture_usage
from rbench.task.base import TaskResult, TaskStatus


def episode(
    seed=0,
    result=None,
    *,
    task="example",
    weights=None,
    clock=None,
    outcome="timeout",
    valid=True,
    error=None,
):
    if clock is None:
        clock = EpisodeMetrics(start=10, stop=15, drained=18, first_success=14)
    return clock.record(
        episode_id=f"run-{seed}",
        task=task,
        scene="warehouse",
        seed=seed,
        controller="sdk",
        method="method",
        instruction="move",
        budget={"max_env_steps": 100},
        result=result,
        weights=weights,
        outcome=outcome,
        valid=valid,
        infrastructure_error=error,
        observed=20,
    )


def plan(record):
    return {k: record[k] for k in ("trial_id", "method", "task", "scene", "seed")}


def test_forfeited_expert_points_are_a_separate_measured_snapshot():
    result = TaskResult(
        TaskStatus.FAILURE,
        metrics={"score_paper": 0, "subtask_paper": True, "before_expert_failure_paper": 45},
    )
    aborted = episode(result=result, weights={"paper": 45}, outcome="expert_failed")
    ordinary = episode(1, TaskResult(TaskStatus.RUNNING, metrics={"score_paper": 0}))
    another = episode(
        2,
        TaskResult(
            TaskStatus.FAILURE, metrics={"score_other": 0, "before_expert_failure_other": 5}
        ),
        weights={"other": 5},
        outcome="expert_failed",
    )
    records = [aborted, ordinary, another]
    report = summarize([plan(record) for record in records], records)
    for row in (report["tasks"][0], report["cells"][0]):
        scores = row["task_scores"]
        assert scores["points"]["paper"] == {"mean": 0, "measured": 2, "missing": 1}
        assert scores["points_before_expert_failure"]["paper"] == {
            "mean": 45,
            "measured": 1,
            "missing": 1,
        }

    score = aborted["task_score"]
    assert score["checks"]["paper"] is True
    score["points_before_expert_failure"]["paper"] = 46
    with pytest.raises(ValueError, match="exceed weight"):
        summarize([plan(aborted)], [aborted])
    score["points_before_expert_failure"] = {"other": 0}
    with pytest.raises(ValueError, match="matching zero-credit"):
        summarize([plan(aborted)], [aborted])


def test_drawer_dispatch_partial_score_survives_mixed_task_summary():
    # Drawer dispatch publishes equally weighted flags as floats, with aggregate metadata.
    parts = {
        "carton_3_loaded": 25,
        "cylinder_loaded": 25,
        "correct_cargo_loaded": 25,
        "shipment_dispatched": 0,
    }
    native = TaskResult(
        TaskStatus.FAILURE,
        "dispatch_timeout",
        score=75,
        metrics={
            **{f"subtask_{name}": float(points > 0) for name, points in parts.items()},
            **{f"score_{name}": float(points) for name, points in parts.items()},
            "score_total": 75.0,
            "score_max": 100.0,
        },
    )
    drawer = episode(result=native, task="DRAWER-DISPATCH-01")
    success = episode(1, TaskResult(TaskStatus.SUCCESS), outcome="success")
    score = drawer["task_score"]
    assert score["points"] == parts
    assert score["checks"].keys() == parts.keys()
    for name, points in parts.items():
        assert score["checks"][name] is (points > 0)
    report = summarize([plan(drawer), plan(success)], [drawer, success])
    tasks = {row["task"]: row for row in report["tasks"]}
    drawer_task = tasks["DRAWER-DISPATCH-01"]
    assert (
        drawer_task["valid"],
        drawer_task["successes"],
        drawer_task["task_scores"]["total"]["mean"],
    ) == (1, 0, 75)
    assert tasks["example"]["successes"] == 1


@pytest.mark.parametrize("progress", [0.0, 0.5, 1.0])
def test_progress_diagnostics_and_settlement_are_separate_from_components(progress):
    native = TaskResult(
        TaskStatus.FAILURE,
        score=99,
        metrics={
            "score_reach": 100,
            "score_total": 100.0,
            "score_adjustment": -1.0,
            "subtask_reach": 1.0,
            "current_subtask_reach": 0.0,
            "subtask_hold": 0.0,
            "subtask_observed": True,
            "subtask_progress": progress,
            "subtask_score": 100.0,
            "subtask_hold_score": 0.0,
        },
    )
    record = episode(result=native, weights={"hold": 10})
    score = record["task_score"]
    assert score["total"] == 99
    assert score["checks"] == {"reach": True, "hold": False, "observed": True}
    assert score["current_checks"]["reach"] is False
    assert score["points"] == {"reach": 100}
    summary = summarize([plan(record)], [record])["tasks"][0]
    assert summary["task_scores"]["completion_adjustment"]["mean"] == -1


def test_final_native_verdict_once_independent_of_current_partial_points(tmp_path):
    done = episode(
        result=TaskResult(
            TaskStatus.SUCCESS,
            metrics={
                "score_reach": 15,
                "score_hold": 0,
                "subtask_hold": False,
                "score_completion_adjustment": 85,
            },
        ),
        outcome="success",
    )
    partial = episode(
        1,
        TaskResult(
            TaskStatus.RUNNING,
            score=15,
            metrics={
                "score_reach": 15,
                "subtask_hold": False,
                "distance_m": 0.02,
            },
        ),
    )
    invalid = {
        **partial,
        "run_id": "bad",
        "status": "infra_invalid",
        "native_verdict": None,
        "verdict_source": None,
    }
    missing = plan(episode(2))
    manifest = {"trials": [plan(done), plan(partial), missing]}
    write_json_atomic(tmp_path / "plan.json", manifest)
    for record in (done, done, partial, invalid):
        write_json_atomic(tmp_path / record["run_id"] / "episode_metrics.json", record)
    main([str(tmp_path / "plan.json"), str(tmp_path), str(tmp_path / "summary.json")])
    report = json.loads((tmp_path / "summary.json").read_text())
    (task,) = report["tasks"]
    assert (task["successes"], task["valid"], task["unresolved"], task["native_sr"]) == (
        1,
        2,
        1,
        0.5,
    )
    assert task["infra_invalid_attempts"] == 1
    assert task["task_scores"]["total"]["mean"] == 57.5
    assert task["task_scores"]["points"]["hold"] == {"mean": 0, "measured": 1, "missing": 1}
    assert task["task_scores"]["checks"]["hold"]["mean"] == 0
    assert task["task_scores"]["completion_adjustment"]["mean"] == 85
    assert report["methods"][0]["native_sr_macro"] is None
    assert done["timing"] == dict(
        scope="rbench_executor", run_s=8, success_s=4, stop_s=5, tail_s=3, observed_s=8
    )
    assert partial["timing"]["success_s"] is None
    assert done["native_task_status"] == "success"
    assert done["verdict_source"] == "RBench.TaskResult.status"
    assert partial["native_task_status"] == "running"
    assert partial["verdict_source"] == "RBench.runtime_outcome"
    assert set(partial["task_score"]["points"]) == {"reach"}
    with pytest.raises(ValueError, match="Duplicate run_id"):
        summarize(manifest["trials"], [done, done])
    with pytest.raises(ValueError, match="positive native verdict"):
        summarize(manifest["trials"], [{**done, "native_verdict": False}])


def test_opaque_and_late_policy_calls_do_not_fabricate_usage_or_drain():
    clock = EpisodeMetrics(method_kind="agent", start=1, stop=3, drained=3.5, outstanding=9)
    record = episode(clock=clock, result=TaskResult(TaskStatus.RUNNING))
    assert record["timing"]["run_s"] is None and record["timing"]["observed_s"] == 19
    assert record["token_ledger"]["coverage"] == "unknown"
    clock.policy_returned(dict(request_id=8, type="reply", returned_s=7))
    assert clock.outstanding == 9
    clock.policy_returned(dict(request_id=9, type="reply", returned_s=5))
    record = episode(clock=clock)
    assert record["timing"]["tail_s"] == 2
    assert record["token_ledger"]["entries"][0]["input_tokens"] is None
    clock.method_failure = True
    failed = episode(
        clock=clock,
        valid=False,
        outcome="agent_invalid_action",
        result=TaskResult(TaskStatus.RUNNING, score=10),
    )
    assert (failed["status"], failed["task_score"]["total"]) == ("failure", 10)
    assert failed["native_task_status"] == "running"
    assert failed["stop_reason"] == "agent_invalid_action"
    assert failed["verdict_source"] == "RBench.method_failure"
    infrastructure = episode(
        clock=clock,
        valid=False,
        error="renderer failed",
        result=TaskResult(TaskStatus.RUNNING, metrics={"score_paper": 10}, score=10),
    )
    assert infrastructure["status"] == "infra_invalid"
    assert infrastructure["task_score"]["total"] is None
    assert infrastructure["task_score"]["points"] == {"paper": 10}
    assert episode(clock=clock, outcome="reset")["status"] == "unresolved"


def test_model_native_usage_scoped_per_call_with_retries_and_cumulative_updates():
    def add(id, inputs, outputs, model="one"):
        record_model_usage(
            request_id=id,
            provider="api",
            model=model,
            module="policy",
            stage="planning",
            input_tokens=inputs,
            output_tokens=outputs,
            raw_usage={"cached": 5},
        )

    async def call():
        with capture_usage() as outer:
            await asyncio.to_thread(add, "r", 9, 3)
            await asyncio.to_thread(add, "r", 12, 4)
            add("retry", 8, None)
            with capture_usage() as inner:
                add("r", 2, 0, "two")
        return outer.to_dict(), inner.to_dict()

    outer, inner = asyncio.run(call())
    assert outer["coverage"] == "partial"
    assert [(e["input_tokens"], e["output_tokens"]) for e in outer["entries"]] == [
        (12, 4),
        (8, None),
    ]
    assert inner["coverage"] == "complete" and inner["entries"][0]["model"] == "two"
    with pytest.raises(RuntimeError, match="no active"):
        add("r", 1, 2)
    assert TokenLedger().to_dict() == {"entries": [], "coverage": "unknown"}
    with pytest.raises(ValueError):
        TokenLedger().record_usage(
            request_id="x", model="m", module="p", stage="execution", input_tokens=-1
        )


def test_sdk_usage_routing_remains_bound_to_episode_id():
    from types import SimpleNamespace

    from rbench.runtime.environment import RBenchEnvironment

    env = object.__new__(RBenchEnvironment)
    env._client = False
    env.slots = [
        SimpleNamespace(episode_id=str(i), metrics=EpisodeMetrics(method_kind="agent"))
        for i in (1, 2)
    ]
    entry = dict(
        request_id="a",
        model="sdk",
        module="vision",
        stage="observation",
        input_tokens=14,
        output_tokens=None,
    )
    env.record_model_usage("2", **entry)
    assert env.slots[0].metrics.ledger.to_dict()["entries"] == []
    assert env.slots[1].metrics.ledger.to_dict()["coverage"] == "partial"
    env.slots[1].episode_id = "new"
    with pytest.raises(ValueError, match="unknown or reset"):
        env.record_model_usage("2", **entry)


def test_cumulative_task_keeps_earned_points_separate_from_current_checks():
    from rbench.task.shared.cumulative_score import CumulativeSubtaskScore

    class Task(CumulativeSubtaskScore):
        subtask_weights = {"hold": 30, "native": 70}

    task = Task()
    task.reset_scores()
    task.calculate_score({"hold": True}, TaskStatus.RUNNING)
    points, fields = task.calculate_score({"hold": False}, TaskStatus.RUNNING)
    record = episode(result=TaskResult(TaskStatus.RUNNING, score=points, metrics=fields))
    assert record["task_score"]["points"]["hold"] == 30
    assert record["task_score"]["checks"]["hold"] is True
    assert record["task_score"]["current_checks"]["hold"] is False
    summary = summarize([plan(record)], [record])["tasks"][0]
    assert summary["successes"] == 0
    assert summary["task_scores"]["current_checks"]["hold"]["mean"] == 0
