"""Task 44's native score, report and SDK contracts, using CPU states."""

from copy import deepcopy
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from omegaconf import OmegaConf

from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment
from rbench.task.base import BaseTask, TaskStatus
from rbench.task.registry import create_task, tasks
from rbench.task.tasks.pickle_iron_oxygen import Task
from scripts.reports.task_subtasks import assess, native_score_breakdown
from tests.unit.test_pickle_iron_oxygen import burn, prepare, retrieval_state, state
from tests.unit.test_pickle_iron_oxygen import scene_config as scene_config
from tests.unit.test_pickle_iron_oxygen import scorer as scorer


def test_registered_task_exposes_the_common_score_contract():
    assert tasks()[Task.task_id] is Task
    assert Task.evaluate is BaseTask.evaluate
    assert sum(Task.subtask_weights.values()) == 100
    assert Task.subtask_weights == {**Task.subtask_scores, "native": 10}


@pytest.mark.parametrize("completed", [(), ("retrieve_holder", "open_jar"), Task.subtask_names])
@pytest.mark.parametrize("outcome", [TaskStatus.RUNNING, TaskStatus.FAILURE, TaskStatus.SUCCESS])
def test_report_reads_native_breakdown_without_rechecking(scorer, completed, outcome, monkeypatch):
    scorer._subtask_completed_at = dict.fromkeys(completed, 1.0)
    observation = state()
    if outcome == TaskStatus.SUCCESS:
        prepare(scorer)
        burn(scorer)
    elif outcome == TaskStatus.FAILURE:
        observation["sim_time_s"] = scorer.config.timeout_s
    before = deepcopy(scorer.latest)
    result = scorer.evaluate(observation)
    assert result.status == outcome
    expected = (
        100 if outcome == TaskStatus.SUCCESS else sum(Task.subtask_scores[key] for key in completed)
    )
    assert type(result.score) is int and result.score == expected
    monkeypatch.setattr(scorer, "evaluate", Mock(side_effect=AssertionError("evaluated twice")))
    monkeypatch.setattr(scorer, "check_subtasks", Mock(side_effect=AssertionError("checked twice")))
    monkeypatch.setattr(scorer.model, "step", Mock(side_effect=AssertionError("process advanced")))
    rows = native_score_breakdown(result, scorer.subtask_weights)
    report = assess(Task.task_id, scorer, observation, result)
    assert [group["id"] for group in report["groups"]] == list(scorer.subtask_weights)
    assert report["native_score"] == report["subtotal_score"] + report["completion_adjustment"]
    assert report["native_score"] == result.score
    assert scorer.latest == before
    for group in report["groups"]:
        key = group["id"]
        assert rows[key] == {field: group[field] for field in ("weight", "passed", "score")}
        assert group["score"] == result.metrics[f"score_{key}"]
        assert group["checks"]["当前条件"] == result.metrics[f"current_subtask_{key}"]
        assert type(group["score"]) is int
    assert rows["native"]["passed"] is (outcome == TaskStatus.SUCCESS)
    # Historical progress can remain earned after its instantaneous condition changes.
    if completed:
        assert rows[completed[0]]["passed"]
        assert not result.metrics[f"current_subtask_{completed[0]}"]


def test_evaluation_checks_once_and_never_advances_chemistry(scorer, monkeypatch):
    observation = state()
    scorer._subtask_completed_at = {"retrieve_holder": 1.0}
    before = deepcopy(scorer.latest)
    check = Mock(wraps=scorer.check_subtasks)
    verify = Mock(wraps=scorer.verify)
    score = Mock(wraps=scorer.calculate_score)
    monkeypatch.setattr(scorer, "check_subtasks", check)
    monkeypatch.setattr(scorer, "verify", verify)
    monkeypatch.setattr(scorer, "calculate_score", score)
    monkeypatch.setattr(scorer.model, "step", Mock(side_effect=AssertionError("process advanced")))
    for _ in range(3):
        assert scorer.evaluate(observation).score == 10
    assert check.call_count == verify.call_count == score.call_count == 3
    for checked, verified, scored in zip(
        check.call_args_list, verify.call_args_list, score.call_args_list
    ):
        assert checked.args[0] is observation
        assert verified.args[0] is observation
        assert scored.args[0] is verified.args[1][0]
        assert scored.args[1] == TaskStatus.RUNNING
    assert scorer.latest == before


def test_sdk_exports_integer_scores_and_one_time_sparse_success_reward(scorer):
    scorer._subtask_completed_at = {"retrieve_holder": 1.0, "open_jar": 2.0}
    partial = scorer.evaluate(state())
    failed = scorer.evaluate(state(now=scorer.config.timeout_s))
    prepare(scorer)
    burn(scorer)
    success = scorer.evaluate(state())
    env = object.__new__(RBenchEnvironment)
    env.config = OmegaConf.create({"environment": {"simulation": {"physics_hz": 200}}})
    env.renderer, env.steps = None, 0
    env.slots = [
        EnvironmentSlot(i, 0, None, None, None, Path("."), None, result=result)
        for i, result in enumerate([partial, failed, success])
    ]
    info = env._info()
    assert info["score"].dtype == np.int64
    assert info["score"].tolist() == [20, 20, 100]
    assert info["success"].tolist() == [False, False, True]
    for metrics, result in zip(info["metrics"], [partial, failed, success]):
        assert metrics == result.metrics and metrics is not result.metrics
    assert env._reward(info["success"]).tolist() == [0.0, 0.0, 1.0]
    assert env._reward(info["success"]).tolist() == [0.0, 0.0, 0.0]


def test_expert_abort_preserves_task44_partial_score(scorer, monkeypatch):
    scorer._subtask_completed_at = {"retrieve_holder": 1.0, "open_jar": 2.0}
    partial = scorer.evaluate(state())
    monkeypatch.setattr(scorer, "evaluate", Mock(side_effect=AssertionError("rescored on abort")))
    slot = SimpleNamespace(
        task=scorer,
        result=partial,
        expert=SimpleNamespace(failure="planner stopped"),
        motion=SimpleNamespace(status="idle"),
        state={},
    )
    env = SimpleNamespace(event=Mock(), finish_slot=Mock())
    RBenchEnvironment._check_expert_failure(env, slot, now=3.0)
    assert (slot.result.status, slot.result.reason, slot.result.score) == (
        TaskStatus.FAILURE,
        "planner stopped",
        20,
    )
    assert slot.result.metrics == partial.metrics
    native_score_breakdown(slot.result, scorer.subtask_weights)
    env.finish_slot.assert_called_once_with(slot, "expert_failed")


def test_registered_task_reset_clears_score_and_retrieval_history(scene_config):
    config, _ = scene_config
    task = create_task(Task.task_id, config)
    observation = retrieval_state(task)
    task._subtask_completed_at = dict.fromkeys(task.subtask_names, 1.0)
    task._retrieval = dict.fromkeys(task._retrieval, True)
    prepare(task)
    burn(task)
    assert task.evaluate(observation).score == 100
    task.reset(Mock(), Random(0))
    result = task.evaluate(retrieval_state(task))
    assert result.status == TaskStatus.RUNNING and result.score == 0
    assert task._subtask_completed_at == {}
    assert not task._retrieval["source_accessible"] and not task._retrieval["extracted"]
    rows = native_score_breakdown(result, task.subtask_weights)
    assert all(not row["passed"] and row["score"] == 0 for row in rows.values())
