from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rbench.runtime.environment import RBenchEnvironment
from rbench.task.base import TaskResult, TaskStatus
from rbench.task.registry import tasks


def test_only_reviewed_tasks_run_to_task_terminal():
    assert {
        name for name, task in tasks().items() if getattr(task, "run_to_task_terminal", False)
    } == {
        "C-TR-01",
        "W-U15",
        "TRACK-CLEAR-01",
        "TRACK-PACK-01",
        "CUP-SEARCH-01",
        "CUP-BOUNCE-01",
        "PANCAKE-FLIP-01",
        "L-CARBONATE-01",
    }


def test_steak_config_allows_policy_and_expert_evaluations():
    from omegaconf import OmegaConf

    from rbench.task.registry import task_config_path

    task_config = OmegaConf.load(task_config_path("PANCAKE-FLIP-01"))
    assert not task_config.overrides.runtime.get("finish_expert_after_success", False)


@pytest.mark.parametrize("before", [None, TaskResult(TaskStatus.RUNNING, score=20)])
def test_unrecoverable_expert_retires_once_without_ending_or_rescoring_the_task(before):
    slot = SimpleNamespace(
        task=SimpleNamespace(run_to_task_terminal=True, evaluate=Mock()),
        result=before,
        expert=SimpleNamespace(failure="planner stopped"),
        motion=SimpleNamespace(status="failed"),
        action_source_stopped=False,
        expert_finished=False,
    )
    environment = SimpleNamespace(
        event=Mock(),
        finish_slot=Mock(),
        stop_action_source=Mock(side_effect=lambda s: setattr(s, "action_source_stopped", True)),
    )
    for now in [3.0, 3.005]:
        RBenchEnvironment._check_expert_failure(environment, slot, now)
    environment.event.assert_called_once_with(
        slot, type="expert_failed", reason="planner stopped", sim_time_s=3.0
    )
    environment.stop_action_source.assert_called_once_with(slot)
    environment.finish_slot.assert_not_called()
    slot.task.evaluate.assert_not_called()
    assert slot.expert_finished
    assert slot.result is before


def test_recoverable_expert_motion_can_still_issue_the_next_action():
    motion = Mock(status="failed")
    motion.cancel.side_effect = lambda **_: setattr(motion, "status", "idle")
    expert = Mock(failure="")
    expert.recover_motion_failure.return_value = SimpleNamespace(action="cancel", reason="retry")
    slot = SimpleNamespace(
        expert=expert,
        motion=motion,
        state={},
        world_state={},
        action_source_stopped=False,
    )
    env = SimpleNamespace(stop_action_source=Mock(), finish_slot=Mock(), event=Mock())
    RBenchEnvironment._check_expert_failure(env, slot, now=1.0)
    expert.recover_motion_failure.assert_called_once()
    motion.cancel.assert_called_once_with(reason="retry")
    env.stop_action_source.assert_not_called()
    env.finish_slot.assert_not_called()


@pytest.mark.parametrize(
    ("sample", "status", "reason", "score"),
    [
        (
            TaskResult(TaskStatus.RUNNING, metrics={"placed": 1}, score=15),
            TaskStatus.FAILURE,
            "task_step_budget_exhausted",
            15,
        ),
        (TaskResult(TaskStatus.SUCCESS, "settled"), TaskStatus.SUCCESS, "settled", 100),
        (
            TaskResult(TaskStatus.FAILURE, "direct_pancake_grasp", score=25),
            TaskStatus.FAILURE,
            "direct_pancake_grasp",
            25,
        ),
    ],
)
def test_deadline_preserves_the_final_physics_sample(sample, status, reason, score):
    result = RBenchEnvironment._result_at_task_deadline(sample)
    assert (result.status, result.reason, result.score) == (status, reason, score)
    assert result.metrics == sample.metrics
