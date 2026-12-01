from unittest.mock import Mock

from rbench.task.base import BaseTask, TaskResult, TaskStatus


class VerifyOnlyTask(BaseTask):
    def build_scene(self, builder):
        pass

    def reset(self, context, rng):
        pass

    def verify(self, state, checked):
        assert checked == ({}, "")
        return (TaskStatus.SUCCESS, "done") if state["ready"] else (TaskStatus.RUNNING, "")


def test_base_evaluate_defaults_to_empty_subtasks_and_binary_score():
    task = VerifyOnlyTask()
    assert task.evaluate({"ready": False}) == TaskResult(TaskStatus.RUNNING, score=0)
    assert task.evaluate({"ready": True}) == TaskResult(TaskStatus.SUCCESS, "done", score=100)


def test_base_evaluate_uses_one_check_for_verification_and_scoring(monkeypatch):
    task = VerifyOnlyTask()
    state = {"ready": False}
    checked = ({"part0": True, "part1": False}, "object_lost")
    check = Mock(return_value=checked)
    verify = Mock(return_value=(TaskStatus.FAILURE, "object_lost"))
    metrics = {"score_part0": 55, "score_part1": 0}
    score = Mock(return_value=(55, metrics))
    monkeypatch.setattr(task, "check_subtasks", check)
    monkeypatch.setattr(task, "verify", verify)
    monkeypatch.setattr(task, "calculate_score", score)

    assert task.evaluate(state) == TaskResult(
        TaskStatus.FAILURE, "object_lost", metrics=metrics, score=55
    )
    check.assert_called_once_with(state)
    verify.assert_called_once_with(state, checked)
    assert verify.call_args.args[1] is checked
    score.assert_called_once_with(checked[0], TaskStatus.FAILURE)
    assert score.call_args.args[0] is checked[0]
