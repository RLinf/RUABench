"""Verify the scores reported by the native W-U08 judge."""

from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from rbench.evaluation.native import task_score
from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment
from rbench.task.base import TaskResult, TaskStatus
from rbench.task.registry import task_config_path
from rbench.task.tasks.w_u08 import PaperState, Task


@pytest.fixture
def task(monkeypatch):
    # A centered 20 mm print keeps the state test independent of USD assets.
    stamp = dict(
        footprint_xy_m=[(-0.01, -0.01), (0.01, -0.01), (0.01, 0.01), (-0.01, 0.01)],
        face_center_m=(0.0, 0.0, -0.04),
        print_colliders=("print_face",),
    )
    monkeypatch.setattr(Task, "stamp_info", property(lambda self: stamp))
    task = object.__new__(Task)
    task.config = OmegaConf.load(task_config_path("W-U08")).parameters
    task.ink_pattern = (np.array([[0.5, 0.5]]), np.array([1.0]))
    task.outcome = None
    target = dict(xy_m=(0.0, 0.0), yaw_rad=0.0, size_xy_m=task.config.target_size_xy_m)
    task.papers = {
        f"carrier{i}": PaperState(target, {}, prestamped=i >= 2, mark_count=int(i >= 2))
        for i in range(5)
    }
    return task


def evaluate(task, t, paper, *, press=False):
    paths = {key: f"/World/{key}" for key in (*task.papers, "part0")}
    rotation = np.eye(3)
    bodies = {
        name: dict(position=[0.0, -0.22 * i, 0.8], rotation=rotation, velocity=[0, 0, 0])
        for i, name in enumerate(task.papers)
    }
    y = bodies[paper]["position"][1]
    bodies["part0"] = dict(
        position=[0, y, 0.845 if press else 0.895],
        rotation=rotation,
        velocity=[0, 0, 0],
        grasped=True,
        support_contact_n={paper: 0.1} if press else {},
    )
    pairs = [(paths["part0"] + "/print_face", paths[paper] + "/paper_surface")] if press else []
    state = dict(sim_time_s=t, entities=bodies, assembly=dict(paths=paths), contact_pairs=pairs)
    return task.evaluate(state)


@pytest.mark.parametrize("first_index", [0, 1])
def test_score_changes_only_when_a_blank_paper_is_completed(task, first_index):
    first_paper, second_paper = f"carrier{first_index}", f"carrier{1 - first_index}"
    assert evaluate(task, 0.0, first_paper, press=True).score == 0
    assert evaluate(task, 0.25, first_paper, press=True).score == 0
    assert task.papers[first_paper].imprint
    evaluate(task, 0.50, first_paper)
    first = evaluate(task, 0.75, first_paper)
    assert (first.status, first.score) == (TaskStatus.RUNNING, 45)
    assert first.metrics[f"score_blank_paper_{first_index + 1}"] == 45
    assert first.metrics[f"score_blank_paper_{2 - first_index}"] == 0

    for i in range(1, 101):
        assert evaluate(task, 0.75 + i * 0.05, first_paper).score == first.score

    evaluate(task, 6.0, second_paper, press=True)
    evaluate(task, 6.25, second_paper, press=True)
    evaluate(task, 6.50, second_paper)
    final = evaluate(task, 6.75, second_paper)
    assert (final.status, final.score) == (TaskStatus.SUCCESS, 100)
    exported = task_score(final, task.subtask_weights)
    assert exported["points"] == {
        "blank_paper_1": 45,
        "blank_paper_2": 45,
        "completion": 10,
    }
    assert exported["points"] == exported["weights"]
    assert all(exported["checks"].values()) and exported["completion_adjustment"] == 0
    assert final.metrics["score_completion"] == 10


def test_failure_after_one_paper_keeps_earned_score(task):
    evaluate(task, 0.0, "carrier0", press=True)
    evaluate(task, 0.25, "carrier0", press=True)
    evaluate(task, 0.50, "carrier0")
    assert evaluate(task, 0.75, "carrier0").score == 45
    evaluate(task, 1.0, "carrier0", press=True)
    evaluate(task, 1.25, "carrier0", press=True)
    task.papers["carrier0"].ink_sent = True
    result = evaluate(task, 1.5, "carrier0")
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "duplicate_stamp"
    assert result.score == 45
    assert result.metrics["score_blank_paper_1"] == 45
    assert result.metrics["score_completion"] == 0
    assert result.metrics["paper_index"] == 0
    assert task_score(result, task.subtask_weights)["points"] == {
        "blank_paper_1": 45,
        "blank_paper_2": 0,
        "completion": 0,
    }


def test_blank_subtasks_follow_paper_identity_across_a_different_stream(task):
    # The blank papers now occupy carrier1 and carrier3; stamp the second one first.
    for i, paper in enumerate(task.papers.values()):
        paper.prestamped = i not in {1, 3}
        paper.mark_count = int(paper.prestamped)
    for now, press in [(0, True), (0.25, True), (0.5, False), (0.75, False)]:
        result = evaluate(task, now, "carrier3", press=press)
    assert result.metrics["blank_1_paper_index"] == 1
    assert result.metrics["blank_2_paper_index"] == 3
    exported = task_score(result, task.subtask_weights)
    assert exported["checks"] == {
        "blank_paper_1": False,
        "blank_paper_2": True,
        "completion": False,
    }
    assert exported["points"] == {
        "blank_paper_1": 0,
        "blank_paper_2": 45,
        "completion": 0,
    }
    assert exported["total"] == 45 and exported["completion_adjustment"] == 0


def test_info_exposes_current_task_score_per_environment():
    env = object.__new__(RBenchEnvironment)
    env.config = OmegaConf.create({"environment": {"simulation": {"physics_hz": 200}}})
    env.renderer = None
    env.steps = 0
    results = [None, TaskResult(TaskStatus.RUNNING, score=45), TaskResult(TaskStatus.SUCCESS)]
    env.slots = [
        EnvironmentSlot(i, 0, None, None, None, Path("."), None, result=result)
        for i, result in enumerate(results)
    ]
    info = env._info()
    assert info["score"].tolist() == [0, 45, 100]
    assert info["success"].tolist() == [False, False, True]


@pytest.mark.parametrize("score", [-1, 0.55, 55.0, True, 101])
def test_task_result_rejects_invalid_score_values(score):
    with pytest.raises(ValueError, match="integer in"):
        TaskResult(TaskStatus.RUNNING, score=score)


@pytest.mark.parametrize("status", [TaskStatus.RUNNING, TaskStatus.FAILURE])
def test_only_success_can_earn_100(status):
    assert TaskResult(status).score == 0
    assert TaskResult(status, score=99).score == 99
    with pytest.raises(ValueError, match="only successful"):
        TaskResult(status, score=100)
    assert TaskResult(TaskStatus.SUCCESS).score == 100
