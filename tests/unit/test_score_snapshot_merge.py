"""Shared post-physics snapshot ordering after integrating parallel scoring PRs."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from rbench.runtime.environment import RBenchEnvironment
from rbench.task.base import TaskResult, TaskStatus
from tests.unit.test_fill_scoring_stress import make_task, state
from tests.unit.test_fill_state_chains import advance, under_stream


def runtime(task, observation, expert):
    env = object.__new__(RBenchEnvironment)
    env.expert_enabled = expert
    slot = NS(
        task=task,
        start_step=0,
        offset=(0.0, 0.0, 0.0),
        world=NS(namespace="", get_state=lambda **_: deepcopy(observation)),
    )
    return env, slot


@pytest.mark.parametrize("expert", [False, True])
@pytest.mark.parametrize("early", [False, True])
def test_shared_snapshot_evaluates_once_in_the_task_declared_order(expert, early):
    events = []

    class Task:
        evaluate_before_state_fields = early
        scored = False

        def evaluate(self, sample):
            events.append("evaluate")
            assert sample["sim_time_s"] == 1.0
            if not early:
                assert sample["native_progress"] == {"scored": False}
            self.scored = True
            return TaskResult(TaskStatus.RUNNING, score=40)

        def state_fields(self):
            events.append("state_fields")
            return {"native_progress": {"scored": self.scored}}

    env, slot = runtime(Task(), dict(sim_time_s=1.0, robot={}, entities={}), expert)
    result = env.snapshot_slot(slot, include_contact_history=False, evaluate=True)
    assert (result.status, result.score) == (TaskStatus.RUNNING, 40)
    assert events == (["evaluate", "state_fields"] if early else ["state_fields", "evaluate"])
    assert slot.state["native_progress"]["scored"] is early
    if expert:
        assert slot.world_state["native_progress"] == slot.state["native_progress"]
        assert slot.world_state["native_progress"] is not slot.state["native_progress"]


@pytest.mark.parametrize("expert", [False, True])
def test_f_dev_scores_fresh_physics_once_without_advancing_liquid_in_snapshot(expert, monkeypatch):
    task = make_task()
    advance(task, under_stream(task, 0), 20.0)
    advance(task, under_stream(task, 1), 0.5)
    observation = state()
    observation["robot"] = {}
    observation["rays"]["supply"]["origin"] = list(task.config.flow_origin_m)
    observation["sim_time_s"] = task.model.time
    env, slot = runtime(task, observation, expert)
    original = task.evaluate
    calls = []

    def counted(sample):
        calls.append(sample["sim_time_s"])
        return original(sample)

    monkeypatch.setattr(task, "evaluate", counted)
    before = deepcopy(task.model.observe())
    first = env.snapshot_slot(slot, include_contact_history=False, evaluate=True)
    assert first.status == TaskStatus.RUNNING and first.score == 80
    assert calls == [observation["sim_time_s"]]
    assert task.model.observe() == before
    # An observation-only read must neither rescore nor advance the dwell timer.
    assert env.snapshot_slot(slot, evaluate=False) is None
    assert len(calls) == 1
    observation["sim_time_s"] += task.config.required_dwell_s + 0.01
    result = env.snapshot_slot(slot, include_contact_history=False, evaluate=True)
    assert result.status == TaskStatus.SUCCESS and result.score == 100
    assert len(calls) == 2 and task.model.observe() == before
