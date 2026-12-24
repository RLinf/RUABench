"""Verify AT-Score on a short, deterministic episode."""

import pytest

from ruabench.core.task_contract import TaskResult, TaskStatus
from ruabench.runner.evaluation.metrics.anytime import ProgressTrace, calculate, wall_horizon


@pytest.fixture
def events():
    trace = ProgressTrace()
    partial = TaskResult(TaskStatus.RUNNING, score=50)
    trace.observe(partial, wall_s=2, sim_s=1, weights={})
    trace.observe(partial, wall_s=4, sim_s=2, weights={})
    trace.observe(TaskResult(TaskStatus.SUCCESS), wall_s=6, sim_s=3, weights={})
    return trace.events


def test_time_weighted_progress(events):
    horizon = wall_horizon({"max_sim_time_s": 5}, scale=0.5)
    assert horizon == 10
    assert [event["wall_s"] for event in events] == [2, 6]
    result = calculate(events, {}, horizon, verdict=True)
    # Zero until 2s, 50 points for 4s, then 100 for the last 4s.
    assert result["area_wall_s"] == 600
    assert result["at_score"] == 60


def test_unmeasured_episode_has_no_score(events):
    assert calculate(events, {}, horizon=10, verdict=None)["at_score"] is None


@pytest.mark.parametrize("clock", ["wall_s", "sim_s"])
def test_rejects_time_reversal(events, clock):
    events[-1][clock] = 0
    with pytest.raises(ValueError, match="invalid AT-Score native observation"):
        calculate(events, {}, horizon=10, verdict=True)
