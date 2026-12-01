from math import pi
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.lid_prop import ScoredLidPropTask

UP = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


@pytest.fixture
def episode():
    task = ScoredLidPropTask.__new__(ScoredLidPropTask)
    task.config = OmegaConf.create({"required_dwell_s": 0.5, "score_open_angle_rad": pi / 6})
    task.origins = {"tool": (0, 0, 1.04)}
    task.specs = {
        "tool": SimpleNamespace(parameters={"half_size": (0.04, 0.01, 0.01)}),
        "delivery": SimpleNamespace(parameters={"delivery_interior_half_size_m": (0.1, 0.1)}),
    }
    task.definitions = ()
    task.reset(None, None)
    entities = {
        "lid": {"angle_rad": 0},
        "tool": {"position": (0, 0, 1.04), "rotation": UP, "velocity": (0, 0, 0)},
        "delivery": {"position": (-0.3, 0, 1), "rotation": UP},
    }
    for name in ("long_prop", "short_prop"):
        entities[name] = {
            "position": (0, 0, 1),
            "support_contact_n": {"lid": 0, "box": 0},
        }
    return task, {"sim_time_s": 0, "entities": entities}


def observe(task, state):
    task.update(state, 0.005)
    return task.evaluate(state)


def test_opening_threshold_and_cumulative_credit(episode):
    task, state = episode
    lid = state["entities"]["lid"]
    lid["angle_rad"] = pi / 6 - 1e-5
    assert observe(task, state).score == 0
    lid["angle_rad"] = pi / 6
    assert observe(task, state).score == 10
    lid["angle_rad"] = 0
    assert observe(task, state).score == 10
    task.reset(None, None)
    assert observe(task, state).score == 0


def test_supported_four_centimetre_checkpoint_and_delivery(episode):
    task, state = episode
    state["entities"]["lid"]["angle_rad"] = pi / 6
    state["entities"]["long_prop"]["support_contact_n"] = {"lid": 0.04, "box": 0.2}
    assert observe(task, state).score == 30
    tool = state["entities"]["tool"]
    tool["position"] = (0.04, 0, 1.04)
    assert observe(task, state).score == 30
    tool["position"] = (0.040001, 0, 1.04)
    assert observe(task, state).score == 55
    state["entities"]["long_prop"]["support_contact_n"] = {}
    tool.update(position=(-0.3, 0, 1.04), support_contact_n={"delivery": 0.05})
    assert observe(task, state).score == 90
    tool["velocity"] = (0.04, 0, 0)
    state["sim_time_s"] = 0.4
    assert observe(task, state).score == 90
    assert task.since is None
    tool["velocity"] = (0, 0, 0)
    observe(task, state)
    state["sim_time_s"] = 0.899
    assert observe(task, state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 0.901
    result = observe(task, state)
    assert result.status == TaskStatus.SUCCESS
    assert result.score == 100


def test_unsafe_removal_does_not_earn_safe_removal_points(episode):
    task, state = episode
    state["entities"]["lid"]["angle_rad"] = pi / 6
    observe(task, state)
    state["entities"]["tool"]["position"] = (0.05, 0, 1.04)
    result = observe(task, state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "tool_removed_without_lid_support"
    assert result.score == 10
    assert result.metrics["score_r3"] == 0


@pytest.mark.parametrize("angle", [0, -0.1, float("nan"), float("inf")])
def test_opening_score_threshold_must_be_positive_and_finite(episode, angle):
    task, _ = episode
    task.config.score_open_angle_rad = angle
    with pytest.raises(ValueError, match="score_open_angle_rad"):
        task.validate_config()
