from math import cos, pi, sin

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.cup_search import CupSearchTask, Task


def body(x, y, z, support=None):
    return {
        "position": [x, y, z],
        "velocity": [0, 0, 0],
        "half_size": [0.02] * 3,
        "support_contact_n": {support: 0.5} if support else {},
        "contact_force_n": {},
        "grasped": False,
    }


@pytest.fixture
def episode():
    task = Task.__new__(Task)
    task.config = OmegaConf.create({"fail_ball_escape": True, "required_dwell_s": 0.5})
    task.bowl_interior = (0.05, 0.05)
    task.hidden_cup = "cup0"
    task.since = None
    task.reset_state()
    table = {**body(0, 0, 0.87), "angle_rad": 0, "half_size": [0.18, 0.18]}
    state = {
        "sim_time_s": 0.0,
        "entities": {
            "turntable": table,
            "cup0": body(0.08, 0, 0.90, "turntable"),
            "cup1": body(-0.08, 0, 0.90, "turntable"),
            "ball": body(0.08, 0, 0.87),
            "bowl": body(0.30, 0, 0.87),
            "pad0": body(0.30, -0.1, 0.87),
            "pad1": body(0.30, 0.1, 0.87),
        },
    }
    return task, state


def lift_and_park(task, state, name):
    cup = state["entities"][name]
    cup["contact_force_n"] = {"left_finger_n": 0.3, "right_finger_n": 0.3}
    cup["grasped"] = True
    task.evaluate(state)
    cup["position"][2] += 0.12
    cup["support_contact_n"] = {}
    result = task.evaluate(state)
    cup["contact_force_n"] = {}
    cup["grasped"] = False
    cup["position"] = list(state["entities"]["pad" + name[-1]]["position"])
    cup["support_contact_n"] = {"pad" + name[-1]: 0.5}
    return result, task.evaluate(state)


def test_cups_need_real_operation_and_exposure_of_the_hidden_ball(episode):
    task, state = episode
    assert task.evaluate(state).score == 0
    lifted, parked = lift_and_park(task, state, "cup1")
    assert lifted.score == 0
    assert parked.score == parked.metrics["score_cups_safe"] == 10
    assert parked.metrics["score_revealed"] == 0
    lifted, parked = lift_and_park(task, state, "cup0")
    assert lifted.score == lifted.metrics["score_revealed"] == 20
    assert parked.score == 30
    state["entities"]["cup1"]["support_contact_n"].clear()
    assert task.evaluate(state).score == 20
    task.reset_state()
    assert task.evaluate(state).score == 0


def test_turntable_rotation_or_unassisted_ball_motion_cannot_earn_operation(episode):
    task, state = episode
    e = state["entities"]
    e["cup0"]["contact_force_n"] = {"left_finger_n": 0.2}
    task.evaluate(state)
    # A grazing finger and passive rigid rotation leave local coordinates unchanged.
    for theta in (pi / 3, pi / 2):
        e["turntable"]["angle_rad"] = theta
        for name, radius in (("cup0", 0.08), ("cup1", -0.08), ("ball", 0.08)):
            e[name]["position"][:2] = [radius * cos(theta), radius * sin(theta)]
        assert task.evaluate(state).score == 0
    e["ball"]["position"][:2] = [-0.14, 0.03]
    e["cup0"]["position"][2] += 0.11
    result = task.evaluate(state)
    assert result.metrics["score_revealed"] == 0


def test_capture_and_delivery_need_correct_contact_and_bowl_support(episode):
    task, state = episode
    ball = state["entities"]["ball"]
    ball["grasped"] = True
    ball["contact_force_n"] = {"left_finger_n": 0.11, "right_finger_n": 0.1}
    assert task.evaluate(state).score == 0
    ball["contact_force_n"]["right_finger_n"] = 0.11
    assert task.evaluate(state).score == 30
    ball["position"] = [0.30, 0, 0.88]
    ball["grasped"] = False
    ball["contact_force_n"] = {}
    assert task.evaluate(state).score == 30
    ball["support_contact_n"] = {"bowl": 0.6}
    assert task.evaluate(state).score == 60
    ball["position"][0] += 0.034
    assert task.evaluate(state).score == 30
    # The native terminal success overrides the subtotal, including when the
    # ball became visible passively and both cups remained safely on the table.
    ball["position"][0] = 0.30
    task.revealed = True
    assert task.evaluate(state).score == 60
    state["sim_time_s"] = 0.5
    final = task.evaluate(state)
    assert final.score == 100 and final.status == TaskStatus.SUCCESS
    assert final.metrics["subtask_success"] and final.metrics["score_success"] == 10
    assert not final.metrics["subtask_revealed"] and final.metrics["score_revealed"] == 0
    assert not final.metrics["subtask_cups_safe"] and final.metrics["score_cups_safe"] == 0
    assert final.metrics["score_completion_adjustment"] == 30
    for key, weight in task.subtask_weights.items():
        assert final.metrics[f"score_{key}"] == weight * final.metrics[f"subtask_{key}"]
    assert sum(v for k, v in final.metrics.items() if k.startswith("score_")) == 100


def test_escaped_ball_cannot_be_caught_retroactively_and_composite_keeps_zero(episode):
    task, state = episode
    lift_and_park(task, state, "cup0")
    ball = state["entities"]["ball"]
    ball["position"][0] = 0.22
    ball["grasped"] = True
    ball["contact_force_n"] = {"left_finger_n": 1, "right_finger_n": 1}
    result = task.evaluate(state)
    assert (result.status, result.reason, result.score) == (
        TaskStatus.FAILURE,
        "ball_escaped_turntable",
        30,
    )
    assert not result.metrics["score_captured"]
    ball["position"][0] = 0.08
    assert task.evaluate(state).metrics["score_captured"] == 0
    native = CupSearchTask.evaluate(task, state)
    assert native.status == TaskStatus.FAILURE and native.score == 0
