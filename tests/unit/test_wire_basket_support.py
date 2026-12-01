"""Scoring stress cases on supplied observations, not native physics rollouts."""

from math import cos, sin

import numpy as np
import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_ball_reflect import observe as observe_atomic
from tests.unit.test_ball_reflect import open_collection_scene
from tests.unit.test_cup_bounce_stages import body, load, observe
from tests.unit.test_cup_bounce_wire_geometry import prepared

BALL = "/World/envs/env_2/Objects/ball/ContactSphere"
WIRE = "/World/envs/env_2/Objects/collector/Visual/BasketWire_029/BasketWire_029"
RAIL = "/World/envs/env_2/Objects/collector/Visual/BasketRail/BasketRail"
FLOOR = "/World/envs/env_2/Objects/collector/Visual/Floor/Cube_001"
LIP = "/World/envs/env_2/Objects/collector/Visual/EntryLip/Cube_002"


def set_supported_ball(state, local=(0.081875, 0.01715, 0.032), yaw=0):
    rotation = np.array([[cos(yaw), -sin(yaw), 0], [sin(yaw), cos(yaw), 0], [0, 0, 1]])
    origin = np.array([0.3, -0.2, 0.8])
    state["entities"]["collector"] = dict(
        body(origin.tolist()), rotation=rotation.tolist(), floor_z=0.804
    )
    state["entities"]["ball"] = dict(
        body((origin + rotation @ local).tolist(), "collector"), half_size=[0.018] * 3
    )
    state["contact_pairs"] = [(WIRE, BALL)]


@pytest.mark.parametrize("task_id", ["BALL", "CUP"])
@pytest.mark.parametrize("yaw", [0, 0.7, 1.57])
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "rail_support",
        "side_force_only",
        "downward_force",
        "missing_force",
        "nonfinite_force",
        "no_contact",
        "other_objects_contact",
        "entrance_lip_only",
        "outside_entrance",
        "outside_back",
        "outside_side",
        "rim_top",
        "below_floor",
        "moving",
    ],
)
def test_retention_accepts_wall_support_but_rejects_shortcuts(task_id, yaw, fault):
    task, state = prepared() if task_id == "CUP" else open_collection_scene()
    local = {
        "outside_entrance": (-0.103, 0, 0.032),
        "outside_back": (0.115, 0, 0.032),
        "outside_side": (0, 0.12, 0.032),
        "rim_top": (0.081875, 0.01715, 0.065),
        "below_floor": (0, 0, 0.001),
    }.get(fault, (0.081875, 0.01715, 0.032))
    set_supported_ball(state, local, yaw)
    ball = state["entities"]["ball"]
    if fault == "rail_support":
        state["contact_pairs"] = [(BALL, RAIL)]
    elif fault in {"side_force_only", "downward_force", "nonfinite_force"}:
        ball["support_contact_force_w"]["collector"] = {
            "side_force_only": [1, 0, 0],
            "downward_force": [0, 0, -1],
            "nonfinite_force": [0, 0, float("nan")],
        }[fault]
    elif fault == "missing_force":
        ball["support_contact_force_w"] = {}
    elif fault == "no_contact":
        state.pop("contact_pairs")
    elif fault == "other_objects_contact":
        state["contact_pairs"] = [("/World/envs/env_2/Objects/reflector/Collision", FLOOR)]
    elif fault == "entrance_lip_only":
        state["contact_pairs"] = [(BALL, LIP)]
    elif fault == "moving":
        ball["velocity"] = [0.026, 0, 0]
    assert bool(task.ball_collected(state)) is (fault in {None, "rail_support"})


@pytest.mark.parametrize("task_id", ["BALL", "CUP"])
def test_wall_support_requires_continuous_dwell_and_current_cup_parking(task_id):
    task, state = prepared() if task_id == "CUP" else open_collection_scene()
    if task_id == "CUP":
        load(task, state)
        assert observe(task, state, 1).status == TaskStatus.RUNNING
        assert task.release_verified
    set_supported_ball(state)

    def status(now):
        return (
            observe(task, state, now).status
            if task_id == "CUP"
            else observe_atomic(task, state, now)
        )

    assert status(1.2) == TaskStatus.RUNNING
    assert status(1.79) == TaskStatus.RUNNING
    # Missing current support breaks the dwell despite historical collection credit.
    state["contact_pairs"] = []
    assert status(1.8) == TaskStatus.RUNNING
    state["contact_pairs"] = [(BALL, WIRE)]
    assert status(1.9) == TaskStatus.RUNNING
    assert status(2.49) == TaskStatus.RUNNING
    if task_id == "CUP":
        state["entities"]["cup0"]["support_contact_n"] = {}
        assert status(2.51) == TaskStatus.RUNNING
        state["entities"]["cup0"]["support_contact_n"] = {"pad0": 1}
        assert status(2.6) == TaskStatus.RUNNING
        assert status(3.19) == TaskStatus.RUNNING
        assert status(3.21) == TaskStatus.SUCCESS
    else:
        assert status(2.51) == TaskStatus.SUCCESS
    assert task.evaluate(state).score == 100


@pytest.mark.parametrize("task_id", ["BALL", "CUP"])
def test_robot_handling_still_overrides_wall_supported_collection(task_id):
    task, state = prepared() if task_id == "CUP" else open_collection_scene()
    if task_id == "CUP":
        load(task, state)
        observe(task, state, 1)
    set_supported_ball(state)
    state["entities"]["ball"].update(grasped=True, contact_force_n={"robot_n": 1})
    if task_id == "CUP":
        assert observe(task, state, 1.2).status == TaskStatus.FAILURE
    else:
        assert observe_atomic(task, state, 1.2) == TaskStatus.FAILURE
