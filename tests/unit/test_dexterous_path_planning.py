"""A path planned for one hand shape must not be returned for another shape."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from rbench.motion.types import JointTrajectory
from rbench.runtime.interactive_planning import InteractivePathPlanner


def planner_with_hand(values, *, dexterous=True):
    robot = SimpleNamespace(
        robot_id="robot",
        tool_frame="palm",
        supports_gripper_width=not dexterous,
        hand_joint_names=("index", "thumb"),
        hand_joint_limits=((0, 1), (0, 1)),
        joint_names=("arm",),
        joint_limits=((-1, 1),),
        hand_positions=lambda: values,
        arm_positions=lambda: (0.0,),
        planning_locked_positions=lambda state: {"index": 0.0, "thumb": 0.2},
    )
    trajectory = JointTrajectory("robot", ("arm",), (0.0, 0.5), ((0.0,), (0.1,)))
    worker = SimpleNamespace(
        submit=lambda *args: None,
        config={"max_start_error_rad": 0.05},
        poll=lambda: {
            "command_id": "request",
            "success": True,
            "trajectory": asdict(trajectory),
        },
    )
    planner = InteractivePathPlanner.__new__(InteractivePathPlanner)
    planner.robot, planner.worker, planner.world = robot, worker, {}
    planner.submit("request", {"xyz": (0, 0, 1), "quaternion": (1, 0, 0, 0)}, {"sim_time_s": 0})
    return planner


def test_changed_hand_returns_failure_without_trajectory_or_robot_command():
    planner = planner_with_hand((0.0, 0.25))
    reply = planner.poll()
    assert reply["status"] == "Fail"
    assert "hand configuration changed" in reply["error"]
    assert "trajectory" not in reply


def test_numerical_limit_drift_does_not_reject_unchanged_hand():
    planner = planner_with_hand((-0.000001, 0.2))
    reply = planner.poll()
    assert reply["status"] == "Success"
    assert reply["position"] == [[0.0], [0.1]]


@pytest.mark.parametrize("values", [(-0.001, 0.2), (0.0, 1.001), (float("nan"), 0.2)])
def test_invalid_measured_hand_returns_failure_without_raising_or_path(values):
    planner = planner_with_hand(values)
    reply = planner.poll()
    assert reply["status"] == "Fail"
    assert "measured hand configuration" in reply["error"]
    assert "trajectory" not in reply and "position" not in reply


def test_original_parallel_gripper_keeps_existing_path_acceptance():
    planner = planner_with_hand((0.1, 0.3), dexterous=False)
    assert planner.poll()["status"] == "Success"
