"""Interactive planning only consumes robot state and the fixed table model."""

from types import SimpleNamespace

import pytest

from rbench.runtime.interactive_planning import InteractivePathPlanner


def planner(reply=None, joints=(0.0, 0.0)):
    value = object.__new__(InteractivePathPlanner)
    value.world = {"cuboid": {"table": {"dims": [1, 1, 0.05], "pose": [0, 0, 0, 1, 0, 0, 0]}}}
    value.robot = SimpleNamespace(
        robot_id="arm",
        tool_frame="hand",
        joint_names=("a", "b"),
        joint_limits=((-2, 2), (-2, 2)),
        arm_positions=lambda: joints,
        planning_locked_positions=lambda state: {"finger": state["robot"]["finger_gap"] / 2},
    )
    value.locked_hand = None
    value.command_id = 3
    value.worker = SimpleNamespace(poll=lambda: reply, config={"max_start_error_rad": 0.05})
    return value


def test_planning_scene_does_not_copy_hidden_objects_or_task_state():
    state = {
        "sim_time_s": 1,
        "robot": {"finger_gap": 0.04},
        "entities": {"hidden_target": {"position": [1, 2, 3]}},
        "task": {"answer": 5},
    }
    scene = planner().scene(state)
    assert set(scene) == {
        "world",
        "obstacle_entities",
        "permissions",
        "attachment",
        "sim_time_s",
        "locked_joints",
    }
    assert scene["attachment"] is None and scene["permissions"] == []
    assert scene["locked_joints"] == {"finger": 0.02}
    assert "hidden_target" not in str(scene)


def trajectory_reply():
    return {
        "command_id": 3,
        "success": True,
        "trajectory": {
            "robot_id": "arm",
            "joint_names": ["b", "a"],
            "times_s": [0, 1],
            "positions_rad": [[0, 0], [0.3, 0.2]],
        },
    }


def test_joint_order_is_normalized_before_returning_path():
    result = planner(trajectory_reply()).poll()
    assert result["status"] == "Success"
    assert result["joint_names"] == ["a", "b"]
    assert result["position"][-1] == [0.2, 0.3]


def test_motion_during_planning_rejects_stale_start():
    result = planner(trajectory_reply(), joints=(0.3, 0)).poll()
    assert result["status"] == "Fail"
    assert "start" in result["error"]


def test_wrong_worker_reply_is_infrastructure_error_not_plan_failure():
    reply = trajectory_reply()
    reply["command_id"] = 2
    with pytest.raises(RuntimeError, match="command ID"):
        planner(reply).poll()


def test_out_of_limit_path_is_rejected_before_execution():
    reply = trajectory_reply()
    reply["trajectory"]["positions_rad"][-1] = [3.0, 0]
    with pytest.raises(ValueError):
        planner(reply).poll()
