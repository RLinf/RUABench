"""Agent bridge regressions without Isaac Sim."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ruabench.core.task_contract import TaskContract
from ruabench.runner.environment import EnvironmentSlot, RUABenchEnvironment
from ruabench.runner.interactive import InteractiveBridge, Request


@pytest.fixture
def run(tmp_path):
    task = TaskContract()
    task.instruction = "Lift"
    robot = SimpleNamespace(
        robot_id="panda",
        joint_names=("j1",),
        joint_limits=((-1, 1),),
        arm_positions=Mock(return_value=(0.2,)),
    )
    slot = EnvironmentSlot(0, 0, task, SimpleNamespace(robot=robot), None, tmp_path, None)
    slot.state = {"sim_time_s": 0, "robot": {"hand_position": [0.5, 0, 0.3]}}
    slot.world_state = {"sim_time_s": 0, "robot": {"hand_position": [-31.5, 0, 0.3]}}
    slot.actions = Mock(error=None)
    env = object.__new__(RUABenchEnvironment)
    env.slots = [slot]
    env.config = Mock()
    env.config.environment.simulation.physics_hz = 200
    env.config.run.control_hz = 20
    env.event = Mock()
    env.renderer = Mock(last={"sim_time_s": 0, "frame_id": 0}, wrist_frame=None, depth_buffers=None)
    env.frame_time = 0
    return env


@pytest.mark.parametrize("planning", [True, False])
def test_robot_feedback_uses_planner_frame_only_when_planning(run, planning):
    bridge = InteractiveBridge(plan_paths=planning)
    slot = run.slots[0]
    expected = slot.world_state if planning else slot.state
    assert bridge.observation(run)["robots"]["panda"]["state"] == expected["robot"]
    assert bridge.motion_state(run)["robot_state"] == expected["robot"]


def test_gripper_holds_arm_within_joint_limits(run):
    bridge = InteractiveBridge(plan_paths=True)
    slot = run.slots[0]
    payload = {"episode_id": slot.episode_id, "width_m": 0.08, "duration_s": 0.05}
    slot.world.robot.arm_positions.return_value = (1.000001,)
    bridge.requests.put(Request("gripper", payload))
    bridge.service(run)
    chunk = slot.actions.accept_chunk.call_args.args[0]
    assert chunk["actions"][0]["values"] == [1.0]


def test_offline_extra_frame_projects_visuals_before_submit(run):
    run._offline = True
    run.steps = 4
    run.sync_render_frame = Mock()
    run.render_poses = Mock()
    run.render_frame_processors = Mock(return_value=[])
    run._mark_visuals_synced = Mock()
    visuals = []
    run.render_visuals = visuals.copy
    run.slots[0].task.visual_commands_at_capture = lambda state: ["updated"]
    run.slots[0].world.apply_devices = visuals.extend
    InteractiveBridge(plan_paths=True).observation(run)
    assert run.renderer.submit.call_args.kwargs["visuals"] == ["updated"]
