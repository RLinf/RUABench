"""Native SDK observations, including mixed active and finished environments."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from ruabench.env.camera.render import Renderer
from ruabench.env.observation import sdk
from ruabench.env.robot.state import RobotStateReads
from ruabench.runner import parallel
from ruabench.runner.environment import RemoteEnvironmentClient, RUABenchEnvironment


class CpuRows(np.ndarray):
    def cpu(self):
        return self


def make_slot(index, *, dual=False, hand=False):
    robots, states, sensors = {}, {}, {}
    for name in ("left", "right") if dual else ("arm",):
        arm = RobotStateReads()
        arm.env_index = index
        arm.arm_ids, arm.hand_ids = (2, 0), (3, 1)
        arm.articulation = NS(
            data=NS(joint_vel=np.arange(8, dtype=float).reshape(2, 4).view(CpuRows))
        )
        arm.supports_gripper_width = not hand
        arm.profile = NS(has_joint_torque_sensors=False)
        arm.tactile_pads = {}
        sensors[name] = arm.sensor_readings()
        # Advance the live articulation after the snapshot.
        arm.articulation.data.joint_vel.fill(-100)
        arm.arm_positions = Mock(return_value=(9.0, 8.0))
        arm.model = {"fingertip_links": ["thumb"]}
        arm.frame_pose = Mock(return_value=(17, 1, 0))
        arm.description = Mock(
            return_value={"base_pose": {"position_m": [16, 0, 0], "orientation_wxyz": [1, 0, 0, 0]}}
        )
        robots[name] = arm
        states[name] = {
            "joint_pos": [0.75, 0.2, 0.25, 0.6],
            "hand_position": [16, 0, 2 if name == "right" else 1],
            "hand_quaternion": [1, 0, 0, 0],
            "finger_gap": 0.03,
            "hand_joint_pos": [0.6, 0.2],
            "tactile": {"by_link_n": {"private": 1}},
        }
    return NS(
        index=index,
        task=NS(instruction="move"),
        active=True,
        world=NS(robot=next(iter(robots.values())), robots=robots),
        world_state={"robot": next(iter(states.values())), "robots": states, "sensors": sensors},
        state={"robot": {"hand_position": [0, 0, 1]}},
    )


def sdk_env(*, dual=False, hand=False):
    env = object.__new__(RUABenchEnvironment)
    env.slots = [make_slot(i, dual=dual, hand=hand) for i in range(2)]
    env._initialized = True
    env.renderer = None
    env._manual = True
    env.factory = None
    return env


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("hand", [False, True])
def test_no_camera_sdk_keeps_base_frame_and_joint_order(dual, hand):
    env = sdk_env(dual=dual, hand=hand)
    result = env.observe()
    assert result["images"] == {}
    assert result["instruction"] == ["move", "move"]
    spec = env.observation_spec
    assert spec["instruction"] == {"shape": (2,), "dtype": "string"}
    arms = result["proprio"] if dual else {"arm": result["proprio"]}
    assert set(arms) == ({"left", "right"} if dual else {"arm"})
    for name, row in arms.items():
        expected = {"joint_position", "joint_velocity", "tcp_pose"}
        expected |= {"hand_joint_position", "hand_joint_velocity"} if hand else {"gripper_width"}
        assert set(row) == expected
        assert all(array.dtype == np.float32 for array in row.values())
        np.testing.assert_array_equal(row["joint_position"], [[0.25, 0.75], [0.25, 0.75]])
        np.testing.assert_array_equal(row["joint_velocity"], [[2, 0], [6, 4]])
        np.testing.assert_array_equal(
            row["tcp_pose"][1], [0, 0, 2 if name == "right" else 1, 1, 0, 0, 0]
        )
        if hand:
            np.testing.assert_array_equal(row["hand_joint_velocity"], [[3, 1], [7, 5]])
        else:
            np.testing.assert_allclose(row["gripper_width"], [[0.03], [0.03]])
        row_spec = spec["proprio"][name] if dual else spec["proprio"]
        assert row_spec["tcp_pose"] == {"shape": (2, 7), "dtype": "float32"}


def test_missing_world_snapshot_cannot_mix_local_pose_with_world_base():
    env = sdk_env()
    slot = env.slots[1]
    slot.offset = (16, 0, 0)
    slot.state["robot"] = {**slot.world_state["robot"], "hand_position": [0, 0, 1]}
    slot.world_state = {}
    with pytest.raises(RuntimeError, match="world snapshot"):
        env.observe()


def test_only_offline_manual_sdk_reads_fingertips():
    env = sdk_env(hand=True)
    env._offline = True
    env.command_bridge = object()
    assert "fingertip_positions" not in env.observe()["proprio"]
    env.slots[0].world.robot.frame_pose.assert_not_called()
    env.command_bridge = None
    tips = env.observe()["proprio"]["fingertip_positions"]
    np.testing.assert_array_equal(tips, [[[1, 1, 0]], [[1, 1, 0]]])


@pytest.mark.parametrize("depth", [False, True])
def test_frozen_rows_survive_buffer_reuse_and_transport(monkeypatch, depth):
    env = sdk_env()
    renderer = env.renderer = object.__new__(Renderer)
    renderer.view_names = ("external", "wrist")
    renderer.buffers = np.zeros((1, 4, 1, 2, 4), np.uint8)
    renderer.buffers[0, 1].fill(11)
    renderer.buffers[0, 3].fill(33)
    renderer.depth_buffers = np.ones((1, 4, 1, 2), np.float32) if depth else None
    if depth:
        renderer.depth_buffers[0, 3, 0] = [np.inf, 0.75]
    renderer.last = {"buffer": 0}
    stopped = env.slots[1]
    stopped.active = False
    stopped.terminal_proprio = sdk.proprioception(stopped, include_fingertips=False)
    stopped.terminal_images = {v: renderer.snapshot_view(1, v) for v in renderer.view_names}
    stopped.world.robot.description.side_effect = AssertionError("resampled a stopped arm")
    renderer.buffers.fill(88)
    if depth:
        renderer.depth_buffers.fill(1.5)

    local = env.observe()
    packet = env.observe(_transport=True)
    assert np.shares_memory(packet["images"]["wrist"].rgba, renderer.buffers)
    # Exercise the actual protocol-5 serialization with an in-memory backing store.
    messages = []
    block = NS(name="test", close=Mock(), unlink=Mock())

    def memory(name=None, *, create=False, size=0):
        if create:
            block.buf = memoryview(bytearray(size))
        return block

    monkeypatch.setattr(parallel, "SharedMemory", memory)
    replies = parallel.SharedReplies(NS(send=messages.append, recv=messages.pop))
    replies.send(packet)
    renderer.buffers.fill(0)
    remote = replies.recv()
    block.buf[:] = bytes(len(block.buf))
    block.unlink.assert_called_once()
    for v, frozen in [("external", 11), ("wrist", 33)]:
        image = local["images"][v]
        assert set(image) == ({"rgb", "depth", "depth_valid"} if depth else {"rgb"})
        assert (image["rgb"][0] == 88).all() and (image["rgb"][1] == frozen).all()
        for key, values in image.items():
            np.testing.assert_array_equal(remote["images"][v][key], values)
    if depth:
        wrist = remote["images"]["wrist"]
        np.testing.assert_array_equal(wrist["depth"][1, 0, :, 0], [0, 0.75])
        np.testing.assert_array_equal(wrist["depth_valid"][1, 0, :, 0], [False, True])
    remote["proprio"]["tcp_pose"].fill(0)
    assert stopped.terminal_proprio["tcp_pose"][2] == 1


def test_remote_spec_only_delegates_to_owner():
    client = object.__new__(RemoteEnvironmentClient)
    client._rpc = Mock(return_value={"images": {}})
    assert client.observation_spec == {"images": {}}
    client._rpc.assert_called_once_with("observation_spec")
