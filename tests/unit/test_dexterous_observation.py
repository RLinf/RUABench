"""Runtime proprioception keeps native hand coordinates and Panda's existing schema."""

from types import SimpleNamespace

import numpy as np
import pytest

from rbench.env.world import IsaacWorld
from rbench.runtime.environment import RBenchEnvironment


class CpuArray(np.ndarray):
    """Only the tensor indexing / CPU boundary used by the observation reader."""

    def cpu(self):
        return self


def slot(*, panda=False, env_index=0, world_state=True):
    # Non-contiguous IDs catch accidental use of a contiguous hand slice.
    arm_ids = (0, 2, 4, 6, 8, 10, 12)
    hand_ids = (13, 1, 5, 9)
    velocities = np.arange(28, dtype=float).reshape(2, 14).view(CpuArray)
    state = {
        "hand_position": (3.25, 4.5, 5.75),
        "hand_quaternion": (1, 0, 0, 0),
        "hand_joint_pos": [0.4, 0.3, 0.2, 0.1],
    }
    if panda:
        state["finger_gap"] = 0.06
    robot = SimpleNamespace(
        supports_gripper_width=panda,
        arm_ids=arm_ids,
        hand_ids=hand_ids,
        env_index=env_index,
        arm_positions=lambda: list(range(7)),
        articulation=SimpleNamespace(data=SimpleNamespace(joint_vel=velocities)),
        description=lambda: {
            "base_pose": {
                "position_m": (3, 4, 5),
                "orientation_wxyz": (1, 0, 0, 0),
            }
        },
    )
    return SimpleNamespace(
        world=SimpleNamespace(robot=robot),
        world_state={"robot": state} if world_state else {},
        state={"robot": state},
        active=True,
        task=SimpleNamespace(task_id="EXTERNAL", instruction="Move the object"),
    )


def test_panda_proprioception_preserves_fields_and_values():
    run = object.__new__(RBenchEnvironment)
    observed = run._robot_observation(slot(panda=True))
    assert set(observed) == {"joint_position", "joint_velocity", "tcp_pose", "gripper_width"}
    np.testing.assert_allclose(observed["joint_position"], range(7))
    np.testing.assert_allclose(observed["joint_velocity"], [0, 2, 4, 6, 8, 10, 12])
    np.testing.assert_allclose(observed["tcp_pose"], [0.25, 0.5, 0.75, 1, 0, 0, 0])
    np.testing.assert_allclose(observed["gripper_width"], [0.06])
    assert all(value.dtype == np.float32 for value in observed.values())


@pytest.mark.parametrize("world_state", [True, False])
def test_real_hand_observation_uses_joint_order_and_correct_environment(world_state):
    run = object.__new__(RBenchEnvironment)
    current = slot(env_index=1, world_state=world_state)
    observed = run._robot_observation(current)
    assert "gripper_width" not in observed
    np.testing.assert_allclose(observed["hand_joint_position"], [0.4, 0.3, 0.2, 0.1])
    np.testing.assert_allclose(observed["hand_joint_velocity"], [27, 15, 19, 23])
    np.testing.assert_allclose(observed["joint_velocity"], [14, 16, 18, 20, 22, 24, 26])
    assert all(value.dtype == np.float32 for value in observed.values())
    # Observations are owned snapshots, not mutable aliases of the state dictionary.
    current.state["robot"]["hand_joint_pos"][0] = 9
    assert observed["hand_joint_position"][0] == pytest.approx(0.4)


def test_batched_hand_observation_retains_terminal_sample():
    run = object.__new__(RBenchEnvironment)
    run._client, run._initialized, run._offline = False, True, False
    run.renderer = None
    active, terminal = slot(), slot(env_index=1)
    terminal.active = False
    terminal.terminal_proprio = run._robot_observation(terminal)
    terminal.state["robot"]["hand_joint_pos"][0] = 9
    run.slots = [active, terminal]
    observed = run.observe()["proprio"]
    assert observed["hand_joint_position"].shape == (2, 4)
    assert observed["hand_joint_velocity"].shape == (2, 4)
    assert observed["joint_position"].shape == (2, 7)
    assert "gripper_width" not in observed
    assert observed["hand_joint_position"][1, 0] == pytest.approx(0.4)
    np.testing.assert_allclose(observed["hand_joint_velocity"], [[13, 1, 5, 9], [27, 15, 19, 23]])


def test_dexterous_world_snapshot_localizes_native_hand_without_panda_fields():
    robot = slot().world_state["robot"]
    world = SimpleNamespace(
        profiled=False,
        steps=2,
        physics_dt=0.005,
        robot=SimpleNamespace(get_state=lambda: robot),
        scene=SimpleNamespace(get_state_pair=lambda *_: ({}, {}), rays=False, contact_pairs=None),
    )
    state, local = IsaacWorld.get_state_pair(world, (3, 4, 5))
    assert state["robot"]["hand_position"] == (3.25, 4.5, 5.75)
    assert local["robot"]["hand_position"] == [0.25, 0.5, 0.75]
    assert local["robot"]["hand_joint_pos"] == [0.4, 0.3, 0.2, 0.1]
    assert "finger_mid_position" not in local["robot"]
