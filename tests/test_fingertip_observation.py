"""Check fingertip binding, snapshot ownership and policy boundaries on CPU."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from ruabench.env.observation.manager import _robot_state
from ruabench.env.robot.manager import RobotManager
from ruabench.env.robot.profile import load_model_spec, profile_from_spec


class CpuRows(np.ndarray):
    def cpu(self):
        return self


@pytest.mark.parametrize("model", ["fr3_sharpa", "arx5_sharpa_left", "arx5_sharpa_right"])
def test_pad_wrenches_are_local_owned_and_keyed_by_finger(model):
    robot = RobotManager({"model": model})
    side = "left" if model.endswith("_left") else "right"
    digits = ("thumb", "index", "middle", "ring", "pinky")
    links = {digit: f"{side}_{digit}_elastomer" for digit in digits}
    bodies = list(reversed(robot.profile.contact_links))
    incoming = np.full((2, len(bodies), 6), 999.0).view(CpuRows)
    for i, link in enumerate(links.values()):
        incoming[1, bodies.index(link)] = [i, 2, -3, 0.01, 0.02, -0.03]
    read = Mock(return_value=incoming)
    robot.env_index = 1
    robot.arm_ids = (2, 0)
    robot.articulation = NS(
        body_names=bodies,
        data=NS(joint_vel=np.arange(6).reshape(2, 3).view(CpuRows)),
        root_physx_view=NS(get_link_incoming_joint_force=read),
    )
    robot.bind_tactile_pads(True)
    assert robot.tactile_pads == links
    snapshot = robot.sensor_readings()
    assert snapshot["joint_vel"] == [5, 3]
    incoming.fill(100)
    assert snapshot["tactile"] == {
        digit: [-i, -2, 3, -0.01, -0.02, 0.03] for i, digit in enumerate(digits)
    }
    robot.bind_tactile_pads(False)
    assert not robot.tactile_pads
    assert robot.sensor_readings() == {"joint_vel": [5, 3]}
    read.assert_called_once_with()
    bodies.remove(links["thumb"])
    with pytest.raises(ValueError):
        robot.bind_tactile_pads(True)


def test_gripper_never_reads_reaction_loads():
    robot = RobotManager({"model": "panda"})
    robot.articulation = NS(data=NS(joint_vel=np.zeros((1, 2)).view(CpuRows)))
    robot.arm_ids = (1, 0)
    robot.bind_tactile_pads(True)
    assert robot.sensor_readings() == {"joint_vel": [0, 0]}


def test_misassigned_pad_rejected():
    spec = load_model_spec("fr3_sharpa")
    spec["tactile_pads"]["index"] = "right_hand_wrist"
    with pytest.raises(ValueError, match="tactile_pads"):
        profile_from_spec(spec)


def test_disabled_missing_and_malformed_tactile_samples():
    spec = {"end_effector": "hand", "joint_names": ["arm"], "hand_joint_names": ["finger"]}
    sample = dict(
        joint_pos=[1],
        hand_joint_pos=[2],
        hand_position=[0, 0, 0],
        hand_quaternion=[1, 0, 0, 0],
        tactile={"by_link_n": {"palm": 42}},
    )
    sensors = {"joint_vel": [3], "tactile": {"palm": [42] * 6}}
    assert _robot_state(sample, [0], sensors, spec, 0)["end_effector"] == {"joint_pos": [2]}
    spec["tactile_pads"] = {"thumb": "right_thumb_elastomer"}
    with pytest.raises(KeyError):
        _robot_state(sample, [0], sensors, spec, 0)
    for bad in ([0] * 5, [0] * 7, [0] * 5 + [np.nan], [np.inf] * 6):
        sensors["tactile"]["thumb"] = bad
        with pytest.raises(ValueError):
            _robot_state(sample, [0], sensors, spec, 0)
