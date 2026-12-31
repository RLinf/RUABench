"""Check fingertip binding, snapshot ownership and policy boundaries on CPU."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from ruabench.env.observation.manager import _robot_state
from ruabench.env.robot.manager import RobotManager
from ruabench.env.robot.profile import load_model_spec, profile_from_spec
from ruabench.env.robot.state import _pad_rotations


class CpuRows(np.ndarray):
    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


@pytest.mark.parametrize(
    "model", ["panda", "arx5", "fr3_sharpa", "arx5_sharpa_left", "arx5_sharpa_right"]
)
def test_only_instrumented_hands_enable_feedback_by_default(model):
    spec = load_model_spec(model)
    assert spec.get("tactile_feedback", False) is bool(spec.get("tactile_pads"))


@pytest.mark.parametrize("model", ["fr3_sharpa", "arx5_sharpa_left", "arx5_sharpa_right"])
def test_pad_wrenches_are_local_owned_and_keyed_by_finger(model, monkeypatch):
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
    robot.hand_ids = (3, 1)
    robot.prim_path = "/Robot"
    robot.sim = Mock()
    # Wave01 joints are rotated +90 degrees around the pad link's Y axis.
    rotations = np.array([[[0, 0, -1], [0, 1, 0], [1, 0, 0]]] * 5)
    monkeypatch.setattr("ruabench.env.robot.state._pad_rotations", Mock(return_value=rotations))
    projected = Mock(return_value=np.arange(8).reshape(2, 4).view(CpuRows))
    robot.articulation = NS(
        body_names=bodies,
        data=NS(joint_vel=np.arange(8).reshape(2, 4).view(CpuRows)),
        root_physx_view=NS(
            get_link_incoming_joint_force=read, get_dof_projected_joint_forces=projected
        ),
    )
    robot.bind_tactile_pads(True)
    assert robot.tactile_pads == links
    snapshot = robot.sensor_readings()
    proprio = {"joint_vel": [6, 4], "hand_joint_vel": [7, 5]}
    if model == "fr3_sharpa":
        proprio["joint_torque_nm"] = [6, 4]
    else:
        projected.assert_not_called()
    incoming.fill(100)
    assert snapshot.pop("tactile") == {
        digit: [3, -2, i, 0.03, -0.02, 0.01] for i, digit in enumerate(digits)
    }
    assert snapshot == proprio
    robot.bind_tactile_pads(False)
    assert not robot.tactile_pads
    assert robot.sensor_readings() == proprio
    read.assert_called_once_with()
    bodies.remove(links["thumb"])
    with pytest.raises(ValueError):
        robot.bind_tactile_pads(True)


def test_pad_rotation_follows_the_usd_child_frame():
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/Robot", "Xform")
    for link in ("thumb", "index"):
        joint = UsdPhysics.FixedJoint.Define(stage, f"/Robot/{link}_joint")
        joint.CreateBody1Rel().SetTargets([f"/Robot/{link}"])
    joint.CreateLocalRot1Attr(Gf.Quatf(1, 0, 1, 0).GetNormalized())
    paths = ["/Robot/index", "/Robot/thumb"]
    rotations = _pad_rotations(root, paths)
    np.testing.assert_allclose([1, 2, 3] @ rotations, [[3, 2, -1], [1, 2, 3]], atol=1e-6)
    with pytest.raises(ValueError, match="missing pad"):
        _pad_rotations(root, ["/Robot/missing"])
    joint.CreateLocalPos1Attr((0, 0, 0.01))
    with pytest.raises(ValueError, match="pad origin"):
        _pad_rotations(root, paths)


def test_gripper_only_reads_arm_torque():
    robot = RobotManager({"model": "panda"})
    values = np.array([[1, -2, 99]]).view(CpuRows)
    robot.articulation = NS(
        data=NS(joint_vel=np.zeros((1, 3)).view(CpuRows)),
        root_physx_view=NS(get_dof_projected_joint_forces=lambda: values),
    )
    robot.arm_ids = (1, 0)
    robot.bind_tactile_pads(True)
    assert robot.sensor_readings() == {"joint_vel": [0, 0], "joint_torque_nm": [-2, 1]}


def test_misassigned_pad_rejected():
    spec = load_model_spec("fr3_sharpa")
    spec["tactile_pads"]["index"] = "right_hand_wrist"
    with pytest.raises(ValueError, match="tactile_pads"):
        profile_from_spec(spec)


def test_disabled_missing_and_malformed_tactile_samples():
    spec = {
        "end_effector": "hand",
        "joint_names": ["arm"],
        "hand_joint_names": ["finger"],
        "has_joint_torque_sensors": False,
    }
    sample = dict(
        joint_pos=[1],
        hand_joint_pos=[2],
        hand_position=[0, 0, 0],
        hand_quaternion=[1, 0, 0, 0],
        tactile={"by_link_n": {"palm": 42}},
    )
    sensors = {"joint_vel": [3], "hand_joint_vel": [-2], "tactile": {"palm": [42] * 6}}
    assert _robot_state(sample, [0], sensors, spec, 0)["end_effector"] == {
        "joint_pos": [2],
        "joint_vel": [-2],
    }
    spec["tactile_pads"] = {"thumb": "right_thumb_elastomer"}
    with pytest.raises(KeyError):
        _robot_state(sample, [0], sensors, spec, 0)
    for bad in ([0] * 5, [0] * 7, [0] * 5 + [np.nan], [np.inf] * 6):
        sensors["tactile"]["thumb"] = bad
        with pytest.raises(ValueError):
            _robot_state(sample, [0], sensors, spec, 0)
