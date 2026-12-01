from types import SimpleNamespace

import numpy as np
import pytest

from rbench.recording.hdf5 import HDF5Recorder
from rbench.recording.report import robot_report_fields


def test_dexterous_config_rejected_before_dataset_created(tmp_path):
    config = SimpleNamespace(
        environment=SimpleNamespace(robot=SimpleNamespace(profile="fr3_sharpa"))
    )
    with pytest.raises(ValueError, match="cannot be stored as a finger gap"):
        HDF5Recorder(tmp_path, config)
    assert list(tmp_path.iterdir()) == []


def test_hand_joint_angles_are_never_summed_into_gripper_width():
    robot = SimpleNamespace(
        arm_ids=tuple(range(7)),
        finger_ids=tuple(range(7, 29)),
        position_target=np.ones((1, 29)),
    )
    with pytest.raises(ValueError, match="separate schema"):
        HDF5Recorder.target(robot)


def test_explicit_unsupported_gripper_rejected_even_with_two_joint_ids():
    robot = SimpleNamespace(
        arm_ids=tuple(range(7)), finger_ids=(7, 8), supports_gripper_width=False
    )
    with pytest.raises(ValueError, match="parallel-gripper"):
        HDF5Recorder.target(robot)


def test_legacy_panda_targets_remain_eight_dimensional():
    robot = SimpleNamespace(
        arm_ids=tuple(range(7)),
        finger_ids=(7, 8),
        position_target=np.asarray([[0, 1, 2, 3, 4, 5, 6, 0.02, 0.03]]),
    )
    np.testing.assert_allclose(HDF5Recorder.target(robot), [0, 1, 2, 3, 4, 5, 6, 0.05])


def test_dexterous_report_preserves_hand_state_without_fake_finger_midpoint(tmp_path):
    config = SimpleNamespace(profile="fr3_sharpa", usd_path=str(tmp_path / "fr3.usd"))
    state = {
        "hand_position": [0, 0, 1],
        "hand_quaternion": [1, 0, 0, 0],
        "hand_joint_names": ["thumb", "index"],
        "hand_joint_pos": [0.1, 0.2],
    }
    report = robot_report_fields(config, state)
    assert report["robot_asset"] == str(tmp_path / "fr3.usd")
    assert report["robot_profile"] == "fr3_sharpa"
    assert report["final_finger_mid"] is None
    assert report["final_robot_state"] == state
    state["hand_joint_pos"][0] = 9
    assert report["final_robot_state"]["hand_joint_pos"][0] == 0.1


def test_legacy_report_keeps_panda_asset_and_finger_midpoint(tmp_path):
    config = SimpleNamespace(panda_usd=str(tmp_path / "panda.usd"))
    state = {
        "hand_position": [0, 0, 1],
        "hand_quaternion": [1, 0, 0, 0],
        "finger_mid_position": [0, 0, 0.9],
    }
    report = robot_report_fields(config, state)
    assert report["robot_profile"] == "panda"
    assert report["final_finger_mid"] == [0, 0, 0.9]
