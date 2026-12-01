"""Project robot paths and named hand states must not depend on cwd or slot order."""

import pytest

from rbench.motion.curobo import _resolve_custom_model_assets, _validated_locked_joints


def test_project_model_paths_are_relative_to_model_file(tmp_path):
    model_path = tmp_path / "configs" / "robot.yaml"
    model_path.parent.mkdir()
    asset = tmp_path / "assets" / "robot.urdf"
    asset.parent.mkdir()
    asset.write_text('<robot name="test"/>')
    source = {
        "robot_cfg": {
            "kinematics": {
                "urdf_path": "../assets/robot.urdf",
                "asset_root_path": "../assets",
            }
        }
    }
    result = _resolve_custom_model_assets(source, model_path)
    assert result["robot_cfg"]["kinematics"]["urdf_path"] == str(asset)
    assert source["robot_cfg"]["kinematics"]["urdf_path"] == "../assets/robot.urdf"


def test_project_model_rejects_missing_urdf(tmp_path):
    model = {"robot_cfg": {"kinematics": {"urdf_path": "missing.urdf"}}}
    with pytest.raises(FileNotFoundError, match="URDF is missing"):
        _resolve_custom_model_assets(model, tmp_path / "model.yaml")


@pytest.mark.parametrize(
    "supplied",
    [
        {"thumb": float("nan"), "index": 0.0},
        {"thumb": True, "index": 0.0},
        {"thumb": 0.0},
        {"thumb": 0.0, "index": 2.0},
    ],
)
def test_locked_hand_state_rejects_invalid_names_values_and_limits(supplied):
    model = {"robot_cfg": {"kinematics": {"lock_joints": {"thumb": 0.0, "index": 0.0}}}}
    robot = {
        "hand_joint_units": "rad",
        "hand_joint_names": ["index", "thumb"],
        "hand_joint_limits": [[-0.2, 1], [-0.1, 1.5]],
    }
    with pytest.raises(ValueError):
        _validated_locked_joints(model, robot, supplied)


def test_locked_hand_limits_follow_names_not_dictionary_order():
    model = {"robot_cfg": {"kinematics": {"lock_joints": {"thumb": 0.0, "index": 0.0}}}}
    robot = {
        "hand_joint_units": "rad",
        "hand_joint_names": ["index", "thumb"],
        "hand_joint_limits": [[-0.2, 1], [-0.1, 1.5]],
    }
    values = {"thumb": 1.4, "index": 0.9}
    assert _validated_locked_joints(model, robot, values) == values


def test_legacy_model_without_hand_limit_metadata_keeps_lock_defaults():
    model = {"robot_cfg": {"kinematics": {"lock_joints": {"panda_finger_joint1": 0.04}}}}
    assert _validated_locked_joints(model, {}, None) == {"panda_finger_joint1": 0.04}


def test_legacy_panda_measured_finger_positions_keep_previous_validation():
    model = {"robot_cfg": {"kinematics": {"lock_joints": {"panda_finger_joint1": 0.04}}}}
    robot = {
        "hand_joint_units": "m",
        "hand_joint_names": ["panda_finger_joint1"],
        "hand_joint_limits": [[0.0, 0.04]],
    }
    measured = {"panda_finger_joint1": -1e-7}
    assert _validated_locked_joints(model, robot, measured) == measured


# Actual native-r4 final-state value from the physical FR3 hand probe.
NATIVE_PINKY_DIP = -1.2963846529601142e-6
PINKY_DIP_LIMITS = (0.0, 1.3962998869023977)


def measured_hand_robot():
    from rbench.env.robot import RobotManager

    robot = object.__new__(RobotManager)
    robot.supports_gripper_width = False
    robot.hand_ids = (0,)
    robot.hand_joint_names = ("right_pinky_DIP",)
    robot.hand_joint_limits = (PINKY_DIP_LIMITS,)
    return robot


def test_native_pinky_deflection_is_clamped_consistently_for_planning_only():
    robot = measured_hand_robot()
    state = {"robot": {"joint_pos": [NATIVE_PINKY_DIP]}}
    assert robot.planning_locked_positions(state) == {"right_pinky_DIP": 0.0}
    assert state["robot"]["joint_pos"] == [NATIVE_PINKY_DIP]
    model = {"robot_cfg": {"kinematics": {"lock_joints": {"right_pinky_DIP": 0.0}}}}
    description = {
        "hand_joint_units": "rad",
        "hand_joint_names": robot.hand_joint_names,
        "hand_joint_limits": robot.hand_joint_limits,
    }
    assert _validated_locked_joints(model, description, {"right_pinky_DIP": NATIVE_PINKY_DIP}) == {
        "right_pinky_DIP": 0.0
    }
    # The same number remains an invalid target. Observation tolerance is not
    # permission for controllers to command positions outside physical limits.
    with pytest.raises(ValueError, match="joint target exceeds limits"):
        robot.validate_hand_positions((NATIVE_PINKY_DIP,))


@pytest.mark.parametrize("value", [-1.01e-4, PINKY_DIP_LIMITS[1] + 1.01e-4])
def test_large_measured_deflections_are_rejected_by_robot_and_planner(value):
    robot = measured_hand_robot()
    with pytest.raises(ValueError, match="measured joint exceeds limit tolerance"):
        robot.planning_locked_positions({"robot": {"joint_pos": [value]}})
    model = {"robot_cfg": {"kinematics": {"lock_joints": {"right_pinky_DIP": 0.0}}}}
    description = {
        "hand_joint_units": "rad",
        "hand_joint_names": robot.hand_joint_names,
        "hand_joint_limits": robot.hand_joint_limits,
    }
    with pytest.raises(ValueError, match="measured joint exceeds limit tolerance"):
        _validated_locked_joints(model, description, {"right_pinky_DIP": value})


@pytest.mark.parametrize(
    "positions, limits",
    [
        ((float("nan"),), ((0.0, 1.0),)),
        ((float("inf"),), ((0.0, 1.0),)),
        ((True,), ((0.0, 1.0),)),
        ((0.0, 0.1), ((0.0, 1.0),)),
        ((0.0,), ((0.0, float("inf")),)),
        ((0.0,), ((1.0, 0.0),)),
        ((0.0,), ((0.0,),)),
    ],
)
def test_measured_clamp_checks_finiteness_dimensions_and_limits(positions, limits):
    from rbench.motion.types import clamp_measured_positions

    with pytest.raises(ValueError):
        clamp_measured_positions(positions, limits)


def test_measured_clamp_preserves_interior_and_clamps_both_tolerance_edges():
    from rbench.motion.types import clamp_measured_positions

    assert clamp_measured_positions((-1e-4, 0.25, 1.0001), ((0.0, 1.0),) * 3) == (
        0.0,
        0.25,
        1.0,
    )


def test_fr3_planner_selects_v2_and_preserves_named_hand_locks():
    from pathlib import Path

    import yaml

    from rbench.env.robots.fr3_sharpa import HAND_JOINTS

    model = Path(__file__).parents[2] / "rbench/motion/robots/fr3_sharpa.yaml"
    kin = yaml.safe_load(model.read_text())["robot_cfg"]["kinematics"]
    assert kin["urdf_path"].endswith("/fr3_sharpa/v2/fr3_sharpa_planner.urdf")
    assert kin["asset_root_path"].endswith("/fr3_sharpa/v2")
    assert set(kin["lock_joints"]) == set(HAND_JOINTS)
    assert len(kin["lock_joints"]) == 22
    # The mount update must not hide hand contacts with the nonadjacent arm.
    for link in ("fr3_link0", "fr3_link1", "fr3_link2", "fr3_link3", "fr3_link4"):
        assert not any(name.startswith("right_") for name in kin["self_collision_ignore"][link])
        for hand in (name for name in kin["collision_link_names"] if name.startswith("right_")):
            assert link not in kin["self_collision_ignore"][hand]
