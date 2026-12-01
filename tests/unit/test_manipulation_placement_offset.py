"""Placement must compose one rigid transform, regardless of staging options."""

from math import cos, sin

import pytest

from rbench.experts.manipulation import Manipulation


def placement_state(tilt):
    c, s = cos(tilt), sin(tilt)
    return {
        "sim_time_s": 2.0,
        "robot": {
            "hand_position": (0.08, 0.14, 1.33),
            "hand_quaternion": (1.0, 0.0, 0.0, 0.0),
            "finger_mid_position": (0.05, 0.12, 1.28),
            "finger_gap": 0.02,
            "finger_links": ("left", "right"),
        },
        "entities": {
            "box": {
                "position": (0.2, 0.1, 1.0),
                "velocity": (0.0, 0.0, 0.0),
                "rotation": ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)),
                "orientation_wxyz": (cos(tilt / 2), 0.0, sin(tilt / 2), 0.0),
                "grasped": True,
            },
            "tray": {"position": (0.4, -0.2, 0.9), "floor_z": 0.9},
        },
    }


def command(tilt, staging, follows, path_limit=None, *, single_rotation_offset=True):
    skill = Manipulation(
        "box",
        "tray",
        operation="place",
        settings={
            "align_held_object": True,
            "held_offset_follows_rotation": follows,
            "placement_rotation_step_rad": staging,
            "placement_single_rotation_offset": single_rotation_offset,
            "placement_yaw_rad": 0.0,
            "placement_root_height_m": 0.0,
            "placement_entry_clearance_m": 0.04,
            "placement_tolerance_m": 0.008,
            "descent_linear_axis": "z",
            "held_orientation_path_tolerance_rad": path_limit,
        },
    )
    skill.phase = "prelower"
    if path_limit is not None:
        skill._descent_hand_orientation = (cos(tilt / 2), 0.0, -sin(tilt / 2), 0.0)
    return skill.advance(placement_state(tilt))


@pytest.mark.parametrize("staging,follows", [(0.15, True), (0.15, False), (0.0, True)])
def test_held_root_reaches_target_with_one_rigid_transform(staging, follows):
    # A long, off-center carton grasp magnifies duplicate rotation corrections.
    tilt = 0.06
    result = command(tilt, staging, follows)
    # Desired root plus R_y(-tilt) * measured (hand - root). This independent
    # rigid-body formula includes the hand/finger and finger/object offsets.
    x, y, z = -0.12, 0.04, 0.33
    expected = (
        0.4 + cos(tilt) * x - sin(tilt) * z,
        -0.2 + y,
        0.9 + 0.04 + sin(tilt) * x + cos(tilt) * z,
    )
    assert result.pose.position_m == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("staging", [0.0, 0.15])
@pytest.mark.parametrize("follows", [False, True])
def test_no_rotation_keeps_existing_target(staging, follows):
    assert command(0.0, staging, follows).pose.position_m == pytest.approx((0.28, -0.16, 1.27))


def test_staged_offset_uses_final_path_bounded_rotation():
    result = command(0.06, 0.15, True, path_limit=0.05)
    # The placement requests 0.06 rad, but the path bound commands 0.03 rad.
    angle = 0.6 * 0.05
    expected = (
        0.4 - 0.12 * cos(angle) - 0.33 * sin(angle),
        -0.16,
        0.94 - 0.12 * sin(angle) + 0.33 * cos(angle),
    )
    assert result.pose.position_m == pytest.approx(expected, abs=1e-12)
