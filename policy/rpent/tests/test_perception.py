"""Public depth conventions, frame alignment and world/base transformations."""

import copy

import numpy as np
import pytest
from robots.rbench.tools.perception import pixel_to_base


@pytest.fixture
def observation():
    calibration = {
        "width": 4,
        "height": 4,
        "intrinsic_matrix": [[2, 0, 2], [0, 2, 2], [0, 0, 1]],
        "pose": [1, 2, 3, 1, 0, 0, 0],
        "pose_convention": "opengl",
        "pose_frame": "world",
        "depth_type": "distance_to_image_plane",
        "depth_units": "m",
        "frame_id": 7,
        "sim_time_s": 1.5,
    }
    return {
        "frame_id": 7,
        "episode_id": "one",
        "captured_sim_time_s": 1.5,
        "depth_frame": np.full((4, 4), 2.0, dtype=np.float32),
        "wrist_depth_frame": np.full((4, 4), 2.0, dtype=np.float32),
        "cameras": {"external": calibration, "wrist": copy.deepcopy(calibration)},
    }


BASE = {"position_m": [1, 2, 0], "orientation_wxyz": [1, 0, 0, 0]}


def test_center_and_off_axis_depth_use_optical_z_not_range(observation):
    assert pixel_to_base(observation, BASE, "main", 2, 2, 7)["xyz_base_m"] == [0, 0, 1]
    assert pixel_to_base(observation, BASE, "main", 3, 3, 7)["xyz_base_m"] == [1, -1, 1]


def test_nonidentity_camera_and_robot_rotations(observation):
    observation["cameras"]["wrist"]["pose"] = [1, 2, 3, 0, 1, 0, 0]
    base = {**BASE, "orientation_wxyz": [2**-0.5, 0, 0, 2**-0.5]}
    result = pixel_to_base(observation, base, "wrist", 3, 3, 7)
    np.testing.assert_allclose(result["xyz_base_m"], [1, -1, 5], atol=1e-10)
    assert result["captured_sim_time_s"] == 1.5
    assert result["episode_id"] == "one"


@pytest.mark.parametrize("depth", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_depth_is_not_replaced_by_nearby_pixels(observation, depth):
    observation["depth_frame"][2, 2] = depth
    with pytest.raises(ValueError, match="no valid depth"):
        pixel_to_base(observation, BASE, "main", 2, 2, 7)


@pytest.mark.parametrize("u,v", [(-1, 0), (4, 0), (0, 4), (1.5, 2), (True, 2)])
def test_invalid_pixels(observation, u, v):
    with pytest.raises(ValueError, match="integer pixel"):
        pixel_to_base(observation, BASE, "main", u, v, 7)


def test_stale_frame_rejected_but_old_cached_time_allowed(observation):
    with pytest.raises(ValueError, match="frame_id"):
        pixel_to_base(observation, BASE, "main", 2, 2, 6)
    observation["sim_time_s"] = 50.0
    assert pixel_to_base(observation, BASE, "main", 2, 2, 7)["captured_sim_time_s"] == 1.5


def test_misaligned_wrist_pose_is_rejected(observation):
    observation["cameras"]["wrist"]["sim_time_s"] = 2.5
    with pytest.raises(ValueError, match="calibration"):
        pixel_to_base(observation, BASE, "wrist", 2, 2, 7)


def test_rgb_only_returns_explicit_unavailable(observation):
    del observation["depth_frame"]
    with pytest.raises(ValueError, match="--depth"):
        pixel_to_base(observation, BASE, "main", 2, 2, 7)
