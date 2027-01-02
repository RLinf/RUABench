"""Exercise NumPy, OpenCV and SciPy together without a simulator."""

import numpy as np

from ruabench.env.camera import CameraUtils


def test_rgb_and_invalid_depth():
    rgba = np.array(
        [[[1, 2, 3, 255], [4, 5, 6, 0]], [[7, 8, 9, 0], [10, 11, 12, 255]]], dtype=np.uint8
    )
    depth = np.array([[1.5, np.nan], [np.inf, -1.0]], dtype=np.float32)
    image = CameraUtils.observation(rgba, depth)
    np.testing.assert_array_equal(image["rgb"], rgba[..., :3])
    np.testing.assert_array_equal(image["depth"], [[[1.5], [0]], [[0], [0]]])
    np.testing.assert_array_equal(image["depth_valid"], [[[True], [False]], [[False], [False]]])
    assert np.isnan(depth[0, 1])  # The original sensor buffer is reusable.


def test_camera_looking_along_positive_y():
    # Rotate the camera's local -Z forward axis by 90 degrees around X.
    q = CameraUtils.look_at_orientation((0, 0, 0), (0, 1, 0))
    np.testing.assert_allclose(q, (np.sqrt(0.5), np.sqrt(0.5), 0, 0), atol=1e-7)
