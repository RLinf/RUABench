from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

CONFIGS = Path(__file__).parents[2] / "rbench/configs"


def test_fr3_camera_overlay_preserves_main_camera_and_wrist_intrinsics():
    original = OmegaConf.load(CONFIGS / "camera.yaml")
    changed = OmegaConf.merge(original, OmegaConf.load(CONFIGS / "cameras/fr3_sharpa.yaml"))
    for key in original:
        if key != "wrist":
            assert changed[key] == original[key]
    for key in original.wrist:
        if key not in {"parent_frame", "position_m", "orientation_wxyz"}:
            assert changed.wrist[key] == original.wrist[key]
    assert changed.wrist.parent_frame == "fr3_link7"


def test_fr3_wrist_looks_along_wave01_fingers_into_the_work_region():
    mount = OmegaConf.load(CONFIGS / "cameras/fr3_sharpa.yaml").wrist
    rotation = Rotation.from_quat(np.asarray(mount.orientation_wxyz)[[1, 2, 3, 0]])
    # Measured from the pinned USD: link7-relative palm and four fingertip centers.
    palm = np.asarray([-0.020859649, 0.020859649, 0.107])
    fingertips = np.asarray(
        [
            [-0.122753543, 0.165604615, 0.108000009],
            [-0.139229125, 0.153371662, 0.107000009],
            [-0.149340764, 0.134774766, 0.108500009],
            [-0.159806184, 0.115824048, 0.110000319],
        ]
    )
    forward = rotation.apply([0, 0, -1])
    camera = np.asarray(mount.position_m)
    target = palm + np.asarray([-1, 1, 0]) / np.sqrt(2) * 0.22
    direction = target - camera
    np.testing.assert_allclose(forward, direction / np.linalg.norm(direction), atol=1e-8)
    finger_direction = np.asarray([-1, 1, 0]) / np.sqrt(2)
    assert np.dot(rotation.apply([0, 1, 0]), finger_direction) > 0.3
    rays = fingertips - camera
    angles = np.degrees(np.arccos((rays @ forward) / np.linalg.norm(rays, axis=1)))
    assert np.max(angles) < 35  # Within the preserved 110-degree vertical FOV, with margin.
    assert camera[2] - palm[2] >= 0.07  # Offset from palm plane, rather than inside the hand.
    # A rigid change of arm pose preserves the local pointing relationship.
    arm = Rotation.from_euler("xyz", [0.6, -0.4, 1.1])
    np.testing.assert_allclose(arm.apply(forward), arm.apply(direction / np.linalg.norm(direction)))
