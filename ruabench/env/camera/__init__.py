"""Camera configuration, wrist mounts, and sensor capture."""

from ruabench.env.camera.config import CameraConfig as CameraConfig
from ruabench.env.camera.config import CameraUtils as CameraUtils
from ruabench.env.camera.mounts import CameraMounts as CameraMounts
from ruabench.env.camera.mounts import WristCameraMounts as WristCameraMounts
from ruabench.env.camera.mounts import look_at_vectors as look_at_vectors
from ruabench.env.camera.sensors import CameraManager as CameraManager

CameraManager.mounts = CameraUtils
look_at_orientation = CameraUtils.look_at_orientation
resolve_orientation = CameraUtils.resolve_orientation

__all__ = [
    "CameraConfig",
    "CameraManager",
    "CameraMounts",
    "CameraUtils",
    "WristCameraMounts",
    "look_at_orientation",
    "look_at_vectors",
    "resolve_orientation",
]
