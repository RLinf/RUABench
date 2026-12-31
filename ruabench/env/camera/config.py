"""Camera configuration validation and SDK sensor settings."""

import math

import cv2
import numpy as np

from ruabench.env.camera.mounts import CameraMounts


class CameraConfig(CameraMounts):
    """Validate capture settings and decide whether views can share an RGBD product."""


class CameraUtils(CameraConfig):
    """Camera configuration, orientation and RGB-D conversion."""

    @staticmethod
    def calibration(sensor, camera, view_names):
        calibration = {}
        for name in view_names:
            if name == "external":
                mount = camera
                fov = sensor.camera_pose(camera.view)["vertical_fov_degrees"]
            else:
                mount = CameraUtils.wrist_mount(camera, name)
                fov = mount["vertical_fov_degrees"]
            # Match Camera._camera_cfg's square pixels and centred pinhole aperture.
            focal = camera.height / (2 * math.tan(math.radians(fov) / 2))
            calibration[name] = {
                "width": camera.width,
                "height": camera.height,
                "intrinsic_matrix": [
                    [focal, 0.0, camera.width / 2],
                    [0.0, focal, camera.height / 2],
                    [0.0, 0.0, 1.0],
                ],
                "pose_convention": "opengl",
                "pose_frame": "world",
                "depth_type": "distance_to_image_plane",
                "depth_units": "m",
                "depth_enabled": bool(camera.depth),
                "clipping_range_m": CameraUtils.clipping_range_m(mount),
            }
        return calibration

    @staticmethod
    def rgb(rgba):
        """Pack one view or a batch into owned RGB without changing OpenCV thread settings."""
        rgb = cv2.cvtColor(rgba.reshape(1, -1, 4), cv2.COLOR_RGBA2RGB)
        return rgb.reshape(*rgba.shape[:-1], 3)

    @staticmethod
    def observation(rgba, depth=None):
        image = {"rgb": CameraUtils.rgb(rgba)}
        if depth is not None:
            depth = depth.copy()[..., None]
            if depth.dtype == np.float32:
                u = depth.view(np.uint32)
                valid = (u > 0) & (u < 0x7F800000)
            else:
                valid = np.isfinite(depth) & (depth > 0)
            if not valid.all():
                depth[~valid] = 0
            image.update(depth=depth, depth_valid=valid)
        return image
