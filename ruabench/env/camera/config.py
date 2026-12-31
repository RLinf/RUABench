"""Camera configuration validation and SDK sensor settings."""

import cv2
import numpy as np

from ruabench.env.camera.mounts import CameraMounts


class CameraConfig(CameraMounts):
    """Validate capture settings and decide whether views can share an RGBD product."""


class CameraUtils(CameraConfig):
    """Camera configuration, orientation and RGB-D conversion."""

    @staticmethod
    def observation(rgba, depth=None):
        rgb = cv2.cvtColor(rgba.reshape(1, -1, 4), cv2.COLOR_RGBA2RGB)
        image = {"rgb": rgb.reshape(*rgba.shape[:-1], 3)}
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
