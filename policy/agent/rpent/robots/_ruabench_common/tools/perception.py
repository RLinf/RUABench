"""Back-project public RGB-D pixels; no scene queries or target tracking."""

import numpy as np


def _rotation(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError("expected a finite nonzero wxyz quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def pixel_to_base(observation, base_pose, camera, u, v, frame_id):
    """Use the exact cached frame and its capture-time extrinsics, including the wrist."""
    if frame_id != observation["frame_id"]:
        raise ValueError("frame_id is not the cached observation; observe and choose a pixel again")
    depth_frames = observation.get("depth_frames") or {}
    if camera == "main":
        meta_key = "external"
        pixels = depth_frames.get("external")
    elif camera == "wrist":
        meta_key = "wrist"
        if "wrist" in depth_frames:
            pixels = depth_frames["wrist"]
        else:
            cameras = observation.get("cameras") or {}
            wrist_cal = cameras.get("wrist")
            wrist_key = next(
                (
                    name
                    for name in depth_frames
                    if name != "external"
                    and wrist_cal is not None
                    and cameras.get(name) == wrist_cal
                ),
                next((name for name in depth_frames if name != "external"), None),
            )
            pixels = depth_frames.get(wrist_key) if wrist_key is not None else None
    else:
        meta_key = camera
        if camera not in observation.get("cameras", {}):
            raise ValueError("camera must be main, wrist, or a configured named wrist")
        pixels = depth_frames.get(camera)
    if pixels is None:
        raise ValueError("depth is unavailable; start the environment with --depth")
    depth = np.asarray(pixels)
    if (
        depth.ndim != 2
        or isinstance(u, bool)
        or isinstance(v, bool)
        or not isinstance(u, int)
        or not isinstance(v, int)
        or not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1])
    ):
        raise ValueError("u and v must be integer pixel coordinates inside the depth image")
    z = float(depth[v, u])
    if not np.isfinite(z) or z <= 0:
        raise ValueError("this pixel has no valid depth; choose another visible surface")
    calibration = observation["cameras"][meta_key]
    if (
        calibration["frame_id"] != frame_id
        or calibration["sim_time_s"] != observation["captured_sim_time_s"]
        or calibration["depth_type"] != "distance_to_image_plane"
        or calibration["depth_units"] != "m"
        or calibration["pose_convention"] != "opengl"
        or calibration["pose_frame"] != "world"
        or depth.shape != (calibration["height"], calibration["width"])
    ):
        raise ValueError("depth calibration does not match the captured image")
    k = np.asarray(calibration["intrinsic_matrix"], dtype=float)
    # Image coordinates are right/down; OpenGL camera axes are right/up/back.
    camera_point = np.linalg.solve(k, [u, v, 1.0]) * z * [1, -1, -1]
    pose = calibration["pose"]
    world_point = _rotation(pose[3:]) @ camera_point + np.asarray(pose[:3])
    base_point = _rotation(base_pose["orientation_wxyz"]).T @ (
        world_point - np.asarray(base_pose["position_m"])
    )
    if not np.isfinite(base_point).all():
        raise ValueError("invalid camera or robot calibration")
    return {
        "camera": camera,
        "pixel_uv": [u, v],
        "depth_m": z,
        "xyz_base_m": base_point.tolist(),
        "frame_id": frame_id,
        "episode_id": observation["episode_id"],
        "captured_sim_time_s": observation["captured_sim_time_s"],
        "note": "Visible surface at capture time; not a grasp pose or a tracked target.",
    }
