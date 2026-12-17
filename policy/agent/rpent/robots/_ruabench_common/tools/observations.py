"""LIBERO-style historical observation tools, with no implicit environment refresh."""

import math
from typing import Literal

import numpy as np
from robots._ruabench_common.tools.perception import _rotation, pixel_to_base
from rpent.tools import ToolResult, tool

SingleArmCamera = Literal["agentview", "main", "external", "wrist"]


class NamedWristObservations:
    def __init__(self, state):
        self.state = state

    @staticmethod
    def _names(camera):
        if camera in {"agentview", "main", "external"}:
            return "main", "external"
        if camera == "wrist" or (camera.startswith("wrist_") and camera.isidentifier()):
            return camera, camera
        raise ValueError(
            "camera must be agentview, main, external, wrist, or a configured named wrist"
        )

    @tool(readonly=True)
    def view_env_state(self, step: int = -1) -> ToolResult:
        """Read saved RGB images and robot state. -1 is latest recorded, 0 initial.
        Does NOT acquire a new image or pause the world. Call observe for fresh data.
        Pixel coordinates use the original saved image resolution.
        """
        record = self.state.get(step)
        names = [
            name
            for name in record.state.get("image_order", ("main", "wrist"))
            if f"{name}.png" in record.artifacts
        ]
        return ToolResult(
            data={
                "step": record.step_idx,
                "state": record.state,
                "image_order": ["agentview" if name == "main" else name for name in names],
                "terminated": record.terminated,
                "truncated": record.truncated,
                "task_language": record.state.get("instruction"),
                "log": {
                    "command": record.command,
                    "result": record.result,
                    "elapsed_s": record.elapsed_s,
                },
            },
            images=[self.state.load_bytes(f"{name}.png", step=record.step_idx) for name in names],
        )

    @tool(readonly=True)
    def view_camera_meta(self, camera: str = "agentview", step: int = -1) -> ToolResult:
        """Read capture-time world pose and pinhole calibration for a saved image.
        No new observation is requested. The pose uses OpenGL axes and wxyz.
        """
        _, key = self._names(camera)
        record = self.state.get(step)
        return ToolResult(
            data={
                "camera": camera,
                "step": record.step_idx,
                "camera_meta": record.state["cameras"][key],
            }
        )

    @tool(readonly=True)
    def back_project(
        self,
        row: int | None = None,
        col: int | None = None,
        step: int = -1,
        camera: str = "agentview",
        row_range: list[int] | None = None,
        col_range: list[int] | None = None,
        z_min: float | None = None,
        z_max: float | None = None,
    ) -> ToolResult:
        """Convert a saved image pixel (row, col) to world_xyz in metres. Uses the
        saved camera pose and metric depth; no tracking or new observation.
        RUABench has one native image resolution; use view_camera_meta for its size.
        Region mode uses exclusive row/column upper bounds and optional world Z
        limits. Returns midpoint of XY bounds and median Z, not an object pose.
        """
        name, key = self._names(camera)
        record = self.state.get(step)
        depth = self.state.load(f"{name}-depth.npy", step=record.step_idx)
        observation = {
            **record.state,
            "depth_frames": {key: depth},
        }
        identity = {"position_m": [0, 0, 0], "orientation_wxyz": [1, 0, 0, 0]}
        frame = record.state["frame_id"]
        result = {
            "camera": camera,
            "step": record.step_idx,
            "frame_id": frame,
            "captured_sim_time_s": record.state["captured_sim_time_s"],
            "episode_id": record.state["episode_id"],
            "image_size": list(depth.shape),
        }
        region = row_range is not None or col_range is not None
        if not region:
            if row is None or col is None or z_min is not None or z_max is not None:
                raise ValueError(
                    "single-pixel mode needs row and col; Z filtering requires a region"
                )
            point = pixel_to_base(observation, identity, name, col, row, frame)
            return ToolResult(
                data={
                    **result,
                    "world_xyz": point["xyz_base_m"],
                    "depth_m": point["depth_m"],
                    "row": row,
                    "col": col,
                }
            )
        if row is not None or col is not None:
            raise ValueError("choose a single pixel OR a region")
        for span, limit in ((row_range, depth.shape[0]), (col_range, depth.shape[1])):
            if (
                span is None
                or len(span) != 2
                or any(v.__class__ is not int for v in span)
                or not 0 <= span[0] < span[1] <= limit
            ):
                raise ValueError("region must have ordered integer bounds inside the image")
        if any(z is not None and not math.isfinite(z) for z in (z_min, z_max)):
            raise ValueError("Z limits must be finite")
        if z_min is not None and z_max is not None and z_min > z_max:
            raise ValueError("z_min must not exceed z_max")
        rows, cols = np.mgrid[row_range[0] : row_range[1], col_range[0] : col_range[1]]
        values = depth[rows, cols]
        valid = np.isfinite(values) & (values > 0)
        rows, cols, values = rows[valid], cols[valid], values[valid]
        if not len(values):
            raise ValueError("region has no valid depth")
        # Reuse the single-pixel contract check before the vectorized projection.
        pixel_to_base(observation, identity, name, int(cols[0]), int(rows[0]), frame)
        calibration = record.state["cameras"][key]
        rays = np.linalg.solve(
            calibration["intrinsic_matrix"], np.stack([cols, rows, np.ones_like(rows)])
        )
        camera_points = (rays * values).T * [1, -1, -1]
        pose = calibration["pose"]
        points = camera_points @ _rotation(pose[3:]).T + pose[:3]
        if z_min is not None:
            points = points[points[:, 2] >= z_min]
        if z_max is not None:
            points = points[points[:, 2] <= z_max]
        if len(points) < 8:
            raise ValueError("region has fewer than eight valid pixels after Z filtering")
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        center[2] = np.median(points[:, 2])
        return ToolResult(
            data={
                **result,
                "mode": "region",
                "center_xyz": center.tolist(),
                "median_xyz": np.median(points, axis=0).tolist(),
                "row_range": row_range,
                "col_range": col_range,
                "n_valid": len(points),
                "z_band": [z_min, z_max],
            }
        )


class RecordedObservations(NamedWristObservations):
    """Accept the saved main camera aliases and the single unnamed wrist camera."""

    @tool(readonly=True)
    def view_camera_meta(self, camera: SingleArmCamera = "agentview", step: int = -1) -> ToolResult:
        """Read capture-time world pose and pinhole calibration for a saved image.
        No new observation is requested. The pose uses OpenGL axes and wxyz.
        """
        return super().view_camera_meta(camera, step)

    @tool(readonly=True)
    def back_project(
        self,
        row: int | None = None,
        col: int | None = None,
        step: int = -1,
        camera: SingleArmCamera = "agentview",
        row_range: list[int] | None = None,
        col_range: list[int] | None = None,
        z_min: float | None = None,
        z_max: float | None = None,
    ) -> ToolResult:
        """Convert a saved image pixel (row, col) to world_xyz in metres. Uses the
        saved camera pose and metric depth; no tracking or new observation.
        RUABench has one native image resolution; use view_camera_meta for its size.
        Region mode uses exclusive row/column upper bounds and optional world Z
        limits. Returns midpoint of XY bounds and median Z, not an object pose.
        """
        return super().back_project(row, col, step, camera, row_range, col_range, z_min, z_max)
