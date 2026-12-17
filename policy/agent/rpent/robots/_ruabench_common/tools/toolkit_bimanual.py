"""Bimanual and dexterous tools for native tools mode and PyRUA-Lean."""

from robots._ruabench_common.tools.observations import NamedWristObservations
from robots._ruabench_common.tools.perception import pixel_to_base
from robots._ruabench_common.tools.primitives_bimanual import BimanualPrimitives
from robots._ruabench_common.tools.toolkit_base import BaseRUABenchPyRuaToolkit, BaseRUABenchToolkit
from rpent.tools import ToolResult, tool


class BimanualToolkit(BaseRUABenchToolkit):
    observations_class = NamedWristObservations

    @tool(readonly=True)
    def point_at_pixel(
        self, camera: str, u: int, v: int, frame_id: int, arm_id: str | None = None
    ) -> ToolResult:
        """Back-project one pixel from the last observed RGB-D image into robot-base metres.

        u is the zero-based horizontal column; v is the vertical row, from the top left.
        Use the original image resolution and frame_id from observe. Does not refresh
        the image or move the arm. The result is a surface point, not a grasp pose;
        select approach clearance and hand orientation yourself. No object tracking.
        """
        base = self.env.metadata["robot_base_pose"]
        if arm_id is not None:
            arms = self.env.metadata.get("arms") or {
                self.env.metadata["robot_id"]: self.env.metadata
            }
            if arm_id not in arms:
                raise ValueError(f"unknown arm_id: {arm_id}")
            base = arms[arm_id]["robot_base_pose"]
        return ToolResult(data=pixel_to_base(self._observation, base, camera, u, v, frame_id))

    def __init__(self, *, env, disabled_primitives=(), **kwargs):
        if not env.metadata.get("tactile_feedback"):
            disabled_primitives = (*disabled_primitives, "grasp_hand")
        super().__init__(
            env=env,
            primitive_class=BimanualPrimitives,
            disabled_primitives=disabled_primitives,
            **kwargs,
        )


class BimanualPyRuaToolkit(BaseRUABenchPyRuaToolkit, BimanualToolkit):
    """Return compact motion feedback with the requested arm's state."""

    def _primitive_payload(self, data, command, result):
        payload = super()._primitive_payload(data, command, result)
        robots = data.get("robots")
        arm_id = command.get("arm_id") or result.get("arm_id")
        if isinstance(robots, dict) and isinstance(arm_id, str):
            arm = robots.get(arm_id)
            if isinstance(arm, dict) and "state" in arm:
                payload["robot_state"] = arm["state"]
        if robots is not None:
            payload["robots"] = robots
        return payload
