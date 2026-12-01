"""Public visual observations and geometric primitives using official RPent tools."""

import math
from functools import partial
from typing import Literal

import imageio.v3 as iio
from robots.rbench.environment.env_client import RecoverableActionError
from robots.rbench.tools.observations import RecordedObservations
from robots.rbench.tools.perception import pixel_to_base
from robots.rbench.tools.primitives import RBenchPrimitives
from rpent.session import EnvState
from rpent.tools import ToolResult, iter_tools, tool
from rpent.tools.toolkit import Toolkit


class RBenchToolkit(Toolkit):
    def __init__(self, *, env, dashboard_events, memory, output_dir):
        super().__init__(
            dashboard_events=dashboard_events, state=EnvState(output_dir), memory=memory
        )
        self.env = env
        self.primitives = RBenchPrimitives(env, self.raise_if_cancelled)
        self.recorded = RecordedObservations(self.state)
        for component in (self.primitives, self.recorded):
            for declaration in iter_tools(component):
                if component is self.primitives:
                    declaration = declaration.with_handler(
                        partial(self._execute_primitive, declaration)
                    )
                self.add_tool(declaration)
        for declaration in iter_tools(self):
            self.add_tool(declaration, replace=declaration.name == "finish")
        # Start the episode before Planner.solve(), including its first inference latency.
        self._capture(self.env.observe(), {"action": "initial_observation"}, {}, 0.0)

    def _execute_primitive(self, handler, **kwargs):
        try:
            return handler(**kwargs)
        except RecoverableActionError as exc:
            feedback = exc.observation
            return ToolResult(
                data={
                    **feedback["action_result"],
                    "converged": False,
                    "robot_state": feedback["robot_state"],
                    "sim_time_s": feedback["sim_time_s"],
                    "guidance": "This action stopped at the current pose. The episode is still "
                    "running. Observe and adjust the target or orientation before retrying.",
                }
            )

    @tool
    def observe(self) -> ToolResult:
        """Acquire current main/wrist images, task instruction and robot proprioception."""
        return ToolResult(data={"observation_requested": True})

    @tool(readonly=True)
    def point_at_pixel(
        self, camera: Literal["main", "wrist"], u: int, v: int, frame_id: int
    ) -> ToolResult:
        """Back-project one pixel from the last observed RGB-D image into robot-base metres.

        u is the zero-based horizontal column; v is the vertical row, from the top left.
        Use the original image resolution and frame_id from observe. Does not refresh
        the image or move the arm. The result is a surface point, not a grasp pose;
        select approach clearance and hand orientation yourself. No object tracking.
        """
        return ToolResult(
            data=pixel_to_base(
                self._observation, self.env.metadata["robot_base_pose"], camera, u, v, frame_id
            )
        )

    @tool
    def wait(self, seconds: float) -> ToolResult:
        """Wait a fixed simulation duration (0..30 finite seconds), then return an observation.

        No intermediate observations reach the Planner during this call. This
        does not monitor object arrival, track, grasp, or return on a chosen event.
        No new arm command is issued; the existing controller target is retained.
        Both offline and realtime modes wait simulated seconds while the
        environment runs. Episode termination may interrupt completion.
        """
        if not math.isfinite(seconds) or not 0 <= seconds <= 30:
            raise ValueError("wait must be finite and between 0 and 30 seconds")
        self.raise_if_cancelled()
        result = self.env.wait(seconds)
        self.raise_if_cancelled()
        return ToolResult(data={"waited_s": result.get("waited_s"), "wait_clock": "simulation"})

    @tool
    def finish(self, status: Literal["success", "failure", "stuck"], summary: str) -> ToolResult:
        """End the attempt. Your claim is recorded separately from native task success."""
        observation = self.env.finish()
        return ToolResult(
            data={
                "_finish": True,
                "status": status,
                "summary": summary,
                "environment_status": observation["status"],
            }
        )

    def _capture(self, observation, command, result, elapsed_s):
        self._observation = observation
        arrays = {
            name: observation[key][..., :3]
            for name, key in (("main", "frame"), ("wrist", "wrist_frame"))
            if key in observation
        }
        public = {
            key: value
            for key, value in observation.items()
            if key
            not in {
                "evaluation",
                "evaluation_observed_s",
                "frame",
                "wrist_frame",
                "depth_frame",
                "wrist_depth_frame",
            }
        }
        public["environment_status"] = public.pop("status")
        public["control_metadata"] = {
            key: value
            for key, value in self.env.metadata.items()
            if key not in {"difficulty", "time_scale"}
        }
        public["depth_available"] = {
            "main": "depth_frame" in observation,
            "wrist": "wrist_depth_frame" in observation,
        }
        images = [iio.imwrite("<bytes>", frame, extension=".png") for frame in arrays.values()]
        status = observation["status"]
        terminated = status["success"] or (
            self.env.metadata.get("finish_waits_for_task", False)
            and not status["active"]
            and status["valid"]
            and status["outcome"] == "failure"
        )
        with self.state.record_step(
            state=public,
            terminated=terminated,
            truncated=not status["active"] and not terminated,
            command=command,
            result=result,
            elapsed_s=elapsed_s,
        ) as index:
            for name, frame in arrays.items():
                self.state.save(f"{name}.png", frame, step=index)
            for name, key in (("main", "depth_frame"), ("wrist", "wrist_depth_frame")):
                if key in observation:
                    self.state.save(f"{name}-depth.npy", observation[key], step=index)
        return ToolResult(
            data={**public, **result, "step": index, "image_order": list(arrays)}, images=images
        )

    def get_env_state(self, *, command, result, elapsed_s):
        return self._capture(self.env.observe(), command, result, elapsed_s)

    def solved(self):
        observation = self.env.finish()
        return observation["status"]["success"]

    def evaluation_metrics(self, *, success):
        # Preserve the native validity/outcome even if the model never calls finish.
        terminal = self.env.finish()
        final = self.env.wait_for_final_evaluation(terminal)
        observation = final if final is not None else terminal
        return {
            "native_evaluation": final.get("evaluation") if final is not None else None,
            "drain_observed_s": final.get("evaluation_observed_s") if final is not None else None,
            "manual_intervention": bool(getattr(self, "direct_verdict_requested", False)),
            "environment_status": dict(observation["status"]),
            "episode_id": observation["episode_id"],
            "sim_time_s": observation["sim_time_s"],
        }

    def close(self):
        super().close()
        observation = self.env.finish()
        if not observation["status"]["active"]:
            from robots.rbench.trace_compat import finalize_capture

            finalize_capture(self.state)
