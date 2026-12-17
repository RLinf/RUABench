"""Public visual observations and geometric primitives using official RPent tools."""

import math
import sys
from dataclasses import replace
from functools import partial
from typing import Literal

from robots._ruabench_common.environment.env_client import RecoverableActionError
from robots._ruabench_common.tools.observations import RecordedObservations
from robots._ruabench_common.tools.perception import pixel_to_base
from rpent.session import EnvState
from rpent.tools import ToolResult, iter_tools, tool
from rpent.tools.toolkit import Toolkit


def _primary_wrist_key(mapping, primary=None):
    for candidate in (primary, "wrist"):
        if candidate is not None and candidate in mapping:
            return candidate
    return next((name for name in mapping if name != "external"), None)


def _adapt_declaration(declaration, override):
    if not override:
        return declaration
    exclude = tuple(override.get("exclude", ()))
    if exclude:
        bound_handler = declaration.handler
        raw_func = getattr(bound_handler, "__func__", bound_handler)
        declaration = tool(
            raw_func,
            name=declaration.name,
            readonly=declaration.readonly,
            requires_action_model=declaration.requires_action_model,
            exclude=exclude,
        ).with_handler(bound_handler)
    if "description" in override:
        declaration = replace(declaration, description=override["description"])
    return declaration


class BaseRUABenchToolkit(Toolkit):
    observations_class = RecordedObservations

    def __init__(
        self,
        *,
        env,
        dashboard_events,
        memory,
        output_dir,
        primitive_class,
        disabled_primitives=(),
        tool_overrides=None,
    ):
        super().__init__(
            dashboard_events=dashboard_events, state=EnvState(output_dir), memory=memory
        )
        self.env = env
        self._finish_failed = False
        self._closed = False
        self.primitives = primitive_class(env, self.raise_if_cancelled)
        self.recorded = self.observations_class(self.state)
        overrides = tool_overrides or {}
        for component in (self.primitives, self.recorded, self):
            for declaration in iter_tools(component):
                if component is self.primitives and declaration.name in disabled_primitives:
                    continue
                declaration = _adapt_declaration(declaration, overrides.get(declaration.name))
                if component is self.primitives:
                    declaration = declaration.with_handler(
                        partial(self._execute_primitive, declaration)
                    )
                if declaration.readonly and self.env.metadata.get("mode") == "realtime":
                    declaration = declaration.with_handler(
                        partial(self._execute_readonly, declaration)
                    )
                self.add_tool(declaration, replace=declaration.name == "finish")
        # Start the episode before Planner.solve(), including its first inference latency.
        self._capture(
            self.env.observe(), {"action": "initial_observation"}, {}, 0.0, include_images=False
        )

    def _execute_readonly(self, handler, **kwargs):
        # In realtime the episode can end while the planner reads a cached frame.
        status = self._observation["status"]
        if status["active"]:
            # RPent admits concurrent readers. Do not open a recording step or
            # fetch a new RGB-D frame from a read-only call.
            status = self.env.motion_state()["status"]
        if not status["active"]:
            return ToolResult(
                data={
                    "error": f"Episode ended ({status['outcome']}). Call finish.",
                    "episode_ended": True,
                    "environment_status": status,
                }
            )
        return handler(**kwargs)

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
        observation = self._end_episode()
        return ToolResult(
            data={
                "_finish": True,
                "status": status,
                "summary": summary,
                "environment_status": observation["status"],
            }
        )

    def _capture(self, observation, command, result, elapsed_s, *, include_images=True):
        self._observation = observation
        primary_wrist = self.env.metadata.get("primary_wrist_camera")
        frames = observation.get("frames") or {}
        arrays = {}
        if "external" in frames:
            arrays["main"] = frames["external"][..., :3]
        named_wrist = {name: image for name, image in frames.items() if name != "external"}
        wrist_key = _primary_wrist_key(frames, primary_wrist)
        if len(named_wrist) > 1:
            arrays.update((name, image[..., :3]) for name, image in sorted(named_wrist.items()))
        elif wrist_key is not None:
            arrays["wrist"] = frames[wrist_key][..., :3]
        depth_frames = observation.get("depth_frames") or {}
        depths = {}
        if "external" in depth_frames:
            depths["main"] = depth_frames["external"]
        depth_wrist_key = _primary_wrist_key(depth_frames, primary_wrist)
        if depth_wrist_key is not None:
            depths["wrist"] = depth_frames[depth_wrist_key]
        for name, depth in depth_frames.items():
            if name != "external":
                depths[name] = depth
        public = {
            key: value
            for key, value in observation.items()
            if key
            not in {
                "evaluation",
                "evaluation_observed_s",
                "frames",
                "depth_frames",
            }
        }
        robots_in_obs = public.get("robots")
        if isinstance(robots_in_obs, dict) and robots_in_obs:
            primary_robot_id = self.env.metadata.get("robot_id")
            if primary_robot_id not in robots_in_obs:
                primary_robot_id = next(iter(robots_in_obs))
            primary_arm = robots_in_obs[primary_robot_id]
            public.setdefault("robot_id", primary_arm.get("robot_id", primary_robot_id))
            if "joint_names" in primary_arm:
                public.setdefault("joint_names", primary_arm["joint_names"])
            if "positions" in primary_arm:
                public.setdefault("positions", primary_arm["positions"])
            if "state" in primary_arm:
                public.setdefault("robot_state", primary_arm["state"])
            if len(robots_in_obs) <= 1:
                public.pop("robots", None)
        public["environment_status"] = public.pop("status")
        public["control_metadata"] = {
            key: value
            for key, value in self.env.metadata.items()
            if key not in {"difficulty", "time_scale"}
        }
        public["depth_available"] = {name: name in depths for name in {"main", "wrist", *arrays}}
        public["image_order"] = list(arrays)
        status = observation["status"]
        terminated = status["success"] or (
            self.env.metadata.get("finish_waits_for_task", False)
            and not status["active"]
            and status["valid"]
            and status["outcome"] == "failure"
        )
        images = []
        with self.state.record_step(
            state=public,
            terminated=terminated,
            truncated=not status["active"] and not terminated,
            command=command,
            result=result,
            elapsed_s=elapsed_s,
        ) as index:
            for name, frame in arrays.items():
                path = f"{name}.png"
                self.state.save(path, frame, step=index)
                if include_images:
                    images.append(self.state.load_bytes(path, step=index))
            if "wrist" not in arrays and wrist_key is not None:
                self.state.save("wrist.png", frames[wrist_key][..., :3], step=index)
            for name, depth in depths.items():
                self.state.save(f"{name}-depth.npy", depth, step=index)
        return ToolResult(
            data={**public, **result, "step": index, "image_order": list(arrays)}, images=images
        )

    def get_env_state(self, *, command, result, elapsed_s):
        return self._capture(self.env.observe(), command, result, elapsed_s)

    def _end_episode(self, *, abort=False):
        latest = self.env.last_obs
        if latest is not None and not latest["status"]["active"]:
            self._observation = latest
        if not self._observation["status"]["active"]:
            return self._observation
        if abort or self._finish_failed:
            # The server only aborts active episodes. A concurrent terminal
            # transition returns its real verdict instead.
            self._observation = self.env.close()
        else:
            try:
                self._observation = self.env.finish()
            except Exception:
                self._finish_failed = True
                raise
        return self._observation

    def _final_observation(self):
        # RPent calls solved/metrics in finally, even after a planner failure.
        if not self._observation["status"]["active"]:
            return self._observation
        task = self.state.get_task()
        aborted = sys.exc_info()[1] is not None or (
            task is not None and task.status in {"failed", "cancelled"}
        )
        if not aborted and task is not None and task.status == "running":
            requests = self.state.planner_records()
            aborted = bool(requests and requests[-1].status in {"failed", "cancelled"})
        return self._end_episode(abort=aborted)

    def solved(self):
        return self._final_observation()["status"]["success"]

    def evaluation_metrics(self, *, success):
        # Preserve the native validity/outcome even if the model never calls finish.
        terminal = self.env.last_obs
        if terminal is None or terminal["status"]["active"]:
            terminal = self._final_observation()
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
        if self._closed:
            return
        super().close()
        observation = self._end_episode(abort=True)
        if not observation["status"]["active"]:
            from robots._ruabench_common.trace_compat import finalize_capture

            finalize_capture(self.state)
            self._closed = True


class BaseRUABenchPyRuaToolkit(BaseRUABenchToolkit):
    """Persist RGB-D steps, attaching images only to explicit observations."""

    def get_env_state(self, *, command, result, elapsed_s):
        observe = command["action"] == "observe"
        captured = self._capture(
            self.env.observe(), command, result, elapsed_s, include_images=observe
        )
        if observe:
            return captured
        return ToolResult(data=self._primitive_payload(captured.data, command, result))

    def _primitive_payload(self, data, command, result):
        return {
            **result,
            "step": data["step"],
            "sim_time_s": data["sim_time_s"],
            "robot_state": data["robot_state"],
            "environment_status": data["environment_status"],
        }
