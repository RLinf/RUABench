"""Client requests serviced by the physics owner in realtime or offline mode.

Realtime never waits for client reasoning. Offline advances only requested
motion/wait intervals and pauses during reasoning and IK. After the controller
finishes, offline physics advances to the native task verdict or step budget.
"""

import copy
import math
import os
import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

import numpy as np

from ruabench.core.clock import action_chunk_duration_s, difficulty_metadata, scale_wall_timeout
from ruabench.core.language import episode_instruction
from ruabench.core.resources import RenderSlot, simulation_worker_scope
from ruabench.core.types import (
    EEGoal,
    JointTrajectory,
    Pose,
    clamp_measured_positions,
    ordered_positions,
)
from ruabench.env.planner.sharpa import DualSharpaMotion, MotionConflict, SharpaArm
from ruabench.runner.recording.eval_layout import trial_task_id
from ruabench.runner.recording.reporting import collider_metadata

_DEFAULT_TIMEOUT = object()
_REQUEST_TIMEOUT_S = 120.0


def _default_startup_timeout_s() -> float:
    raw = os.environ.get("RUABENCH_COLLECTION_STARTUP_TIMEOUT_S", "").strip()
    if raw:
        try:
            value = float(raw)
            if math.isfinite(value) and value > 0:
                return value
        except ValueError:
            pass
    return 600.0


@dataclass
class Request:
    method: str
    payload: dict
    done: threading.Event = field(default_factory=threading.Event)
    result: object = None
    error: Exception | None = None
    completion_step: int | None = None
    wait_started_sim_s: float | None = None
    action_result: dict | None = None

    def resolve(self, result=None, error=None):
        if self.wait_started_sim_s is not None and result is not None:
            result["waited_s"] = result["sim_time_s"] - self.wait_started_sim_s
        self.result, self.error = result, error
        self.done.set()


class InteractiveBridge:
    """One episode and one sequential client, with owner-controlled time semantics."""

    def __init__(self, *, plan_paths=False, env_id=0):
        self.env_id = env_id
        self.stop_group_on_close = True
        self.requests = queue.Queue(maxsize=16)
        self.ready = threading.Event()
        self.started = threading.Event()
        self.closed = threading.Event()
        self.metadata = None
        self.pending = None
        self._deferred_observation = None
        self.last_observation = None
        self._final_evaluation = None
        self.episode_start_s = None
        self.sequence = 0
        self.camera_calibration = {}
        self.plan_paths = plan_paths
        self.path_planner = None
        self.time_scale: float | None = 1.0
        self.policy_failure = False
        self.policy_error = None
        self._lock = threading.Lock()

    def get_metadata(self, timeout_s=None):
        wait_s = _default_startup_timeout_s() if timeout_s is None else timeout_s
        if not self.ready.wait(wait_s):
            raise TimeoutError("RUABench environment is not ready")
        if self.metadata is None:
            raise RuntimeError("RUABench failed before initialization")
        return copy.deepcopy(self.metadata)

    @staticmethod
    def _expected_sim_duration_s(method, payload, *, control_hz=None):
        if not isinstance(payload, dict):
            return 0.0
        if method == "wait":
            value = payload.get("seconds", 0.0)
            return (
                float(value)
                if not isinstance(value, (bool, np.bool_))
                and isinstance(value, (int, float, np.integer, np.floating))
                and math.isfinite(value)
                and value > 0
                else 0.0
            )
        if method == "gripper":
            value = payload.get("duration_s", 0.0)
            return (
                float(value)
                if not isinstance(value, (bool, np.bool_))
                and isinstance(value, (int, float, np.integer, np.floating))
                and math.isfinite(value)
                and value > 0
                else 0.0
            )
        if method == "execute":
            return action_chunk_duration_s(payload, control_hz=control_hz)
        return 0.0

    def _call_timeout_s(self, method, payload, timeout_s=_DEFAULT_TIMEOUT):
        if timeout_s is None:
            # An unbounded verdict wait still requires the owner to acknowledge the request.
            return _REQUEST_TIMEOUT_S
        if timeout_s is not _DEFAULT_TIMEOUT:
            return timeout_s
        return scale_wall_timeout(
            _REQUEST_TIMEOUT_S,
            self.time_scale,
            sim_duration_s=self._expected_sim_duration_s(
                method, payload, control_hz=(self.metadata or {}).get("control_hz")
            ),
            margin_s=30.0,
        )

    def call(self, method, payload=None, *, timeout_s=_DEFAULT_TIMEOUT):
        """Called only by client threads. A timeout aborts the episode, not retries."""
        if method not in {
            "observe",
            "motion_state",
            "plan_path",
            "execute",
            "gripper",
            "wait",
            "finish",
            "close",
        }:
            raise ValueError(f"unknown interactive operation: {method}")
        request = Request(method, copy.deepcopy(payload or {}))
        effective_timeout_s = self._call_timeout_s(method, request.payload, timeout_s)
        with self._lock:
            if request.payload.get("env_id", self.env_id) != self.env_id:
                raise ValueError("request belongs to a different environment")
            if (
                self.closed.is_set()
                and self.last_observation is not None
                and "episode_id" in request.payload
                and request.payload["episode_id"] != self.last_observation["episode_id"]
            ):
                raise ValueError("request belongs to a different episode")
            if self.closed.is_set():
                if method in {"observe", "finish", "close"} and self.last_observation is not None:
                    return copy.deepcopy(self.last_observation)
                if method == "motion_state" and self.last_observation is not None:
                    return self._motion_fields(self.last_observation)
                raise RuntimeError("RUABench episode is closed")
            self.requests.put_nowait(request)
            self.started.set()
        if not request.done.wait(effective_timeout_s):
            self.close("client request timed out; execution state is uncertain")
            raise TimeoutError("RUABench request timed out; do not retry the action")
        if request.error:
            raise request.error
        if method == "finish" and request.result is None:
            # The owner acknowledged the stop. A task budget is simulation time,
            # so it cannot bound the wall time needed to reach the native verdict.
            verdict_timeout_s = None if timeout_s is _DEFAULT_TIMEOUT else timeout_s
            if not self.closed.wait(verdict_timeout_s):
                self.close("client timed out waiting for the task verdict")
                raise TimeoutError("RUABench terminal observation timed out")
            if self.last_observation is None or self.last_observation["status"]["active"]:
                raise RuntimeError("RUABench closed before the task verdict")
            return copy.deepcopy(self.last_observation)
        return request.result

    def prepare_planners(self, run):
        """Warm up cuRobo while clients are still waiting for metadata."""
        if self.plan_paths and self.path_planner is None:
            with simulation_worker_scope(run):
                self.path_planner = InteractivePathPlanner(run, env_id=self.env_id)

    def prepare(self, run, *, wait_for_start=True):
        """Publish metadata after native initialization, before the timed episode."""
        slot = run.slots[self.env_id]
        self.prepare_planners(run)
        motion = getattr(self.path_planner, "dual_motion", None)
        if motion is not None:
            slot.actions.frame_error = motion.frame_error
        config = run.episode_configs[self.env_id] if hasattr(run, "episode_configs") else run.config
        camera = config.environment.camera
        for name in run.renderer.view_names:
            if name == "external":
                fov = slot.world.camera.camera_pose(camera.view)["vertical_fov_degrees"]
            elif name == "wrist":
                fov = camera.wrist.vertical_fov_degrees
            else:
                from ruabench.env.camera import CameraUtils

                fov = CameraUtils.wrist_mount(camera, name)["vertical_fov_degrees"]
            # Match Camera._camera_cfg's square pixels and centred pinhole aperture.
            focal = camera.height / (2 * math.tan(math.radians(fov) / 2))
            self.camera_calibration[name] = {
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
            }
        mode = str(getattr(run.config.run, "mode", "realtime"))
        difficulty = difficulty_metadata(
            mode=mode,
            time_scale=getattr(run.config.run, "time_scale", 1.0),
            preset=getattr(run.config.run, "difficulty", None),
        )
        self.time_scale = difficulty["time_scale"]
        self.metadata = {
            "protocol": "ruabench.interactive.v1",
            "env_id": self.env_id,
            "num_envs": len(run.slots),
            "clock_scope": "shared_process",
            "episode_id": slot.episode_id,
            "task_id": trial_task_id(config),
            "seed": slot.seed,
            "tactile_feedback": bool(
                getattr(config.environment.simulation, "tactile_feedback", False)
            ),
            "instruction": episode_instruction(slot.task),
            "robot_id": slot.world.robot.robot_id,
            "robot_base_pose": slot.world.robot.description()["base_pose"],
            "joint_names": list(slot.world.robot.joint_names),
            "gripper_max_width_m": slot.world.robot.gripper_max_width_m,
            "cameras": list(run.renderer.view_names),
            "control_hz": run.config.run.control_hz,
            "mode": mode,
            "difficulty": difficulty,
            **collider_metadata(getattr(slot, "config", None) or config),
            "finish_waits_for_task": True,
            "final_evaluation": True,
            "path_planning": self.plan_paths,
            "planning_obstacles": (
                "robot_self_peer_and_fixed_surfaces"
                if getattr(self.path_planner, "dual_motion", None) is not None
                else "robot_self_and_table_only"
                if self.plan_paths
                else None
            ),
        }
        protocol = (
            getattr(config, "layout_protocol", None)
            or getattr(run.config, "layout_protocol", None)
            or {}
        )
        if protocol.get("overlay") == "fr3_sharpa":
            self.metadata["layout_source_embodiment"] = "panda_gripper"
        robots = getattr(slot.world, "robots", {})
        if len(robots) > 1:
            self.metadata["arms"] = {
                name: {
                    "robot_id": robot.robot_id,
                    **(
                        {"robot_profile": robot.profile.name}
                        if getattr(robot, "profile", None) is not None
                        else {}
                    ),
                    "robot_base_pose": robot.description()["base_pose"],
                    "joint_names": list(robot.joint_names),
                    "joint_limits_rad": getattr(robot, "joint_limits", None),
                    "hand_joint_names": list(getattr(robot, "hand_joint_names", ())),
                    "hand_joint_limits_rad": getattr(robot, "hand_joint_limits", ()),
                    "supports_gripper_width": getattr(robot, "supports_gripper_width", True),
                    "gripper_max_width_m": robot.gripper_max_width_m,
                }
                for name, robot in robots.items()
            }
            alias = getattr(run.renderer, "_view_alias", None)
            if alias is not None:
                self.metadata["primary_wrist_camera"] = alias("wrist")
        action_spec = self.metadata["action_spec"] = {
            "kinds": ["joint_abs", "joint_delta", "ee_abs", "ee_delta"],
            "joint_names": list(slot.world.robot.joint_names),
            "joint_limits_rad": getattr(slot.world.robot, "joint_limits", None),
            "joint_units": "rad",
            "ee_frame": "robot_base",
            "ee_rotation": "quaternion_wxyz",
            "gripper_width_m": [0.0, slot.world.robot.gripper_max_width_m],
            "duration_units": "seconds",
            "response": "native_observation",
            "reset": "evaluation_owner_only",
        }
        if not getattr(slot.world.robot, "supports_gripper_width", True):
            robot = slot.world.robot
            self.metadata.update(
                robot_profile=robot.profile.name,
                hand_joint_names=list(robot.hand_joint_names),
                hand_joint_units=robot.profile.hand_joint_units,
                hand_joint_limits=[list(pair) for pair in robot.hand_joint_limits],
                supports_gripper_width=False,
            )
            action_spec.pop("gripper_width_m")
            action_spec.update(
                hand_joint_names=list(robot.hand_joint_names),
                hand_joint_units=robot.profile.hand_joint_units,
                hand_joint_limits=[list(pair) for pair in robot.hand_joint_limits],
                supports_gripper_width=False,
            )
        if not action_spec.get("supports_gripper_width", True) or any(
            not arm["supports_gripper_width"] for arm in self.metadata.get("arms", {}).values()
        ):
            action_spec["kinds"].extend(("hand_abs", "hand_delta"))
        motion_config = getattr(getattr(run.config.environment, "robot", None), "motion", None)
        if motion_config is not None and motion_config.device is None:
            action_spec["kinds"] = [
                kind for kind in action_spec["kinds"] if not kind.startswith("ee")
            ]
        self.ready.set()
        # This is startup, not an episode pause. First observe/action starts the clock.
        while wait_for_start and not self.started.wait(0.05):
            if run.stop.is_set() or self.closed.is_set():
                run.stop.set()
                break

    def waiting_for_input(self, run):
        slot = run.slots[self.env_id]
        return (
            slot.active
            and not self.closed.is_set()
            and not getattr(slot, "action_source_stopped", False)
            and (self.pending is None or self.pending.method == "plan_path")
        )

    def _robot_snapshot(self, slot):
        # RPent plans in the same world frame as the cameras and robot base.
        # Policy workers without path planning retain their slot-local observations.
        return slot.world_state if self.plan_paths else slot.state

    def observation(self, run):
        physics_hz = run.config.environment.simulation.physics_hz
        now = run.steps / physics_hz
        # Offline callers must see the final action state even between regular
        # video capture ticks. Render that state without taking a physics step.
        if getattr(run, "_offline", False):
            run.renderer.drain(on_frame=run.record_frame)
            run.sync_render_frame()
            if run.frame_time < now - 1e-9:
                run.project_capture_visuals(1 / physics_hz)
                frame_processors = run.render_frame_processors()
                run.renderer.submit(
                    run.render_poses(),
                    now,
                    visuals=run.render_visuals(),
                    frame_processors=frame_processors,
                )
                run._mark_visuals_synced()
                # Extra observation frames are not extra fixed-rate video frames.
                run.renderer.drain()
                run.sync_render_frame()
        slot = run.slots[self.env_id]
        result = run.policy_observation(slot, now, robot_snapshot=self._robot_snapshot(slot))
        primary = (self.metadata or {}).get("primary_wrist_camera")
        result["frame_id"] = run.renderer.last["frame_id"]
        result["cameras"] = {
            name: {
                **calibration,
                "pose": run.renderer.last["cameras"][name]["poses"][slot.index],
                "frame_id": result["frame_id"],
                "sim_time_s": result["captured_sim_time_s"],
            }
            for name, calibration in self.camera_calibration.items()
        }
        if primary in result["cameras"]:
            result["cameras"].setdefault("wrist", result["cameras"][primary])
        result["status"] = self._status(slot)
        if not slot.active:
            self.episode_start_s = slot.metrics.start
            result["evaluation"] = run.reporter.episode_metrics(slot, slot.outcome)
        # Freeze arrays before crossing the owner-thread boundary.
        return copy.deepcopy(result)

    def service(self, run):
        """Bounded, nonblocking work called by the physics loop."""
        with self._lock:
            self._service(run)

    @staticmethod
    def _motion_fields(observation):
        result = {key: observation[key] for key in ("episode_id", "sim_time_s", "status")}
        if "robot_state" in observation:
            result["robot_state"] = observation["robot_state"]
        elif isinstance(observation.get("robots"), dict) and observation["robots"]:
            result["robot_state"] = next(iter(observation["robots"].values()))["state"]
        if "env_id" in observation:
            result["env_id"] = observation["env_id"]
        if "robots" in observation:
            result["robots"] = {
                name: {"state": robot["state"]} for name, robot in observation["robots"].items()
            }
        return copy.deepcopy(result)

    @staticmethod
    def _status(slot):
        status = {
            "active": slot.active,
            "outcome": slot.outcome,
            "valid": slot.valid,
            "success": not slot.active and slot.valid and slot.outcome == "success",
            "action_error": getattr(slot.actions, "error", None),
        }
        if getattr(slot, "infrastructure_reason", None):
            status["infrastructure_reason"] = slot.infrastructure_reason
        if (
            not slot.active
            and slot.valid
            and slot.outcome in {"success", "failure", "timeout"}
            and getattr(slot, "result", None) is not None
        ):
            status["score"] = slot.result.score
            status["score_breakdown"] = {
                k: v for k, v in slot.result.metrics.items() if k.startswith("score_")
            }
            status["subtasks"] = {
                k: v for k, v in slot.result.metrics.items() if k.startswith("subtask_")
            }
        return status

    def motion_state(self, run):
        """Public proprioception only; no renderer access and no hidden object state."""
        slot = run.slots[self.env_id]
        snapshot = self._robot_snapshot(slot)
        result = {
            "env_id": self.env_id,
            "episode_id": slot.episode_id,
            "sim_time_s": run.steps / run.config.environment.simulation.physics_hz,
            "robot_state": snapshot["robot"],
            "status": self._status(slot),
        }
        robots = snapshot.get("robots", {})
        if len(robots) > 1:
            result["robots"] = {name: {"state": state} for name, state in robots.items()}
        return self._motion_fields(result)

    @staticmethod
    def _fresh_observation_ready(run, slot):
        ready = getattr(run, "visual_observation_ready", None)
        return not slot.active or ready is None or ready()

    def _feedback(self, run, request):
        observation = (
            self.motion_state(run)
            if request.payload.get("feedback_only")
            else self.observation(run)
        )
        if request.action_result is not None:
            observation["action_result"] = request.action_result
        return observation

    def recover_action_error(self, run, slot):
        """Return a completed action rejection to its caller without ending the episode.

        Called on the physics owner after ActionController cancels the chunk and
        holds measured joints. Unknown failures remain terminal. Never retry a
        rejected target implicitly or clear an error without an awaiting caller.
        """
        with self._lock:
            if (
                self.closed.is_set()
                or self.pending is None
                or slot is not run.slots[self.env_id]
                or not slot.active
                or not slot.valid
                or getattr(slot.actions, "error_code", None)
                not in {"ik_no_solution", "motion_conflict"}
            ):
                return False
            request = self.pending
            request.action_result = {
                "success": False,
                "recoverable": True,
                "code": slot.actions.error_code,
                "error": slot.actions.error,
            }
            run.event(
                slot,
                type="interactive_action_recoverable_error",
                sim_time_s=slot.state["sim_time_s"],
                **request.action_result,
            )
            slot.actions.error = slot.actions.error_code = None
            request.completion_step = run.steps
            if request.payload.get("feedback_only") or self._fresh_observation_ready(run, slot):
                self.pending = None
                request.resolve(self._feedback(run, request))
            return True

    def _service(self, run):
        slot = run.slots[self.env_id]
        render_slot = getattr(self.path_planner, "render_slot", None)
        if render_slot is not None:
            render_slot.observe(run.renderer.pending)
        if self.closed.is_set():
            if slot.active:
                if self.policy_failure:
                    slot.metrics.method_failure = True
                    run.finish_slot(slot, "agent_error", False)
                elif self.policy_error is not None:
                    slot.infrastructure_error = self.policy_error
                    run.finish_slot(slot, "infrastructure_invalid", False)
                else:
                    run.finish_slot(slot, "client_aborted")
                if not self.stop_group_on_close:
                    self.last_observation = self.observation(run)
            if self.stop_group_on_close:
                run.stop.set()
            return
        if self.pending is not None and self.pending.method == "plan_path":
            request = self.pending
            if not slot.active:
                self.pending = None
                request.resolve(
                    {
                        **self.motion_state(run),
                        "plan": {"status": "Interrupted", "error": "episode ended during planning"},
                    }
                )
            else:
                reply = self.path_planner.poll()
                if reply is not None:
                    self.pending = None
                    trajectory = reply.pop("trajectory", None)
                    run.event(
                        slot,
                        type="interactive_path_planned",
                        sim_time_s=slot.state["sim_time_s"],
                        plan_status=reply["status"],
                        trajectory=trajectory,
                    )
                    request.resolve({**self.motion_state(run), "plan": reply})
                elif time.monotonic() - self.planning_started > 110:
                    # A timed-out GPU solve cannot be safely reused for another request.
                    self.pending = None
                    request.resolve(error=TimeoutError("interactive path planner timed out"))
                    run.finish_slot(slot, "infrastructure_invalid", False)
                    self.closed.set()
                    run.stop.set()
        if self._deferred_observation is not None and self._fresh_observation_ready(run, slot):
            request, self._deferred_observation = self._deferred_observation, None
            request.resolve(self.observation(run))
        if (
            self.pending is not None
            and self.pending.method != "plan_path"
            and (
                self.pending.payload.get("feedback_only")
                or self._fresh_observation_ready(run, slot)
            )
            and (
                not slot.active
                or slot.actions.error
                or (
                    run.steps >= self.pending.completion_step
                    if self.pending.completion_step is not None
                    else slot.actions.ready_for_observation
                )
            )
        ):
            pending, self.pending = self.pending, None
            pending.resolve(self._feedback(run, pending))
        for _ in range(8):
            try:
                request = self.requests.get_nowait()
            except queue.Empty:
                return
            try:
                if request.payload.get("env_id", self.env_id) != self.env_id:
                    raise ValueError("request belongs to a different environment")
                if (
                    "episode_id" in request.payload
                    and request.payload["episode_id"] != slot.episode_id
                ):
                    raise ValueError("request belongs to a different episode")
                if request.method == "observe":
                    if self._fresh_observation_ready(run, slot):
                        request.resolve(self.observation(run))
                    elif self._deferred_observation is not None:
                        raise ValueError("an observation request is already pending")
                    else:
                        self._deferred_observation = request
                elif request.method == "motion_state":
                    request.resolve(self.motion_state(run))
                elif request.method == "close":
                    if slot.active:
                        run.finish_slot(slot, "client_aborted")
                    request.resolve(self.observation(run))
                elif request.method == "finish":
                    wait_for_terminal = request.payload.get("wait_for_terminal", True)
                    if not isinstance(wait_for_terminal, bool):
                        raise ValueError("wait_for_terminal must be a boolean")
                    if slot.active:
                        run.stop_action_source(slot)
                        if self.pending is not None:
                            self.pending.resolve(error=RuntimeError("action source stopped"))
                            self.pending = None
                        if wait_for_terminal:
                            request.resolve()
                        else:
                            request.resolve(self.motion_state(run))
                    else:
                        request.resolve(self.observation(run))
                else:
                    if not slot.active:
                        raise ValueError("episode has ended")
                    if getattr(slot, "action_source_stopped", False):
                        raise ValueError("action source stopped")
                    if self.pending is not None:
                        raise ValueError("an action is already executing")
                    payload = request.payload
                    if payload.get("episode_id") != slot.episode_id:
                        raise ValueError("action belongs to a different episode")
                    if request.method == "plan_path":
                        if self.path_planner is None:
                            raise ValueError("path planning is not enabled")
                        arm_id = payload.get("arm_id")
                        plan_state = slot.world_state
                        metadata = self.metadata or {}
                        if metadata.get("arms"):
                            if arm_id not in metadata["arms"]:
                                raise ValueError(
                                    "dual-arm path planning requires a configured arm_id"
                                )
                            from ruabench.core.state import for_arm

                            plan_state = for_arm(slot.world_state, arm_id)
                        elif arm_id is not None and arm_id != metadata.get("robot_id"):
                            raise ValueError("path planner arm_id does not match the robot")
                        if metadata.get("arms"):
                            self.path_planner.submit(
                                self.sequence, payload, plan_state, arm_id=arm_id
                            )
                        else:
                            self.path_planner.submit(self.sequence, payload, plan_state)
                        self.sequence += 1
                        self.planning_started = time.monotonic()
                        self.pending = request
                        run.event(
                            slot,
                            type="interactive_path_submitted",
                            sim_time_s=slot.state["sim_time_s"],
                            xyz=payload["xyz"],
                            quaternion=payload["quaternion"],
                            **({"arm_id": arm_id} if arm_id is not None else {}),
                        )
                        continue
                    if request.method == "wait":
                        seconds = payload.get("seconds")
                        if (
                            isinstance(seconds, (bool, np.bool_))
                            or not isinstance(seconds, (int, float, np.integer, np.floating))
                            or not math.isfinite(seconds)
                            or not 0 <= seconds <= 30
                        ):
                            raise ValueError("wait must be finite and between 0 and 30 seconds")
                        if (self.metadata or {}).get("tactile_feedback"):
                            for robot in slot.world.robots.values():
                                robot.reset_tactile_peaks()
                        hz = run.config.environment.simulation.physics_hz
                        request.wait_started_sim_s = run.steps / hz
                        request.completion_step = run.steps + math.ceil(seconds * hz)
                        self.pending = request
                        run.event(
                            slot,
                            type="interactive_wait_submitted",
                            seconds=seconds,
                            sim_time_s=slot.state["sim_time_s"],
                        )
                        continue
                    if request.method == "gripper":
                        robot = slot.world.robot
                        robots = getattr(slot.world, "robots", {})
                        arm_id = payload.get("arm_id")
                        multi_arm = len(robots) > 1
                        if multi_arm:
                            if not isinstance(arm_id, str) or arm_id not in robots:
                                raise ValueError(
                                    "dual-arm gripper commands require a configured arm_id"
                                )
                            robot = robots[arm_id]
                        elif arm_id is not None and arm_id != robot.robot_id:
                            raise ValueError("gripper arm_id does not match the configured robot")
                        if not getattr(robot, "supports_gripper_width", True):
                            raise ValueError("the selected arm does not support gripper width")
                        # Hold the measured arm within the same stop tolerance as action starts.
                        hold = clamp_measured_positions(
                            robot.arm_positions(), robot.joint_limits, tolerance=0.001
                        )
                        chunk = {
                            "actions": [
                                {
                                    "robot_id": robot.robot_id,
                                    "kind": "joint_abs",
                                    "values": list(hold),
                                    "joint_names": list(robot.joint_names),
                                    "duration_s": payload["duration_s"],
                                    "gripper_width_m": payload["width_m"],
                                }
                            ]
                        }
                        payload = {"arms": {arm_id: chunk}} if multi_arm else chunk
                    key = f"interactive:{self.sequence}"
                    action_payload = {
                        name: value
                        for name, value in payload.items()
                        if name
                        not in {"env_id", "episode_id", "observed_sim_time_s", "feedback_only"}
                    }
                    motion = getattr(self.path_planner, "dual_motion", None)
                    if motion is not None:
                        check = (
                            partial(motion.check_plan, plans=action_payload.pop("planned_paths"))
                            if "planned_paths" in action_payload
                            else motion.check_reach
                        )
                        try:
                            slot.actions.accept_chunk(
                                action_payload,
                                slot.world_state,
                                chunk_id=key,
                                validate_motion=check,
                            )
                        except MotionConflict as exc:
                            request.action_result = {
                                "success": False,
                                "recoverable": True,
                                "code": exc.code,
                                "error": str(exc),
                            }
                            run.event(
                                slot,
                                type="interactive_motion_rejected",
                                sim_time_s=slot.state["sim_time_s"],
                                **request.action_result,
                            )
                            request.resolve(self._feedback(run, request))
                            continue
                    else:
                        slot.actions.accept_chunk(action_payload, slot.world_state, chunk_id=key)
                    if (self.metadata or {}).get("tactile_feedback"):
                        for robot in slot.world.robots.values():
                            robot.reset_tactile_peaks()
                    self.sequence += 1
                    self.pending = request
                    run.event(
                        slot,
                        type="interactive_action_submitted",
                        command_id=key,
                        observed_sim_time_s=request.payload.get("observed_sim_time_s"),
                        sim_time_s=slot.state["sim_time_s"],
                    )
            except (ValueError, TypeError, KeyError) as exc:
                request.resolve(error=exc)
            except Exception as exc:
                request.resolve(error=exc)
                raise

    def finish(self, run):
        """Retain a public terminal observation and release all blocked clients."""
        try:
            if (
                self.env_id < len(run.slots)
                and run.slots[self.env_id].actions is not None
                and run.renderer is not None
                and run.renderer.last is not None
            ):
                self.last_observation = self.observation(run)
        finally:
            self.close("episode ended")

    def publish_final_evaluation(self, slot, record):
        """Expose the archived verdict once episode cleanup can no longer change it."""
        status = self._status(slot)
        with self._lock:
            self.episode_start_s = slot.metrics.start
            self._final_evaluation = {
                "episode_id": slot.episode_id,
                "status": status,
                "sim_time_s": slot.terminal_state.get("sim_time_s", 0.0),
                "evaluation": record,
            }
            if (
                self.last_observation is not None
                and self.last_observation["episode_id"] == slot.episode_id
            ):
                self.last_observation.update(status=status, evaluation=record)

    def final_evaluation(self, episode_id):
        """Read the final record without queueing a command on the physics owner."""
        with self._lock:
            if self.metadata is not None and self.metadata["episode_id"] != episode_id:
                raise ValueError("request belongs to a different episode")
            record = self._final_evaluation
            if record is not None and record["episode_id"] != episode_id:
                raise ValueError("request belongs to a different episode")
            return copy.deepcopy(record)

    def close(self, reason="environment closed"):
        with self._lock:
            self.closed.set()
            self.ready.set()
            self.started.set()
            if self._deferred_observation is not None:
                request, self._deferred_observation = self._deferred_observation, None
                if self.last_observation is not None:
                    request.resolve(copy.deepcopy(self.last_observation))
                else:
                    request.resolve(error=RuntimeError(reason))
            if self.pending is not None:
                request, self.pending = self.pending, None
                if self.last_observation is not None:
                    request.resolve(
                        self._motion_fields(self.last_observation)
                        if request.payload.get("feedback_only")
                        else copy.deepcopy(self.last_observation)
                    )
                else:
                    request.resolve(error=RuntimeError(reason))
            while True:
                try:
                    request = self.requests.get_nowait()
                except queue.Empty:
                    break
                if (
                    request.method in {"observe", "motion_state", "finish"}
                    and self.last_observation is not None
                ):
                    request.resolve(
                        self._motion_fields(self.last_observation)
                        if request.method == "motion_state"
                        else copy.deepcopy(self.last_observation)
                    )
                else:
                    request.resolve(error=RuntimeError(reason))


class InteractiveBridgeGroup:
    """Route the Agent/VLA API to independent per-environment request state.

    Physics is shared: offline waits at a barrier while any active client reasons.
    Use separate owner processes for independently advancing environment clocks.
    """

    def __init__(self, count, *, plan_paths=False):
        if (
            isinstance(count, (bool, np.bool_))
            or not isinstance(count, (int, np.integer))
            or count < 1
        ):
            raise ValueError("environment count must be positive")
        self.bridges = tuple(
            InteractiveBridge(env_id=i, plan_paths=plan_paths) for i in range(count)
        )
        for bridge in self.bridges:
            bridge.stop_group_on_close = False

    def select(self, env_id=None):
        if env_id is None and len(self.bridges) == 1:
            env_id = 0
        if (
            isinstance(env_id, (bool, np.bool_))
            or not isinstance(env_id, (int, np.integer))
            or not 0 <= env_id < len(self.bridges)
        ):
            raise ValueError("a valid env_id is required")
        return self.bridges[env_id]

    def get_metadata(self, timeout_s=None, *, env_id=None):
        return self.select(env_id).get_metadata(timeout_s)

    def call(self, method, payload=None, *, env_id=None, timeout_s=_DEFAULT_TIMEOUT):
        payload = dict(payload or {})
        selected = payload.get("env_id", env_id)
        if env_id is not None and selected != env_id:
            raise ValueError("conflicting env_id values")
        return self.select(selected).call(method, payload, timeout_s=timeout_s)

    def prepare_planners(self, run):
        if len(run.slots) != len(self.bridges):
            raise ValueError("bridge count does not match environments")
        for bridge in self.bridges:
            bridge.prepare_planners(run)

    def prepare(self, run):
        self.prepare_planners(run)
        for bridge in self.bridges:
            bridge.prepare(run, wait_for_start=False)
        # Publish every metadata record before waiting for any client to start.
        while not all(b.started.is_set() for b in self.bridges):
            if run.stop.wait(0.01):
                break

    def service(self, run):
        for bridge in self.bridges:
            bridge.service(run)
            slot = run.slots[bridge.env_id]
            if not slot.active and not bridge.closed.is_set():
                bridge.finish(run)

    def waiting_for_input(self, run):
        return any(bridge.waiting_for_input(run) for bridge in self.bridges)

    def recover_action_error(self, run, slot):
        return self.select(slot.index).recover_action_error(run, slot)

    def finish(self, run):
        for bridge in self.bridges:
            if not bridge.closed.is_set():
                bridge.finish(run)

    def close(self, reason="environment group closed", *, env_id=None):
        targets = self.bridges if env_id is None else (self.select(env_id),)
        for bridge in targets:
            bridge.close(reason)


def shared_render_device(run):
    """Match physical device identities even when each process sees cuda:0."""
    if run.config.run.mode != "realtime" or run.renderer is None:
        return None
    roles = run.device_roles or {}
    uuid = roles.get("planner", {}).get("cuda_uuid")
    if (
        uuid
        and uuid == roles.get("renderer", {}).get("cuda_uuid")
        and len(run.renderer.view_names) >= 3
        and hasattr(run.renderer, "pending")
    ):
        return uuid
    return None


class InteractivePathPlanner:
    """Reuse a single native process planner across all configured arms."""

    def __init__(self, run, *, env_id=0, arm_id=None):
        settings = run.config.environment.robot
        slot = run.slots[env_id]
        configured = getattr(slot.world, "robots", None)
        if arm_id is not None:
            robots = {arm_id: slot.world.robots[arm_id]}
            primary = slot.world.robots[arm_id]
            primary_arm = arm_id
        elif configured and len(configured) > 1:
            robots = dict(configured)
            primary = slot.world.robot
            primary_arm = next(
                (name for name, item in robots.items() if item is primary),
                next(iter(robots)),
            )
            primary = robots[primary_arm]
        else:
            primary = slot.world.robot
            robots = {getattr(primary, "robot_id", "default"): primary}
            primary_arm = None

        if settings.motion.device is None or any(
            not item.description().get("planner_model") for item in robots.values()
        ):
            raise ValueError("path planning is disabled; use --enable-planner to enable it")
        from omegaconf import OmegaConf
        from pxr import Usd, UsdGeom

        from ruabench.env.planner.curobo import ProcessPlanner

        self.robot = primary
        self.robots = robots
        self._active_robot = primary
        loader = slot.world.scene.loader
        table_path = loader.data["roles"]["table_slab"]["bodies"]["root"]
        table = slot.world.sim.stage.GetPrimAtPath(table_path)
        bounds = (
            UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            .ComputeWorldBound(table)
            .ComputeAlignedRange()
        )
        if any(v <= 0 for v in bounds.GetSize()):
            raise ValueError("interactive planner requires a nonempty table slab")
        boxes = {"table": (np.array(bounds.GetMin()), np.array(bounds.GetMax()))}
        self.dual_motion = None
        profiles = {getattr(getattr(r, "profile", None), "name", "") for r in robots.values()}
        if profiles == {"arx5_sharpa_left", "arx5_sharpa_right"}:
            from ruabench.env.planner.curobo import planner_model_config

            # Include the raised, fixed work surface when present. Dynamic
            # task entities and their poses remain outside interactive planning.
            top = slot.world.scene.objects.get("worktop")
            if top is not None and top.spec.role == "static":
                prim = slot.world.sim.stage.GetPrimAtPath(top.prim_path)
                box = (
                    UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
                    .ComputeWorldBound(prim)
                    .ComputeAlignedRange()
                )
                boxes["worktop"] = np.array(box.GetMin()), np.array(box.GetMax())
            arms = {}
            for name, arm in robots.items():
                model = planner_model_config(arm.description()["planner_model"])
                arms[name] = SharpaArm(arm, model["robot_cfg"]["kinematics"])
                arms[name].load_collision_meshes(slot.world.sim.stage)
            self.dual_motion = DualSharpaMotion(arms, boxes, settings.motion.max_start_error_rad)
        self.worlds = {}
        for item in self.robots.values():
            base = Pose(**item.description()["base_pose"])
            cuboids = {}
            for name, (low, high) in boxes.items():
                pose = Pose(tuple((low + high) / 2)).relative_to(base)
                cuboids[name] = {
                    "dims": (high - low).tolist(),
                    "pose": [*pose.position_m, *pose.orientation_wxyz],
                }
            self.worlds[item.robot_id] = {"cuboid": cuboids}
        self.world = self.worlds[self.robot.robot_id]
        output = Path(slot.output) / "interactive-planner"
        if arm_id is not None:
            output /= arm_id
        output.mkdir(parents=True, exist_ok=True)
        config = OmegaConf.to_container(run.config.environment.robot.motion, resolve=True)
        # Match the inspected RoboDojo planner's search budgets, not its robot model.
        # Check both arms on the actual synchronized path at dispatch. A frozen
        # peer in each independent solve cannot represent a simultaneous move.
        config.update(
            ik_seeds=32,
            trajectory_seeds=4,
            max_attempts=5,
            pose_position_tolerance_m=0.001,
            pose_orientation_tolerance_rad=0.02,
            attachment_spheres=16,
            _peer_collision_reserve=False,
            nearby_ik=True,
        )
        self.render_slot = None
        if self.dual_motion is not None:
            config["_fixed_cuboids"] = True
            device = shared_render_device(run)
            if device is not None:
                self.render_slot = run.session.own(RenderSlot(device))
                # The lazy action IK worker and the path planner have separate
                # compiler temp directories. Both must use the renderer's lock.
                slot.sharpa_render_dir = str(self.render_slot.directory)
                config.update(
                    _shared_render_gpu=True,
                    _render_view_count=len(run.renderer.view_names),
                    _sharpa_render_dir=slot.sharpa_render_dir,
                )
        descriptions = [item.description() for item in self.robots.values()]
        self.worker = run.session.own(
            ProcessPlanner(
                config,
                self.robot.description(),
                output,
                parallel=True,
                robots=descriptions,
            )
        )
        if primary_arm is not None:
            from ruabench.core.state import for_arm

            init_state = for_arm(slot.world_state, primary_arm)
        else:
            init_state = slot.world_state
        self.worker.start(self.scene(init_state, robot=self.robot), self.robot.arm_positions())
        if run.resource_meter is not None:
            run.resource_meter.pids.add(self.worker.process.pid)

    def _resolve_robot(self, arm_id=None):
        if arm_id is None:
            return self.robot
        robots = getattr(self, "robots", None)
        if robots and arm_id in robots:
            return robots[arm_id]
        if arm_id == self.robot.robot_id:
            return self.robot
        raise ValueError(f"unknown arm_id for path planning: {arm_id!r}")

    # Under opt-in tactile-compliant grasping, passive PhysX finger stops can deflect a few
    # hundredths of a radian during contact. Clamping that deflection when building cuRobo's
    # locked collision state keeps the arm able to retreat/replan without relaxing commanded
    # joint limits or changing default (non-tactile) validation.
    HAND_CONTACT_CLAMP_TOLERANCE_RAD = 0.08
    FR3_SHARPA_CONTACT_CLAMP_TOLERANCE_RAD = 0.35

    def _planning_locked_positions(self, target, state):
        if (
            not getattr(target, "supports_gripper_width", True)
            and getattr(target, "_tactile_sensor", None) is not None
        ):
            hand_ids = getattr(target, "hand_ids", None)
            if hand_ids is not None and "robot" in state and "joint_pos" in state["robot"]:
                values = tuple(state["robot"]["joint_pos"][i] for i in hand_ids)
                clamped = clamp_measured_positions(
                    values,
                    target.hand_joint_limits,
                    tolerance=(
                        self.FR3_SHARPA_CONTACT_CLAMP_TOLERANCE_RAD
                        if (
                            "sharpa" in str(getattr(getattr(target, "profile", None), "name", ""))
                            or str(getattr(target, "tool_frame", "")).endswith("_C_MC")
                        )
                        else self.HAND_CONTACT_CLAMP_TOLERANCE_RAD
                    ),
                )
                return dict(zip(target.hand_joint_names, clamped))
        return target.planning_locked_positions(state)

    def scene(self, state, *, robot=None):
        target = self.robot if robot is None else robot
        worlds = getattr(self, "worlds", None)
        world = worlds[target.robot_id] if worlds and target.robot_id in worlds else self.world
        return {
            "world": world,
            "obstacle_entities": {
                "table": "fixture:table_slab",
                **({"worktop": "fixture:worktop"} if "worktop" in world.get("cuboid", {}) else {}),
            },
            "permissions": [],
            "attachment": None,
            "sim_time_s": state["sim_time_s"],
            "locked_joints": self._planning_locked_positions(target, state),
        }

    def submit(self, command_id, payload, state, *, arm_id=None):
        robot = self._resolve_robot(arm_id)
        self._active_robot = robot
        pose = Pose(tuple(payload["xyz"]), tuple(payload["quaternion"]))
        arm_state = (
            ((state.get("robots") or {}).get(robot.robot_id) or state.get("robot") or {})
            if isinstance(state, dict)
            else {}
        )
        cur_pos = arm_state.get("hand_position")
        dist_m = (
            sum((float(pose.position_m[k]) - float(cur_pos[k])) ** 2 for k in range(3)) ** 0.5
            if cur_pos is not None and len(cur_pos) == 3
            else None
        )
        scene = self.scene(state, robot=robot)
        if dist_m is not None and dist_m > 0.03:
            goal = EEGoal(
                robot.robot_id,
                pose,
                tool_frame=robot.tool_frame,
                path_position_cost_scale=3.0,
            )
            self._fallback_goal = EEGoal(robot.robot_id, pose, tool_frame=robot.tool_frame)
            self._fallback_scene = scene
        else:
            goal = EEGoal(robot.robot_id, pose, tool_frame=robot.tool_frame)
            self._fallback_goal = None
            self._fallback_scene = None
        self.locked_hand = (
            dict(scene["locked_joints"])
            if not getattr(robot, "supports_gripper_width", True)
            else None
        )
        self.worker.submit(command_id, goal, robot.arm_positions(), scene)
        self.command_id = command_id

    def poll(self):
        reply = self.worker.poll()
        if reply is None:
            return None
        if reply.get("command_id") != self.command_id:
            raise RuntimeError("path planner returned an unexpected command ID")
        if not reply.get("success"):
            fb_goal = getattr(self, "_fallback_goal", None)
            if fb_goal is not None:
                fb_scene = self._fallback_scene
                self._fallback_goal = None
                self._fallback_scene = None
                active = getattr(self, "_active_robot", None) or self.robot
                self.worker.submit(self.command_id, fb_goal, active.arm_positions(), fb_scene)
                return None
            return {"status": "Fail", "error": reply.get("error", "path planning failed")}
        robot = getattr(self, "_active_robot", None) or self.robot
        if self.locked_hand is not None:
            is_sharpa = "sharpa" in str(
                getattr(getattr(robot, "profile", None), "name", "")
            ) or str(getattr(robot, "tool_frame", "")).endswith("_C_MC")
            try:
                clamp_kwargs = (
                    {
                        "tolerance": (
                            self.FR3_SHARPA_CONTACT_CLAMP_TOLERANCE_RAD
                            if is_sharpa
                            else self.HAND_CONTACT_CLAMP_TOLERANCE_RAD
                        )
                    }
                    if is_sharpa or getattr(robot, "_tactile_sensor", None) is not None
                    else {}
                )
                measured = clamp_measured_positions(
                    robot.hand_positions(),
                    robot.hand_joint_limits,
                    **clamp_kwargs,
                )
            except ValueError as error:
                # Contact can displace a joint while the worker solves. Reject
                # this path instead of letting the polling error end the episode.
                return {
                    "status": "Fail",
                    "error": f"measured hand configuration cannot validate the path: {error}",
                }
            drift_tolerance_rad = 0.05 if is_sharpa else 0.001
            if any(
                abs(value - self.locked_hand[name]) > drift_tolerance_rad
                for name, value in zip(robot.hand_joint_names, measured)
            ):
                return {
                    "status": "Fail",
                    "error": "hand configuration changed during planning; request a new path",
                }
        trajectory = JointTrajectory(**reply["trajectory"])
        if trajectory.robot_id != robot.robot_id:
            raise ValueError("planner returned another robot's trajectory")
        positions = [
            list(
                ordered_positions(trajectory.joint_names, q, robot.joint_names, robot.joint_limits)
            )
            for q in trajectory.positions_rad
        ]
        if (
            max(abs(a - b) for a, b in zip(positions[0], robot.arm_positions()))
            > self.worker.config["max_start_error_rad"]
        ):
            return {"status": "Fail", "error": "robot moved away from planned start"}
        return {
            "status": "Success",
            "position": positions,
            "joint_names": list(robot.joint_names),
            "trajectory": asdict(trajectory),
            **(
                {"locked_hand": self.locked_hand}
                if getattr(self, "dual_motion", None) is not None
                else {}
            ),
        }
