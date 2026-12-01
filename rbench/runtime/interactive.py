"""Client requests serviced by the physics owner in realtime or offline mode.

Realtime never waits for client reasoning. Offline advances only requested
motion/wait intervals and pauses during reasoning and IK. After the controller
finishes, offline physics advances to the native task verdict or step budget.
"""

import copy
import math
import queue
import threading
import time
from dataclasses import dataclass, field

from rbench.runtime.clock import difficulty_metadata, scale_wall_timeout
from rbench.task.language import episode_instruction

_DEFAULT_TIMEOUT = object()
_REQUEST_TIMEOUT_S = 120.0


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

    def get_metadata(self, timeout_s=300):
        if not self.ready.wait(timeout_s):
            raise TimeoutError("RBench environment is not ready")
        if self.metadata is None:
            raise RuntimeError("RBench failed before initialization")
        return copy.deepcopy(self.metadata)

    @staticmethod
    def _expected_sim_duration_s(method, payload):
        if not isinstance(payload, dict):
            return 0.0
        if method == "wait":
            value = payload.get("seconds", 0.0)
            return (
                float(value)
                if type(value) in (int, float) and math.isfinite(value) and value > 0
                else 0.0
            )
        if method == "gripper":
            value = payload.get("duration_s", 0.0)
            return (
                float(value)
                if type(value) in (int, float) and math.isfinite(value) and value > 0
                else 0.0
            )
        if method == "execute":
            actions = payload.get("actions")
            if isinstance(actions, (list, tuple)):
                total = 0.0
                for action in actions:
                    value = (
                        action.get("duration_s", 0.0)
                        if isinstance(action, dict)
                        else getattr(action, "duration_s", 0.0)
                    )
                    if type(value) in (int, float) and math.isfinite(value) and value > 0:
                        total += float(value)
                return total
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
            sim_duration_s=self._expected_sim_duration_s(method, payload),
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
                raise RuntimeError("RBench episode is closed")
            self.requests.put_nowait(request)
            self.started.set()
        if not request.done.wait(effective_timeout_s):
            self.close("client request timed out; execution state is uncertain")
            raise TimeoutError("RBench request timed out; do not retry the action")
        if request.error:
            raise request.error
        if method == "finish" and request.result is None:
            # The owner acknowledged the stop. A task budget is simulation time,
            # so it cannot bound the wall time needed to reach the native verdict.
            verdict_timeout_s = None if timeout_s is _DEFAULT_TIMEOUT else timeout_s
            if not self.closed.wait(verdict_timeout_s):
                self.close("client timed out waiting for the task verdict")
                raise TimeoutError("RBench terminal observation timed out")
            if self.last_observation is None or self.last_observation["status"]["active"]:
                raise RuntimeError("RBench closed before the task verdict")
            return copy.deepcopy(self.last_observation)
        return request.result

    def prepare(self, run, *, wait_for_start=True):
        """Publish metadata after native initialization, before the timed episode."""
        slot = run.slots[self.env_id]
        if self.plan_paths:
            from rbench.runtime.interactive_planning import InteractivePathPlanner

            self.path_planner = InteractivePathPlanner(run, env_id=self.env_id)
        config = run.episode_configs[self.env_id] if hasattr(run, "episode_configs") else run.config
        camera = config.environment.camera
        for name in run.renderer.view_names:
            fov = (
                camera.wrist.vertical_fov_degrees
                if name == "wrist"
                else slot.world.camera.camera_pose(camera.view)["vertical_fov_degrees"]
            )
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
            "protocol": "rbench.interactive.v1",
            "env_id": self.env_id,
            "num_envs": len(run.slots),
            "clock_scope": "shared_process",
            "episode_id": slot.episode_id,
            "task_id": config.task_id,
            "seed": slot.seed,
            "instruction": episode_instruction(slot.task),
            "robot_id": slot.world.robot.robot_id,
            "robot_base_pose": slot.world.robot.description()["base_pose"],
            "joint_names": list(slot.world.robot.joint_names),
            "gripper_max_width_m": slot.world.robot.gripper_max_width_m,
            "cameras": list(run.renderer.view_names),
            "control_hz": run.config.run.control_hz,
            "mode": mode,
            "difficulty": difficulty,
            "finish_waits_for_task": True,
            "final_evaluation": True,
            "path_planning": self.plan_paths,
            "planning_obstacles": "robot_self_and_table_only" if self.plan_paths else None,
        }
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
            action_spec["kinds"].extend(("hand_abs", "hand_delta"))
            if run.config.environment.robot.motion.device is None:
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

    def observation(self, run):
        # Offline callers must see the final action state even between regular
        # video capture ticks. Render that state without taking a physics step.
        if getattr(run, "_offline", False):
            run.renderer.drain(on_frame=run.record_frame)
            run.sync_render_frame()
            now = run.steps / run.config.environment.simulation.physics_hz
            if run.frame_time < now - 1e-9:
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
        result = run.policy_observation(
            slot, run.steps / run.config.environment.simulation.physics_hz
        )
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
        result["status"] = self._status(slot)
        if not slot.active:
            self.episode_start_s = slot.metrics.start
            result["evaluation"] = run._episode_metrics(slot, slot.outcome)
        # Freeze arrays before crossing the owner-thread boundary.
        return copy.deepcopy(result)

    def service(self, run):
        """Bounded, nonblocking work called by the physics loop."""
        with self._lock:
            self._service(run)

    @staticmethod
    def _motion_fields(observation):
        result = {
            key: observation[key] for key in ("episode_id", "sim_time_s", "robot_state", "status")
        }
        if "env_id" in observation:
            result["env_id"] = observation["env_id"]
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
        return self._motion_fields(
            {
                "env_id": self.env_id,
                "episode_id": slot.episode_id,
                "sim_time_s": run.steps / run.config.environment.simulation.physics_hz,
                "robot_state": slot.state["robot"],
                "status": self._status(slot),
            }
        )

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
        """Return a completed IK rejection to its caller without ending the episode.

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
                or getattr(slot.actions, "error_code", None) != "ik_no_solution"
            ):
                return False
            request = self.pending
            request.action_result = {
                "success": False,
                "recoverable": True,
                "code": "ik_no_solution",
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
                        self.path_planner.submit(self.sequence, payload, slot.world_state)
                        self.sequence += 1
                        self.planning_started = time.monotonic()
                        self.pending = request
                        run.event(
                            slot,
                            type="interactive_path_submitted",
                            sim_time_s=slot.state["sim_time_s"],
                            xyz=payload["xyz"],
                            quaternion=payload["quaternion"],
                        )
                        continue
                    if request.method == "wait":
                        seconds = payload.get("seconds")
                        if (
                            type(seconds) not in (int, float)
                            or not math.isfinite(seconds)
                            or not 0 <= seconds <= 30
                        ):
                            raise ValueError("wait must be finite and between 0 and 30 seconds")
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
                        payload = {
                            "actions": [
                                {
                                    "robot_id": slot.world.robot.robot_id,
                                    "kind": "joint_abs",
                                    "values": list(slot.world.robot.arm_positions()),
                                    "joint_names": list(slot.world.robot.joint_names),
                                    "duration_s": payload["duration_s"],
                                    "gripper_width_m": payload["width_m"],
                                }
                            ]
                        }
                    key = f"interactive:{self.sequence}"
                    action_payload = {
                        name: value
                        for name, value in payload.items()
                        if name
                        not in {"env_id", "episode_id", "observed_sim_time_s", "feedback_only"}
                    }
                    slot.actions.accept_chunk(action_payload, slot.world_state, chunk_id=key)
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
        if type(count) is not int or count < 1:
            raise ValueError("environment count must be positive")
        self.bridges = tuple(
            InteractiveBridge(env_id=i, plan_paths=plan_paths) for i in range(count)
        )
        for bridge in self.bridges:
            bridge.stop_group_on_close = False

    def select(self, env_id=None):
        if env_id is None and len(self.bridges) == 1:
            env_id = 0
        if type(env_id) is not int or not 0 <= env_id < len(self.bridges):
            raise ValueError("a valid env_id is required")
        return self.bridges[env_id]

    def get_metadata(self, timeout_s=300, *, env_id=None):
        return self.select(env_id).get_metadata(timeout_s)

    def call(self, method, payload=None, *, env_id=None, timeout_s=_DEFAULT_TIMEOUT):
        payload = dict(payload or {})
        selected = payload.get("env_id", env_id)
        if env_id is not None and selected != env_id:
            raise ValueError("conflicting env_id values")
        return self.select(selected).call(method, payload, timeout_s=timeout_s)

    def prepare(self, run):
        if len(run.slots) != len(self.bridges):
            raise ValueError("bridge count does not match environments")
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
