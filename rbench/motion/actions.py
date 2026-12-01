"""Single-environment low-level actions, independent of task and physics scheduling."""

from collections import deque
from dataclasses import asdict, dataclass
from math import cos, isfinite, sin, sqrt
from time import monotonic

from rbench.motion.types import (
    EEGoal,
    GripperGoal,
    JointGoal,
    JointTrajectory,
    Pose,
    clamp_measured_positions,
    finite_tuple,
    ordered_positions,
)


class IKNoSolution(ValueError):
    """No pose solution can be accepted for the current measured robot state."""


@dataclass(frozen=True)
class RobotAction:
    """EE uses the robot base frame; deltas reference state at acceptance.

    EE absolute values are xyz + quaternion wxyz; EE delta values are xyz +
    a base-frame rotation vector. Joint values are radians in joint_names order.
    duration_s is execution time, starting after preparation completes. Sources
    may return None for multiple control intervals while inference is pending.
    """

    robot_id: str
    kind: str
    values: tuple
    duration_s: float
    joint_names: tuple = ()
    gripper_width_m: float | None = None
    frame: str = "base"
    hand_joint_names: tuple = ()
    hand_positions_rad: tuple = ()

    def __post_init__(self):
        if not self.robot_id or self.kind not in {
            "joint_abs",
            "joint_delta",
            "ee_abs",
            "ee_delta",
            "hand_abs",
            "hand_delta",
        }:
            raise ValueError("unknown robot or action kind")
        if (
            type(self.duration_s) not in (int, float)
            or not isfinite(self.duration_s)
            or self.duration_s <= 0
        ):
            raise ValueError("action duration must be positive and finite")
        if self.frame != "base":
            raise ValueError("EE actions require robot-base coordinates")
        values = finite_tuple(self.values)
        names = tuple(self.joint_names)
        if self.kind.startswith(("joint", "hand")):
            if (
                len(names) != len(values)
                or len(set(names)) != len(names)
                or not all(isinstance(n, str) and n for n in names)
            ):
                raise ValueError("joint action requires unique ordered joint names")
        elif names or len(values) != (7 if self.kind == "ee_abs" else 6):
            raise ValueError("invalid EE action dimensions")
        if self.kind == "ee_abs":
            Pose(values[:3], values[3:])
        hand_names, hand_values = tuple(self.hand_joint_names), tuple(self.hand_positions_rad)
        if hand_names or hand_values:
            hand_values = finite_tuple(hand_values)
            if (
                len(hand_names) != len(hand_values)
                or len(set(hand_names)) != len(hand_names)
                or not all(isinstance(n, str) and n for n in hand_names)
                or self.kind.startswith("hand")
            ):
                raise ValueError("hand targets require unique names and matching positions")
        if self.gripper_width_m is not None:
            if hand_names or self.kind.startswith("hand"):
                raise ValueError("cannot mix gripper width and hand joint targets")
            GripperGoal(self.robot_id, self.gripper_width_m)
        object.__setattr__(self, "hand_joint_names", hand_names)
        object.__setattr__(self, "hand_positions_rad", hand_values)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "joint_names", names)


def resolve_action(
    action, robot, state, *, enforce_joint_limits=True, validate_hand=True
) -> JointGoal | EEGoal:
    """Resolve an action to a JointGoal or a world-frame EEGoal."""
    if action.robot_id != robot.robot_id:
        raise ValueError("action robot does not match")
    if action.gripper_width_m is not None:
        if not getattr(robot, "supports_gripper_width", True):
            raise ValueError("this robot requires hand joint targets, not gripper width")
        if action.gripper_width_m > robot.gripper_max_width_m:
            raise ValueError("gripper exceeds native limit")
    if validate_hand:
        resolve_hand_action(action, robot)
    if (
        action.kind.startswith("ee")
        and action.hand_joint_names
        and not getattr(robot, "supports_gripper_width", True)
    ):
        raise ValueError(
            "EE control locks the measured hand pose; use separate hand actions "
            "or joint targets for simultaneous arm/hand control"
        )
    if action.kind.startswith("hand"):
        return JointGoal(robot.robot_id, tuple(robot.joint_names), tuple(robot.arm_positions()))
    if action.kind.startswith("joint"):
        if set(action.joint_names) != set(robot.joint_names):
            raise ValueError("joint action must name every arm joint exactly once")
        supplied = dict(zip(action.joint_names, action.values))
        joint_positions = tuple(supplied[n] for n in robot.joint_names)
        if action.kind == "joint_delta":
            joint_positions = tuple(a + b for a, b in zip(robot.arm_positions(), joint_positions))
        joint_positions = ordered_positions(
            robot.joint_names,
            joint_positions,
            robot.joint_names,
            robot.joint_limits if enforce_joint_limits else None,
        )
        return JointGoal(robot.robot_id, tuple(robot.joint_names), joint_positions)
    base_pose = Pose(**robot.description()["base_pose"])
    if action.kind == "ee_abs":
        target_pose = Pose(action.values[:3], action.values[3:])
    else:
        measured = state["robot"]
        if measured["tool_frame"] != robot.tool_frame:
            raise ValueError("measured TCP differs from configured tool frame")
        current_pose = Pose(measured["hand_position"], measured["hand_quaternion"]).relative_to(
            base_pose
        )
        rotation_vector = action.values[3:]
        angle = sqrt(sum(x * x for x in rotation_vector))
        factor = sin(angle / 2) / angle if angle > 1e-12 else 0.5
        rotation = Pose((0, 0, 0), (cos(angle / 2), *(factor * x for x in rotation_vector)))
        orientation = rotation.compose(
            Pose((0, 0, 0), current_pose.orientation_wxyz)
        ).orientation_wxyz
        target_pose = Pose(
            tuple(a + b for a, b in zip(current_pose.position_m, action.values[:3])),
            orientation,
        )
    return EEGoal(robot.robot_id, base_pose.compose(target_pose), robot.tool_frame)


def resolve_hand_action(action, robot):
    """Return named hand targets in robot order, without mutating any controller."""
    if action.kind.startswith("hand"):
        names, values = action.joint_names, action.values
        if action.kind == "hand_delta":
            # A tiny PhysX deflection must not turn a zero delta into an illegal
            # target. Bound only this measured reference; validate the resulting
            # command strictly below, including arbitrarily small outward deltas.
            measured = clamp_measured_positions(robot.hand_positions(), robot.hand_joint_limits)
            current = dict(zip(robot.hand_joint_names, measured))
            if set(names) != set(current):
                raise ValueError("hand action must name every hand joint exactly once")
            values = tuple(current[n] + value for n, value in zip(names, values))
    elif action.hand_joint_names:
        names, values = action.hand_joint_names, action.hand_positions_rad
    else:
        return None
    return robot.validate_hand_positions(values, names)


class ActionController:
    """Bounded chunk input, one prepared successor and one active action.

    All methods run on the physics owner thread and never wait for inference or
    IK. A separate IK process prepares the successor while the active action
    executes. Default activations use measured joints as the interpolation start;
    command_start retains issued joint_abs targets for continuous setpoints.
    Detailed IK events and expanded trajectories require trace=True; input
    actions, executed joint targets, failures and buffer gaps remain recorded.
    """

    def __init__(
        self,
        robot,
        motion,
        *,
        control_hz,
        ik=None,
        emit=lambda event: None,
        interpolation_fraction=0.8,
        max_chunk_actions=256,
        max_buffered_chunks=2,
        trace=False,
        fixed_action_period=True,
        allow_joint_abs_outside_limits=False,
        command_start=False,
        clock=monotonic,
    ):
        if not isfinite(control_hz) or control_hz <= 0:
            raise ValueError("control_hz must be positive")
        if not 0 < interpolation_fraction <= 1:
            raise ValueError("interpolation fraction must be in (0, 1]")
        if type(max_chunk_actions) is not int or max_chunk_actions < 1:
            raise ValueError("max_chunk_actions must be positive")
        if type(max_buffered_chunks) is not int or max_buffered_chunks < 1:
            raise ValueError("max_buffered_chunks must be positive")
        self.robot, self.motion, self.ik = robot, motion, ik
        self.period = 1 / control_hz
        # VLA chunks retain their fixed period; interactive primitives opt into
        # explicit durations while using the same nonblocking executor.
        self.fixed_action_period = fixed_action_period
        self.allow_joint_abs_outside_limits = allow_joint_abs_outside_limits
        self.command_start = command_start
        self.reset_limit_statistics()
        self.fraction = interpolation_fraction
        self.max_chunk_actions = max_chunk_actions
        self.max_buffered_chunks = max_buffered_chunks
        self.trace = trace
        self.emit, self.clock = emit, clock
        self.queue = deque()
        self.chunks = {}
        self.pending = self.prepared = self.active = None
        self.sequence = 0
        self.error = None
        self.error_code = None
        self.gripper_interval = None
        self.hand_interval = None
        self.started = False
        self.underruns = 0
        self.stale_replies = 0
        self.completed_sim_time_s = None
        self.executed_actions = 0
        self.last_hand_tracking_error_rad = None

    def reset_limit_statistics(self):
        # Count each out-of-range joint target once, in radians, when its block is accepted.
        self.joint_limit_statistics = {"out_of_limit_count": 0, "max_limit_violation": 0.0}

    @property
    def can_accept_chunk(self):
        return not self.error and len(self.chunks) < self.max_buffered_chunks

    @property
    def ready_for_observation(self):
        """A new policy observation is allowed only after the whole chunk finishes."""
        return (
            not self.error
            and not self.chunks
            and not self.queue
            and all(item is None for item in (self.active, self.pending, self.prepared))
        )

    def _emit(self, kind, state, **values):
        self.emit(
            dict(
                type=kind,
                sim_time_s=state["sim_time_s"],
                wall_time_s=self.clock(),
                **values,
            )
        )

    def accept_chunk(self, payload, state, *, chunk_id):
        resolved = self.validate_chunk(payload, state, chunk_id=chunk_id)
        self._enqueue_chunk(
            resolved, state, chunk_id=chunk_id, delta_reference=payload.get("delta_reference")
        )

    def validate_chunk(self, payload, state, *, chunk_id):
        """Resolve every action without changing queues, so a whole batch can be checked first."""
        if self.active is None and self.motion.status in {"planning", "executing", "gripping"}:
            raise RuntimeError("motion already active")
        if not self.can_accept_chunk or chunk_id in self.chunks:
            raise ValueError("action chunk buffer is full or ID is duplicated")
        if set(payload) - {"actions", "delta_reference"}:
            raise ValueError("unknown action chunk fields")
        values = payload.get("actions")
        if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= self.max_chunk_actions:
            raise ValueError("action chunk must contain a bounded, nonempty action list")
        actions = [v if isinstance(v, RobotAction) else RobotAction(**v) for v in values]
        reference = payload.get("delta_reference")
        has_delta = any(a.kind.endswith("delta") for a in actions)
        if reference not in (None, "chunk_start"):
            raise ValueError("delta_reference must be chunk_start when specified")
        if has_delta and len(actions) > 1 and reference != "chunk_start":
            raise ValueError("multi-action deltas require explicit delta_reference=chunk_start")
        # Validate the entire chunk before changing any controller state. Delta
        # targets are explicitly bound to the measured chunk-acceptance state.
        resolved = []
        for action in actions:
            if self.fixed_action_period and abs(action.duration_s - self.period) > 1e-9:
                raise ValueError("action duration must match the configured control period")
            if action.duration_s > self.motion.config["goal_timeout_s"]:
                raise ValueError("action duration exceeds execution timeout")
            hand_target = resolve_hand_action(action, self.robot)
            passthrough = self.allow_joint_abs_outside_limits and action.kind == "joint_abs"
            goal = resolve_action(
                action, self.robot, state, enforce_joint_limits=not passthrough, validate_hand=False
            )
            if isinstance(goal, EEGoal) and self.ik is None:
                raise ValueError("EE chunks require an initialized IK worker")
            resolved.append((action, goal, hand_target))
        return resolved

    def _enqueue_chunk(self, resolved, state, *, chunk_id, delta_reference):
        """Commit a chunk already checked by validate_chunk on the physics owner thread."""
        self.chunks[chunk_id] = len(resolved)
        for index, (action, goal, hand_target) in enumerate(resolved):
            if self.allow_joint_abs_outside_limits and action.kind == "joint_abs":
                for name, target, (lower, upper) in zip(
                    goal.joint_names, goal.positions_rad, self.robot.joint_limits
                ):
                    violation = max(lower - target, target - upper)
                    if violation > 0:
                        stats = self.joint_limit_statistics
                        stats["out_of_limit_count"] += 1
                        stats["max_limit_violation"] = max(stats["max_limit_violation"], violation)
                        self._emit(
                            "joint_target_outside_limits",
                            state,
                            chunk_id=chunk_id,
                            index=index,
                            joint_name=name,
                            target_rad=target,
                            lower_rad=lower,
                            upper_rad=upper,
                            violation_rad=violation,
                        )
            self.sequence += 1
            self.queue.append(
                dict(
                    action=action,
                    goal=goal,
                    chunk_id=chunk_id,
                    index=index,
                    action_id=self.sequence,
                    accepted_sim_s=state["sim_time_s"],
                    hand_target=hand_target,
                )
            )
        self._emit(
            "action_chunk_accepted",
            state,
            chunk_id=chunk_id,
            count=len(resolved),
            delta_reference=delta_reference,
            # RobotAction owns immutable scalar/tuple fields; only the event mappings need copying.
            actions=[dict(vars(action)) for action, _, _ in resolved],
            measured_positions_rad=list(self.robot.arm_positions()),
        )

    def _prepare(self, state):
        if self.pending is not None or self.prepared is not None or not self.queue:
            return
        if (
            isinstance(self.queue[0]["goal"], EEGoal)
            and not getattr(self.robot, "supports_gripper_width", True)
            and (
                self.hand_interval is not None
                or (self.active is not None and self.active["hand_target"] is not None)
            )
        ):
            # Preparing against a moving hand would produce obsolete collision geometry.
            # Return to the physics loop; never wait here for the hand to finish.
            return
        item = self.queue.popleft()
        if isinstance(item["goal"], EEGoal):
            seed = (
                self.active["target_positions_rad"]
                if self.active is not None
                else self.robot.arm_positions()
            )
            item["started_wall"] = self.clock()
            if not getattr(self.robot, "supports_gripper_width", True):
                item["locked_hand"] = self.robot.planning_locked_positions(state)
                self.ik.robot["locked_joints"] = dict(item["locked_hand"])
            self.ik.submit(item["action_id"], item["goal"], tuple(seed))
            self.pending = item
            if self.trace:
                self._emit(
                    "action_ik_submitted",
                    state,
                    action_id=item["action_id"],
                    chunk_id=item["chunk_id"],
                    active_action_id=self.active["action_id"] if self.active else None,
                )
        else:
            item["target_positions_rad"] = item["goal"].positions_rad
            self.prepared = item

    def _poll_ik(self, state):
        if self.pending is None:
            return
        item = self.pending
        if self.clock() - item["started_wall"] >= self.motion.config["goal_timeout_s"]:
            raise ValueError("IK wall timeout exceeded")
        reply = self.ik.poll()
        if reply is None:
            return
        if reply.get("command_id") != item["action_id"]:
            self.stale_replies += 1
            self._emit("action_ik_stale", state, received_id=reply.get("command_id"))
            return
        if not reply.get("success"):
            if reply.get("error_code") == "ik_no_solution":
                raise IKNoSolution(reply.get("error", "IK has no accepted solution"))
            raise ValueError(reply.get("error", "IK failed"))
        item["target_positions_rad"] = ordered_positions(
            reply["joint_names"],
            reply["positions_rad"],
            self.robot.joint_names,
            self.robot.joint_limits,
        )
        self.prepared, self.pending = item, None
        if self.trace:
            self._emit(
                "action_ik_ready",
                state,
                action_id=item["action_id"],
                chunk_id=item["chunk_id"],
                ik_wall_time_s=self.clock() - item["started_wall"],
            )

    def _activate(self, item, state):
        if "locked_hand" in item:
            measured = self.robot.planning_locked_positions(state)
            if any(abs(measured[name] - q) > 0.001 for name, q in item["locked_hand"].items()):
                raise IKNoSolution(
                    "hand configuration changed while IK was preparing; request a new pose action"
                )
        action = item["action"]
        command_start = self.command_start and action.kind == "joint_abs"
        now = state["sim_time_s"]
        move = action.duration_s * self.fraction
        times = (0.0, move)
        initial_arm = (
            tuple(float(self.robot.position_target[0, i]) for i in self.robot.arm_ids)
            if command_start
            else tuple(self.robot.arm_positions())
        )
        if action.kind.startswith("hand"):
            # A hand-only command holds the arm where it actually is at execution.
            item["target_positions_rad"] = initial_arm
        points = (initial_arm, tuple(item["target_positions_rad"]))
        if move < action.duration_s:
            times += (action.duration_s,)
            points += (tuple(item["target_positions_rad"]),)
        trajectory = JointTrajectory(self.robot.robot_id, self.robot.joint_names, times, points)
        passthrough = self.allow_joint_abs_outside_limits and action.kind == "joint_abs"
        self.motion.activate_trajectory(
            trajectory,
            state,
            action_interval=True,
            enforce_joint_limits=not passthrough,
            **({"start_reference_positions_rad": initial_arm} if command_start else {}),
        )
        self.active = item
        self.executed_actions += 1
        self.started = True
        if action.gripper_width_m is not None:
            self.gripper_interval = (
                now,
                now + move,
                sum(float(self.robot.position_target[0, i]) for i in self.robot.finger_ids)
                if command_start
                else state["robot"]["finger_gap"],
                action.gripper_width_m,
            )
        if item["hand_target"] is not None:
            self.last_hand_tracking_error_rad = None
            self.hand_interval = (
                now,
                now + move,
                self._bounded_hand_positions(),
                item["hand_target"],
            )
        self._emit(
            "action_applied",
            state,
            chunk_id=item["chunk_id"],
            action_id=item["action_id"],
            index=item["index"],
            accepted_at_sim_s=item["accepted_sim_s"],
            execution_start_sim_s=now,
            action_end_sim_s=now + action.duration_s,
            interpolation_duration_s=move,
            start_positions_rad=points[0],
            target_positions_rad=points[-1],
            hand_joint_names=list(self.robot.hand_joint_names)
            if item["hand_target"] is not None
            else [],
            hand_target_positions_rad=item["hand_target"],
            **({"trajectory": asdict(trajectory)} if self.trace else {}),
        )

    def update(self, state, *, control_boundary):
        if self.error:
            return
        try:
            self.motion.update(state)
            if self.gripper_interval is not None:
                start, end, initial, goal = self.gripper_interval
                alpha = min(1.0, max(0.0, (state["sim_time_s"] - start) / (end - start)))
                self.robot.set_gripper(initial + alpha * (goal - initial))
                if alpha == 1:
                    self.gripper_interval = None
            if self.hand_interval is not None:
                start, end, initial, goal = self.hand_interval
                alpha = min(1.0, max(0.0, (state["sim_time_s"] - start) / (end - start)))
                self.robot.set_hand_positions(
                    tuple(a + alpha * (b - a) for a, b in zip(initial, goal))
                )
                if alpha == 1:
                    self.hand_interval = None
            if self.motion.status == "failed":
                raise ValueError(self.motion.error)
            if self.active is not None and self.motion.status == "succeeded":
                item, self.active = self.active, None
                if item["hand_target"] is not None:
                    self.last_hand_tracking_error_rad = tuple(
                        target - actual
                        for target, actual in zip(item["hand_target"], self.robot.hand_positions())
                    )
                    self._emit(
                        "hand_action_interval_completed",
                        state,
                        action_id=item["action_id"],
                        hand_joint_names=list(self.robot.hand_joint_names),
                        tracking_error_rad=self.last_hand_tracking_error_rad,
                    )
                key = item["chunk_id"]
                self.chunks[key] -= 1
                if self.chunks[key] == 0:
                    del self.chunks[key]
                    self.completed_sim_time_s = state["sim_time_s"]
                    self._emit("action_chunk_completed", state, chunk_id=key)
            self._poll_ik(state)
            self._prepare(state)
            if control_boundary and self.active is None:
                if self.prepared is not None:
                    item, self.prepared = self.prepared, None
                    self._activate(item, state)
                    # Apply the selected starting target before this physical step.
                    self.motion.update(state)
                    self._prepare(state)
                elif self.started:
                    self.underruns += 1
                    self._emit(
                        "action_buffer_underrun",
                        state,
                        reason="ik_pending" if self.pending else "source_pending",
                    )
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            self.error = str(exc)
            self.error_code = "ik_no_solution" if isinstance(exc, IKNoSolution) else None
            self.cancel(preserve_grip=self.error_code == "ik_no_solution")
            self._emit("action_rejected", state, error=self.error)

    def _bounded_hand_positions(self):
        """Measured contact deflection can briefly exceed commanded joint limits."""
        measured = finite_tuple(self.robot.hand_positions())
        return tuple(
            min(upper, max(lower, value))
            for value, (lower, upper) in zip(measured, self.robot.hand_joint_limits)
        )

    def cancel(self, *, preserve_grip=False):
        self.queue.clear()
        self.chunks.clear()
        if self.hand_interval is not None and not preserve_grip:
            # Cancel at measured hand pose, preserving the existing arm cancellation policy.
            self.robot.set_hand_positions(self._bounded_hand_positions())
        self.pending = self.prepared = self.active = self.gripper_interval = self.hand_interval = (
            None
        )
        self.started = False
        # Never reuse IDs; a late reply cannot satisfy a future action.
        self.sequence += 1
        if preserve_grip:
            self.motion.cancel(reason="ik_no_solution")
        else:
            self.motion.cancel()

    def feedback(self):
        return dict(
            error=self.error,
            executed_actions=self.executed_actions,
            buffered_actions=len(self.queue),
            buffered_chunks=len(self.chunks),
            can_accept_chunk=self.can_accept_chunk,
            active_action_id=self.active["action_id"] if self.active else None,
            underruns=self.underruns,
            stale_replies=self.stale_replies,
            hand_tracking_error_rad=self.last_hand_tracking_error_rad,
        )
