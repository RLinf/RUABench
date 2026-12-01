"""One active goal; no simulator step or blocking planning call."""

from bisect import bisect_right
from dataclasses import asdict, replace
from math import acos, dist, isfinite, sqrt

from rbench.motion.types import (
    EEGoal,
    GripperGoal,
    JointGoal,
    JointTrajectory,
    MotionFeedback,
    MotionGoal,
    finite_tuple,
    ordered_positions,
)


# Require measured joint speed to settle before an opted-in expert goal completes.
class SettledMotion:
    def __init__(self, max_speed=0.05, dwell=0.05, max_gap=0.02):
        self.max_speed, self.dwell, self.max_gap = max_speed, dwell, max_gap
        self.previous = None
        self.since = None

    def update(self, command, now, positions, eligible):
        previous = self.previous
        self.previous = (command, now, tuple(positions))
        valid = previous is not None and previous[0] == command
        dt = now - previous[1] if valid else 0.0
        valid = valid and 0 < dt <= self.max_gap and len(positions) == len(previous[2])
        speed = (
            max((abs(a - b) / dt for a, b in zip(positions, previous[2])), default=float("inf"))
            if valid
            else float("inf")
        )
        if not eligible or not isfinite(speed) or speed > self.max_speed:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return now - self.since >= self.dwell - 1e-12


class MotionExecutor:
    def __init__(self, robot, planner, scene, config, emit=lambda event: None):
        self.robot, self.planner, self.scene, self.config = robot, planner, scene, config
        self.emit = emit
        self.sequence = 0
        self.status = "idle"
        self.error = None
        self.trajectory = None
        self.started_s = 0.0
        self.goal = None
        self.planning_delay_s = 0.5
        self.contact_arrived = False
        self.arrival_time_s = None
        self.scheduled_wait_s = 0.0
        self.action_interval = False
        self.enforce_trajectory_joint_limits = True
        self.command_settle_error_rad = config["settle_error_rad"]
        self.measured_settle = SettledMotion()
        self.gripper_closing_effort_n = 0.0

    def _validated_trajectory(
        self, trajectory, *, enforce_joint_limits=True, start_reference_positions_rad=None
    ):
        """Normalize joint order and check a new trajectory once at acceptance."""
        if (
            not isinstance(trajectory, JointTrajectory)
            or trajectory.robot_id != self.robot.robot_id
        ):
            raise ValueError("planner returned another robot")
        points = tuple(
            ordered_positions(
                trajectory.joint_names,
                p,
                self.robot.joint_names,
                self.robot.joint_limits if enforce_joint_limits else None,
            )
            for p in trajectory.positions_rad
        )
        reference = tuple(self.robot.arm_positions())
        tolerance = self.config["max_start_error_rad"]
        if start_reference_positions_rad is not None:
            reference = finite_tuple(start_reference_positions_rad)
            command = finite_tuple(
                tuple(float(self.robot.position_target[0, i]) for i in self.robot.arm_ids)
            )
            if (
                len(reference) != len(command)
                or max(abs(a - b) for a, b in zip(reference, command)) > 1e-9
            ):
                raise ValueError("trajectory start reference differs from current command")
            tolerance = 1e-9
        if (
            len(reference) != len(points[0])
            or max(abs(a - b) for a, b in zip(points[0], reference)) > tolerance
        ):
            raise ValueError(
                "trajectory start differs from current command"
                if start_reference_positions_rad is not None
                else "trajectory start differs from actual joints"
            )
        return JointTrajectory(
            trajectory.robot_id, tuple(self.robot.joint_names), trajectory.times_s, points
        )

    def activate_trajectory(
        self,
        trajectory,
        state,
        *,
        action_interval=False,
        enforce_joint_limits=True,
        start_reference_positions_rad=None,
    ):
        """Execute a supplied trajectory without creating a planning service."""
        if action_interval and self.status in {"planning", "executing", "gripping"}:
            raise RuntimeError("motion already active")
        if start_reference_positions_rad is not None and not action_interval:
            raise ValueError("command start reference requires an action interval")
        self.trajectory = self._validated_trajectory(
            trajectory,
            enforce_joint_limits=enforce_joint_limits,
            start_reference_positions_rad=start_reference_positions_rad,
        )
        self.goal = None
        self.action_interval = action_interval
        self.enforce_trajectory_joint_limits = enforce_joint_limits
        self.command_settle_error_rad = self.config["settle_error_rad"]
        self.sequence += 1
        self.started_s = self.trajectory_start_s = state["sim_time_s"]
        self.status, self.error = "executing", None

    def submit(self, goal: MotionGoal, state, *, contacts=(), held=None, arrival_time_s=None):
        if arrival_time_s is not None and (
            type(arrival_time_s) not in (int, float)
            or not isfinite(arrival_time_s)
            or arrival_time_s < 0
            or isinstance(goal, GripperGoal)
        ):
            raise ValueError("arrival time requires a finite nonnegative motion deadline")
        if not isinstance(goal, (EEGoal, JointGoal, GripperGoal)):
            raise ValueError("external commands must be motion or gripper goals")
        if self.status in {"planning", "executing", "gripping"}:
            raise RuntimeError("motion already active")
        if goal.robot_id != self.robot.robot_id:
            raise ValueError("unknown robot")
        if isinstance(goal, GripperGoal) and not getattr(
            self.robot, "supports_gripper_width", True
        ):
            raise ValueError("this robot requires named hand joint actions, not gripper width")
        if isinstance(goal, EEGoal) and goal.tool_frame not in (None, self.robot.tool_frame):
            raise ValueError("unknown tool frame")
        if isinstance(goal, JointGoal):
            ordered_positions(
                goal.joint_names,
                goal.positions_rad,
                self.robot.joint_names,
                self.robot.joint_limits,
            )
        tolerance = self.config["settle_error_rad"]
        if isinstance(goal, EEGoal) and goal.settle_error_rad is not None:
            tolerance = goal.settle_error_rad
        self.command_settle_error_rad = tolerance
        self.contact_arrived = False
        self.action_interval = False
        if isinstance(goal, EEGoal) and goal.tool_frame is None:
            goal = replace(goal, tool_frame=self.robot.tool_frame)
        if held:
            contacts = (
                *contacts,
                (held, self.robot.finger_links),
                *self.scene.support_permissions(held, state),
                *(
                    (name, ("held_object",))
                    for name, force in state["entities"][held].get("support_contact_n", {}).items()
                    if force > 0.01
                ),
            )
        self.sequence += 1
        self.goal, self.error, self.trajectory = goal, None, None
        self.started_s = state["sim_time_s"]
        self.arrival_time_s = arrival_time_s
        self.scheduled_wait_s = 0.0
        if isinstance(goal, GripperGoal):
            self.initial_gripper_width = state["robot"]["finger_gap"]
            self.robot.set_gripper(goal.width_m)
            self.status = "gripping"
        else:

            def build_scene(fresh):
                description = self.scene(fresh, contacts, held)
                if arrival_time_s is not None and fresh.get("free_loop", {}).get(
                    "motion_prediction"
                ):
                    description["timing"] = {
                        "arrival_time_s": arrival_time_s,
                        "trajectory_time_scale": self.config.get("trajectory_time_scale", 1.0)
                        * getattr(goal, "time_scale", 1.0),
                        "hold_until_time_s": max(
                            arrival_time_s,
                            (fresh["free_loop"].get("intercept") or {}).get(
                                "arrival_time_s", arrival_time_s
                            ),
                        ),
                    }
                return description

            description = build_scene(state)
            if hasattr(self.planner, "set_scene_builder"):
                self.planner.set_scene_builder(build_scene)
            self.planner.submit(self.sequence, goal, self.robot.arm_positions(), description)
            self.status = "planning"
        self.emit(
            {
                "type": "motion_submitted",
                "command_id": self.sequence,
                "goal": asdict(goal),
                "sim_time_s": self.started_s,
                "settle_error_rad": self.command_settle_error_rad,
            }
        )

    def _hold(self):
        # Measured joints can overshoot a stop; commands must remain within its limits.
        values = tuple(
            lo if value < lo else hi if value > hi else value
            for value, (lo, hi) in zip(self.robot.arm_positions(), self.robot.joint_limits)
        )
        self.robot.set_arm_positions(values)

    def _cartesian_arrived(self, state):
        """Optional measured hand-pose gate against the immutable submitted goal."""
        goal = self.goal
        if not isinstance(goal, EEGoal):
            return True
        position_tolerance = goal.arrival_position_tolerance_m
        orientation_tolerance = goal.arrival_orientation_tolerance_rad
        if position_tolerance is None and orientation_tolerance is None:
            return True
        try:
            robot = state["robot"]
            if position_tolerance is not None:
                actual = finite_tuple(robot["hand_position"], 3)
                if dist(actual, goal.pose.position_m) > position_tolerance:
                    return False
            if orientation_tolerance is not None:
                actual = finite_tuple(robot["hand_quaternion"], 4)
                norm = sqrt(sum(v * v for v in actual))
                if abs(norm - 1) > 1e-4:
                    return False
                desired = goal.pose.orientation_wxyz
                desired_norm = sqrt(sum(v * v for v in desired))
                dot = abs(sum(a * b for a, b in zip(actual, desired))) / (norm * desired_norm)
                if 2 * acos(min(1.0, dot)) > orientation_tolerance:
                    return False
        except (KeyError, TypeError, ValueError):
            # Missing or invalid measurements cannot establish arrival. The
            # existing motion timeout and physical contact completion still apply.
            return False
        return True

    def _fail(self, reason, now, **details):
        self.status, self.error, self.trajectory = "failed", reason, None
        self.clear_gripper_closing_effort()
        self._hold()
        self.emit(
            {
                "type": "motion_failed",
                "command_id": self.sequence,
                "error": reason,
                "sim_time_s": now,
                **details,
            }
        )

    def update(self, state):
        now = state["sim_time_s"]
        # Split-process review opts into separate, bounded planner/execution
        # budgets. Preserve the existing combined timeout for other callers.
        phase_started_s = (
            self.trajectory_start_s
            if self.status == "executing" and getattr(self.planner, "split_phase_timeouts", False)
            else self.started_s
        )
        if (
            self.status in {"planning", "executing", "gripping"}
            and now - phase_started_s > self.config["goal_timeout_s"]
        ):
            command_id, timeout_phase = self.sequence, self.status
            self.cancel()
            self._fail(
                "goal timeout",
                now,
                command_id=command_id,
                timeout_phase=timeout_phase,
                phase_started_s=phase_started_s,
                phase_elapsed_s=now - phase_started_s,
            )
            return
        if self.status == "planning":
            reply = self.planner.poll()
            if reply is None or reply["command_id"] != self.sequence:
                return
            if not reply.get("success"):
                self.emit(
                    {
                        "type": "planning_failed",
                        "command_id": self.sequence,
                        "reply": reply,
                        "sim_time_s": now,
                    }
                )
                self._fail(reply.get("error", "planning failed"), now)
                return
            try:
                trajectory = self._validated_trajectory(JointTrajectory(**reply["trajectory"]))
                points = trajectory.positions_rad
                if isinstance(self.goal, JointGoal):
                    target = ordered_positions(
                        self.goal.joint_names,
                        self.goal.positions_rad,
                        self.robot.joint_names,
                        self.robot.joint_limits,
                    )
                    if (
                        max(abs(a - b) for a, b in zip(points[-1], target))
                        > self.config["settle_error_rad"]
                    ):
                        raise ValueError("trajectory endpoint differs from requested qpos")
                scale = self.config.get("trajectory_time_scale", 1.0) * getattr(
                    self.goal, "time_scale", 1.0
                )
                if isinstance(self.goal, EEGoal) and self.goal.linear_speed_m_s is not None:
                    timing = reply.get("linear_timing")
                    if not timing or timing["requested_speed_m_s"] != self.goal.linear_speed_m_s:
                        raise ValueError("speed-limited goal requires matching FK timing")
                    if (
                        dist(timing["first_tool_position_m"], state["robot"]["hand_position"])
                        > 0.0002
                    ):
                        raise ValueError("speed-limited trajectory starts away from actual hand")
                    scale = max(scale, timing["minimum_time_scale"])
                self.trajectory = JointTrajectory(
                    trajectory.robot_id,
                    tuple(self.robot.joint_names),
                    tuple(t * scale for t in trajectory.times_s),
                    points,
                )
            except (TypeError, ValueError, KeyError) as error:
                self._fail(str(error), now)
                return
            self.status, self.trajectory_start_s = "executing", now
            if self.arrival_time_s is not None:
                self.trajectory_start_s = max(
                    now, self.arrival_time_s - self.trajectory.times_s[-1]
                )
                self.scheduled_wait_s = self.trajectory_start_s - now
                self.emit(
                    {
                        "type": "motion_scheduled",
                        "command_id": self.sequence,
                        "sim_time_s": now,
                        "requested_arrival_s": self.arrival_time_s,
                        "trajectory_start_s": self.trajectory_start_s,
                        "trajectory_duration_s": self.trajectory.times_s[-1],
                    }
                )
            self.planning_delay_s = now - self.started_s
            self.emit(
                {
                    "type": "motion_planned",
                    "command_id": self.sequence,
                    "trajectory": asdict(self.trajectory),
                    "sim_time_s": now,
                    "verification": reply.get("collision_verification"),
                    **(
                        {"linear_timing": {**reply["linear_timing"], "applied_time_scale": scale}}
                        if "linear_timing" in reply
                        else {}
                    ),
                }
            )
        if self.status == "executing":
            # The action loop visits the same physical sample before and after observation.
            if self.action_interval:
                key = (self.sequence, now)
                if key == getattr(self, "_last_action_update", None):
                    return
                self._last_action_update = key
            t = self.trajectory
            elapsed = now - self.trajectory_start_s
            index = min(max(0, bisect_right(t.times_s, elapsed) - 1), len(t.times_s) - 2)
            alpha = min(
                1.0,
                max(0.0, (elapsed - t.times_s[index]) / (t.times_s[index + 1] - t.times_s[index])),
            )
            positions = tuple(
                a + (b - a) * alpha
                for a, b in zip(t.positions_rad[index], t.positions_rad[index + 1])
            )
            velocities = tuple(
                (b - a) / (t.times_s[index + 1] - t.times_s[index])
                if 0 < elapsed < t.times_s[-1]
                else 0.0
                for a, b in zip(t.positions_rad[index], t.positions_rad[index + 1])
            )
            use_velocity = (
                self.config.get("expert_velocity_feedforward", False) and not self.action_interval
            )
            enforce_joint_limits = not self.action_interval or self.enforce_trajectory_joint_limits
            fast_set = getattr(self.robot, "set_validated_arm_trajectory", None)
            if fast_set is not None and t.joint_names == tuple(self.robot.joint_names):
                fast_set(
                    positions,
                    velocities if use_velocity else None,
                    enforce_joint_limits=enforce_joint_limits,
                )
            elif use_velocity:
                self.robot.set_arm_trajectory_targets(positions, velocities)
            elif not enforce_joint_limits:
                self.robot.set_arm_positions(positions, enforce_joint_limits=False)
            else:
                self.robot.set_arm_positions(positions)
            if not getattr(self, "_skip_joint_target_event", False):
                self.emit(
                    {
                        "type": "joint_target",
                        "command_id": self.sequence,
                        "positions_rad": positions,
                        "actual_positions_rad_before_step": tuple(self.robot.arm_positions()),
                        "velocities_rad_s": velocities if use_velocity else None,
                        "joint_names": t.joint_names,
                        "sim_time_s": now,
                    }
                )
            endpoint_ready = (
                elapsed >= t.times_s[-1]
                and max(abs(a - b) for a, b in zip(t.positions_rad[-1], self.robot.arm_positions()))
                <= self.command_settle_error_rad
                and self._cartesian_arrived(state)
            )
            measured_ready = endpoint_ready
            if self.config.get("expert_measured_settle", False):
                measured_ready = self.measured_settle.update(
                    self.sequence, now, self.robot.arm_positions(), endpoint_ready
                )
            if (self.action_interval and elapsed + 1e-12 >= t.times_s[-1]) or (
                not self.action_interval and measured_ready
            ):
                self.status = "succeeded"
                self.emit(
                    {"type": "motion_completed", "command_id": self.sequence, "sim_time_s": now}
                )
        elif self.status == "gripping" and now - self.started_s >= self.config["gripper_settle_s"]:
            # A closed command may stop against an object. Grasp verification belongs to the skill.
            gap = state["robot"]["finger_gap"]
            contact = any(
                min(
                    (item.get("contact_force_n") or {}).get("left_finger_n", 0),
                    (item.get("contact_force_n") or {}).get("right_finger_n", 0),
                )
                > 0.1
                for item in state.get("entities", {}).values()
            )
            closed = self.goal.width_m <= 0.005 and (
                gap <= 0.005 or gap < self.initial_gripper_width - 0.005 or contact
            )
            if closed or abs(gap - self.goal.width_m) <= 0.005:
                self.status = "succeeded"

    def cancel(self, *, reason=None):
        # External cancellation and the parallel runtime's terminal stop clear
        # effort; ordinary named skill handoffs and corrections retain the grip.
        if reason in (None, "environment_finished"):
            self.clear_gripper_closing_effort()
        cancel = getattr(self.planner, "cancel", None)
        if cancel is not None:
            cancel(self.sequence)
        self.sequence += 1
        self.trajectory = None
        self.scheduled_wait_s = 0.0
        self.status = "cancelled"
        self.contact_arrived = reason == "contact_complete"
        self._hold()

    def feedback(self, state):
        duration = self.trajectory.times_s[-1] if self.trajectory else 1.0
        return MotionFeedback(
            self.sequence,
            self.status,
            self.error,
            self.planning_delay_s + self.scheduled_wait_s + duration,
            self.planning_delay_s + self.scheduled_wait_s + max(3.0, duration),
            bool(self.trajectory and state["sim_time_s"] >= self.trajectory_start_s + duration),
            self.contact_arrived,
            self.scene.contact_tops(state),
        )

    def set_gripper(self, width_m):
        self.robot.set_gripper(width_m)

    def set_gripper_closing_effort(self, effort_n):
        self.robot.set_gripper_closing_effort(effort_n)
        self.gripper_closing_effort_n = float(effort_n)

    def clear_gripper_closing_effort(self):
        if self.gripper_closing_effort_n:
            self.set_gripper_closing_effort(0.0)

    def statistics(self):
        return {
            "commands": self.sequence,
            "status": self.status,
            "planner": self.planner.metadata if self.planner is not None else None,
        }

    def close(self):
        try:
            self.cancel()
        finally:
            try:
                self.clear_gripper_closing_effort()
            finally:
                if self.planner is not None:
                    self.planner.close()
