"""Absolute movement and holding targets; no task flow or physics stepping."""

from dataclasses import asdict, replace
from math import cos, isfinite, sin, sqrt

from rbench.experts.base import Decision, Skill
from rbench.experts.geometry import (
    HeldObjectMotion,
    _distance,
    _gripper_orientation,
    _orientation_action,
    cartesian_target,
    multiply,
    target_decision,
    upright_correction,
)
from rbench.motion.types import EEGoal, GripperGoal, JointGoal, Pose


def _diagnostic_values(value):
    """Detach measured arrays/scalars and poses into ordinary JSON values."""
    if isinstance(value, dict):
        return {key: _diagnostic_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_diagnostic_values(item) for item in value]
    if hasattr(value, "tolist"):
        return _diagnostic_values(value.tolist())
    return value


def validate_move_time_scale(step):
    """Cartesian hand and held-object moves support bounded execution slowdown."""
    scale = step.get("time_scale", 1.0)
    if type(scale) not in (int, float) or not isfinite(scale) or not 1 <= scale <= 5:
        raise ValueError("move time_scale must be within [1, 5]")
    if "time_scale" in step and step.get("skill") not in {"move", "move_object"}:
        raise ValueError("time_scale is supported only by move and move_object")
    if "goal" in step and "position_m" not in step["goal"] and scale != 1:
        raise ValueError("JointGoal does not support non-default time_scale")
    return scale


class Movement(Skill):
    def __init__(self, step, sequence):
        if type(step.get("require_motion_complete", False)) is not bool:
            raise ValueError("require_motion_complete must be boolean")
        self.time_scale = validate_move_time_scale(step)
        effort = step.get("gripper_closing_effort_n")
        if effort is not None and (
            step.get("skill") not in {"move_object", "set_gripper"}
            or type(effort) not in (int, float)
            or not isfinite(effort)
            or not 0 <= effort <= 20
        ):
            raise ValueError("move_object/set_gripper gripper_closing_effort_n must be in [0, 20]")
        if type(step.get("measured_pose_feedback", False)) is not bool:
            raise ValueError("measured_pose_feedback must be boolean")
        hold = step.get("hold_at_target_until_ready", False)
        if type(hold) is not bool or (
            hold and (step.get("skill") != "move_object" or step.get("until") is None)
        ):
            raise ValueError("hold_at_target_until_ready requires move_object with until")
        recovery = step.get("settle_recovery")
        if recovery is not None:
            if (
                not isinstance(recovery, dict)
                or set(recovery) != {"wait_s", "max_retries"}
                or step.get("skill") != "move_object"
                or type(recovery.get("wait_s")) not in (int, float)
                or not isfinite(recovery["wait_s"])
                or recovery["wait_s"] <= 0
                or type(recovery.get("max_retries")) is not int
                or not 1 <= recovery["max_retries"] <= 3
            ):
                raise ValueError(
                    "settle_recovery requires move_object, positive wait_s and 1-3 max_retries"
                )
        self.settle_recovery = recovery
        self.object_pose_recovery = step.get("object_pose_recovery", False)
        if type(self.object_pose_recovery) is not bool or (
            self.object_pose_recovery
            and (
                recovery is None
                or not step.get("measured_pose_feedback", False)
                or step.get("target_id")
            )
        ):
            raise ValueError(
                "object_pose_recovery requires measured move_object with settle_recovery "
                "and a fixed target, without target_id"
            )
        self.trajectory_completion_dwell_s = step.get("trajectory_completion_dwell_s", 0.0)
        if (
            type(self.trajectory_completion_dwell_s) not in (int, float)
            or not isfinite(self.trajectory_completion_dwell_s)
            or self.trajectory_completion_dwell_s < 0
            or (self.trajectory_completion_dwell_s > 0 and not self.object_pose_recovery)
        ):
            raise ValueError(
                "trajectory_completion_dwell_s requires object_pose_recovery and a finite nonnegative dwell"
            )
        if (
            self.object_pose_recovery
            and step.get("until") is not None
            and not self.trajectory_completion_dwell_s
        ):
            raise ValueError(
                "object_pose_recovery with until requires positive trajectory_completion_dwell_s"
            )
        if step.get("skill") == "move" and "orientation_wxyz" in step:
            Pose((0, 0, 0), tuple(step["orientation_wxyz"]))
        self.config = step
        self.sequence = sequence
        self.phase = "move"
        self.submitted = False
        self.orientation = None
        self.motion = HeldObjectMotion(
            yaw=step.get("yaw_rad", 0), orientation_wxyz=step.get("orientation_wxyz")
        )

    def reset(self, state):
        super().reset(state)
        self.gripper = state["robot"]["finger_gap"]
        self.robot_id = self.config.get("robot_id") or state["robot"]["robot_id"]
        self.orientation = (
            tuple(self.config["orientation_wxyz"])
            if self.config.get("skill") == "move" and "orientation_wxyz" in self.config
            else (
                tuple(state["robot"]["hand_quaternion"])
                if self.config.get("keep_orientation")
                else None
            )
        )
        self.arrived = False
        self.initial_command_id = None
        self.contact_lost_since = None
        self.task_guard_since = None
        saved = (
            getattr(self.sequence, "context", {})
            .get("measured_pose_bias", {})
            .get(self.config.get("object_id"), {})
            if self.config.get("measured_pose_feedback", False)
            else {}
        )
        self.pose_bias = list(saved.get("position", [0.0, 0.0, 0.0]))
        self.rotation_bias = tuple(saved.get("rotation", (1, 0, 0, 0)))
        self.previous_raw_pose = None
        self.previous_feedback_id = None
        self.last_motion_target = None
        self.last_object_target = None
        self.pending_settle_target = None
        self.settle_sample = None
        self.settle_retries = 0
        self.last_commanded_target = None
        self.completion_cancelled = False
        self.completion_dwell_sample = None
        self.completion_authorized_command_id = None
        self.until_completion_command_id = None
        if self.object_pose_recovery:
            self.submitted = False

    def recover_motion_failure(self, state, feedback):
        """Allow an explicitly opted-in task to replace a rejected move safely."""
        task = getattr(self.sequence, "task", None)
        recover = getattr(task, "expert_recover_move_failure", None)
        replacement = (
            recover(self.config, state, feedback, self.sequence.context) if recover else None
        )
        if replacement is None:
            return None
        if replacement.get("skill") == "move_object":
            replacement = dict(replacement)
            # Replan the same held object; task recovery chooses the alternate
            # path, while the normal planner still checks every collision.
            if replacement.get("object_id") != self.config.get("object_id"):
                raise ValueError("motion recovery cannot change the held object")
            if replacement.get("contacts", []) != self.config.get("contacts", []):
                raise ValueError("motion recovery cannot change collision permissions")
            self.__init__(replacement, self.sequence)
            self.reset(state)
            self.sequence.timeout = replacement.get("timeout_s")
            self.sequence.phase += ":replan"
            return Decision("cancel", reason="retry_collision_checked_motion")
        if replacement.get("skill") != "wait" or "condition" not in replacement:
            raise ValueError("motion recovery requires a held-object move or explicit wait")
        # A verified delivery wait is a different skill. In particular, do not
        # retain a preceding move's pose recovery or completion-cancel state.
        self.__init__(replacement, self.sequence)
        self.reset(state)
        self.sequence.timeout = replacement.get("timeout_s")
        self.sequence.phase += ":verified_fall_wait"
        return Decision("cancel", reason="wait_for_physical_delivery")

    def step(self, state, feedback):
        decision = self._step_motion(state, feedback)
        # Explicit width control replaces the previous skill's extra closing
        # effort. Otherwise opening can stall against a stale holding force.
        if self.config["skill"] == "set_gripper":
            effort = self.config.get("gripper_closing_effort_n", 0.0)
            return replace(
                decision, gripper_closing_effort_n=0.0 if decision.status == "failed" else effort
            )
        effort = self.config.get("gripper_closing_effort_n")
        if effort is not None:
            holding = state["entities"][self.config["object_id"]].get("grasped", False)
            decision = replace(
                decision,
                gripper_closing_effort_n=(
                    effort if holding and decision.status == "running" else 0.0
                ),
            )
        return decision

    def _step_motion(self, state, feedback):
        if self.object_pose_recovery:
            return self.object_pose_step(state, feedback)
        decision = super().step(state, feedback)
        if (
            self.settle_recovery is None
            or decision.action != "wait"
            or decision.status != "running"
            or feedback.status != "executing"
            or not feedback.trajectory_finished
            or self.last_motion_target is None
        ):
            self.settle_sample = None
            return decision
        if self.config.get("until") is not None and self.last_object_target is not None:
            item = state["entities"][self.config["object_id"]]
            distance = _distance(item["position"], self.last_object_target.position_m)
            _, angle = _orientation_action(
                item["orientation_wxyz"], self.last_object_target.orientation_wxyz
            )
            if distance < self.config.get("tolerance_m", 0.018) and angle < self.config.get(
                "orientation_tolerance_rad", 0.09
            ):
                self.sequence.context.setdefault("motion_segments", []).append(
                    dict(
                        command_id=feedback.command_id,
                        sim_time_s=state["sim_time_s"],
                        position_error_m=distance,
                        orientation_error_rad=angle,
                        reason="segment_reached",
                    )
                )
                # Only this measured segment has arrived. The skill's `until`
                # condition must still succeed before any lift or next phase.
                return Decision("cancel", reason="segment_reached")
        # A stationary endpoint can retain a contact-load tracking bias. Retry
        # this same segment through the planner; never mark it as arrived.
        robot = state["robot"]
        pose = Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"]))
        now = state["sim_time_s"]
        sample = self.settle_sample
        if sample is not None:
            _, angle = _orientation_action(pose.orientation_wxyz, sample[2].orientation_wxyz)
        if (
            sample is None
            or sample[0] != feedback.command_id
            or _distance(pose.position_m, sample[2].position_m) > 0.0001
            or angle > 0.001
        ):
            self.settle_sample = (feedback.command_id, now, pose)
            return decision
        if now - sample[1] < self.settle_recovery["wait_s"]:
            return decision
        if self.settle_retries >= self.settle_recovery["max_retries"]:
            self.failure = "motion did not settle after bounded corrections"
            return Decision("cancel", reason=self.failure, status="failed")
        self.pending_settle_target = self.object_motion_target(
            self.last_object_target.position_m, state, feedback
        )
        self.settle_retries += 1
        self.settle_sample = None
        self.sequence.context.setdefault("motion_recoveries", []).append(
            dict(
                command_id=feedback.command_id,
                sim_time_s=now,
                attempt=self.settle_retries,
                reason="settle_recovery",
                measured_position_m=list(pose.position_m),
                raw_target_position_m=list(self.last_motion_target.pose.position_m),
                corrected_position_m=list(self.pending_settle_target.pose.position_m),
            )
        )
        return Decision("cancel", reason="settle_recovery")

    def failure_diagnostics(self, state, feedback, reason):
        """Sparse synchronous evidence; the runtime persists it as an event."""
        if not self.object_pose_recovery:
            return None
        robot = state["robot"]
        item = state["entities"][self.config["object_id"]]
        hand = Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"]))
        tool = Pose(tuple(item["position"]), tuple(item["orientation_wxyz"]))

        def error(measured, target):
            if target is None:
                return None
            return dict(
                position_m=_distance(measured.position_m, target.position_m),
                orientation_rad=_orientation_action(
                    measured.orientation_wxyz, target.orientation_wxyz
                )[1],
            )

        return _diagnostic_values(
            dict(
                reason=reason,
                sim_time_s=state["sim_time_s"],
                skill_started_s=self.started_s,
                feedback_command_id=feedback.command_id,
                motion_status=feedback.status,
                trajectory_finished=feedback.trajectory_finished,
                correction_attempt=self.settle_retries,
                object_target=asdict(self.last_object_target) if self.last_object_target else None,
                raw_hand_target=asdict(self.last_motion_target.pose)
                if self.last_motion_target
                else None,
                commanded_hand_target=(
                    asdict(self.last_commanded_target.pose) if self.last_commanded_target else None
                ),
                measured_hand=asdict(hand),
                measured_object=asdict(tool),
                object_error=error(tool, self.last_object_target),
                hand_error=error(
                    hand, self.last_commanded_target.pose if self.last_commanded_target else None
                ),
                pose_bias=dict(position=list(self.pose_bias), rotation=list(self.rotation_bias)),
                joint_pos=list(robot.get("joint_pos", ())),
                contact_force_n=dict(item.get("contact_force_n") or {}),
                support_contact_n=dict(item.get("support_contact_n") or {}),
            )
        )

    def submit_object_target(self, target, state, feedback):
        # Tool error is authoritative. A rotation about the hand can cancel its
        # translation even while the tool root remains outside its tolerance.
        self.last_commanded_target = target
        self.completion_cancelled = False
        self.until_completion_command_id = None
        decision = target_decision(replace(target, require_motion=True), state, self.gripper_width)
        self.gripper_width = decision.gripper_width_m
        self.command_phase = self.phase
        return replace(
            decision,
            diagnostics=self.failure_diagnostics(state, feedback, "object_target_requested"),
        )

    def object_until_completion_ready(self, state, feedback):
        """Opt-in delivery condition may stop a gated move, with a fresh cancel ack."""
        condition = self.config.get("until")
        if condition is None:
            return False
        # Recheck on every tick, including the cancellation acknowledgement.
        # A transient contact must not leave a latched permission to advance.
        if not self.sequence.condition(condition, state):
            self.until_completion_command_id = None
            return False
        authorized = self.until_completion_command_id
        if authorized is not None:
            return feedback.status == "cancelled" and feedback.command_id == authorized + 1
        if feedback.status in {"planning", "executing", "gripping"}:
            self.completion_dwell_sample = None
            self.completion_authorized_command_id = None
            self.until_completion_command_id = feedback.command_id
            return True
        # An earlier condition was revoked during our cancellation. Resume the
        # bounded pose recovery rather than accepting that stale cancellation.
        return not self.completion_cancelled

    def object_completion_ready(self, state, feedback):
        reached = self.complete(state)
        if not self.trajectory_completion_dwell_s:
            return reached
        # Executor.cancel increments its command ID and clears trajectory_finished.
        # Accept only our authorized cancel acknowledgement, and recheck tool pose.
        if (
            reached
            and self.completion_cancelled
            and self.completion_authorized_command_id is not None
            and feedback.status == "cancelled"
            and feedback.command_id == self.completion_authorized_command_id + 1
        ):
            return True
        if (
            not reached
            or not feedback.trajectory_finished
            or feedback.status not in {"executing", "succeeded"}
        ):
            self.completion_dwell_sample = None
            self.completion_authorized_command_id = None
            return False
        sample = self.completion_dwell_sample
        if sample is None or sample[0] != feedback.command_id:
            self.completion_dwell_sample = (feedback.command_id, state["sim_time_s"])
            self.completion_authorized_command_id = None
        if (
            state["sim_time_s"] - self.completion_dwell_sample[1] + 1e-9
            < self.trajectory_completion_dwell_s
        ):
            return False
        self.completion_authorized_command_id = feedback.command_id
        return True

    def object_pose_step(self, state, feedback):
        """Bound all corrections of one fixed object pose, including joint success."""
        self.observe(state, feedback)
        if self.failure or feedback.status == "failed":
            return Decision(
                "cancel",
                reason=self.failure or feedback.error,
                status="failed",
                diagnostics=self.failure_diagnostics(state, feedback, "motion_failed"),
            )
        if self.object_until_completion_ready(state, feedback):
            active = feedback.status in {"planning", "executing", "gripping"}
            self.completion_cancelled = active
            return Decision(
                "cancel" if active else "wait",
                reason="skill_complete",
                status="running" if active else "succeeded",
                diagnostics=self.failure_diagnostics(state, feedback, "object_until_reached"),
            )
        if self.until_completion_command_id is not None:
            # Only the matching acknowledgement can finish an authorized stop;
            # an unrelated feedback ID cannot advance or trigger a second cancel.
            return Decision()
        if self.object_completion_ready(state, feedback):
            active = feedback.status in {"planning", "executing", "gripping"}
            self.completion_cancelled = active
            return Decision(
                "cancel" if active else "wait",
                reason="skill_complete",
                status="running" if active else "succeeded",
                diagnostics=self.failure_diagnostics(state, feedback, "object_target_reached"),
            )
        if (
            self.trajectory_completion_dwell_s
            and self.complete(state)
            and feedback.trajectory_finished
            and feedback.status in {"executing", "succeeded"}
        ):
            # An in-tolerance endpoint is awaiting its completion dwell, not correction.
            self.settle_sample = None
            return Decision()
        if self.last_motion_target is None:
            return self.submit_object_target(
                self.advance(state, feedback=feedback), state, feedback
            )
        if self.pending_settle_target is not None:
            target, self.pending_settle_target = self.pending_settle_target, None
            return self.submit_object_target(target, state, feedback)
        finished = (
            feedback.status in {"executing", "succeeded"} and feedback.trajectory_finished
        ) or (feedback.status == "cancelled" and self.completion_cancelled)
        if not finished:
            self.settle_sample = None
            return Decision()

        robot = state["robot"]
        pose = Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"]))
        now, sample = state["sim_time_s"], self.settle_sample
        if (
            sample is None
            or sample[0] != feedback.command_id
            or _distance(pose.position_m, sample[2].position_m) > 0.0001
            or _orientation_action(pose.orientation_wxyz, sample[2].orientation_wxyz)[1] > 0.001
        ):
            self.settle_sample = (feedback.command_id, now, pose)
            return Decision()
        if now - sample[1] < self.settle_recovery["wait_s"]:
            return Decision()
        evidence = self.failure_diagnostics(state, feedback, "object_pose_correction")
        if self.settle_retries >= self.settle_recovery["max_retries"]:
            self.failure = "object pose did not converge after bounded corrections"
            evidence["reason"] = "object_pose_corrections_exhausted"
            return Decision("cancel", reason=self.failure, status="failed", diagnostics=evidence)
        self.pending_settle_target = self.object_motion_target(
            self.last_object_target.position_m, state, feedback
        )
        self.settle_retries += 1
        self.settle_sample = None
        evidence["next_correction_attempt"] = self.settle_retries
        evidence["next_raw_hand_target"] = asdict(self.last_motion_target.pose)
        evidence["next_commanded_hand_target"] = asdict(self.pending_settle_target.pose)
        evidence["next_pose_bias"] = dict(
            position=list(self.pose_bias), rotation=list(self.rotation_bias)
        )
        # Cancelling a finished command still gives the next correction a fresh
        # command id. Do not reset this skill's clock, target or retry counter.
        return Decision(
            "cancel", reason="object_pose_correction", diagnostics=_diagnostic_values(evidence)
        )

    def measured_pose_target(self, target, state, feedback):
        """Correct bounded tracking bias between completed, collision-checked moves."""
        if not self.config.get("measured_pose_feedback", False):
            return target
        if (
            self.previous_raw_pose is not None
            and feedback.trajectory_finished
            and feedback.command_id != self.previous_feedback_id
        ):
            robot = state["robot"]
            self.pose_bias = [
                self.pose_bias[i]
                + 0.5 * (self.previous_raw_pose.position_m[i] - robot["hand_position"][i])
                for i in range(3)
            ]
            length = sqrt(sum(v * v for v in self.pose_bias))
            if length > 0.015:
                self.pose_bias = [v * 0.015 / length for v in self.pose_bias]
            correction, angle = _orientation_action(
                robot["hand_quaternion"], self.previous_raw_pose.orientation_wxyz
            )
            length = sqrt(sum(v * v for v in correction[1:]))
            if length > 1e-9:
                half_step = (
                    cos(angle / 4),
                    *(v * sin(angle / 4) / length for v in correction[1:]),
                )
                self.rotation_bias = multiply(half_step, self.rotation_bias)
            correction, angle = _orientation_action((1, 0, 0, 0), self.rotation_bias)
            if angle > 0.12:
                length = sqrt(sum(v * v for v in correction[1:]))
                self.rotation_bias = (cos(0.06), *(v * sin(0.06) / length for v in correction[1:]))
            if hasattr(self.sequence, "context"):
                self.sequence.context.setdefault("measured_pose_bias", {})[
                    self.config["object_id"]
                ] = dict(position=list(self.pose_bias), rotation=list(self.rotation_bias))
        self.previous_raw_pose = target.pose
        self.previous_feedback_id = feedback.command_id
        return replace(
            target,
            pose=Pose(
                tuple(v + b for v, b in zip(target.pose.position_m, self.pose_bias)),
                multiply(self.rotation_bias, target.pose.orientation_wxyz),
            ),
        )

    def complete(self, state):
        c = self.config
        if self.object_pose_recovery:
            item = state["entities"][c["object_id"]]
            return (
                self.submitted
                and self.last_object_target is not None
                and _distance(item["position"], self.last_object_target.position_m)
                < c.get("tolerance_m", 0.018)
                and _orientation_action(
                    item["orientation_wxyz"], self.last_object_target.orientation_wxyz
                )[1]
                < c.get("orientation_tolerance_rad", 0.09)
            )
        if c.get("until") is not None:
            if c.get("require_motion_complete", False) and not self.arrived:
                return False
            return self.sequence.condition(c["until"], state)
        if c["skill"] == "set_gripper":
            return abs(state["robot"]["finger_gap"] - c["width_m"]) < 0.002
        if c["skill"] == "wait":
            return self.sequence.condition(c["condition"], state)
        if c["skill"] == "seat":
            return False
        if "goal" in c:
            return self.submitted and self.arrived
        # Free-space movement waits for trajectory completion by default. An
        # explicit false preserves pose-based completion in collected recipes.
        # Contact/until conditions above retain their separate stop semantics.
        if (
            c["skill"] in {"move", "move_object"}
            and c.get("require_motion_complete", True)
            and not self.arrived
        ):
            return False
        reference = state["robot"]["finger_mid_position"]
        if c["skill"] == "move_object":
            reference = state["entities"][c["object_id"]]["position"]
        elif "reference" in c:
            reference = state["process"]["geometry"][c["reference"]]
        angle = 0
        if c["skill"] == "move_object":
            _, angle = self.motion.rotation(state["entities"][c["object_id"]])
        return (
            self.submitted
            and angle < c.get("orientation_tolerance_rad", 0.09)
            and _distance(reference, self.target(state)) < c.get("tolerance_m", 0.018)
        )

    def observe(self, state, feedback):
        if self.config["skill"] == "move_object":
            obj = state["entities"][self.config["object_id"]]
            if obj.get("grasped") is False:
                now = state["sim_time_s"]
                if self.contact_lost_since is None:
                    self.contact_lost_since = now
                elif now - self.contact_lost_since > 0.25:
                    self.failure = "held object grasp lost"
            else:
                self.contact_lost_since = None
        task = getattr(self.sequence, "task", None)
        guard = getattr(task, "expert_motion_issue", None)
        issue = guard(self.config, state) if guard else None
        if issue:
            dwell = getattr(task, "expert_motion_issue_dwell_s", lambda step: 0.1)(self.config)
            if self.task_guard_since is None:
                self.task_guard_since = state["sim_time_s"]
            elif state["sim_time_s"] - self.task_guard_since + 1e-9 >= dwell:
                self.failure = issue
        else:
            self.task_guard_since = None
        if self.initial_command_id is None:
            self.initial_command_id = feedback.command_id
        self.arrived = (
            feedback.status == "succeeded"
            and self.submitted
            and feedback.command_id != self.initial_command_id
        )

    def contact_complete(self, state, feedback):
        return self.config.get("until") is not None and self.complete(state)

    def target(self, state):
        c = self.config
        if "target_query" in c:
            return self.sequence.task.expert_target(
                c["target_query"], state, self.sequence.context, c
            )
        if "position_m" in c:
            return list(c["position_m"])
        if c.get("target_id"):
            p = list(state["entities"][c["target_id"]]["position"])
        else:
            p = list(state["robot"]["finger_mid_position"])
        offset = c.get("offset_m", [0, 0, 0])
        p = [p[i] + offset[i] for i in range(3)]
        if "height_m" in c:
            p[2] = c["height_m"]
        return p

    def object_motion_target(self, center, state, feedback):
        """Re-measure the held-object relation, including any contact-load slip."""
        c = self.config
        target = self.motion.move_object(
            state,
            c["object_id"],
            center,
            contacts=tuple((e, tuple(links)) for e, links in c.get("contacts", [])),
            feedback=feedback,
            linear_axis=c.get("linear_axis"),
        )
        target = replace(
            target,
            time_scale=c.get("time_scale", target.time_scale),
            linear_speed_m_s=c.get("linear_speed_m_s"),
            path_position_cost_scale=c.get("path_position_cost_scale", 0.0),
            orientation_path_tolerance_rad=c.get(
                "orientation_path_tolerance_rad", target.orientation_path_tolerance_rad
            ),
            position_tolerance_m=min(
                target.position_tolerance_m, c.get("tolerance_m", target.position_tolerance_m)
            ),
            orientation_tolerance_rad=min(
                target.orientation_tolerance_rad,
                c.get("orientation_tolerance_rad", target.orientation_tolerance_rad),
            ),
        )
        path_query = getattr(getattr(self.sequence, "task", None), "expert_motion_path", None)
        if path_query is not None:
            target = replace(target, fixed_point_path=path_query(c, state, self.sequence.context))
        self.last_motion_target = target
        return self.measured_pose_target(target, state, feedback)

    def advance(self, state, *, feedback):
        c = self.config
        kind = c["skill"]
        self.submitted = True
        if getattr(self, "pending_settle_target", None) is not None:
            target, self.pending_settle_target = self.pending_settle_target, None
            return target
        if kind == "set_gripper":
            return Decision("submit", GripperGoal(self.robot_id, c["width_m"]))
        if kind == "wait":
            if "position_m" in c or "target_id" in c:
                return cartesian_target(
                    state,
                    self.target(state),
                    (1, 0, 0, 0),
                    c.get("grip", 0),
                    held=c.get("object_id"),
                )
            return None
        if "goal" in c:
            g = c["goal"]
            goal = (
                EEGoal(
                    self.robot_id,
                    Pose(g["position_m"], g["orientation_wxyz"]),
                    time_scale=self.time_scale,
                )
                if "position_m" in g
                else JointGoal(self.robot_id, g["joint_names"], g["positions_rad"])
            )
            return Decision(
                "submit",
                goal,
                held=c.get("object_id"),
                contacts=tuple((entity, tuple(links)) for entity, links in c.get("contacts", ())),
            )
        contacts = tuple((e, tuple(links)) for e, links in c.get("contacts", []))
        if kind in {"move_object", "seat"}:
            target = self.target(state)
            if c.get("target_id") and c.get("predict_target", True):
                velocity = state["entities"][c["target_id"]].get("velocity", (0, 0, 0))
                target = [target[i] + feedback.planning_horizon_s * velocity[i] for i in range(3)]
            if (
                c.get("hold_at_target_until_ready", False)
                and feedback.status == "succeeded"
                and feedback.matches_phase
            ):
                item = state["entities"][c["object_id"]]
                _, angle = self.motion.rotation(item)
                if _distance(item["position"], target) < c.get(
                    "tolerance_m", 0.018
                ) and angle < c.get("orientation_tolerance_rad", 0.09):
                    # Preserve the completed trajectory's drive target while the
                    # original until predicate accumulates its physical dwell.
                    # Drift outside tolerance resumes collision-checked planning.
                    return Decision()
            if self.settle_recovery is not None:
                item = state["entities"][c["object_id"]]
                rotation, _ = self.motion.rotation(item)
                self.last_object_target = Pose(
                    tuple(target), multiply(rotation, item["orientation_wxyz"])
                )
            target = self.object_motion_target(target, state, feedback)
            self.settle_retries = 0
            self.settle_sample = None
            return target
        rotation, _ = _gripper_orientation(state["robot"]["hand_quaternion"], c.get("yaw_rad", 0))
        if self.orientation is not None:
            rotation, _ = _orientation_action(state["robot"]["hand_quaternion"], self.orientation)
        reference = None
        if "reference" in c:
            reference = state["process"]["geometry"][c["reference"]]
        if c.get("upright", False):
            rotation = upright_correction(rotation, state["entities"][c["object_id"]]["rotation"])
        return cartesian_target(
            state,
            self.target(state),
            rotation,
            c.get("grip", 0),
            reference=reference,
            held=c.get("object_id"),
            contacts=contacts,
            linear_axis=c.get("linear_axis"),
            time_scale=self.time_scale,
        )
