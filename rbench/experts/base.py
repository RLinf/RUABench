"""Skills return decisions; the runtime owns the clock, planner and robot."""

from dataclasses import dataclass, replace

from rbench.motion.types import MotionGoal


class ExpertStepUnavailable(Exception):
    """A task cannot prepare a feasible expert step in the measured scene."""


@dataclass(frozen=True)
class Decision:
    action: str = "wait"
    goal: MotionGoal | None = None
    gripper_width_m: float | None = None
    contacts: tuple = ()
    held: str | None = None
    reason: str | None = None
    status: str = "running"
    tool_command: tuple[str, float, float] | None = None
    gripper_closing_effort_n: float | None = None
    arrival_time_s: float | None = None
    diagnostics: dict | None = None


class Skill:
    decision_interval_s = 0.05

    def reset(self, state):
        self.started_s = state["sim_time_s"]
        self.next_decision_s = self.started_s
        self.command_phase = None
        self.complete_when = None
        self.gripper_width = None
        self.failure = None
        self.consumed_contact = None

    def observe(self, state, feedback):
        pass

    def complete(self, state):
        return False

    def contact_complete(self, state, feedback):
        return False

    def step(self, state, feedback):
        self.observe(state, feedback)
        if self.failure or feedback.status == "failed":
            return Decision(
                "cancel" if feedback.status in {"planning", "executing", "gripping"} else "wait",
                reason=self.failure or feedback.error,
                status="failed",
            )
        if self.complete(state):
            if feedback.status in {"planning", "executing", "gripping"}:
                return Decision("cancel", reason="skill_complete")
            return Decision(status="succeeded")
        if self.failure:
            return Decision(reason=self.failure, status="failed")
        reached = (
            self.complete_when(state)
            if self.complete_when is not None and feedback.trajectory_finished
            else self.contact_complete(state, feedback)
            if self.complete_when is None
            else False
        )
        if feedback.status == "executing" and reached:
            return Decision("cancel", reason="contact_complete")
        if feedback.status in {"planning", "executing", "gripping"}:
            return Decision()
        if state["sim_time_s"] < self.next_decision_s:
            return Decision()
        self.next_decision_s = state["sim_time_s"] + self.decision_interval_s
        before = self.phase
        feedback = replace(
            feedback,
            matches_phase=self.command_phase == before,
            contact_arrived=feedback.contact_arrived
            and feedback.command_id != self.consumed_contact,
        )
        target = self.advance(state, feedback=feedback)
        if feedback.contact_arrived:
            self.consumed_contact = feedback.command_id
        if self.failure:
            return Decision(reason=self.failure, status="failed")
        if isinstance(target, Decision):
            return target
        if target is None or before != self.phase:
            return Decision()
        from rbench.experts.geometry import target_decision

        decision = target_decision(target, state, self.gripper_width)
        self.gripper_width = decision.gripper_width_m
        self.command_phase = self.phase
        self.complete_when = target.complete_when
        return decision
