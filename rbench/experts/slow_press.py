"""Optional physical, speed-limited axial press with a separate contact search."""

from dataclasses import dataclass
from math import isfinite

from rbench.experts.base import Decision, Skill
from rbench.experts.geometry import _distance, _gripper_orientation, cartesian_target
from rbench.motion.types import EEGoal, MotionFeedback, Pose


@dataclass(frozen=True)
class SlowPressSettings:
    approach_height_m: float
    retreat_height_m: float
    stroke_m: float
    speed_m_s: float = 0.0009
    fingertip_offset_m: float = 0.054
    precontact_clearance_m: float = 0.003
    search_penetration_m: float = 0.001
    end_margin_m: float = 0.0002
    contact_force_n: float = 0.1

    def __post_init__(self):
        if any(
            type(v) not in (int, float) or not isfinite(v) or v <= 0 for v in vars(self).values()
        ):
            raise ValueError("slow press settings require positive finite values")


class SlowPressSkill(Skill):
    """Only the robot receives movement goals; no command drives the pressed body."""

    def __init__(self, entity_id, settings, *, until):
        self.entity_id = entity_id
        self.settings = SlowPressSettings(**settings)
        self.until = until
        self.phase = "approach"

    def reset(self, state):
        super().reset(state)
        self.initial_q = state["entities"][self.entity_id]["displacement_m"]
        self.precontact_target = None
        self.touch_target = None
        self.push_target = None

    def touching(self, state):
        force = state["entities"][self.entity_id].get("contact_force_n") or {}
        return (
            max(force.get("left_finger_n", 0), force.get("right_finger_n", 0))
            > self.settings.contact_force_n
        )

    def complete(self, state):
        return self.phase == "done"

    def contact_complete(self, state, feedback):
        return (self.phase in {"touch", "push"} and self.until(state)) or (
            self.phase in {"precontact", "touch"} and self.touching(state)
        )

    def direct_target(self, state, position, correction, speed=None):
        # Micro-motion must not be consumed by target_decision's generic 3 mm
        # arrival tolerance. It still uses the normal planner and contact masks.
        target = cartesian_target(state, position, correction, -1, linear_axis="z")
        self.command_phase = self.phase
        self.complete_when = None
        return Decision(
            "submit",
            EEGoal(
                state["robot"]["robot_id"], target.pose, state["robot"]["tool_frame"], "z", speed
            ),
            contacts=((self.entity_id, tuple(state["robot"]["finger_links"])),),
        )

    def advance(self, state, *, feedback=MotionFeedback()):
        obj = state["entities"][self.entity_id]
        handle = obj.get("handle_position", obj["position"])
        finger = state["robot"]["finger_mid_position"]
        correction, error = _gripper_orientation(state["robot"]["hand_quaternion"], 0)
        if self.until(state) and self.phase not in {"retreat", "done"}:
            self.phase = "retreat"
        if self.phase == "approach":
            target = (*handle[:2], self.settings.approach_height_m)
            # A repeated press can start near the approach pose with the fingers
            # still open after retreat. Complete closure before changing phase:
            # Skill.step discards CartesianTarget commands on a phase change.
            if (
                _distance(finger, target) < 0.008
                and error < 0.03
                and state["robot"]["finger_gap"] <= 0.002
            ):
                pose = cartesian_target(state, finger, correction, -1).pose
                offset = Pose((0, 0, 0), pose.orientation_wxyz).apply(
                    (0, 0, self.settings.fingertip_offset_m)
                )
                self.precontact_target = tuple(
                    handle[i] - offset[i] + (self.settings.precontact_clearance_m if i == 2 else 0)
                    for i in range(3)
                )
                self.touch_target = (
                    *self.precontact_target[:2],
                    self.precontact_target[2]
                    - self.settings.precontact_clearance_m
                    - self.settings.search_penetration_m,
                )
                self.phase = "precontact"
            return cartesian_target(
                state,
                target,
                correction,
                -1,
                contacts=((self.entity_id, tuple(state["robot"]["finger_links"])),),
            )
        if self.phase == "precontact":
            if self.touching(state) or feedback.contact_arrived:
                self.failure = "contact occurred before the speed-limited phase"
                return Decision()
            if feedback.arrived:
                tip_offset = Pose((0, 0, 0), tuple(state["robot"]["hand_quaternion"])).apply(
                    (0, 0, self.settings.fingertip_offset_m)
                )
                tip = tuple(finger[i] + tip_offset[i] for i in range(3))
                gap = tip[2] - handle[2]
                lateral = _distance((*tip[:2], 0), (*handle[:2], 0))
                # Joint settling can leave the hand slightly above the target.
                # Enter search from that measured safe pose, without moving the
                # frozen search endpoint or accepting a below-surface shortcut.
                if (
                    lateral > 0.001
                    or not 0.001 <= gap <= self.settings.precontact_clearance_m + 0.005
                ):
                    self.failure = "precontact tip outside safe search corridor"
                else:
                    self.phase = "touch"
                return Decision()
            return self.direct_target(state, self.precontact_target, correction)
        if self.phase == "touch":
            if self.touching(state) or feedback.contact_arrived:
                # Freeze the actual contact frame. Account for liquid already
                # delivered while finding contact; do not request a fresh dose.
                moved = max(0, obj["displacement_m"] - self.initial_q)
                remaining = max(0, self.settings.stroke_m - moved)
                self.push_target = (*finger[:2], finger[2] - remaining - self.settings.end_margin_m)
                self.phase = "push"
                return Decision()
            if feedback.arrived:
                self.failure = "no physical contact within search travel"
                return Decision()
            return self.direct_target(state, self.touch_target, correction, self.settings.speed_m_s)
        if self.phase == "push":
            if feedback.arrived:
                self.failure = "actual dose not reached within the fixed push travel"
                return Decision()
            return self.direct_target(state, self.push_target, correction, self.settings.speed_m_s)
        target = (*handle[:2], self.settings.retreat_height_m)
        if _distance(finger, target) < 0.008:
            self.phase = "done"
        return cartesian_target(
            state,
            target,
            correction,
            1,
            contacts=((self.entity_id, tuple(state["robot"]["finger_links"])),),
        )
