"""Physical handle and button operations; no task workflow orchestration."""

from dataclasses import dataclass, fields, replace
from math import cos, isfinite, sin

from rbench.experts.base import Skill
from rbench.experts.geometry import (
    _distance,
    _gripper_orientation,
    _orientation_action,
    cartesian_target,
)
from rbench.motion.types import MotionFeedback, Pose
from rbench.task.shared.predicates import goal_satisfied as goal_satisfied


@dataclass(frozen=True)
class HandleSettings:
    approach_height_m: float = 1.10
    grasp_frame: str = "initial"
    track_hinge_during_grip: bool = False
    grasp_height_offset_m: float = 0.025
    close_duration_s: float = 0.6
    release_duration_s: float = 0.45
    stable_duration_s: float = 0.35
    retreat_height_m: float = 1.10
    travel_margin_m: float = 0.007
    closing_preload_m: float = 0.0
    gripper_yaw_rad: float = 0.0
    retreat_yaw_rad: float = 0.0
    retreat_xy_m: tuple[float, float] | None = None
    grasp_offset_xy_m: tuple[float, float] = (0.0, 0.0)
    grasp_local_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    retreat_local_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_step_rad: float = 0.15
    turn_orientation_path_tolerance_rad: float | None = None
    turn_linear_axis: str | None = None
    confirm_turn_step_contact: bool = False
    slide_step_m: float | None = None
    linear_axis: str | None = None
    descent_linear_axis: str | None = None
    descent_tolerance_m: float = 0.014
    grasp_orientation_wxyz: tuple[float, float, float, float] | None = None
    gripper_open_width_m: float | None = None
    approach_offset_m: tuple[float, float, float] | None = None
    world_approach_offset_m: tuple[float, float, float] | None = None
    world_retract_offset_m: tuple[float, float, float] | None = None

    def __post_init__(self):
        guard = self.turn_orientation_path_tolerance_rad
        if guard is not None and (
            type(guard) not in (int, float)
            or not isfinite(guard)
            or not 0 < guard < 1.5707963267948966
        ):
            raise ValueError("turn_orientation_path_tolerance_rad must be finite and in (0, pi/2)")
        if type(self.confirm_turn_step_contact) is not bool:
            raise ValueError("confirm_turn_step_contact must be a boolean")
        if type(self.track_hinge_during_grip) is not bool:
            raise ValueError("track_hinge_during_grip must be a boolean")
        if self.grasp_frame not in {"initial", "hinge", "world"}:
            raise ValueError("grasp_frame must be initial, hinge or world")
        offset = self.world_retract_offset_m
        if offset is not None and (
            not isinstance(offset, (list, tuple))
            or len(offset) != 3
            or any(type(v) not in (int, float) or not isfinite(v) for v in offset)
            or not any(offset)
        ):
            raise ValueError("world_retract_offset_m requires a finite nonzero world XYZ vector")
        offset = self.world_approach_offset_m
        if offset is not None and (
            not isinstance(offset, (list, tuple))
            or len(offset) != 3
            or any(type(v) not in (int, float) or not isfinite(v) for v in offset)
            or not any(offset)
        ):
            raise ValueError("world_approach_offset_m requires a finite nonzero world XYZ vector")
        if offset is not None and self.approach_offset_m is not None:
            raise ValueError("choose either local or world approach offset")
        width = self.gripper_open_width_m
        if width is not None and (
            type(width) not in (int, float) or not isfinite(width) or width <= 0
        ):
            raise ValueError("gripper_open_width_m must be positive and finite")
        q = self.grasp_orientation_wxyz
        if q is not None and (
            len(q) != 4
            or any(type(v) not in (int, float) or not isfinite(v) for v in q)
            or abs(sum(v * v for v in q) - 1) > 1e-6
        ):
            raise ValueError("grasp_orientation_wxyz requires a unit wxyz quaternion")
        for name in ("linear_axis", "descent_linear_axis", "turn_linear_axis"):
            if getattr(self, name) not in {None, "x", "y", "z"}:
                raise ValueError(f"{name} must be x, y, z or None")
        for name, size in (
            ("retreat_xy_m", 2),
            ("grasp_offset_xy_m", 2),
            ("grasp_local_offset_m", 3),
            ("retreat_local_offset_m", 3),
            ("approach_offset_m", 3),
        ):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, (list, tuple))
                or len(value) != size
                or any(type(v) not in (int, float) or not isfinite(v) for v in value)
            ):
                count = "two" if size == 2 else "three"
                raise ValueError(f"{name} requires {count} finite values")
        if self.grasp_offset_xy_m is None:
            raise ValueError("grasp_offset_xy_m requires two finite values")
        if self.slide_step_m is not None and (
            type(self.slide_step_m) not in (int, float)
            or not isfinite(self.slide_step_m)
            or self.slide_step_m <= 0
        ):
            raise ValueError("slide_step_m must be positive and finite")
        if any(
            type(getattr(self, f.name)) not in (int, float)
            or not isfinite(getattr(self, f.name))
            or (
                getattr(self, f.name) < 0
                if f.name
                in {
                    "gripper_yaw_rad",
                    "retreat_yaw_rad",
                    "closing_preload_m",
                    "grasp_height_offset_m",
                }
                else getattr(self, f.name) <= 0
            )
            for f in fields(self)
            if f.name
            not in {
                "retreat_xy_m",
                "grasp_frame",
                "track_hinge_during_grip",
                "confirm_turn_step_contact",
                "turn_orientation_path_tolerance_rad",
                "turn_linear_axis",
                "grasp_offset_xy_m",
                "grasp_local_offset_m",
                "retreat_local_offset_m",
                "slide_step_m",
                "linear_axis",
                "descent_linear_axis",
                "grasp_orientation_wxyz",
                "gripper_open_width_m",
                "approach_offset_m",
                "world_approach_offset_m",
                "world_retract_offset_m",
            }
        ):
            raise ValueError("handle settings must be positive and finite")


def _mechanism_orientation(current, settings, yaw):
    if settings.grasp_orientation_wxyz is not None:
        return _orientation_action(current, settings.grasp_orientation_wxyz)
    return _gripper_orientation(current, yaw)


class HandleSkill(Skill):
    """Pull a slider through contact. An optional world-space approach offset
    is measured from the configured grasp midpoint and reversed before lifting.
    """

    def __init__(self, goal, settings=None, *, keep_grasp=False):
        if type(keep_grasp) is not bool:
            raise ValueError("keep_grasp must be boolean")
        self.keep_grasp = keep_grasp
        self.goal, self.settings = goal, HandleSettings(**(settings or {}))
        self.phase, self.phase_started_s = "approach", 0.0
        self.stable_since = None
        self.retreat_stage = 0
        self.approach_retracted = False

    def reset(self, state):
        super().reset(state)
        if not getattr(self, "continuing", False):
            self.phase = "approach"
        self.continuing = False
        self.approach_retracted = False
        self.phase_started_s = state["sim_time_s"]

    def _phase(self, name, now):
        self.phase, self.phase_started_s = name, now

    def _held_goal_satisfied(self, state, *, feedback=MotionFeedback()):
        threshold = self.goal.threshold_m
        if threshold is None:
            threshold = 0.135 if self.goal.kind == "open" else 0.015
        margin = min(self.settings.travel_margin_m / 2, 0.001)
        threshold += -margin if self.goal.kind == "open" else margin
        return goal_satisfied(replace(self.goal, threshold_m=threshold), state)

    def operation_ready(self, state, *, feedback=MotionFeedback()):
        return self.phase == "hold" and self._held_goal_satisfied(state, feedback=feedback)

    def retarget(self, goal, state, *, keep_grasp=False, feedback=MotionFeedback()):
        """Continue an acquired handle operation on the same mechanism."""
        if goal.target != self.goal.target or goal.kind not in {"open", "close"}:
            raise ValueError("retarget requires an open/close goal on the same mechanism")
        if not self.operation_ready(state, feedback=feedback):
            raise ValueError("retarget requires a completed held operation")
        if type(keep_grasp) is not bool:
            raise ValueError("keep_grasp must be boolean")
        self.goal, self.keep_grasp = (goal, keep_grasp)
        self.stable_since, self.retreat_stage = (None, 0)
        self._phase("slide", state["sim_time_s"])

    def complete(self, state):
        if self.keep_grasp:
            return self.operation_ready(state)
        return (
            self.phase == "retreat"
            and state["sim_time_s"] - self.phase_started_s > 0.5
            and (state["robot"]["finger_mid_position"][2] > self.settings.retreat_height_m - 0.025)
            and state["robot"]["finger_gap"]
            > (
                self.settings.gripper_open_width_m - 0.003
                if self.settings.gripper_open_width_m is not None
                else 0.07
            )
        )

    def advance(self, state, *, feedback=MotionFeedback()):
        now = state["sim_time_s"]
        previous_phase = self.phase
        mechanism = state["entities"][self.goal.target]
        finger = state["robot"]["finger_mid_position"]
        handle = mechanism["handle_position"]
        yaw = (
            self.settings.retreat_yaw_rad
            if self.phase == "retreat" and self.retreat_stage == 2
            else self.settings.gripper_yaw_rad
        )
        rotation, error = _mechanism_orientation(
            state["robot"]["hand_quaternion"], self.settings, yaw
        )
        target = [
            handle[0] + self.settings.grasp_offset_xy_m[0],
            handle[1] + self.settings.grasp_offset_xy_m[1],
            handle[2] + self.settings.grasp_height_offset_m,
        ]
        grip = 1.0
        segment_goal = None
        if self.phase == "approach":
            if self.settings.world_approach_offset_m is None:
                target[2] = self.settings.approach_height_m
            else:
                target = [target[i] + self.settings.world_approach_offset_m[i] for i in range(3)]
            if _distance(finger, target) < 0.02 and error < 0.15:
                self._phase("descend", now)
        elif self.phase == "descend":
            if _distance(finger, target) < self.settings.descent_tolerance_m:
                self._phase("grip", now)
        elif self.phase == "grip":
            grip = -1.0
            target, rotation = (finger, (1, 0, 0, 0))
            if now - self.phase_started_s >= self.settings.close_duration_s:
                self._phase("slide", now)
        elif self.phase == "slide":
            grip = -1.0
            desired = -self.settings.closing_preload_m
            if self.goal.kind == "open":
                threshold = self.goal.threshold_m if self.goal.threshold_m is not None else 0.135
                desired = min(mechanism["travel_m"], threshold + self.settings.travel_margin_m)
            elif self.settings.closing_preload_m == 0:
                threshold = self.goal.threshold_m if self.goal.threshold_m is not None else 0.015
                desired = max(0.0, threshold - min(self.settings.travel_margin_m, threshold / 2))
            travel = desired - mechanism["displacement_m"]
            step = self.settings.slide_step_m
            if step is not None and abs(travel) > step:
                direction = 1 if travel > 0 else -1
                travel = direction * step
                endpoint = mechanism["displacement_m"] + travel
                margin = min(self.settings.travel_margin_m, step / 4)
                segment_goal = replace(self.goal, threshold_m=endpoint - direction * margin)
            target = [target[i] + mechanism["axis"][i] * travel for i in range(3)]
            if step is not None:
                forecast = mechanism.get("joint_velocity_m_s", 0) * feedback.obstacle_horizon_s
                grasp_axis = sum(
                    (mechanism["axis"][i] * self.settings.grasp_offset_xy_m[i] for i in range(2))
                )
                if forecast * grasp_axis > 0 and abs(forecast) > min(
                    self.settings.travel_margin_m, step / 4
                ):
                    target, rotation = (finger, (1, 0, 0, 0))
            reached = goal_satisfied(self.goal, state)
            held_arrival = (
                self.keep_grasp
                and feedback.contact_arrived
                and self._held_goal_satisfied(state, feedback=feedback)
            )
            if self.keep_grasp and (reached or held_arrival):
                self._phase("hold", now)
            elif reached:
                if self.stable_since is None:
                    self.stable_since = now
                if now - self.stable_since >= self.settings.stable_duration_s:
                    self._phase("release", now)
            else:
                self.stable_since = None
        elif self.phase == "hold":
            target, rotation, grip = (finger, (1, 0, 0, 0), -1.0)
            if not self._held_goal_satisfied(state, feedback=feedback):
                self.stable_since = None
                self._phase("slide", now)
        elif self.phase == "release":
            released = True
            target, rotation = (finger, (1, 0, 0, 0))
            force = mechanism.get("contact_force_n") or {}
            released = (
                state["robot"].get("finger_gap", 0)
                >= (
                    self.settings.gripper_open_width_m - 0.003
                    if self.settings.gripper_open_width_m is not None
                    else 0.075
                )
                and min(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) <= 0.1
            )
            if now - self.phase_started_s >= self.settings.release_duration_s and released:
                self._phase("retreat", now)
        else:
            offset = (
                self.settings.world_retract_offset_m
                if self.settings.world_retract_offset_m is not None
                else self.settings.world_approach_offset_m
            )
            retracting = offset is not None and not self.approach_retracted
            if offset is not None:
                target = [target[i] + offset[i] for i in range(3)]
                if retracting and _distance(finger, target) < 0.01:
                    self.approach_retracted = True
            if not retracting:
                target[2] = self.settings.retreat_height_m
                if self.retreat_stage == 0 and finger[2] > target[2] - 0.025:
                    self.retreat_stage = 1 if self.settings.retreat_xy_m is not None else 2
                if self.retreat_stage >= 1 and self.settings.retreat_xy_m is not None:
                    target[:2] = self.settings.retreat_xy_m
                    if self.retreat_stage == 1 and _distance(finger, target) < 0.025:
                        self.retreat_stage = 2
        if previous_phase != self.phase:
            target, rotation = (finger, (1, 0, 0, 0))
            grip = -1.0 if self.phase in {"grip", "slide", "hold"} else 1.0
        return cartesian_target(
            state,
            target,
            rotation,
            grip,
            gripper_width_m=self.settings.gripper_open_width_m if grip > 0 else None,
            contacts=((self.goal.target, tuple(state["robot"]["finger_links"])),),
            linear_axis=(
                self.settings.linear_axis
                if self.phase == "slide"
                else self.settings.descent_linear_axis
                if self.phase == "descend"
                else None
            ),
            complete_when=(
                lambda observed: (
                    goal_satisfied(self.goal, observed)
                    or (segment_goal is not None and goal_satisfied(segment_goal, observed))
                )
            )
            if self.phase == "slide"
            else None,
        )


class HingeSkill(Skill):
    """Turn a passive hinge by physically pulling its handle along the measured arc.

    Optional ``until`` replaces angle-based completion while retaining the grasp.
    It is checked only during turning or holding, with bilateral finger contact.
    Without it, existing angle and retreat completion rules remain unchanged.
    """

    def __init__(
        self,
        target_id,
        angle_rad,
        settings=None,
        *,
        query=None,
        continue_grasp=False,
        keep_grasp=False,
        contacts=(),
        until=None,
    ):
        if type(angle_rad) not in (int, float) or not isfinite(angle_rad):
            raise ValueError("hinge angle must be finite radians")
        self.target_id, self.angle = target_id, angle_rad
        if type(keep_grasp) is not bool:
            raise ValueError("keep_grasp must be boolean")
        if until is not None and (not callable(until) or not keep_grasp):
            raise ValueError("hinge until requires a callable condition and keep_grasp")
        self.until = until
        self.until_reached = False
        self.keep_grasp = keep_grasp
        self.settings = HandleSettings(**(settings or {}))
        self.query, self.continue_grasp, self.contacts = query, continue_grasp, tuple(contacts)
        self.phase, self.phase_started_s = "approach", 0

    def reset(self, state):
        super().reset(state)
        self.phase = "turn" if self.continue_grasp else "approach"
        self.phase_started_s = state["sim_time_s"]
        self.until_reached = False
        self.contact_lost_since = None
        self.retreat_stage = 0
        self.retract_target = None
        self.retracted = not any(self.settings.retreat_local_offset_m)
        self.target_angle = None
        self.turn_step_target_angle = None
        self._completion_feedback = MotionFeedback()

    def observe(self, state, feedback):
        self._completion_feedback = feedback
        force = self.hinge(state).get("contact_force_n", {})
        if (
            (self.continue_grasp or self.settings.grasp_frame == "world" or self.until is not None)
            and (self.phase == "turn" or (self.until is not None and self.phase == "hold"))
            and min(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) <= 0.1
        ):
            now = state["sim_time_s"]
            if self.contact_lost_since is None:
                self.contact_lost_since = now
            elif now - self.contact_lost_since > 0.25:
                self.failure = "hinge grasp lost"
        else:
            self.contact_lost_since = None

    def complete(self, state):
        if getattr(self, "until", None) is not None:
            forces = self.hinge(state).get("contact_force_n") or {}
            held = min(forces.get("left_finger_n", 0), forces.get("right_finger_n", 0)) > 0.1
            if self.phase in {"turn", "hold"} and held:
                self.until_reached = self.until_reached or bool(self.until(state))
                return self.until_reached
            return False
        if self.keep_grasp and self.phase == "hold":
            hinge = self.hinge(state)
            forces = hinge.get("contact_force_n") or {}
            return (
                abs(hinge["angle_rad"] - self.angle) < 0.025
                and min(forces.get("left_finger_n", 0), forces.get("right_finger_n", 0)) > 0.1
            )
        if (
            self.phase != "retreat"
            or not self.retracted
            or self._completion_feedback.status != "succeeded"
        ):
            return False
        xy = self.settings.retreat_xy_m
        if xy is None:
            handle = self.hinge(state)["handle_position"]
            xy = tuple(handle[i] + self.settings.grasp_offset_xy_m[i] for i in range(2))
        target = (*xy, self.settings.retreat_height_m)
        _, error = _mechanism_orientation(
            state["robot"]["hand_quaternion"],
            self.grasp_settings(self.hinge(state)),
            self.settings.gripper_yaw_rad,
        )
        return (
            state["robot"]["finger_gap"]
            > (
                self.settings.gripper_open_width_m - 0.003
                if self.settings.gripper_open_width_m is not None
                else 0.075
            )
            and _distance(state["robot"]["finger_mid_position"], target) < 0.015
            and error < 0.15
        )

    def contact_complete(self, state, feedback=MotionFeedback()):
        angle = self.hinge(state)["angle_rad"]
        if self.settings.grasp_frame != "initial" and self.phase in {"approach", "descend"}:
            return self.target_angle is not None and abs(angle - self.target_angle) > 0.04
        if self.phase != "turn":
            return False
        if abs(angle - self.angle) < 0.025:
            return True
        if self.settings.confirm_turn_step_contact and self.turn_step_target_angle is not None:
            forces = self.hinge(state).get("contact_force_n") or {}
            return (
                abs(angle - self.turn_step_target_angle) < 0.025
                and min(forces.get("left_finger_n", 0), forces.get("right_finger_n", 0)) > 0.1
            )
        return False

    def grasp_settings(self, hinge):
        if self.settings.grasp_frame != "hinge":
            return self.settings
        from rbench.experts.geometry import multiply

        return replace(
            self.settings,
            grasp_orientation_wxyz=multiply(
                hinge["orientation_wxyz"], self.settings.grasp_orientation_wxyz
            ),
        )

    def hinge(self, state):
        return self.query(state) if self.query else state["entities"][self.target_id]

    def advance(self, state, *, feedback=MotionFeedback()):
        now, finger = state["sim_time_s"], state["robot"]["finger_mid_position"]
        hinge = self.hinge(state)
        rotation, error = _mechanism_orientation(
            state["robot"]["hand_quaternion"],
            self.grasp_settings(hinge),
            self.settings.gripper_yaw_rad,
        )
        measured_hand = Pose((0, 0, 0), tuple(state["robot"]["hand_quaternion"]))
        desired_hand = Pose((0, 0, 0), rotation).compose(measured_hand)
        local = self.settings.grasp_local_offset_m
        backoff = desired_hand.apply(local)
        point = [hinge["handle_position"][i] + backoff[i] for i in range(3)]
        point[0] += self.settings.grasp_offset_xy_m[0]
        point[1] += self.settings.grasp_offset_xy_m[1]
        point[2] += self.settings.grasp_height_offset_m
        grip = 1
        before = self.phase
        if self.phase in {"approach", "descend"}:
            self.target_angle = hinge["angle_rad"]
        if self.phase == "approach":
            local = self.settings.approach_offset_m
            world = self.settings.world_approach_offset_m
            if world is not None:
                point = [point[i] + world[i] for i in range(3)]
            elif local is not None:
                point = [
                    point[i] + sum(hinge["rotation"][i][j] * local[j] for j in range(3))
                    for i in range(3)
                ]
            else:
                point[2] = self.settings.approach_height_m
            if _distance(finger, point) < 0.02 and error < 0.15:
                self.phase = "descend"
        elif self.phase == "descend":
            if _distance(finger, point) < self.settings.descent_tolerance_m:
                self.phase = "grip"
        elif self.phase == "grip":
            grip = -1
            if not self.settings.track_hinge_during_grip:
                point, rotation = finger, (1, 0, 0, 0)
            force = hinge.get("contact_force_n") or {}
            if (
                now - self.phase_started_s >= self.settings.close_duration_s
                and min(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) > 0.1
            ):
                self.phase = "turn"
        elif self.phase == "turn":
            grip = -1
            delta = max(
                -self.settings.angular_step_rad,
                min(self.settings.angular_step_rad, self.angle - hinge["angle_rad"]),
            )
            self.turn_step_target_angle = hinge["angle_rad"] + delta
            turn = Pose((0, 0, 0), (cos(delta / 2), *(v * sin(delta / 2) for v in hinge["axis"])))
            if self.settings.grasp_frame == "world":
                backoff = measured_hand.apply(local)
                contact = tuple(finger[i] - backoff[i] - hinge["position"][i] for i in range(3))
                offset = turn.apply(contact)
                backoff = desired_hand.apply(local)
                point = [hinge["position"][i] + offset[i] + backoff[i] for i in range(3)]
            else:
                offset = turn.apply(tuple(finger[i] - hinge["position"][i] for i in range(3)))
                point = [hinge["position"][i] + offset[i] for i in range(3)]
                rotation = turn.orientation_wxyz
            if abs(self.angle - hinge["angle_rad"]) < 0.025:
                self.phase = "hold" if self.keep_grasp else "release"
        elif self.phase == "hold":
            point, rotation, grip = finger, (1, 0, 0, 0), -1
            forces = hinge.get("contact_force_n") or {}
            if (
                self.keep_grasp
                and abs(self.angle - hinge["angle_rad"]) >= 0.025
                and min(forces.get("left_finger_n", 0), forces.get("right_finger_n", 0)) > 0.1
            ):
                # A held handle can rebound after first reaching its angle.
                # Keep the original completion band and correct through the joint.
                self.phase = "turn"
        elif self.phase == "release":
            point, rotation = finger, (1, 0, 0, 0)
            if now - self.phase_started_s >= self.settings.release_duration_s and state["robot"][
                "finger_gap"
            ] > (
                self.settings.gripper_open_width_m - 0.003
                if self.settings.gripper_open_width_m is not None
                else 0.075
            ):
                offset = (
                    self.settings.world_retract_offset_m
                    if self.settings.world_retract_offset_m is not None
                    else self.settings.world_approach_offset_m
                )
                if offset is None:
                    self.phase = "retreat"
                else:
                    self.retract_target = tuple(finger[i] + offset[i] for i in range(3))
                    self.phase = "retract"
        elif self.phase == "retract":
            point, rotation = self.retract_target, (1, 0, 0, 0)
            if _distance(finger, point) < 0.014:
                self.phase = "retreat"
        else:
            retracting = not self.retracted
            if retracting:
                local = self.settings.retreat_local_offset_m
                point = [
                    point[i] + sum(hinge["rotation"][i][j] * local[j] for j in range(3))
                    for i in range(3)
                ]
                rotation = (1, 0, 0, 0)
                if _distance(finger, point) < 0.005:
                    self.retracted = True
            else:
                point[2] = self.settings.retreat_height_m
            if not retracting and self.settings.retreat_xy_m is not None:
                if self.retreat_stage < 2:
                    rotation = (1, 0, 0, 0)
                if self.retreat_stage == 0:
                    point[:2] = finger[:2]
                    if finger[2] >= point[2] - 0.015:
                        self.retreat_stage = 1
                if self.retreat_stage >= 1:
                    point[:2] = self.settings.retreat_xy_m
                    if self.retreat_stage == 1 and _distance(finger, point) < 0.015:
                        self.retreat_stage = 2
        if before != self.phase:
            self.phase_started_s = now
            point, rotation = finger, (1, 0, 0, 0)
            grip = -1 if self.phase in {"grip", "turn", "hold"} else 1
        contacts = self.contacts
        if self.phase != "approach" or self.settings.grasp_frame != "world":
            contacts = ((self.target_id, tuple(state["robot"]["finger_links"])),) + contacts
        return cartesian_target(
            state,
            point,
            rotation,
            grip,
            contacts=contacts,
            gripper_width_m=self.settings.gripper_open_width_m if grip > 0 else None,
            # Native mechanisms remain constrained to their world joint. A
            # movable assembly panel instead needs a carried collision cover.
            held=self.target_id
            if self.continue_grasp
            and self.phase == "turn"
            and state["entities"][self.target_id].get("role") != "mechanism"
            else None,
            linear_axis=(
                self.settings.turn_linear_axis
                if self.phase == "turn"
                else self.settings.descent_linear_axis
                if self.settings.world_approach_offset_m is not None
                and self.phase in {"descend", "retract"}
                else None
            ),
            complete_when=self.contact_complete if self.phase == "turn" else None,
            orientation_path_tolerance_rad=self.settings.turn_orientation_path_tolerance_rad
            if self.phase == "turn"
            else None,
            # Tool motion must resolve corrections outside the hinge's 0.025-rad
            # completion band; the generic 0.03-rad deadband can swallow them.
            orientation_tolerance_rad=0.0125 if self.phase == "turn" else 0.03,
        )


@dataclass(frozen=True)
class PressSettings:
    approach_height_m: float = 1.10
    contact_offset_m: float = 0.022
    retreat_height_m: float = 1.10
    collider_clearance_m: float = 0.045
    gripper_yaw_rad: float = 0.0

    def __post_init__(self):
        if type(self.gripper_yaw_rad) not in (int, float) or not isfinite(self.gripper_yaw_rad):
            raise ValueError("press gripper yaw must be finite")
        if any(
            not isfinite(v) or v <= 0
            for v in (
                self.approach_height_m,
                self.contact_offset_m,
                self.retreat_height_m,
                self.collider_clearance_m,
            )
        ):
            raise ValueError("press settings require positive finite heights")


class PressSkill(Skill):
    def __init__(self, entity_id, settings=None, *, until=lambda state: False, counter_field=None):
        self.until = until
        self.counter_field = counter_field
        self.entity_id, self.settings = entity_id, PressSettings(**(settings or {}))
        self.phase = "approach"

    def reset(self, state):
        super().reset(state)
        if self.counter_field:
            from rbench.experts.sequence import field

            self.counter_before = field(state, self.counter_field)

    def advance(self, state, *, feedback=MotionFeedback()):
        complete = self.until(state)
        obj = state["entities"][self.entity_id]
        p = obj.get("handle_position", obj["position"])
        finger = state["robot"]["finger_mid_position"]
        rotation, error = _gripper_orientation(
            state["robot"]["hand_quaternion"], self.settings.gripper_yaw_rad
        )
        if complete and self.phase not in {"retreat", "done"}:
            self.phase = "retreat"
        if self.phase == "approach":
            target = (*p[:2], self.settings.approach_height_m)
            if _distance(finger, target) < 0.018 and error < 0.15:
                self.phase = "press"
        elif self.phase == "press":
            target = (*p[:2], p[2] + self.settings.contact_offset_m)
            half = obj.get("extents", obj.get("half_size", (0, 0, 0)))
            top = p[2] + half[2] if len(half) == 3 else feedback.contact_tops.get(self.entity_id)
            if top is not None:
                target = (*p[:2], max(target[2], top + self.settings.collider_clearance_m))
        else:
            target = (*p[:2], self.settings.retreat_height_m)
            if _distance(finger, target) < 0.025:
                self.phase = "done"
        grip = 1.0 if self.phase in {"retreat", "done"} else -1.0
        return cartesian_target(
            state,
            target,
            rotation,
            grip,
            contacts=((self.entity_id, tuple(state["robot"]["finger_links"])),),
        )

    def complete(self, state):
        return self.phase == "done"

    def contact_complete(self, state, feedback):
        return self.phase == "press" and self.until(state)
