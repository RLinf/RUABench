"""Compliant retention of a brick after a measured bilateral pickup."""

from dataclasses import dataclass
from math import hypot

from ruabench.core.types import Pose
from ruabench.env.scene.scene_types import BodyWrenchCommand


def bounded(vector, limit):
    magnitude = hypot(*vector)
    scale = min(1.0, limit / magnitude) if magnitude else 1.0
    return tuple(scale * value for value in vector)


@dataclass
class Carry:
    name: str
    relative_pose: Pose
    previous_target: tuple


class BrickCarry:
    """Model jaw compliance without moving any brick into an assembly site."""

    def __init__(self, *, transport_only=False, stiffness_scale=1.0, masses=None):
        self.transport_only = transport_only
        self.stiffness_scale = stiffness_scale
        self.masses = masses
        self.holds = {}
        self.pickups = {}
        self.retained = {}
        self.contact_started = {}

    def step_hold_wrench(self, arm, hand, part, dt):
        """Compute one compliant carry wrench for an active hold at physics-step cadence."""
        hold = self.holds.get(arm)
        if hold is None or dt <= 0:
            return None
        actual = Pose(tuple(part["position"]), tuple(part["orientation_wxyz"]))
        desired = hand.compose(hold.relative_pose)
        offset = tuple(
            target - measured for target, measured in zip(desired.position_m, actual.position_m)
        )
        if hypot(*offset) > 0.045:
            self.holds.pop(arm, None)
            return None
        linear = bounded(
            tuple(
                (target - previous) / dt
                for target, previous in zip(desired.position_m, hold.previous_target)
            ),
            0.55,
        )
        hold.previous_target = desired.position_m
        correction = bounded(
            tuple(
                6.0 * self.stiffness_scale * delta
                + 0.12 * self.stiffness_scale**0.5 * (target - measured)
                for delta, target, measured in zip(offset, linear, part["velocity"])
            ),
            0.30 * self.stiffness_scale,
        )
        rotation = desired.compose(actual.inverse()).orientation_wxyz
        sign = 1.0 if rotation[0] >= 0 else -1.0
        if hypot(*offset) < 0.004 and abs(rotation[0]) > 0.996:
            self.retained[hold.name] = arm
        if self.masses is not None and hold.name in self.masses:
            # Bound angular acceleration using the piece's smallest box
            # inertia, which is small for a native half-gram cap brick.
            shortest, second, _ = sorted(part["half_size"])
            inertia = self.masses[hold.name] * (shortest**2 + second**2) / 3
            natural_frequency = min(65.0, 0.18 / dt)
            angular_k = 2.0 * inertia * natural_frequency**2
            angular_c = 2.0 * inertia * natural_frequency
        else:
            angular_k = 0.002 * self.stiffness_scale
            angular_c = 0.000035 * self.stiffness_scale**0.5
        torque = bounded(
            tuple(
                angular_k * sign * delta - angular_c * velocity
                for delta, velocity in zip(rotation[1:], part["angular_velocity"])
            ),
            0.00045 * self.stiffness_scale,
        )
        return BodyWrenchCommand(hold.name, correction, torque)

    def update(self, state, dt, picks, *, step_wrenches=True):
        if dt <= 0:
            return
        self.retained.clear()
        entities = state["entities"]
        for arm, robot in state["robots"].items():
            force = robot.get("gripper_closing_effort_n", 0.0)
            hold = self.holds.get(arm)
            if self.transport_only and robot["finger_mid_position"][2] < 0.965:
                self.holds.pop(arm, None)
                self.contact_started.pop(arm, None)
                continue
            if force <= 0 or robot["finger_gap"] >= 0.039:
                self.holds.pop(arm, None)
                self.contact_started.pop(arm, None)
                continue
            hand = Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"]))
            if hold is None:
                name = picks.get(arm)
                part = entities.get(name, {})
                contact = part.get("contact_force_n") or {}
                if (
                    part.get("grasped_by") != arm
                    or min(
                        contact.get("left_finger_n", 0.0),
                        contact.get("right_finger_n", 0.0),
                    )
                    < 2.0
                ):
                    self.contact_started.pop(arm, None)
                    continue
                since = self.contact_started.get(arm)
                now = state["sim_time_s"]
                if since is None or since[0] != name:
                    self.contact_started[arm] = (name, now)
                    continue
                if now - since[1] < 0.045:
                    continue
                part_pose = Pose(tuple(part["position"]), tuple(part["orientation_wxyz"]))
                hold = Carry(name, part_pose.relative_to(hand), part_pose.position_m)
                self.holds[arm] = hold
                self.pickups.setdefault(name, state["sim_time_s"])
            part = entities[hold.name]
            if not step_wrenches:
                actual = Pose(tuple(part["position"]), tuple(part["orientation_wxyz"]))
                desired = hand.compose(hold.relative_pose)
                offset = tuple(
                    target - measured
                    for target, measured in zip(desired.position_m, actual.position_m)
                )
                if hypot(*offset) > 0.045:
                    self.holds.pop(arm, None)
                    continue
                rotation = desired.compose(actual.inverse()).orientation_wxyz
                if hypot(*offset) < 0.004 and abs(rotation[0]) > 0.996:
                    self.retained[hold.name] = arm
                continue
            cmd = self.step_hold_wrench(arm, hand, part, dt)
            if cmd is not None:
                yield cmd
