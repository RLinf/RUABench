"""Native action rejection classification, independent of the simulator."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from rbench.motion.actions import ActionController, RobotAction
from rbench.motion.executor import MotionExecutor


class action_chunks_Robot:
    robot_id = "arm"
    tool_frame = "tool"
    joint_names = ("a", "b")
    joint_limits = ((-2.0, 2.0),) * 2
    gripper_max_width_m = 0.08

    def __init__(self):
        self.actual = self.target = (0.0, 0.0)
        self.width = 0.04

    def arm_positions(self):
        return self.actual

    def set_arm_positions(self, value):
        self.target = tuple(value)

    def set_gripper(self, value):
        self.width = value

    def description(self):
        return {
            "base_pose": {
                "position_m": (0.0, 0.0, 0.0),
                "orientation_wxyz": (1.0, 0.0, 0.0, 0.0),
            }
        }


class IK:
    def __init__(self, clock, delay=0.006):
        self.clock, self.delay = clock, delay
        self.pending = None
        self.injected = []

    def submit(self, command_id, goal, current):
        assert self.pending is None
        self.pending = (self.clock.t + self.delay, command_id, goal.pose.position_m[0])

    def poll(self):
        if self.injected:
            return self.injected.pop(0)
        if self.pending and self.clock.t >= self.pending[0]:
            _, command_id, target = self.pending
            self.pending = None
            return dict(
                command_id=command_id,
                success=True,
                joint_names=("a", "b"),
                positions_rad=(target, 0.0),
            )
        return None


def fixture(delay=0.006, *, trace=False):
    robot, clock, events = action_chunks_Robot(), SimpleNamespace(t=0.0), []
    config = dict(goal_timeout_s=1.0, max_start_error_rad=0.05, settle_error_rad=0.005)
    motion = MotionExecutor(robot, None, None, config)
    ik = IK(clock, delay)
    controller = ActionController(
        robot, motion, control_hz=25, ik=ik, trace=trace, clock=lambda: clock.t, emit=events.append
    )
    return controller, robot, clock, events


def state(t, robot):
    return {
        "sim_time_s": t,
        "robot": dict(
            finger_gap=robot.width,
            tool_frame="tool",
            hand_position=(robot.actual[0], 0.0, 0.0),
            hand_quaternion=(1.0, 0.0, 0.0, 0.0),
        ),
    }


def chunk(kind="ee_abs", count=10, reference=None):
    actions = []
    for i in range(count):
        target = 0.001 * (i + 1)
        values = (
            (target, 0.0)
            if kind.startswith("joint")
            else (
                (target, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
                if kind == "ee_abs"
                else (target, 0.0, 0.0, 0.0, 0.0, 0.0)
            )
        )
        actions.append(
            asdict(
                RobotAction(
                    "arm",
                    kind,
                    values,
                    0.04,
                    ("a", "b") if kind.startswith("joint") else (),
                )
            )
        )
    payload = {"actions": actions}
    if reference:
        payload["delta_reference"] = reference
    return payload


def step(controller, robot, clock, i, *, track=True):
    clock.t = i * 0.004
    controller.update(state(clock.t, robot), control_boundary=i % 10 == 0)
    if track:
        robot.actual = robot.target


@pytest.mark.parametrize("code", ["ik_no_solution", None])
def test_ik_rejection_is_typed_and_holds_without_executing_target(code):
    c, r, clock, events = fixture()
    r.actual = r.target = (0.2, 0.1)
    c.accept_chunk(chunk(count=1), state(0, r), chunk_id="bad")
    c.update(state(0, r), control_boundary=True)
    command_id = c.pending["action_id"]
    c.ik.pending = None
    c.ik.injected.append(
        dict(command_id=command_id, success=False, error="no solution", error_code=code)
    )
    c.update(state(0.01, r), control_boundary=True)
    assert c.error == "no solution"
    assert c.error_code == code
    assert r.target == r.actual == (0.2, 0.1)
    assert r.width == 0.04
    assert c.executed_actions == 0
    assert not c.queue and not c.chunks and c.pending is None
    assert events[-1]["type"] == "action_rejected"
