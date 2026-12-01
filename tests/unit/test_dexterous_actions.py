"""Hand commands preserve named joints, arm state, and physics-owner execution."""

from types import SimpleNamespace

import pytest

from rbench.motion.actions import ActionController, RobotAction, resolve_action, resolve_hand_action
from rbench.motion.types import ordered_positions


class Robot:
    robot_id = "panda"  # Scene identity does not select the robot embodiment.
    joint_names = ("arm",)
    joint_limits = ((-2.0, 2.0),)
    hand_joint_names = ("thumb", "index")
    hand_joint_limits = ((0.0, 1.0), (0.0, 2.0))
    supports_gripper_width = False
    gripper_max_width_m = None

    def __init__(self):
        self.arm = (0.1,)
        self.hand = (0.0, 0.0)
        self.hand_target = self.hand

    def arm_positions(self):
        return self.arm

    def hand_positions(self):
        return self.hand

    def validate_hand_positions(self, values, names=None):
        return ordered_positions(
            names or self.hand_joint_names, values, self.hand_joint_names, self.hand_joint_limits
        )

    def set_hand_positions(self, values):
        self.hand_target = self.validate_hand_positions(values)


class Motion:
    config = {"goal_timeout_s": 10.0}
    status = "idle"

    def activate_trajectory(self, trajectory, state, **kwargs):
        self.trajectory = trajectory
        self.status = "executing"

    def update(self, state):
        pass

    def cancel(self, **kwargs):
        self.status = "cancelled"


def action(**kwargs):
    return RobotAction(
        robot_id="panda",
        kind="hand_abs",
        values=(0.6, 0.2),
        joint_names=("index", "thumb"),
        duration_s=1.0,
        **kwargs,
    )


def test_hand_targets_are_reordered_and_do_not_move_arm():
    robot = Robot()
    command = action()
    assert resolve_hand_action(command, robot) == (0.2, 0.6)
    assert resolve_action(command, robot, {}).positions_rad == (0.1,)
    assert robot.hand_target == (0.0, 0.0)


def test_joint_limits_and_names_reject_before_enqueue():
    robot, motion = Robot(), Motion()
    controller = ActionController(robot, motion, control_hz=10, fixed_action_period=False)
    bad = RobotAction("panda", "hand_abs", (1.2, 0.2), 1, ("thumb", "index"))
    with pytest.raises(ValueError):
        controller.accept_chunk({"actions": [action(), bad]}, {"sim_time_s": 0}, chunk_id="a")
    assert not controller.queue and not controller.chunks
    assert robot.hand_target == (0.0, 0.0)
    missing = RobotAction("panda", "hand_abs", (0.2,), 1, ("thumb",))
    with pytest.raises(ValueError):
        resolve_action(missing, robot, {})


def test_hand_interpolates_and_holds_measured_arm_at_activation():
    robot, motion = Robot(), Motion()
    controller = ActionController(
        robot,
        motion,
        control_hz=10,
        fixed_action_period=False,
        interpolation_fraction=1,
    )
    controller.accept_chunk({"actions": [action()]}, {"sim_time_s": 0}, chunk_id="a")
    robot.arm = (0.3,)  # The arm moved after acceptance; hand-only must not rewind it.
    controller.update({"sim_time_s": 0}, control_boundary=True)
    assert motion.trajectory.positions_rad == ((0.3,), (0.3,))
    controller.update({"sim_time_s": 0.5}, control_boundary=True)
    assert robot.hand_target == pytest.approx((0.1, 0.3))
    controller.update({"sim_time_s": 1}, control_boundary=True)
    assert robot.hand_target == pytest.approx((0.2, 0.6))


def test_arm_and_hand_targets_share_one_command():
    robot = Robot()
    command = RobotAction(
        "panda",
        "joint_abs",
        (0.4,),
        1.0,
        ("arm",),
        hand_joint_names=("thumb", "index"),
        hand_positions_rad=(0.2, 0.6),
    )
    assert resolve_action(command, robot, {}).positions_rad == (0.4,)
    assert resolve_hand_action(command, robot) == (0.2, 0.6)


def test_dexterous_robot_rejects_width_and_mixed_commands():
    robot = Robot()
    with pytest.raises(ValueError, match="gripper width"):
        resolve_action(RobotAction("panda", "joint_abs", (0.4,), 1, ("arm",), 0.04), robot, {})
    with pytest.raises(ValueError, match="cannot mix"):
        action(gripper_width_m=0.04)


def test_legacy_panda_width_still_resolves():
    robot = SimpleNamespace(
        robot_id="panda",
        joint_names=("arm",),
        joint_limits=((-2, 2),),
        gripper_max_width_m=0.08,
    )
    assert resolve_action(
        RobotAction("panda", "joint_abs", (0.4,), 1, ("arm",), 0.04), robot, {}
    ).positions_rad == (0.4,)


def test_delta_hand_targets_use_acceptance_state():
    robot = Robot()
    robot.hand = (0.1, 0.2)
    command = RobotAction("panda", "hand_delta", (0.2, 0.3), 1, ("thumb", "index"))
    assert resolve_hand_action(command, robot) == pytest.approx((0.3, 0.5))


def test_zero_delta_holds_native_limits_despite_tiny_measured_deflection():
    robot = Robot()
    robot.hand = (-1e-8, 2.0 + 1e-8)
    # Reversed command order also exercises mapping after the measured clamp.
    command = RobotAction("panda", "hand_delta", (0.0, 0.0), 1, ("index", "thumb"))
    assert resolve_hand_action(command, robot) == (0.0, 2.0)
    assert robot.hand == (-1e-8, 2.0 + 1e-8)  # Observation is never rewritten.


@pytest.mark.parametrize("hand", [(-0.001, 1.0), (0.5, 2.001)])
def test_delta_does_not_hide_large_measured_limit_violations(hand):
    robot = Robot()
    robot.hand = hand
    command = RobotAction("panda", "hand_delta", (0.0, 0.0), 1, ("thumb", "index"))
    with pytest.raises(ValueError, match="measured joint exceeds"):
        resolve_hand_action(command, robot)


@pytest.mark.parametrize("kind", ["hand_abs", "hand_delta"])
def test_tiny_commanded_limit_violation_is_still_rejected_atomically(kind):
    robot, motion = Robot(), Motion()
    robot.hand = (-1e-8, 1.0)
    controller = ActionController(robot, motion, control_hz=10, fixed_action_period=False)
    command = RobotAction("panda", kind, (-1e-8, 0.0), 1, ("thumb", "index"))
    with pytest.raises(ValueError):
        controller.accept_chunk({"actions": [command]}, {"sim_time_s": 0}, chunk_id="invalid")
    assert not controller.chunks and not controller.queue


def test_cancel_clamps_measured_contact_deflection():
    robot, motion = Robot(), Motion()
    controller = ActionController(robot, motion, control_hz=10, fixed_action_period=False)
    controller.accept_chunk({"actions": [action()]}, {"sim_time_s": 0}, chunk_id="a")
    controller.update({"sim_time_s": 0}, control_boundary=True)
    robot.hand = (-0.001, 2.001)
    controller.cancel()
    assert robot.hand_target == (0.0, 2.0)
    assert not controller.chunks and controller.hand_interval is None
    assert motion.status == "cancelled"


def test_validated_delta_is_not_rebased_during_enqueue():
    robot, motion = Robot(), Motion()
    robot.hand = (0.1, 0.2)
    controller = ActionController(robot, motion, control_hz=10, fixed_action_period=False)
    command = RobotAction("panda", "hand_delta", (0.2, 0.3), 1, ("thumb", "index"))
    resolved = controller.validate_chunk({"actions": [command]}, {"sim_time_s": 0}, chunk_id="a")
    robot.hand = (0.7, 0.8)
    controller._enqueue_chunk(resolved, {"sim_time_s": 0}, chunk_id="a", delta_reference=None)
    assert controller.queue[0]["hand_target"] == pytest.approx((0.3, 0.5))


def test_completion_reports_actual_hand_error_without_claiming_grasp():
    robot, motion = Robot(), Motion()
    events = []
    controller = ActionController(
        robot, motion, control_hz=10, fixed_action_period=False, emit=events.append
    )
    controller.accept_chunk({"actions": [action()]}, {"sim_time_s": 0}, chunk_id="a")
    controller.update({"sim_time_s": 0}, control_boundary=True)
    motion.status = "succeeded"
    controller.update({"sim_time_s": 1}, control_boundary=True)
    assert controller.feedback()["hand_tracking_error_rad"] == pytest.approx((0.2, 0.6))
    assert any(e["type"] == "hand_action_interval_completed" for e in events)
    assert "grasped" not in controller.feedback()


class PoseRobot(Robot):
    tool_frame = "palm"

    def description(self):
        return {"base_pose": {"position_m": (0, 0, 0), "orientation_wxyz": (1, 0, 0, 0)}}

    def planning_locked_positions(self, state):
        return dict(zip(self.hand_joint_names, self.hand))


class IK:
    def __init__(self):
        self.robot = {}
        self.calls = []

    def submit(self, command_id, goal, current):
        self.calls.append((command_id, goal, current))

    def poll(self):
        return None


def pose_action(**kwargs):
    return RobotAction("panda", "ee_abs", (0.1, 0.2, 0.3, 1, 0, 0, 0), 1.0, **kwargs)


def test_ee_and_hand_simultaneous_target_rejected_but_joint_target_supported():
    with pytest.raises(ValueError, match="locks the measured hand pose"):
        resolve_action(
            pose_action(hand_joint_names=("thumb", "index"), hand_positions_rad=(0.2, 0.6)),
            PoseRobot(),
            {},
        )


def test_ee_preparation_waits_for_hand_action_without_blocking_physics():
    robot, motion, ik = PoseRobot(), Motion(), IK()
    controller = ActionController(robot, motion, ik=ik, control_hz=10, fixed_action_period=False)
    controller.accept_chunk({"actions": [action(), pose_action()]}, {"sim_time_s": 0}, chunk_id="a")
    controller.update({"sim_time_s": 0}, control_boundary=True)
    assert not ik.calls
    controller.update({"sim_time_s": 0.5}, control_boundary=True)
    assert not ik.calls and robot.hand_target == pytest.approx((0.125, 0.375))
    robot.hand = (0.2, 0.6)
    motion.status = "succeeded"
    controller.update({"sim_time_s": 1}, control_boundary=True)
    assert len(ik.calls) == 1
    assert ik.robot["locked_joints"] == {"thumb": 0.2, "index": 0.6}


def test_hand_pose_change_invalidates_prepared_ik_before_arm_execution():
    from rbench.motion.actions import IKNoSolution

    robot, motion = PoseRobot(), Motion()
    controller = ActionController(robot, motion, control_hz=10, fixed_action_period=False)
    item = {"locked_hand": {"thumb": 0.0, "index": 0.0}}
    robot.hand = (0.05, 0.0)
    with pytest.raises(IKNoSolution, match="hand configuration changed"):
        controller._activate(item, {"sim_time_s": 1})
    assert motion.status == "idle"
