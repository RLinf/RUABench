"""Streamed absolute setpoints remain continuous while measured joints lag."""

import numpy as np
import pytest

from rbench.motion.actions import ActionController, RobotAction
from rbench.motion.executor import MotionExecutor
from rbench.motion.types import JointTrajectory


class Robot:
    robot_id = "panda"
    joint_names = ("arm",)
    joint_limits = ((-3.0, 3.0),)
    arm_ids = (0,)
    finger_ids = (1, 2)
    gripper_max_width_m = 0.08
    supports_gripper_width = True

    def __init__(self, command=0.0):
        self.measured = (0.0,)
        self.position_target = np.array([[command, 0.04, 0.04]])

    def arm_positions(self):
        return self.measured

    def set_arm_positions(self, positions, **kwargs):
        self.position_target[0, 0] = positions[0]

    def set_gripper(self, width):
        self.position_target[0, 1:] = width / 2


def setup(*, command_start=False, fraction=0.8, command=0.0):
    robot = Robot(command)
    motion = MotionExecutor(
        robot,
        None,
        None,
        {"settle_error_rad": 0.005, "max_start_error_rad": 0.05, "goal_timeout_s": 10},
    )
    controller = ActionController(
        robot,
        motion,
        control_hz=20,
        command_start=command_start,
        interpolation_fraction=fraction,
    )
    return robot, motion, controller


def state(now):
    return {"sim_time_s": now, "robot": {"finger_gap": 0.08}, "entities": {}}


def actions():
    return [
        RobotAction("panda", "joint_abs", (1.0,), 0.05, ("arm",), 0.04),
        RobotAction("panda", "joint_abs", (2.0,), 0.05, ("arm",), 0.02),
    ]


@pytest.mark.parametrize("fraction", [0.8, 1.0])
def test_command_start_preserves_arm_and_gripper_across_actions(fraction):
    robot, motion, controller = setup(command_start=True, fraction=fraction)
    controller.accept_chunk({"actions": actions()}, state(0.0), chunk_id="a")
    controller.update(state(0.0), control_boundary=True)
    assert motion.trajectory.times_s == pytest.approx(
        (0.0, 0.05) if fraction == 1 else (0.0, 0.04, 0.05)
    )
    controller.update(state(0.05), control_boundary=False)
    assert robot.position_target[0] == pytest.approx((1.0, 0.02, 0.02))
    # Measured position deliberately remains behind by 1rad: continuity uses
    # the already-issued desired target, not a relaxed measured-start check.
    controller.update(state(0.05), control_boundary=True)
    assert not controller.error
    assert motion.trajectory.positions_rad[0] == (1.0,)
    assert robot.position_target[0, 0] == 1.0
    assert controller.gripper_interval == pytest.approx((0.05, 0.05 + 0.05 * fraction, 0.04, 0.02))
    controller.update(state(0.05 + 0.025 * fraction), control_boundary=False)
    assert robot.position_target[0] == pytest.approx((1.5, 0.015, 0.015))


def test_first_action_uses_available_reset_command():
    robot, motion, controller = setup(command_start=True, command=0.3)
    controller.accept_chunk({"actions": actions()[:1]}, state(0), chunk_id="a")
    controller.update(state(0), control_boundary=True)
    assert not controller.error
    assert motion.trajectory.positions_rad[0] == (0.3,)
    assert robot.measured == (0.0,)


@pytest.mark.parametrize("separate_chunks", [False, True])
def test_200hz_command_trace_stays_continuous_despite_tracking_lag(separate_chunks):
    robot, _, controller = setup(command_start=True)
    controller.accept_chunk(
        {"actions": actions()[:1] if separate_chunks else actions()}, state(0), chunk_id="a"
    )
    for tick in range(21):
        now = tick / 200
        if separate_chunks and tick == 10:
            controller.accept_chunk({"actions": actions()[1:]}, state(now), chunk_id="b")
        controller.update(state(now), control_boundary=tick % 10 == 0)
        assert not controller.error
        index = min(tick // 10, 1)
        alpha = min((now - index * 0.05) / 0.04, 1.0)
        width_start, width_end = ((0.08, 0.04), (0.04, 0.02))[index]
        assert robot.position_target[0, 0] == pytest.approx(index + alpha)
        assert sum(robot.position_target[0, 1:]) == pytest.approx(
            width_start + alpha * (width_end - width_start)
        )
    assert robot.measured == (0.0,)


def test_new_chunk_after_buffer_gap_retains_issued_endpoint():
    robot, motion, controller = setup(command_start=True)
    controller.accept_chunk({"actions": actions()[:1]}, state(0), chunk_id="a")
    controller.update(state(0), control_boundary=True)
    controller.update(state(0.05), control_boundary=True)
    controller.accept_chunk({"actions": actions()[1:]}, state(0.1), chunk_id="b")
    controller.update(state(0.1), control_boundary=True)
    assert not controller.error
    assert motion.trajectory.positions_rad[0] == (1.0,)
    assert controller.gripper_interval[2] == pytest.approx(0.04)


def test_nonfinite_current_command_cannot_validate_a_finite_reference():
    robot, motion, _ = setup(command=0.5)
    robot.position_target[0, 0] = float("nan")
    trajectory = JointTrajectory("panda", ("arm",), (0, 0.05), ((0.5,), (0.6,)))
    with pytest.raises(ValueError, match="finite"):
        motion.activate_trajectory(
            trajectory, state(0), action_interval=True, start_reference_positions_rad=(0.5,)
        )


def test_default_measured_start_still_restarts_from_measurement():
    robot, motion, controller = setup()
    controller.accept_chunk({"actions": actions()}, state(0), chunk_id="a")
    controller.update(state(0), control_boundary=True)
    controller.update(state(0.05), control_boundary=False)
    assert robot.position_target[0, 0] == 1.0
    controller.update(state(0.05), control_boundary=True)
    assert motion.trajectory.positions_rad[0] == (0.0,)
    assert robot.position_target[0, 0] == 0.0
    assert controller.gripper_interval[2] == 0.08
    assert motion.trajectory.times_s == pytest.approx((0.0, 0.04, 0.05))


def test_command_mode_does_not_change_joint_delta():
    robot, motion, controller = setup(command_start=True, command=0.3)
    command = RobotAction("panda", "joint_delta", (0.4,), 0.05, ("arm",), 0.04)
    controller.accept_chunk({"actions": [command]}, state(0), chunk_id="a")
    controller.update(state(0), control_boundary=True)
    assert motion.trajectory.positions_rad[0] == (0.0,)
    assert motion.trajectory.times_s == pytest.approx((0.0, 0.04, 0.05))
    assert controller.gripper_interval[2] == 0.08


def test_default_executor_still_rejects_far_measured_start():
    _, motion, _ = setup(command=0.5)
    trajectory = JointTrajectory("panda", ("arm",), (0, 0.05), ((0.5,), (0.6,)))
    with pytest.raises(ValueError, match="start differs"):
        motion.activate_trajectory(trajectory, state(0), action_interval=True)


@pytest.mark.parametrize("reference,point", [((0.0,), (0.0,)), ((0.5,), (0.4,))])
def test_supplied_reference_cannot_bypass_current_command(reference, point):
    _, motion, _ = setup(command=0.5)
    trajectory = JointTrajectory("panda", ("arm",), (0, 0.05), (point, (0.6,)))
    with pytest.raises(ValueError, match="start"):
        motion.activate_trajectory(
            trajectory, state(0), action_interval=True, start_reference_positions_rad=reference
        )


def test_command_reference_is_not_available_to_planner_trajectories():
    _, motion, _ = setup(command=0.5)
    trajectory = JointTrajectory("panda", ("arm",), (0, 0.05), ((0.5,), (0.6,)))
    with pytest.raises(ValueError, match="requires an action interval"):
        motion.activate_trajectory(trajectory, state(0), start_reference_positions_rad=(0.5,))
