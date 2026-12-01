"""Planning, sampling and measured-feedback contracts; not physics success claims."""

import copy

import numpy as np
import pytest
from robots.rbench.tools.primitives import RBenchPrimitives, _angles
from scipy.spatial.transform import Rotation


class RobotFeedback:
    def __init__(self, stuck=False, fail=False):
        self.metadata = dict(robot_id="panda", control_hz=25, gripper_max_width_m=0.08)
        self.last_obs = dict(episode_id="one", captured_sim_time_s=0.0)
        self.xyz = np.array([0.4, 0.0, 1.1])
        self.rotation = Rotation.from_euler("x", np.pi)
        self.width, self.time = 0.04, 0.0
        self.stuck, self.fail = stuck, fail
        self.commands, self.plans = [], []

    def motion_state(self):
        return dict(
            episode_id="one",
            sim_time_s=self.time,
            robot_state=dict(
                hand_position=self.xyz.tolist(),
                hand_quaternion=self.rotation.as_quat(scalar_first=True).tolist(),
                finger_gap=self.width,
            ),
            status=dict(active=True, valid=True, success=False),
        )

    def _execution_result(self, observation):
        return observation

    def plan_path(self, xyz, quaternion):
        self.plans.append((xyz, quaternion))
        self.time += 0.7
        if self.fail:
            return dict(status="Fail", error="unreachable")
        # Synthetic coordinates stand in for native joint positions in this double.
        self.path = np.linspace(
            [*self.xyz, *self.rotation.as_quat(scalar_first=True)], [*xyz, *quaternion], 100
        )
        return dict(status="Success", position=self.path.tolist(), joint_names=list("abcdefg"))

    def control(self, method, payload):
        self.commands.append((method, copy.deepcopy(payload)))
        if method == "gripper":
            self.width = payload["width_m"]
            self.time += payload["duration_s"]
        else:
            action = payload["actions"][0]
            assert action["kind"] == "joint_abs"
            self.time += action["duration_s"]
            if not self.stuck:
                self.xyz = np.asarray(action["values"][:3])
                self.rotation = Rotation.from_quat(action["values"][3:], scalar_first=True)
            if "gripper_width_m" in action:
                self.width = action["gripper_width_m"]
        return self.motion_state()


def primitives(env):
    return RBenchPrimitives(env, lambda: None)


@pytest.mark.parametrize("substeps", [1, 5, 10, 25])
def test_complete_path_is_planned_once_and_sampled_like_robodojo(substeps):
    env = RobotFeedback()
    result = primitives(env).move_to([0.46, -0.02, 1.12], substeps=substeps).data
    assert len(env.plans) == 1
    assert result["converged"] and result["completed"]
    assert result["steps_used"] == substeps
    expected = (
        env.path[-1:] if substeps == 1 else env.path[np.linspace(0, 99, substeps).astype(int)]
    )
    np.testing.assert_allclose([cmd[1]["actions"][0]["values"] for cmd in env.commands], expected)
    assert env.time == pytest.approx(0.7 + substeps / 25)
    assert env.width == 0.04  # Omitted gripper does not open a held object.
    assert env.last_obs["captured_sim_time_s"] == 0


def test_commands_completed_does_not_claim_arrival_or_implicitly_replan():
    env = RobotFeedback(stuck=True)
    result = primitives(env).move_to([0.5, 0, 1.1]).data
    assert result["completed"] and not result["converged"]
    assert result["final_dist_m"] == pytest.approx(0.1)
    assert len(env.plans) == 1


def test_plan_failure_executes_nothing_and_allows_next_attempt():
    env = RobotFeedback(fail=True)
    result = primitives(env).move_to([5, 0, 1.1]).data
    assert result["stop_reason"] == "plan_failed" and result["recoverable"]
    assert not env.commands
    env.fail = False
    assert primitives(env).move_to([0.45, 0, 1.1]).data["converged"]


@pytest.mark.parametrize(
    "method,kwargs,index,target",
    [
        ("rotate_wrist", {"delta_yaw": 0.35}, 0, 0.35),
        ("rotate_pitch", {"target_pitch": 0.25}, 1, 0.25),
    ],
)
def test_rotation_plans_full_pose(method, kwargs, index, target):
    env = RobotFeedback()
    before = env.xyz.copy()
    result = getattr(primitives(env), method)(**kwargs).data
    assert result["converged"] and result["position_hold_ok"]
    assert _angles(env.rotation)[index] == pytest.approx(target, abs=0.02)
    np.testing.assert_allclose(env.xyz, before)


def test_full_pose_removes_initial_tilt_and_preserves_requested_grip():
    env = RobotFeedback()
    env.rotation = Rotation.from_euler("y", 0.8) * env.rotation
    result = (
        primitives(env).move_pose([0.45, 0, 1.1], target_quaternion=[0, 1, 0, 0], gripper=1).data
    )
    assert result["converged"] and env.width == 0
    np.testing.assert_allclose(
        env.rotation.as_matrix(), Rotation.from_euler("x", np.pi).as_matrix(), atol=1e-12
    )


def test_gripper_uses_native_width_and_control_period():
    env = RobotFeedback()
    tools = primitives(env)
    tools.set_gripper(gripper=1, steps=5)
    assert env.width == 0
    tools.release(max_steps=20)
    assert env.width == 0.08 and env.time == 1
    assert not env.plans


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(xyz=[float("nan"), 0, 0]),
        dict(xyz=[0, 0]),
        dict(xyz=[0, 0, 0], substeps=0),
        dict(xyz=[0, 0, 0], substeps=80),
        dict(xyz=[0, 0, 0], gripper=2),
        dict(xyz=[0, 0, 0], quat=[0, 0, 0, 0]),
        dict(xyz=[0, 0, 0], tol=0),
    ],
)
def test_invalid_requests_never_reach_planner(kwargs):
    env = RobotFeedback()
    with pytest.raises(ValueError):
        primitives(env).move_to(**kwargs)
    assert not env.plans and not env.commands


def test_cancellation_after_planning_does_not_execute_path():
    env = RobotFeedback()

    def cancel():
        if env.plans:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        RBenchPrimitives(env, cancel).move_to([0.5, 0, 1.1])
    assert not env.commands
