"""Offline GR00T keeps the native clock fixed for images and chunk inference."""

import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rbench.env.robot import RobotManager
from rbench.motion.actions import ActionController, RobotAction
from rbench.motion.executor import MotionExecutor
from rbench.motion.types import JointTrajectory
from rbench.runtime.config import offline_vla, validate_vla_mode
from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment
from rbench.task.base import TaskResult, TaskStatus

FACTORY = "policy.gr00t.client:create"


@pytest.mark.parametrize(
    "factory",
    [
        FACTORY,
        "policy.openvla_oft.client:create",
        "policy.pi05.adapter:build_policy",
        "custom:agent",
    ],
)
def test_offline_factory_scope_and_camera_requirement(factory):
    validate_vla_mode("realtime", factory, camera_enabled=True)
    assert not offline_vla("realtime", factory)
    assert offline_vla("offline", factory) == (factory == FACTORY)
    validate_vla_mode("offline", factory, camera_enabled=True)
    with pytest.raises(ValueError, match="camera"):
        validate_vla_mode("offline", factory, camera_enabled=False)
    with pytest.raises(ValueError, match="mode"):
        validate_vla_mode("invalid", factory, camera_enabled=True)


class DelayedCamera:
    """Hold the newest render until the native owner drains its queue."""

    frame = None

    def __init__(self):
        self.last = {"sim_time_s": 0.0, "snapshot_s": 0, "finished_s": 0}
        self.pending_time = None

    def wait_initial(self, *args, **kwargs):
        pass

    def poll(self, **kwargs):
        pass

    def submit(self, poses, time_s, **kwargs):
        self.pending_time = time_s

    def drain(self, **kwargs):
        if self.pending_time is not None:
            self.last["sim_time_s"] = self.pending_time
            self.pending_time = None


class Motion:
    status = "idle"
    config = {"goal_timeout_s": 10.0}

    def activate_trajectory(self, trajectory, state, **kwargs):
        self.end = state["sim_time_s"] + trajectory.times_s[-1]
        self.status = "executing"

    def update(self, state):
        if self.status == "executing" and state["sim_time_s"] >= self.end - 1e-9:
            self.status = "succeeded"

    def cancel(self):
        self.status = "cancelled"


@pytest.fixture
def episode(tmp_path, request):
    over_limit = getattr(request, "param", False)
    env = object.__new__(RBenchEnvironment)
    env._offline = env._offline_vla = True
    env.factory = FACTORY
    env.expert_enabled = env.profiled = False
    env.dataset_recorder = env.planner_pool = None
    env.stop = threading.Event()
    env.cancelled = set()
    env.config = SimpleNamespace(
        run=SimpleNamespace(mode="offline", control_hz=20, max_lag_s=0.25, max_env_steps=170),
        environment=SimpleNamespace(
            simulation=SimpleNamespace(physics_hz=200), camera=SimpleNamespace(frequency_hz=20)
        ),
    )
    env.event = Mock()
    env._update_controls = Mock()
    env.render_poses = env.render_visuals = env.render_frame_processors = Mock(return_value={})
    env.camera = SimpleNamespace()
    env.renderer = DelayedCamera()
    env.agent = Mock(ready={"initialization_errors": {}})
    names = tuple(f"panda_joint{i}" for i in range(1, 8))
    robot = SimpleNamespace(
        robot_id="panda",
        joint_names=names,
        joint_limits=[(-3, 3)] * 7,
        arm_positions=lambda: (0,) * 7,
        gripper_max_width_m=0.08,
        set_gripper=Mock(),
    )
    motion = Motion()
    state = {"sim_time_s": 0.0, "robot": {"joint_pos": [0] * 7, "finger_gap": 0.08}, "entities": {}}
    events = []
    slot = EnvironmentSlot(
        0,
        0,
        SimpleNamespace(run_to_task_terminal=True),
        None,
        None,
        tmp_path,
        None,
        state=state,
        world_state=state,
        motion=motion,
        actions=ActionController(
            robot,
            motion,
            control_hz=20,
            allow_joint_abs_outside_limits=over_limit,
            emit=events.append,
        ),
    )
    env.slots = [slot]
    env.policy_observation = lambda s, now: (now, env.frame_time)
    env.snapshot_slot = lambda *a, **kwargs: TaskResult(TaskStatus.RUNNING, score=35)
    positions = (0,) * 5 + (3.2 if over_limit else 0, 0)
    commands = [RobotAction("panda", "joint_abs", positions, 0.05, names, 0.04)] * 16
    requested = []
    delayed = []

    def publish(observation):
        assert not delayed
        requested.append(observation)
        delayed.append(3)
        return True

    def poll():
        if not delayed:
            return []
        delayed[0] -= 1
        if delayed[0] > 0:
            return []
        delayed.clear()
        return [
            {
                "type": "reply",
                "env_id": 0,
                "episode_id": slot.episode_id,
                "request_id": slot.request_id,
                "returned_s": 2.0,
                "inference_started_s": 1.0,
                "observed_s": 1.0,
                "frame_capture_started_s": 0.9,
                "trajectory": {"actions": commands},
            }
        ]

    def step(dt):
        assert not delayed, "physics advanced during policy inference"
        env.steps += 1
        state["sim_time_s"] = env.steps * dt

    env.agent.publish.side_effect, env.agent.poll.side_effect = publish, poll
    env._step_physics = step
    return env, requested, events


def test_offline_chunks_use_fresh_end_image_and_start_at_same_instant(episode):
    env, requested, events = episode
    list(env._iterations())
    assert requested == [(0.0, 0.0), (0.8, 0.8)]
    assert [e["sim_time_s"] for e in events if e["type"] == "action_applied"] == pytest.approx(
        [i / 20 for i in range(17)]
    )
    assert env.steps == 170 and env.slots[0].outcome == "failure"
    assert env.slots[0].result.score == 35


@pytest.mark.parametrize("episode", [True], indirect=True)
def test_offline_absolute_targets_are_executed_unchanged_with_limit_telemetry(episode):
    env, requested, events = episode
    list(env._iterations())
    assert requested == [(0.0, 0.0), (0.8, 0.8)]
    applied = [e for e in events if e["type"] == "action_applied"]
    assert [e["execution_start_sim_s"] for e in applied] == pytest.approx(
        [i / 20 for i in range(17)]
    )
    assert all(e["target_positions_rad"][5] == 3.2 for e in applied)
    violations = [e for e in events if e["type"] == "joint_target_outside_limits"]
    assert len(violations) == 32
    assert all(e["joint_name"] == "panda_joint6" for e in violations)
    assert env.slots[0].actions.joint_limit_statistics == {
        "out_of_limit_count": 32,
        "max_limit_violation": pytest.approx(0.2),
    }


@pytest.mark.parametrize("use_native_buffers", [True, False])
def test_vla_absolute_target_reaches_robot_buffers(use_native_buffers, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(tensor=lambda values, **_: values))
    robot = RobotManager(SimpleNamespace())
    robot.arm_ids = (0, 1)
    robot.joint_names = ("joint1", "joint2")
    robot.joint_limits = ((-3, 3), (-3, 3))
    robot.position_target = np.zeros((1, 2))
    velocities = np.ones((1, 2))
    robot.articulation = SimpleNamespace(
        data=SimpleNamespace(joint_pos=np.zeros((1, 2)), joint_vel_target=velocities),
        _rbench_state_cache=(None, None, np.zeros((1, 2))),
    )
    robot.sim = SimpleNamespace(device="cpu")
    robot._arm_slice = slice(0, 2)
    robot._position_target_array = robot.position_target if use_native_buffers else None
    robot._velocity_target_array = velocities if use_native_buffers else None

    motion = MotionExecutor(
        robot,
        None,
        None,
        {"settle_error_rad": 0.01, "max_start_error_rad": 0.01, "goal_timeout_s": 1.0},
    )
    target = (0.2, 3.2)
    trajectory = JointTrajectory("panda", robot.joint_names, (0.0, 0.05), ((0.0, 0.0), target))
    with pytest.raises(ValueError, match="joint target exceeds limits"):
        motion.activate_trajectory(trajectory, {"sim_time_s": 0.0})

    motion.activate_trajectory(
        trajectory, {"sim_time_s": 0.0}, action_interval=True, enforce_joint_limits=False
    )
    motion.update({"sim_time_s": 0.05})

    assert robot.position_target[0] == pytest.approx(target)
    assert velocities[0] == pytest.approx((0.0, 0.0))
    assert motion.status == "succeeded"


def test_offline_unresponsive_worker_fails_without_spending_simulation_steps(episode):
    env, requested, _ = episode
    env.agent.poll.side_effect = lambda: []
    env._offline_vla_reply_timeout_s = 0.0
    with pytest.raises(TimeoutError, match="inference"):
        list(env._iterations())
    assert requested == [(0.0, 0.0)] and env.steps == 0


@pytest.mark.parametrize("manual", [False, True])
def test_handoff_after_reset_excludes_warmup_and_preserves_manual_thinking_time(
    episode, monkeypatch, manual
):
    env, _, _ = episode
    slot = env.slots[0]
    now = [80.0]
    monkeypatch.setattr("rbench.runtime.environment.time.monotonic", lambda: now[0])

    def wait_for_peers(*args, **kwargs):
        now[0] += 5.0

    env._sync_epoch_barrier = wait_for_peers
    env._manual, env._owns_gc_freeze = manual, True
    slot.metrics.start = 70.0  # SDK returned the reset observation 10 seconds before warmup.
    iterator = env._iterations()
    next(iterator)
    assert env.epoch == 85.0
    assert slot.metrics.start == (75.0 if manual else 85.0)
    iterator.close()
