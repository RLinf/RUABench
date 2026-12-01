from threading import Event
from types import SimpleNamespace

import pytest

from rbench.env.camera import RenderProcess
from rbench.evaluation.realtime_retry import _score
from rbench.runtime.clock import SimulationClock
from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment
from rbench.runtime.interactive import InteractiveBridge, Request
from rbench.runtime.realtime_guard import RealtimeGuard, RealtimeOverrun
from rbench.task.base import TaskResult, TaskStatus


@pytest.fixture
def guard():
    instance = RealtimeGuard(lag_warning_s=0.25, image_warning_s=0.25, grace_s=0.25)
    instance.enabled = True
    return instance


def test_short_incidents_recover_independently(guard):
    guard.check_lag(0.320, 10.0)
    guard.check_image(0.380, 10.125)
    assert not guard.image_ready({"snapshot_s": 10.1}, 10.125)
    guard.check_lag(0.240, 10.1875)
    guard.check_image(0.0, 10.25)
    assert guard.image_ready({"snapshot_s": 10.125}, 10.25)
    report = guard.report(10.0, 10.25)
    assert report["clock"]["incidents"] == [
        {"wall_offset_s": 0.0, "peak_s": 0.320, "duration_s": 0.1875, "outcome": "recovered"}
    ]
    assert report["image"]["incidents"][0]["duration_s"] == 0.125


@pytest.mark.parametrize(
    "signal,reason",
    [
        ("image", "realtime_image_timeout"),
        ("lag", "realtime_clock_overrun"),
    ],
)
def test_absolute_and_sustained_limits(guard, signal, reason):
    check = getattr(guard, f"check_{signal}")
    check(0.25, 10.0)
    check(0.5, 10.125)
    check(0.49, 10.25)
    with pytest.raises(RealtimeOverrun) as failure:
        check(0.32, 10.375)
    assert failure.value.reason == reason
    with pytest.raises(RealtimeOverrun) as failure:
        check(0.501, 11.0)
    assert failure.value.reason == reason


def test_invalidation_preserves_an_already_finished_environment():
    env = object.__new__(RBenchEnvironment)
    completed = SimpleNamespace(active=False, valid=True, outcome="success")
    running = SimpleNamespace(active=True, valid=True, outcome="timeout")
    env.slots = [completed, running]

    def finish(slot, outcome, valid):
        slot.active = False
        slot.outcome = outcome
        slot.valid = valid

    env.finish_slot = finish
    env._invalidate_overrun(RealtimeOverrun("realtime_image_timeout", 0.501, 0.5))
    assert completed.valid and completed.outcome == "success"
    assert not running.valid and running.outcome == "infrastructure_invalid"
    assert running.infrastructure_reason == "realtime_image_timeout"


def test_waiting_for_a_fresh_frame_keeps_motion_feedback_running():
    bridge = InteractiveBridge()
    observe = Request("observe", {})
    motion = Request("motion_state", {})
    slot = SimpleNamespace(active=True, episode_id="trial")
    fresh = False
    run = SimpleNamespace(slots=[slot], visual_observation_ready=lambda: fresh)
    bridge.observation = lambda _run: {"frame_id": 7}
    bridge.motion_state = lambda _run: {"env_id": 0}
    bridge.requests.put_nowait(observe)
    bridge.requests.put_nowait(motion)
    bridge.service(run)
    assert not observe.done.is_set()
    assert motion.result == {"env_id": 0}
    fresh = True
    bridge.service(run)
    assert observe.result == {"frame_id": 7}


def test_reset_setup_preserves_only_timed_overrun_duration(guard):
    guard.check_lag(0.3, 10.0)
    env = object.__new__(RBenchEnvironment)
    env._realtime_guard = guard
    env.slots = []
    env.epoch = 9.0
    env._exclude_setup_from_active_clocks(5.0)
    guard.check_lag(0.31, 15.15)
    with pytest.raises(RealtimeOverrun):
        guard.check_lag(0.31, 15.25)
    incident = guard.report(14.0, 15.25)["clock"]["incidents"][0]
    assert incident["wall_offset_s"] == 1.0
    assert incident["duration_s"] == 0.25

    guard.clear_history()
    assert guard.report(15.25, 15.25)["clock"]["incidents"] == []
    assert guard.clock.peak_s == 0.0
    guard.check_lag(0.3, 15.3)


@pytest.mark.parametrize("reset_fails", [False, True])
def test_sdk_reset_does_not_time_render_warmup(guard, reset_fails):
    env = object.__new__(RBenchEnvironment)
    env._client = False
    env._realtime_guard = guard

    def reset(**options):
        assert not guard.enabled
        guard.check_image(3.0, 10.0)
        if reset_fails:
            raise ValueError("invalid seed")
        return "observation"

    env._reset = reset
    if reset_fails:
        with pytest.raises(ValueError, match="invalid seed"):
            env.reset()
    else:
        assert env.reset() == "observation"
    assert guard.enabled
    assert guard.image.intervals == []


def test_native_policy_waits_for_a_fresh_frame_before_requesting_inference(guard, monkeypatch):
    env = object.__new__(RBenchEnvironment)
    env.expert_enabled = False
    env._realtime_guard = guard
    env.renderer = SimpleNamespace(last={"snapshot_s": 9.0})
    calls = []
    env.policy_observation = lambda slot, now: "fresh frame"
    env.agent = SimpleNamespace(publish=lambda request: calls.append(request))
    slot = SimpleNamespace(
        active=True,
        pending=None,
        in_flight=False,
        actions=None,
        motion=SimpleNamespace(status="idle"),
    )
    monkeypatch.setattr("rbench.runtime.environment.time.monotonic", lambda: 10.0)
    env.request(slot, 0.0)
    assert not calls
    env.renderer.last = {"snapshot_s": 9.8}
    env.request(slot, 0.05)
    assert calls == ["fresh frame"]


@pytest.fixture
def timed_env(guard, tmp_path):
    env = object.__new__(RBenchEnvironment)
    env._realtime_guard = guard
    env.clock = SimulationClock(time_scale=1.0)
    env.epoch, env.steps = 10.0, 200
    env.config = SimpleNamespace(
        environment=SimpleNamespace(simulation=SimpleNamespace(physics_hz=200))
    )
    env.renderer = env.command_bridge = env._policy_router = None
    env._manual = env._offline = env.expert_enabled = False
    env.event = lambda *args, **kwargs: None
    env.stop = Event()
    task = SimpleNamespace(retain_partial_score_on_expert_failure=True)
    slot = EnvironmentSlot(0, 0, task, None, None, tmp_path, None)
    slot.metrics.start = env.epoch
    slot.result = TaskResult(TaskStatus.RUNNING, score=24)
    env.slots = [slot]
    return env


def _native_score(slot):
    record = slot.metrics.record(
        episode_id=slot.episode_id,
        task="test",
        scene="lab",
        seed=slot.seed,
        method="test",
        controller="test",
        instruction="",
        budget={"mode": "realtime"},
        result=slot.result,
        outcome=slot.outcome,
        valid=slot.valid,
        infrastructure_error=slot.infrastructure_error,
        observed=slot.metrics.stop,
    )
    result = dict(
        episode_id=slot.episode_id,
        task_id="test",
        seed=slot.seed,
        valid=slot.valid,
        outcome=slot.outcome,
        infrastructure_error=slot.infrastructure_error,
        infrastructure_reason=slot.infrastructure_reason,
    )
    return record["status"], _score(result, record)


@pytest.mark.parametrize("outcome", ["success", "failure", "timeout", "agent_finished"])
def test_final_physics_sample_overrun_precedes_new_verdict(timed_env, monkeypatch, outcome):
    slot = timed_env.slots[0]
    monkeypatch.setattr("rbench.runtime.environment.time.monotonic", lambda: 11.6)
    with pytest.raises(RealtimeOverrun, match="realtime_clock_overrun"):
        timed_env.finish_slot(slot, outcome)
    assert slot.active and slot.metrics.stop is None


def _finish_controller_failure(env, controller):
    slot = env.slots[0]
    if controller == "policy":
        slot.in_flight = True
        reply = dict(
            type="error",
            env_id=0,
            episode_id=slot.episode_id,
            request_id=slot.request_id,
            inference_started_s=10.0,
            returned_s=11.0,
            error="policy failed",
        )
        env.agent = SimpleNamespace(poll=lambda: [reply])
        env.receive()
    elif controller == "bridge":
        env.command_bridge = InteractiveBridge()
        env.command_bridge.policy_failure = True
        env.command_bridge.closed.set()
        env.receive()
    elif controller == "action":
        env._handle_action_error(slot)
    elif controller == "expert":
        slot.expert = SimpleNamespace(failure="expert failed")
        slot.motion = SimpleNamespace(status="idle", cancel=lambda **kwargs: None)
        env._check_expert_failure(slot, 1.0)


@pytest.mark.parametrize("controller", ["policy", "bridge", "action", "expert"])
@pytest.mark.parametrize("clock", ["clean", "hard", "sustained"])
@pytest.mark.parametrize("time_scale", [1.0, 0.5])
def test_scored_controller_failure_samples_final_clock(
    timed_env, guard, monkeypatch, controller, clock, time_scale
):
    slot = timed_env.slots[0]
    timed_env.clock = SimulationClock(time_scale=time_scale)
    timed_env.epoch = 10.0
    deadline = 10.0 + 1.0 / time_scale
    now = deadline + {"clean": 0.001, "hard": 0.6, "sustained": 0.34}[clock]
    monkeypatch.setattr("rbench.runtime.environment.time.monotonic", lambda: now)
    if clock == "sustained":
        guard.check_lag(0.27, now - 0.26)
    if clock == "clean":
        _finish_controller_failure(timed_env, controller)
        assert _native_score(slot) == ("failure", 24)
    else:
        with pytest.raises(RealtimeOverrun) as error:
            _finish_controller_failure(timed_env, controller)
        assert error.value.reason == "realtime_clock_overrun"
        assert slot.active and slot.metrics.stop is None
        timed_env._invalidate_overrun(error.value)
        assert _native_score(slot) == ("infra_invalid", None)


@pytest.mark.parametrize("outcome", ["success", "agent_invalid_action"])
def test_final_image_wait_is_checked_before_scoring(timed_env, guard, monkeypatch, outcome):
    slot = timed_env.slots[0]
    monkeypatch.setattr("rbench.runtime.environment.time.monotonic", lambda: 11.0)
    monkeypatch.setattr("rbench.env.camera.monotonic", lambda: 11.0)
    renderer = object.__new__(RenderProcess)
    renderer.pending = {0: 10.490}
    renderer.max_pending_image_age_s = 0.0
    renderer.realtime_guard = guard
    renderer._dump_worker_stack = lambda: None
    timed_env.renderer = renderer
    with pytest.raises(RealtimeOverrun) as error:
        if outcome == "success":
            timed_env.finish_slot(slot, outcome)
        else:
            timed_env._handle_action_error(slot)
    assert error.value.reason == "realtime_image_timeout"
    assert slot.active and slot.metrics.stop is None
    timed_env._invalidate_overrun(error.value)
    assert _native_score(slot) == ("infra_invalid", None)


@pytest.mark.parametrize(
    "outcome,valid,method_failure,infra_error,expected",
    [
        ("agent_error", False, False, None, "infra_invalid"),  # unclassified worker failure
        ("infrastructure_invalid", False, True, "policy initialization failed", "infra_invalid"),
        ("agent_error", False, True, "renderer crashed", "infra_invalid"),
        ("reset", True, True, None, "unresolved"),
        ("client_aborted", True, True, None, "unresolved"),
    ],
)
def test_unscored_terminal_preserves_cause(
    timed_env, guard, monkeypatch, outcome, valid, method_failure, infra_error, expected
):
    slot = timed_env.slots[0]
    monkeypatch.setattr("rbench.runtime.environment.time.monotonic", lambda: 11.6)
    slot.metrics.method_failure = method_failure
    slot.infrastructure_error = infra_error
    timed_env.finish_slot(slot, outcome, valid)
    assert slot.outcome == outcome and slot.infrastructure_error == infra_error
    assert guard.clock.peak_s == 0.0
    assert _native_score(slot) == (expected, None)


@pytest.mark.parametrize("timing", ["offline", "setup"])
def test_controller_failure_outside_timing_window(timed_env, guard, monkeypatch, timing):
    slot = timed_env.slots[0]
    monkeypatch.setattr("rbench.runtime.environment.time.monotonic", lambda: 11.6)
    if timing == "offline":
        timed_env._realtime_guard = None
        expected = ("failure", 24)
    else:
        slot.metrics.start = None
        expected = ("unresolved", None)
    timed_env._handle_action_error(slot)
    assert _native_score(slot) == expected
    assert guard.clock.peak_s == 0.0
