"""Exercise simulation timing and rollout guards using explicit timestamps."""

import pytest

from ruabench.core.clock import (
    RealtimeOverrun,
    SimulationClock,
    action_chunk_duration_s,
    resolve_difficulty_layers,
)
from ruabench.core.config import group_default_path, read_document
from ruabench.runner.rollout import RealtimeGuard


@pytest.mark.parametrize(
    ("override", "preset", "target"),
    [
        ({"mode": "offline"}, "offline", None),
        ({"difficulty": "low"}, "low", 0.125),
        ({"difficulty": "medium"}, "medium", 0.25),
        ({"difficulty": "realtime"}, "realtime", 1.0),
        ({"difficulty": "custom", "time_scale": 0.5}, "custom", 0.5),
    ],
)
def test_runtime_override_matches_reported_pace(override, preset, target):
    mode, scale, resolved = resolve_difficulty_layers([{"difficulty": "medium"}, override])
    clock = SimulationClock(mode=mode, time_scale=scale, preset=resolved)
    assert clock.target_rtf == target
    assert clock.difficulty()["preset"] == preset
    assert clock.difficulty()["time_scale"] == target


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "offline", "time_scale": 0.25},
        {"difficulty": "low", "time_scale": 1.0},
        {"difficulty": "custom"},
        {"mode": "realtime", "time_scale": float("nan")},
        {"mode": "realtime", "time_scale": 0},
    ],
)
def test_invalid_timing_configuration_is_rejected(settings):
    with pytest.raises(ValueError, match="time_scale"):
        resolve_difficulty_layers([settings])


@pytest.mark.parametrize(("tier", "age"), [("low", 2.0), ("medium", 1.0), ("realtime", 0.25)])
def test_default_render_deadline_scales_with_online_pace(tier, age):
    defaults = read_document(group_default_path("runtime"))
    mode, scale, preset = resolve_difficulty_layers([defaults, {"difficulty": tier}])
    clock = SimulationClock(mode=mode, time_scale=scale, preset=preset)
    assert clock.image_age_budget_s(defaults["max_lag_s"], defaults["max_image_age_s"]) == age
    assert clock.image_age_budget_s(defaults["max_lag_s"], 0.75) == 0.75


def test_partial_reset_preserves_lag_but_new_batch_starts_on_time():
    clock = SimulationClock(time_scale=0.25)
    clock.start(10)
    assert clock.deadline_for(1) == 14
    assert clock.lag_s(1, now_wall_s=14.125) == 0.125

    clock.rebase_after_reset(had_active=True, reset_wall_s=2, sim_time_s=1, now_wall_s=16.125)
    assert clock.lag_s(1, now_wall_s=16.125) == 0.125

    clock.rebase_after_reset(had_active=False, reset_wall_s=2, sim_time_s=1, now_wall_s=30)
    assert clock.lag_s(1, now_wall_s=30) == 0
    assert clock.deadline_for(2) == 34


@pytest.fixture
def guard():
    guard = RealtimeGuard(lag_warning_s=0.25, image_warning_s=0.5, grace_s=0.25)
    guard.enabled = True
    return guard


def test_lag_grace_excludes_setup_and_restarts_after_recovery(guard):
    guard.check_lag(0.375, now_s=1)
    guard.exclude_setup(4)
    guard.check_lag(0.375, now_s=5.0625)
    guard.check_lag(0.25, now_s=5.125)
    guard.check_lag(0.375, now_s=6)
    with pytest.raises(RealtimeOverrun, match="realtime_clock_overrun"):
        guard.check_lag(0.375, now_s=6.25)
    incidents = guard.report(epoch=4, now_s=6.25)["clock"]["incidents"]
    assert [(i["outcome"], i["duration_s"]) for i in incidents] == [
        ("recovered", 0.125),
        ("sustained_overrun", 0.25),
    ]


def test_image_freshness_and_immediate_hard_timeout(guard):
    frame = {"snapshot_s": 1}
    assert guard.image_ready(frame, now_s=1.5)
    assert not guard.image_ready(frame, now_s=1.625)
    guard.check_image(0.625, now_s=1.625)
    fresh = {"snapshot_s": 1.625}
    assert not guard.image_ready(fresh, now_s=1.625)
    guard.check_image(0, now_s=1.75)
    assert guard.image_ready(fresh, now_s=1.75)
    with pytest.raises(RealtimeOverrun, match="realtime_image_timeout"):
        guard.check_image(1, now_s=3)


def test_synchronized_arms_budget_whole_control_ticks_per_frame():
    arms = {
        "left": {"actions": [{"duration_s": 0.06}, {"duration_s": 0.01}, {"duration_s": 0.05}]},
        "right": {"actions": [{"duration_s": 0.01}, {"duration_s": 0.11}]},
    }
    # Each frame waits for the slower arm, including the unpaired final frame.
    assert action_chunk_duration_s({"arms": arms}, control_hz=20) == (2 + 3 + 1) / 20
