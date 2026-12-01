"""Unit tests for SimulationClock, time_scale validation, offline VLA, and difficulty scoring."""

from __future__ import annotations

import json
import math
import sys
import threading
import types
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench.cli import cli_overrides, episode_parser
from rbench.env.world import validate_config
from rbench.evaluation.native import EpisodeMetrics
from rbench.runtime.clock import (
    DIFFICULTY_SCHEMA,
    SimulationClock,
    difficulty_metadata,
    infer_difficulty_preset,
    normalize_difficulty_preset,
    resolve_difficulty_layers,
    resolve_difficulty_settings,
    scale_wall_timeout,
    validate_time_scale,
)
from rbench.runtime.config import RunConfig, RunMode
from rbench.runtime.environment import RBenchEnvironment
from rbench.runtime.interactive import InteractiveBridge
from rbench.runtime.realtime_guard import RealtimeGuard, RealtimeOverrun
from scripts.reports.score_difficulty import (
    aggregate_difficulty,
    load_episodes,
    render_markdown,
)
from scripts.reports.score_difficulty import (
    main as score_main,
)


class FakeWallClock:
    def __init__(self, start: float = 100.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.parametrize("scale", [0.125, 0.25, 0.5, 1.0, 1])
def test_validate_time_scale_accepts_realtime_unit_interval(scale):
    assert validate_time_scale(scale, mode="realtime") == pytest.approx(float(scale))


@pytest.mark.parametrize("bad", [0, -0.25, 1.0001, 2.0, float("nan"), float("inf"), True, "0.5"])
def test_validate_time_scale_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="time_scale"):
        validate_time_scale(bad, mode="realtime")


def test_validate_time_scale_forbids_non_unit_offline():
    assert validate_time_scale(1.0, mode="offline") == 1.0
    with pytest.raises(ValueError, match="realtime mode"):
        validate_time_scale(0.5, mode="offline")


def test_difficulty_metadata_distinguishes_offline_from_unit_realtime():
    off = difficulty_metadata(mode="offline", time_scale=1.0)
    rt = difficulty_metadata(mode="realtime", time_scale=0.25)
    custom = difficulty_metadata(mode="realtime", time_scale=0.3)
    assert off == {
        "schema": DIFFICULTY_SCHEMA,
        "preset": "offline",
        "timing_mode": "offline",
        "time_scale": None,
    }
    assert rt == {
        "schema": DIFFICULTY_SCHEMA,
        "preset": "easy",
        "timing_mode": "realtime",
        "time_scale": 0.25,
    }
    assert custom == {
        "schema": DIFFICULTY_SCHEMA,
        "preset": "custom",
        "timing_mode": "realtime",
        "time_scale": 0.3,
    }


@pytest.mark.parametrize(
    ("raw", "expected_mode", "expected_scale", "expected_preset"),
    [
        ("offline", "offline", 1.0, "offline"),
        ("relaxed", "realtime", 0.125, "relaxed"),
        ("easy", "realtime", 0.25, "easy"),
        ("medium", "realtime", 0.5, "medium"),
        ("middle", "realtime", 0.5, "medium"),
        ("realtime", "realtime", 1.0, "realtime"),
        ("hard", "realtime", 1.0, "realtime"),
    ],
)
def test_difficulty_presets_and_aliases_resolve_cleanly(
    raw, expected_mode, expected_scale, expected_preset
):
    assert normalize_difficulty_preset(raw) == expected_preset
    assert normalize_difficulty_preset(raw.upper()) == expected_preset
    mode, scale, preset = resolve_difficulty_settings(difficulty=raw)
    assert (mode, preset) == (expected_mode, expected_preset)
    assert scale == pytest.approx(expected_scale)
    assert infer_difficulty_preset(mode=mode, time_scale=scale) == expected_preset


def test_difficulty_preset_custom_conflicts_and_layers():
    # Custom preset requires explicit time_scale and realtime mode.
    assert resolve_difficulty_settings(difficulty="custom", time_scale=0.3) == (
        "realtime",
        pytest.approx(0.3),
        "custom",
    )
    with pytest.raises(ValueError, match="explicit time_scale"):
        resolve_difficulty_settings(difficulty="custom")
    with pytest.raises(ValueError, match="realtime mode"):
        resolve_difficulty_settings(difficulty="custom", mode="offline", time_scale=0.3)

    # Fixed preset rejects conflicting mode or time_scale in the same layer.
    with pytest.raises(ValueError, match="requires mode='realtime'"):
        resolve_difficulty_settings(difficulty="easy", mode="offline")
    with pytest.raises(ValueError, match="fixes time_scale=0.25"):
        resolve_difficulty_settings(difficulty="easy", time_scale=0.5)
    with pytest.raises(ValueError, match="unknown difficulty preset"):
        normalize_difficulty_preset("insane")

    # Multi-layer resolution: base runtime.yaml -> custom YAML -> CLI override.
    base = {"mode": "offline", "time_scale": 1.0, "difficulty": None}
    assert resolve_difficulty_layers([base, {"difficulty": "easy"}]) == (
        "realtime",
        pytest.approx(0.25),
        "easy",
    )
    assert resolve_difficulty_layers([base, {"difficulty": "easy"}, {"difficulty": "middle"}]) == (
        "realtime",
        pytest.approx(0.5),
        "medium",
    )
    assert resolve_difficulty_layers([base, {"difficulty": "easy"}, {"time_scale": 0.3}]) == (
        "realtime",
        pytest.approx(0.3),
        "custom",
    )
    assert resolve_difficulty_layers([base, {"difficulty": "custom"}, {"time_scale": 0.3}]) == (
        "realtime",
        pytest.approx(0.3),
        "custom",
    )
    with pytest.raises(ValueError, match="explicit time_scale"):
        resolve_difficulty_layers([base, {"difficulty": "custom"}])
    assert resolve_difficulty_layers([base, {"difficulty": "easy"}, {"mode": "offline"}]) == (
        "offline",
        pytest.approx(1.0),
        "offline",
    )

    # CLI parser & cli_overrides integration.
    parser = episode_parser()
    parsed = vars(parser.parse_args(["--task", "C-TR-01", "--difficulty", "middle"]))
    overrides = cli_overrides(parsed, physics_hz=200)
    assert overrides["runtime"]["mode"] == "realtime"
    assert overrides["runtime"]["time_scale"] == pytest.approx(0.5)
    assert overrides["runtime"]["difficulty"] == "medium"

    parsed_hard = vars(parser.parse_args(["--task", "C-TR-01", "--difficulty", "hard"]))
    overrides_hard = cli_overrides(parsed_hard, physics_hz=200)
    assert overrides_hard["runtime"]["mode"] == "realtime"
    assert overrides_hard["runtime"]["time_scale"] == pytest.approx(1.0)
    assert overrides_hard["runtime"]["difficulty"] == "realtime"

    parsed_custom = vars(
        parser.parse_args(["--task", "C-TR-01", "--difficulty", "custom", "--time-scale", "0.3"])
    )
    overrides_custom = cli_overrides(parsed_custom, physics_hz=200)
    assert overrides_custom["runtime"]["mode"] == "realtime"
    assert overrides_custom["runtime"]["time_scale"] == pytest.approx(0.3)
    assert overrides_custom["runtime"]["difficulty"] == "custom"

    with pytest.raises(ValueError, match="explicit time_scale"):
        cli_overrides(
            vars(parser.parse_args(["--task", "C-TR-01", "--difficulty", "custom"])),
            physics_hz=200,
        )


def test_simulation_clock_deadlines_lag_rebase_and_rtf():
    wall = FakeWallClock(1000.0)
    clock = SimulationClock(mode="realtime", time_scale=0.25, clock=wall)
    assert clock.target_rtf == 0.25
    clock.start()
    assert clock.epoch == 1000.0
    assert clock.deadline_for(1.0) == pytest.approx(1004.0)

    wall.advance(4.1)
    assert clock.lag_s(1.0) == pytest.approx(0.1)
    wall.advance(0.2)
    assert clock.lag_s(1.0) == pytest.approx(0.3)

    # Partial reset on live batch shifts epoch by reset wall duration.
    clock.rebase_after_reset(had_active=True, reset_wall_s=2.0, sim_time_s=1.0)
    assert clock.epoch == pytest.approx(1002.0)

    # Full reset on stopped batch rebases to current wall minus scaled sim time.
    wall.now = 2000.0
    clock.rebase_after_reset(had_active=False, reset_wall_s=5.0, sim_time_s=2.0)
    assert clock.epoch == pytest.approx(1992.0)
    assert clock.lag_s(2.0) == pytest.approx(0.0)

    assert clock.rtf(10.0, 40.0) == pytest.approx(0.25)
    assert clock.pace_ratio(10.0, 40.0) == pytest.approx(1.0)
    assert clock.image_age_budget_s(0.25) == pytest.approx(1.0)
    assert clock.image_age_budget_s(0.25, 0.4) == pytest.approx(0.4)
    assert SimulationClock(mode="realtime", time_scale=1.0).image_age_budget_s(
        0.25
    ) == pytest.approx(0.25)
    assert SimulationClock(mode="realtime", time_scale=0.125).image_age_budget_s(
        0.25
    ) == pytest.approx(2.0)
    assert SimulationClock(mode="realtime", time_scale=0.0001).image_age_budget_s(
        0.25
    ) == pytest.approx(30.0)

    offline_clock = SimulationClock(mode="offline", clock=wall)
    assert offline_clock.offline and offline_clock.target_rtf is None
    assert offline_clock.pace_ratio(10.0, 2.0) is None
    assert offline_clock.image_age_budget_s(0.25) == pytest.approx(0.25)


def test_scale_wall_timeout_handles_slow_waits_and_short_ops():
    assert scale_wall_timeout(120.0, 0.125, sim_duration_s=30.0, margin_s=30.0) == pytest.approx(
        270.0
    )
    assert scale_wall_timeout(120.0, 0.125, sim_duration_s=1.0, margin_s=30.0) == pytest.approx(
        120.0
    )
    assert scale_wall_timeout(120.0, 0.125, sim_duration_s=0.0, margin_s=30.0) == pytest.approx(
        120.0
    )
    assert scale_wall_timeout(120.0, None, sim_duration_s=30.0, margin_s=30.0) == pytest.approx(
        120.0
    )


def test_run_config_and_cli_time_scale_validation():
    cfg = RunConfig(mode=RunMode.REALTIME, time_scale=0.25)
    assert cfg.time_scale == pytest.approx(0.25)
    with pytest.raises(ValueError, match="realtime mode"):
        RunConfig(mode=RunMode.OFFLINE, time_scale=0.5)
    with pytest.raises(ValueError, match="time_scale"):
        RunConfig(mode=RunMode.REALTIME, time_scale=1.5)

    parser = episode_parser()
    parsed = vars(
        parser.parse_args(["--task", "C-TR-01", "--mode", "realtime", "--time-scale", "0.25"])
    )
    overrides = cli_overrides(parsed, physics_hz=200)
    assert overrides["runtime"]["time_scale"] == pytest.approx(0.25)

    env_cfg = OmegaConf.create(
        {
            "robot": {
                "joint_control_hz": 200,
                "gripper_mode": "binary",
                "gripper_step_m": 0.01,
                "position_m": [0, 0, 0],
            },
            "simulation": {"physics_hz": 200},
            "camera": {"enabled": False, "width": 640, "height": 480, "frequency_hz": 20},
            "rendering": {"hdr": "studio.hdr"},
            "scene": {"workcell": {"kind": "stub"}},
        }
    )
    task_cfg = OmegaConf.create({"entities": [{"role": "robot", "position": [0, 0, 0]}]})
    run_ok = OmegaConf.create(
        {
            "control_hz": 25,
            "max_lag_s": 0.25,
            "max_sim_time_s": 10.0,
            "seed": 0,
            "mode": "realtime",
            "time_scale": 0.5,
        }
    )
    validate_config(env_cfg, run_ok, task_cfg)
    run_bad = OmegaConf.merge(run_ok, {"mode": "offline", "time_scale": 0.5})
    with pytest.raises(ValueError, match="realtime mode"):
        validate_config(env_cfg, run_bad, task_cfg)


def test_runner_check_inputs_and_vla_offline_resolution(monkeypatch, tmp_path):
    from rbench import runner
    from rbench.env.scene import scene_manager
    from rbench.env.scene.assets import AssetResolver
    from rbench.experts import sequence

    # 1. Direct _check_inputs validation on real config defaults (no external USD assets needed).
    def default_objects(**runtime_overrides):
        objects = {
            name: OmegaConf.load(runner.CONFIG_DIR / f"{name}.yaml")
            for name in runner.CONFIG_GROUPS
        }
        objects["runtime"] = OmegaConf.merge(
            objects["runtime"], {"max_sim_time_s": 120.0}, runtime_overrides
        )
        return OmegaConf.create(objects)

    runner._check_inputs(default_objects(mode="realtime", time_scale=0.25))
    with pytest.raises(ValueError, match="realtime mode"):
        runner._check_inputs(default_objects(mode="offline", time_scale=0.25))
    with pytest.raises(ValueError, match="time_scale"):
        runner._check_inputs(default_objects(mode="realtime", time_scale=2.0))
    phase_obj = default_objects(mode="realtime", time_scale=0.5)
    phase_obj.rendering.submission_phase_s = 0.01
    with pytest.raises(ValueError, match="submission_phase_s"):
        runner._check_inputs(phase_obj)

    # 2. Full resolve_episode path for VLA offline + realtime time_scale without external USD files.
    task_file = tmp_path / "task.yaml"
    task_file.write_text("task_id: C-TR-01\n", encoding="utf-8")

    class StubTask:
        def __init__(self, cfg):
            self.cfg = cfg

        def validate_config(self):
            pass

        def sample_episode(self, seed):
            pass

        def scene_spec(self):
            return SimpleNamespace(entities=[])

    monkeypatch.setattr(
        runner,
        "load_task_definition",
        lambda source, sources, variant: {
            "task_id": "C-TR-01",
            "expert": {"type": "stub"},
            "parameters": {},
            "randomization": {},
            "entities": [],
            "overrides": {
                "simulation": {"contact_sensor": True},
                "camera": {
                    "enabled": True,
                    "position_m": [1.0, 0.0, 1.0],
                    "target_m": [0.0, 0.0, 0.5],
                    "vertical_fov_degrees": 60.0,
                },
                "rendering": {"hdr": str(tmp_path / "studio.hdr")},
            },
        },
    )
    monkeypatch.setattr(
        scene_manager,
        "resolve_scene_assets",
        lambda scene, sources=None: OmegaConf.merge(
            scene, {"workcell": {"robot_position_m": [0.0, 0.0, 0.0]}}
        ),
    )
    monkeypatch.setattr(scene_manager, "sample_appearance", lambda *a, **kw: None)
    monkeypatch.setattr(scene_manager, "sample_background", lambda *a, **kw: {"texture": "stub"})
    monkeypatch.setattr(runner, "create_task", lambda task_id, cfg: StubTask(cfg))
    monkeypatch.setattr(AssetResolver, "validate", lambda self, entities: None)
    monkeypatch.setattr(sequence, "validate_recipe", lambda data, entities: data)

    cfg_vla_offline = runner.resolve_episode(
        {
            "config": task_file,
            "mode": "offline",
            "policy_factory": "policy.gr00t.client:create",
            "camera": True,
        }
    )
    assert cfg_vla_offline.run.mode == "offline"
    assert cfg_vla_offline.policy.kind == "vla"
    assert cfg_vla_offline.run.time_scale == pytest.approx(1.0)

    cfg_vla_rt = runner.resolve_episode(
        {
            "config": task_file,
            "mode": "realtime",
            "time_scale": 0.25,
            "policy_factory": "rbench.runtime.vla:VLAAdapter",
            "camera": True,
        }
    )
    assert cfg_vla_rt.run.mode == "realtime"
    assert cfg_vla_rt.run.time_scale == pytest.approx(0.25)

    cfg_rt = runner.resolve_episode({"config": task_file, "mode": "realtime", "time_scale": 0.25})
    assert cfg_rt.run.time_scale == pytest.approx(0.25)
    assert cfg_rt.run.difficulty == "easy"

    for preset_in, exp_mode, exp_scale, exp_preset in (
        ("offline", "offline", 1.0, "offline"),
        ("relaxed", "realtime", 0.125, "relaxed"),
        ("easy", "realtime", 0.25, "easy"),
        ("middle", "realtime", 0.5, "medium"),
        ("hard", "realtime", 1.0, "realtime"),
    ):
        cfg_p = runner.resolve_episode({"config": task_file, "difficulty": preset_in})
        assert cfg_p.run.mode == exp_mode
        assert cfg_p.run.time_scale == pytest.approx(exp_scale)
        assert cfg_p.run.difficulty == exp_preset
        env = RBenchEnvironment(session=object(), config=cfg_p)
        if exp_mode == "offline":
            assert env._realtime_guard is None
        else:
            assert env._realtime_guard.soft_lag_s == pytest.approx(0.25)
            assert env._realtime_guard.hard_lag_s == pytest.approx(0.5)
            assert env._realtime_guard.soft_image_s == pytest.approx(0.25 / exp_scale)
            assert env._realtime_guard.grace_s == pytest.approx(0.25)

    cfg_custom = runner.resolve_episode(
        {"config": task_file, "difficulty": "custom", "time_scale": 0.3}
    )
    assert cfg_custom.run.mode == "realtime"
    assert cfg_custom.run.time_scale == pytest.approx(0.3)
    assert cfg_custom.run.difficulty == "custom"

    rt_yaml = tmp_path / "custom_runtime.yaml"
    rt_yaml.write_text("difficulty: easy\n", encoding="utf-8")
    cfg_yaml = runner.resolve_episode({"config": task_file, "runtime_config": rt_yaml})
    assert cfg_yaml.run.mode == "realtime"
    assert cfg_yaml.run.time_scale == pytest.approx(0.25)
    assert cfg_yaml.run.difficulty == "easy"

    with pytest.raises(ValueError, match="realtime mode"):
        runner.resolve_episode({"config": task_file, "mode": "offline", "time_scale": 0.25})


@pytest.mark.parametrize(("grace_s", "camera_step", "abort_step"), [(0.0, 3, 1), (0.25, 2, 2)])
def test_iterations_uses_scaled_deadlines_and_lag_check(
    monkeypatch, grace_s, camera_step, abort_step
):
    wall = FakeWallClock(500.0)
    monkeypatch.setattr("rbench.runtime.environment.time.monotonic", wall)

    run = object.__new__(RBenchEnvironment)
    run.config = SimpleNamespace(
        run=SimpleNamespace(
            mode="realtime",
            time_scale=0.25,
            max_lag_s=0.25,
            max_env_steps=4,
            max_sim_time_s=0.02,
            control_hz=50,
        ),
        environment=SimpleNamespace(
            simulation=SimpleNamespace(physics_hz=200),
            camera=SimpleNamespace(frequency_hz=100),
        ),
    )
    run.clock = SimulationClock(mode="realtime", time_scale=0.25, clock=wall)
    run._realtime_guard = RealtimeGuard(lag_warning_s=0.25, image_warning_s=1.0, grace_s=grace_s)
    run._offline = False
    run._offline_vla = False
    run._manual = False
    run.profiled = False
    run.stop = threading.Event()
    run.cancelled = set()
    run.command_bridge = None
    run.expert_enabled = False
    run.factory = None
    run.agent = None
    run.planner_pool = None
    run.dataset_recorder = None
    run.timings = {}
    run.max_lag_s = 0.0
    run.infrastructure_error = None
    run.steps = 0
    run.wall_s = 0.0

    slot = SimpleNamespace(
        index=0,
        episode_id="ep0",
        task=SimpleNamespace(),
        active=True,
        valid=True,
        outcome="running",
        start_step=0,
        action_source_stopped=False,
        in_flight=False,
        pending=None,
        actions=None,
        motion=SimpleNamespace(status="idle", update=lambda state: None),
        state={"sim_time_s": 0.0, "entities": {}, "robot": {"joint_pos": [0.0]}},
        world_state={"sim_time_s": 0.0},
        terminal_state={},
        result=None,
        first_success_s=None,
        metrics=EpisodeMetrics(),
    )
    run.slots = [slot]

    deadlines = []
    capacity_deadlines = []

    class FakeRenderer:
        last = {"frame_id": 0}
        pending = {}

        def wait_initial(self, *args, **kwargs):
            pass

        def submit(self, poses, sim_time_s, *, capacity_deadline_s=None, **kwargs):
            capacity_deadlines.append((sim_time_s, capacity_deadline_s))

        def poll(self, **kwargs):
            pass

    run.renderer = FakeRenderer()
    run.camera = SimpleNamespace(capture_started_s=0.0, capture_finished_s=0.0)
    run.render_poses = lambda: []
    run.render_visuals = lambda: []
    run.render_frame_processors = lambda: []
    run._collect_render_visuals = lambda incremental=True: ([], None)
    run._mark_visuals_synced = lambda: None
    run.sync_render_frame = lambda: None
    run.record_frame = lambda frame: None
    run.receive = lambda: None
    run.request = lambda s, now: None
    run._update_controls = lambda dt: None
    run.event = lambda s, **kw: None
    run.finish_slot = lambda s, outcome, valid=True: (
        setattr(s, "active", False) or setattr(s, "outcome", outcome)
    )

    def wait_for_control(deadline):
        deadlines.append(deadline)
        wall.now = max(wall.now, deadline)

    def step_physics(dt):
        run.steps += 1
        # Advance wall time by 0.02s per 0.005s sim step (= 0.25x speed, exact on pace).
        wall.advance(dt / 0.25)

    def snapshot_slot(s, **kwargs):
        s.state["sim_time_s"] = run.steps / 200.0
        return SimpleNamespace(status="running")

    run._wait_for_control = wait_for_control
    run._step_physics = step_physics
    run.snapshot_slot = snapshot_slot

    for _ in run._iterations():
        pass

    # At rho=0.25, dt=0.005s => 0.02s wall per step; camera_steps=2 => submits at steps 2 and 4.
    assert deadlines == pytest.approx([500.0, 500.02, 500.04, 500.06])
    assert capacity_deadlines[0][0] == pytest.approx(0.01)
    assert capacity_deadlines[0][1] == pytest.approx(500.0 + camera_step / 200 / 0.25)
    assert run.infrastructure_error is None
    assert run.max_lag_s == pytest.approx(0.0, abs=1e-9)
    assert run.wall_s == pytest.approx(0.08)

    # Short overruns reach the hard limit on the second step when grace is enabled.
    slot.active, slot.valid, slot.outcome = True, True, "running"
    run.steps, run.max_lag_s, run.infrastructure_error = 0, 0.0, None
    run.clock = SimulationClock(mode="realtime", time_scale=0.25, clock=wall)
    wall.now = 600.0

    def slow_step(dt):
        run.steps += 1
        wall.advance(dt / 0.25 + 0.30)

    run._step_physics = slow_step
    with pytest.raises(RealtimeOverrun) as error:
        list(run._iterations())
    assert error.value.reason == "realtime_clock_overrun"
    assert run.steps == abort_step
    assert run.max_lag_s == pytest.approx(0.30 * abort_step)


def test_offline_vla_pauses_at_control_boundary_with_zero_idle_drift():
    run = object.__new__(RBenchEnvironment)
    run.config = SimpleNamespace(
        run=SimpleNamespace(
            mode="offline",
            time_scale=1.0,
            max_lag_s=0.25,
            max_env_steps=20,
            max_sim_time_s=0.10,
            control_hz=20,
        ),
        environment=SimpleNamespace(
            simulation=SimpleNamespace(physics_hz=200),
            camera=SimpleNamespace(frequency_hz=20),
        ),
    )
    run.clock = SimulationClock(mode="offline")
    run._offline = True
    run._offline_vla = True
    run._manual = False
    run.profiled = False
    run.stop = threading.Event()
    run.cancelled = set()
    run.command_bridge = None
    run.expert_enabled = False
    run.factory = "test:policy"
    run.planner_pool = None
    run.dataset_recorder = None
    run.timings = {}
    run.max_lag_s = 0.0
    run.infrastructure_error = None
    run.steps = 0
    run.wall_s = 0.0
    run.frame_time = 0.0

    # Mock ActionController executing 1 action per chunk (8 steps = 0.04s) and tracking underruns.
    class FakeActions:
        def __init__(self):
            self.chunks = {}
            self.active = None
            self.pending = None
            self.started = False
            self.error = None
            self.completed_sim_time_s = None
            self.underruns = 0
            self.applied_steps = []

        @property
        def ready_for_observation(self):
            return not self.chunks and self.active is None

        def accept_chunk(self, payload, world_state, *, chunk_id):
            self.chunks[chunk_id] = 1
            self.end_step = run.steps + 10

        def update(self, world_state, *, control_boundary):
            if self.active is not None and run.steps >= self.end_step:
                self.active = None
                self.chunks.clear()
                self.completed_sim_time_s = run.steps / 200.0
            if control_boundary and self.active is None:
                if self.chunks:
                    self.active = next(iter(self.chunks))
                    self.started = True
                    self.applied_steps.append(run.steps)
                elif self.started:
                    self.underruns += 1

        def _prepare(self, world_state):
            pass

        def cancel(self):
            self.chunks.clear()
            self.active = None

    actions = FakeActions()
    slot = SimpleNamespace(
        index=0,
        episode_id="ep0",
        request_id=0,
        task=SimpleNamespace(),
        active=True,
        valid=True,
        outcome="running",
        start_step=0,
        action_source_stopped=False,
        in_flight=False,
        pending=None,
        actions=actions,
        motion=SimpleNamespace(status="idle", update=lambda state: None),
        state={"sim_time_s": 0.0, "entities": {}, "robot": {"joint_pos": [0.0]}},
        world_state={"sim_time_s": 0.0},
        terminal_state={},
        result=None,
        first_success_s=None,
        ages=[],
        delays=[],
        inference_times=[],
        rejected=0,
        metrics=EpisodeMetrics(),
    )
    run.slots = [slot]

    # Mock AgentProcess that delays each reply by 2 polls (simulating slow VLA inference).
    class FakeAgent:
        def __init__(self):
            self.requests = []
            self._pending = None
            self._polls_left = 0

        def publish(self, req):
            self.requests.append((run.steps, req["sim_time_s"], req["captured_sim_time_s"]))
            self._pending = req
            self._polls_left = 2
            return True

        def poll(self):
            if self._pending is None:
                return []
            if self._polls_left > 0:
                self._polls_left -= 1
                return []
            req, self._pending = self._pending, None
            return [
                {
                    "type": "reply",
                    "env_id": 0,
                    "episode_id": req["episode_id"],
                    "request_id": req["request_id"],
                    "frame_capture_started_s": 0.0,
                    "observed_s": 0.0,
                    "inference_started_s": 0.0,
                    "returned_s": 0.0,
                    "trajectory": {"actions": [{"duration_s": 0.04}]},
                }
            ]

    agent = FakeAgent()
    run.agent = agent
    recorded = []
    recorded_ids = set()

    def fake_record_frame(frame):
        if run.epoch is None or frame["frame_id"] in recorded_ids:
            return
        recorded_ids.add(frame["frame_id"])
        recorded.append(frame["sim_time_s"])

    class FakeRenderer:
        last = {"frame_id": 0, "sim_time_s": 0.0, "snapshot_s": 0.0, "finished_s": 0.0}
        frame = None
        pending = {}
        next_frame = None

        def wait_initial(self, *args, **kwargs):
            pass

        def submit(self, poses, sim_time_s, **kwargs):
            self.next_frame = {**self.last, "frame_id": self.last["frame_id"] + 1}
            self.next_frame["sim_time_s"] = sim_time_s

        def drain(self, *, on_frame=None):
            if self.next_frame is not None:
                self.last, self.next_frame = self.next_frame, None
                if on_frame is not None:
                    on_frame(self.last)

        def poll(self, *, on_frame=None, **kwargs):
            self.drain(on_frame=on_frame)

    run.renderer = FakeRenderer()
    run.camera = SimpleNamespace(capture_started_s=0.0, capture_finished_s=0.0)
    run.render_poses = lambda: []
    run.render_visuals = lambda: []
    run.render_frame_processors = lambda: []
    run._collect_render_visuals = lambda incremental=True: ([], None)
    run._mark_visuals_synced = lambda: None
    run.record_frame = fake_record_frame
    run._update_controls = lambda dt: None
    run.event = lambda s, **kw: None
    run.policy_observation = lambda s, now: {
        "episode_id": s.episode_id,
        "request_id": s.request_id,
        "sim_time_s": now,
        "captured_sim_time_s": run.frame_time,
    }
    run.apply_action = lambda s, payload: (
        (
            s.actions.accept_chunk(payload, s.world_state, chunk_id=f"c{s.request_id}"),
            None,
        )[1:]
        and (None, None)
    )
    run.finish_slot = lambda s, outcome, valid=True: (
        setattr(s, "active", False) or setattr(s, "outcome", outcome)
    )

    def step_physics(dt):
        run.steps += 1

    def snapshot_slot(s, **kwargs):
        s.state["sim_time_s"] = run.steps / 200.0
        s.world_state["sim_time_s"] = run.steps / 200.0
        return SimpleNamespace(status="running")

    run._step_physics = step_physics
    run.snapshot_slot = snapshot_slot

    for _ in run._iterations():
        pass
    run.renderer.drain(on_frame=run.record_frame)

    # Requests happened strictly at step 0 and step 10 (zero idle drift), zero underruns!
    assert [step for step, _, _ in agent.requests] == [0, 10]
    assert agent.requests[1][2] == pytest.approx(0.05)
    assert actions.applied_steps == [0, 10]
    assert actions.underruns == 0
    assert recorded == pytest.approx([0.0, 0.05, 0.10])


def test_interactive_bridge_metadata_and_scaled_timeout():
    bridge = InteractiveBridge()
    bridge.time_scale = 0.125
    assert bridge._call_timeout_s("wait", {"seconds": 30}) == pytest.approx(270.0)
    assert bridge._call_timeout_s("gripper", {"duration_s": 20}) == pytest.approx(190.0)
    assert bridge._call_timeout_s(
        "execute", {"actions": [{"duration_s": 0.5}] * 40}
    ) == pytest.approx(190.0)
    assert bridge._call_timeout_s("observe", {}) == pytest.approx(120.0)
    assert bridge._call_timeout_s("wait", {"seconds": 30}, None) == pytest.approx(120.0)
    assert bridge._call_timeout_s("wait", {"seconds": 30}, 5.0) == pytest.approx(5.0)


def _install_stub_rpent(monkeypatch):
    """Minimal pure-Python stub of rpent package so adapter logic is testable without external checkout."""
    rpent_mod = types.ModuleType("rpent")
    rpent_robots = types.ModuleType("rpent.robots")
    rpent_components = types.ModuleType("rpent.robots.components")
    rpent_client_base = types.ModuleType("rpent.robots.components.env_client_base")
    rpent_prompt = types.ModuleType("rpent.robots.prompt_bundle")
    rpent_spec = types.ModuleType("rpent.robots.robot_spec")
    rpent_runtime = types.ModuleType("rpent.robots.runtime")
    rpent_eval = types.ModuleType("rpent.evaluation")
    rpent_mem = types.ModuleType("rpent.memory")
    rpent_utils = types.ModuleType("rpent.utils")
    rpent_rpc = types.ModuleType("rpent.utils.rpc")
    rpent_rpc_client = types.ModuleType("rpent.utils.rpc.rpc_client")
    rpent_daemon = types.ModuleType("rpent.utils.daemon")
    rpent_tools = types.ModuleType("rpent.tools")
    rpent_toolkit = types.ModuleType("rpent.tools.toolkit")
    rpent_session = types.ModuleType("rpent.session")

    class BaseEnvClient:
        def __init__(self, client, expected_meta=None, reset_on_connect=False):
            self._client = client

    class PromptBundle:
        def __init__(self, system, user):
            self.system, self.user = system, user

    class RobotSpec:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class RunConfigStub:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    rpent_client_base.BaseEnvClient = BaseEnvClient
    rpent_prompt.PromptBundle = PromptBundle
    rpent_spec.RobotSpec = RobotSpec
    rpent_spec.RunConfig = RunConfigStub
    rpent_runtime.try_spawn_server = lambda *a, **kw: None
    rpent_runtime.try_wait_server = lambda *a, **kw: {}
    rpent_eval.write_json_atomic = lambda path, data: None
    rpent_mem.MemoryManager = object
    rpent_rpc.make_rpc_client = lambda endpoint: None
    rpent_rpc.wait_for_ready = lambda *a, **kw: None
    rpent_rpc_client.RpcError = type("RpcError", (RuntimeError,), {})
    rpent_daemon.ProcessDaemon = object
    rpent_daemon.pick_free_port = lambda: 8785
    rpent_tools.ToolResult = lambda data=None, images=None: SimpleNamespace(
        data=data, images=images
    )
    rpent_tools.iter_tools = lambda obj: ()
    rpent_tools.tool = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
    rpent_toolkit.Toolkit = object
    rpent_session.EnvState = object

    for name, module in {
        "rpent": rpent_mod,
        "rpent.robots": rpent_robots,
        "rpent.robots.components": rpent_components,
        "rpent.robots.components.env_client_base": rpent_client_base,
        "rpent.robots.prompt_bundle": rpent_prompt,
        "rpent.robots.robot_spec": rpent_spec,
        "rpent.robots.runtime": rpent_runtime,
        "rpent.evaluation": rpent_eval,
        "rpent.memory": rpent_mem,
        "rpent.utils": rpent_utils,
        "rpent.utils.rpc": rpent_rpc,
        "rpent.utils.rpc.rpc_client": rpent_rpc_client,
        "rpent.utils.daemon": rpent_daemon,
        "rpent.tools": rpent_tools,
        "rpent.tools.toolkit": rpent_toolkit,
        "rpent.session": rpent_session,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_rpent_adapter_time_scale_cli_timeout_and_prompt(monkeypatch, tmp_path):
    import argparse
    import importlib
    from pathlib import Path

    rpent_root = Path(__file__).resolve().parents[2] / "policy/rpent"
    monkeypatch.syspath_prepend(str(rpent_root))
    _install_stub_rpent(monkeypatch)
    for mod in list(sys.modules):
        if mod.startswith("robots.rbench"):
            monkeypatch.delitem(sys.modules, mod, raising=False)

    robot_spec = importlib.import_module("robots.rbench.robot_spec")
    env_client = importlib.import_module("robots.rbench.environment.env_client")
    rpent_runtime = importlib.import_module("robots.rbench.environment.runtime")
    prompt_mod = importlib.import_module("robots.rbench.prompts.system")

    # 1. Prompt must NOT leak time_scale / rho and must state wait uses simulation duration.
    rt_prompt = prompt_mod.system_prompt({"timing_mode": "realtime"})
    assert "simulation duration" in rt_prompt["TIMING"]
    assert "wall-clock duration" not in rt_prompt["TIMING"]
    assert "time_scale" not in rt_prompt["TIMING"]

    # 2. CLI parsing, validation, owned episode_args passthrough, and --env-args reservation.
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--planner-timeout-s", type=int, default=None)
    robot_spec._add_cli_args(parser, False)
    args = parser.parse_args(["--task", "C-TR-01", "--time-scale", "0.25"])
    args.planner, args.explore, args.output_dir = "codex", False, str(tmp_path)
    cfg = robot_spec._parse_config(args)
    robot_spec._prepare_memory(args, cfg)
    assert cfg.task_desc["time_scale"] == pytest.approx(0.25)
    assert cfg.task_desc["difficulty"]["time_scale"] == pytest.approx(0.25)
    assert "time_scale" not in cfg.prompt_vars
    cmd = rpent_runtime.episode_args(args, tmp_path)
    assert "--time-scale" in cmd and cmd[cmd.index("--time-scale") + 1] == "0.25"

    bad_extra = parser.parse_args(["--task", "C-TR-01", "--env-args", "--time-scale 0.5"])
    bad_extra.planner, bad_extra.explore, bad_extra.output_dir = "codex", False, str(tmp_path)
    robot_spec._prepare_memory(bad_extra, robot_spec._parse_config(bad_extra))
    with pytest.raises(ValueError, match="not allowed"):
        rpent_runtime.episode_args(bad_extra, tmp_path)

    bad_offline = parser.parse_args(
        ["--task", "C-TR-01", "--timing-mode", "offline", "--time-scale", "0.5"]
    )
    bad_offline.planner, bad_offline.explore, bad_offline.output_dir = "codex", False, str(tmp_path)
    with pytest.raises(ValueError, match="realtime mode"):
        robot_spec._parse_config(bad_offline)

    # 3. Borrowed endpoint mismatch check.
    borrowed = parser.parse_args(
        ["--env-endpoint", "http://127.0.0.1:8785", "--time-scale", "0.25"]
    )
    borrowed.planner, borrowed.explore, borrowed.output_dir = "codex", False, str(tmp_path)
    monkeypatch.setattr(
        robot_spec,
        "_connect",
        lambda ep, env_id=0: (
            object(),
            {
                "mode": "realtime",
                "difficulty": {
                    "schema": DIFFICULTY_SCHEMA,
                    "timing_mode": "realtime",
                    "time_scale": 0.5,
                },
            },
        ),
    )
    with pytest.raises(ValueError, match="does not match borrowed"):
        robot_spec._prepare_memory(borrowed, robot_spec._parse_config(borrowed))

    # 4. Env client scales RPC timeout for wait/gripper/execute under slow time_scale.
    recorded = []

    class DummyRPC:
        def call(self, name, **kwargs):
            recorded.append((name, kwargs.get("timeout_s")))
            return {
                "episode_id": "ep1",
                "sim_time_s": 30.0,
                "captured_sim_time_s": 30.0,
                "status": {"active": True, "valid": True, "success": False, "outcome": None},
            }

    client = env_client.RBenchEnvClient(
        DummyRPC(),
        {
            "mode": "realtime",
            "difficulty": {
                "schema": DIFFICULTY_SCHEMA,
                "timing_mode": "realtime",
                "time_scale": 0.125,
            },
        },
    )
    client.observe()
    client.wait(30.0)
    assert recorded[-1] == ("env.wait", pytest.approx(280.0))


def _write_result(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_difficulty_scoring_keeps_completed_reset_archives(tmp_path):
    run = object.__new__(RBenchEnvironment)
    run.clock = SimulationClock(mode="realtime", time_scale=0.5)
    run.config = OmegaConf.create(
        {
            "task_id": "TEST-TASK",
            "run": {
                "mode": "realtime",
                "control_hz": 20,
                "max_lag_s": 0.25,
                "max_env_steps": 2000,
                "max_sim_time_s": 10.0,
            },
            "environment": {
                "scene": {"kind": "warehouse"},
                "simulation": {"physics_hz": 200},
                "camera": {"frequency_hz": 20},
            },
        }
    )
    run.command_bridge = run.factory = None
    run.expert_enabled = run._manual = False
    run.seeds = (0,)
    slot = SimpleNamespace(
        log=True,
        output=tmp_path,
        config=None,
        task=SimpleNamespace(instruction="Test instruction"),
        terminal_state={"sim_time_s": 5.0},
        valid=True,
        result=None,
        actions=None,
        infrastructure_error=None,
    )
    for seed, outcome in enumerate(("success", "timeout", "running")):
        slot.seed = seed
        slot.episode_id = f"episode-{seed}"
        slot.outcome = outcome
        slot.active = outcome == "running"
        slot.metrics = EpisodeMetrics()
        run._archive_before_reset(slot)
        report = tmp_path / "episodes" / slot.episode_id / "episode_metrics.json"
        assert json.loads(report.read_text())["execution"]["max_image_age_s"] == 0.5

    episodes = load_episodes([tmp_path])
    assert {episode.episode_id for episode in episodes} == {"episode-0", "episode-1"}
    assert {episode.time_scale for episode in episodes} == {0.5}
    assert aggregate_difficulty(episodes, scales=[0.5])["overall"]["time_score_S"] == 0.5


def test_markdown_progress_uses_points_and_retention_uses_a_ratio(tmp_path):
    for mode, scale, score in (("offline", None, 80), ("realtime", 0.5, 40)):
        _write_result(
            tmp_path / mode / "result.json",
            {
                "task_id": "TEST-TASK",
                "valid": True,
                "outcome": "timeout",
                "difficulty": {"timing_mode": mode, "time_scale": scale},
                "task_result": {"score": score},
            },
        )
    report = aggregate_difficulty(load_episodes([tmp_path]), scales=[0.5])
    assert report["overall"]["progress_time_score_S"] == 0.4
    assert "| Progress Score (/100) | 80.000 | 40.000 | 40.000 | 0.500 |" in render_markdown(report)


def test_difficulty_scoring_matches_example_and_handles_edge_cases(tmp_path):
    # Task A reproduces the design doc example:
    # rho = 1/8, 1/4, 1/2, 1 => SR = 0.8, 0.6, 0.2, 0.0; offline = 0.8 => S = 0.4, R = 0.5.
    task_a_rates = {
        ("offline", None): [True, True, True, True, False],  # 0.8
        ("realtime", 0.125): [True, True, True, True, False],  # 0.8
        ("realtime", 0.25): [True, True, True, False, False],  # 0.6
        ("realtime", 0.5): [True, False, False, False, False],  # 0.2
        ("realtime", 1.0): [False, False, False, False, False],  # 0.0
    }
    counter = 0
    for (mode, scale), outcomes in task_a_rates.items():
        for seed, ok in enumerate(outcomes):
            counter += 1
            ep_id = f"taskA-{counter}"
            run_dir = tmp_path / f"run_{counter}"
            record = {
                "task_id": "TASK-A",
                "episode_id": ep_id,
                "seed": seed,
                "mode": mode,
                "difficulty": {
                    "schema": DIFFICULTY_SCHEMA,
                    "timing_mode": mode,
                    "time_scale": scale,
                },
                "valid": True,
                "outcome": "success" if ok else "timeout",
                "task_result": {"score": 100 if ok else 40},
                "inference_s": {"mean": 0.5, "p95": 0.8, "max": 1.0, "count": 10},
                "max_lag_s": 0.02,
                "device": "cuda:0",
            }
            # Write top-level, env_0, archived episode, and renderer result.json to verify dedup!
            _write_result(
                run_dir / "result.json",
                {
                    "task_id": "TASK-A",
                    "mode": mode,
                    "difficulty": record["difficulty"],
                    "device": "cuda:0",
                    "max_lag_s": 0.02,
                    "environments": [record],
                },
            )
            _write_result(run_dir / "env_0" / "result.json", record)
            _write_result(run_dir / "env_0" / "episodes" / ep_id / "result.json", record)
            _write_result(run_dir / "renderer" / "result.json", {"renderer_pid": 123, "sent": 10})

    # Add an invalid realtime episode for TASK-A at rho=1.0; must NOT pollute SR!
    _write_result(
        tmp_path / "invalid_run" / "result.json",
        {
            "task_id": "TASK-A",
            "episode_id": "taskA-invalid",
            "seed": 99,
            "mode": "realtime",
            "difficulty": {
                "schema": DIFFICULTY_SCHEMA,
                "timing_mode": "realtime",
                "time_scale": 1.0,
            },
            "valid": False,
            "outcome": "infrastructure_invalid",
        },
    )

    # Task B: offline = 0/2 (0.0) to verify zero-denominator safety, plus legacy format without "difficulty"!
    for idx, (mode, scale) in enumerate(
        [
            ("offline", None),
            ("realtime", 0.125),
            ("realtime", 0.25),
            ("realtime", 0.5),
            ("realtime", 1.0),
        ]
    ):
        _write_result(
            tmp_path / f"legacy_b_{idx}" / "result.json",
            {
                "task_id": "TASK-B",
                "episode_id": f"taskB-{idx}",
                "seed": 0,
                "valid": True,
                "outcome": "timeout",
                "task_result": {"score": 20},
                "resolved_config": {
                    "run": {"mode": mode, "time_scale": 1.0 if scale is None else scale}
                },
            },
        )

    episodes = load_episodes([tmp_path])
    # 25 valid + 1 invalid for TASK-A, 5 valid for TASK-B => 31 deduplicated episodes.
    assert len(episodes) == 31
    report = aggregate_difficulty(
        episodes,
        system_name="TestPolicy",
        deployment_note="1x H100 local",
    )

    task_a = report["tasks"]["TASK-A"]
    assert task_a["complete_realtime"] is True
    assert task_a["sr_offline"] == pytest.approx(0.8)
    assert task_a["time_score_S"] == pytest.approx(0.4)
    assert task_a["speed_retention_R"] == pytest.approx(0.5)
    assert task_a["tiers"]["1.0"]["invalid_episodes"] == 1
    assert task_a["tiers"]["1.0"]["valid_episodes"] == 5

    # TASK-B has offline SR == 0 => R is None (no ZeroDivisionError!), progress is 0.20.
    task_b = report["tasks"]["TASK-B"]
    assert task_b["sr_offline"] == pytest.approx(0.0)
    assert task_b["time_score_S"] == pytest.approx(0.0)
    assert task_b["speed_retention_R"] is None
    assert task_b["progress_offline"] == pytest.approx(0.2)
    assert task_b["progress_time_score_S"] == pytest.approx(0.2)
    assert task_b["progress_retention_R"] == pytest.approx(1.0)

    # Overall macro-average across TASK-A and TASK-B:
    # mean S = (0.4 + 0.0) / 2 = 0.2; mean offline = (0.8 + 0.0) / 2 = 0.4; ratio of means R = 0.5!
    overall = report["overall"]
    assert overall["time_score_S"] == pytest.approx(0.2)
    assert overall["sr_offline"] == pytest.approx(0.4)
    assert overall["speed_retention_R"] == pytest.approx(0.5)
    assert report["log_spaced"] is True
    assert report["invalid_episodes"] == 1

    md = render_markdown(report)
    assert "TASK-A" in md and "TASK-B" in md and "0.400" in md and "0.500" in md

    json_out = tmp_path / "out" / "summary.json"
    md_out = tmp_path / "out" / "summary.md"
    assert (
        score_main(
            [
                "--input",
                str(tmp_path),
                "--system-name",
                "TestPolicy",
                "--json-out",
                str(json_out),
                "--markdown-out",
                str(md_out),
            ]
        )
        == 0
    )
    assert json.loads(json_out.read_text())["overall"]["speed_retention_R"] == pytest.approx(0.5)
    assert md_out.is_file()


def test_difficulty_scoring_partial_and_non_log_spaced():
    episodes = [
        SimpleNamespace(
            task_id="T1",
            episode_id="e1",
            seed=0,
            timing_mode="realtime",
            time_scale=0.5,
            valid=True,
            outcome="success",
            success=True,
            progress=1.0,
            sim_time_s=10.0,
            wall_time_s=20.0,
            rtf=0.5,
            target_rtf=0.5,
            pace_ratio=1.0,
            max_lag_s=0.01,
            inference_mean_s=None,
            inference_p95_s=None,
            inference_max_s=None,
            device=None,
            source="x",
        )
    ]
    strict = aggregate_difficulty(episodes, scales=[0.25, 0.5, 1.0], allow_partial=False)
    assert strict["tasks"]["T1"]["complete_realtime"] is False
    assert strict["tasks"]["T1"]["time_score_S"] is None

    partial = aggregate_difficulty(episodes, scales=[0.25, 0.5, 1.0], allow_partial=True)
    assert partial["tasks"]["T1"]["time_score_S"] == pytest.approx(1.0)

    non_log = aggregate_difficulty(episodes, scales=[0.2, 0.5, 1.0], allow_partial=True)
    assert non_log["log_spaced"] is False
    assert not math.isnan(non_log["overall"]["time_score_S"])


def test_rpent_difficulty_presets_and_scorer_preset_cli(monkeypatch, tmp_path):
    import argparse
    import importlib
    from pathlib import Path

    rpent_root = Path(__file__).resolve().parents[2] / "policy/rpent"
    monkeypatch.syspath_prepend(str(rpent_root))
    _install_stub_rpent(monkeypatch)
    for mod in list(sys.modules):
        if mod.startswith("robots.rbench"):
            monkeypatch.delitem(sys.modules, mod, raising=False)

    robot_spec = importlib.import_module("robots.rbench.robot_spec")
    rpent_runtime = importlib.import_module("robots.rbench.environment.runtime")

    parser = argparse.ArgumentParser()
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--planner-timeout-s", type=int, default=None)
    robot_spec._add_cli_args(parser, False)

    # Owned startup via presets & aliases (middle -> medium, hard -> realtime, custom -> requires --time-scale).
    for flag, expected_mode, expected_scale, expected_preset in (
        (["--task", "C-TR-01", "--difficulty", "offline"], "offline", None, "offline"),
        (["--task", "C-TR-01", "--difficulty", "relaxed"], "realtime", 0.125, "relaxed"),
        (["--task", "C-TR-01", "--difficulty", "easy"], "realtime", 0.25, "easy"),
        (["--task", "C-TR-01", "--difficulty", "middle"], "realtime", 0.5, "medium"),
        (["--task", "C-TR-01", "--difficulty", "hard"], "realtime", 1.0, "realtime"),
        (
            ["--task", "C-TR-01", "--difficulty", "custom", "--time-scale", "0.3"],
            "realtime",
            0.3,
            "custom",
        ),
    ):
        args = parser.parse_args(flag)
        args.planner, args.explore, args.output_dir = "codex", False, str(tmp_path)
        cfg = robot_spec._parse_config(args)
        robot_spec._prepare_memory(args, cfg)
        assert cfg.task_desc["timing_mode"] == expected_mode
        assert cfg.task_desc["time_scale"] == expected_scale
        assert cfg.task_desc["difficulty"]["preset"] == expected_preset
        assert "difficulty" not in cfg.prompt_vars and "time_scale" not in cfg.prompt_vars
        cmd = rpent_runtime.episode_args(args, tmp_path)
        assert cmd[cmd.index("--difficulty") + 1] == expected_preset

    # Custom without --time-scale fails validation; --difficulty in --env-args is rejected.
    bad_custom = parser.parse_args(["--task", "C-TR-01", "--difficulty", "custom"])
    bad_custom.planner, bad_custom.explore, bad_custom.output_dir = "codex", False, str(tmp_path)
    with pytest.raises(ValueError, match="--time-scale"):
        robot_spec._parse_config(bad_custom)

    bad_env_args = parser.parse_args(["--task", "C-TR-01", "--env-args", "--difficulty easy"])
    bad_env_args.planner, bad_env_args.explore, bad_env_args.output_dir = (
        "codex",
        False,
        str(tmp_path),
    )
    robot_spec._prepare_memory(bad_env_args, robot_spec._parse_config(bad_env_args))
    with pytest.raises(ValueError, match="not allowed"):
        rpent_runtime.episode_args(bad_env_args, tmp_path)

    # Borrowed endpoint --difficulty verification (matching and mismatching).
    monkeypatch.setattr(
        robot_spec,
        "_connect",
        lambda ep, env_id=0: (
            object(),
            {
                "mode": "realtime",
                "difficulty": {
                    "schema": DIFFICULTY_SCHEMA,
                    "preset": "medium",
                    "timing_mode": "realtime",
                    "time_scale": 0.5,
                },
            },
        ),
    )
    ok_borrowed = parser.parse_args(
        ["--env-endpoint", "http://127.0.0.1:8785", "--difficulty", "middle"]
    )
    ok_borrowed.planner, ok_borrowed.explore, ok_borrowed.output_dir = "codex", False, str(tmp_path)
    cfg_b = robot_spec._parse_config(ok_borrowed)
    robot_spec._prepare_memory(ok_borrowed, cfg_b)
    assert cfg_b.task_desc["difficulty"]["preset"] == "medium"

    bad_borrowed = parser.parse_args(
        ["--env-endpoint", "http://127.0.0.1:8785", "--difficulty", "easy"]
    )
    bad_borrowed.planner, bad_borrowed.explore, bad_borrowed.output_dir = (
        "codex",
        False,
        str(tmp_path),
    )
    with pytest.raises(ValueError, match="does not match borrowed"):
        robot_spec._prepare_memory(bad_borrowed, robot_spec._parse_config(bad_borrowed))

    # score_difficulty CLI accepts preset names & aliases in --scales.
    for preset, scale in (("easy", 0.25), ("medium", 0.5), ("realtime", 1.0)):
        _write_result(
            tmp_path / f"run_{preset}" / "result.json",
            {
                "task_id": "T-PRESET",
                "episode_id": f"ep-{preset}",
                "valid": True,
                "outcome": "success" if scale <= 0.5 else "timeout",
                "difficulty": {
                    "schema": DIFFICULTY_SCHEMA,
                    "preset": preset,
                    "timing_mode": "realtime",
                    "time_scale": scale,
                },
            },
        )
    json_out = tmp_path / "preset_report.json"
    assert (
        score_main(
            [
                "--input",
                str(tmp_path),
                "--scales",
                "easy",
                "middle",
                "hard",
                "--json-out",
                str(json_out),
            ]
        )
        == 0
    )
    report = json.loads(json_out.read_text())
    assert report["scales"] == [0.25, 0.5, 1.0]
    assert report["preset_labels"] == ["easy", "medium", "realtime"]
    assert report["overall"]["time_score_S"] == pytest.approx(2 / 3)
