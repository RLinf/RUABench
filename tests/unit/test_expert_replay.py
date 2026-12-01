import json
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from rbench.env.robot import RobotManager
from rbench.env.robots import get_robot_profile
from rbench.recording.eval_layout import LayoutMismatch
from rbench.recording.hdf5 import HDF5Recorder
from rbench.recording.replay import ReplayTrace, main

h5py = pytest.importorskip("h5py")


def record_episode(
    tmp_path,
    *,
    save_replay=True,
    steps=2,
    controller="expert",
    outcome="timeout",
    stop_step=None,
    finish_expert_after_success=False,
):
    profile = get_robot_profile("panda")
    config = SimpleNamespace(
        save_replay=save_replay,
        replay_controller=controller,
        layout={"layout_id": "layout-a", "scene": {"entities": [{"entity_id": "pump"}]}},
        task_id="C-TR-01",
        run=SimpleNamespace(seed=0, max_env_steps=2),
        environment=SimpleNamespace(
            robot=OmegaConf.create({"profile": "panda", "joint_control_hz": 200}),
            simulation=SimpleNamespace(physics_hz=200),
            camera=SimpleNamespace(frequency_hz=20),
        ),
        as_dict=lambda: {},
    )
    target = np.zeros((1, 9), dtype=np.float32)
    velocity = np.zeros_like(target)
    robot = SimpleNamespace(
        articulation=SimpleNamespace(data=SimpleNamespace(joint_vel_target=velocity)),
        env_index=0,
        arm_ids=tuple(range(7)),
        finger_ids=(7, 8),
        joint_names=profile.arm_joint_names,
        position_target=target,
        gripper_closing_effort_n=0,
    )
    recorder = HDF5Recorder(tmp_path, config)
    recorder.action_source_stopped_step = stop_step
    world = SimpleNamespace(robot=robot)
    state = {"robot": {"joint_pos": np.zeros(9), "finger_gap": 0.04}}
    rgb = np.zeros((2, 4, 3), dtype=np.uint8)
    recorder.capture(world, state, 0.0, rgb, rgb)
    for step in range(steps):
        target[0, :7] = step + 1
        target[0, 7:] = 0.015625 / (step + 1)
        velocity[0, :7] = step + 3
        robot.gripper_closing_effort_n = 2 + step
        if step:
            recorder.tool(step, "pump", -0.1, 0.5)
        recorder.command(robot, step / 200)
    if steps:
        recorder.capture(world, state, steps / 200, rgb, rgb)
    report = {
        "layout_id": "layout-a",
        "task_id": config.task_id,
        "physics_steps": steps,
        "instruction": "Test.",
        "seed": 0,
        "valid": True,
        "outcome": outcome,
        "task_result": {"status": "running", "score": 25},
        "sim_time_s": steps / 200,
        "resolved_config": {
            "run": {"finish_expert_after_success": finish_expert_after_success},
        },
    }
    recorder.finalize(report)
    return tmp_path, config, report


@pytest.fixture
def episode(tmp_path):
    return record_episode(tmp_path)


def test_legacy_hdf5_keeps_its_control_fields(tmp_path):
    directory, _, _ = record_episode(tmp_path, save_replay=False)
    with h5py.File(directory / "episode.hdf5") as file:
        assert file.attrs["schema"] == "rbench.expert.hdf5.v1"
        assert "layout_id" not in file.attrs
        assert set(file["control"]) == {"timestamp", "action", "gripper_closing_effort_n"}


def test_valid_early_failure_keeps_a_complete_empty_trace(tmp_path):
    directory, config, report = record_episode(tmp_path, steps=0)
    trace = ReplayTrace.read(directory, config)
    assert trace.steps == 0
    assert trace.velocities.shape == (0, 7)
    assert trace.comparison(report, 0)["matches"]


@pytest.mark.parametrize("controller", ["expert", "vla", "agent"])
def test_successful_evaluation_is_replayable_without_entering_expert_training(tmp_path, controller):
    directory, config, _ = record_episode(
        tmp_path, controller=controller, outcome="success", stop_step=1
    )
    with h5py.File(directory / "episode.hdf5") as file:
        assert file.attrs["controller"] == controller
        assert file.attrs["success"]
        assert bool(file.attrs["training_eligible"]) == (controller == "expert")
    trace = ReplayTrace.read(directory, config)
    assert trace.action_source_stopped_step == 1


def test_replay_uses_source_expert_termination_policy(tmp_path):
    directory, config, _ = record_episode(
        tmp_path, steps=3, outcome="success", finish_expert_after_success=True
    )
    config.run.max_env_steps = 3
    trace = ReplayTrace.read(directory, config)
    assert trace.steps == 3
    assert trace.finish_expert_after_success


@pytest.mark.parametrize("speed", [0.0, 0.5])
def test_vla_replay_preserves_gpu_targets_outside_soft_limits(tmp_path, monkeypatch, speed):
    directory, config, _ = record_episode(tmp_path, controller="vla")
    positions = [1.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    velocities = [speed] * 7
    with h5py.File(directory / "episode.hdf5", "r+") as file:
        file["control/action"][0, :7] = positions
        file["control/arm_velocity_target_rad_s"][0] = velocities
    trace = ReplayTrace.read(directory, config)

    # Exercise RobotManager's tensor path without launching Isaac in this unit test.
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(tensor=lambda row, **kw: row))
    robot = RobotManager(config.environment.robot)
    robot.sim = SimpleNamespace(device="cuda:0")
    robot.arm_ids, robot.finger_ids = tuple(range(7)), (7, 8)
    robot.joint_names = get_robot_profile("panda").arm_joint_names
    robot.joint_limits = [(-1.0, 1.0)] * 7
    robot._arm_slice = slice(0, 7)
    robot._position_target_array = robot._velocity_target_array = None
    robot.position_target = np.zeros((1, 9), dtype=np.float32)
    robot.effort_target = np.zeros_like(robot.position_target)
    velocity_target = np.zeros_like(robot.position_target)
    robot.articulation = SimpleNamespace(data=SimpleNamespace(joint_vel_target=velocity_target))

    robot.set_validated_arm_trajectory(positions, enforce_joint_limits=False)
    source_target = robot.position_target[0, :7].copy()
    robot.position_target.fill(0.0)
    trace.apply(0, SimpleNamespace(robot=robot))
    np.testing.assert_array_equal(robot.position_target[0, :7], source_target)
    np.testing.assert_array_equal(velocity_target[0, :7], velocities)
    with pytest.raises(ValueError, match="joint target exceeds limits"):
        robot.set_validated_arm_trajectory(positions, velocities)


def test_replay_applies_controls_and_tool_on_the_recorded_tick(episode):
    directory, config, report = episode
    trace = ReplayTrace.read(directory, config)
    actions = []
    world = SimpleNamespace(
        robot=SimpleNamespace(
            set_validated_arm_trajectory=lambda q, v, *, enforce_joint_limits: actions.append(
                ("arm", q, v, enforce_joint_limits)
            ),
            set_gripper=lambda gap: actions.append(("gap", gap)),
            set_gripper_closing_effort=lambda force: actions.append(("force", force)),
        ),
        command_tool=lambda *args: actions.append(("tool", *args)),
    )
    assert trace.steps == 2
    trace.apply(0, world)
    assert actions == [("arm", [1] * 7, [3] * 7, True), ("gap", 0.03125), ("force", 2.0)]
    trace.apply(1, world)
    assert actions[3:] == [
        ("arm", [2] * 7, [4] * 7, True),
        ("gap", 0.015625),
        ("force", 3.0),
        ("tool", "pump", -0.1, 0.5),
    ]
    assert trace.comparison(report, 2)["matches"]
    assert trace.comparison(report, 1)["differences"] == ["control_steps"]
    assert trace.comparison({**report, "outcome": "replay_source_end"}, 2)["differences"] == [
        "outcome"
    ]
    with h5py.File(directory / "episode.hdf5") as file:
        assert file.attrs["complete"]
        assert not file.attrs["training_eligible"]
        assert file["action"].shape == (1, 8)
        assert file["final_observation/observations/images/wrist"].shape == (2, 4, 3)


@pytest.mark.parametrize("problem", ["layout", "rows", "time", "partial", "joint_names"])
def test_replay_rejects_mismatched_or_incomplete_input(episode, problem):
    directory, config, _ = episode
    path = directory / "episode.hdf5"
    if problem == "partial":
        shutil.move(path, path.with_suffix(".hdf5.partial"))
    elif problem == "layout":
        config.layout["layout_id"] = "layout-b"
    else:
        with h5py.File(path, "r+") as file:
            if problem == "rows":
                file["control/action"].resize(1, axis=0)
            elif problem == "joint_names":
                file.attrs["joint_names_json"] = '["other"]'
            else:
                file["control/timestamp"][1] = 0.01
    with pytest.raises(ValueError, match="layout|shape|timestamps|unfinished|joint names"):
        ReplayTrace.read(directory, config)


@pytest.mark.parametrize(("matches", "exit_code"), [(True, 0), (False, 3)])
def test_replay_returns_comparison_exit_code_before_isaac_shutdown(
    episode, monkeypatch, matches, exit_code
):
    from rbench import runner
    from rbench.runtime import environment

    directory, config, _ = episode
    exit_codes = []
    session = SimpleNamespace(close=lambda: exit_codes.append(session.exit_code))
    monkeypatch.setattr(runner, "resolve_episode", lambda options: config)
    monkeypatch.setattr(runner, "configure_warp_cache", lambda: None)
    monkeypatch.setattr(runner, "SimulationSession", lambda: session)
    monkeypatch.setattr(
        environment,
        "RBenchEnvironment",
        lambda *args, **kwargs: SimpleNamespace(
            run=lambda: {"valid": True, "replay": {"matches": matches}}
        ),
    )
    assert main([str(directory), "--output", str(directory / "replay")]) == exit_code
    assert exit_codes == [exit_code]


def test_replay_missing_layout_exits_before_session_start(tmp_path, monkeypatch, capsys):
    from rbench import runner

    def unexpected_session():
        pytest.fail("input validation should precede simulator startup")

    monkeypatch.setattr(runner, "SimulationSession", unexpected_session)
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path / "missing"), "--output", str(tmp_path / "replay")])
    assert error.value.code == 2
    assert "eval_layout.json" in capsys.readouterr().err
    assert not (tmp_path / "replay" / "result.json").exists()


@pytest.mark.parametrize(
    "error",
    [LayoutMismatch(["scene differs"]), RuntimeError("requested device is unavailable")],
)
def test_replay_preserves_failure_before_environment_creation(episode, monkeypatch, error):
    from importlib import metadata

    from rbench import runner
    from rbench.runtime.environment import RBenchEnvironment

    directory, source_config, _ = episode
    trace = ReplayTrace.read(directory, source_config)
    output = directory / "replay"
    config = SimpleNamespace(
        task_id=source_config.task_id,
        policy=SimpleNamespace(kind="none"),
        write=lambda path: path.write_text("{}"),
        environment=OmegaConf.create(
            {
                "rendering": {"gpu_id": 0},
                "simulation": {"physics_hz": 200, "profile_timing": False, "device": "cpu"},
                "camera": {"width": 640, "height": 480, "frequency_hz": 20},
            }
        ),
        run=OmegaConf.create(
            {
                "mode": "offline",
                "seeds": [0],
                "num_envs": 1,
                "control_hz": 20,
                "parallel_planners": 1,
                "parallel_physics_threads": 2,
                "output": str(output),
                "max_lag_s": 0.25,
            }
        ),
    )

    def fail_startup(self):
        assert not self.slots
        raise error

    monkeypatch.setattr(RBenchEnvironment, "_initialize", fail_startup)
    monkeypatch.setattr(metadata, "version", lambda name: "probe")
    monkeypatch.setattr(runner, "resolve_episode", lambda options: config)
    monkeypatch.setattr(runner, "configure_warp_cache", lambda: None)
    monkeypatch.setattr(runner, "SimulationSession", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(ReplayTrace, "read", lambda *args: trace)

    assert main([str(directory), "--output", str(output)]) == 1
    result = json.loads((output / "result.json").read_text())
    assert not result["valid"]
    assert result["infrastructure_error"] == f"{type(error).__name__}: {error}"
    assert result["replay"]["playback"] is None
    assert not result["replay"]["matches"]
    assert not result["replay"]["differences"]
    assert str(error) in (output / "failure.txt").read_text()
