"""Owned startup must not observe, pause physics, or stop borrowed services."""

from argparse import ArgumentParser
from types import SimpleNamespace

import pytest
from robots.rbench import robot_spec
from robots.rbench.environment import runtime
from rpent.dashboard.events import NullDashboardEventSink
from rpent.robots import runtime as official_runtime


def arguments(tmp_path, *extra):
    parser = ArgumentParser()
    robot_spec._add_cli_args(parser, False)
    args = parser.parse_args(list(extra))
    args.planner, args.explore, args.output_dir = "codex", False, str(tmp_path)
    return args


@pytest.fixture
def service(monkeypatch):
    calls, daemons = [], []

    class RPC:
        def call(self, name, **kwargs):
            calls.append(name)
            assert name == "env.get_env_meta"
            return {"mode": "realtime", "task_id": "C-TR-01", "seed": 3}

    class Daemon:
        def __init__(self, **kwargs):
            self.kwargs, self.stopped = kwargs, False
            daemons.append(self)

        def start(self):
            calls.append("start")

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(runtime, "RBenchDaemon", Daemon)
    monkeypatch.setattr(runtime, "make_rpc_client", lambda endpoint, env_id=0: RPC())
    monkeypatch.setattr(official_runtime, "wait_for_ready", lambda *a, **kw: None)
    return calls, daemons


def test_owned_lifecycle_prepares_prompt_before_start_without_observation(tmp_path, service):
    args = arguments(tmp_path, "--task", "C-TR-01", "--seed", "3")
    args.planner_timeout_s = 6000
    config = robot_spec._parse_config(args)
    robot_spec._prepare_memory(args, config)
    calls, created = service
    assert not calls
    assert config.prompt_vars["timing_mode"] == "realtime"
    owned, connection = robot_spec._init_runtime(args, tmp_path, NullDashboardEventSink(), None)
    assert calls == ["start", "env.get_env_meta"]
    assert owned == created and connection["metadata"]["seed"] == 3
    assert (tmp_path / "rbench-launch.json").exists()
    cmd = created[0].kwargs["cmd"]
    assert "--parent-watch" in cmd
    assert cmd[cmd.index("--final-evaluation-timeout-s") + 1] == "6120"
    assert str(tmp_path / "environment") in cmd


@pytest.mark.parametrize("timing_flag", ["--timing-mode", "--difficulty"])
def test_offline_owned_layout_is_forwarded_to_the_replay_recorder(tmp_path, timing_flag):
    layout = tmp_path / "eval_layout.json"
    layout.write_text(
        '{"layout_id":"layout-a","task_id":"C-TR-01","source_seed":3,'
        '"resolved":{"environment":{"scene":{"kind":"warehouse"}}}}'
    )
    args = arguments(tmp_path, "--layout", str(layout), timing_flag, "offline", "--save-replay")
    config = robot_spec._parse_config(args)
    robot_spec._prepare_memory(args, config)
    assert config.task_desc["layout_id"] == "layout-a"
    assert config.task_desc["scene"] == "warehouse"
    assert args._rbench_layout_identity == ("C-TR-01", 3)
    expected = [
        "--layout",
        str(layout),
        "--mode",
        "offline",
        "--output",
        str(tmp_path / "environment"),
    ]
    if timing_flag == "--difficulty":
        expected.extend(("--difficulty", "offline"))
    assert runtime.episode_args(args, tmp_path) == [*expected, "--save-replay"]


@pytest.mark.parametrize("scene", [None, "warehouse"])
def test_owned_task_lets_the_environment_resolve_an_omitted_scene(tmp_path, scene):
    scene_args = () if scene is None else ("--scene", scene)
    args = arguments(tmp_path, "--task", "L-EXTRACT-01", *scene_args)
    config = robot_spec._parse_config(args)
    robot_spec._prepare_memory(args, config)
    command = runtime.episode_args(args, tmp_path)
    if scene is None:
        assert "--scene" not in command
        assert "scene" not in config.task_desc
    else:
        assert command[command.index("--scene") + 1] == scene
        assert config.task_desc["scene"] == scene


def test_mode_mismatch_stops_owned_server_before_first_observation(tmp_path, service):
    args = arguments(tmp_path, "--task", "C-TR-01", "--seed", "3", "--timing-mode", "offline")
    robot_spec._prepare_memory(args, robot_spec._parse_config(args))
    with pytest.raises(RuntimeError, match="timing mode changed"):
        robot_spec._init_runtime(args, tmp_path, NullDashboardEventSink(), None)
    calls, created = service
    assert created[0].stopped
    assert calls == ["start", "env.get_env_meta"]


def test_startup_failure_cleans_owned_server(tmp_path, service, monkeypatch):
    args = arguments(tmp_path, "--task", "C-TR-01")
    robot_spec._prepare_memory(args, robot_spec._parse_config(args))

    def fail(*args, **kwargs):
        raise TimeoutError("not ready")

    monkeypatch.setattr(official_runtime, "wait_for_ready", fail)
    with pytest.raises(RuntimeError, match="not ready"):
        robot_spec._init_runtime(args, tmp_path, NullDashboardEventSink(), None)
    assert service[1][0].stopped


def test_borrowed_server_has_no_owned_daemon(tmp_path, monkeypatch):
    args = arguments(tmp_path, "--env-endpoint", "http://existing")
    rpc = object()
    monkeypatch.setattr(
        robot_spec, "_connect", lambda endpoint, env_id=0: (rpc, {"mode": "offline"})
    )
    robot_spec._prepare_memory(args, robot_spec._parse_config(args))
    owned, connection = robot_spec._init_runtime(args, tmp_path, NullDashboardEventSink(), None)
    assert owned == [] and connection["rpc"] is rpc


@pytest.mark.parametrize(
    "extra",
    [
        "--mode=offline",
        "--difficulty=easy",
        "--time-scale=0.5",
        "--output=/tmp/elsewhere",
        "--expert",
    ],
)
def test_native_passthrough_cannot_override_episode_contract(tmp_path, extra):
    args = arguments(tmp_path, "--task", "C-TR-01", f"--env-args={extra}")
    robot_spec._prepare_memory(args, robot_spec._parse_config(args))
    with pytest.raises(ValueError, match="not allowed"):
        runtime.episode_args(args, tmp_path)


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--task", "C-TR-01", "--seed", "-1"],
        ["--env-endpoint", "http://existing", "--task", "C-TR-01"],
    ],
)
def test_invalid_launch_options_fail_before_start(tmp_path, extra):
    with pytest.raises(ValueError):
        robot_spec._parse_config(arguments(tmp_path, *extra))


def test_owned_stop_requests_graceful_shutdown_before_waiting(monkeypatch):
    calls = []
    daemon = object.__new__(runtime.RBenchDaemon)
    daemon._proc = SimpleNamespace(poll=lambda: None)
    daemon.rpc = SimpleNamespace(call=lambda name, **kw: calls.append(name))
    daemon.shutdown_timeout_s = 120
    monkeypatch.setattr(runtime.ProcessDaemon, "stop", lambda self, timeout: calls.append(timeout))
    daemon.stop()
    assert calls == ["shutdown", 120]
