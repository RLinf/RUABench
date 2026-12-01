"""Run with the pinned official RPent installed; no GPU or model credentials needed."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from robots.rbench.env_server import RBenchEnvFacade
from robots.rbench.environment.env_client import RBenchEnvClient
from robots.rbench.robot_spec import _finalize_run, get_robot_spec
from robots.rbench.tools.toolkit import RBenchToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.memory import MemoryManager


class PublicEnvironment:
    def __init__(self):
        self.reset_count = 0
        self.step_count = 0
        self.meta = {"protocol": "rbench.interactive.v1", "robot_id": "arm"}
        self.meta["robot_base_pose"] = {"position_m": [0, 0, 0], "orientation_wxyz": [1, 0, 0, 0]}
        self.meta.update(control_hz=25, gripper_max_width_m=0.08)
        self.robot = {
            "hand_position": [0.4, 0, 0.3],
            "hand_quaternion": [0, 1, 0, 0],
            "finger_gap": 0.08,
        }
        self.active = True
        self.payload = None

    def call(self, name, *, kwargs=None, **options):
        if name == "env.get_env_meta":
            return self.meta
        if name == "env.reset":
            self.reset_count += 1
            raise AssertionError("connection must not reset an active episode")
        if name == "env.finish":
            self.active = False
        if name == "env.execute":
            self.payload = kwargs["payload"]
            action = self.payload["actions"][-1]
            self.robot["hand_position"] = action["values"][:3]
            self.robot["hand_quaternion"] = action["values"][3:]
        if name == "env.gripper":
            self.robot["finger_gap"] = kwargs["payload"]["width_m"]
        self.step_count += 1
        result = {
            "frame": np.full((10, 10, 3), self.step_count, dtype=np.uint8),
            "episode_id": "test",
            "frame_id": self.step_count,
            "captured_sim_time_s": self.step_count / 20,
            "sim_time_s": self.step_count / 20,
            "instruction": "Move the parcel",
            "robot_state": dict(self.robot),
            "status": {
                "active": self.active,
                "success": False,
                "valid": True,
                "outcome": None if self.active else "agent_finished",
            },
        }
        if name == "env.plan_path":
            payload = kwargs["payload"]
            result["plan"] = {
                "status": "Success",
                "joint_names": list("abcdefg"),
                "position": [[*payload["xyz"], *payload["quaternion"]]],
            }
        return result


@pytest.fixture
def toolkit(tmp_path):
    from rpent.utils.logging import init_output_dir

    init_output_dir(tmp_path)
    rpc = PublicEnvironment()
    env = RBenchEnvClient(rpc, rpc.meta)
    tools = RBenchToolkit(
        env=env,
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        output_dir=tmp_path,
    )
    yield tools, rpc
    tools.close()


def test_official_registration_and_public_tools(toolkit):
    tools, rpc = toolkit
    assert get_robot_spec().name == "rbench"
    names = {tool.name for tool in tools.list_tools()}
    assert {"observe", "move_to", "set_gripper", "wait", "finish"} <= names
    assert {
        "rotate_wrist",
        "rotate_pitch",
        "move_pose",
        "release",
        "view_env_state",
        "view_camera_meta",
        "back_project",
    } <= names
    assert "reset" not in names
    assert rpc.reset_count == 0
    rpc.meta["difficulty"] = {"timing_mode": "realtime", "time_scale": 0.25}
    result = tools.execute_tool("observe", {})
    assert result.images and not result.is_error
    assert result.data["instruction"] == "Move the parcel"
    assert result.data["frame_id"] == 2
    assert len(tools.state.records()) == 2
    assert "difficulty" not in result.data["control_metadata"]
    history = tools.execute_tool("view_env_state", {"step": 1})
    assert "difficulty" not in history.data["state"]["control_metadata"]
    assert tools.env.metadata["difficulty"]["time_scale"] == 0.25


def test_trace_import_runs_only_after_native_episode_ends(toolkit, monkeypatch):
    from robots.rbench import trace_compat

    tools, rpc = toolkit
    imports = []

    def import_finished(state):
        assert not rpc.active
        imports.append(state)

    monkeypatch.setattr(trace_compat, "finalize_capture", import_finished)
    tools.close()
    assert imports == [tools.state]


def test_depth_query_reads_cached_frame_without_rpc_or_implicit_observe(toolkit, tmp_path):
    tools, rpc = toolkit
    observed = tools._observation
    observed["depth_frame"] = np.full((10, 10), 2.0, dtype=np.float32)
    observed["cameras"] = {
        "external": {
            "width": 10,
            "height": 10,
            "intrinsic_matrix": [[5, 0, 5], [0, 5, 5], [0, 0, 1]],
            "pose": [0, 0, 3, 1, 0, 0, 0],
            "pose_convention": "opengl",
            "pose_frame": "world",
            "depth_type": "distance_to_image_plane",
            "depth_units": "m",
            "frame_id": observed["frame_id"],
            "sim_time_s": observed["captured_sim_time_s"],
        }
    }
    before = rpc.step_count
    tools._capture(observed, {"action": "depth_fixture"}, {}, 0)
    result = tools.execute_tool(
        "point_at_pixel",
        {
            "camera": "main",
            "u": 5,
            "v": 5,
            "frame_id": observed["frame_id"],
        },
    )
    assert not result.is_error
    assert result.data["xyz_base_m"] == [0, 0, 1]
    assert rpc.step_count == before
    saved = list((tmp_path / "main-depth.npy").glob("*.npy"))
    assert len(saved) == 1
    np.testing.assert_array_equal(np.load(saved[0]), observed["depth_frame"])


def test_camera_aliases_match_the_public_image_names():
    observation = {"cameras": {"external": {"frame_id": 9}, "wrist": {"frame_id": 9}}}
    facade = RBenchEnvFacade(SimpleNamespace(call=lambda method: observation))
    assert facade.get_camera_meta("main") == {"frame_id": 9}
    assert facade.get_camera_meta("wrist") == {"frame_id": 9}
    with pytest.raises(ValueError, match="camera"):
        facade.get_camera_meta("unknown")


def test_recorded_observations_and_depth_remain_bound_to_history(toolkit):
    import copy

    tools, rpc = toolkit
    observed = copy.deepcopy(tools._observation)
    observed["depth_frame"] = np.full((10, 10), 2.0, dtype=np.float32)
    observed["cameras"] = {
        "external": {
            "width": 10,
            "height": 10,
            "intrinsic_matrix": [[5, 0, 5], [0, 5, 5], [0, 0, 1]],
            "pose": [0, 0, 3, 1, 0, 0, 0],
            "pose_convention": "opengl",
            "pose_frame": "world",
            "depth_type": "distance_to_image_plane",
            "depth_units": "m",
            "frame_id": observed["frame_id"],
            "sim_time_s": observed["captured_sim_time_s"],
        }
    }
    old_step = tools._capture(observed, {}, {}, 0).data["step"]
    current = copy.deepcopy(observed)
    current["depth_frame"][:] = 3.0
    current["frame_id"] += 1
    current["captured_sim_time_s"] += 5.0
    current["cameras"]["external"].update(
        frame_id=current["frame_id"], sim_time_s=current["captured_sim_time_s"]
    )
    tools._capture(current, {}, {}, 0)
    calls = rpc.step_count
    result = tools.execute_tool("back_project", {"row": 5, "col": 5, "step": old_step})
    assert not result.is_error
    assert result.data["world_xyz"] == [0.0, 0.0, 1.0]
    latest = tools.execute_tool("back_project", {"row": 5, "col": 5})
    assert latest.data["world_xyz"] == [0.0, 0.0, 0.0]
    view = tools.execute_tool("view_env_state", {"step": old_step})
    assert view.images and view.data["state"]["frame_id"] == observed["frame_id"]
    meta = tools.execute_tool("view_camera_meta", {"step": old_step})
    assert meta.data["camera_meta"]["frame_id"] == observed["frame_id"]
    region = tools.execute_tool(
        "back_project",
        {
            "step": old_step,
            "row_range": [3, 8],
            "col_range": [3, 8],
            "z_min": 0.9,
            "z_max": 1.1,
        },
    )
    assert not region.is_error
    np.testing.assert_allclose(region.data["center_xyz"], [0.0, 0.0, 1.0], atol=1e-9)
    assert region.data["n_valid"] == 25
    empty = tools.execute_tool(
        "back_project",
        {
            "step": old_step,
            "row_range": [3, 8],
            "col_range": [3, 8],
            "z_min": 2.0,
        },
    )
    assert empty.is_error
    assert rpc.step_count == calls
    assert tools._observation["frame_id"] == current["frame_id"]


def test_lightweight_feedback_keeps_visual_time_and_image_unchanged(toolkit):
    tools, _ = toolkit
    before = tools.env.last_obs
    result = tools.env.control("gripper", {"width_m": 0.03, "duration_s": 0.2})
    assert result["robot_state"]["finger_gap"] == 0.03
    assert tools.env.last_obs is before


def test_finish_claim_is_separate_from_environment_success(toolkit):
    tools, _ = toolkit
    result = tools.execute_tool("finish", {"status": "success", "summary": "I think I am done"})
    assert not result.is_error
    assert result.data["status"] == "success"
    assert not result.data["environment_status"]["success"]
    assert not tools.solved()


def test_move_uses_last_observation_and_does_not_refresh_target(toolkit):
    tools, rpc = toolkit
    first = tools.execute_tool("observe", {})
    pose = {"xyz": [0.445, 0.0, 0.3]}
    result = tools.execute_tool("move_to", pose)
    assert not result.is_error
    assert rpc.payload["observed_sim_time_s"] == first.data["captured_sim_time_s"]
    assert rpc.payload["actions"][0]["values"] == [*pose["xyz"], 0.0, 1.0, 0.0, 0.0]
    assert result.data["frame_id"] > first.data["frame_id"]


def test_malformed_pose_is_not_sent(toolkit):
    tools, rpc = toolkit
    tools.execute_tool("observe", {})
    result = tools.execute_tool(
        "move_to", {"xyz": [0.0, 0.0, 0.0, 1.0], "quaternion_wxyz": [0.0, 0.0, 0.0]}
    )
    assert result.is_error
    assert rpc.payload is None


def test_facade_dispatch_keeps_reset_disabled():
    facade = RBenchEnvFacade(SimpleNamespace())
    with pytest.raises(ValueError, match="owned by RBench"):
        facade._dispatch("env.reset", (), {})


def test_native_result_wins_over_model_claim(tmp_path):
    context = RunFinalizationContext(
        output_dir=tmp_path,
        robot_name="rbench",
        task_desc={},
        environment_success=False,
        agent_error=None,
        elapsed_s=5.0,
        planner="api",
        model="test",
        reasoning_effort="none",
        max_turns=1,
        planner_timeout_s=10,
        finish_result={"status": "success"},
        stats={},
    )
    path = _finalize_run(context)
    assert json.loads(path.read_text())["environment_success"] is False
    path = _finalize_run(replace(context, environment_success=True))
    assert json.loads(path.read_text())["environment_success"] is True


def test_difficulty_scorer_reads_borrowed_result_and_prefers_native_report(tmp_path):
    from scripts.reports.score_difficulty import load_episodes

    difficulty = {"timing_mode": "realtime", "time_scale": 0.25}
    episode_id = "8a938078d9714d8f8659641901cbd241"
    context = RunFinalizationContext(
        output_dir=tmp_path,
        robot_name="rbench",
        task_desc={
            "endpoint": "http://127.0.0.1:8000",
            "task_id": "C-TR-01",
            "seed": 3,
            "difficulty": difficulty,
        },
        environment_success=False,
        agent_error=None,
        elapsed_s=5.0,
        planner="api",
        model="test",
        reasoning_effort="none",
        max_turns=1,
        planner_timeout_s=10,
        finish_result={"status": "success"},
        stats={},
        environment_metrics={
            "environment_status": {"active": False, "valid": True, "outcome": "timeout"},
            "episode_id": episode_id,
            "sim_time_s": 1.0,
        },
    )
    path = _finalize_run(context)
    (episode,) = load_episodes([tmp_path])
    assert load_episodes([path]) == [episode]
    assert (episode.task_id, episode.seed, episode.time_scale) == ("C-TR-01", 3, 0.25)
    assert episode.valid and episode.outcome == "timeout" and not episode.success

    native = tmp_path / "environment" / "result.json"
    native.parent.mkdir()
    native.write_text(
        json.dumps(
            {
                "task_id": "C-TR-01",
                "episode_id": episode_id,
                "difficulty": difficulty,
                "valid": True,
                "outcome": "timeout",
                "task_result": {"score": 40},
            }
        )
    )
    (episode,) = load_episodes([tmp_path])
    assert episode.source == str(native.resolve())
    assert episode.progress == pytest.approx(0.4)


def test_official_planner_can_observe_and_finish_without_model_credentials(toolkit):
    from pydantic_ai.models.test import TestModel
    from rpent.planner.api_loop import ApiAgentLoop

    tools, _ = toolkit
    planner = ApiAgentLoop(
        model=TestModel(
            call_tools=["observe"], custom_output_args={"status": "success", "summary": "test"}
        ),
        dashboard_events=NullDashboardEventSink(),
        timeout_s=10,
    )
    result = planner.solve(
        system_prompt="Use the robot tools.",
        user_message="Observe then finish.",
        toolkit=tools,
        max_turns=3,
    )
    assert result.error is None
    assert result.finish_result["_finish"]
    assert result.finish_result["status"] == "success"
    assert not result.finish_result["environment_status"]["success"]
    assert len(tools.state.records()) >= 3


def test_native_failure_is_not_reported_as_completed_motion(toolkit):
    tools, rpc = toolkit
    rpc.active = False
    result = tools.execute_tool("set_gripper", {"gripper": 0.0, "steps": 5})
    assert result.is_error
    assert "interrupted" in str(result.data["error"])


def test_final_metrics_preserve_native_verdict_without_a_model_finish(toolkit):
    tools, _ = toolkit
    metrics = tools.evaluation_metrics(success=True)
    assert metrics["environment_status"]["valid"] is True
    assert metrics["environment_status"]["success"] is False
    assert metrics["environment_status"]["outcome"] == "agent_finished"
    assert metrics["episode_id"] == "test"


def test_native_action_error_reaches_the_client(toolkit):
    tools, _ = toolkit
    tools.env.last_obs = {
        "status": {
            "valid": False,
            "active": False,
            "success": False,
            "outcome": "agent_invalid_action",
            "action_error": "IK target has no accepted solution",
        }
    }
    with pytest.raises(RuntimeError, match="IK target has no accepted solution"):
        tools.env._execution_result()


def test_recoverable_failure_reaches_planner_tool_and_allows_retry(toolkit):
    tools, rpc = toolkit
    original = rpc.call
    reject_once = True

    def call(name, **kwargs):
        nonlocal reject_once
        if name == "env.execute" and reject_once:
            reject_once = False
            result = original("env.motion_state")
            result["action_result"] = {
                "success": False,
                "recoverable": True,
                "code": "ik_no_solution",
                "error": "IK target has no accepted solution",
            }
            return result
        return original(name, **kwargs)

    rpc.call = call
    result = tools.execute_tool("move_to", {"xyz": [0.45, 0, 0.3]})
    assert result.is_error
    assert result.data["recoverable"]
    assert result.data["code"] == "ik_no_solution"
    assert result.data["converged"] is False
    assert result.data["robot_state"]["hand_position"] == [0.4, 0, 0.3]
    assert rpc.active
    observed = tools.execute_tool("observe", {})
    assert not observed.is_error
    assert observed.data["environment_status"]["active"]
    retry = tools.execute_tool("move_to", {"xyz": [0.41, 0, 0.32], "tol": 0.001})
    assert not retry.is_error
    assert retry.data["converged"]
    assert rpc.active


def test_full_task_budget_defaults_and_explicit_overrides():
    import argparse

    from robots.rbench.robot_spec import _add_cli_args

    parser = argparse.ArgumentParser()
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--planner-timeout-s", type=int, default=None)
    _add_cli_args(parser, use_dashboard=False)
    base = ["--env-endpoint", "http://127.0.0.1:8785"]
    args = parser.parse_args(base)
    assert args.max_turns == 100 and args.planner_timeout_s == 4800
    args = parser.parse_args(base + ["--max-turns", "50", "--planner-timeout-s", "600"])
    assert args.max_turns == 50 and args.planner_timeout_s == 600


@pytest.mark.parametrize("mode", ["offline", "realtime"])
@pytest.mark.parametrize("waited_s", [4.5, None])
def test_wait_calls_environment_in_simulation_time_for_both_modes(toolkit, mode, waited_s):
    tools, rpc = toolkit
    rpc.meta["mode"] = mode
    calls = []
    original = rpc.call

    def call(name, **kwargs):
        calls.append((name, kwargs))
        result = original(name, **kwargs)
        if name == "env.wait" and waited_s is not None:
            result.update(sim_time_s=8.0, waited_s=waited_s)
        return result

    rpc.call = call
    result = tools.execute_tool("wait", {"seconds": 5})
    assert not result.is_error and result.data["wait_clock"] == "simulation"
    assert result.data["waited_s"] == waited_s
    payload = next(kwargs["kwargs"]["payload"] for name, kwargs in calls if name == "env.wait")
    assert payload == {"seconds": 5, "episode_id": "test"}


@pytest.mark.parametrize("borrowed", [True, False])
def test_unified_metrics_keep_one_native_episode_after_planner_drain(tmp_path, borrowed):
    from uuid import uuid4

    from robots.rbench.evaluation import write_controller_metrics

    run_id = uuid4().hex
    native = {
        "run_id": run_id,
        "status": "success",
        "native_verdict": True,
        "budget": {"max_env_steps": 100},
        "task_score": {"total": 100, "points": {"align": 30}},
        "timing": {"success_s": 1.0, "stop_s": 1.1, "run_s": 1.5, "observed_s": 1.5, "tail_s": 0.4},
    }
    evidence = {"native_evaluation": native, "episode_id": run_id, "drain_observed_s": 4.1}
    context = RunFinalizationContext(
        output_dir=tmp_path,
        robot_name="rbench",
        task_desc={"endpoint": "rpc" if borrowed else None},
        environment_success=False,
        agent_error=None,
        elapsed_s=42,
        planner="claude_code",
        model="test",
        reasoning_effort="none",
        max_turns=3,
        planner_timeout_s=60,
        finish_result={"status": "failure"},
        stats={
            "total_input_tokens": 8,
            "total_output_tokens": 6,
            "total_cache_read_input_tokens": 4,
            "total_cache_creation_input_tokens": 1,
        },
        environment_metrics=evidence,
    )
    if not borrowed:
        archive = tmp_path / "environment" / "env_0" / "episodes" / run_id / "episode_metrics.json"
        archive.parent.mkdir(parents=True)
        archive.write_text(json.dumps(native))
    path = write_controller_metrics(context)
    record = json.loads(path.read_text())
    assert list(tmp_path.rglob("episode_metrics.json")) == [path]
    assert record["native_verdict"] is True and record["task_score"] == native["task_score"]
    assert record["timing"]["success_s"] == 1 and record["timing"]["run_s"] == 4.1
    assert record["timing"]["tail_s"] == pytest.approx(3)
    (entry,) = record["token_ledger"]["entries"]
    assert (entry["input_tokens"], entry["output_tokens"], entry["coverage"]) == (13, 6, "partial")
    # The same session with an OpenAI-style inclusive cache count does not add it again.
    from robots.rbench.evaluation import planner_usage

    codex = replace(
        context,
        planner="codex",
        stats={"total_input_tokens": 8, "total_cached_input_tokens": 4, "total_output_tokens": 2},
    )
    assert planner_usage(codex)["entries"][0]["input_tokens"] == 8
    failed = replace(
        context,
        agent_error="planner timed out",
        stats={"total_input_tokens": 0, "total_output_tokens": 0},
    )
    second = json.loads(write_controller_metrics(failed).read_text())
    assert second["native_executor_timing"] == native["timing"]
    assert second["timing"]["run_s"] is None
    assert second["token_ledger"]["coverage"] == "unknown"


def test_terminal_clock_follows_the_selected_environment(monkeypatch):
    from robots.rbench import env_server

    observation = {"evaluation": {"status": "success"}}
    selected = SimpleNamespace(episode_start_s=10, call=lambda *args: observation)
    facade = RBenchEnvFacade(SimpleNamespace(select=lambda env_id: {1: selected}[env_id]))
    monkeypatch.setattr(env_server.time, "monotonic", lambda: 13)
    assert facade.observe(env_id=1)["evaluation_observed_s"] == 3
    assert facade.finish(env_id=1)["evaluation_observed_s"] == 3
    assert "evaluation_observed_s" not in observation


def test_facade_routes_observation_and_finish_by_environment():
    class Environment:
        def __init__(self, index):
            self.index = index
            self.calls = []

        def get_metadata(self):
            return {
                "env_id": self.index,
                "action_spec": {
                    "joint_names": ["j1"],
                    "joint_limits_rad": [(-1, 1)],
                    "gripper_width_m": [0, 0.08],
                },
            }

        def call(self, method, payload=None):
            self.calls.append((method, payload))
            return {"env_id": self.index}

    environments = [Environment(0), Environment(1)]
    group = SimpleNamespace(select=lambda index: environments[index])
    facade = RBenchEnvFacade(group)
    assert facade.observe(env_id=1) == {"env_id": 1}
    assert facade.get_action_spec(env_id=1)["joint_abs"]["low"] == [-1, 0.0]
    facade.finish(env_id=1, episode_id="second")
    facade.close_environment(env_id=1, episode_id="second")
    assert not environments[0].calls
    assert environments[1].calls == [
        ("observe", None),
        ("finish", {"wait_for_terminal": True, "episode_id": "second"}),
        ("close", {"episode_id": "second"}),
    ]


def test_client_forwards_selected_environment_for_every_call():
    calls = []
    instance = object.__new__(RBenchEnvClient)
    instance.metadata = {"env_id": 3}
    instance._client = SimpleNamespace(call=lambda method, **kwargs: calls.append((method, kwargs)))
    instance._call("env.observe", timeout_s=130)
    instance._call("env.execute", kwargs={"payload": {"episode_id": "third"}}, timeout_s=130)
    assert all(kwargs["kwargs"]["env_id"] == 3 for _, kwargs in calls)
    assert calls[1][1]["kwargs"]["payload"]["episode_id"] == "third"


def test_peer_rpc_mutations_are_not_blocked_by_global_writer_lock():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    entered = [threading.Event(), threading.Event()]
    release = threading.Event()

    class Environment:
        def __init__(self, index):
            self.index = index

        def call(self, method, payload=None):
            entered[self.index].set()
            assert release.wait(2)
            return self.index

    endpoints = [Environment(0), Environment(1)]
    facade = RBenchEnvFacade(SimpleNamespace(select=lambda index: endpoints[index]))
    with ThreadPoolExecutor() as pool:
        first = pool.submit(facade._dispatch, "env.execute", (), {"payload": {}, "env_id": 0})
        second = pool.submit(facade._dispatch, "env.execute", (), {"payload": {}, "env_id": 1})
        try:
            assert all(event.wait(1) for event in entered)
        finally:
            release.set()
        assert first.result() == 0
        assert second.result() == 1


def test_client_initialization_and_inherited_methods_are_bound_to_selected_slot():
    calls = []
    metadata = {"env_id": 1}

    def call(method, *, kwargs=None, **options):
        calls.append((method, kwargs))
        return (
            metadata if method == "env.get_env_meta" else {"joint_abs": {"low": [-1], "high": [1]}}
        )

    client = RBenchEnvClient(SimpleNamespace(call=call), metadata)
    assert client.action_specs == {"joint_abs": {"low": [-1], "high": [1]}}
    assert calls == [("env.get_env_meta", {"env_id": 1}), ("env.get_action_spec", {"env_id": 1})]


def test_rpc_step_chunk_share_execute_and_return_standard_step_tuple():
    calls = []
    metadata = {
        "env_id": 1,
        "episode_id": "one",
        "robot_id": "robot",
        "control_hz": 20,
        "joint_names": ["j1"],
        "action_spec": {
            "joint_names": ["j1"],
            "joint_limits_rad": [(-1, 1)],
            "gripper_width_m": [0, 0.08],
        },
    }

    class Environment:
        def get_metadata(self):
            return metadata

        def call(self, method, payload):
            calls.append((method, payload))
            return {
                "env_id": 1,
                "episode_id": "one",
                "status": {"active": True, "success": False, "valid": True, "outcome": None},
            }

    facade = RBenchEnvFacade(SimpleNamespace(select=lambda index: Environment()))
    result = facade._dispatch("env.step", ([0.2, 0.04],), {"env_id": 1})
    assert len(result) == 5 and result[1:4] == (0.0, False, False)
    assert calls[0][0] == "execute"
    assert calls[0][1]["actions"][0]["duration_s"] == 0.05
    assert calls[0][1]["episode_id"] == "one"
    result = facade.chunk_step([[0.1, 0.04], [0.2, 0.04]], env_id=1, return_all_frames=True)
    assert len(result[0]) == 2
    before = len(calls)
    with pytest.raises(ValueError):
        facade.chunk_step([[0.1, 0.04], [5.0, 0.04]], env_id=1)
    assert len(calls) == before
