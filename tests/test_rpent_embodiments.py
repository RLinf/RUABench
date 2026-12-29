"""CPU checks for RPent commands and the optional pinned bimanual adapter."""

import json
import shlex
import sys
from types import ModuleType, SimpleNamespace

import pytest
from scipy.spatial.transform import Rotation

from policy.agent.rpent import build_rpent_command
from ruabench.runner.recording.layout_protocol import FR3_CONFIG


@pytest.fixture(scope="module")
def rpent_adapter():
    pytest.importorskip("rpent")
    from policy.agent.rpent import robots

    # RPent imports top-level robots.*; its checkout may link to a different RUABench.
    def robot_modules():
        return [name for name in sys.modules if name == "robots" or name.startswith("robots.")]

    saved = {name: sys.modules.pop(name) for name in robot_modules()}
    package = ModuleType("robots")
    package.__path__ = robots.__path__
    sys.modules["robots"] = package
    try:
        yield
    finally:
        for name in robot_modules():
            del sys.modules[name]
        sys.modules.update(saved)


def fr3_command(tmp_path, task, env_args):
    return build_rpent_command(
        episode=["--task", task, "--seed", "0"],
        output=tmp_path,
        mode="offline",
        robot_name="ruabench_fr3_sharpa",
        extra=["--env-args=" + env_args],
    )


def test_fr3_command_respects_explicit_config_and_native_dex(tmp_path):
    custom = "--depth --robot-config='/custom path/robot.yaml'"
    assert fr3_command(tmp_path, "C-TR-01", custom)[-1] == "--env-args=" + custom
    assert fr3_command(tmp_path, "W-U15-DEX", "--depth")[-1] == "--env-args=--depth"


@pytest.mark.parametrize("task", ["C-TR-01", "W-U15"])
def test_fr3_command_keeps_other_flags(tmp_path, task):
    command = fr3_command(tmp_path, task, "--depth")
    assert shlex.split(command[-1].removeprefix("--env-args=")) == [
        "--depth",
        "--robot-config",
        str(FR3_CONFIG),
    ]


@pytest.mark.parametrize("source", ["--task", "--layout"])
def test_rpent_server_enables_planner_only_for_non_layout_args(rpent_adapter, monkeypatch, source):
    from robots._ruabench_common import env_server

    class Parsed(Exception):
        pass

    def capture(values, *, parallel):
        if source == "--task":
            assert values.get("enable_planner") is True
        else:
            assert "enable_planner" not in values
        raise Parsed

    monkeypatch.setattr("ruabench.runner.resolve_episode", capture)
    with pytest.raises(Parsed):
        env_server.main(["--", source, "W-U02-DEX" if source == "--task" else "layout.json"])


def test_arx5_gripper_top_down_example_matches_link6_axes():
    from policy.agent.rpent.robots.ruabench_dual_arx5_gripper import TOOL_OVERRIDES
    from policy.agent.rpent.robots.ruabench_dual_arx5_gripper.prompts.code_policy import (
        code_system_prompt,
    )
    from policy.agent.rpent.robots.ruabench_dual_arx5_gripper.prompts.system import system_prompt

    example = "[0.70710678,0,0.70710678,0]"
    variables = {"timing_mode": "offline"}
    for text in (
        TOOL_OVERRIDES["move_pose"]["description"],
        system_prompt(variables)["MOTION TOOLS"],
        code_system_prompt(variables)["Motion and bimanual control"],
    ):
        assert example in text
    rotation = Rotation.from_quat(json.loads(example), scalar_first=True)
    assert rotation.apply([1, 0, 0]) == pytest.approx([0, 0, -1])
    assert rotation.apply([0, 1, 0]) == pytest.approx([0, 1, 0])


@pytest.mark.parametrize("profile", ["arx5", "arx5_sharpa_right"])
@pytest.mark.parametrize("angle, axis", [("yaw", "z"), ("pitch", "x")])
def test_arx5_absolute_rotation_from_top_down(rpent_adapter, profile, angle, axis):
    from robots._ruabench_common.tools.primitives_bimanual import BimanualPrimitives
    from rpent.tools import ToolResult

    env = SimpleNamespace(metadata={"arms": {"right": {"robot_profile": profile}}})
    tools = BimanualPrimitives(env, lambda: None)
    top_down = Rotation.from_euler("y", 90, degrees=True)
    state = {"hand_position": [0, 0, 0], "hand_quaternion": top_down.as_quat(scalar_first=True)}
    tools._state = lambda: {"robots": {"right": {"state": state}}}
    tools._move = lambda name, xyz, quat, *args: ToolResult(data={"quat": quat})
    rotate = tools.rotate_wrist if angle == "yaw" else tools.rotate_pitch
    for target in (0.3, 0.3, -0.2):
        result = rotate(arm_id="right", **{"target_" + angle: target})
        state["hand_quaternion"] = result.data["quat"]
        actual = Rotation.from_quat(state["hand_quaternion"], scalar_first=True)
        expected = Rotation.from_euler(axis, target) * top_down
        assert (actual * expected.inv()).magnitude() < 1e-9


@pytest.mark.parametrize("enabled", [False, True])
def test_gripper_contact_schema(rpent_adapter, monkeypatch, tmp_path, enabled):
    from robots import ruabench_dual_arx5_gripper
    from robots._ruabench_common.environment import env_client
    from robots._ruabench_common.tools.toolkit_base import BaseRUABenchToolkit

    env = SimpleNamespace(metadata={"tactile_feedback": enabled}, observe=lambda: {})
    monkeypatch.setattr(env_client, "RUABenchEnvClient", lambda *_: env)
    monkeypatch.setattr(BaseRUABenchToolkit, "_capture", lambda *a, **kw: None)
    kit = ruabench_dual_arx5_gripper.get_toolkit(
        runtime_kwargs={"metadata": env.metadata, "rpc": None},
        dashboard_events=None,
        config=SimpleNamespace(prompt_vars={}, output_dir=tmp_path),
    )
    for name in ("move_pose", "move_delta"):
        assert ("stop_on_contact_n" in kit._tools[name].input_schema["properties"]) == enabled


@pytest.mark.parametrize("right_force, expected", [(0.0496, []), (0.0500, ["index"])])
def test_move_dual_keeps_separate_waypoint_and_settle_peaks(rpent_adapter, right_force, expected):
    from robots._ruabench_common.tools.primitives_bimanual import BimanualPrimitives

    arms = {name: {"robot_id": name} for name in ("left", "right")}

    def feedback(x, left, right):
        robots = {}
        for arm, force in (("left", left), ("right", right)):
            # The sensor checks contact before rounding the published forces.
            active = ["index"] if force >= 0.05 else []
            force = round(force, 3)
            tactile = {
                "peak_active_fingers": active,
                "total_force_n": force,
                "peak_total_force_n": force,
                "peak_by_link_n": {"pad": force} if active else {},
                "by_finger": {"index": {"peak_force_n": force}},
            }
            robots[arm] = {
                "state": {
                    "hand_position": [x, 0, 0],
                    "hand_quaternion": [1, 0, 0, 0],
                    "tactile": tactile,
                }
            }
        return {"robots": robots, "status": {"active": True, "success": False}, "sim_time_s": 0}

    # Two path samples, then two settling steps. Both hands finish out of contact.
    replies = iter(
        [feedback(0, 7, 0), feedback(0, 0, 0), feedback(0.05, 0, right_force), feedback(0.1, 0, 0)]
    )
    env = SimpleNamespace(
        metadata={"arms": arms, "control_hz": 20, "tactile_feedback": True},
        plan_path=lambda *a, **kw: {
            "status": "Success",
            "position": [[0], [1]],
            "joint_names": ["j"],
        },
        control=lambda *_: next(replies),
    )
    tools = BimanualPrimitives(env, lambda: None)
    tools._state = lambda: feedback(0, 12, 12)
    result = tools.move_dual(left_xyz=[0.1, 0, 0], right_xyz=[0.1, 0, 0], substeps=5).data
    for arm, peak, fingers in (("left", 7, ["index"]), ("right", 0.05, expected)):
        tactile = result["arms"][arm]["tactile"]
        assert tactile["total_force_n"] == 0
        assert tactile["peak_total_force_n"] == peak
        assert tactile["peak_by_link_n"] == ({"pad": peak} if fingers else {})
        assert tactile["by_finger"]["index"]["peak_force_n"] == peak
        assert tactile["peak_active_fingers"] == fingers


def test_tactile_fallback_only_uses_samples_missing_contact_flags(rpent_adapter):
    from robots._ruabench_common.tools.primitives_bimanual import _merge_tactile_peaks

    first = {"by_finger": {"thumb": {"peak_force_n": 0.05}, "index": {"peak_force_n": 1.0}}}
    second = {"by_finger": {"thumb": {"peak_force_n": 0.0}, "index": {"peak_force_n": 0.0}}}
    rounded = {"by_finger": {"thumb": {"peak_force_n": 0.05}}, "peak_active_fingers": []}
    explicit = _merge_tactile_peaks(None, rounded)
    assert _merge_tactile_peaks(explicit, second)["peak_active_fingers"] == []

    legacy = _merge_tactile_peaks(None, {**first, "contact_threshold_n": 0.1})
    assert legacy["peak_active_fingers"] == ["index"]
    merged = _merge_tactile_peaks(legacy, {**first, "peak_active_fingers": ["thumb", "index"]})
    assert merged["peak_active_fingers"] == ["thumb", "index"]
