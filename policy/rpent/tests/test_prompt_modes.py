"""Select timing from the borrowed server before official RPent renders prompts."""

from types import SimpleNamespace

import pytest
from robots.rbench import robot_spec
from robots.rbench.prompts.system import system_prompt
from robots.rbench.prompts.user import user_prompt


def test_only_timing_section_differs_between_modes():
    paused = system_prompt({"timing_mode": "offline"})
    live = system_prompt({"timing_mode": "realtime"})
    assert paused.keys() == live.keys()
    assert [key for key in paused if paused[key] != live[key]] == ["TIMING"]
    assert user_prompt({"timing_mode": "offline"}) == user_prompt({"timing_mode": "realtime"})


@pytest.mark.parametrize("mode", ["offline", "realtime"])
def test_official_lifecycle_selects_mode_without_observing_or_starting_episode(
    monkeypatch, tmp_path, mode
):
    calls = []

    class MetadataServer:
        def call(self, method, **kwargs):
            calls.append(method)
            assert method == "env.get_env_meta"  # No observe/reset/execute during setup.
            return {"mode": mode}

    server = MetadataServer()
    monkeypatch.setattr(robot_spec, "make_rpc_client", lambda endpoint, env_id=0: server)
    monkeypatch.setattr(robot_spec, "wait_for_ready", lambda *args, **kwargs: None)
    args = SimpleNamespace(
        planner="codex", explore=False, output_dir=str(tmp_path), env_endpoint="http://test"
    )
    spec = robot_spec.get_robot_spec()
    config = spec.parse_config(args)
    spec.prepare_memory(args, config)
    rendered = spec.prompts.render("system", variables=config.prompt_vars)
    assert robot_spec.TIMING[mode] in rendered
    assert robot_spec.TIMING["realtime" if mode == "offline" else "offline"] not in rendered
    assert config.task_desc["timing_mode"] == mode
    daemons, runtime = spec.init_runtime(args, tmp_path, None, None)
    assert not daemons
    assert runtime["rpc"] is server and runtime["metadata"]["mode"] == mode
    assert calls == ["env.get_env_meta", "env.get_env_meta"]


def test_replaced_server_cannot_silently_change_prompt_timing(monkeypatch, tmp_path):
    monkeypatch.setattr(robot_spec, "_connect", lambda endpoint, env_id=0: (object(), {"mode": "realtime"}))
    args = SimpleNamespace(env_endpoint="http://test", _rbench_prompt_mode="offline")
    with pytest.raises(ValueError, match="changed after prompt"):
        robot_spec._init_runtime(args, tmp_path, None, None)


@pytest.mark.parametrize("mode", [None, "invalid"])
def test_unknown_mode_is_not_silently_assumed(monkeypatch, tmp_path, mode):
    with pytest.raises(ValueError, match="timing_mode"):
        system_prompt({"timing_mode": mode})
    monkeypatch.setattr(robot_spec, "_connect", lambda endpoint, env_id=0: (object(), {"mode": mode}))
    args = SimpleNamespace(
        planner="codex", explore=False, output_dir=str(tmp_path), env_endpoint="http://test"
    )
    with pytest.raises(ValueError, match="must report mode"):
        robot_spec._prepare_memory(args, robot_spec._parse_config(args))
