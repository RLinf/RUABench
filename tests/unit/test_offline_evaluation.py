from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench import runner
from rbench.evaluation import launcher as evaluation
from rbench.recording.config import EpisodeConfig


@pytest.mark.parametrize(
    ("policy", "factory"),
    [
        ("pi05", "policy.pi05.adapter:build_policy"),
        ("openvla-oft", "policy.openvla_oft.client:create"),
        ("gr00t", "policy.gr00t.client:create"),
    ],
)
def test_eval_dispatches_vla_presets_to_native_offline_runner(
    tmp_path, monkeypatch, policy, factory
):
    commands = []
    monkeypatch.setattr(
        evaluation.subprocess,
        "run",
        lambda cmd, *, check: commands.append(cmd) or SimpleNamespace(returncode=0),
    )
    assert (
        evaluation.main(
            ["vla", policy, "--task", "C-TR-01", "--output", str(tmp_path), "--save-replay"]
        )
        == 0
    )
    command = commands[0]
    assert command[1:5] == ["-m", "rbench.runner", "--policy-factory", factory]
    assert command[command.index("--mode") + 1] == "offline"
    assert "--camera" in command and "--save-replay" in command
    assert "--scene" not in command


@pytest.mark.parametrize(("controller", "policy"), [("vla", "pi05"), ("agent", "rpent")])
@pytest.mark.parametrize("scene", [None, "warehouse"])
def test_eval_only_forwards_an_explicit_scene(tmp_path, monkeypatch, controller, policy, scene):
    commands = []
    monkeypatch.setattr(
        evaluation.subprocess,
        "run",
        lambda cmd, *, check: commands.append(cmd) or SimpleNamespace(returncode=0),
    )
    args = [controller, policy, "--task", "L-EXTRACT-01", "--output", str(tmp_path)]
    if scene is not None:
        args.extend(("--scene", scene))
    assert evaluation.main(args) == 0
    command = commands[0]
    if scene is None:
        assert "--scene" not in command
    else:
        assert command[command.index("--scene") + 1] == scene


def test_eval_dispatches_rpent_layout_with_owned_offline_recording(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(
        evaluation.subprocess,
        "run",
        lambda cmd, *, check: commands.append(cmd) or SimpleNamespace(returncode=3),
    )
    layout = tmp_path / "eval_layout.json"
    assert (
        evaluation.main(
            [
                "agent",
                "rpent",
                "--layout",
                str(layout),
                "--output",
                str(tmp_path / "agent"),
                "--save-replay",
                "--planner",
                "api",
                "--model",
                "provider:model",
            ]
        )
        == 3
    )
    assert commands == [
        [
            "rpent",
            "--robot",
            "rbench",
            "--timing-mode",
            "offline",
            "--output-dir",
            str(tmp_path / "agent"),
            "--layout",
            str(layout),
            "--save-replay",
            "--planner",
            "api",
            "--model",
            "provider:model",
        ]
    ]


@pytest.mark.parametrize(
    ("kind", "interactive", "controller"),
    [
        ("expert", False, "expert"),
        ("vla", False, "vla"),
        ("none", True, "agent"),
        ("none", False, None),
    ],
)
def test_save_replay_resolves_only_live_offline_controllers(
    monkeypatch, kind, interactive, controller
):
    cfg = EpisodeConfig(
        run=OmegaConf.create({"num_envs": 1, "mode": "offline", "record_hdf5": False}),
        environment=OmegaConf.create(
            {"robot": {"profile": "panda"}, "camera": {"enabled": True, "wrist": {"enabled": True}}}
        ),
        task=OmegaConf.create(),
        policy=OmegaConf.create({"kind": kind}),
        task_groups={},
    )
    monkeypatch.setattr(runner, "_resolve_episode", lambda *args, **kwargs: cfg)
    options = {"task": "C-TR-01", "save_replay": True}
    if controller is None:
        with pytest.raises(ValueError, match="interactive agent"):
            runner.resolve_episode(options, interactive=interactive)
    else:
        resolved = runner.resolve_episode(options, interactive=interactive)
        assert resolved.run.record_hdf5 and resolved.replay_controller == controller
