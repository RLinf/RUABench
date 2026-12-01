"""Collection profiles preserve Panda and opt into planning explicitly."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench.env.robot import RobotManager
from rbench.runner import CONFIG_DIR, _apply_robot_profile, prepare_paths, resolve_episode

SHARPA = CONFIG_DIR / "robots" / "fr3_sharpa.yaml"


def settings(overlay=None):
    path = CONFIG_DIR / "robot.yaml"
    robot = prepare_paths(OmegaConf.load(path), "robot", path)
    if overlay:
        robot = OmegaConf.merge(robot, prepare_paths(OmegaConf.load(overlay), "robot", overlay))
    return OmegaConf.create(
        {
            "robot": robot,
            "camera": OmegaConf.load(CONFIG_DIR / "camera.yaml"),
            "policy": {"kind": "expert"},
        }
    )


def test_default_panda_preserves_legacy_asset_and_control():
    config = settings()
    profile = _apply_robot_profile(config, {}, [])
    robot = RobotManager(config.robot)
    legacy = RobotManager(OmegaConf.create({"panda_usd": config.robot.panda_usd}))
    assert robot.asset_path == legacy.asset_path
    assert robot.supports_gripper_width and profile.supports_task_expert
    assert config.policy.kind == "expert"
    assert config.camera.wrist.parent_frame == "panda_hand"


def test_default_collection_profile_has_no_planner_and_no_expert():
    resolved = resolve_episode("C-TR-01", robot_config=SHARPA)
    config = resolved.environment
    profile = RobotManager(config.robot).profile
    assert not profile.supports_gripper_width and not profile.supports_task_expert
    assert profile.planner_model is None
    assert config.robot.planner_model is None and config.robot.motion.device is None
    assert resolved.policy.kind == "none"
    assert config.camera.wrist.parent_frame == "fr3_link7"


@pytest.mark.parametrize(
    "options, planner_device",
    [
        ({"robot_config": SHARPA}, None),
        ({"robot_config": SHARPA, "enable_planner": True}, "cuda:1"),
        ({}, "cuda:1"),
    ],
)
def test_render_gpu_selection_respects_planner_capability(monkeypatch, options, planner_device):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,7")
    config = resolve_episode(
        "C-TR-01",
        gpu_id=7,
        expert=False,
        hdf5=False,
        **options,
    )
    assert config.environment.rendering.gpu_id == 1
    assert config.environment.robot.motion.device == planner_device


def test_explicit_expert_request_is_rejected_for_collection_robot():
    with pytest.raises(ValueError, match="no task expert"):
        _apply_robot_profile(settings(SHARPA), {"expert": True}, [])


def test_explicit_camera_selection_wins_over_robot_mount():
    config = settings(SHARPA)
    config.camera.wrist.parent_frame = "external_custom_mount"
    _apply_robot_profile(config, {"camera_config": "custom.yaml"}, [])
    assert config.camera.wrist.parent_frame == "external_custom_mount"


def test_robot_camera_is_configuration_driven_not_a_sharpa_branch(tmp_path):
    mount = tmp_path / "mount.yaml"
    mount.write_text("wrist:\n  parent_frame: robot_specific_mount\n")
    config = settings()
    config.robot.camera_config = str(mount)
    _apply_robot_profile(config, {}, [])
    assert config.camera.wrist.parent_frame == "robot_specific_mount"


def test_planner_option_selects_model_from_same_robot_configuration():
    resolved = resolve_episode("C-TR-01", robot_config=SHARPA, enable_planner=True)
    config = resolved.environment
    assert Path(config.robot.planner_model).is_file()
    assert config.robot.motion.device == "cuda:0"
    assert resolved.policy.kind == "none"


@pytest.mark.parametrize("mode", ["joint_abs", "joint_delta", "hand_abs", "hand_delta"])
@pytest.mark.parametrize("manual", [True, False])
def test_collection_controllers_never_construct_an_ik_worker(monkeypatch, mode, manual):
    import rbench.motion.curobo as curobo
    from rbench.runtime.environment import RBenchEnvironment

    def forbidden(*args, **kwargs):
        pytest.fail("direct collection control must not construct a planner")

    monkeypatch.setattr(curobo, "ProcessIK", forbidden)
    run = RBenchEnvironment.__new__(RBenchEnvironment)
    run.config = OmegaConf.create(
        {
            "environment": {"robot": {"motion": {"device": None}}},
            "run": {"control_hz": 25},
            "policy": {"kind": "none"},
        }
    )
    slot = SimpleNamespace(ik=None, world=SimpleNamespace(robot=object()), motion=object())
    run.slots = [slot]
    run._manual, run.action_mode = manual, mode
    run.factory = run.command_bridge = run.resource_meter = None
    run.build_action_controllers()
    assert slot.ik is None and slot.actions.ik is None


def test_explicit_path_planning_without_configuration_fails_before_sdk_import():
    from rbench.runtime.interactive_planning import InteractivePathPlanner

    run = SimpleNamespace(
        config=SimpleNamespace(
            environment=SimpleNamespace(robot=SimpleNamespace(motion=SimpleNamespace(device=None)))
        ),
        slots=[SimpleNamespace(world=SimpleNamespace(robot=object()))],
    )
    with pytest.raises(ValueError, match="planning is disabled"):
        InteractivePathPlanner(run)
