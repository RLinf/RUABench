"""pi05 integration contracts, independent of model weights and Isaac."""

import json
import sys
import threading
import time
from dataclasses import replace
from importlib.resources import files
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from policy.pi05.adapter import (
    PANDA_JOINTS,
    Pi05Contract,
    Pi05Policy,
    actions_from_prediction,
    build_policy,
    observation_from_request,
)
from policy.pi05.server import MockBackend, RLinfBackend, load_model_config
from policy.pi05.transport import make_server
from rbench.motion.actions import RobotAction, resolve_action
from rbench.runtime.parallel import AgentProcess


@pytest.fixture
def contract():
    return Pi05Contract("joint_abs", 25, ("joint_positions_rad", "gripper_width_m"), "width_m")


@pytest.fixture
def policy_request():
    return {
        "frame": np.full((8, 9, 4), [17, 42, 200, 255], dtype=np.uint8),
        "wrist_frame": np.zeros((8, 9, 4), dtype=np.uint8),
        "positions": [0.1] * 7,
        "joint_names": PANDA_JOINTS,
        "robot_id": "panda",
        "control_hz": 25,
        "instruction": "Move the cup",
        "task_description": "Place the cup on the tray",
        "env_id": 2,
        "episode_id": "first",
        "request_id": 4,
        "sim_time_s": 1.2,
        "captured_sim_time_s": 1.1,
        "robot_state": {
            "finger_gap": 0.02,
            "gripper_max_width_m": 0.08,
        },
        "hidden_objects": {"cup": [9, 9, 9]},
    }


def test_public_observation_preserves_rgb_timestamps_and_training_state_order(
    policy_request, contract
):
    selected = replace(contract, state_fields=("gripper_closed_fraction", "joint_positions_rad"))
    observation = observation_from_request(policy_request, selected)
    assert observation["state"] == [0.75, *([0.1] * 7)]
    assert observation["main_rgb"].shape == (8, 9, 3)
    np.testing.assert_array_equal(observation["main_rgb"][0, 0], [17, 42, 200])
    assert observation["state_sim_time_s"] == 1.2
    assert observation["image_sim_time_s"] == 1.1
    assert "hidden_objects" not in observation and "robot_state" not in observation


def test_cartesian_contract_is_rejected_at_configuration(contract):
    for kind in ("ee_abs", "ee_delta"):
        with pytest.raises(ValueError, match="action_kind"):
            replace(contract, action_kind=kind)
    with pytest.raises(ValueError, match="state_fields"):
        replace(contract, state_fields=("tcp_pose_base_wxyz",))


@pytest.mark.parametrize(
    "change, message",
    [
        ({"control_hz": 20}, "control_hz"),
        ({"joint_names": tuple(reversed(PANDA_JOINTS))}, "ordering"),
        ({"wrist_frame": None}, "uint8"),
        ({"frame": np.zeros((3, 4, 3))}, "uint8"),
    ],
)
def test_reject_mismatched_input_contract(policy_request, contract, change, message):
    policy_request.update(change)
    with pytest.raises(ValueError, match=message):
        observation_from_request(policy_request, contract)


def test_wrist_is_optional_only_when_explicit(policy_request, contract):
    del policy_request["wrist_frame"]
    with pytest.raises(ValueError, match="camera"):
        observation_from_request(policy_request, contract)
    observation = observation_from_request(policy_request, replace(contract, require_wrist=False))
    assert observation["wrist_rgb"] is None


@pytest.mark.parametrize(
    "encoding, value, width",
    [
        ("width_m", 0.03, 0.03),
        ("open_fraction", 0.25, 0.02),
        ("closed_fraction", 0.25, 0.06),
        ("signed_closed", 1, 0),
        ("signed_closed", -1, 0.08),
    ],
)
def test_gripper_encoding_and_fixed_period(policy_request, contract, encoding, value, width):
    payload = actions_from_prediction(
        [[0.1] * 7 + [value]], policy_request, replace(contract, gripper_encoding=encoding)
    )
    assert payload["actions"][0]["gripper_width_m"] == pytest.approx(width)
    assert payload["actions"][0]["duration_s"] == 0.04


def test_per_step_joint_deltas_are_accumulated_for_chunk_start_executor(policy_request, contract):
    contract = replace(
        contract, action_kind="joint_delta", delta_reference="previous", arm_scale=(0.5,) * 7
    )
    result = actions_from_prediction(
        [[0.1] * 7 + [0.02], [0.2] * 7 + [0.03]], policy_request, contract
    )
    assert result["delta_reference"] == "chunk_start"
    np.testing.assert_allclose(result["actions"][1]["values"], [0.15] * 7)
    robot = SimpleNamespace(
        robot_id="panda",
        joint_names=PANDA_JOINTS,
        joint_limits=((-3, 3),) * 7,
        gripper_max_width_m=0.08,
        arm_positions=lambda: [0.1] * 7,
    )
    goal = resolve_action(RobotAction(**result["actions"][1]), robot, {})
    np.testing.assert_allclose(goal.positions_rad, [0.25] * 7)


@pytest.mark.parametrize(
    "rows",
    [
        [[0] * 7],
        [[0] * 7 + [np.nan]],
        [[0] * 7 + [0.09]],
        [[0] * 8] * 257,
        [],
    ],
)
def test_bad_actions_are_rejected_before_native_submission(policy_request, contract, rows):
    with pytest.raises(ValueError):
        actions_from_prediction(rows, policy_request, contract)


def test_execute_steps_is_explicit_and_cannot_exceed_response(policy_request, contract):
    contract = replace(contract, execute_steps=2)
    assert len(actions_from_prediction([[0] * 8] * 3, policy_request, contract)["actions"]) == 2
    with pytest.raises(ValueError, match="shorter"):
        actions_from_prediction([[0] * 8], policy_request, contract)


def test_explicit_gripper_saturation_maps_model_overshoot_to_physical_limits(
    policy_request, contract
):
    contract = replace(contract, clip_gripper_width=True)
    result = actions_from_prediction(
        [[0.1] * 7 + [0.08023], [0.1] * 7 + [-0.0001]], policy_request, contract
    )
    assert [action["gripper_width_m"] for action in result["actions"]] == [0.08, 0.0]


def test_vla_factory_disables_task_expert_only_completion_mode():
    from rbench.cli import cli_overrides

    overrides = cli_overrides(
        {"policy_factory": "policy.pi05.adapter:build_policy"}, physics_hz=200
    )
    assert overrides["runtime"]["finish_expert_after_success"] is False


def test_real_http_factory_to_native_action_roundtrip(
    policy_request, contract, monkeypatch, tmp_path
):
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(contract.metadata()["contract"]))
    with make_server("127.0.0.1", 0, MockBackend(contract), contract.metadata()) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setenv("RBENCH_PI05_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
            monkeypatch.setenv("RBENCH_PI05_CONTRACT", str(path))
            policy = build_policy(2)
            first = policy(policy_request)
            assert first["actions"][0]["values"] == tuple(policy_request["positions"])
            policy_request.update(episode_id="second", request_id=0)
            assert policy(policy_request) == first
        finally:
            server.shutdown()
            thread.join()


def test_policy_rejects_contract_and_response_identity_mismatch(policy_request, contract):
    client = SimpleNamespace(metadata=lambda: replace(contract, control_hz=20).metadata())
    with pytest.raises(ValueError, match="contracts"):
        Pi05Policy(client, contract)
    client.metadata = contract.metadata
    client.infer = lambda obs: {
        "actions": [[0] * 8],
        **{k: obs[k] for k in ("env_id", "request_id")},
        "episode_id": "old",
    }
    with pytest.raises(ValueError, match="episode_id"):
        Pi05Policy(client, contract)(policy_request)


def test_existing_spawned_agent_process_loads_remote_factory(
    policy_request, contract, monkeypatch, tmp_path
):
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(contract.metadata()["contract"]))
    policy_request.update(env_id=0, observed_s=0.0, frame_capture_started_s=0.0)
    with make_server("127.0.0.1", 0, MockBackend(contract), contract.metadata()) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setenv("RBENCH_PI05_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("RBENCH_PI05_CONTRACT", str(path))
        agent = None
        try:
            agent = AgentProcess(1, "policy.pi05.adapter:build_policy")
            assert not agent.ready["isaac_loaded"]
            assert agent.publish(policy_request)
            deadline = time.monotonic() + 5
            replies = []
            while not replies and time.monotonic() < deadline:
                replies = agent.poll()
                time.sleep(0.01)
            assert replies and replies[0]["type"] == "reply"
            action = replies[0]["trajectory"]["actions"][0]
            assert action["values"] == tuple(policy_request["positions"])
            assert action["gripper_width_m"] == 0.02
        finally:
            if agent is not None:
                agent.close()
            server.shutdown()
            thread.join()


@pytest.fixture
def model_yaml(tmp_path):
    model_path = tmp_path / "weights"
    model_path.mkdir()
    stats = tmp_path / "norm_stats.json"
    stats.write_text("{}")
    config = {
        "model_type": "openpi",
        "pi05": True,
        "precision": "bf16",
        "model_path": str(model_path),
        "num_steps": 5,
        "openpi": {"task": "rl", "config_name": "pi05_custom"},
        "openpi_data": {"norm_stats_path": str(stats)},
    }
    path = tmp_path / "resolved.yaml"
    OmegaConf.save(OmegaConf.create(config), path)
    return path


def test_60k_preset_loads_and_executes_ten_absolute_joint_targets(tmp_path, policy_request):
    preset = files("policy.pi05") / "rbench-60k.yaml"
    contract = Pi05Contract.load(preset)
    checkpoint = tmp_path / "full_weights.pt"
    checkpoint.touch()
    stats = tmp_path / "norm_stats.json"
    stats.write_text("{}")
    config = load_model_config(preset, checkpoint=checkpoint, norm_stats=stats)

    assert config.openpi.task == "eval"
    assert config.openpi.config_name == "pi05_rbench"
    assert config.precision == config.openpi.embed_dtype == "bf16"
    assert config.openpi.discrete_state_input
    assert config.openpi.model_action_dim == 32
    assert config.num_action_chunks == config.openpi.action_horizon == contract.execute_steps == 10
    assert config.action_dim == config.openpi.action_env_dim == 8
    assert config.model_path == str(checkpoint)
    assert config.openpi_data.norm_stats_path == str(stats)

    policy_request["control_hz"] = 20
    obs = observation_from_request(policy_request, contract)
    assert len(obs["state"]) == config.action_dim
    prediction = np.full((10, 8), 0.03)
    prediction[:, -1] = 0.0806
    payload = actions_from_prediction(prediction, policy_request, contract)
    assert len(payload["actions"]) == 10
    for action in payload["actions"]:
        assert action["kind"] == "joint_abs"
        assert action["values"] == (0.03,) * 7
        assert action["gripper_width_m"] == 0.08
        assert action["duration_s"] == 0.05


def test_resolved_training_config_uses_rollout_merge_and_preserves_task(model_yaml):
    subtree = OmegaConf.load(model_yaml)
    root = OmegaConf.create({"actor": {"model": subtree}, "rollout": {"model": {"num_steps": 9}}})
    OmegaConf.save(root, model_yaml)
    config = load_model_config(model_yaml)
    assert config.num_steps == 9 and config.openpi.task == "rl"
    assert config.precision == "bf16"


@pytest.mark.parametrize(
    "updates, message",
    [
        ({"defaults": ["model/pi0_5"]}, "resolved"),
        ({"openpi": {"task": "dsrl", "config_name": "custom"}}, "task"),
        ({"openpi_data": {"norm_stats_path": "/missing/stats"}}, "norm_stats"),
        ({"openpi": {"task": "rl", "config_name": "custom", "short_memory": True}}, "short_memory"),
    ],
)
def test_loader_rejects_unresolved_or_unsupported_configs(model_yaml, updates, message):
    cfg = OmegaConf.merge(OmegaConf.load(model_yaml), updates)
    OmegaConf.save(cfg, model_yaml)
    with pytest.raises(ValueError, match=message):
        load_model_config(model_yaml)


def test_native_backend_uses_rlinf_eval_and_keeps_decoded_action_layout(
    policy_request, contract, monkeypatch
):
    torch = pytest.importorskip("torch")
    seen = {}

    class FakeModel:
        def to(self, device):
            seen["device"] = device
            return self

        def eval(self):
            return self

        def predict_action_batch(self, env_obs, *, mode):
            seen.update(env_obs=env_obs, mode=mode)
            return torch.tensor([[[0.1] * 7 + [0.02]]]), {}

    monkeypatch.setitem(
        sys.modules,
        "rlinf.models.embodiment.openpi",
        SimpleNamespace(get_model=lambda cfg: FakeModel()),
    )
    result = RLinfBackend(SimpleNamespace(), contract, device="cpu")(
        observation_from_request(policy_request, contract)
    )
    assert seen["mode"] == "eval" and seen["device"] == "cpu"
    assert seen["env_obs"]["main_images"].dtype == torch.uint8
    assert seen["env_obs"]["states"].shape == (1, 8)
    assert seen["env_obs"]["task_descriptions"] == ["Move the cup"]
    assert result["actions"].shape == (1, 8)
    assert result["episode_id"] == "first"
