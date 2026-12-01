"""GR00T model boundary and native action contract, independent of weights and Isaac."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from policy.gr00t.client import Gr00tClient, create
from policy.gr00t.contract import HORIZON, LANGUAGE_KEY, METADATA, REQUEST_IDS
from policy.gr00t.server import Gr00tBackend
from policy.pi05.adapter import PANDA_JOINTS
from policy.pi05.transport import make_server


def action_config(rep, state_key=None):
    return NS(
        rep=NS(value=rep), type=NS(value="non_eef"), format=NS(value="default"), state_key=state_key
    )


class DecodedPolicy:
    """Stand-in for Gr00tPolicy.get_action (its output is already decoded)."""

    def __init__(self):
        self.config = {
            "video": NS(modality_keys=["front", "wrist"], delta_indices=[0]),
            "state": NS(modality_keys=["arm", "gripper"], delta_indices=[0]),
            "language": NS(modality_keys=[LANGUAGE_KEY], delta_indices=[0]),
            "action": NS(
                modality_keys=["arm", "gripper"],
                delta_indices=list(range(16)),
                action_configs=[action_config("relative", "arm"), action_config("absolute")],
            ),
        }
        self.processor = NS(use_relative_action=True, use_percentiles=False)
        self.decoded = {
            "arm": np.arange(112, dtype=np.float32).reshape(1, 16, 7) / 100,
            "gripper": np.linspace(-0.01, 0.09, 16, dtype=np.float32).reshape(1, 16, 1),
        }

    def get_modality_config(self):
        return self.config

    def get_action(self, observation):
        self.observation = observation
        return self.decoded, {}


@pytest.fixture
def native():
    return {
        "frame": np.full((8, 9, 4), [11, 22, 33, 255], dtype=np.uint8),
        "wrist_frame": np.full((8, 9, 4), [44, 55, 66, 255], dtype=np.uint8),
        "positions": np.arange(1, 8, dtype=np.float32) / 4,
        "instruction": "Collect parcel number three.",
        "task_description": "Collect the specified parcel.",
        "robot_id": "panda",
        "joint_names": PANDA_JOINTS,
        "robot_state": {"finger_gap": 0.037, "gripper_max_width_m": 0.08},
        "control_hz": 20,
        "env_id": 0,
        "episode_id": 7,
        "request_id": 12,
        "sim_time_s": 1.3,
        "captured_sim_time_s": 1.25,
        "verifier": {"target_id": "parcel_3"},
    }


def test_native_http_chunk_preserves_views_prompt_and_absolute_actions(native, monkeypatch, capsys):
    model = DecodedPolicy()
    with make_server("127.0.0.1", 0, Gr00tBackend(model), METADATA) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        monkeypatch.setenv("RBENCH_GR00T_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
        try:
            commands = create(0)(native)["actions"]
        finally:
            server.shutdown()
            worker.join()
    obs = model.observation
    assert set(obs) == {"video", "state", "language"}
    np.testing.assert_array_equal(obs["video"]["front"], native["frame"][None, None, ..., :3])
    np.testing.assert_array_equal(obs["video"]["wrist"], native["wrist_frame"][None, None, ..., :3])
    np.testing.assert_array_equal(obs["state"]["arm"], native["positions"][None, None])
    np.testing.assert_allclose(obs["state"]["gripper"], [[[0.037]]])
    assert obs["language"] == {LANGUAGE_KEY: [["Collect parcel number three."]]}
    assert len(commands) == 16
    assert all(c["kind"] == "joint_abs" and c["duration_s"] == 0.05 for c in commands)
    assert all(c["robot_id"] == "panda" and c["joint_names"] == PANDA_JOINTS for c in commands)
    np.testing.assert_array_equal([c["values"] for c in commands], model.decoded["arm"][0])
    widths = np.asarray([c["gripper_width_m"] for c in commands])
    np.testing.assert_allclose(widths, np.clip(model.decoded["gripper"].ravel(), 0, 0.08))
    assert "gr00t_gripper_saturation" in capsys.readouterr().out


class EchoTransport:
    def metadata(self):
        return METADATA

    def infer(self, obs):
        return {**{key: obs[key] for key in REQUEST_IDS}, "actions": np.zeros((HORIZON, 8))}


@pytest.mark.parametrize(
    "change",
    [
        {"control_hz": 25},
        {"joint_names": PANDA_JOINTS[::-1]},
        {"positions": [np.nan] * 7},
        {"wrist_frame": None},
        {"instruction": " "},
        {"positions": [0] * 6},
        {"robot_state": {"finger_gap": float("inf"), "gripper_max_width_m": 0.08}},
    ],
)
def test_client_rejects_invalid_native_inputs(native, change):
    native.update(change)
    with pytest.raises(ValueError):
        Gr00tClient(EchoTransport())(native)


@pytest.mark.parametrize(
    "change",
    [
        {"actions": np.zeros((17, 8))},
        {"actions": np.full((16, 8), np.nan)},
        {"episode_id": 42},
        {"request_id": -1},
    ],
)
def test_client_rejects_partial_or_stale_response(native, change, monkeypatch):
    transport = EchoTransport()
    original = transport.infer
    monkeypatch.setattr(transport, "infer", lambda obs: {**original(obs), **change})
    with pytest.raises(ValueError):
        Gr00tClient(transport)(native)


def test_client_rejects_incompatible_service(monkeypatch):
    transport = EchoTransport()
    monkeypatch.setattr(transport, "metadata", lambda: {**METADATA, "chunk_size": 8})
    with pytest.raises(ValueError, match="service"):
        Gr00tClient(transport)


@pytest.mark.parametrize(
    "error", ["swapped_cameras", "wrong_horizon", "delta_arm", "percentiles", "disabled_relative"]
)
def test_model_requires_rbench_checkpoint_contract(error):
    model = DecodedPolicy()
    if error == "swapped_cameras":
        model.config["video"].modality_keys.reverse()
    elif error == "wrong_horizon":
        model.config["action"].delta_indices = list(range(40))
    elif error == "delta_arm":
        model.config["action"].action_configs[0] = action_config("delta", "arm")
    elif error == "percentiles":
        model.processor.use_percentiles = True
    else:
        model.processor.use_relative_action = False
    with pytest.raises(ValueError):
        Gr00tBackend(model)


@pytest.mark.parametrize("arm", [np.zeros((1, 40, 7)), np.full((1, 16, 7), np.nan)])
def test_model_rejects_invalid_decoded_actions(arm, native):
    from policy.gr00t.client import NATIVE
    from policy.pi05.adapter import observation_from_request

    model = DecodedPolicy()
    model.decoded["arm"] = arm
    with pytest.raises(ValueError, match="GR00T decoded"):
        Gr00tBackend(model)(observation_from_request(native, NATIVE))


@pytest.mark.skipif(os.name != "posix", reason="POSIX launch scripts")
@pytest.mark.parametrize("mode", ["realtime", "offline"])
def test_batch_and_single_launch_native_at_training_rates(tmp_path, mode):
    root = Path(__file__).resolve().parents[2]
    entry = root / "policy/gr00t"
    output = tmp_path / "episodes"
    plan = subprocess.check_output(
        [
            sys.executable,
            str(entry / "batch.py"),
            "--tasks",
            "C-TR-01",
            "--modes",
            mode,
            "--seeds",
            "0",
            "--scene",
            "warehouse",
            "--output",
            str(output),
            "--dry-run",
        ],
        text=True,
    )
    (command,) = json.loads(plan)
    assert Path(command[0]) == entry / "eval.sh"
    assert command[-1] == str(output / mode / "C-TR-01" / "warehouse" / "seed-0")
    assert not output.exists()
    # Intercept the final native command without importing Kit or loading a policy.
    capture = tmp_path / "show-arguments"
    capture.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
    capture.chmod(0o755)
    env = {**os.environ, "RBENCH_PYTHON": sys.executable, "RBENCH_LAUNCHER": str(capture)}
    args = subprocess.check_output(command, env=env, text=True).splitlines()
    for key, value in {
        "--policy-factory": "policy.gr00t.client:create",
        "--control-hz": "20",
        "--camera-hz": "20",
        "--mode": mode,
        "--task": "C-TR-01",
    }.items():
        assert args.count(key) == 1
        assert args[args.index(key) + 1] == value
    assert "--camera" in args
    assert "--steps" not in args and "--max-lag" not in args
