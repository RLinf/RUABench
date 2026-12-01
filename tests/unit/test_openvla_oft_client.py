"""Check the wire format and joint/gripper semantics without model weights."""

import io
import json

import numpy as np
import pytest

from policy.openvla_oft.client import RemoteModel
from rbench.runtime.vla import VLAAdapter


def test_native_joint_chunk_preserves_units_and_camera_order():
    actions = np.tile([0.1, -0.2, 0.3, -1.4, 0.5, 1.6, 0.7, 0.032], (8, 1))

    class Transport:
        def open(self, request, timeout):
            with np.load(io.BytesIO(request.data), allow_pickle=False) as data:
                np.testing.assert_allclose(data["state"], [1, 2, 3, 4, 5, 6, 7, 0.04])
                assert data["main_rgb"].max() == 0
                assert data["wrist_rgb"].min() == 255
                assert data["instruction"].item() == "Move the cup."
            return io.BytesIO(json.dumps({"actions": actions.tolist()}).encode())

    model = RemoteModel.__new__(RemoteModel)
    model.endpoint, model.http = "http://127.0.0.1:8778", Transport()
    request = dict(
        instruction="Move the cup.",
        frame=np.zeros((4, 5, 4), dtype=np.uint8),
        wrist_frame=np.full((4, 5, 4), 255, dtype=np.uint8),
        robot_state={"finger_gap": 0.04, "gripper_max_width_m": 0.08},
        positions=list(range(1, 8)),
        joint_names=[f"panda_joint{i}" for i in range(1, 8)],
        robot_id="panda",
        sim_time_s=1.0,
        captured_sim_time_s=0.9,
        control_hz=25,
    )
    result = VLAAdapter(model, max_chunk_actions=8)(request)
    assert len(result["actions"]) == 8
    first = result["actions"][0]
    assert first["kind"] == "joint_abs"
    assert first["duration_s"] == 0.04
    assert first["gripper_width_m"] == 0.032
    np.testing.assert_allclose(first["values"], actions[0, :7])
    request.pop("wrist_frame")
    with pytest.raises(ValueError, match="both RGB"):
        VLAAdapter(model)(request)


@pytest.mark.parametrize("bad_actions", [np.zeros((8, 7)), np.full((8, 8), np.nan)])
def test_rejects_incompatible_server_output(bad_actions):
    class Transport:
        def open(self, request, timeout):
            return io.BytesIO(json.dumps({"actions": bad_actions.tolist()}).encode())

    model = RemoteModel.__new__(RemoteModel)
    model.endpoint, model.http = "http://127.0.0.1:8778", Transport()
    observation = dict(
        joint_positions_rad=np.zeros(7),
        robot_state={"finger_gap": 0.04, "gripper_max_width_m": 0.08},
        main_rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        wrist_rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        instruction="Move the cup.",
    )
    with pytest.raises(ValueError, match="8 x 8"):
        model.predict(observation)


def test_gripper_saturates_only_physical_range(capsys):
    actions = np.tile([0.1, -0.2, 0.3, -1.4, 0.5, 1.6, 0.7, 0.032], (8, 1))
    actions[:3, -1] = [-0.001, 0.081, 0.041]

    class Transport:
        def open(self, request, timeout):
            return io.BytesIO(json.dumps({"actions": actions.tolist()}).encode())

    model = RemoteModel.__new__(RemoteModel)
    model.endpoint, model.http = "http://127.0.0.1:8778", Transport()
    observation = dict(
        joint_positions_rad=np.zeros(7),
        robot_state={"finger_gap": 0.04, "gripper_max_width_m": 0.08},
        main_rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        wrist_rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        instruction="Move the cup.",
    )
    result = model.predict(observation)
    np.testing.assert_array_equal(result[:, :7], actions[:, :7])
    np.testing.assert_allclose(result[:3, -1], [0.0, 0.08, 0.041])
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["count"] == 2
    assert receipt["max_correction_m"] == pytest.approx(0.001)
