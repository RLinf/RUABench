"""Connect the native chunk worker to GR00T's isolated inference service."""

import json
import os

import numpy as np

from policy.pi05.adapter import Pi05Contract, actions_from_prediction, observation_from_request
from policy.pi05.transport import HttpPolicyClient

from .contract import CONTROL_HZ, HORIZON, METADATA, REQUEST_IDS

NATIVE = Pi05Contract(
    action_kind="joint_abs",
    control_hz=CONTROL_HZ,
    state_fields=("joint_positions_rad", "gripper_width_m"),
    gripper_encoding="width_m",
    execute_steps=HORIZON,
    clip_gripper_width=True,
)


class Gr00tClient:
    def __init__(self, transport):
        self.transport = transport
        metadata = transport.metadata()
        if any(metadata.get(key) != value for key, value in METADATA.items()):
            raise ValueError(f"GR00T service must implement {METADATA}")

    def __call__(self, request):
        # The two native camera images, sampled episode instruction, measured arm
        # and total finger gap are the same public signals used for training.
        observation = observation_from_request(request, NATIVE)
        response = self.transport.infer(observation)
        for key in REQUEST_IDS:
            if response.get(key) != observation[key]:
                raise ValueError(f"GR00T returned a mismatched {key}")
        actions = np.asarray(response["actions"], dtype=np.float64)
        if actions.shape != (HORIZON, 8) or not np.isfinite(actions).all():
            raise ValueError("GR00T must return a finite 16 x 8 decoded chunk")

        maximum = float(request["robot_state"]["gripper_max_width_m"])
        widths = actions[:, -1]
        saturated = (widths < 0) | (widths > maximum)
        if np.any(saturated):
            print(
                json.dumps(
                    {
                        "type": "gr00t_gripper_saturation",
                        "count": int(saturated.sum()),
                        "predicted_min_m": float(widths.min()),
                        "predicted_max_m": float(widths.max()),
                        "physical_max_m": maximum,
                        "max_correction_m": float(max(-widths.min(), widths.max() - maximum)),
                    }
                ),
                flush=True,
            )
        return actions_from_prediction(actions, request, NATIVE)


def create(env_id):
    if type(env_id) is not int or env_id < 0:
        raise ValueError("GR00T requires a nonnegative environment index")
    # Requests carry env, episode, and request IDs. The service serializes model calls
    # and reconstructs each prediction from that request's observation.
    endpoint = os.environ.get("RBENCH_GR00T_ENDPOINT", "http://127.0.0.1:8779")
    return Gr00tClient(HttpPolicyClient(endpoint, timeout_s=25))
