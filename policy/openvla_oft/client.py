"""Transport OpenVLA-OFT predictions into the native RBench chunk worker."""

import io
import json
import os
import urllib.request

import numpy as np

from rbench.runtime.vla import VLAAdapter


class RemoteModel:
    def __init__(self, endpoint):
        self.endpoint = endpoint.rstrip("/")
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with self.http.open(self.endpoint + "/health", timeout=10) as response:
            health = json.load(response)
        if health.get("action_kind") != "joint_abs" or health.get("action_dim") != 8:
            raise ValueError("Server must expose eight-dimensional absolute joint actions")

    def predict(self, observation):
        joints = np.asarray(observation["joint_positions_rad"], dtype=np.float32)
        if joints.shape != (7,) or observation["wrist_rgb"] is None:
            raise ValueError("RBench OFT requires seven Panda joints and both RGB cameras")
        state = np.concatenate((joints, [observation["robot_state"]["finger_gap"]]))
        body = io.BytesIO()
        np.savez(
            body,
            main_rgb=observation["main_rgb"],
            wrist_rgb=observation["wrist_rgb"],
            state=state,
            instruction=np.asarray(observation["instruction"]),
        )
        request = urllib.request.Request(
            self.endpoint + "/predict",
            data=body.getvalue(),
            headers={"Content-Type": "application/octet-stream"},
        )
        with self.http.open(request, timeout=120) as response:
            actions = np.asarray(json.load(response)["actions"], dtype=np.float64)
        if actions.shape != (8, 8) or not np.isfinite(actions).all():
            raise ValueError("OFT must return a finite 8 x 8 chunk")
        # Regression can overshoot the physical end stop. Keep widths continuous
        # and saturate only the actuator range, never flip/binarize the command.
        maximum = float(observation["robot_state"]["gripper_max_width_m"])
        if not np.isfinite(maximum) or maximum <= 0:
            raise ValueError("Invalid native gripper width limit")
        widths = actions[:, -1].copy()
        actions[:, -1] = np.clip(widths, 0.0, maximum)
        changed = widths != actions[:, -1]
        if changed.any():
            print(
                json.dumps(
                    {
                        "type": "oft_gripper_saturation",
                        "count": int(changed.sum()),
                        "max_correction_m": float(np.abs(widths - actions[:, -1]).max()),
                        "predicted_min_m": float(widths.min()),
                        "predicted_max_m": float(widths.max()),
                        "physical_max_m": maximum,
                    }
                ),
                flush=True,
            )
        return actions


def create(env_id):
    # Environment routing is owned by the native worker and interactive bridge.
    # A shared server serializes inference; separate servers avoid model contention.
    del env_id
    return VLAAdapter(
        RemoteModel(os.environ.get("RBENCH_OFT_ENDPOINT", "http://127.0.0.1:8778")),
        action_kind="joint_abs",
        max_chunk_actions=8,
    )
