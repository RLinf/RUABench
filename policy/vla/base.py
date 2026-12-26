"""Turn model predictions into native single- or multi-arm action chunks."""

import argparse
import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from uuid import uuid4

import numpy as np

from policy.common.embodiment import (
    WAVE01_HORIZON,
    WAVE01_NATIVE_NAMES,
    WAVE01_PROFILES,
    WaveContract,
    finite,
    service_metadata,
)
from policy.common.episode_rng import EpisodeRNG
from policy.common.http_policy import HttpContractClient
from policy.common.transport import HttpPolicyClient, make_server
from ruabench.runner.vla_adapter import VLAAdapter


class BaseVLAClient(ABC):
    @abstractmethod
    def predict(self, observation):
        """Return action rows in the declared native action representation."""


def make_vla_policy(model, *, action_kind="joint_abs", max_chunk_actions=256, timing=None):
    adapter = VLAAdapter(model, action_kind=action_kind, max_chunk_actions=max_chunk_actions)
    if timing is None:
        return adapter

    def evaluate(request):
        return {**adapter(request), **timing()}

    return evaluate


class _HttpVLAClient(BaseVLAClient):
    def __init__(self, http_client: HttpContractClient):
        self.http_client = http_client
        self.timing: dict[str, float] = {}

    def predict(self, observation):
        result = self.http_client.infer(observation)
        self.timing = result.timing
        return result.actions


def make_http_vla_policy(
    transport,
    contract,
    *,
    protocol=None,
    expected_metadata=None,
    on_response=None,
    max_chunk_actions=256,
):
    """Build a unified 1..N arm HTTP VLA policy."""
    http_client = HttpContractClient(
        transport,
        contract,
        protocol=protocol,
        expected_metadata=expected_metadata,
        on_response=on_response,
        episode_stream=uuid4().hex,
    )
    client = _HttpVLAClient(http_client)
    return make_vla_policy(
        client,
        action_kind=http_client.contract.action_kind,
        max_chunk_actions=max_chunk_actions,
        timing=lambda: client.timing,
    )


class WaveClient(BaseVLAClient):
    """FR3/Wave01 HTTP client backed by WaveContract."""

    def __init__(self, spec):
        self.http = HttpPolicyClient(spec.resolve_endpoint(), timeout_s=180)
        meta = self.http.metadata()
        contract = WaveContract(tuple(meta["joint_names"]))
        expected = contract.metadata(spec, meta["checkpoint"])
        if any(meta.get(key) != value for key, value in expected.items()):
            raise ValueError("incompatible Wave01 policy server")
        self.contract = contract
        self.stream = uuid4().hex
        self.episode = None
        self.timing: dict[str, float] = {}

    def predict(self, obs):
        payload, (name, native, bounds) = self.contract.encode_observation(
            obs, stream=self.stream, first=self.episode != obs["episode_id"]
        )
        response = self.http.infer(payload)
        actions = self.contract.decode_actions(response, native, bounds)
        elapsed = response.get("model_inference_s")
        if (
            isinstance(elapsed, (bool, np.bool_))
            or not isinstance(elapsed, (int, float, np.integer, np.floating))
            or not np.isfinite(elapsed)
            or elapsed < 0
        ):
            raise ValueError("invalid model timing")
        self.episode = obs["episode_id"]
        self.timing = {"model_inference_s": float(elapsed)}
        return {name: actions}


def make_wave01_policy(spec):
    """Build a canonical-observation FR3/Wave01 policy client."""
    client = WaveClient(spec)
    evaluate = VLAAdapter(client, max_chunk_actions=spec.chunk_size)

    def run(request):
        robots = request.get("robots")
        if not isinstance(robots, dict) or len(robots) != 1:
            raise ValueError("Wave01 requires one FR3/Sharpa hand")
        name, arm_in = next(iter(robots.items()))
        if arm_in.get("state", {}).get("profile") not in WAVE01_PROFILES:
            raise ValueError("Wave01 requires one FR3/Sharpa hand")
        arm = dict(arm_in)
        if arm.get("hand_joint_limits_rad") is None and "hand_joint_limits_rad" in request:
            arm["hand_joint_limits_rad"] = request["hand_joint_limits_rad"]
        if arm.get("episode_seed") is None and "episode_seed" in request:
            arm["episode_seed"] = request["episode_seed"]
        reply = evaluate({**request, "robots": {name: arm}})
        return {**reply["arms"][name], **client.timing}

    return run


def make_wave01_backend(model):
    rng = EpisodeRNG()
    dof = len(WAVE01_NATIVE_NAMES)

    def infer(obs):
        with rng.pytorch(obs, obs["seed"], use_numpy=True):
            started = time.perf_counter()
            actions = finite(
                model.predict(
                    finite(obs["state"], (dof,)),
                    obs["main_rgb"],
                    obs["wrist_rgb"],
                    obs["instruction"],
                ),
                (WAVE01_HORIZON, dof),
            )
            elapsed = time.perf_counter() - started
        return {"actions": actions, "model_inference_s": elapsed}

    return infer


def serve_wave01(spec, names_path, load_model):
    parser = argparse.ArgumentParser(description="Serve a trusted FR3/Wave01 checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=spec.default_port)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    joints_file = names_path(checkpoint) if callable(names_path) else checkpoint / names_path
    metadata = service_metadata(spec, json.loads(joints_file.read_text()), checkpoint.name)
    model = load_model(checkpoint)

    with make_server(args.host, args.port, make_wave01_backend(model), metadata) as server:
        server.serve_forever()
