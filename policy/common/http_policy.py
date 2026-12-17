"""Unified single-arm and multi-arm HTTP policy client backed by EmbodimentContract."""

import math
from dataclasses import dataclass

import numpy as np

from policy.common.embodiment import (
    EmbodimentContract,
    decode_actions,
    encode_observation,
)

TIMING_FIELDS = ("model_inference_s", "world_rollout_s", "action_decode_s")
REQUEST_ID_FIELDS = ("env_id", "episode_id", "request_id")


def _validate_timing(response, fields=TIMING_FIELDS):
    timing = {}
    for name in fields:
        value = response.get(name)
        if value is None:
            continue
        _validate_timing_value(name, value)
        timing[name] = float(value)
    if "model_inference_s" not in timing and response.get("inference_s") is not None:
        value = response["inference_s"]
        _validate_timing_value("inference_s", value)
        timing["model_inference_s"] = float(value)
    return timing


def _validate_timing_value(name, value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"Invalid server timing duration for {name}")


@dataclass(frozen=True)
class HttpInferenceResult:
    actions: dict[str, np.ndarray]
    timing: dict[str, float]


def _json_comparable(value):
    if isinstance(value, tuple):
        return [_json_comparable(item) for item in value]
    if isinstance(value, list):
        return [_json_comparable(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_comparable(val) for key, val in value.items()}
    return value


class HttpContractClient:
    """Validate /metadata once and translate 1..N arm observations over HTTP."""

    def __init__(
        self,
        transport,
        contract: EmbodimentContract,
        *,
        protocol: str | None = None,
        expected_metadata: dict | None = None,
        on_response=None,
        episode_stream: str | None = None,
    ):
        self.transport = transport
        self.raw_contract = contract
        self.on_response = on_response
        self.episode_stream = episode_stream
        self._episode = None
        self.contract = contract
        if expected_metadata is None:
            if protocol is None:
                raise ValueError("protocol or expected_metadata is required")
            expected_metadata = self.contract.metadata(protocol)
        metadata = transport.metadata()
        if any(
            _json_comparable(metadata.get(key)) != _json_comparable(value)
            for key, value in expected_metadata.items()
        ):
            raise ValueError("Policy server and environment contracts disagree")

    def infer(self, observation) -> HttpInferenceResult:
        inputs, context = encode_observation(observation, self.contract)
        if self.episode_stream is not None:
            inputs.update(stream=self.episode_stream, first=self._episode != inputs["episode_id"])
        response = self.transport.infer(inputs)
        for key in REQUEST_ID_FIELDS:
            if response.get(key) != inputs[key]:
                raise ValueError(f"Policy response {key} does not match the observation")
        timing = _validate_timing(response)
        if self.on_response is not None:
            self.on_response(response, self.contract, context)
        actions = decode_actions(response, self.contract, context)
        self._episode = inputs["episode_id"]
        return HttpInferenceResult(actions=actions, timing=timing)
