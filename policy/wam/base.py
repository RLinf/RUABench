"""Native chunk adapter for a stateful world action model."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from policy.common.http_policy import HttpContractClient
from ruabench.runner.vla_adapter import VLAAdapter


@dataclass(frozen=True)
class WAMModelMeta:
    action_kind: str = "joint_abs"
    max_chunk_actions: int = 256


@dataclass(frozen=True)
class WAMPrediction:
    actions: np.ndarray | dict[str, np.ndarray]
    model_inference_s: float | None = None
    world_rollout_s: float | None = None
    action_decode_s: float | None = None

    def timing(self):
        durations = {}
        for name in ("model_inference_s", "world_rollout_s", "action_decode_s"):
            value = getattr(self, name)
            if value is None:
                continue
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite nonnegative duration")
            if name != "model_inference_s" and (
                self.model_inference_s is None or value > self.model_inference_s
            ):
                raise ValueError(f"{name} exceeds or lacks total server inference time")
            durations[name] = float(value)
        return durations


class BaseWAMClient(ABC):
    meta = WAMModelMeta()

    @abstractmethod
    def reset(self):
        """Clear this client's rollout state before a new episode."""

    @abstractmethod
    def predict(self, observation) -> WAMPrediction:
        """Predict native action rows and optional server stage timing."""


def make_wam_policy(client: BaseWAMClient, *, meta: WAMModelMeta | None = None):
    """Keep one episode state per worker policy, resetting before its first request."""
    meta = meta or client.meta

    class StatefulModel:
        episode = object()
        timing = None

        def predict(self, observation):
            episode = observation["episode_id"]
            if episode != self.episode:
                client.reset()
                self.episode = episode
            prediction = client.predict(observation)
            if not isinstance(prediction, WAMPrediction):
                raise ValueError("WAM predict must return WAMPrediction")
            actions = prediction.actions
            robots = observation.get("robots")
            if isinstance(actions, dict):
                if not robots or not actions or actions.keys() != robots.keys():
                    raise ValueError("WAM must return a finite chunk for each named robot")
                actions = {name: _finite_rows(rows) for name, rows in actions.items()}
            elif robots is not None and len(robots) > 1:
                raise ValueError("WAM must return a finite chunk for each named robot")
            else:
                actions = _finite_rows(actions)
            self.timing = prediction.timing()
            return actions

    model = StatefulModel()
    adapter = VLAAdapter(
        model, action_kind=meta.action_kind, max_chunk_actions=meta.max_chunk_actions
    )

    def evaluate(request):
        return {**adapter(request), **model.timing}

    return evaluate


class _HttpWAMClient(BaseWAMClient):
    def __init__(self, http_client: HttpContractClient, *, meta: WAMModelMeta):
        self.http_client = http_client
        self.meta = meta

    def reset(self):
        return None

    def predict(self, observation) -> WAMPrediction:
        result = self.http_client.infer(observation)
        return WAMPrediction(
            actions=result.actions,
            model_inference_s=result.timing.get("model_inference_s"),
            world_rollout_s=result.timing.get("world_rollout_s"),
            action_decode_s=result.timing.get("action_decode_s"),
        )


def make_http_wam_policy(
    transport,
    contract,
    *,
    protocol=None,
    expected_metadata=None,
    max_chunk_actions=256,
):
    """Build a unified 1..N arm stateful HTTP WAM policy."""
    http_client = HttpContractClient(
        transport, contract, protocol=protocol, expected_metadata=expected_metadata
    )
    meta = WAMModelMeta(
        action_kind=http_client.contract.action_kind,
        max_chunk_actions=max_chunk_actions,
    )
    return make_wam_policy(_HttpWAMClient(http_client, meta=meta), meta=meta)


def _finite_rows(rows):
    values = np.asarray(rows)
    if (
        values.ndim != 2
        or not values.size
        or values.dtype.kind not in "fiu"
        or not np.isfinite(values).all()
    ):
        raise ValueError("WAM actions must be a nonempty finite numeric matrix")
    return values
