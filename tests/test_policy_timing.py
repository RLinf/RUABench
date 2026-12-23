"""Optional timing fields must survive a policy reply without inventing missing data."""

import pytest

from ruabench.runner.evaluation.metrics.episode_metrics import EpisodeMetrics


@pytest.mark.parametrize(
    "timings",
    [{}, {"world_rollout_s": 0.0}, {"world_rollout_s": 0.2, "action_decode_s": 0.05}],
)
def test_policy_reply_preserves_timings(timings):
    metrics = EpisodeMetrics(method_kind="wam")
    metrics.policy_requested(7, sim_s=0.0)
    metrics.policy_returned({"type": "reply", "request_id": 7, "returned_s": 1.0, **timings})
    request = metrics.model_requests[7]
    assert request["status"] == "completed"
    assert {
        k: request[k] for k in ("world_rollout_s", "action_decode_s") if k in request
    } == timings
