"""Verify which methods participate in token evaluation at native entry points."""

import time
from types import SimpleNamespace

import pytest

from rbench.cli import episode_parser
from rbench.evaluation import record_model_usage
from rbench.evaluation.native import EpisodeMetrics
from rbench.evaluation.usage import resolve_method_kind
from rbench.runtime.environment import RBenchEnvironment
from rbench.runtime.parallel import AgentProcess


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("gr00t-offline", "vla"),
        ("openvla-oft-realtime", "vla"),
        ("pi05", "vla"),
        ("policy.gr00t.client:create", "vla"),
        ("direct_vla/lingbot", "vla"),
        ("direct_wam/fast-wam", "wam"),
        ("agentic/api/model", "agent"),
        ("rpent/planner/model", "agent"),
        ("expert", "baseline"),
        ("unregistered-policy", "unclassified"),
    ],
)
def test_legacy_method_labels(label, expected):
    assert resolve_method_kind(method=label) == expected


def test_cli_and_sdk_register_custom_policy_kind():
    args = episode_parser().parse_args(["--evaluation-method-kind", "wam"])
    env = object.__new__(RBenchEnvironment)
    env.expert_enabled = False
    env.factory = "custom:policy"
    config = SimpleNamespace(run={"evaluation_method_kind": args.evaluation_method_kind})
    env._client = False
    slot = SimpleNamespace(episode_id="test", metrics=env._new_episode_metrics(config))
    env.slots = [slot]
    env.record_model_usage(
        "test",
        request_id="ignored",
        model="wm",
        module="internal",
        stage="run",
        input_tokens=7,
        output_tokens=5,
    )
    assert slot.metrics.method_kind == "wam"
    assert slot.metrics.ledger.to_dict() == {"coverage": "not_applicable", "entries": []}
    with pytest.raises(ValueError, match="VLA factory"):
        resolve_method_kind("agent", factory="policy.openvla_oft.client:create")
    assert resolve_method_kind(factory="custom:policy") == "unclassified"


def _record(clock):
    return clock.record(
        episode_id="run",
        task="task",
        scene="warehouse",
        seed=0,
        method="test",
        controller="policy",
        instruction="act",
        budget={"mode": "realtime"},
        result=None,
        outcome="timeout",
        valid=True,
        infrastructure_error=None,
        observed=15,
    )


@pytest.mark.parametrize(
    "kind, status",
    [("vla", "-"), ("wam", "-"), ("baseline", "-"), ("unclassified", "unclassified")],
)
def test_unmetered_records_distinguish_applicability_and_keep_late_reply_time(kind, status):
    clock = EpisodeMetrics(method_kind=kind, start=10, stop=12, drained=12.1, outstanding=3)
    assert _record(clock)["token_ledger"] == status
    assert _record(clock)["timing"]["run_s"] is None
    clock.policy_returned(
        {"type": "reply", "request_id": 3, "returned_s": 13, "model_usage": [{"irrelevant": 1}]}
    )
    record = _record(clock)
    assert record["method_kind"] == kind and record["token_ledger"] == status
    assert record["timing"]["run_s"] == 3 and record["timing"]["tail_s"] == 1


def test_pending_agent_usage_merges_only_observed_counters():
    clock = EpisodeMetrics(method_kind="agent", outstanding=0, start=10)
    clock.policy_returned({"request_id": 0, "type": "reply", "returned_s": 11})
    clock.outstanding = 1
    ledger = _record(clock)["token_ledger"]
    assert ledger["coverage"] == "unknown"
    assert [e["status"] for e in ledger["entries"]] == ["completed", "unconfirmed"]
    clock.ledger.record_usage(
        request_id="provider:real",
        model="m",
        module="planner",
        stage="run",
        input_tokens=0,
        output_tokens=0,
    )
    assert _record(clock)["token_ledger"]["coverage"] == "partial"


def _reporting_factory(env_index):
    def policy(request):
        record_model_usage(
            request_id="invoke",
            model="test",
            module="planner",
            stage="run",
            input_tokens=7,
            output_tokens=5,
        )
        return {"env_index": env_index}

    return policy


def test_worker_only_forwards_usage_from_registered_agent_environments():
    worker = AgentProcess(2, _reporting_factory, metered_envs=(1,))
    try:
        for i in range(2):
            assert worker.publish(
                dict(
                    env_id=i,
                    episode_id=str(i),
                    request_id=i,
                    observed_s=1,
                    frame_capture_started_s=1,
                )
            )
        deadline = time.monotonic() + 5
        replies = {}
        while len(replies) < 2 and time.monotonic() < deadline:
            replies.update({r["env_id"]: r for r in worker.poll()})
            time.sleep(0.01)
        assert set(replies) == {0, 1}
        assert replies[0]["type"] == replies[1]["type"] == "reply"
        assert "model_usage" not in replies[0]
        (entry,) = replies[1]["model_usage"]
        assert (entry["input_tokens"], entry["output_tokens"]) == (7, 5)
    finally:
        worker.close()


def test_reset_archives_per_episode_usage_and_unstarted_trials(tmp_path):
    import json

    from omegaconf import OmegaConf

    from rbench.runtime.environment import EnvironmentSlot

    run = object.__new__(RBenchEnvironment)
    run._client, run._manual, run.expert_enabled = False, True, False
    run.factory = None
    run.seeds = (0, 0)
    run.slots = []
    entry = dict(
        request_id="r", model="m", module="planner", stage="run", input_tokens=7, output_tokens=2
    )
    for index, kind in enumerate(("agent", "wam")):
        config = OmegaConf.create(
            {
                "task_id": "sample",
                "run": {
                    "mode": "offline",
                    "evaluation_method_kind": kind,
                    "max_env_steps": 2000,
                    "max_sim_time_s": 10,
                    "max_lag_s": 0.25,
                    "num_envs": 2,
                    "control_hz": 20,
                },
                "environment": {
                    "scene": {"kind": "warehouse"},
                    "simulation": {"physics_hz": 200},
                    "camera": {"frequency_hz": 20},
                },
            }
        )
        slot = EnvironmentSlot(
            index,
            0,
            SimpleNamespace(instruction="act"),
            None,
            None,
            tmp_path / str(index),
            object(),
            config=config,
            metrics=run._new_episode_metrics(config),
        )
        run.slots.append(slot)
        not_ready = run._episode_metrics(slot, "environment_initialization_failed")
        assert not_ready["status"] == "unresolved"
        assert not_ready["method_kind"] == kind
        slot.metrics.start = time.monotonic()
        run.record_model_usage(slot.episode_id, **entry)
        run._archive_before_reset(slot)
        saved = json.loads(
            (slot.output / "episodes" / slot.episode_id / "episode_metrics.json").read_text()
        )
        assert saved["status"] == "unresolved" and saved["method_kind"] == kind
        if kind == "agent":
            assert not_ready["token_ledger"]["coverage"] == "unknown"
            assert saved["token_ledger"]["entries"][0]["input_tokens"] == 7
        else:
            assert not_ready["token_ledger"] == saved["token_ledger"] == "-"
        slot.metrics = run._new_episode_metrics(config)
        assert slot.metrics.ledger.to_dict()["entries"] == []
