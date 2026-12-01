"""Model clients use the Agent observe/execute/finish contract in both modes."""

import io
import json
import threading
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench.runtime.environment import RBenchEnvironment
from rbench.runtime.interactive import InteractiveBridgeGroup
from rbench.runtime.policy_client import InteractivePolicyClient, PolicyFailure, run_policy


class Bridge:
    def __init__(self, mode):
        self.mode = mode
        self.closed = threading.Event()
        self.calls = []
        self.now = 0.0

    def observation(self, active=True):
        return dict(
            status={"active": active},
            env_id=0,
            episode_id="episode",
            request_id=0,
            sim_time_s=self.now,
            captured_sim_time_s=self.now,
            observed_s=0.0,
            frame_capture_started_s=0.0,
        )

    def call(self, method, payload=None, **kwargs):
        self.calls.append((method, payload))
        if method == "execute":
            self.now += 0.4
            return self.observation(False)
        if method == "motion_state" and self.mode == "realtime":
            self.now += 0.2
        return self.observation()


def client(mode="offline", prediction=None):
    bridge = Bridge(mode)
    instance = object.__new__(InteractivePolicyClient)
    instance.bridge = bridge
    requests = []
    prediction = {"actions": [{"kind": "joint_abs"}]} if prediction is None else prediction

    def poll():
        request = requests[-1]
        return [
            {
                **{k: request[k] for k in ("env_id", "episode_id", "request_id")},
                "type": "reply",
                "trajectory": prediction,
                "returned_s": 1.2,
                "inference_started_s": 1.0,
            }
        ]

    instance.worker = SimpleNamespace(publish=lambda r: requests.append(r) or True, poll=poll)
    return instance, bridge, requests


@pytest.mark.parametrize("mode", ["offline", "realtime"])
def test_same_environment_calls_and_native_payload_in_both_modes(mode):
    instance, bridge, requests = client(mode)
    log = io.StringIO()
    instance.evaluate(log)
    assert [m for m, _ in bridge.calls] == ["observe", "motion_state", "execute"]
    assert bridge.calls[-1][1] == {
        "actions": [{"kind": "joint_abs"}],
        "env_id": 0,
        "episode_id": "episode",
        "observed_sim_time_s": 0.0,
    }
    assert requests[0]["request_id"] == 0
    events = [json.loads(line) for line in log.getvalue().splitlines()]
    assert events[1]["sim_time_s"] == (0 if mode == "offline" else 0.2)


def test_policy_finish_uses_agent_finish_interface():
    instance, bridge, _ = client(prediction={"finish": True})
    instance.evaluate(io.StringIO())
    assert [m for m, _ in bridge.calls] == ["observe", "motion_state", "finish"]


def test_wrong_episode_reply_never_executes():
    instance, bridge, _ = client()
    instance.worker.poll = lambda: [{"type": "reply", "episode_id": "wrong"}]
    with pytest.raises(ValueError, match="does not match"):
        instance.evaluate(io.StringIO())
    assert [m for m, _ in bridge.calls] == ["observe"]


def test_native_end_during_inference_discards_late_actions():
    instance, bridge, _ = client()

    def poll():
        bridge.closed.set()
        return []

    instance.worker.poll = poll
    instance.evaluate(io.StringIO())
    assert [m for m, _ in bridge.calls] == ["observe"]


@pytest.mark.parametrize(("kind", "allow_soft_limit_excess"), [("vla", True), ("agent", False)])
def test_interactive_vla_preserves_absolute_joint_targets(kind, allow_soft_limit_excess):
    run = object.__new__(RBenchEnvironment)
    run.factory = None
    run.command_bridge = InteractiveBridgeGroup(1)
    run.config = SimpleNamespace(
        policy=SimpleNamespace(kind=kind),
        run=SimpleNamespace(control_hz=20),
        environment=SimpleNamespace(
            robot=SimpleNamespace(motion=OmegaConf.create({"device": None}))
        ),
    )
    run.resource_meter = None
    slot = SimpleNamespace(
        ik=None,
        motion=SimpleNamespace(),
        world=SimpleNamespace(robot=SimpleNamespace()),
    )
    run.slots = [slot]

    run.build_action_controllers()

    assert slot.actions.allow_joint_abs_outside_limits is allow_soft_limit_excess
    assert slot.actions.fraction == 0.8


@pytest.mark.parametrize(
    ("kind", "exception"), [("initialization", RuntimeError), ("inference", PolicyFailure)]
)
def test_errored_reply_preserves_worker_failure_kind(kind, exception):
    instance, _, _ = client()
    poll = instance.worker.poll
    instance.worker.poll = lambda: [
        {**poll()[0], "type": "error", "error_kind": kind, "error": "failed"}
    ]
    with pytest.raises(exception, match="failed"):
        instance.evaluate(io.StringIO())


@pytest.mark.parametrize(
    "error", [PolicyFailure("invalid prediction"), OSError("transport failed")]
)
def test_run_policy_returns_scored_failures_and_propagates_transport_errors(
    monkeypatch, tmp_path, error
):
    run = SimpleNamespace(
        seeds=[0],
        factory="worker:test",
        episode_configs=[],
        command_bridge=None,
        agent=None,
        output=tmp_path,
        _initialized=False,
    )
    result = {"environments": [{"outcome": "agent_error"}]}
    run.run = lambda **kwargs: result
    monkeypatch.setattr(
        InteractivePolicyClient, "start", lambda client: setattr(client, "error", error)
    )
    if isinstance(error, PolicyFailure):
        assert run_policy(run) is result
    else:
        with pytest.raises(RuntimeError, match="transport failed"):
            run_policy(run)
