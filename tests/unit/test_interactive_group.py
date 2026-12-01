"""Isolation, routing, lifecycle and barrier behavior of the shared environment API."""

import copy
from types import SimpleNamespace

import pytest

from rbench.runtime.interactive import InteractiveBridgeGroup, Request
from rbench.runtime.policy_client import PolicyWorkerRouter
from tests.unit.test_interactive import MovingRun


def group_run():
    run = MovingRun()
    # Each slot has distinct robot state and an independently observable lifecycle.
    run.slots.append(copy.copy(run.slots[0]))
    for i, slot in enumerate(run.slots):
        slot.index = i
        slot.episode_id = f"episode-{i}"
        slot.state = {"sim_time_s": 0, "robot": {"finger_gap": i / 100}}
        slot.actions = SimpleNamespace(ready_for_observation=True, error=None)
        slot.accepted = []
        slot.actions.accept_chunk = lambda payload, state, chunk_id, s=slot: s.accepted.append(
            payload
        )
    bridge = InteractiveBridgeGroup(2)
    return run, bridge


def submit(bridge, env_id, method, **payload):
    request = Request(method, {"episode_id": f"episode-{env_id}", **payload})
    bridge.select(env_id).requests.put_nowait(request)
    return request


def test_execute_routes_to_only_the_selected_environment():
    run, bridge = group_run()
    request = submit(bridge, 1, "execute", actions=[{"kind": "joint_abs"}])
    bridge.service(run)
    assert not run.slots[0].accepted
    assert run.slots[1].accepted == [{"actions": [{"kind": "joint_abs"}]}]
    assert bridge.select(0).pending is None
    assert bridge.select(1).pending is request


@pytest.mark.parametrize(
    "method", ["execute", "gripper", "wait", "finish", "observe", "motion_state"]
)
def test_old_episode_is_rejected_before_any_operation(method):
    run, bridge = group_run()
    request = submit(bridge, 1, method, episode_id="old")
    bridge.service(run)
    assert isinstance(request.error, ValueError)
    assert all(s.active for s in run.slots)
    assert not any(s.accepted for s in run.slots)


def test_finish_returns_only_selected_terminal_observation():
    run, bridge = group_run()
    request = submit(bridge, 1, "finish")
    bridge.service(run)
    assert request.done.is_set()
    assert request.result is None  # Acknowledge stop; native task owns the verdict.
    assert run.slots[1].action_source_stopped
    assert not getattr(run.slots[0], "action_source_stopped", False)
    assert all(slot.active for slot in run.slots)
    run.finish_slot(run.slots[1], "failure")
    bridge.service(run)
    assert bridge.call("observe", env_id=1)["episode_id"] == "episode-1"
    assert run.slots[0].active and not run.slots[1].active
    assert not bridge.select(0).closed.is_set()
    assert bridge.select(1).closed.is_set()
    assert not run.stop.is_set()


def test_close_aborts_only_selected_environment():
    run, bridge = group_run()
    bridge.close(env_id=1)
    bridge.service(run)
    assert run.slots[0].active and not run.slots[1].active
    assert not run.stop.is_set()
    terminal = bridge.call("observe", env_id=1)
    assert terminal["episode_id"] == "episode-1"
    assert not terminal["status"]["active"]


def test_offline_barrier_waits_for_each_active_client_but_not_finished_client():
    run, bridge = group_run()
    assert bridge.waiting_for_input(run)
    bridge.select(0).pending = Request("wait", {}, completion_step=10)
    assert bridge.waiting_for_input(run)
    bridge.select(1).pending = Request("execute", {})
    assert not bridge.waiting_for_input(run)
    bridge.select(1).pending = None
    run.slots[1].active = False
    assert not bridge.waiting_for_input(run)


@pytest.mark.parametrize("env_id", [None, -1, 2, True, "1"])
def test_group_requires_explicit_valid_environment_id(env_id):
    with pytest.raises(ValueError):
        InteractiveBridgeGroup(2).select(env_id)


def test_conflicting_routing_is_rejected():
    with pytest.raises(ValueError, match="conflicting"):
        InteractiveBridgeGroup(2).call("observe", {"env_id": 0}, env_id=1)


def test_worker_replies_cannot_be_stolen_by_another_client():
    router = PolicyWorkerRouter(2, "test:policy")
    replies = [{"env_id": 1, "request_id": 9}, {"env_id": 0, "request_id": 3}]
    router.worker = SimpleNamespace(poll=lambda: [replies.pop(0) for _ in range(len(replies))])
    assert router.endpoint(0).poll() == [{"env_id": 0, "request_id": 3}]
    assert router.endpoint(1).poll() == [{"env_id": 1, "request_id": 9}]
    assert not router.endpoint(0).poll()


@pytest.mark.parametrize("received_at_close", [False, True])
def test_routed_policy_accounts_for_one_request_and_the_actual_receipt(received_at_close):
    from rbench.evaluation.native import EpisodeMetrics

    router = PolicyWorkerRouter(2, "test:policy", metered_envs=(1,))
    slots = [
        SimpleNamespace(episode_id=str(i), metrics=EpisodeMetrics(method_kind=kind))
        for i, kind in enumerate(("vla", "agent"))
    ]
    request = {"env_id": 1, "episode_id": "1", "request_id": 0}
    entry = dict(
        provider="test",
        model="probe",
        module="planner",
        stage="online",
        request_id="api-1",
        input_tokens=100,
        output_tokens=10,
    )
    reply = dict(request, type="reply", returned_s=7, model_usage=[entry])
    router.worker = SimpleNamespace(
        publish=lambda request: True,
        poll=lambda: [] if received_at_close else [reply],
        close=lambda: [reply] if received_at_close else [],
    )
    assert router.endpoint(1).publish(request)
    router.apply_metrics(slots)
    assert slots[1].metrics.outstanding == 0
    slots[1].metrics.drained = 5
    router.endpoint(1).poll()
    router.close()
    router.apply_metrics(slots)
    assert slots[0].metrics.outstanding is None and not slots[0].metrics.ledger.enabled
    assert slots[1].metrics.outstanding is None and slots[1].metrics.drained == 7
    (usage,) = slots[1].metrics.ledger.to_dict()["entries"]
    assert (usage["input_tokens"], usage["output_tokens"]) == (100, 10)


def test_stale_terminal_query_cannot_read_another_episode():
    bridge = InteractiveBridgeGroup(2)
    endpoint = bridge.select(1)
    endpoint.last_observation = {"episode_id": "new", "status": {"active": False}}
    endpoint.close()
    with pytest.raises(ValueError, match="different episode"):
        endpoint.call("finish", {"episode_id": "old"})


def test_close_request_returns_feedback_and_leaves_peer_active():
    run, bridge = group_run()
    request = submit(bridge, 1, "close")
    bridge.service(run)
    assert request.result["status"]["outcome"] == "client_aborted"
    assert run.slots[0].active
    assert not bridge.select(0).closed.is_set()
    assert bridge.select(1).closed.is_set()
