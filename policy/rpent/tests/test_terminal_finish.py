"""RPent's synchronous finish returns a public terminal observation across bounded RPCs."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from robots.rbench.env_server import RBenchEnvFacade
from robots.rbench.environment.env_client import RBenchEnvClient
from robots.rbench.tools.toolkit import RBenchToolkit

from rbench.runtime.interactive import InteractiveBridge


def test_finish_through_facade_stops_once_waits_and_returns_the_final_camera_frame():
    slot = SimpleNamespace(
        seed=0,
        active=True,
        valid=True,
        outcome="running",
        result=None,
        metrics=SimpleNamespace(start=time.monotonic()),
        episode_id="episode",
        actions=SimpleNamespace(error=None),
        state={"robot": {}},
        terminal_state={"sim_time_s": 9.0},
        task=SimpleNamespace(instruction="Place both banana pieces in the bowl."),
        world=SimpleNamespace(
            robot=SimpleNamespace(
                robot_id="panda",
                joint_names=(),
                gripper_max_width_m=0.08,
                description=lambda: {"base_pose": {}},
            )
        ),
    )
    run = SimpleNamespace(
        slots=[slot],
        steps=0,
        config=SimpleNamespace(
            task_id="W-U01",
            run=SimpleNamespace(control_hz=2, mode="offline"),
            environment=SimpleNamespace(
                simulation=SimpleNamespace(physics_hz=2), camera=SimpleNamespace(depth=False)
            ),
        ),
        _episode_metrics=lambda slot, outcome: {"run_id": slot.episode_id, "stop_reason": outcome},
        renderer=SimpleNamespace(last={"frame_id": 0}, view_names=()),
        stop_action_source=Mock(),
        policy_observation=lambda slot, now: {
            "episode_id": slot.episode_id,
            "sim_time_s": now,
            "robot_state": {},
            "frame": [now],
        },
    )
    bridge = InteractiveBridge()
    bridge.started.set()
    bridge.prepare(run)
    assert bridge.metadata["finish_waits_for_task"]
    facade = RBenchEnvFacade(bridge)
    observed_stop = threading.Event()
    aborted = threading.Event()
    methods = []

    def rpc_call(method, *, kwargs=None, timeout_s):
        assert 0 < timeout_s <= 130
        methods.append(method)
        if method == "env.motion_state":
            observed_stop.set()
        return facade._dispatch(method, (), kwargs or {})

    def owner():
        while not aborted.is_set():
            bridge.service(run)
            if run.stop_action_source.called and observed_stop.is_set():
                run.steps = 18
                slot.active, slot.outcome = False, "failure"
                slot.result = SimpleNamespace(
                    score=25, metrics={"score_carried": 25, "subtask_carried": True, "target_id": 2}
                )
                run.renderer.last["frame_id"] = 9
                break
            aborted.wait(0.001)
        bridge.finish(run)
        bridge.publish_final_evaluation(slot, run._episode_metrics(slot, slot.outcome))

    with ThreadPoolExecutor() as pool:
        physics = pool.submit(owner)
        try:
            client = RBenchEnvClient(SimpleNamespace(call=rpc_call), facade.get_env_meta())
            result = client.finish()
            assert client.finish() is result
        finally:
            aborted.set()
            physics.result(timeout=2)
    assert methods[:2] == ["env.get_env_meta", "env.finish"] and methods[-1] == "env.observe"
    assert set(methods[2:-1]) == {"env.motion_state"}
    assert result is client.last_obs
    assert result["evaluation"] == {"run_id": "episode", "stop_reason": "failure"}
    assert result["frame"] == [9.0] and result["frame_id"] == 9
    assert result["status"]["score"] == 25
    assert result["status"]["score_breakdown"] == {"score_carried": 25}
    assert result["status"]["subtasks"] == {"subtask_carried": True}
    # The controller can spend more wall time after its first terminal picture.
    native = RBenchToolkit.evaluation_metrics(SimpleNamespace(env=client), success=False)
    assert (
        methods[-2:] == ["env.observe", "env.ack_final_evaluation"]
        and methods.count("env.finish") == 1
    )
    assert native["drain_observed_s"] > result["evaluation_observed_s"]
    assert native["native_evaluation"] == result["evaluation"]
    assert native["environment_status"]["score"] == 25
    run.stop_action_source.assert_called_once_with(slot)


@pytest.mark.parametrize(
    "new_observation", [ConnectionError("closed"), ConnectionRefusedError(), {"episode_id": "new"}]
)
def test_missing_final_receipt_leaves_trial_unresolved(new_observation):
    metadata = {"finish_waits_for_task": True, "final_evaluation": True}
    terminal = {
        "episode_id": "original",
        "status": {"active": False, "success": False, "score": 25},
        "evaluation": {"run_id": "original", "task_score": {"total": 25}},
        "evaluation_observed_s": 3.0,
        "sim_time_s": 2.0,
    }
    rpc = Mock()
    rpc.call.side_effect = [metadata, new_observation]
    client = RBenchEnvClient(rpc, metadata)
    client.last_obs = terminal
    evidence = RBenchToolkit.evaluation_metrics(SimpleNamespace(env=client), success=False)
    assert evidence["drain_observed_s"] is None
    assert evidence["native_evaluation"] is None
    assert client.last_obs is terminal
    assert [call.args[0] for call in rpc.call.call_args_list] == ["env.get_env_meta", "env.observe"]


def test_controller_waits_for_archived_invalid_verdict_through_facade():
    from uuid import uuid4

    run_id = uuid4().hex
    bridge = InteractiveBridge(env_id=0)
    facade = RBenchEnvFacade(bridge)
    metadata = {"finish_waits_for_task": True, "final_evaluation": True, "episode_id": run_id}
    bridge.metadata = metadata
    bridge.ready.set()
    terminal = {
        "episode_id": run_id,
        "status": {"active": False, "success": True, "score": 100},
        "evaluation": {"run_id": run_id, "status": "success"},
        "sim_time_s": 1.0,
    }
    bridge.last_observation = terminal.copy()
    bridge.episode_start_s = time.monotonic()
    bridge.close()
    final = {"run_id": run_id, "status": "infra_invalid"}
    slot = SimpleNamespace(
        active=False,
        actions=None,
        valid=False,
        outcome="success",
        episode_id=run_id,
        metrics=SimpleNamespace(start=time.monotonic()),
        terminal_state={"sim_time_s": 1.0},
    )
    observations = []

    def dispatch(method, *, kwargs=None, timeout_s):
        result = facade._dispatch(method, (), kwargs or {})
        if method == "env.observe":
            observations.append(result)
            if result["evaluation"] is None:
                bridge.publish_final_evaluation(slot, final)
        return result

    client = RBenchEnvClient(SimpleNamespace(call=dispatch), facade.get_env_meta())
    client.last_obs = terminal
    evidence = RBenchToolkit.evaluation_metrics(SimpleNamespace(env=client), success=True)
    assert observations[0]["evaluation"] is None
    assert observations[1]["evaluation"] == final
    assert evidence["native_evaluation"] == final
    assert evidence["environment_status"]["valid"] is False
    assert evidence["drain_observed_s"] == observations[0]["evaluation_observed_s"]
    assert evidence["drain_observed_s"] < observations[1]["evaluation_observed_s"]


def test_disconnect_during_terminal_wait_surfaces_and_does_not_resend_stop():
    metadata = {"finish_waits_for_task": True}
    rpc = Mock()
    rpc.call.side_effect = [metadata, {"status": {"active": True}}, ConnectionError("lost RPC")]
    client = RBenchEnvClient(rpc, metadata)
    with pytest.raises(ConnectionError, match="lost RPC"):
        client.finish()
    assert [call.args[0] for call in rpc.call.call_args_list] == [
        "env.get_env_meta",
        "env.finish",
        "env.motion_state",
    ]


@pytest.mark.parametrize(
    ("enabled", "outcome", "valid", "active", "flags"),
    [
        (True, "failure", True, False, (True, False)),
        (True, "client_aborted", True, False, (False, True)),
        (True, "infrastructure_invalid", False, False, (False, True)),
        (True, "running", True, True, (False, False)),
        (False, "failure", True, False, (False, True)),
    ],
)
def test_trace_distinguishes_task_failure_from_external_truncation(
    enabled, outcome, valid, active, flags
):
    state = Mock()
    state.record_step.return_value = nullcontext(0)
    toolkit = SimpleNamespace(
        env=SimpleNamespace(metadata={"finish_waits_for_task": enabled}), state=state
    )
    status = {"success": False, "outcome": outcome, "valid": valid, "active": active}
    RBenchToolkit._capture(toolkit, {"status": status}, "finish", {}, 0)
    stored = state.record_step.call_args.kwargs
    assert (stored["terminated"], stored["truncated"]) == flags


def test_controller_can_wait_past_130_seconds_without_extending_its_measured_work(monkeypatch):
    from robots.rbench.environment import env_client

    elapsed = [0.0]
    monkeypatch.setattr(
        env_client,
        "time",
        SimpleNamespace(monotonic=lambda: elapsed[0], sleep=lambda dt: elapsed.__setitem__(0, 150)),
    )
    native = {"run_id": "early-slot", "status": "success"}
    meta = {"episode_id": "early-slot", "final_evaluation": True, "final_evaluation_timeout_s": 300}
    calls = []

    def rpc_call(method, *, kwargs, timeout_s):
        calls.append(method)
        if method == "env.get_env_meta":
            return meta
        if method == "env.ack_final_evaluation":
            raise ConnectionError("receipt delivered, acknowledgment response lost")
        assert method == "env.observe" and timeout_s <= 5
        return {
            "episode_id": "early-slot",
            "evaluation_observed_s": 12.5 + elapsed[0],
            "evaluation": native if elapsed[0] else None,
            "status": {"active": False},
        }

    client = RBenchEnvClient(SimpleNamespace(call=rpc_call), meta)
    final = client.wait_for_final_evaluation({"episode_id": "early-slot"})
    assert final is not None
    assert final["evaluation"] == native and final["evaluation_observed_s"] == 12.5
    assert calls == ["env.get_env_meta", "env.observe", "env.observe", "env.ack_final_evaluation"]


@pytest.mark.parametrize(
    ("delivery", "expected_s"), [("late", 150), ("orphan", 300), ("legacy", 30)]
)
def test_server_retains_confirmed_archives_for_late_or_disconnected_consumers(
    monkeypatch, delivery, expected_s
):
    from robots.rbench import env_server

    from rbench.runtime.interactive import InteractiveBridgeGroup

    group = InteractiveBridgeGroup(2)
    facade = RBenchEnvFacade(group, final_evaluation_timeout_s=300)
    for i, bridge in enumerate(group.bridges):
        episode_id = f"run-{i}"
        bridge.metadata = {"episode_id": episode_id, "env_id": i, "final_evaluation": True}
        bridge.ready.set()
        client = SimpleNamespace(
            call=lambda method, kwargs, **_: facade._dispatch(method, (), kwargs)
        )
        metadata = facade.get_env_meta(i)
        assert metadata["final_evaluation_timeout_s"] == 300
        if delivery != "legacy":
            RBenchEnvClient(client, metadata)
        with pytest.raises(ValueError, match="no archived evaluation"):
            facade.ack_final_evaluation(episode_id, env_id=i)
        bridge.publish_final_evaluation(
            SimpleNamespace(
                active=False,
                valid=True,
                outcome="success",
                result=None,
                actions=None,
                episode_id=episode_id,
                metrics=SimpleNamespace(start=0),
                terminal_state={},
            ),
            {"run_id": episode_id, "status": "success"},
        )
    if delivery != "legacy":
        assert facade.ack_final_evaluation("run-0", env_id=0)
        assert facade.ack_final_evaluation("run-0", env_id=0)
        with pytest.raises(ValueError, match="different episode"):
            facade.ack_final_evaluation("run-0", env_id=1)

    elapsed = [0.0]

    def wait(seconds):
        elapsed[0] += seconds
        if delivery == "late" and elapsed[0] >= 150:
            final = facade.observe(1, episode_id="run-1", final_evaluation=True)
            assert final["evaluation"]["run_id"] == "run-1"
            facade.ack_final_evaluation("run-1", env_id=1)

    monkeypatch.setattr(env_server, "time", SimpleNamespace(monotonic=lambda: elapsed[0]))
    monkeypatch.setattr(facade._shutdown_event, "wait", wait)
    facade.wait_for_controllers()
    assert elapsed[0] == expected_s


@pytest.mark.parametrize(
    "first_response", [None, {"episode_id": "a", "evaluation": None, "evaluation_observed_s": 4.0}]
)
def test_idempotent_receipt_poll_recovers_transport_errors_without_charging_retry_time(
    monkeypatch, first_response
):
    from urllib.error import URLError

    from robots.rbench.environment import env_client
    from rpent.utils.rpc.rpc_client import RpcError

    monkeypatch.setattr(
        env_client, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None)
    )
    meta = {"episode_id": "a", "final_evaluation": True, "final_evaluation_timeout_s": 90}
    wrapped = RpcError("env.observe", "HTTP request failed")
    wrapped.__cause__ = URLError(ConnectionResetError())
    final = {
        "episode_id": "a",
        "evaluation_observed_s": 14.0,
        "evaluation": {"run_id": "a", "status": "success"},
        "status": {"active": False},
    }
    responses = [meta]
    if first_response is not None:
        responses.append(first_response)
    responses.extend([TimeoutError(), wrapped, final, True])
    rpc = Mock()
    rpc.call.side_effect = responses
    client = RBenchEnvClient(rpc, meta)
    received = client.wait_for_final_evaluation({"episode_id": "a"})
    assert received["evaluation"] == final["evaluation"]
    assert received["evaluation_observed_s"] == (4.0 if first_response else None)
    assert rpc.call.call_args_list[-1].args[0] == "env.ack_final_evaluation"


def test_repeated_receipt_timeouts_stop_at_the_archive_deadline(monkeypatch):
    from robots.rbench.environment import env_client

    elapsed = [0.0]

    def advance(seconds):
        elapsed[0] += seconds

    monkeypatch.setattr(
        env_client, "time", SimpleNamespace(monotonic=lambda: elapsed[0], sleep=advance)
    )
    meta = {"episode_id": "a", "final_evaluation": True, "final_evaluation_timeout_s": 6}
    attempts = []

    def call(method, *, kwargs, timeout_s):
        if method == "env.get_env_meta":
            return meta
        assert method == "env.observe"
        attempts.append(timeout_s)
        advance(timeout_s)
        raise TimeoutError()

    client = RBenchEnvClient(SimpleNamespace(call=call), meta)
    assert client.wait_for_final_evaluation({"episode_id": "a"}) is None
    assert elapsed[0] == 6 and attempts == [5, 0.75]
