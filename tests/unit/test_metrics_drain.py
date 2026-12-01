"""Verify that policy replies only certify a remote computation when it has ended."""

import threading
import time
from email.message import Message
from functools import partial
from ssl import SSLEOFError
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import pytest

from policy.pi05.transport import HttpPolicyClient, make_server
from rbench.evaluation.drain import UnconfirmedRemoteWork, remote_work_unconfirmed
from rbench.evaluation.native import EpisodeMetrics
from rbench.runtime.parallel import AgentProcess
from rbench.task.base import TaskResult, TaskStatus


def _http_policy(endpoint, env_id):
    client = HttpPolicyClient(endpoint, timeout_s=0.2)
    return lambda request: client.infer({"case": request["case"]})


def test_failed_rpc_and_confirmed_server_error_through_native_worker():
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def backend(observation):
        if observation["case"] == "wait":
            entered.set()
            try:
                assert release.wait(10)
                return {}
            finally:
                finished.set()
        raise ValueError("unsupported observation")

    with make_server("127.0.0.1", 0, backend, {}) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        agent = None
        try:
            factory = partial(_http_policy, f"http://127.0.0.1:{server.server_port}")
            agent = AgentProcess(1, factory)
            for request_id, case in enumerate(("wait", "backend_error")):
                start = time.monotonic()
                assert agent.publish(
                    dict(
                        env_id=0,
                        episode_id="test",
                        request_id=request_id,
                        observed_s=start,
                        frame_capture_started_s=start,
                        case=case,
                    )
                )
                reply = agent.replies.get(timeout=10)
                assert reply["type"] == "error"
                assert reply["remote_work_unconfirmed"] == (case == "wait")
                metrics = EpisodeMetrics(start=start, outstanding=request_id, method_failure=True)
                metrics.policy_returned(reply)
                metrics.stop = time.monotonic()
                metrics.drained = time.monotonic()
                record = metrics.record(
                    episode_id="test",
                    task="t",
                    scene="s",
                    seed=0,
                    method="agent",
                    controller="policy",
                    instruction="test",
                    budget={},
                    result=TaskResult(TaskStatus.RUNNING, score=15),
                    outcome="agent_error",
                    valid=False,
                    infrastructure_error=None,
                    observed=time.monotonic(),
                )
                assert record["status"] == "failure" and record["task_score"]["total"] == 15
                timing = record["timing"]
                if case == "wait":
                    assert entered.is_set() and not finished.is_set()
                    assert timing["run_s"] is None and timing["tail_s"] is None
                    assert 0 < timing["stop_s"] <= timing["executor_run_s"] <= timing["observed_s"]
                    release.set()
                    assert finished.wait(5)
                else:
                    assert "unsupported observation" in reply["error"]
                    assert timing["run_s"] >= timing["stop_s"] and timing["tail_s"] >= 0
        finally:
            release.set()
            if agent is not None:
                agent.close()
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("code", [400, 500, 502, 504])
def test_http_error_from_an_uninstrumented_server_does_not_confirm_drain(code):
    assert remote_work_unconfirmed(HTTPError("http://model", code, "error", Message(), None))


@pytest.mark.parametrize("error", [SSLEOFError(), URLError(SSLEOFError()), EOFError()])
def test_interrupted_transport_keeps_remote_drain_unconfirmed(error):
    assert remote_work_unconfirmed(error)


def test_model_sdk_status_error_retains_the_backend_confirmation():
    error = RuntimeError("provider unavailable")
    headers = Message()
    error.response = SimpleNamespace(status_code=502, headers=headers)
    assert remote_work_unconfirmed(error)
    headers["X-RBench-Work-Finished"] = "1"
    assert not remote_work_unconfirmed(error)


def test_custom_policy_can_report_an_unconfirmed_sdk_call():
    assert remote_work_unconfirmed(UnconfirmedRemoteWork("provider request still running"))
    assert not remote_work_unconfirmed(ValueError("invalid local input"))


def _slow_policy(entered, release, env_id):
    def policy(request):
        entered.set()
        release.wait(10)
        return {"finish": True}

    return policy


@pytest.mark.parametrize("complete", [True, False], ids=["received", "unconfirmed"])
def test_worker_close_preserves_accepted_request(complete):
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    entered, release = ctx.Event(), ctx.Event()
    agent = AgentProcess(1, partial(_slow_policy, entered, release))
    try:
        start = time.monotonic()
        assert agent.publish(
            dict(
                env_id=0,
                episode_id="test",
                request_id=42,
                observed_s=start,
                frame_capture_started_s=start,
            )
        )
        assert entered.wait(5)
        stop = time.monotonic()
        clock = EpisodeMetrics(start=start, stop=stop, drained=stop, outstanding=42)
        if complete:
            threading.Timer(0.15, release.set).start()
        else:
            agent.DRAIN_TIMEOUT_S = 0.15
        replies = agent.close()
        assert not agent.publish({})
        assert [r["request_id"] for r in replies] == ([42] if complete else [])
        for reply in replies:
            clock.policy_returned(reply)
        timing = clock.record(
            episode_id="test",
            task="t",
            scene="s",
            seed=0,
            method="agent",
            controller="policy",
            instruction="t",
            budget={},
            result=TaskResult(TaskStatus.FAILURE, score=10),
            outcome="timeout",
            valid=True,
            infrastructure_error=None,
            observed=time.monotonic(),
        )["timing"]
        if complete:
            assert timing["tail_s"] == replies[0]["returned_s"] - stop
        else:
            assert timing["run_s"] is timing["tail_s"] is None
    finally:
        agent.close()


def _missing_checkpoint(env_id):
    if env_id == 0:
        raise FileNotFoundError("missing checkpoint")
    return lambda request: {"finish": True}


def test_worker_reports_which_policy_instances_failed_to_initialize():
    with pytest.raises(RuntimeError, match="missing checkpoint"):
        AgentProcess(1, _missing_checkpoint)
    agent = AgentProcess(2, _missing_checkpoint)
    try:
        assert agent.ready["initialization_errors"] == {0: "missing checkpoint"}
        for i in (0, 1):
            assert agent.publish(
                dict(
                    env_id=i,
                    episode_id="test",
                    request_id=1,
                    observed_s=0,
                    frame_capture_started_s=0,
                )
            )
        replies = {
            msg["env_id"]: msg
            for msg in (agent.replies.get(timeout=5), agent.replies.get(timeout=5))
        }
        assert replies[0]["error_kind"] == "initialization"
        assert replies[1]["type"] == "reply"
    finally:
        agent.close()
