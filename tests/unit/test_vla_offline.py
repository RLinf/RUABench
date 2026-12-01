"""Offline VLA waits pause physics without changing the worker/action contract."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from rbench.runtime.environment import RBenchEnvironment


def waiting_owner():
    run = object.__new__(RBenchEnvironment)
    run.stop = threading.Event()
    run.planner_pool = run.command_bridge = None
    run.steps = 40
    slot = SimpleNamespace(
        active=True,
        in_flight=True,
        pending=None,
        motion=SimpleNamespace(status="idle"),
        actions=None,
    )
    run.slots = [slot]
    return run, slot


def test_offline_prediction_wait_preserves_clock_and_releases_on_reply():
    run, slot = waiting_owner()
    entered, reply = threading.Event(), threading.Event()

    def receive():
        entered.set()
        if reply.is_set():
            slot.in_flight = False
            slot.pending = {"trajectory": {"actions": []}}

    run.receive = receive
    with ThreadPoolExecutor() as pool:
        waiting = pool.submit(run._wait_offline_inputs)
        try:
            assert entered.wait(2)
            assert not waiting.done()
            assert run.steps == 40
            reply.set()
            waiting.result(timeout=2)
            assert run.steps == 40 and slot.pending is not None
        finally:
            run.stop.set()


def test_offline_prediction_wait_can_be_cancelled():
    run, _ = waiting_owner()
    entered = threading.Event()
    run.receive = entered.set
    with ThreadPoolExecutor() as pool:
        waiting = pool.submit(run._wait_offline_inputs)
        try:
            assert entered.wait(2)
        finally:
            run.stop.set()
        waiting.result(timeout=2)
    assert run.steps == 40


def test_offline_prediction_worker_error_is_not_swallowed():
    run, _ = waiting_owner()

    def receive():
        raise RuntimeError("model worker failed")

    run.receive = receive
    with pytest.raises(RuntimeError, match="model worker failed"):
        run._wait_offline_inputs()
    assert run.steps == 40


def test_stopped_policy_does_not_block_terminal_physics():
    run, slot = waiting_owner()
    slot.in_flight = False
    slot.action_source_stopped = True
    run.receive = lambda: None
    run._wait_offline_inputs()
    assert not run.stop.is_set()
