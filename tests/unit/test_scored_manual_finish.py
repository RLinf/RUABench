from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rbench.runtime import environment
from rbench.runtime.environment import RBenchEnvironment, _environment_worker


def test_finish_stops_active_slots_regardless_of_task():
    env = object.__new__(RBenchEnvironment)
    env._initialized = env._manual = True
    env.stop_action_source = Mock()
    env.slots = [
        SimpleNamespace(task=SimpleNamespace(run_to_task_terminal=True), active=True),
        SimpleNamespace(task=SimpleNamespace(), active=True),
        SimpleNamespace(task=SimpleNamespace(), active=False),
    ]
    env._finish_manual_actions()
    assert [call.args[0] for call in env.stop_action_source.call_args_list] == env.slots[:2]


@pytest.mark.parametrize("mode", ("offline", "realtime"))
def test_manual_worker_waits_for_all_final_results_and_rewards_success_once(monkeypatch, mode):
    from rbench.env import session

    config = SimpleNamespace(
        run=SimpleNamespace(mode=mode, control_hz=10),
        environment=SimpleNamespace(simulation=SimpleNamespace(physics_hz=10)),
    )
    slots = [
        SimpleNamespace(
            index=i,
            task=SimpleNamespace(),
            actions=SimpleNamespace(chunks={}),
            active=True,
            valid=True,
            outcome="running",
            start_step=0,
            reward_delivered=False,
        )
        for i in range(2)
    ]
    owner = Mock(
        slots=slots,
        steps=0,
        epoch=None,
        agent=None,
        infrastructure_error=None,
        _initialized=False,
        _action_records={},
    )
    owner.reset.side_effect = lambda: setattr(owner, "_initialized", True)
    owner.observe.side_effect = lambda **_: owner.steps
    owner._reward.side_effect = lambda success: RBenchEnvironment._reward(owner, success)
    owner._finish_manual_actions.side_effect = lambda: RBenchEnvironment._finish_manual_actions(
        owner
    )
    deadlines = {}

    def stop(slot):
        deadlines[slot.index] = owner.steps + slot.index + 2

    owner.stop_action_source.side_effect = stop

    def submit(actions):
        assert not deadlines
        for slot in slots:
            slot.actions.chunks["command"] = len(actions)
        return ["command", "command"], len(actions)

    owner._submit_chunk.side_effect = submit

    def ticks(**_):
        while owner.steps < 100:
            owner.steps += 1
            for slot in slots:
                if slot.actions.chunks:
                    slot.actions.chunks["command"] -= 1
                    if not slot.actions.chunks["command"]:
                        slot.actions.chunks.clear()
                if slot.active and deadlines.get(slot.index) == owner.steps:
                    slot.active = False
                    slot.outcome = ("success", "failure")[slot.index]
            yield
        raise AssertionError("finish did not complete")

    owner._iterations.side_effect = ticks
    owner._info.side_effect = lambda: {
        "success": np.array([slot.outcome == "success" for slot in slots]),
        "score": np.array([100 if slot.outcome == "success" else 45 for slot in slots]),
    }

    commands = iter(
        [
            ("reset", {}),
            ("chunk_step", {"actions": [0]}),
            ("observe", {}),
            ("chunk_step", {"actions": [0, 0]}),
            ("finish", {}),
            ("finish", {}),
            ("close", {}),
        ]
    )
    replies = []
    ready = True

    def receive():
        nonlocal ready
        ready = False
        return next(commands)

    def reply(response):
        nonlocal ready
        ready = True
        replies.append(response)

    connection = Mock()
    connection.poll.side_effect = lambda *args: ready
    connection.recv.side_effect = receive
    connection.send.side_effect = reply
    monkeypatch.setattr(session, "SimulationSession", Mock())
    monkeypatch.setattr(environment._parallel_helpers, "SharedReplies", lambda conn, **_: conn)
    monkeypatch.setattr(environment, "RBenchEnvironment", lambda *args, **kwargs: owner)
    _environment_worker(config, "joint_delta", None, connection)

    assert [status for status, _ in replies] == ["ok"] * 7
    first_chunk, second_chunk = replies[1][1], replies[3][1]
    assert not first_chunk[2].any() and not second_chunk[2].any()
    if mode == "offline":
        assert replies[2][1] == first_chunk[0]
        assert second_chunk[0] - first_chunk[0] == 2
    final, repeated = replies[4][1], replies[5][1]
    assert final[0] > second_chunk[0]
    assert final[0] == max(deadlines.values()) == repeated[0]
    assert final[1].tolist() == [1, 0] and repeated[1].tolist() == [0, 0]
    assert final[2].tolist() == [True, True] and not final[3].any()
    assert final[4]["score"].tolist() == [100, 45]
    assert "chunk" not in final[4]
    assert owner.stop_action_source.call_count == 2


@pytest.mark.parametrize("operation", ["observe", "chunk_step"])
@pytest.mark.parametrize("condition", ["fresh", "terminal", "overrun", "no_camera", "offline"])
def test_manual_worker_waits_for_fresh_visual_feedback_without_pausing_ticks(
    monkeypatch, operation, condition
):
    from collections import deque

    from rbench.env import session
    from rbench.runtime.realtime_guard import RealtimeGuard, RealtimeOverrun

    mode = "offline" if condition == "offline" else "realtime"
    config = SimpleNamespace(
        run=SimpleNamespace(mode=mode, control_hz=20),
        environment=SimpleNamespace(simulation=SimpleNamespace(physics_hz=200)),
    )
    slot = SimpleNamespace(
        index=0,
        start_step=0,
        active=True,
        valid=True,
        outcome="running",
        actions=SimpleNamespace(chunks={}),
    )
    owner = Mock(
        slots=[slot],
        steps=0,
        epoch=None,
        agent=None,
        infrastructure_error=None,
        _initialized=False,
        _action_records={},
    )
    owner.renderer = None if condition == "no_camera" else SimpleNamespace(last={"snapshot_s": 0.0})
    guard = RealtimeGuard(lag_warning_s=0.25, image_warning_s=0.25, grace_s=0.25)
    guard.enabled = True
    owner._realtime_guard = guard
    owner.visual_observation_ready.side_effect = lambda: RBenchEnvironment.visual_observation_ready(
        owner
    )
    monkeypatch.setattr(environment.time, "monotonic", lambda: 10.0)
    owner.observe.side_effect = lambda **_: owner.steps
    owner._info.return_value = {"success": np.array([False])}
    owner._reward.return_value = np.array([0.0])

    def submit(actions):
        slot.actions.chunks["sample"] = actions
        return ["sample"], 1

    owner._submit_chunk.side_effect = submit
    owner._invalidate_overrun.side_effect = lambda exc: setattr(
        owner, "infrastructure_error", exc.reason
    )

    def ticks(**_):
        while owner.steps < 8:
            owner.steps += 1
            slot.actions.chunks.clear()
            if owner.steps == 4:
                if condition == "overrun":
                    raise RealtimeOverrun("realtime_image_timeout", 0.501, 0.5)
                if condition == "terminal":
                    slot.active = False
                    slot.outcome = "failure"
                elif owner.renderer is not None:
                    owner.renderer.last = {"snapshot_s": 9.99}
            yield
        raise AssertionError("a fresh observation was never returned")

    owner._iterations.side_effect = ticks
    # An already queued out-of-band reset must not replace a slot while an
    # observation from its original episode is still outstanding.
    reset_steps = []

    def reset():
        reset_steps.append(owner.steps)
        owner._initialized = True

    owner.reset.side_effect = reset
    commands = deque([("reset", {}), (operation, {"actions": [0]}), ("reset", {}), ("close", {})])
    connection = Mock()
    connection.poll.side_effect = lambda *args: bool(commands)
    connection.recv.side_effect = commands.popleft
    monkeypatch.setattr(session, "SimulationSession", Mock())
    monkeypatch.setattr(environment._parallel_helpers, "SharedReplies", lambda conn, **_: conn)
    monkeypatch.setattr(environment, "RBenchEnvironment", lambda *args, **kwargs: owner)
    _environment_worker(config, "joint_delta", None, connection)

    replies = [call.args[0] for call in connection.send.call_args_list]
    assert len(replies) == 4
    if condition == "overrun":
        assert reset_steps == [0]
        assert replies[2][0] == "error"
        assert replies[1] == ("error", "realtime_image_timeout")
        owner.observe.assert_not_called()
        return
    status, result = replies[1]
    assert status == "ok"
    reported_step = result if operation == "observe" else result[0]
    assert replies[2][0] == "ok"
    assert reset_steps[0] == 0 and reset_steps[1] in (reported_step, reported_step + 1)
    if condition in ("fresh", "terminal"):
        assert reported_step == 4
    else:
        assert reported_step < 4
