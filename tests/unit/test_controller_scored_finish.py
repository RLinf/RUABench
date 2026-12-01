"""An explicit policy finish stops actions while the owner keeps scoring physics."""

import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from rbench.evaluation.summary import summarize
from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment
from rbench.runtime.interactive import InteractiveBridge, Request
from rbench.task.base import TaskResult, TaskStatus


@pytest.fixture
def run(tmp_path):
    env = object.__new__(RBenchEnvironment)
    actions = SimpleNamespace(cancel=Mock(), chunks={}, error=None, active=None)
    slot = EnvironmentSlot(
        index=0,
        seed=0,
        task=SimpleNamespace(),
        world=None,
        original=None,
        output=tmp_path,
        log=None,
        actions=actions,
        motion=SimpleNamespace(status="idle"),
        state={"robot": {}, "sim_time_s": 0},
    )
    env.slots = [slot]
    env.steps = 0
    env.control_steps = 5
    env.stop = threading.Event()
    env.expert_enabled = False
    env.planner_pool = env.renderer = None
    env.factory = "test_policy:create"
    env.agent = Mock(ready={"initialization_errors": {}})
    env.event = Mock()
    env.config = SimpleNamespace(
        environment=SimpleNamespace(simulation=SimpleNamespace(physics_hz=100))
    )
    return env


def policy_reply(slot, payload):
    return {
        "type": "reply",
        "env_id": slot.index,
        "episode_id": slot.episode_id,
        "request_id": slot.request_id,
        "returned_s": 4.0,
        "inference_started_s": 3.0,
        "trajectory": payload,
    }


def test_policy_stops_once_and_late_reply_cannot_resume(run):
    slot = run.slots[0]
    slot.in_flight = True
    stale = {**policy_reply(slot, {"finish": True}), "request_id": -1}
    done = policy_reply(slot, {"finish": True})
    run.agent.poll.side_effect = [[stale], [done, done]]
    run.receive()
    assert slot.active and slot.in_flight and not slot.action_source_stopped
    run.receive()
    run.request(slot, now=0.01)
    run.stop_action_source(slot)
    assert slot.active and slot.action_source_stopped and not slot.in_flight
    assert slot.pending is None and slot.rejected == 2 and slot.result is None
    slot.actions.cancel.assert_called_once_with(preserve_grip=True)
    run.agent.publish.assert_not_called()


@pytest.mark.parametrize("payload", [{"finish": 1}, {"finish": True, "other": 1}])
def test_malformed_policy_messages_are_not_stop_commands(run, payload):
    slot = run.slots[0]
    slot.in_flight = True
    reply = policy_reply(slot, payload)
    run.agent.poll.return_value = [reply]
    run.receive()
    assert slot.pending is reply and not slot.action_source_stopped
    with pytest.raises(TypeError):
        run.apply_action(slot, slot.pending["trajectory"])


@pytest.mark.parametrize(
    ("finish", "status", "at_step", "outcome", "reason", "score"),
    [
        (True, TaskStatus.SUCCESS, 5, "success", "", 100),
        (True, TaskStatus.FAILURE, 3, "failure", "invalid_placement", 35),
        (True, TaskStatus.RUNNING, 5, "failure", "task_step_budget_exhausted", 35),
        (False, TaskStatus.RUNNING, 5, "timeout", "", 35),
    ],
)
def test_policy_finish_uses_physics_verdict_and_budget(
    run, finish, status, at_step, outcome, reason, score
):
    slot = run.slots[0]
    if finish:
        slot.in_flight = True
        run.agent.poll.return_value = [policy_reply(slot, {"finish": True})]
        run.receive()
        run.agent.poll.return_value = []
    else:
        run.agent = None
    slot.actions.started = False
    slot.motion.update = Mock()
    run.profiled = False
    run.cancelled = set()
    run.dataset_recorder = None
    run.config.run = SimpleNamespace(mode="offline", max_lag_s=1, max_env_steps=5, control_hz=20)
    run.config.environment.camera = SimpleNamespace(frequency_hz=20)
    run._update_controls = Mock()

    def step(dt):
        run.steps += 1
        slot.state["sim_time_s"] = run.steps * dt

    def judge(slot, **kwargs):
        if run.steps == at_step and status != TaskStatus.RUNNING:
            return TaskResult(status, reason, score=35)
        return TaskResult(TaskStatus.RUNNING, score=35)

    run._step_physics = step
    run.snapshot_slot = judge
    for _ in run._iterations():
        pass
    assert (run.steps, slot.active, slot.outcome) == (at_step, False, outcome)
    assert (slot.result.reason, slot.result.score) == (reason, score)
    assert slot.terminal_state["sim_time_s"] == pytest.approx(at_step / 100)
    if finish:
        run.agent.publish.assert_not_called()


def test_replay_keeps_recorded_expert_actions_after_first_success(run):
    slot = run.slots[0]
    slot.actions = None
    slot.motion.cancel = Mock()
    run.agent = None
    run.profiled = False
    run.cancelled = set()
    run.dataset_recorder = None
    run.config.run = SimpleNamespace(mode="offline", max_lag_s=1, max_env_steps=5, control_hz=20)
    run.config.environment.camera = SimpleNamespace(frequency_hz=20)
    run._update_controls = Mock()
    run.replay = SimpleNamespace(
        steps=3, action_source_stopped_step=None, finish_expert_after_success=True, apply=Mock()
    )

    def step(dt):
        run.steps += 1
        slot.state["sim_time_s"] = run.steps * dt

    run._step_physics = step
    run.snapshot_slot = lambda *args, **kwargs: TaskResult(
        TaskStatus.SUCCESS, "finished" if run.steps == 3 else "first_success"
    )
    list(run._iterations())

    assert run.replay.apply.call_args_list == [call(i, slot.world) for i in range(3)]
    assert run.steps == 3
    assert (slot.outcome, slot.result.reason, slot.result.score) == ("success", "finished", 100)


def test_same_physics_step_success_precedes_action_error_finalization(run, monkeypatch):
    slot = run.slots[0]
    run.agent = None
    run.receive = Mock()
    run._wait_offline_inputs = Mock()
    run.command_bridge = SimpleNamespace(prepare=Mock())
    run.profiled = False
    run.cancelled = set()
    run.dataset_recorder = None
    run.config.run = SimpleNamespace(mode="offline", max_lag_s=1, max_env_steps=5, control_hz=20)
    run.config.environment.camera = SimpleNamespace(frequency_hz=20)
    run._update_controls = Mock()
    slot.actions.started = False
    slot.actions.active = object()
    slot.motion.update = Mock()

    def step(dt):
        run.steps += 1
        slot.state["sim_time_s"] = run.steps * dt

    def update(state, *, control_boundary):
        if not control_boundary:
            slot.actions.error = "action update failed after physics"

    run._step_physics = step
    run.snapshot_slot = Mock(return_value=TaskResult(TaskStatus.SUCCESS))
    slot.actions.update = update
    wall_clock = count(100.0, 0.001)
    monkeypatch.setattr("rbench.runtime.environment.time.monotonic", lambda: next(wall_clock))
    for _ in run._iterations():
        pass
    assert run.steps == 1
    assert not slot.active and slot.valid and slot.result.score == 100
    record = slot.metrics.record(
        episode_id=slot.episode_id,
        task="C-TR-01",
        scene="warehouse",
        seed=0,
        method="test",
        controller="interactive",
        instruction="Place the parcel.",
        budget={"mode": "offline"},
        result=slot.result,
        outcome=slot.outcome,
        valid=slot.valid,
        infrastructure_error=None,
        observed=next(wall_clock),
    )
    timing = record["timing"]
    assert timing["success_s"] <= timing["stop_s"] <= timing["run_s"]
    trial = {k: record[k] for k in ("method", "trial_id", "task", "scene", "seed")}
    assert summarize([trial], [record])["tasks"][0]["successes"] == 1


def prepare_bridge(run):
    bridge = InteractiveBridge()
    run.command_bridge = bridge
    run._episode_metrics = lambda slot, outcome: {"run_id": slot.episode_id, "stop_reason": outcome}
    run.receive = lambda: bridge.service(run)
    run.renderer = SimpleNamespace(last={"frame_id": 3})
    run.policy_observation = lambda slot, now: {
        "episode_id": slot.episode_id,
        "sim_time_s": now,
        "robot_state": {},
    }
    return bridge


@pytest.mark.parametrize(
    ("status", "points"), [(TaskStatus.FAILURE, 35), (TaskStatus.SUCCESS, 100)]
)
def test_interactive_finish_releases_offline_clock_and_returns_terminal_score(run, status, points):
    bridge = prepare_bridge(run)
    slot = run.slots[0]
    with ThreadPoolExecutor() as clients:
        final = clients.submit(bridge.call, "finish", timeout_s=2)
        try:
            assert bridge.started.wait(1)
            # This authentic offline wait must return before the next physics tick.
            run._wait_offline_inputs()
            assert slot.action_source_stopped and slot.active and not final.done()
            assert (
                not {"score", "score_breakdown", "subtasks"}
                & bridge.motion_state(run)["status"].keys()
            )
            attempt = Request("execute", {"episode_id": slot.episode_id, "actions": []})
            bridge.requests.put_nowait(attempt)
            bridge.service(run)
            assert isinstance(attempt.error, ValueError)
            assert str(attempt.error) == "action source stopped"
            run.steps = 17
            slot.result = TaskResult(
                status, metrics={"score_grasp": 35, "subtask_grasp": True, "target_id": 3}, score=35
            )
            slot.active, slot.outcome = False, str(status)
        finally:
            bridge.finish(run)
        obs = final.result(timeout=1)
    assert obs["sim_time_s"] == 0.17
    assert obs["status"]["score"] == points
    assert obs["evaluation"] == {"run_id": slot.episode_id, "stop_reason": str(status)}
    assert obs["status"]["score_breakdown"] == {"score_grasp": 35}
    assert obs["status"]["subtasks"] == {"subtask_grasp": True}
    assert bridge.call("finish") == obs
    assert bridge.call("motion_state")["status"] == obs["status"]
    slot.actions.cancel.assert_called_once_with(preserve_grip=True)


def test_interactive_abort_releases_a_waiting_finish_without_a_verdict(run):
    bridge = prepare_bridge(run)
    with ThreadPoolExecutor() as clients:
        final = clients.submit(bridge.call, "finish", timeout_s=2)
        assert bridge.started.wait(1)
        bridge.service(run)
        bridge.close("client disconnected")
        with pytest.raises(RuntimeError, match="closed before the task verdict"):
            final.result(timeout=1)
    bridge.service(run)
    assert run.stop.is_set()


@pytest.mark.parametrize("routed", [False, True])
def test_partial_initialization_only_excludes_the_unavailable_slot(run, routed):
    from dataclasses import replace

    from rbench.evaluation.validation import validate_episode

    failed = run.slots[0]
    healthy = replace(failed, index=1, metrics=type(failed.metrics)())
    run.slots.append(healthy)
    run.epoch, run._manual = None, False
    run.agent.ready["initialization_errors"] = {0: "missing checkpoint"}
    if routed:
        worker, run.agent = run.agent, None
        run._policy_router = SimpleNamespace(start=lambda: worker)
    run._finish_unavailable_agents()
    assert failed.outcome == "infrastructure_invalid" and not failed.valid
    assert failed.infrastructure_error == "policy initialization: missing checkpoint"
    assert healthy.active and healthy.valid
    record = failed.metrics.record(
        episode_id="startup",
        task="t",
        scene="s",
        seed=0,
        method="agent",
        controller="policy",
        instruction="t",
        budget={},
        result=None,
        outcome=failed.outcome,
        valid=failed.valid,
        infrastructure_error=failed.infrastructure_error,
        observed=10,
    )
    assert record["status"] == "infra_invalid"
    assert record["timing"]["tail_s"] is None
    validate_episode(record)


@pytest.mark.parametrize("stop_group", [False, True])
@pytest.mark.parametrize("policy_failure", [False, True])
def test_interactive_client_error_keeps_its_cause(run, tmp_path, policy_failure, stop_group):
    from rbench.runtime.policy_client import InteractivePolicyClient, PolicyFailure

    slot = run.slots[0]
    run.epoch, run._manual = None, False
    bridge = InteractiveBridge()
    bridge.stop_group_on_close = stop_group
    bridge.get_metadata = Mock(return_value={})
    bridge.observation = Mock(return_value={})
    client = InteractivePolicyClient(bridge, "test:policy", tmp_path, worker=Mock())
    error = PolicyFailure("invalid prediction") if policy_failure else OSError("worker unavailable")
    client.evaluate = Mock(side_effect=error)
    client._run()
    bridge.service(run)
    assert not slot.active and not slot.valid
    assert slot.metrics.method_failure is policy_failure
    assert run.stop.is_set() is stop_group
    assert slot.outcome == ("agent_error" if policy_failure else "infrastructure_invalid")
    assert slot.infrastructure_error == (None if policy_failure else str(error))


@pytest.mark.parametrize("video_delay", [0, 4])
@pytest.mark.parametrize("interactive", [False, True])
def test_planner_tail_uses_receipt_across_video_cleanup(run, monkeypatch, video_delay, interactive):
    import io

    from rbench.motion import curobo
    from rbench.runtime import environment

    slot = run.slots[0]
    clock = [10.0]
    monkeypatch.setattr(environment.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(curobo, "monotonic", lambda: clock[0])
    planner = curobo.ProcessPlanner({}, {}, slot.output)
    planner._submit_with_receipt({"command_id": 7})
    if interactive:
        from rbench.runtime.interactive import InteractiveBridgeGroup

        run.command_bridge = InteractiveBridgeGroup(2)
        bridge = run.command_bridge.select(slot.index)
        bridge.path_planner = SimpleNamespace(worker=planner)
        bridge.pending = Request("plan_path", {})
    else:
        slot.motion.planner, slot.motion.status = planner, "planning"
    slot.metrics.start = 9
    slot.log = Mock()
    run.epoch, run._manual, run._closed = 9, False, False
    run.infrastructure_error = run.resource_meter = run.agent = None
    run.planner_pool = Mock()
    run.finish_slot(slot, "timeout")

    def timing():
        return slot.metrics.record(
            episode_id="e",
            task="t",
            scene="s",
            seed=0,
            method="expert",
            controller="expert",
            instruction="t",
            budget={},
            result=TaskResult(TaskStatus.FAILURE),
            outcome="timeout",
            valid=True,
            infrastructure_error=None,
            observed=clock[0],
        )["timing"]

    assert timing()["tail_s"] is None
    clock[0] += 1
    planner.process = SimpleNamespace(stdout=io.StringIO('RBENCH_REPLY {"command_id":7}\n'))
    planner._read()
    run.video_writer = object()

    def close_video(resource):
        clock[0] += video_delay

    run.session = SimpleNamespace(close_one=close_video)
    assert run._cleanup() == []
    assert timing()["tail_s"] == 1 and timing()["run_s"] == 2


def test_offline_invalid_chunk_only_fails_its_slot(run):
    from dataclasses import replace

    bad = run.slots[0]
    healthy = replace(bad, index=1, metrics=type(bad.metrics)(), actions=None)
    run.slots.append(healthy)
    run.epoch, run._manual = None, False
    run.agent = None
    bad.actions.chunks = ["bad"]
    bad.actions.update = Mock()
    bad.actions.error = "invalid action"
    run._wait_offline_inputs()
    assert bad.outcome == "agent_invalid_action" and bad.metrics.method_failure
    assert healthy.active and healthy.valid and not healthy.metrics.method_failure
