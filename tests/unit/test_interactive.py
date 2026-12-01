"""Client waits must not gate physics or rewrite a stale action target."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from rbench.runtime.interactive import InteractiveBridge


def test_depth_cli_is_opt_in_and_preserves_explicit_disable():
    from rbench.cli import cli_overrides, episode_parser

    parser = episode_parser()
    for arguments, expected in (([], None), (["--depth"], True), (["--no-depth"], False)):
        values = vars(parser.parse_args(["--task", "C-TR-01", *arguments]))
        override = cli_overrides(values, physics_hz=200)["camera"]
        if expected is None:
            assert "depth" not in override
        else:
            assert override["depth"] is expected


class MovingRun:
    def __init__(self):
        self.steps = 0
        self.stop = threading.Event()
        self.events = []
        self.config = SimpleNamespace(
            environment=SimpleNamespace(simulation=SimpleNamespace(physics_hz=200))
        )
        self.renderer = SimpleNamespace(last={"frame_id": 0})
        self.received = None
        self.complete_at = None
        self.finish_at = None
        actions = SimpleNamespace(ready_for_observation=True, error=None, accept_chunk=self.accept)
        self.slots = [
            SimpleNamespace(
                active=True,
                valid=True,
                outcome=None,
                episode_id="one",
                actions=actions,
                state={"sim_time_s": 0},
                world_state={},
            )
        ]

        self.slots[0].metrics = SimpleNamespace(start=time.monotonic())

    def accept(self, payload, state, *, chunk_id):
        self.received = payload
        self.slots[0].actions.ready_for_observation = False
        self.complete_at = self.steps + 20

    def policy_observation(self, slot, now):
        return {
            "frame": np.full((4, 4, 3), self.steps % 255, dtype=np.uint8),
            "episode_id": slot.episode_id,
            "sim_time_s": now,
            "captured_sim_time_s": now,
        }

    def event(self, slot, **values):
        self.events.append(values)

    def _episode_metrics(self, slot, outcome):
        return {"stop_reason": outcome}

    def finish_slot(self, slot, outcome):
        slot.active = False
        slot.outcome = outcome

    def stop_action_source(self, slot):
        slot.action_source_stopped = True
        self.finish_at = self.steps + 5

    def tick(self, bridge):
        self.steps += 1
        self.renderer.last["frame_id"] = self.steps
        self.slots[0].state["sim_time_s"] = self.steps / 200
        if self.complete_at and self.steps >= self.complete_at:
            self.slots[0].actions.ready_for_observation = True
        if self.steps == self.finish_at:
            self.finish_slot(self.slots[0], "failure")
        bridge.service(self)


@pytest.fixture
def running():
    run, bridge = MovingRun(), InteractiveBridge()

    def physics():
        while not run.stop.wait(0.005):
            run.tick(bridge)

    thread = threading.Thread(target=physics)
    thread.start()
    try:
        yield run, bridge
    finally:
        run.stop.set()
        thread.join(2)
        bridge.finish(run)


def test_observations_advance_without_client_requests(running):
    run, bridge = running
    first = bridge.call("observe")
    original = first["frame"].copy()
    time.sleep(0.1)
    second = bridge.call("observe")
    assert second["captured_sim_time_s"] > first["captured_sim_time_s"] + 0.04
    assert second["frame_id"] > first["frame_id"]
    assert not np.array_equal(first["frame"], second["frame"])
    assert np.array_equal(first["frame"], original)
    assert run.received is None


def test_public_terminal_status_retains_action_rejection(running):
    run, bridge = running
    slot = run.slots[0]
    slot.actions.error = "IK target has no accepted solution"
    slot.active, slot.valid, slot.outcome = False, False, "agent_invalid_action"
    status = bridge.call("observe")["status"]
    assert status["action_error"] == slot.actions.error
    assert not status["valid"] and not status["success"]


def test_calibration_uses_capture_time_pose_even_without_wrist():
    run, bridge = MovingRun(), InteractiveBridge()
    camera = SimpleNamespace(
        width=640,
        height=480,
        depth=True,
        view="agent",
        wrist=SimpleNamespace(vertical_fov_degrees=90.0),
    )
    run.config.environment.camera = camera
    run.config.task_id = "test"
    run.config.run = SimpleNamespace(control_hz=25)
    run.renderer.view_names = ["external"]
    run.renderer.last["cameras"] = {"external": {"poses": [[1, 2, 3, 1, 0, 0, 0]]}}
    slot = run.slots[0]
    slot.index, slot.seed, slot.task = 0, 0, SimpleNamespace(instruction="test")
    slot.world = SimpleNamespace(
        camera=SimpleNamespace(camera_pose=lambda view: {"vertical_fov_degrees": 90.0}),
        robot=SimpleNamespace(
            robot_id="arm",
            joint_names=[],
            gripper_max_width_m=0.08,
            description=lambda: {"base_pose": {}},
        ),
    )
    bridge.started.set()
    bridge.prepare(run)
    assert bridge.metadata["difficulty"] == {
        "schema": "rbench.difficulty.v1",
        "preset": "realtime",
        "timing_mode": "realtime",
        "time_scale": 1.0,
    }
    result = bridge.observation(run)
    main = result["cameras"]["external"]
    np.testing.assert_allclose(main["intrinsic_matrix"], [[240, 0, 320], [0, 240, 240], [0, 0, 1]])
    assert main["pose"] == [1, 2, 3, 1, 0, 0, 0]
    assert main["frame_id"] == result["frame_id"]
    assert main["sim_time_s"] == result["captured_sim_time_s"]
    assert main["depth_enabled"]


def test_waiting_for_action_does_not_pause_physics_or_correct_old_target(running):
    run, bridge = running
    first = bridge.call("observe")
    time.sleep(0.05)
    action = {"kind": "ee_abs", "values": [0.4, 0, 0.3, 1, 0, 0, 0]}
    with ThreadPoolExecutor() as pool:
        future = pool.submit(
            bridge.call,
            "execute",
            {
                "actions": [action],
                "episode_id": "one",
                "observed_sim_time_s": first["captured_sim_time_s"],
            },
        )
        time.sleep(0.03)
        assert not future.done()
        before = run.steps
        result = future.result(timeout=2)
    assert run.steps >= before + 5
    assert run.received == {"actions": [action]}
    assert result["sim_time_s"] > first["sim_time_s"]
    assert run.events[0]["observed_sim_time_s"] == first["captured_sim_time_s"]


def test_bad_request_does_not_stop_the_world(running):
    run, bridge = running
    with pytest.raises(ValueError, match="different episode"):
        bridge.call("execute", {"episode_id": "old", "actions": [{}]})
    assert bridge.call("observe")["status"]["active"]
    assert run.received is None


def test_motion_feedback_does_not_capture_images_or_expose_objects(running):
    run, bridge = running
    slot = run.slots[0]
    slot.state["robot"] = {"hand_position": [0.4, 0, 1.0]}
    slot.state["entities"] = {"hidden_target": [0, 0, 0]}
    first = bridge.call("motion_state")
    assert set(first) == {"env_id", "episode_id", "sim_time_s", "robot_state", "status"}
    action = {"kind": "ee_abs", "values": [0.4, 0, 0.3, 1, 0, 0, 0]}
    result = bridge.call(
        "execute", {"episode_id": "one", "actions": [action], "feedback_only": True}
    )
    assert set(result) == set(first)
    assert result["sim_time_s"] > first["sim_time_s"]
    assert run.received == {"actions": [action]}


def test_finish_reports_native_failure_not_agent_success(running):
    run, bridge = running
    run.finish_slot(run.slots[0], "failure")
    result = bridge.call("finish")
    assert not result["status"]["success"]
    assert result["status"]["outcome"] == "failure"


@pytest.mark.parametrize(
    ("options", "ack_timeout", "verdict_timeout"),
    [({}, 120.0, None), ({"timeout_s": None}, 120.0, None), ({"timeout_s": 5.0}, 5.0, 5.0)],
)
def test_finish_waits_separately_for_ack_and_verdict(
    monkeypatch, options, ack_timeout, verdict_timeout
):
    bridge = InteractiveBridge()
    waits = []

    def wait_for_ack(timeout):
        waits.append(("ack", timeout))
        return True

    def queue_request(request):
        monkeypatch.setattr(request.done, "wait", wait_for_ack)

    def wait_for_verdict(timeout):
        waits.append(("verdict", timeout))
        bridge.last_observation = {"status": {"active": False, "outcome": "failure"}}
        return True

    monkeypatch.setattr(bridge.requests, "put_nowait", queue_request)
    monkeypatch.setattr(bridge.closed, "wait", wait_for_verdict)

    assert bridge.call("finish", **options) == bridge.last_observation
    assert waits == [("ack", ack_timeout), ("verdict", verdict_timeout)]


def test_timeout_drops_queued_action_and_disallows_retry():
    bridge = InteractiveBridge()
    with pytest.raises(TimeoutError):
        bridge.call("execute", {"actions": [{}]}, timeout_s=0.01)
    run = MovingRun()
    run.tick(bridge)
    assert run.received is None
    assert run.stop.is_set()
    with pytest.raises(RuntimeError, match="closed"):
        bridge.call("execute")


def test_close_releases_waiting_action(running):
    run, bridge = running
    with ThreadPoolExecutor() as pool:
        future = pool.submit(bridge.call, "execute", {"episode_id": "one", "actions": [{}]})
        time.sleep(0.02)
        bridge.close("server stopped")
        with pytest.raises(RuntimeError, match="server stopped"):
            future.result(timeout=2)


def test_interactive_snapshot_populates_controller_state_without_policy_factory():
    from rbench.runtime.parallel import ParallelRun

    run = object.__new__(ParallelRun)
    run.expert_enabled = False
    run.factory = None
    run.command_bridge = InteractiveBridge()
    measured = {
        "sim_time_s": 1.25,
        "robot": {"hand_position": [0.0, 0.0, 1.0]},
        "entities": {},
        "contact_pairs": [],
    }
    slot = SimpleNamespace(
        world=SimpleNamespace(get_state=lambda: measured, namespace="/World/envs/env_0"),
        start_step=0,
        local_contact_pairs={},
        offset=(0, 0, 0),
        task=SimpleNamespace(state_fields=lambda: {}),
        world_state={},
    )
    run.snapshot_slot(slot)
    assert slot.world_state["sim_time_s"] == 1.25
    assert slot.world_state["robot"]["hand_position"] == [0.0, 0.0, 1.0]


def test_recoverable_ik_rejection_returns_error_then_accepts_next_action():
    from rbench.runtime.interactive import Request

    run, bridge = MovingRun(), InteractiveBridge()
    slot = run.slots[0]
    request = Request("execute", {})
    bridge.pending = request
    slot.actions.ready_for_observation = False
    slot.actions.error = "no accepted IK solution"
    slot.actions.error_code = "ik_no_solution"
    assert bridge.recover_action_error(run, slot)
    assert request.done.is_set()
    result = request.result
    assert result["action_result"]["recoverable"]
    assert result["status"]["active"] and result["status"]["valid"]
    assert slot.actions.error is None
    before = bridge.observation(run)
    for _ in range(20):
        run.tick(bridge)
    after = bridge.observation(run)
    assert after["sim_time_s"] > before["sim_time_s"]
    retry = Request("execute", {"episode_id": "one", "actions": []})
    bridge.requests.put_nowait(retry)
    for _ in range(25):
        run.tick(bridge)
    assert retry.done.is_set() and retry.error is None
    assert retry.result["status"]["active"]
    assert retry.result["status"]["action_error"] is None


@pytest.mark.parametrize("code", [None, "worker_crashed"])
def test_unknown_execution_errors_cannot_be_recovered(code):
    from rbench.runtime.interactive import Request

    run, bridge = MovingRun(), InteractiveBridge()
    bridge.pending = Request("execute", {})
    slot = run.slots[0]
    slot.actions.error = "worker failed"
    slot.actions.error_code = code
    assert not bridge.recover_action_error(run, slot)
    assert slot.actions.error == "worker failed"
    assert not bridge.pending.done.is_set()


@pytest.mark.parametrize("bridge_kind", ["none", "recover", "fatal"])
def test_unified_runtime_routes_only_interactive_recoverable_errors(bridge_kind):
    from rbench.runtime.environment import RBenchEnvironment

    run = object.__new__(RBenchEnvironment)
    from rbench.evaluation.native import EpisodeMetrics

    slot = SimpleNamespace(metrics=EpisodeMetrics())
    finished = []
    run.finish_slot = lambda *args: finished.append(args)
    run.command_bridge = (
        None
        if bridge_kind == "none"
        else SimpleNamespace(recover_action_error=lambda owner, current: bridge_kind == "recover")
    )
    run._handle_action_error(slot)
    assert finished == ([] if bridge_kind == "recover" else [(slot, "agent_invalid_action", False)])


def test_offline_owner_waits_for_commands_but_explicit_wait_advances_world():
    from rbench.runtime.environment import RBenchEnvironment

    run, bridge = MovingRun(), InteractiveBridge()
    run.command_bridge = bridge
    run.planner_pool = None
    run.receive = lambda: bridge.service(run)
    slot = run.slots[0]
    slot.motion = SimpleNamespace(status="idle")
    slot.actions.chunks = {}
    slot.in_flight = False
    slot.pending = None

    def physics():
        try:
            while not run.stop.is_set() and slot.active:
                RBenchEnvironment._wait_offline_inputs(run)
                if run.stop.is_set() or not slot.active:
                    break
                run.tick(bridge)
        finally:
            bridge.finish(run)

    thread = threading.Thread(target=physics)
    thread.start()
    try:
        first = bridge.call("observe")
        time.sleep(0.05)
        second = bridge.call("observe")
        assert first["sim_time_s"] == second["sim_time_s"] == 0
        advanced = bridge.call("wait", {"episode_id": "one", "seconds": 0.05})
        assert advanced["sim_time_s"] == pytest.approx(0.05)
        assert advanced["waited_s"] == pytest.approx(0.05)
        time.sleep(0.04)
        assert bridge.call("observe")["sim_time_s"] == advanced["sim_time_s"]
        final = bridge.call("finish", timeout_s=2)
        assert not final["status"]["active"]
        assert final["status"]["outcome"] == "failure"
        assert final["sim_time_s"] == pytest.approx(0.075)
    finally:
        run.stop.set()
        thread.join(2)
        assert not thread.is_alive()


@pytest.mark.parametrize("ends_early", [False, True])
def test_wait_reports_elapsed_sim_time_from_server_acceptance(ends_early):
    from rbench.runtime.interactive import Request

    run, bridge = MovingRun(), InteractiveBridge()
    assert bridge.observation(run)["sim_time_s"] == 0
    run.steps = 1400
    request = Request("wait", {"episode_id": "one", "seconds": 1})
    bridge.requests.put_nowait(request)
    bridge.service(run)
    run.steps = 1450 if ends_early else 1600
    if ends_early:
        run.finish_slot(run.slots[0], "success")
        bridge.finish(run)
    else:
        bridge.service(run)

    assert request.result["waited_s"] == pytest.approx(0.25 if ends_early else 1.0)


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf"), 31, True])
def test_explicit_wait_rejects_invalid_duration_without_advancing(seconds):
    from rbench.runtime.interactive import Request

    run, bridge = MovingRun(), InteractiveBridge()
    request = Request("wait", {"episode_id": "one", "seconds": seconds})
    bridge.requests.put_nowait(request)
    bridge.service(run)
    assert isinstance(request.error, ValueError)
    assert bridge.pending is None and run.steps == 0


@pytest.mark.parametrize("offline", [False, True])
def test_full_path_planning_obeys_mode_and_does_not_execute_robot(offline):
    from rbench.runtime.environment import RBenchEnvironment

    run, bridge = MovingRun(), InteractiveBridge()
    slot = run.slots[0]
    slot.state["robot"] = {"hand_position": [0.4, 0, 1]}
    slot.motion = SimpleNamespace(status="idle")
    slot.actions.chunks = {}
    slot.in_flight = False
    slot.pending = None
    run.command_bridge, run.planner_pool = bridge, None
    run.receive = lambda: bridge.service(run)
    submitted = []
    ready_at = [0.0]

    def submit(command_id, payload, state):
        submitted.append(payload)
        ready_at[0] = time.monotonic() + 0.08

    bridge.path_planner = SimpleNamespace(
        submit=submit,
        poll=lambda: (
            None if time.monotonic() < ready_at[0] else {"status": "Fail", "error": "unreachable"}
        ),
    )

    def physics():
        while not run.stop.is_set():
            if offline:
                RBenchEnvironment._wait_offline_inputs(run)
            if run.stop.is_set() or not slot.active:
                break
            run.tick(bridge)
            time.sleep(0.002)

    thread = threading.Thread(target=physics)
    thread.start()
    try:
        start = run.steps
        response = bridge.call(
            "plan_path", {"episode_id": "one", "xyz": [5, 0, 1], "quaternion": [1, 0, 0, 0]}
        )
        assert response["plan"]["status"] == "Fail"
        assert response["status"]["active"] and response["status"]["valid"]
        assert len(submitted) == 1 and run.received is None
        assert run.steps == start if offline else run.steps > start + 5
        bridge.call("wait", {"episode_id": "one", "seconds": 0.01})
        assert run.steps > start
    finally:
        run.stop.set()
        thread.join(2)
        bridge.close()
