"""Rendering, recorder handoff and evaluation timing without Isaac or GPU hardware."""

from collections import deque
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from ruabench.core.clock import RealtimeOverrun
from ruabench.env.camera.render import Renderer, RenderWorker, renderer
from ruabench.env.camera.render.client import RenderClient
from ruabench.env.world import IsaacWorld
from ruabench.runner import rollout
from ruabench.runner.interactive import InteractiveBridge, shared_render_device
from ruabench.runner.rollout import RealtimeGuard, RolloutRunner


def frame(i, slot):
    return dict(
        type="frame",
        frame_id=i,
        buffer=slot,
        snapshot_s=1.0 + i / 16,
        finished_s=1.0 + i / 16 + 0.01,
        sim_time_s=i / 16,
    )


def single():
    r = object.__new__(Renderer)
    r.buffers = np.zeros((3, 6, 2, 2, 4), dtype=np.uint8)
    r.shape = r.buffers.shape
    r.depth_buffers = np.zeros(r.shape[:-1], dtype=np.float32)
    r.view_names = ("external", "wrist_left", "wrist_right")
    r.primary_wrist_view = "wrist_right"
    r.last = frame(0, 0)
    r._pending = {}
    r.received = 1
    r.records = None
    r.image_ages_s = []
    r.max_pending_image_age_s = 0.0
    r._parallel = False
    r._frame_recorder = None
    r._publication_blocked = False
    c = object.__new__(RenderClient)
    c.buffers, c.depth_buffers, c.shape = r.buffers, r.depth_buffers, r.shape
    c.is_alive = lambda: True
    c.borrowed, c.received, c.records = 0, 1, None
    c.dump_stack = lambda: None
    c.pending = {}
    r.clients = [c]
    return r


def test_batch_slot_view_pixels_and_invalid_depth():
    r = single()
    r.buffers[0, 5, ..., :3] = [11, 22, 33]
    r.depth_buffers[0, 5] = [[1.5, np.inf], [-1, np.nan]]
    one = r.snapshot_view(1, "wrist")
    batch = r.snapshot_batch("wrist_right")
    for key in ("rgb", "depth", "depth_valid"):
        np.testing.assert_array_equal(one[key], batch[key][1])
    assert one["rgb"][1, 0].tolist() == [11, 22, 33]
    assert one["depth"].shape == (2, 2, 1)
    assert one["depth"][..., 0].tolist() == [[1.5, 0], [0, 0]]
    assert one["depth_valid"][..., 0].tolist() == [[True, False], [False, False]]
    rgba, depth = r.borrow_batch("wrist")
    assert np.shares_memory(rgba, r.buffers)
    assert np.shares_memory(depth, r.depth_buffers)
    assert not np.shares_memory(one["rgb"], rgba)
    assert np.isinf(depth[1, 0, 1])


def test_reset_frame_is_published_to_recorder_once():
    r = single()
    r.sent = r.received
    r.wait_for_frame = lambda timeout: True
    client = r.clients[0]
    client.check_startup = client.verify_priority = lambda: None
    client.send = lambda *args, **kwargs: None
    client.send_command = lambda command: None
    client.has_reply = lambda: True
    client.receive = lambda: frame(1, 1)
    recorded = []
    r.wait_initial([], reset_history=True, on_frame=recorded.append)
    assert recorded == [r.last] and r.last["frame_id"] == 1


def test_recorder_backpressure_and_release_order():
    r = single()
    incoming = deque([frame(1, 1)])
    events = []
    c = r.clients[0]
    c._pipe_ready = lambda: bool(incoming)
    c.connection = NS(recv=incoming.popleft)
    c.pending[1] = r._pending[1] = incoming[0]["snapshot_s"]
    c.send_command = lambda msg: events.append((msg["type"], msg["buffer"]))
    recorder = NS(can_accept=lambda: False, flush_copy=lambda: events.append("flush"))
    r.bind_frame_recorder(recorder)

    def consume(m):
        events.append(("publish", m["frame_id"]))

    r.poll(on_frame=consume)
    assert incoming and not events and r.last["frame_id"] == 0
    recorder.can_accept = lambda: True
    r.poll(on_frame=consume)
    assert events == ["flush", ("release", 0), ("publish", 1)]


@pytest.mark.parametrize(
    "bad", [dict(frame_id=4), dict(snapshot_s=7.0), dict(buffer=0), dict(buffer=8)]
)
def test_bad_reply_cannot_replace_latest(bad):
    r = single()
    c = r.clients[0]
    c._pipe_ready = lambda: True
    c.connection = NS(recv=lambda: frame(1, 1) | bad)
    c.pending[1] = r._pending[1] = frame(1, 1)["snapshot_s"]
    with pytest.raises(RuntimeError):
        r.poll()
    assert r.last["frame_id"] == 0 and list(r._pending) == [1]


def test_out_of_order_completions_publish_in_order():
    p = single()
    p._parallel = True
    a, b = single().clients[0], single().clients[0]
    p.last, p.received = None, 0
    p._pending = {0: 1.0, 1: 1.0625}
    p.active, p.ready, p.idle, p.waiting = {a: 0, b: 1}, {}, deque(), deque()
    for i, w in enumerate((a, b)):
        w.gpu_id = i
        w.buffers[0].fill(10 + i)
        w.depth_buffers[0].fill(20 + i)
        w.borrowed = None
        w.pending = {0: 1.0}
        w.connection = NS(recv=lambda: frame(0, 0))
        w._pipe_ready = lambda: True
    a._pipe_ready = lambda: False
    seen, copies = [], []
    p.bind_frame_recorder(
        NS(can_accept=lambda: True, flush_copy=lambda: copies.append(int(p.frame[0, 0, 0, 0])))
    )

    def take(m):
        seen.append(
            (m["frame_id"], m["snapshot_s"], p.frame[0, 0, 0, 0], p.snapshot_depth(0)[0, 0])
        )

    p.poll(on_frame=take)
    assert not seen and p.last is None
    a._pipe_ready = lambda: True
    p.poll(on_frame=take)
    assert seen == [(0, 1.0, 10, 20), (1, 1.0625, 11, 21)]
    assert copies == [10]


def test_material_change_reaches_other_worker_on_next_frame():
    p = object.__new__(Renderer)
    p._worker_material_styles = {}
    p.visuals = {}

    def color(value):
        return [("/apple", "", {"material_mode": "solid", "color": value})]

    assert p._worker_visuals("a", p._visual_snapshot(color("red"))) == color("red")
    assert p._worker_visuals("b", p._visual_snapshot(color("green"))) == color("green")
    assert p._worker_visuals("a", p._visual_snapshot([])) == color("green")


@pytest.mark.parametrize("outcome", ["recovered", "hard_limit", "sustained_overrun"])
def test_realtime_image_boundaries(monkeypatch, outcome):
    r = single()
    g = RealtimeGuard(lag_warning_s=0.125, image_warning_s=0.125, grace_s=0.25)
    runner = RolloutRunner(NS(renderer=r, _realtime_guard=g))
    g.enabled = True
    r._pending[1] = 1.0

    def check(now):
        monkeypatch.setattr(rollout.time, "monotonic", lambda: now)
        runner.check_image_age()

    check(1.125)
    assert not g.image.intervals
    check(1.1875)
    assert not g.image_ready(r.last, 1.1875)
    if outcome == "recovered":
        r._pending.clear()
        check(1.25)
    else:
        if outcome == "sustained_overrun":
            r._pending[1] = 1.25
        with pytest.raises(RealtimeOverrun):
            check(1.4375)
    assert g.image.intervals[-1]["outcome"] == outcome


@pytest.mark.parametrize("offline,stale", [(True, True), (True, False), (False, True)])
def test_interactive_observation_no_extra_step(offline, stale):
    calls = []
    bridge = InteractiveBridge()
    bridge.camera_calibration["external"] = {}
    renderer = NS(last={"frame_id": 7, "cameras": {"external": {"poses": [[7]]}}})
    run = NS(
        _offline=offline,
        steps=10,
        config=NS(environment=NS(simulation=NS(physics_hz=200))),
        slots=[NS(index=0, active=True, valid=True, outcome=None, actions=None)],
        frame_time=0.025 if stale else 0.05,
        renderer=renderer,
        record_frame=lambda m: None,
        project_capture_visuals=lambda dt: calls.append(("project", dt)),
        policy_observation=lambda slot, now: dict(captured_sim_time_s=run.frame_time),
    )
    renderer.drain = lambda **kw: calls.append(("drain", "on_frame" in kw))

    def submit(t):
        calls.append(("submit", t))
        renderer.last = {"frame_id": 8, "cameras": {"external": {"poses": [[8]]}}}

    run.submit_render_frame = submit

    def sync():
        if renderer.last["frame_id"] == 8:
            run.frame_time = 0.05

    run.sync_render_frame = sync
    obs = bridge.observation(run)
    expected = [("drain", True)] if offline else []
    if offline and stale:
        expected += [("project", 0.005), ("submit", 0.05), ("drain", False)]
    assert calls == expected and run.steps == 10
    cam = obs["cameras"]["external"]
    assert cam["frame_id"] == cam["pose"][0] == (8 if offline and stale else 7)
    assert cam["sim_time_s"] == (0.025 if stale and not offline else 0.05)


@pytest.mark.parametrize("deadline,expected", [(1.125, 0.125), (1.5, 0.25), (1.0, 0.0)])
def test_wait_respects_oldest_frame_and_step_deadline(monkeypatch, deadline, expected):
    r = single()
    r.max_pending = 1
    r._pending[1] = 1.0
    runner = RolloutRunner(NS(renderer=r, _realtime_guard=None))
    runner._image_budget = lambda: 0.25
    runner.poll_renderer = lambda: None
    waits = []

    def wait(duration):
        waits.append(duration)
        r._pending.clear()

    r.wait_for_frame = wait
    monkeypatch.setattr(rollout.time, "monotonic", lambda: 1.0)
    runner.wait_for_render_capacity(deadline)
    assert waits == ([expected] if expected else [])


@pytest.mark.parametrize("use_finish_time,expected", [(True, 0.01), (False, 2.0)])
def test_drain_age_excludes_late_reader_only_in_realtime(monkeypatch, use_finish_time, expected):
    r = single()
    c = r.clients[0]
    monkeypatch.setattr(renderer, "monotonic", lambda: 3.0)
    incoming = deque([frame(0, 1)])
    r._pending[1] = c.pending[0] = 1.0
    r.wait_for_frame = lambda timeout: True
    c._pipe_ready = lambda: bool(incoming)
    c.connection = NS(recv=incoming.popleft)
    c.send_command = lambda cmd: None
    r.drain(use_finish_time=use_finish_time)
    assert r.image_ages_s == pytest.approx([expected])


@pytest.mark.parametrize("child", [True, False])
def test_capture_renders_once_without_stepping_physics(child):
    events = []
    sim = NS(render=lambda: events.append("render"))

    def read(timings, **kwargs):
        events.append("read")
        return "pixels"

    camera = NS(
        camera=object(),
        submission_phase_s=None,
        begin_capture=lambda timings: events.append("begin"),
        read=read,
    )
    if child:
        result = RenderWorker._capture(sim, camera)
    else:
        world = NS(
            sim=sim,
            camera=camera,
            profiled=False,
            _warmup_camera=None,
            _update_wrist_cameras=lambda: events.append("wrists"),
        )
        result = IsaacWorld.capture(world)
    assert result == "pixels"
    assert events == ([] if child else ["wrists"]) + ["begin", "render", "read"]


def test_realtime_guard_rejects_expired_frame_before_publication(monkeypatch):
    r = single()
    c = r.clients[0]
    incoming = deque([frame(1, 1)])
    c._pipe_ready = lambda: bool(incoming)
    c.connection = NS(recv=incoming.popleft)
    c.pending[1] = r._pending[1] = incoming[0]["snapshot_s"]
    guard = RealtimeGuard(lag_warning_s=0.125, image_warning_s=0.125, grace_s=0.25)
    guard.enabled = True
    seen = []
    runner = RolloutRunner(
        NS(renderer=r, _realtime_guard=guard, _offline=False, record_frame=seen.append)
    )
    monkeypatch.setattr(rollout.time, "monotonic", lambda: 2.0)
    with pytest.raises(RealtimeOverrun):
        runner.poll_renderer()
    assert not seen and r.last["frame_id"] == 0 and c.borrowed == 0
    assert r.received == c.received == 1
    assert r._pending == c.pending == {1: incoming[0]["snapshot_s"]}

    # Draining after the guard stops must still publish this reply exactly once.
    c.send_command = Mock()
    r.poll(on_frame=seen.append)
    assert [m["frame_id"] for m in seen] == [1]
    assert r.received == c.received == 2
    assert not r._pending and not c.pending and not incoming
    c.send_command.assert_called_once_with({"type": "release", "buffer": 0})


@pytest.mark.parametrize(
    "replicas,grace,expected", [(0, 0.0, 4), (2, 0.0, 2), (0, 0.25, 6), (2, 0.25, 6)]
)
def test_render_capacity_matches_image_budget(replicas, grace, expected):
    guard = RealtimeGuard(lag_warning_s=0.25, image_warning_s=0.3125, grace_s=grace)
    settings = NS(camera=NS(frequency_hz=8), rendering={"render_pool": list(range(replicas))})
    runner = RolloutRunner(NS(config=NS(environment=settings), _realtime_guard=guard))
    runner._image_budget = lambda: guard.soft_image_s
    assert runner.render_capacity() == expected


@pytest.mark.parametrize("index", [-1, 2])
def test_invalid_environment_index_cannot_cross_into_another_view(index):
    renderer = single()
    for read in (renderer.snapshot, renderer.snapshot_depth, renderer.snapshot_view):
        with pytest.raises(IndexError, match="environment index"):
            read(index, "wrist_left")


def test_shared_render_device_uses_physical_identity_even_with_empty_queue():
    roles = {"planner": {"cuda_uuid": "GPU-a"}, "renderer": {"cuda_uuid": "GPU-a"}}
    run = NS(config=NS(run=NS(mode="realtime")), renderer=single(), device_roles=roles)
    assert run.renderer.oldest_pending_s is None
    assert shared_render_device(run) == "GPU-a"
    roles["renderer"]["cuda_uuid"] = "GPU-b"
    assert shared_render_device(run) is None
    roles["renderer"]["cuda_uuid"] = "GPU-a"
    run.config.run.mode = "offline"
    assert shared_render_device(run) is None
    run.config.run.mode = "realtime"
    run.renderer.view_names = ("external", "wrist")
    assert shared_render_device(run) is None
