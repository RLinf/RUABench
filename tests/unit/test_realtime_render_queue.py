from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from rbench.env import camera
from rbench.env.render_pool import RenderPool
from rbench.runtime.realtime_guard import RealtimeGuard, RealtimeOverrun


def _guard():
    guard = RealtimeGuard(lag_warning_s=0.25, image_warning_s=0.25, grace_s=0.25)
    guard.enabled = True
    return guard


@pytest.mark.parametrize("renderer_class", [camera.RenderProcess, RenderPool])
@pytest.mark.parametrize(
    ("tick_deadline_s", "ready_at_s", "expected_reason"),
    [
        (0.3, 0.27, None),
        (0.3, 0.51, "realtime_image_timeout"),
        (-0.2, 0.45, "realtime_clock_overrun"),
    ],
)
def test_full_realtime_queue_waits_for_capacity_within_both_budgets(
    monkeypatch, renderer_class, tick_deadline_s, ready_at_s, expected_reason
):
    now = 0.23
    delivered = []
    wait_durations = []
    renderer = object.__new__(renderer_class)
    renderer.pending = {9: 0.0}
    renderer.max_pending = 1
    renderer.max_pending_image_age_s = 0.0
    renderer.realtime_guard = _guard()
    renderer._dump_worker_stack = lambda: None
    monkeypatch.setattr(camera, "monotonic", lambda: now)

    def poll(*, on_frame):
        renderer.check_image_age(check_age=True, measure_age=True)
        if now >= ready_at_s and renderer.pending:
            on_frame(next(iter(renderer.pending)))
            renderer.pending.clear()
            renderer.check_image_age(check_age=True, measure_age=True)

    def wait_for_frame(timeout):
        nonlocal now
        wait_durations.append(timeout)
        now = min(now + timeout, ready_at_s)

    renderer.poll = poll
    renderer.wait_for_frame = wait_for_frame
    if expected_reason is not None:
        with pytest.raises(RealtimeOverrun) as exc:
            renderer._wait_for_capacity(tick_deadline_s, delivered.append)
        assert exc.value.reason == expected_reason
        assert delivered == []
        assert renderer.pending == {9: 0.0}
        return

    renderer._wait_for_capacity(tick_deadline_s, delivered.append)
    assert delivered == [9]
    assert now == pytest.approx(0.27)
    assert 0.0 < wait_durations[0] < 0.021
    image = renderer.realtime_guard.report(0.0, now)["image"]
    assert image["peak_s"] == pytest.approx(0.27)
    [incident] = image["incidents"]
    assert incident["duration_s"] == pytest.approx(0.02)
    assert incident["outcome"] == "recovered"


def _render_process(packets):
    renderer = object.__new__(camera.RenderProcess)
    renderer.pending = {0: 0.0, 1: 0.05}
    renderer.max_pending_image_age_s = 0.0
    renderer.image_ages_s = []
    renderer.realtime_guard = _guard()
    renderer._dump_worker_stack = lambda: None
    messages = deque(packets)
    renderer.connection = SimpleNamespace(recv=messages.popleft)
    renderer._pipe_ready = lambda: bool(messages)
    renderer.is_alive = lambda: True
    renderer.last = None
    renderer.sent = 2
    renderer.received = 0
    renderer.records = None
    renderer.shape = (3, 4, 1, 1, 4)
    renderer.view_names = ("external", "wrist")
    renderer.buffers = np.arange(np.prod(renderer.shape), dtype=np.uint8).reshape(renderer.shape)
    renderer.send_command = lambda message: None
    return renderer


def _packet(frame_id, snapshot_s, buffer):
    return {
        "type": "frame",
        "frame_id": frame_id,
        "snapshot_s": snapshot_s,
        "buffer": buffer,
    }


def test_short_image_overrun_keeps_both_views_and_environments_in_order(monkeypatch):
    monkeypatch.setattr(camera, "monotonic", lambda: 0.27)
    renderer = _render_process([_packet(0, 0.0, 0), _packet(1, 0.05, 1)])
    captured = []

    def record(packet):
        captured.append((packet["frame_id"], renderer.rgba_frames.copy()))

    renderer.poll(on_frame=record)

    assert [frame_id for frame_id, _ in captured] == [0, 1]
    for frame_id, frame in captured:
        assert frame.shape[:3] == (4, 1, 1)
        np.testing.assert_array_equal(frame, renderer.buffers[frame_id])
    assert not renderer.pending
    assert renderer.realtime_guard.image.started_s is None
    assert renderer.max_pending_image_age_s == pytest.approx(0.27)


def test_corrupt_reply_is_not_recoverable_even_when_a_frame_is_late(monkeypatch):
    monkeypatch.setattr(camera, "monotonic", lambda: 0.27)
    renderer = _render_process([_packet(1, 0.05, 1)])

    with pytest.raises(RuntimeError, match="out of order") as exc:
        renderer.poll()

    assert not isinstance(exc.value, RealtimeOverrun)
    assert renderer.received == 0
    assert renderer.pending == {0: 0.0, 1: 0.05}


def test_untimed_terminal_drain_does_not_inflate_timed_image_peak(monkeypatch):
    monkeypatch.setattr(camera, "monotonic", lambda: 2.0)
    renderer = _render_process([_packet(0, 0.0, 0), _packet(1, 0.05, 1)])

    renderer.poll(check_age=False)

    assert renderer.received == 2
    assert renderer.max_pending_image_age_s == 0.0
    assert renderer.realtime_guard.image.intervals == []
