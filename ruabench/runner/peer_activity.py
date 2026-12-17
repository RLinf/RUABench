"""Coordinate warmup and GPU teardown outside neighboring timed runs on a host."""

from __future__ import annotations

import math
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event


@dataclass
class HostEnd:
    directory: Path
    count: int
    epoch: Path
    deadline: float
    stop: Event

    def all_finished(self) -> bool:
        # A complete wave cannot launch another reader. Only use this mode
        # when the launcher also excludes concurrent or replacement waves.
        names = os.listdir(self.directory)
        warm = {n[5:] for n in names if n.startswith("warm_") and n[5:].isdecimal()}
        done = {n[4:] for n in names if n.startswith("end_") and n[4:].isdecimal()}
        return (
            len(warm) == self.count
            and warm == done
            and "abort" not in names
            and "busy" not in names
        )


def announce_host_end(stop: Event) -> HostEnd | None:
    """Opt in only for a single launch wave with long-running receipt clients."""
    value = os.environ.get("RUABENCH_HOST_END_WAIT_S")
    if not value:
        return None
    started = time.monotonic()
    try:
        limit = float(value)
        root = Path(os.environ.get("RUABENCH_HOST_START_DIR", ""))
        count = int(os.environ.get("RUABENCH_HOST_START_COUNT", "0"))
        epoch = Path(os.environ.get("RUABENCH_EPOCH_BARRIER_DIR", ""))
        # The longest measured task allows 900 s plus the native 35 s post grace.
        if not math.isfinite(limit) or not 0 < limit <= 935 or count < 1:
            raise ValueError("invalid host teardown budget or slot count")
        if not root.is_absolute() or not epoch.is_absolute() or not epoch.is_dir():
            raise ValueError("expected host and card directories")
        if not (root / f"warm_{os.getpid()}").is_file():
            raise ValueError("not part of this wave")
        (root / f"end_{os.getpid()}").touch(exist_ok=False)
        return HostEnd(root, count, epoch, started + limit, stop)
    except (OSError, ValueError) as exc:
        print(
            f"RUABENCH_HOST_END fallback reason={type(exc).__name__}", file=sys.stderr, flush=True
        )
        return None


@contextmanager
def host_activity(*, cleanup: bool, wait_s: float, end: HostEnd | None = None):
    """Use one descriptor per scope. A missed window must not strand the worker."""
    path = os.environ.get("RUABENCH_HOST_ACTIVITY_FILE")
    if not path:
        yield
        return
    started = time.monotonic()
    fd = None
    epoch = None
    phase = "teardown" if cleanup else "pre"
    try:
        try:
            import fcntl

            if not os.path.isabs(path):
                raise ValueError("expected a local absolute file path")
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
            op = fcntl.LOCK_EX if cleanup else fcntl.LOCK_SH
            deadline = started + wait_s
            if cleanup and end is not None:
                # Charge the existing card post barrier against the same budget.
                deadline = end.deadline
            while True:
                try:
                    fcntl.flock(fd, op | fcntl.LOCK_NB)
                    status = "acquired"
                    if cleanup and end is not None and end.all_finished():
                        # No measured reader remains. Retain serialization on each card.
                        os.close(fd)
                        fd = None
                        epoch = end.epoch
                        status = "parallel"
                    break
                except BlockingIOError:
                    stopping = cleanup and end is not None and end.stop.is_set()
                    if stopping:
                        # Shutdown may already be counting down. Drop any extension.
                        deadline = min(deadline, started + wait_s)
                    left = deadline - time.monotonic()
                    if left <= 0:
                        status = "cancelled" if stopping else "busy"
                        break
                    time.sleep(min(0.025, left))
        except (ImportError, OSError, ValueError) as exc:
            status = type(exc).__name__
        print(
            f"RUABENCH_HOST_ACTIVITY {phase} {status} waited_s={time.monotonic() - started:.5f}",
            file=sys.stderr,
            flush=True,
        )
        yield epoch
    finally:
        if fd is not None:
            os.close(fd)


def wait_for_host_start(*, timeout_s: float) -> float | None:
    """Wait for this launch wave's planners, returning the original pre-start deadline."""
    directory = os.environ.get("RUABENCH_HOST_START_DIR")
    count = os.environ.get("RUABENCH_HOST_START_COUNT")
    if directory is None and count is None:
        return None

    started = time.monotonic()
    deadline = started + timeout_s
    status, reason, seen, expected = "busy", "timeout", 0, 0
    try:
        expected = int(count or "0")
        root = Path(directory or "")
        if not root.is_absolute() or expected < 1:
            raise ValueError("expected a host-local wave directory and positive slot count")
        origin = os.environ.get("RUABENCH_COLLECTION_STARTED_S")
        limit = os.environ.get("RUABENCH_COLLECTION_STARTUP_TIMEOUT_S")
        if limit:
            expiry = (float(origin) if origin else started) + float(limit)
            if not math.isfinite(expiry):
                raise ValueError("invalid startup deadline")
            deadline = min(deadline, expiry)

        # This directory belongs to one launch wave. Never write into a GPU's
        # epoch directory: its pre/post evidence must describe that GPU alone.
        marker = root / f"warm_{os.getpid()}"
        marker.touch(exist_ok=False)
        epoch = os.environ.get("RUABENCH_EPOCH_BARRIER_DIR")
        local = Path(epoch) if epoch else None
        while True:
            names = os.listdir(root)
            seen = sum(n.startswith("warm_") and n[5:].isdecimal() for n in names)
            if "abort" in names or "busy" in names:
                reason = "peer"
                break
            if local and ((local / "abort").exists() or any(local.glob("post_*"))):
                reason = "local_abort"
                break
            if time.monotonic() >= deadline:
                break
            if seen >= expected:
                status, reason = "ready", "all"
                break
            # Leave time for the existing local lock and per-card rendezvous.
            left = deadline - time.monotonic() - 15.0
            if left <= 0:
                break
            time.sleep(min(0.025, left))
        if status == "busy" and reason != "peer":
            # A short-budget peer must not start while a longer-budget one
            # keeps waiting for a missing worker in the same launch wave.
            (root / "busy").touch(exist_ok=True)
    except (OSError, ValueError) as exc:
        reason = type(exc).__name__
    print(
        f"RUABENCH_HOST_START {status} reason={reason} slots={seen}/{expected} "
        f"waited_s={time.monotonic() - started:.5f}",
        file=sys.stderr,
        flush=True,
    )
    return deadline
