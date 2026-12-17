"""Opt-in lossless planner packets and wall-clock diagnostics, not task timing."""

import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path


class PlannerTrace:
    def __init__(self, root, channel):
        self.root = Path(root)
        self.channel = channel
        self.folder = self.root / channel
        self.folder.mkdir(parents=True, exist_ok=False)
        self.lock = threading.Lock()

    def event(self, stage, **fields):
        row = {
            "stage": stage,
            "wall_monotonic_ns": time.monotonic_ns(),
            "wall_unix_ns": time.time_ns(),
            "pid": os.getpid(),
            **fields,
        }
        with self.lock, (self.root / f"{self.channel}.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def packet(self, stage, wire):
        packet = json.loads(wire)
        identity = packet.get("command_id")
        if identity is None:
            identity = "initialize"
        if not (isinstance(identity, int) or identity == "initialize"):
            raise ValueError("invalid diagnostic command ID")
        path = self.folder / f"{stage}-{identity}.json"
        if path.exists() and packet.get("identity"):
            old_identity = json.loads(path.read_text()).get("identity")
            request = packet["identity"]
            if old_identity != request:
                # A fresh-state replan retains its motion command ID but has
                # a new request identity. Preserve both exact wire packets.
                path = self.folder / (
                    f"{stage}-{identity}-e{int(request['episode_id'])}"
                    f"-r{int(request['request_id'])}.json"
                )
        with path.open("x") as stream:
            stream.write(wire)
        self.event(
            stage,
            command_id=packet.get("command_id"),
            file=str(path),
            sha256=hashlib.sha256(wire.encode()).hexdigest(),
        )


def worker_trace():
    root = os.environ.get("RUABENCH_PLANNER_TRACE_DIR")
    return PlannerTrace(root, "worker") if root else None


@contextmanager
def sdk_timings(trace, planner, command_id, attempt):
    """Observe actual SDK IK/TrajOpt pose calls, restoring even on exceptions."""
    if trace is None:
        yield
        return
    saved = []
    try:
        for label, solver in (("ik", planner.ik_solver), ("trajopt", planner.trajopt_solver)):
            original = solver.solve_pose
            had_override = "solve_pose" in vars(solver)
            saved.append((solver, original, had_override))

            def wrapped(*args, _original=original, _label=label, **kwargs):
                started = time.monotonic_ns()
                trace.event(
                    "sdk_solve_started", command_id=command_id, attempt=attempt, solver=_label
                )
                try:
                    return _original(*args, **kwargs)
                finally:
                    trace.event(
                        "sdk_solve_finished",
                        command_id=command_id,
                        attempt=attempt,
                        solver=_label,
                        solve_wall_s=(time.monotonic_ns() - started) / 1e9,
                    )

            solver.solve_pose = wrapped
        yield
    finally:
        for solver, original, had_override in reversed(saved):
            if had_override:
                solver.solve_pose = original
            else:
                del solver.solve_pose
