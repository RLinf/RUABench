"""Ordered publications from render workers on separate devices."""

import math
import os
from collections import deque
from copy import deepcopy
from multiprocessing.connection import wait
from time import monotonic, sleep

import numpy as np

from rbench.env.camera import RenderProcess


class RenderPool(RenderProcess):
    """Use the existing frame read API over a set of independent render workers."""

    _snapshot_timeout_message = "renderer pool snapshot age exceeded its budget"

    def __init__(
        self,
        config,
        output,
        paths,
        camera_poses,
        *,
        max_age_s,
        workers,
        submission_phase_s=None,
        realtime_guard=None,
    ):
        self.output = output
        self.paths = tuple(paths)
        self.max_age_s = max_age_s
        self.realtime_guard = realtime_guard
        self.max_pending = max(1, int(config.camera.frequency_hz * max_age_s))
        if realtime_guard is not None and realtime_guard.grace_s:
            self.max_pending = (
                math.ceil(config.camera.frequency_hz * realtime_guard.hard_image_s) + 1
            )
        self.queue_priority = {"requested": "normal", "effective": "normal", "receipt": None}
        self.workers = []
        self.pending = {}
        self.waiting = deque()
        self.active = {}
        self.ready = {}
        self.visuals = {}
        self.last = None
        self.closed = False
        self.cleanup_error = None
        self.sent = self.received = 0
        self.records = [] if config.simulation.profile_timing else None
        self.image_ages_s = []
        self.max_pending_image_age_s = 0.0
        affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        try:
            for binding, cpus in workers:
                if cpus:
                    if affinity is None:
                        raise ValueError("renderer CPU placement requires sched_setaffinity")
                    os.sched_setaffinity(0, cpus)
                    if os.sched_getaffinity(0) != set(cpus):
                        raise ValueError("renderer CPU placement is outside the allowed CPU set")
                directory = output / f"gpu{binding['rtx_gpu_index']}"
                directory.mkdir()
                (directory / "stage.usda").symlink_to((output / "stage.usda").resolve())
                self.workers.append(
                    RenderProcess(
                        config,
                        directory,
                        paths,
                        camera_poses,
                        max_age_s=max_age_s,
                        device_binding=binding,
                        submission_phase_s=submission_phase_s,
                    )
                )
                if cpus:
                    os.sched_setaffinity(0, affinity)
        except BaseException:
            for worker in self.workers:
                worker.close(abort=True)
            raise
        finally:
            if affinity is not None:
                os.sched_setaffinity(0, affinity)
        first = self.workers[0]
        self.view_names = first.view_names
        self.buffers = np.empty((1, *first.shape[1:]), dtype=np.uint8)
        self.depth_buffers = (
            np.empty(self.buffers.shape[:-1], dtype=np.float32)
            if first.depth_buffers is not None
            else None
        )
        self.cache_snapshot = {"workers": [w.cache_snapshot for w in self.workers]}
        self.pid = first.pid
        self.worker_pids = [w.pid for w in self.workers]
        self.idle = deque(self.workers)

    def _visual_snapshot(self, updates):
        for path, part, fields in updates:
            self.visuals.setdefault((path, part), {}).update(deepcopy(fields))
        return [(path, part, dict(fields)) for (path, part), fields in self.visuals.items()]

    def _publish(self, worker, *, measure_age, on_frame=None):
        frame_id = self.received
        captured = self.pending.pop(frame_id)
        self.buffers[0] = worker.rgba_frames
        if self.depth_buffers is not None:
            self.depth_buffers[0] = worker.depth_buffers[worker.last["buffer"]]
        self.last = dict(
            worker.last,
            frame_id=frame_id,
            buffer=0,
            snapshot_s=captured,
            rtx_gpu_index=worker.gpu_id,
        )
        self.received += 1
        if measure_age:
            self.image_ages_s.append(monotonic() - captured)
        if self.records is not None:
            self.records.append(self.last)
        if on_frame is not None:
            on_frame(self.last)

    def _dispatch(self):
        while self.waiting and self.idle:
            worker = self.idle.popleft()
            frame_id, poses, sim_time_s, visuals, processors = self.waiting.popleft()
            worker.submit(poses, sim_time_s, visuals=visuals, frame_processors=processors)
            self.active[worker] = frame_id

    def submit(
        self,
        poses,
        sim_time_s,
        *,
        warmup=False,
        visuals=(),
        capacity_deadline_s=None,
        on_frame=None,
        reset_history=False,
        frame_processors=(),
    ):
        if warmup or reset_history:
            raise ValueError("warm the render pool through wait_initial")
        if capacity_deadline_s is None and len(self.pending) >= self.max_pending:
            self.poll(on_frame=on_frame)
        self._wait_for_capacity(capacity_deadline_s, on_frame)
        if len(self.pending) >= self.max_pending:
            raise RuntimeError("renderer pool bounded queue full")
        self.pending[self.sent] = monotonic()
        self.waiting.append(
            (
                self.sent,
                poses,
                sim_time_s,
                self._visual_snapshot(visuals),
                deepcopy(frame_processors),
            )
        )
        self.sent += 1
        self._dispatch()

    def poll(self, *, check_age=True, on_frame=None, measure_age=True):
        self._publication_blocked = False
        for worker, frame_id in tuple(self.active.items()):
            worker.poll(check_age=False, measure_age=False)
            if not worker.pending:
                self.ready[frame_id] = worker
                del self.active[worker]
        while self.received in self.ready and self._can_publish(on_frame):
            if self.realtime_guard is not None and check_age:
                self.check_image_age(check_age=True, measure_age=measure_age)
            worker = self.ready.pop(self.received)
            self._publish(worker, measure_age=measure_age, on_frame=on_frame)
            self.idle.append(worker)
        self._dispatch()
        self.check_image_age(check_age=check_age, measure_age=measure_age)
        return self.frame

    def _dump_worker_stack(self):
        for worker in self.active:
            worker._dump_worker_stack()

    def wait_for_frame(self, timeout):
        if self._publication_blocked:
            return super().wait_for_frame(timeout)
        pipes = [worker.connection for worker in self.workers if worker.pending]
        if not pipes:
            sleep(timeout)
            return False
        return bool(wait(pipes, timeout))

    def wait_initial(
        self,
        poses,
        *,
        warmup=False,
        sim_time_s=0.0,
        visuals=(),
        reset_history=False,
        frame_processors=(),
    ):
        if self.pending:
            raise RuntimeError("drain render frames before warmup")
        if isinstance(poses, dict):
            reset_paths = set(poses["reset_visual_paths"])
            for key in tuple(self.visuals):
                if key[0] in reset_paths:
                    del self.visuals[key]
        updates = self._visual_snapshot(visuals)
        self.pending[self.sent] = monotonic()
        self.sent += 1
        for worker in self.workers:
            worker.submit(
                poses,
                sim_time_s,
                warmup=warmup,
                visuals=updates,
                reset_history=reset_history,
                frame_processors=deepcopy(frame_processors),
            )
        deadline = monotonic() + self.INITIAL_FRAME_TIMEOUT_S
        if os.environ.get("RBENCH_COLLECTION_STARTUP_TIMEOUT_S"):
            deadline = float(os.environ["RBENCH_COLLECTION_STARTED_S"]) + float(
                os.environ["RBENCH_COLLECTION_STARTUP_TIMEOUT_S"]
            )
        while any(worker.pending for worker in self.workers):
            if monotonic() >= deadline:
                for worker in self.workers:
                    if worker.pending:
                        worker._dump_worker_stack()
                raise TimeoutError("renderer pool startup frame timed out")
            self.wait_for_frame(0.05)
            for worker in self.workers:
                if worker.pending:
                    worker.poll(check_age=False, measure_age=False)
        self._publish(self.workers[0], measure_age=False)
        self.snapshot(0)
        return self.frame

    def reload(self, stage_path, changed_paths, paths):
        if self.pending:
            raise RuntimeError("drain render frames before reloading assets")
        self.paths = tuple(paths)
        self.visuals.clear()
        for worker in self.workers:
            worker.reload(stage_path, changed_paths, paths)

    def drain(self, *, on_frame=None):
        deadline = monotonic() + self.INITIAL_FRAME_TIMEOUT_S
        while self.pending:
            if monotonic() >= deadline:
                raise TimeoutError("renderer pool did not drain")
            self.wait_for_frame(0.01)
            self.poll(check_age=False, on_frame=on_frame)

    def close(self, *, abort=False, on_frame=None):
        import json

        if self.closed:
            return
        self.closed = True
        if not abort:
            try:
                self.drain(on_frame=on_frame)
            except (RuntimeError, TimeoutError) as exc:
                self.cleanup_error = str(exc)
                abort = True
        for worker in self.workers:
            worker.close(abort=abort)
            if worker.cleanup_error:
                self.cleanup_error = worker.cleanup_error
        data = {
            "renderer_pid": self.pid,
            "replica_pids": self.worker_pids,
            "sent": self.sent,
            "received": self.received,
            "cleanup_error": self.cleanup_error,
            "exitcode": 1 if abort or self.cleanup_error else 0,
            "depth_enabled": self.depth_buffers is not None,
            "depth_units": "m" if self.depth_buffers is not None else None,
        }
        if self.records is not None:
            data["frames"] = self.records
        (self.output / "result.json").write_text(json.dumps(data, indent=2))
