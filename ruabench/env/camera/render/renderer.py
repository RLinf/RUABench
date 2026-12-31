"""Dispatch scene snapshots and publish complete RGB-D frames in submission order."""

import json
import math
import os
from collections import deque
from copy import deepcopy
from functools import cached_property
from multiprocessing.connection import wait
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from ruabench.env.camera.config import CameraUtils
from ruabench.env.camera.mounts import CameraMounts
from ruabench.env.camera.render.client import RenderClient
from ruabench.env.camera.render.scene_sync import VisualRevisions


class Renderer:
    """Publish one image stream from one or more independent scene replicas."""

    INITIAL_FRAME_TIMEOUT_S = 300.0

    def __init__(
        self,
        config,
        output,
        paths,
        camera_poses,
        *,
        workers,
        max_pending,
        submission_phase_s=None,
        group_rgbd_views=False,
        high_priority=False,
    ):
        if not workers or max_pending < 1:
            raise ValueError("rendering requires at least one worker and a positive queue capacity")
        self.output = Path(output)
        self._started_monotonic_s = monotonic()
        self.paths = tuple(paths)
        self.max_pending = max_pending
        self._pending = {}
        self.sent = self.received = 0
        self.image_ages_s = []
        self.max_pending_image_age_s = 0.0
        self.last = None
        self.closed = False
        self.cleanup_error = None
        self._frame_recorder = None
        self._publication_blocked = False
        self.view_names = ("external", *CameraMounts.wrist_views(config.camera))
        self.primary_wrist_view = CameraMounts.primary_wrist_view(config.camera)
        self.clients = []
        self._parallel = len(workers) > 1
        self.visual_revisions = None if self._parallel else VisualRevisions()
        self.records = [] if self._parallel and config.simulation.profile_timing else None
        self.waiting = deque()
        self.active = {}
        self.ready = {}
        self.visuals = {}
        self._worker_material_styles = {}
        try:
            for binding, cpus in workers:
                directory = self.output
                if self._parallel:
                    directory = self.output / f"gpu{binding['rtx_gpu_index']}"
                    directory.mkdir()
                    (directory / "stage.usda").symlink_to((self.output / "stage.usda").resolve())
                self.clients.append(
                    RenderClient(
                        config,
                        directory,
                        self.paths,
                        camera_poses,
                        device_binding=binding,
                        worker_cpus=cpus,
                        max_pending=max_pending,
                        submission_phase_s=submission_phase_s,
                        group_rgbd_views=group_rgbd_views,
                        high_priority=high_priority,
                    )
                )
            first = self.clients[0]
            self.worker_pids = [c.pid for c in self.clients]
            self.pid = first.pid
            self.queue_priority = first.queue_priority
            self.idle = deque(self.clients)
            if self._parallel:
                self.cache_snapshot = {"workers": [c.cache_snapshot for c in self.clients]}
                self.buffers = np.empty((1, *first.shape[1:]), dtype=np.uint8)
                self.depth_buffers = (
                    np.empty(self.buffers.shape[:-1], dtype=np.float32)
                    if first.depth_buffers is not None
                    else None
                )
            else:
                # A single client can pipeline directly into its existing ring.
                self.cache_snapshot = first.cache_snapshot
                self.buffers = first.buffers
                self.depth_buffers = first.depth_buffers
        except BaseException:
            for client in self.clients:
                client.close(abort=True)
            raise

    @property
    def oldest_pending_s(self):
        return next(iter(self._pending.values()), None)

    def pending_age(self, now_s):
        oldest = self.oldest_pending_s
        age = 0.0 if oldest is None else now_s - oldest
        self.max_pending_image_age_s = max(self.max_pending_image_age_s, age)
        return age

    @property
    def pending_count(self):
        return len(self._pending)

    @property
    def full(self):
        return len(self._pending) >= self.max_pending

    _MATERIAL_STYLE_KEYS = ("material_mode", "texture_path", "material_filters", "color")

    def _visual_snapshot(self, updates):
        for path, part, fields in updates:
            entry = self.visuals.setdefault((path, part), {})
            if fields.get("material_mode") is not None:
                for style_key in self._MATERIAL_STYLE_KEYS:
                    if style_key not in fields:
                        entry.pop(style_key, None)
            for key, value in fields.items():
                if key == "mesh_colors":
                    existing = entry.get(key)
                    if isinstance(value, np.ndarray) and isinstance(existing, np.ndarray):
                        if (
                            existing.shape == value.shape
                            and existing.dtype == value.dtype
                            and np.array_equal(existing, value)
                        ):
                            continue
                    elif (
                        existing is not None
                        and not isinstance(value, np.ndarray)
                        and not isinstance(existing, np.ndarray)
                        and existing == value
                    ):
                        continue
                entry[key] = deepcopy(value)
        return [(path, part, dict(fields)) for (path, part), fields in self.visuals.items()]

    @staticmethod
    def _material_lineage(path):
        """Yield the target and its parent prim paths, without importing USD in the parent process."""
        while path:
            yield path
            path = path.rpartition("/")[0]

    def _worker_visuals(self, worker, snapshot):
        styles = self._worker_material_styles.setdefault(worker, {})
        filtered = []
        rebound = set()
        ancestors = set()
        for path, part, fields in snapshot:
            if fields.get("material_mode") is None:
                filtered.append((path, part, fields))
                continue
            key = (path, part)
            style = (
                fields.get("material_mode"),
                fields.get("texture_path"),
                fields.get("material_filters"),
                fields.get("color"),
            )
            # A style binds meshes recursively. Replay later overlapping styles in
            # snapshot order even when this worker has seen their values before.
            target = f"{path}/{part}" if part else str(path)
            can_skip = styles.get(key) == style
            if can_skip and rebound:
                can_skip = target not in ancestors and rebound.isdisjoint(
                    self._material_lineage(target)
                )
            if can_skip:
                rest = {k: v for k, v in fields.items() if k not in self._MATERIAL_STYLE_KEYS}
                if rest:
                    filtered.append((path, part, rest))
            else:
                rebound.add(target)
                ancestors.update(self._material_lineage(target))
                styles[key] = deepcopy(style)
                filtered.append((path, part, fields))
        return filtered

    def submit(self, poses, sim_time_s, *, visuals=(), frame_processors=()):
        """Queue a regular capture. The caller decides whether to wait for capacity."""
        if self.full:
            raise RuntimeError(
                f"renderer bounded queue full: {self.pending_count}/{self.max_pending} pending, "
                f"oldest snapshot {monotonic() - self.oldest_pending_s:.3f}s old"
            )
        if len(poses) != len(self.paths):
            raise ValueError("render snapshot does not match body paths")
        snapshot_s = monotonic()
        if self._parallel:
            self.waiting.append(
                (
                    self.sent,
                    poses,
                    sim_time_s,
                    self._visual_snapshot(visuals),
                    deepcopy(frame_processors),
                )
            )
            self._dispatch()
        else:
            self.clients[0].send(
                poses,
                sim_time_s,
                snapshot_s=snapshot_s,
                visuals=visuals,
                frame_processors=frame_processors,
            )
        self._pending[self.sent] = snapshot_s
        self.sent += 1

    def _dispatch(self):
        while self.waiting and self.idle:
            client = self.idle[0]
            frame_id, poses, sim_time_s, visuals, processors = self.waiting[0]
            client.send(
                poses,
                sim_time_s,
                snapshot_s=monotonic(),
                visuals=self._worker_visuals(client, visuals),
                frame_processors=processors,
            )
            self.active[client] = frame_id
            self.idle.popleft()
            self.waiting.popleft()

    def _publish(self, client, message, on_frame, use_finish_time):
        # Protect the currently published buffer until the recorder has copied it.
        if self.last is not None and self._frame_recorder is not None:
            self._frame_recorder.flush_copy()
        index = message["buffer"]
        client.acquire(index)
        captured = self._pending.pop(self.received)
        if self._parallel:
            self.buffers[0] = client.buffers[index]
            if self.depth_buffers is not None:
                self.depth_buffers[0] = client.depth_buffers[index]
            message = dict(
                message,
                frame_id=self.received,
                buffer=0,
                snapshot_s=captured,
                rtx_gpu_index=client.gpu_id,
            )
        self.last = message
        self.received += 1
        if use_finish_time is not None:
            observed = message["finished_s"] if use_finish_time else monotonic()
            self.image_ages_s.append(observed - captured)
        if self.records is not None:
            self.records.append(message)
        if on_frame is not None:
            on_frame(message)

    def poll(self, *, before_publish=None, on_frame=None, use_finish_time=False):
        """Consume available replies. Only publish a contiguous prefix of global frame IDs."""
        self._publication_blocked = False
        if self._parallel:
            for client, frame_id in tuple(self.active.items()):
                if client.has_reply():
                    self.ready[frame_id] = (client, client.receive())
                    del self.active[client]
            while self.received in self.ready and self._can_publish(on_frame):
                if before_publish is not None:
                    before_publish()
                client, message = self.ready.pop(self.received)
                self._publish(client, message, on_frame, use_finish_time)
                self.idle.append(client)
            self._dispatch()
        else:
            client = self.clients[0]
            while client.has_reply() and self._can_publish(on_frame):
                if before_publish is not None:
                    before_publish()
                message = client.receive()
                self._publish(client, message, on_frame, use_finish_time)
        return self.frame

    def dump_worker_stacks(self):
        for client in self.clients:
            if client.pending or not self._parallel:
                client.dump_stack()

    def bind_frame_recorder(self, recorder):
        self._frame_recorder = recorder
        if recorder is not None and hasattr(recorder, "enable_async_copy"):
            recorder.enable_async_copy()

    def _can_publish(self, on_frame):
        self._publication_blocked = (
            on_frame is not None
            and self._frame_recorder is not None
            and not self._frame_recorder.can_accept()
        )
        return not self._publication_blocked

    def wait_for_frame(self, timeout):
        if self._publication_blocked:
            return self._frame_recorder.wait_for_slot(timeout)
        if not self._parallel:
            return self.clients[0].wait(timeout)
        pipes = [client.connection for client in self.clients if client.pending]
        if not pipes:
            sleep(timeout)
            return False
        return bool(wait(pipes, timeout))

    @cached_property
    def _rgb_views(self):
        # Buffer layout is fixed for the renderer's lifetime; reuse borrowed views.
        return tuple(self.buffers[index, ..., :3] for index in range(len(self.buffers)))

    @property
    def frame(self):
        return (
            None
            if self.last is None
            else self._rgb_views[self.last["buffer"]][
                : self.buffers.shape[1] // len(self.view_names)
            ]
        )

    @property
    def wrist_frame(self):
        if self.last is None or len(self.view_names) < 2:
            return None
        count = self.buffers.shape[1] // len(self.view_names)
        start = self.view_names.index(self.view_alias("wrist")) * count
        return self._rgb_views[self.last["buffer"]][start : start + count]

    def view_alias(self, name):
        return (
            getattr(self, "primary_wrist_view", self.view_names[1])
            if name == "wrist" and "wrist" not in self.view_names and len(self.view_names) > 1
            else name
        )

    def _view_row(self, env_index, camera_name):
        count = self.buffers.shape[1] // len(self.view_names)
        if not 0 <= env_index < count:
            raise IndexError("environment index outside the camera batch")
        view_index = self.view_names.index(self.view_alias(camera_name))
        return self.last["buffer"], view_index * count + env_index

    def snapshot_depth(self, env_index, camera_name="external"):
        """Own metric optical-axis depth from the same slot and frame as RGB; infinity means no hit."""
        if self.depth_buffers is None:
            return None
        return self.depth_buffers[self._view_row(env_index, camera_name)].copy()

    @property
    def rgba_frames(self):
        """Borrow view-major RGBA until the next poll; asynchronous consumers must copy it."""
        pixels = self.buffers[self.last["buffer"]].view()
        pixels.flags.writeable = False
        return pixels

    def snapshot(self, env_index, camera_name="external"):
        """Copy one environment's latest shared RGBA frame into an owned RGB image."""
        return CameraUtils.rgb(self.buffers[self._view_row(env_index, camera_name)])

    def snapshot_view(self, env_index, camera_name="external"):
        """Copy one view with the same RGB and valid-depth convention as a batch."""
        row = self._view_row(env_index, camera_name)
        depth = self.depth_buffers[row] if self.depth_buffers is not None else None
        return CameraUtils.observation(self.buffers[row], depth)

    def borrow_batch(self, camera_name="external"):
        """Borrow aligned pixels until the next poll; consumers must finish copying first."""
        count = self.buffers.shape[1] // len(self.view_names)
        start = self.view_names.index(self.view_alias(camera_name)) * count
        index = self.last["buffer"]
        rgba = np.asarray(self.buffers[index, start : start + count])
        depth = (
            np.asarray(self.depth_buffers[index, start : start + count])
            if self.depth_buffers is not None
            else None
        )
        return rgba, depth

    def snapshot_batch(self, camera_name="external"):
        """Own one camera's RGB-D batch without copying each row before stacking."""
        return CameraUtils.observation(*self.borrow_batch(camera_name))

    def drain(self, *, on_frame=None, use_finish_time=True):
        """Finish captured frames before changing episode identities or scene prims."""
        deadline = monotonic() + self.INITIAL_FRAME_TIMEOUT_S
        while self._pending:
            if monotonic() >= deadline:
                raise TimeoutError("renderer did not drain before reset")
            self.wait_for_frame(0.01)
            self.poll(on_frame=on_frame, use_finish_time=use_finish_time)
            if not use_finish_time:
                self.pending_age(monotonic())

    def reload(self, stage_path, changed_paths, paths, *, appearance_root=None):
        if self._pending:
            raise RuntimeError("drain render frames before reloading assets")
        self.paths = tuple(paths)
        self.visuals.clear()
        self._worker_material_styles.clear()
        for client in self.clients:
            client.reload(stage_path, changed_paths, self.paths, appearance_root=appearance_root)
        if not self._parallel:
            self.visual_revisions = VisualRevisions()

    def _initial_frame_deadline(self, now: float) -> float:
        deadline = now + self.INITIAL_FRAME_TIMEOUT_S
        # The collector deadline applies to the first observation, including SDK startup.
        # Later refreshes and resets keep their bounded per-request timeout.
        timeout_raw = os.environ.get("RUABENCH_COLLECTION_STARTUP_TIMEOUT_S")
        if self.received == 0 and timeout_raw:
            started_raw = os.environ.get("RUABENCH_COLLECTION_STARTED_S")
            started_s = None
            if started_raw:
                try:
                    parsed = float(started_raw)
                except ValueError:
                    parsed = None
                if parsed is not None and math.isfinite(parsed):
                    started_s = parsed
            if started_s is None:
                started_s = (
                    self._started_monotonic_s if self._started_monotonic_s is not None else now
                )
            deadline = started_s + float(timeout_raw)
        return deadline

    def wait_initial(
        self,
        poses,
        *,
        warmup=False,
        sim_time_s=0.0,
        visuals=(),
        reset_history=False,
        frame_processors=(),
        on_frame=None,
    ):
        """Wait for a fresh image at startup or while episode time is paused for reset."""
        if self._pending:
            raise RuntimeError("drain render frames before warmup")
        if isinstance(poses, dict):
            reset_paths = set(poses["reset_visual_paths"])
            for states in (self.visuals, *self._worker_material_styles.values()):
                for key in tuple(states):
                    if key[0] in reset_paths:
                        del states[key]
        else:
            reset_paths = set()
        snapshot_s = monotonic()
        updates = self._visual_snapshot(visuals) if self._parallel else visuals
        for client in self.clients:
            client.send(
                poses,
                sim_time_s,
                warmup=warmup,
                reset_history=reset_history,
                snapshot_s=monotonic() if self._parallel else snapshot_s,
                visuals=self._worker_visuals(client, updates) if self._parallel else updates,
                frame_processors=frame_processors,
            )
        if reset_paths and self.visual_revisions is not None:
            self.visual_revisions.forget(reset_paths)
        self._pending[self.sent] = snapshot_s
        self.sent += 1
        deadline = self._initial_frame_deadline(monotonic())
        waiting = set(self.clients)
        first = self.clients[0]
        while waiting:
            if monotonic() >= deadline:
                self.dump_worker_stacks()
                phases = ", ".join(f"GPU {c.gpu_id}: {c.startup_phase()}" for c in waiting)
                raise TimeoutError(f"renderer startup frame timed out ({phases}), see worker.log")
            for client in waiting:
                client.check_startup()
            self.wait_for_frame(0.05)
            for client in tuple(waiting):
                if client.has_reply():
                    message = client.receive()
                    client.verify_priority()
                    if client is first:
                        initial = message
                    else:
                        client.acquire(message["buffer"])
                    waiting.remove(client)
        self._publish(first, initial, on_frame, None)
        self.snapshot(0)
        return self.frame

    def close(self, *, abort=False, on_frame=None):
        if self.closed:
            return
        self.closed = True
        try:
            if not abort:
                if self._parallel:
                    self.drain(on_frame=on_frame)
                else:
                    deadline = monotonic() + 5
                    while self._pending and monotonic() < deadline:
                        self.wait_for_frame(0.01)
                        self.poll(on_frame=on_frame, use_finish_time=True)
                    if self._pending:
                        self.cleanup_error = "renderer did not finish the queued frames"
        except (EOFError, OSError, RuntimeError) as exc:
            self.cleanup_error = str(exc)
            abort = True
        finally:
            for client in self.clients:
                try:
                    client.close(abort=abort)
                except Exception as exc:
                    self.cleanup_error = str(exc)
                if client.cleanup_error:
                    self.cleanup_error = client.cleanup_error
        if not self._parallel:
            return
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
