"""Isolated renderer process and bounded frame publication."""

import copy
import json
import math
import multiprocessing as mp
import os
import pickle
import queue
import shutil
import signal
import sys
from functools import cached_property
from importlib import import_module
from pathlib import Path
from select import select
from time import monotonic

import cv2
import numpy as np
from omegaconf import OmegaConf

from ruabench.core.clock import RealtimeOverrun
from ruabench.core.resources import FrameStorage, simulation_cpu_affinity
from ruabench.core.resources import fd_readiness as _fd_readiness
from ruabench.env.camera import CameraUtils as CameraUtils
from ruabench.env.camera.render.worker import RenderWorker


class RenderProcess(RenderWorker):
    """One bounded visual replica for a batch with ordered frame publication."""

    # Model-changing resets may leave SDK cache cleanup after the frame queue drains.
    SHUTDOWN_TIMEOUT_S = 15

    BUFFER_CAPACITY = 3
    _frame_recorder = None
    _publication_blocked = False
    _snapshot_timeout_message = "renderer snapshot age exceeded its budget"
    realtime_guard = None
    INITIAL_FRAME_TIMEOUT_S = 300.0
    _started_monotonic_s = None

    view_names = ("external",)
    depth_buffers = None

    @staticmethod
    def create_render_session():
        # Only the render worker needs to load the session implementation.
        return import_module("ruabench.env.session").SimulationSession()

    @staticmethod
    def immutable_numeric_rows(vertices):
        from ruabench.env.scene.objects import immutable_numeric_rows

        return immutable_numeric_rows(vertices)

    def _prepare_cache(self, snapshot):
        """Clone a completed SDK cache into this runtime; never update the source snapshot."""
        if snapshot is None:
            return None
        source = Path(snapshot).expanduser().resolve()
        destination = (self.output / "runtime/cache").resolve()
        if source == destination or source in destination.parents or destination in source.parents:
            raise ValueError("render cache snapshot and runtime output must be disjoint")
        started = monotonic()
        shutil.copytree(source, destination, dirs_exist_ok=True)
        return {"source": str(source), "copy_s": monotonic() - started}

    def __init__(
        self,
        config,
        output,
        paths,
        camera_poses,
        *,
        max_age_s,
        device_binding,
        worker_cpus=(),
        high_priority=False,
        submission_phase_s=None,
        group_rgbd_views=False,
        realtime_guard=None,
    ):
        child_config = OmegaConf.to_container(config, resolve=True)
        child_config["simulation"]["device"] = "cpu"
        child_config["rendering"]["submission_phase_s"] = CameraUtils.validate_render_phase(
            submission_phase_s, config.camera.frequency_hz
        )
        child_config["rendering"]["group_rgbd_views"] = group_rgbd_views
        self.gpu_id = child_config["rendering"]["gpu_id"]
        child_config["rendering"]["gpu_id"] = device_binding["rtx_gpu_index"]
        self.output = Path(output)
        self._started_monotonic_s = monotonic()
        self.cache_snapshot = self._prepare_cache(config.rendering.get("cache_snapshot"))
        self.queue_priority = {
            "requested": "high" if high_priority else "normal",
            "effective": None if high_priority else "normal",
            "receipt": None,
        }
        render_environment = self._high_priority_environment(self.output) if high_priority else {}
        threads = os.environ.get("RUABENCH_RENDER_THREADS")
        if threads is not None:
            if not threads.isdecimal() or int(threads) <= 0:
                raise ValueError("RUABENCH_RENDER_THREADS must be a positive integer")
            render_environment.update(
                dict.fromkeys(
                    (
                        "RUABENCH_CPU_THREADS",
                        "PXR_WORK_THREAD_LIMIT",
                        "OMP_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS",
                    ),
                    threads,
                )
            )
        self.paths = tuple(paths)
        self.max_age_s = max_age_s
        self.realtime_guard = realtime_guard
        queue_budget_s = realtime_guard.hard_image_s if realtime_guard is not None else max_age_s
        self.max_pending = max(1, math.ceil(config.camera.frequency_hz * queue_budget_s) + 1)
        self.pending = {}
        self._submitted_mesh_colors = {}
        self._submitted_visual_revs = {}
        self._submitted_obj_revs = {}
        self.image_ages_s = []
        self.max_pending_image_age_s = 0.0
        self.records = [] if config.simulation.profile_timing else None
        self.received = 0
        self.last = None
        self.sent = 0
        self.closed = False
        self.cleanup_error = None
        self.view_names = ("external", *CameraUtils.wrist_views(config.camera))
        self.primary_wrist_view = CameraUtils.primary_wrist_view(config.camera)
        self.shape = (
            self.BUFFER_CAPACITY,
            len(camera_poses) * len(self.view_names),
            config.camera.height,
            config.camera.width,
            4,
        )
        depth = config.camera.get("depth", False)
        files = [("frames.bin", math.prod(self.shape))]
        if depth:
            files.append(("depth.bin", math.prod(self.shape[:-1]) * np.dtype(np.float32).itemsize))
        # Validate the CPU mask before allocating the frame rings or IPC endpoints.
        with simulation_cpu_affinity(worker="render", worker_cpus=worker_cpus):
            self.storage = FrameStorage(self.output, buffers=files)
            self.buffers = np.memmap(
                self.storage.path / "frames.bin", mode="r+", dtype=np.uint8, shape=self.shape
            )
            if depth:
                self.depth_buffers = np.memmap(
                    self.storage.path / "depth.bin",
                    mode="r+",
                    dtype=np.float32,
                    shape=self.shape[:-1],
                )
            ctx = mp.get_context("spawn")
            self.connection, child = ctx.Pipe(duplex=False)
            self._pipe_ready = _fd_readiness(self.connection.fileno()) or self.connection.poll
            self.commands = ctx.Queue(self.max_pending + self.shape[0] + 1)
            self.parent_pid = os.getpid()
            self.process = ctx.Process(
                target=self._run,
                args=(
                    child_config,
                    str(self.output),
                    self.paths,
                    camera_poses,
                    self.shape,
                    child,
                    self.commands,
                    device_binding,
                    render_environment,
                    self.parent_pid,
                ),
                name="RUABenchRenderer",
            )
            try:
                self.process.start()
                self.pid = self.process.pid
                self._exit_ready = _fd_readiness(self.process.sentinel)
            except BaseException:
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join(self.SHUTDOWN_TIMEOUT_S)
                if not self.process.is_alive():
                    self.process.close()
                self.connection.close()
                self.commands.close()
                self.commands = None
                self.buffers = self.depth_buffers = None
                self.storage.close()
                raise
            finally:
                child.close()

    @staticmethod
    def _high_priority_environment(output):
        """Locate the installed layer; only the renderer child receives these settings."""
        root = Path(sys.prefix) / "share/ruabench"
        library = root / "vulkan/libruabench_queue_priority.so"
        manifest = root / "vulkan/implicit_layer.d/VK_LAYER_RUABENCH_queue_priority.json"
        if not library.is_file() or not manifest.is_file():
            raise RuntimeError(
                f"HIGH render layer is not installed in {sys.prefix}. "
                f'Run: "{sys.executable}" -m ruabench.core.native.build --vulkan-layer'
            )
        return {
            "XDG_DATA_HOME": str(root),
            "RUABENCH_QUEUE_PRIORITY_ACTIVE": "1",
            "RUABENCH_RENDER_PRIORITY_STATUS": str(Path(output).resolve() / "render-priority.json"),
        }

    @staticmethod
    def _priority_receipt(output):
        """Verify that the driver accepted HIGH when creating the renderer queues."""

        try:
            status = json.loads((output / "render-priority.json").read_text())
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"HIGH render priority has no Vulkan device receipt; see {output / 'worker.log'}"
            ) from exc
        if (
            status.get("priority") != "high"
            or status.get("result") != 0
            or status.get("queues", 0) < 1
        ):
            raise RuntimeError(
                f"HIGH render priority device creation failed: {status}; see {output / 'worker.log'}"
            )
        return status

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
        reset_visual_paths = ()
        if isinstance(poses, dict):
            reset_visual_paths = tuple(poses["reset_visual_paths"])
            poses = poses["poses"]
        if len(poses) != len(self.paths):
            raise ValueError("render snapshot does not match body paths")
        self._wait_for_capacity(capacity_deadline_s, on_frame)
        if len(self.pending) >= self.max_pending:
            raise RuntimeError(
                f"renderer bounded queue full: {len(self.pending)}/{self.max_pending} pending, "
                f"oldest snapshot {monotonic() - next(iter(self.pending.values())):.3f}s old"
            )
        snapshot = monotonic()
        message = dict(
            type="render",
            frame_id=self.sent,
            sim_time_s=sim_time_s,
            snapshot_s=snapshot,
            poses=poses,
            warmup=warmup,
        )
        if reset_visual_paths:
            message["reset_visual_paths"] = reset_visual_paths
            for rpath in reset_visual_paths:
                self._submitted_obj_revs.pop(rpath, None)
            for key in tuple(self._submitted_mesh_colors):
                if key[0] in reset_visual_paths:
                    del self._submitted_mesh_colors[key]
            for key in tuple(self._submitted_visual_revs):
                if key[0] in reset_visual_paths:
                    del self._submitted_visual_revs[key]
        if visuals:
            visual_updates, mesh_updates = [], {}
            for path, part, fields in visuals:
                payload = dict(fields)
                colors = payload.pop("mesh_colors", None)
                key = (path, part)
                # Only a plain ndarray can borrow this buffer. Subclasses retain the copy path.
                mp_only = payload.get("mesh_points") if len(payload) == 1 else None
                if mp_only.__class__ is np.ndarray and mp_only.dtype.kind == "f":
                    payload = {
                        "mesh_points": mp_only
                        if (not mp_only.flags.writeable and mp_only.dtype == np.float32)
                        else mp_only.astype(np.float32, copy=True)
                    }
                elif (
                    "mesh_points" in payload
                    or "mesh_uvs" in payload
                    or "material_filters" in payload
                ):
                    immutable = {}
                    for name in ("mesh_points", "mesh_uvs"):
                        vertices = payload.get(name)
                        if self.immutable_numeric_rows(vertices):
                            immutable[id(vertices)] = vertices
                    payload = copy.deepcopy(payload, immutable)
                else:
                    for k_val, v_val in list(payload.items()):
                        # Only plain values can use the no-copy path: subclasses
                        # may carry state that the asynchronous queue must snapshot.
                        value_class = v_val.__class__
                        if isinstance(v_val, list) and value_class is list:
                            payload[k_val] = tuple(v_val)
                        elif (
                            v_val is not None
                            and value_class not in (int, float, str, bool, tuple)
                            and not (
                                isinstance(v_val, (np.integer, np.floating, np.bool_))
                                and value_class is v_val.dtype.type
                            )
                        ):
                            payload[k_val] = copy.deepcopy(v_val)
                if colors is not None and colors is not self._submitted_mesh_colors.get(key):
                    mesh_updates[key] = colors
                    payload["mesh_colors"] = colors
                if payload:
                    visual_updates.append((path, part, payload))
            if visual_updates:
                message["visuals"] = visual_updates
        if reset_history:
            message["reset_history"] = True
        if frame_processors:
            message["frame_processors"] = copy.deepcopy(frame_processors)
        try:
            self.send_command(message)
        except (BrokenPipeError, EOFError, OSError) as exc:
            raise RuntimeError("renderer disconnected while submitting a snapshot") from exc
        self.pending[self.sent] = snapshot
        if visuals:
            self._submitted_mesh_colors.update(mesh_updates)
        self.sent += 1

    def _wait_for_capacity(self, tick_deadline_s, on_frame):
        if tick_deadline_s is None:
            return
        guard = self.realtime_guard
        if guard is not None and (not guard.enabled or not guard.grace_s):
            guard = None
        while len(self.pending) >= self.max_pending:
            self.poll(on_frame=on_frame)
            now_s = monotonic()
            if guard is not None:
                guard.check_lag(now_s - tick_deadline_s, now_s)
            if len(self.pending) < self.max_pending:
                break
            oldest_s = next(iter(self.pending.values()))
            if guard is None:
                remaining_s = min(tick_deadline_s, oldest_s + self.max_age_s) - now_s
                if remaining_s <= 0:
                    return
            else:
                remaining_s = min(
                    tick_deadline_s + guard.hard_lag_s - now_s,
                    oldest_s + guard.hard_image_s - now_s,
                    guard.remaining_lag_grace_s(now_s),
                    guard.remaining_image_grace_s(now_s),
                )
                lag_warning_s = tick_deadline_s + guard.soft_lag_s
                image_warning_s = oldest_s + guard.soft_image_s
                if lag_warning_s >= now_s:
                    remaining_s = min(remaining_s, math.nextafter(lag_warning_s, math.inf) - now_s)
                if image_warning_s >= now_s:
                    remaining_s = min(
                        remaining_s, math.nextafter(image_warning_s, math.inf) - now_s
                    )
                # Crossing a strict bound can require one additional clock tick.
                remaining_s = max(remaining_s, math.nextafter(now_s, math.inf) - now_s)
            self.wait_for_frame(remaining_s)

    def send_command(self, message):
        try:
            self.commands.put_nowait(message)
        except queue.Full as exc:
            raise RuntimeError("renderer command queue full") from exc

    def is_alive(self):
        ready = self._exit_ready
        return (ready is not None and not ready()) or self.process.is_alive()

    def _dump_worker_stack(self):
        """Capture a stalled worker even when performance tracing is disabled."""
        try:
            os.kill(self.pid, signal.SIGUSR2)
        except ProcessLookupError:
            pass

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
        if os.name == "posix" and timeout is not None and timeout > 0:
            try:
                # The default POSIX Connection.poll rounds positive waits up
                # to whole milliseconds. Keep this pipe's sub-ms budget.
                return bool(select((self.connection,), (), (), timeout)[0])
            except ValueError:
                # select() can reject a descriptor outside its platform limit.
                pass
        return self.connection.poll(timeout)

    def check_image_age(self, *, check_age, measure_age):
        guard = self.realtime_guard
        if guard is not None and not guard.enabled:
            return
        if not self.pending and not (guard is not None and check_age):
            return
        if not check_age and (not measure_age or guard is not None):
            return
        now_s = monotonic()
        oldest_age_s = now_s - next(iter(self.pending.values())) if self.pending else 0.0
        if measure_age:
            self.max_pending_image_age_s = max(self.max_pending_image_age_s, oldest_age_s)
        if not check_age:
            return
        if guard is not None:
            try:
                guard.check_image(oldest_age_s, now_s)
            except RealtimeOverrun:
                self._dump_worker_stack()
                raise
        elif oldest_age_s > self.max_age_s:
            self._dump_worker_stack()
            raise RuntimeError(self._snapshot_timeout_message)

    def _image_age_s(self, frame, *, check_age):
        # A realtime drain runs outside the episode clock. Count time spent
        # rendering the queued frame, while excluding idle time before the reader drained it.
        observed_s = (
            monotonic() if check_age or self.realtime_guard is None else frame["finished_s"]
        )
        return observed_s - frame["snapshot_s"]

    def poll(self, *, check_age=True, on_frame=None, measure_age=True):
        self._publication_blocked = False
        # Check liveness before reading messages so process-exit notices cannot hide specific errors from exited workers.
        alive = self.is_alive()
        ready = self._pipe_ready
        while ready() and self._can_publish(on_frame):
            try:
                message = self.connection.recv()
            except (EOFError, OSError) as exc:
                raise RuntimeError("renderer disconnected") from exc
            if message.get("type") == "error":
                raise RuntimeError("renderer failed: " + message["error"])
            if message.get("type") != "frame" or message.get("frame_id") not in self.pending:
                raise RuntimeError("renderer returned an unknown or duplicate frame")
            if message["frame_id"] != next(iter(self.pending)):
                raise RuntimeError("renderer returned frames out of order")
            if message.get("snapshot_s") != self.pending[message["frame_id"]]:
                raise RuntimeError("renderer returned mismatched snapshot timestamp")
            index = message.get("buffer")
            if (
                isinstance(index, bool)
                or not isinstance(index, (int, np.integer))
                or not 0 <= index < self.shape[0]
            ):
                raise RuntimeError("renderer returned an invalid buffer")
            if self.realtime_guard is not None and check_age:
                self.check_image_age(check_age=True, measure_age=measure_age)
            if self.last is not None:
                if index == self.last["buffer"]:
                    raise RuntimeError("renderer overwrote a borrowed frame")
                if self._frame_recorder is not None and hasattr(self._frame_recorder, "flush_copy"):
                    self._frame_recorder.flush_copy()
                self.send_command(dict(type="release", buffer=self.last["buffer"]))
            self.pending.pop(message["frame_id"])
            if measure_age:
                self.image_ages_s.append(self._image_age_s(message, check_age=check_age))
            self.last = message
            # Keep archival metadata out of cyclic-GC scans. The current packet
            # stays live for observations; history is decoded after episode timing.
            self.received += 1
            if self.records is not None:
                self.records.append(pickle.dumps(message, protocol=5))
            if on_frame is not None:
                on_frame(message)
        if not alive:
            raise RuntimeError(
                f"renderer exited with code {self.process.exitcode}; see renderer/worker.log"
            )
        self.check_image_age(check_age=check_age, measure_age=measure_age)
        return self.frame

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
        start = self.view_names.index(self._view_alias("wrist")) * count
        return self._rgb_views[self.last["buffer"]][start : start + count]

    def _view_alias(self, name):
        return (
            getattr(self, "primary_wrist_view", self.view_names[1])
            if name == "wrist" and "wrist" not in self.view_names and len(self.view_names) > 1
            else name
        )

    def snapshot_depth(self, env_index, camera_name="external"):
        """Own metric optical-axis depth from the same slot and frame as RGB; infinity means no hit."""
        if self.depth_buffers is None:
            return None
        count = self.buffers.shape[1] // len(self.view_names)
        index = self.view_names.index(self._view_alias(camera_name)) * count + env_index
        return self.depth_buffers[self.last["buffer"], index].copy()

    @property
    def rgba_frames(self):
        """Borrow view-major RGBA until the next poll; asynchronous consumers must copy it."""
        pixels = self.buffers[self.last["buffer"]].view()
        pixels.flags.writeable = False
        return pixels

    def snapshot(self, env_index, camera_name="external"):
        """Copy one environment's latest shared RGBA frame into an owned RGB image."""
        count = self.buffers.shape[1] // len(self.view_names)
        index = self.view_names.index(self._view_alias(camera_name)) * count + env_index
        rgba = self.buffers[self.last["buffer"], index]
        # One row keeps channel packing local; no global OpenCV thread setting changes.
        rgb = cv2.cvtColor(rgba.reshape(1, -1, 4), cv2.COLOR_RGBA2RGB)
        return rgb.reshape(*rgba.shape[:2], 3)

    def borrow_batch(self, camera_name="external"):
        """Borrow aligned pixels until the next poll; consumers must finish copying first."""
        count = self.buffers.shape[1] // len(self.view_names)
        start = self.view_names.index(self._view_alias(camera_name)) * count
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

    def drain(self, *, on_frame=None):
        """Finish captured frames before changing episode identities or scene prims."""
        deadline = monotonic() + self.INITIAL_FRAME_TIMEOUT_S
        while self.pending:
            if monotonic() >= deadline:
                raise TimeoutError("renderer did not drain before reset")
            self.wait_for_frame(0.01)
            self.poll(check_age=False, on_frame=on_frame)

    def reload(self, stage_path, changed_paths, paths, *, appearance_root=None):
        """Update selected USD roots in the existing visual replica."""
        if self.pending:
            raise RuntimeError("drain renderer frames before reloading assets")
        self.paths = tuple(paths)
        self.send_command(
            dict(
                type="reload",
                stage_path=str(stage_path),
                changed_paths=sorted(changed_paths),
                paths=self.paths,
                **({"appearance_root": appearance_root} if appearance_root is not None else {}),
            )
        )
        self._submitted_mesh_colors.clear()
        self._submitted_visual_revs.clear()
        self._submitted_obj_revs.clear()

    def supports_incremental_visuals(self):
        return hasattr(self, "_submitted_obj_revs")

    def record_visual_revisions(self, obj_revs, part_revs):
        if hasattr(self, "_submitted_obj_revs"):
            self._submitted_obj_revs.update(obj_revs)
            self._submitted_visual_revs.update(part_revs)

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
    ):
        """Wait for a fresh image at startup or while episode time is paused for reset."""
        self.submit(
            poses,
            sim_time_s,
            warmup=warmup,
            visuals=visuals,
            reset_history=reset_history,
            frame_processors=frame_processors,
        )
        deadline = self._initial_frame_deadline(monotonic())
        while self.pending:
            if monotonic() >= deadline:
                detail = ""
                try:
                    phase = json.loads((self.output / "startup-phase.json").read_text())
                    self._dump_worker_stack()
                    detail = f" during {phase['phase']} (see renderer/worker.log)"
                except (OSError, ValueError, KeyError):
                    pass
                raise TimeoutError(f"renderer startup frame timed out{detail}")
            # A fatal Vulkan error may leave Kit alive without a Python reply.
            # Only startup checks the log; timed physics never performs this I/O.
            try:
                with (self.output / "worker.log").open("rb") as stream:
                    stream.seek(0, 2)
                    stream.seek(max(0, stream.tell() - 16384))
                    tail = stream.read()
            except FileNotFoundError:
                tail = b""
            if b"VkResult: ERROR_DEVICE_LOST" in tail or b"A GPU crash occurred." in tail:
                raise RuntimeError(
                    "renderer GPU device lost during startup; see renderer/worker.log"
                )
            self.connection.poll(0.05)
            self.poll(check_age=False, measure_age=False)
        if self.queue_priority["requested"] == "high" and self.queue_priority["effective"] is None:
            self.queue_priority["receipt"] = self._priority_receipt(self.output)
            self.queue_priority["effective"] = "high"
        # Warm the RGB converter before the episode clock starts.
        self.snapshot(0)
        return self.frame

    def close(self, *, abort=False, on_frame=None):
        if self.closed:
            return
        self.closed = True
        try:
            if not abort:
                deadline = monotonic() + 5
                while self.pending and monotonic() < deadline and self.process.is_alive():
                    self.wait_for_frame(0.01)
                    self.poll(check_age=False, on_frame=on_frame)
                if self.pending:
                    self.cleanup_error = "renderer did not finish the queued frames"
            if self.process.is_alive():
                self.send_command(dict(type="close"))
            self.process.join(2 if abort else self.SHUTDOWN_TIMEOUT_S)
            if self.process.is_alive():
                self.cleanup_error = "renderer shutdown timed out"
            elif self.process.exitcode and self.cleanup_error is None:
                self.cleanup_error = f"renderer exited with status {self.process.exitcode}"
        except (EOFError, OSError, RuntimeError) as exc:
            self.cleanup_error = str(exc)
        finally:
            if self.process.is_alive():
                self.process.kill()
                self.process.join(5)
            self.connection.close()
            # The consumer has exited. Drain commands so the feeder can finish even
            # after a stalled renderer was killed, then release its semaphore owners.
            while True:
                try:
                    self.commands.get(timeout=0.05)
                except queue.Empty:
                    break
            self.commands.close()
            self.commands.join_thread()
            self.commands = None
            (self.output / "result.json").write_text(
                json.dumps(
                    dict(
                        renderer_pid=self.pid,
                        parent_pid=self.parent_pid,
                        exitcode=self.process.exitcode,
                        sent=self.sent,
                        received=self.received,
                        cleanup_error=self.cleanup_error,
                        **(
                            {"frames": [pickle.loads(record) for record in self.records]}
                            if self.records is not None
                            else {}
                        ),
                        requested_gpu_id=self.gpu_id,
                        queue_priority=self.queue_priority,
                        depth_enabled=self.depth_buffers is not None,
                        depth_units="m" if self.depth_buffers is not None else None,
                    ),
                    indent=2,
                )
            )
            if not self.process.is_alive():
                self.process.close()
            self._exit_ready = None
            self.storage.close()
