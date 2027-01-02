"""Parent-side transport and shared image buffers for one render worker."""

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
from pathlib import Path
from select import select
from time import monotonic

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.resources import FrameStorage, simulation_cpu_affinity
from ruabench.core.resources import fd_readiness as _fd_readiness
from ruabench.env.camera.mounts import CameraMounts
from ruabench.env.camera.render.worker import RenderWorker


class RenderClient:
    """Own a single worker, its IPC protocol and its ring of shared frame buffers."""

    SHUTDOWN_TIMEOUT_S = 15
    BUFFER_CAPACITY = 3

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
        max_pending,
        device_binding,
        worker_cpus=(),
        high_priority=False,
        submission_phase_s=None,
        group_rgbd_views=False,
    ):
        child_config = OmegaConf.to_container(config, resolve=True)
        child_config["simulation"]["device"] = "cpu"
        child_config["rendering"]["submission_phase_s"] = CameraMounts.validate_render_phase(
            submission_phase_s, config.camera.frequency_hz
        )
        child_config["rendering"]["group_rgbd_views"] = group_rgbd_views
        self.requested_gpu_id = child_config["rendering"]["gpu_id"]
        self.gpu_id = device_binding["rtx_gpu_index"]
        child_config["rendering"]["gpu_id"] = device_binding["rtx_gpu_index"]
        self.output = Path(output)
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
        self.pending = {}
        self._submitted_mesh_colors = {}
        self.records = [] if config.simulation.profile_timing else None
        self.received = self.sent = 0
        self.borrowed = None
        self.closed = False
        self.cleanup_error = None
        self.depth_buffers = None
        self.view_names = ("external", *CameraMounts.wrist_views(config.camera))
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
            self.commands = ctx.Queue(max_pending + self.shape[0] + 1)
            self.parent_pid = os.getpid()
            self.process = ctx.Process(
                target=RenderWorker.run,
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

    def send(
        self,
        poses,
        sim_time_s,
        *,
        warmup=False,
        visuals=(),
        snapshot_s,
        reset_history=False,
        frame_processors=(),
    ):
        reset_visual_paths = ()
        if isinstance(poses, dict):
            reset_visual_paths = tuple(poses["reset_visual_paths"])
            poses = poses["poses"]
        if len(poses) != len(self.paths):
            raise ValueError("render snapshot does not match body paths")
        message = dict(
            type="render",
            frame_id=self.sent,
            sim_time_s=sim_time_s,
            snapshot_s=snapshot_s,
            poses=poses,
            warmup=warmup,
        )
        if reset_visual_paths:
            message["reset_visual_paths"] = reset_visual_paths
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
                if colors is not None and (
                    (reset_visual_paths and path in reset_visual_paths)
                    or colors is not self._submitted_mesh_colors.get(key)
                ):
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
        self.pending[self.sent] = snapshot_s
        if reset_visual_paths:
            reset_paths = set(reset_visual_paths)
            for key in tuple(self._submitted_mesh_colors):
                if key[0] in reset_paths:
                    del self._submitted_mesh_colors[key]
        if visuals:
            self._submitted_mesh_colors.update(mesh_updates)
        self.sent += 1

    def send_command(self, message):
        try:
            self.commands.put_nowait(message)
        except queue.Full as exc:
            raise RuntimeError("renderer command queue full") from exc

    def is_alive(self):
        ready = self._exit_ready
        return (ready is not None and not ready()) or self.process.is_alive()

    def dump_stack(self):
        """Capture a stalled worker even when performance tracing is disabled."""
        try:
            os.kill(self.pid, signal.SIGUSR2)
        except ProcessLookupError:
            pass

    def wait(self, timeout):
        if os.name == "posix" and timeout is not None and timeout > 0:
            try:
                # The default POSIX Connection.poll rounds positive waits up
                # to whole milliseconds. Keep this pipe's sub-ms budget.
                return bool(select((self.connection,), (), (), timeout)[0])
            except ValueError:
                # select() can reject a descriptor outside its platform limit.
                pass
        return self.connection.poll(timeout)

    def has_reply(self):
        # Prefer the error message on the pipe over a generic process exit.
        if self._pipe_ready():
            return True
        if self.is_alive():
            return False
        if not self._pipe_ready():
            raise RuntimeError(
                f"renderer exited with code {self.process.exitcode}; see {self.output / 'worker.log'}"
            )
        return True

    def receive(self):
        """Validate one reply in this child's sequence before exposing any pixels."""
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
        if index == self.borrowed:
            raise RuntimeError("renderer overwrote a borrowed frame")
        self.pending.pop(message["frame_id"])
        self.received += 1
        if self.records is not None:
            self.records.append(pickle.dumps(message, protocol=5))
        return message

    def acquire(self, index):
        """Retain this slot until the caller is finished with its previous view."""
        if self.borrowed is not None:
            self.send_command(dict(type="release", buffer=self.borrowed))
        self.borrowed = index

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

    def startup_phase(self):
        try:
            return json.loads((self.output / "startup-phase.json").read_text())["phase"]
        except (OSError, ValueError, TypeError, KeyError):
            return "unknown"

    def check_startup(self):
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
            raise RuntimeError("renderer GPU device lost during startup; see renderer/worker.log")

    def verify_priority(self):
        if self.queue_priority["requested"] == "high" and self.queue_priority["effective"] is None:
            self.queue_priority["receipt"] = self._priority_receipt(self.output)
            self.queue_priority["effective"] = "high"

    def close(self, *, abort=False):
        if self.closed:
            return
        self.closed = True
        try:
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
            try:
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
                            requested_gpu_id=self.requested_gpu_id,
                            queue_priority=self.queue_priority,
                            depth_enabled=self.depth_buffers is not None,
                            depth_units="m" if self.depth_buffers is not None else None,
                        ),
                        indent=2,
                    )
                )
            finally:
                if not self.process.is_alive():
                    self.process.close()
                self._exit_ready = None
                self.storage.close()
