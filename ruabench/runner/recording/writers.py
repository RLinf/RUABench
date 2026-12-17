from __future__ import annotations

import json
import os
import queue
import threading
import time
from collections.abc import Mapping
from math import isfinite, prod
from pathlib import Path
from typing import Any

from ruabench.core import fast_flags


def _fast_tick_20hz_enabled() -> bool:
    return fast_flags.fast_tick_20hz()


def _pin_thread_off_simulation_cpu() -> None:
    """Keep helper threads off the dedicated physics core when RUABENCH_SIMULATION_CPU is set."""
    sim_cpu_raw = os.environ.get("RUABENCH_SIMULATION_CPU")
    if (
        not sim_cpu_raw
        or not sim_cpu_raw.isdecimal()
        or not hasattr(os, "sched_getaffinity")
        or not hasattr(os, "sched_setaffinity")
    ):
        return
    try:
        allowed = os.sched_getaffinity(0)
        sim_cpu = int(sim_cpu_raw)
        if sim_cpu in allowed and len(allowed) > 1:
            os.sched_setaffinity(0, allowed - {sim_cpu})
    except OSError:
        pass


class EpisodeRecorder:
    def __init__(self, path: Path, *, capacity: int = 4096, drain_timeout_s: float = 120.0):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        if not isfinite(drain_timeout_s) or drain_timeout_s <= 0:
            raise ValueError("drain timeout must be positive and finite")
        self.drain_timeout_s = drain_timeout_s
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._events: queue.Queue[str | dict[str, Any] | None] = queue.Queue(maxsize=capacity)
        self.error: str | None = None
        self._closed = False
        self._fast_tick = _fast_tick_20hz_enabled()
        self._worker = threading.Thread(target=self._write, daemon=True)
        self._worker.start()

    def emit(self, event: Mapping[str, Any]) -> bool:
        if self._closed or self.error is not None:
            return False
        if self._fast_tick and event.get("type") == "state":
            snapshot = dict(event)
            ep = snapshot.get("entity_positions")
            if isinstance(ep, Mapping):
                snapshot["entity_positions"] = {
                    k: tuple(v) if isinstance(v, list) else v for k, v in ep.items()
                }
            jp = snapshot.get("joint_pos")
            if isinstance(jp, list):
                snapshot["joint_pos"] = tuple(jp)
            try:
                self._events.put_nowait(snapshot)
                return True
            except queue.Full:
                return False
        try:
            self._events.put_nowait(json.dumps(dict(event), allow_nan=False) + "\n")
            return True
        except queue.Full:
            return False
        except (TypeError, ValueError) as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self._events.put(None, timeout=5)
            self._worker.join(timeout=5)
            return False

    def _write(self) -> None:
        if self._fast_tick:
            _pin_thread_off_simulation_cpu()
        try:
            with self.path.open("w", encoding="utf-8") as stream:
                while True:
                    event = self._events.get()
                    if event is None:
                        return
                    if isinstance(event, str):
                        stream.write(event)
                    else:
                        stream.write(json.dumps(event, allow_nan=False) + "\n")
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.error is None:
            # Large queued snapshots can take longer than five seconds to flush
            # under parallel collection. Drain outside simulation time, keeping
            # a bounded total wait and propagating write/flush failures.
            deadline = time.monotonic() + self.drain_timeout_s
            try:
                self._events.put(None, timeout=self.drain_timeout_s)
            except queue.Full as exc:
                raise RuntimeError("episode writer failed to drain") from exc
            self._worker.join(timeout=max(0.0, deadline - time.monotonic()))
            if self._worker.is_alive():
                raise RuntimeError("episode writer did not stop")
        if self.error is not None:
            raise RuntimeError(self.error)


def _video_path(directory, camera_name):
    return Path(directory) / ("review.mp4" if camera_name == "external" else camera_name + ".mp4")


class BatchFrameRecorder:
    """Isolate video work behind a bounded, owned RGBA ring; only metadata crosses queues."""

    BUFFER_CAPACITY = 8
    STARTUP_TIMEOUT_S = 60.0
    DRAIN_TIMEOUT_S = 30.0
    INITIAL_FRAME_TIMEOUT_S = 120.0
    INITIAL_FRAME_POLL_S = 0.01
    JOIN_TIMEOUT_S = 5.0
    POLL_INTERVAL_S = 0.005

    def __init__(
        self,
        directory,
        streams,
        *,
        fps,
        size,
        capacity=BUFFER_CAPACITY,
        startup_timeout_s=STARTUP_TIMEOUT_S,
        drain_timeout_s=DRAIN_TIMEOUT_S,
    ):
        import multiprocessing as mp
        from types import SimpleNamespace

        import numpy as np

        from ruabench.core.resources import FrameStorage, fd_readiness, simulation_cpu_affinity

        if startup_timeout_s <= 0 or drain_timeout_s <= 0:
            raise ValueError("recording timeouts must be positive")
        self.startup_timeout_s = startup_timeout_s
        self.drain_timeout_s = drain_timeout_s
        if capacity < 1 or not streams:
            raise ValueError("recording requires streams and a positive buffer capacity")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.shape = (capacity, len(streams), size[1], size[0], 4)
        self.storage = FrameStorage(self.directory, buffers=(("frames.bin", prod(self.shape)),))
        path = self.storage.path / "frames.bin"
        self.pixels = np.memmap(path, mode="r+", dtype=np.uint8, shape=self.shape)
        self.statistics = [
            SimpleNamespace(
                path=_video_path(stream["directory"], stream.get("camera_name", "external")),
                count=0,
                dropped=0,
                error=None,
            )
            for stream in streams
        ]
        self.free = list(range(capacity))
        self.pending = set()
        self.error = None
        self.closed = self.finished = False
        self._fast_tick = _fast_tick_20hz_enabled()
        self._async_copy = False
        self._copy_queue = None
        self._copy_done = None
        self._copy_thread = None
        ctx = mp.get_context("spawn")
        self.commands = ctx.Queue(capacity + 1)
        self.replies = ctx.Queue(capacity + 2)
        self.process = ctx.Process(
            target=BatchFrameRecorder._write,
            args=(path, self.shape, streams, fps, size, self.commands, self.replies, os.getpid()),
            name="RUABenchVideoWriter",
        )
        try:
            # Spawn before rollout pins the main thread. Encoders inherit the writer's mask.
            with simulation_cpu_affinity(worker="video"):
                self.process.start()
            self.pid = self.process.pid
            self._reply_ready = fd_readiness(self.replies._reader.fileno())
            self._exit_ready = fd_readiness(self.process.sentinel)
            reply = self.replies.get(timeout=self.startup_timeout_s)
            if reply["type"] != "ready":
                raise RuntimeError(str(reply))
        except BaseException:
            if self.process.pid is not None:
                self.process.terminate()
                self.process.join(self.JOIN_TIMEOUT_S)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(self.JOIN_TIMEOUT_S)
            for channel in (self.commands, self.replies):
                channel.cancel_join_thread()
                channel.close()
            if not self.process.is_alive():
                self.process.close()
            self.pixels = None
            self.storage.close()
            raise

    def poll(self):
        if self.closed and self.finished:
            return
        if (
            not self.error
            and self._reply_ready is not None
            and self._exit_ready is not None
            and not (self._reply_ready() or self._exit_ready())
        ):
            return
        while True:
            try:
                reply = self.replies.get_nowait()
            except queue.Empty:
                break
            if "statistics" in reply:
                for target, source in zip(self.statistics, reply["statistics"]):
                    target.count, target.dropped, target.error = source
            if reply["type"] == "frame":
                index = reply["buffer"]
                if index not in self.pending:
                    raise RuntimeError("video writer returned an unowned buffer")
                self.pending.remove(index)
                self.free.append(index)
            elif reply["type"] == "closed":
                self.finished = True
            elif reply["type"] == "error":
                self.error = reply["error"]
        alive = (
            getattr(self, "_fast_tick", False)
            and self._exit_ready is not None
            and not self._exit_ready()
        ) or self.process.is_alive()
        if not alive and not self.finished and not self.error:
            self.error = "video writer process exited without completing its queue"
        if self.error:
            for stat in self.statistics:
                stat.error = stat.error or self.error
            raise RuntimeError(self.error)

    def can_accept(self):
        if self.closed:
            return False
        self.poll()
        return bool(self.free)

    def wait_for_slot(self, timeout):
        from multiprocessing.connection import wait

        return bool(wait((self.replies._reader, self.process.sentinel), timeout))

    def enable_async_copy(self):
        if self._async_copy or self.closed:
            return
        self._copy_queue = queue.Queue(maxsize=1)
        self._copy_done = threading.Event()
        self._copy_done.set()
        self._copy_thread = threading.Thread(
            target=self._copy_loop, name="RUABenchVideoCopy", daemon=True
        )
        self._async_copy = True
        self._copy_thread.start()

    def _copy_loop(self):
        import ctypes

        import numpy as np

        if getattr(self, "_fast_tick", False):
            _pin_thread_off_simulation_cpu()

        while True:
            item = self._copy_queue.get()
            if item is None:
                self._copy_done.set()
                return
            index, pixels, sim_time_s, metadata = item
            try:
                dst = self.pixels[index]
                if (
                    isinstance(pixels, np.ndarray)
                    and pixels.dtype == np.uint8
                    and pixels.shape == dst.shape
                    and pixels.flags.c_contiguous
                ):
                    ctypes.memmove(dst.ctypes.data, pixels.ctypes.data, dst.nbytes)
                else:
                    np.copyto(dst, pixels, casting="no")
                self.commands.put_nowait((index, sim_time_s, metadata))
            except BaseException as exc:
                self.error = f"{type(exc).__name__}: {exc}"
            finally:
                self._copy_done.set()

    def flush_copy(self):
        if self._copy_done is not None:
            self._copy_done.wait()

    def submit(self, pixels, sim_time_s, *, metadata):
        import ctypes

        import numpy as np

        if self._async_copy:
            self.flush_copy()
            if not self.can_accept():
                return False
            index = self.free.pop()
            self.pending.add(index)
            self._copy_done.clear()
            self._copy_queue.put_nowait((index, pixels, sim_time_s, metadata))
            return True
        if not self.can_accept():
            return False
        index = self.free.pop()
        dst = self.pixels[index]
        if (
            isinstance(pixels, np.ndarray)
            and pixels.dtype == np.uint8
            and pixels.shape == dst.shape
            and pixels.flags.c_contiguous
        ):
            ctypes.memmove(dst.ctypes.data, pixels.ctypes.data, dst.nbytes)
        else:
            np.copyto(dst, pixels, casting="no")
        self.pending.add(index)
        self.commands.put_nowait((index, sim_time_s, metadata))
        return True

    def wait_initial(self, wait):
        """Wait for first-frame encoding before the episode clock starts."""
        import time

        self.flush_copy()
        deadline = time.monotonic() + self.INITIAL_FRAME_TIMEOUT_S
        while any(writer.count == 0 for writer in self.statistics):
            self.poll()
            if time.monotonic() >= deadline:
                raise RuntimeError("video encoder startup timeout")
            wait(self.INITIAL_FRAME_POLL_S)

    def close(self):
        import time

        if self.closed:
            return
        self.closed = True
        try:
            if self._async_copy and self._copy_thread is not None:
                self.flush_copy()
                self._copy_queue.put(None)
                self._copy_thread.join(self.JOIN_TIMEOUT_S)
                self._async_copy = False
            self.commands.put(None, timeout=self.JOIN_TIMEOUT_S)
            deadline = time.monotonic() + self.drain_timeout_s
            while not self.finished:
                self.poll()
                if time.monotonic() > deadline:
                    raise TimeoutError("video writer did not drain its bounded queue")
                time.sleep(self.POLL_INTERVAL_S)
            self.process.join(self.JOIN_TIMEOUT_S)
            if self.process.is_alive() or self.process.exitcode != 0:
                raise RuntimeError("video writer failed to exit normally")
        finally:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(self.JOIN_TIMEOUT_S)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(self.JOIN_TIMEOUT_S)
            for channel in (self.commands, self.replies):
                if not self.finished:
                    channel.cancel_join_thread()
                channel.close()
                if self.finished:
                    channel.join_thread()
            self.commands = self.replies = None
            if not self.process.is_alive():
                self.process.close()
            self.pixels = None
            self.storage.close()

    @staticmethod
    def _write(path, shape, streams, fps, size, commands, replies, parent_pid=None):
        import traceback

        import numpy as np

        from ruabench.core.resources import FrameStorage, watch_parent_process

        buffer_dir = Path(path).parent
        watchdog_stop = watch_parent_process(
            parent_pid,
            before_force_exit=lambda: FrameStorage.cleanup_transient_dir(buffer_dir),
            grace_s=3.0,
        )
        pixels = np.memmap(path, mode="r", dtype=np.uint8, shape=shape)
        writers = []
        failure = None
        parent_exited = False

        def statistics():
            return [(w.count, w.dropped, w.error) for w in writers]

        try:
            writers = [FrameRecorder(**stream, fps=fps, size=size) for stream in streams]
            replies.put({"type": "ready"})
            while True:
                if parent_pid is not None and os.getppid() != parent_pid:
                    parent_exited = True
                    break
                try:
                    command = commands.get(timeout=0.5)
                except queue.Empty:
                    continue
                if command is None:
                    break
                index, sim_time_s, metadata = command
                targets = []
                for stream_index, data in metadata.items():
                    writer = writers[stream_index]
                    targets.append((writer, writer.count + 1))
                    if not writer.submit(
                        pixels[index, stream_index],
                        sim_time_s,
                        block=True,
                        copy=False,
                        metadata=data,
                    ):
                        raise RuntimeError(writer.error or "video writer rejected a frame")
                for writer, target in targets:
                    writer.wait_until_count(target)
                replies.put({"type": "frame", "buffer": index, "statistics": statistics()})
        except BaseException as exc:
            failure = f"{type(exc).__name__}: {exc}"
            (Path(path).parent / "failure.txt").write_text(traceback.format_exc())
        finally:
            try:
                for writer in writers:
                    try:
                        writer.close()
                    except Exception as exc:
                        failure = failure or str(exc)
                msg = (
                    {"type": "error", "error": failure, "statistics": statistics()}
                    if failure
                    else {"type": "closed", "statistics": statistics()}
                )
                if parent_exited or (parent_pid is not None and os.getppid() != parent_pid):
                    try:
                        replies.put_nowait(msg)
                    except Exception:
                        pass
                else:
                    replies.put(msg)
            finally:
                if parent_exited or (parent_pid is not None and os.getppid() != parent_pid):
                    FrameStorage.cleanup_transient_dir(buffer_dir)
                if watchdog_stop is not None:
                    watchdog_stop.set()
        if failure:
            raise RuntimeError(failure)


class FrameRecorder:
    def __init__(
        self,
        directory: Path,
        *,
        fps: int = 25,
        capacity: int = 4,
        drop_oldest: bool = False,
        size=None,
        camera_name="external",
        submit_timeout_s: float = 120.0,
    ):
        if not isfinite(submit_timeout_s) or submit_timeout_s <= 0:
            raise ValueError("submit timeout must be positive and finite")
        self.submit_timeout_s = submit_timeout_s
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.size = size
        self.camera_name = camera_name
        self.path = _video_path(self.directory, camera_name)
        self.drop_oldest = drop_oldest
        self.dropped = 0
        self._frames: queue.Queue[tuple[Any, float, dict | None] | None] = queue.Queue(
            maxsize=capacity
        )
        self.error: str | None = None
        self.count = 0
        self._done_cond = threading.Condition()
        self._closed = False
        self._video = None
        self._worker = threading.Thread(target=self._write, daemon=True)
        self._worker.start()

    def wait_until_count(self, target: int) -> None:
        with self._done_cond:
            while self.count < target:
                if self.error is not None:
                    raise RuntimeError(self.error)
                if not self._worker.is_alive():
                    raise RuntimeError(self.error or "frame writer stopped unexpectedly")
                self._done_cond.wait(timeout=0.5)

    def submit(
        self,
        pixels: Any,
        sim_time_s: float,
        *,
        block: bool,
        metadata=None,
        copy=True,
    ) -> bool:
        """Queue owned pixels; copy=False transfers storage that the caller must not reuse."""
        if self._closed or self.error is not None:
            return False
        packet = (
            pixels.copy() if copy else pixels,
            sim_time_s,
            dict(metadata or {}),
        )
        if block:
            # Offline simulation must not advance or drop paired frames while
            # encoders are backpressured. Poll health, with a bounded deadline.
            deadline = time.monotonic() + self.submit_timeout_s
            while not self._closed and self.error is None:
                if not self._worker.is_alive():
                    self.error = "frame writer stopped before accepting a frame"
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.error = "frame writer submit deadline exceeded"
                    return False
                try:
                    self._frames.put(packet, timeout=min(0.25, remaining))
                    return True
                except queue.Full:
                    continue
            return False
        try:
            self._frames.put_nowait(packet)
            return True
        except queue.Full:
            if self.drop_oldest and not block:
                try:
                    self._frames.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
                try:
                    self._frames.put_nowait(packet)
                    return True
                except queue.Full:
                    pass
            return False

    def _write(self) -> None:
        video = None
        try:
            import math
            import time

            import imageio.v2 as imageio
            import numpy as np

            test_delay = float(os.environ.get("RUABENCH_FRAME_WRITER_TEST_DELAY_S", "0"))
            if not math.isfinite(test_delay) or not 0 <= test_delay <= 2:
                raise ValueError("frame writer test delay must be in 0..2 seconds")
            self.test_delay_s = test_delay
            encoding_options = ["-crf", "14", "-pix_fmt", "yuv420p", "-preset", "ultrafast"]
            if os.environ.get("RUABENCH_VIDEO_RECOVERY") == "1":
                # Acceptance-only: preserve completed one-second fragments if
                # native shutdown hangs. Normal recording defaults stay intact.
                encoding_options += [
                    "-movflags",
                    "+frag_keyframe+empty_moov+default_base_moof",
                    "-g",
                    str(self.fps),
                ]
                encoding_options += [
                    "-threads",
                    str(min(4, int(os.environ.get("RUABENCH_CPU_THREADS", "4")))),
                ]
            else:
                encoding_options += ["-threads", "1"]
            video = imageio.get_writer(
                self.path,
                fps=self.fps,
                codec="libx264",
                quality=None,
                macro_block_size=None,
                ffmpeg_params=encoding_options,
            )
            self._video = video
            with (
                self.directory
                / (
                    "frames.jsonl"
                    if self.camera_name == "external"
                    else self.camera_name + "_frames.jsonl"
                )
            ).open("w", encoding="utf-8") as timeline:
                while True:
                    packet = self._frames.get()
                    if packet is None:
                        break
                    pixels, sim_time_s, metadata = packet
                    arr = np.asarray(pixels)
                    if arr.ndim == 3 and arr.shape[2] in (3, 4) and arr.dtype == np.uint8:
                        # Own the output even when the encoder consumes a shared RGBA slot.
                        rgb = arr[:, :, :3].copy()
                    else:
                        from PIL import Image

                        image = Image.fromarray(arr)
                        if image.mode != "RGB":
                            image = image.convert("RGB")
                        rgb = np.asarray(image)

                    if test_delay:
                        time.sleep(test_delay)
                    video.append_data(rgb)
                    timeline.write(
                        json.dumps(
                            {
                                "frame": self.count,
                                "sim_time_s": sim_time_s,
                                "writer_submitted_monotonic_s": time.monotonic(),
                                **metadata,
                            }
                        )
                        + "\n"
                    )
                    with self._done_cond:
                        self.count += 1
                        self._done_cond.notify_all()
        except Exception as exc:
            with self._done_cond:
                self.error = f"{type(exc).__name__}: {exc}"
                self._done_cond.notify_all()
        finally:
            if video is not None:
                try:
                    video.close()
                except Exception as exc:
                    failure = f"{type(exc).__name__}: {exc}"
                    self.error = f"{self.error}; {failure}" if self.error else failure

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.error is None:
            try:
                self._frames.put(None, timeout=30)
            except queue.Full as exc:
                self.error = self.error or "frame writer failed to drain"
                raise RuntimeError(self.error) from exc
        self._worker.join(timeout=120)
        if self._worker.is_alive():
            proc = getattr(getattr(self, "_video", None), "_proc", None)
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
            self._worker.join(timeout=2)
        if self._worker.is_alive():
            self.error = self.error or "frame writer did not stop"
            raise RuntimeError(self.error)
        if self.error is not None:
            raise RuntimeError(self.error)
