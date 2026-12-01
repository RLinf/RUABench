from __future__ import annotations

import json
import os
import queue
import threading
import time
from math import isfinite, prod
from pathlib import Path
from typing import Any, Mapping


class EpisodeRecorder:
    def __init__(self, path: Path, *, capacity: int = 4096, drain_timeout_s: float = 120.0):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        if not isfinite(drain_timeout_s) or drain_timeout_s <= 0:
            raise ValueError("drain timeout must be positive and finite")
        self.drain_timeout_s = drain_timeout_s
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._events: queue.Queue[str | None] = queue.Queue(maxsize=capacity)
        self.error: str | None = None
        self._closed = False
        self._worker = threading.Thread(target=self._write, daemon=True)
        self._worker.start()

    def emit(self, event: Mapping[str, Any]) -> bool:
        if self._closed or self.error is not None:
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
        try:
            with self.path.open("w", encoding="utf-8") as stream:
                while True:
                    event = self._events.get()
                    if event is None:
                        return
                    stream.write(event)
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

        from rbench.runtime.resources import FrameStorage, fd_readiness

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
        self.statistics = [SimpleNamespace(count=0, dropped=0, error=None) for _ in streams]
        self.free = list(range(capacity))
        self.pending = set()
        self.error = None
        self.closed = self.finished = False
        self._async_copy = False
        self._copy_queue = None
        self._copy_done = None
        self._copy_thread = None
        ctx = mp.get_context("spawn")
        self.commands = ctx.Queue(capacity + 1)
        self.replies = ctx.Queue(capacity + 2)
        self.process = ctx.Process(
            target=BatchFrameRecorder._write,
            args=(path, self.shape, streams, fps, size, self.commands, self.replies),
            name="RBenchVideoWriter",
        )
        self.process.start()
        self.pid = self.process.pid
        self._reply_ready = fd_readiness(self.replies._reader.fileno())
        self._exit_ready = fd_readiness(self.process.sentinel)
        try:
            reply = self.replies.get(timeout=self.startup_timeout_s)
            if reply["type"] != "ready":
                raise RuntimeError(str(reply))
        except BaseException:
            self.process.terminate()
            self.process.join(self.JOIN_TIMEOUT_S)
            for channel in (self.commands, self.replies):
                channel.cancel_join_thread()
                channel.close()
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
        if not self.process.is_alive() and not self.finished and not self.error:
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
            target=self._copy_loop, name="RBenchVideoCopy", daemon=True
        )
        self._async_copy = True
        self._copy_thread.start()

    def _copy_loop(self):
        import ctypes

        import numpy as np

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
            for channel in (self.commands, self.replies):
                if not self.finished:
                    channel.cancel_join_thread()
                channel.close()
                if self.finished:
                    channel.join_thread()
            self.commands = self.replies = None
            self.process.close()
            self.pixels = None
            self.storage.close()

    @staticmethod
    def _write(path, shape, streams, fps, size, commands, replies):
        import time
        import traceback

        import numpy as np

        pixels = np.memmap(path, mode="r", dtype=np.uint8, shape=shape)
        writers = []
        failure = None

        def statistics():
            return [(w.count, w.dropped, w.error) for w in writers]

        try:
            writers = [FrameRecorder(**stream, fps=fps, size=size) for stream in streams]
            replies.put({"type": "ready"})
            while True:
                command = commands.get()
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
                while any(writer.count < target for writer, target in targets):
                    error = next((w.error for w in writers if w.error), None)
                    if error:
                        raise RuntimeError(error)
                    time.sleep(0.001)
                replies.put({"type": "frame", "buffer": index, "statistics": statistics()})
        except BaseException as exc:
            failure = f"{type(exc).__name__}: {exc}"
            (Path(path).parent / "failure.txt").write_text(traceback.format_exc())
        finally:
            for writer in writers:
                try:
                    writer.close()
                except Exception as exc:
                    failure = failure or str(exc)
            replies.put(
                {"type": "error", "error": failure, "statistics": statistics()}
                if failure
                else {"type": "closed", "statistics": statistics()}
            )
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
        self.drop_oldest = drop_oldest
        self.dropped = 0
        self._frames: queue.Queue[tuple[Any, float, tuple[str, ...], dict | None] | None] = (
            queue.Queue(maxsize=capacity)
        )
        self.error: str | None = None
        self.count = 0
        self._closed = False
        self._worker = threading.Thread(target=self._write, daemon=True)
        self._worker.start()

    def submit(
        self,
        pixels: Any,
        sim_time_s: float,
        *,
        block: bool,
        labels: tuple[str, ...] = (),
        metadata=None,
        copy=True,
    ) -> bool:
        """Queue owned pixels; copy=False transfers storage that the caller must not reuse."""
        if self._closed or self.error is not None:
            return False
        packet = (
            pixels.copy() if copy else pixels,
            sim_time_s,
            tuple(labels),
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
        font = None
        try:
            import math
            import time

            import imageio.v2 as imageio
            from PIL import Image, ImageDraw, ImageFont

            test_delay = float(os.environ.get("RBENCH_FRAME_WRITER_TEST_DELAY_S", "0"))
            if not math.isfinite(test_delay) or not 0 <= test_delay <= 2:
                raise ValueError("frame writer test delay must be in 0..2 seconds")
            self.test_delay_s = test_delay
            encoding_options = ["-crf", "14", "-pix_fmt", "yuv420p", "-preset", "ultrafast"]
            if os.environ.get("RBENCH_VIDEO_RECOVERY") == "1":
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
                    str(min(4, int(os.environ.get("RBENCH_CPU_THREADS", "4")))),
                ]
            else:
                encoding_options += ["-threads", "1"]
            video = imageio.get_writer(
                self.directory
                / ("review.mp4" if self.camera_name == "external" else self.camera_name + ".mp4"),
                fps=self.fps,
                codec="libx264",
                quality=None,
                macro_block_size=None,
                ffmpeg_params=encoding_options,
            )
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
                    pixels, sim_time_s, labels, metadata = packet
                    labels = labels or (f"Simulation time: {sim_time_s:.3f} s",)
                    image = Image.fromarray(pixels)
                    if image.mode == "RGBA":
                        image = image.convert("RGB")
                    draw = ImageDraw.Draw(image)
                    size = max(14, image.width // 48)
                    if font is None:
                        configured_font = os.environ.get("RBENCH_VIDEO_FONT")
                        font_path = Path(configured_font or "C:/Windows/Fonts/msyh.ttc")
                        font = (
                            ImageFont.truetype(str(font_path), size)
                            if configured_font or font_path.exists()
                            else ImageFont.load_default(size=size)
                        )
                    lines = []
                    for label in labels:
                        while font.getlength(label) > image.width - 16:
                            cut = len(label) - 1
                            while cut > 1 and font.getlength(label[:cut]) > image.width - 16:
                                cut -= 1
                            space = label.rfind(" ", 0, cut + 1)
                            cut = space if space > 0 else max(1, cut)
                            lines.append(label[:cut])
                            label = label[cut:].lstrip()
                        lines.append(label)
                    line_height = size + 8
                    top = image.height - line_height * len(lines) - 8
                    draw.rectangle((0, top, image.width, image.height), fill=(15, 23, 32))
                    for index, label in enumerate(lines):
                        draw.text(
                            (8, top + 4 + index * line_height),
                            label,
                            font=font,
                            fill=(225, 245, 240),
                        )
                    import numpy as np

                    if test_delay:
                        time.sleep(test_delay)
                    video.append_data(np.asarray(image))
                    timeline.write(
                        json.dumps(
                            {
                                "frame": self.count,
                                "sim_time_s": sim_time_s,
                                "writer_submitted_monotonic_s": time.monotonic(),
                                "labels": labels,
                                **metadata,
                            }
                        )
                        + "\n"
                    )
                    self.count += 1
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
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
                raise RuntimeError("frame writer failed to drain") from exc
        self._worker.join(timeout=120)
        if self._worker.is_alive():
            raise RuntimeError("frame writer did not stop")
        if self.error is not None:
            raise RuntimeError(self.error)
