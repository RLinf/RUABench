"""Share Isaac physics stepping while independently routing each environment's Agent requests and
expert planning results."""

import asyncio
import gc
import inspect
import json
import mmap
import multiprocessing as mp
import os
import pickle
import queue
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

from rbench.runtime.resources import fd_readiness


class DeviceGroupRunner:
    """Own independent application groups without adding a physics-step barrier."""

    LIFECYCLE_ENV = "RBENCH_GROUP_LIFECYCLE"

    def __init__(self, runs, output, *, timeout_s):
        self.runs = tuple(runs)
        self.output = Path(output)
        self.timeout_s = timeout_s
        self.processes = []
        self.logs = []
        self.cleanup_errors = []
        self.closed = False
        self._cleanup_release = None
        self._cleanup_released_s = None
        self._ready_paths = []
        if not self.runs or timeout_s <= 0:
            raise ValueError("device groups and a positive timeout are required")
        if len({run["group_id"] for run in self.runs}) != len(self.runs):
            raise ValueError("device group IDs must be unique")
        if len({str(Path(run["output"]).resolve()) for run in self.runs}) != len(self.runs):
            raise ValueError("device groups must have independent output directories")

    def run(self):
        if sys.platform != "linux":
            raise RuntimeError("device-group process coordination requires Linux")
        if self.processes:
            raise RuntimeError("device groups cannot be started twice")
        self.output.mkdir(parents=True, exist_ok=True)
        lifecycle = self.output / "lifecycle"
        lifecycle.mkdir()
        self._cleanup_release = lifecycle / "release"
        started = time.monotonic()
        failure = None
        try:
            for index, run in enumerate(self.runs):
                log = (self.output / (run["tag"] + ".log")).open("x", encoding="utf-8")
                self.logs.append(log)
                environment = dict(os.environ)
                if run["cpu_threads"] is not None:
                    environment["RBENCH_CPU_THREADS"] = str(run["cpu_threads"])
                    environment["PXR_WORK_THREAD_LIMIT"] = str(run["cpu_threads"])
                ready = lifecycle / f"{index}.json"
                environment[self.LIFECYCLE_ENV] = json.dumps(
                    dict(
                        group_id=run["group_id"],
                        ready_path=str(ready.resolve()),
                        release_path=str(self._cleanup_release.resolve()),
                        deadline_s=started + self.timeout_s,
                    )
                )
                process = subprocess.Popen(
                    run["command"],
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                self.processes.append((run, process))
                self._ready_paths.append(ready)
            while any(process.poll() is None for _, process in self.processes):
                if all(
                    ready.is_file() or process.poll() is not None
                    for ready, (_, process) in zip(self._ready_paths, self.processes)
                ):
                    self._release_cleanup()
                if time.monotonic() - started > self.timeout_s:
                    raise TimeoutError("device-group run exceeded timeout")
                time.sleep(0.05)
        except (KeyboardInterrupt, Exception) as error:
            failure = f"{type(error).__name__}: {error}"
        finally:
            self.close()
        rows = []
        for run, process in self.processes:
            path = Path(run["output"]) / "result.json"
            report = json.loads(path.read_text()) if path.exists() else {}
            rows.append(
                {
                    "group_id": run["group_id"],
                    "physics_gpu": run["physics_gpu"],
                    "render_gpu": run["render_gpu"],
                    "model_gpu": run["model_gpu"],
                    "episodes": run["episodes"],
                    "seeds": run["seeds"],
                    "pid": process.pid,
                    "exit_code": process.returncode,
                    "valid": bool(report.get("valid")) and process.returncode == 0,
                    "physics_steps": report.get("physics_steps"),
                    "sim_time_s": report.get("sim_time_s"),
                    "wall_time_s": report.get("wall_time_s"),
                    "device_roles": report.get("device_roles"),
                    "infrastructure_error": report.get("infrastructure_error"),
                    "full_step_limit_reached": run["expected_steps"] is not None
                    and report.get("physics_steps") == run["expected_steps"],
                    "result": str(path),
                }
            )
        summary = {
            "schema": "rbench.device_groups.v3",
            "valid": failure is None
            and not self.cleanup_errors
            and len(rows) == len(self.runs)
            and all(row["valid"] for row in rows),
            "failure": failure,
            "startup_and_execution_s": time.monotonic() - started,
            "groups": rows,
            "cleanup_errors": self.cleanup_errors,
            "cleanup_coordination": {
                "release_s": self._cleanup_released_s,
                "fully_coordinated": len(self._ready_paths) == len(self.runs)
                and all(path.is_file() for path in self._ready_paths),
                "groups": [
                    json.loads(path.read_text()) if path.is_file() else None
                    for path in self._ready_paths
                ],
            },
            "configured_cuda_identities": {
                role["cuda_ordinal"]: role
                for row in rows
                for role in (row["device_roles"] or {}).values()
            },
        }
        (self.output / "groups.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    def _release_cleanup(self):
        if self._cleanup_release is not None and self._cleanup_released_s is None:
            self._cleanup_released_s = time.monotonic()
            self._cleanup_release.touch()

    @staticmethod
    def wait_before_cleanup():
        """Keep completed SDK owners alive until their peer runs have finished."""
        encoded = os.environ.get(DeviceGroupRunner.LIFECYCLE_ENV)
        if encoded is None:
            return
        group = json.loads(encoded)
        ready = Path(group["ready_path"])
        release = Path(group["release_path"])
        if ready.is_file() and release.is_file():
            return
        record = dict(
            group_id=group["group_id"], pid=os.getpid(), ready_s=time.monotonic(), status="waiting"
        )

        def save():
            temporary = ready.with_suffix(".tmp")
            temporary.write_text(json.dumps(record))
            temporary.replace(ready)

        save()
        try:
            while not release.is_file():
                if time.monotonic() >= group["deadline_s"]:
                    record["status"] = "timeout"
                    raise TimeoutError("device-group cleanup coordination timed out")
                time.sleep(0.05)
            record["status"] = "released"
        except BaseException:
            if record["status"] == "waiting":
                record["status"] = "interrupted"
            raise
        finally:
            record["finished_s"] = time.monotonic()
            record["wait_s"] = record["finished_s"] - record["ready_s"]
            save()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._release_cleanup()
        # Signal only process groups created here, including surviving descendants.
        for _, process in self.processes:
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 20
        for _, process in self.processes:
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                self.cleanup_errors.append(f"group {process.pid} did not exit after SIGINT")
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            else:
                self.cleanup_errors.append(
                    f"group {process.pid} required forced descendant cleanup"
                )
            process.wait()
        for log in self.logs:
            log.close()


@dataclass(frozen=True)
class _SharedReply:
    name: str
    header: bytes
    sizes: tuple[int, ...]
    reusable: bool = False
    tracker_id: int = 0


@dataclass(frozen=True)
class _ImageReply:
    rgba: object
    depth: object = None
    terminal: tuple = ()

    def owned(self):
        from rbench.env.camera import CameraUtils

        image = CameraUtils.observation(self.rgba, self.depth)
        for index, frozen in self.terminal:
            for key, value in frozen.items():
                image[key][index] = value
        return image


class SharedReplies:
    """Transfer observation buffers without blocking physics on pipe serialization.

    One synchronous caller owns each reply. The receiver copies arrays into its own
    memory before releasing the shared block; the sender also reclaims abandoned
    replies on close. No GPU memory or extra process is allocated.
    """

    def __init__(self, connection, *, reuse_buffers=False):
        self.connection = connection
        self.pending = set()
        self.reuse_buffers = reuse_buffers
        self._block = None
        self._tracker_id = (
            os.fstat(resource_tracker.getfd()).st_ino if reuse_buffers and os.name == "posix" else 0
        )
        self._ready = fd_readiness(connection.fileno()) if hasattr(connection, "fileno") else None

    def poll(self, timeout=0):
        if timeout == 0 and self._ready is not None:
            return self._ready()
        return self.connection.poll(timeout)

    def _reclaim(self, *, abandoned=False):
        for name in tuple(self.pending):
            if not abandoned and self._block is not None and name == self._block.name:
                continue
            try:
                block = SharedMemory(name=name)
            except FileNotFoundError:
                self.pending.remove(name)
            else:
                if abandoned:
                    block.unlink()
                    self.pending.remove(name)
                block.close()

    def send(self, value):
        self._reclaim()
        buffers = []
        header = pickle.dumps(value, protocol=5, buffer_callback=buffers.append)
        if not buffers:
            self.connection.send(value)
            return
        views = [buffer.raw() for buffer in buffers]
        sizes = tuple(view.nbytes for view in views)
        total = sum(sizes)
        if not total:
            self.connection.send(value)
            return
        if self.reuse_buffers:
            if self._block is not None and self._block.size < total:
                self._block.unlink()
                self.pending.remove(self._block.name)
                self._block.close()
                self._block = None
            if self._block is None:
                # Running observations and frozen terminal rows can coexist in one reply.
                self._block = SharedMemory(create=True, size=2 * total)
                pages = (self._block.size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
                self._block.buf[:: mmap.PAGESIZE] = bytes(pages)
            block = self._block
        else:
            block = SharedMemory(create=True, size=total)
        self.pending.add(block.name)
        try:
            offset = 0
            for view, size in zip(views, sizes):
                block.buf[offset : offset + size] = view
                offset += size
            self.connection.send(
                _SharedReply(block.name, header, sizes, self.reuse_buffers, self._tracker_id)
            )
        except BaseException:
            block.unlink()
            self.pending.remove(block.name)
            if self._block is block:
                self._block = None
            raise
        finally:
            if block is not self._block:
                block.close()

    def recv(self):
        value = self.connection.recv()
        if not isinstance(value, _SharedReply):
            return value
        import numpy as np

        def owned(item):
            if isinstance(item, _ImageReply):
                return item.owned()
            if isinstance(item, np.ndarray):
                return item.copy()
            if isinstance(item, dict):
                return {key: owned(row) for key, row in item.items()}
            if isinstance(item, tuple):
                return tuple(owned(row) for row in item)
            if isinstance(item, list):
                return [owned(row) for row in item]
            return item

        block = SharedMemory(name=value.name)
        if (
            value.reusable
            and value.tracker_id
            and (os.fstat(resource_tracker.getfd()).st_ino != value.tracker_id)
        ):
            # An independently launched receiver must not own the sender's reusable allocation.
            resource_tracker.unregister(block._name, "shared_memory")
        views = []
        decoded = None
        try:
            offset = 0
            for size in value.sizes:
                views.append(block.buf[offset : offset + size])
                offset += size
            decoded = pickle.loads(value.header, buffers=views)
            return owned(decoded)
        finally:
            decoded = None
            for view in views:
                view.release()
            views.clear()
            if not value.reusable:
                block.unlink()
            block.close()

    def close(self):
        self._reclaim(abandoned=True)
        if self._block is not None:
            self._block.close()
            self._block = None
        self.connection.close()


class AgentProcess:
    DRAIN_TIMEOUT_S = 5.0

    def __init__(self, count, factory, *, metered_envs=()):
        ctx = mp.get_context("spawn")
        self.requests, self.replies = ctx.Queue(2 * count), ctx.Queue(2 * count + 1)
        self._publish_lock = threading.Lock()
        self._closing = False
        self.process = ctx.Process(
            target=AgentProcess._run,
            args=(factory, self.requests, self.replies, count, metered_envs),
            name="RBenchAgents",
        )
        self.closed = False
        self.process.start()
        self.pid = self.process.pid
        self._exit_ready = fd_readiness(self.process.sentinel)
        try:
            ready = self.replies.get(timeout=30)
            self.ready = ready
            if ready["type"] != "ready":
                raise RuntimeError(str(ready))
        except BaseException:
            self.close()
            raise

    def publish(self, request):
        with self._publish_lock:
            if self._closing:
                return False
            try:
                self.requests.put_nowait(request)
                return True
            except queue.Full:
                return False

    def poll(self):
        result = []
        while True:
            try:
                result.append(self.replies.get_nowait())
            except queue.Empty:
                break
        ready = self._exit_ready
        if (ready is None or ready()) and not self.process.is_alive():
            raise RuntimeError("agent worker exited")
        return result

    def close(self):
        with self._publish_lock:
            if self._closing:
                return
            self._closing = True
        late_replies = []

        def collect(message):
            if message.get("type") in {"reply", "error"}:
                late_replies.append(message)

        # Read while joining: even one image-sized reply can fill the pipe.
        deadline = time.monotonic() + self.DRAIN_TIMEOUT_S
        stop_sent = False
        while self.process.is_alive() and time.monotonic() < deadline:
            if not stop_sent:
                try:
                    self.requests.put_nowait(None)  # FIFO, after every accepted request
                    stop_sent = True
                except queue.Full:
                    pass
            try:
                collect(self.replies.get(timeout=0.05))
            except queue.Empty:
                pass
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(5)
        if self.process.is_alive():
            raise RuntimeError("agent worker did not exit")
        for channel in (self.requests, self.replies):
            while True:
                try:
                    message = channel.get_nowait()
                    if channel is self.replies:
                        collect(message)
                except queue.Empty:
                    break
            channel.close()
            channel.join_thread()
        self.requests = self.replies = None
        self.process.close()
        self._exit_ready = None
        self.closed = True
        gc.collect()
        return late_replies

    @staticmethod
    def _run(factory, requests, replies, count, metered_envs):
        """Load policy models in the worker, outside the simulation thread."""

        async def work():
            # Initialize NumPy for RGB deserialization before ready so the first request does not trigger imports.
            import numpy

            worker_factory = factory
            if isinstance(factory, str):
                from importlib import import_module

                module, symbol = factory.split(":")
                worker_factory = import_module(module)
                for name in symbol.split("."):
                    worker_factory = getattr(worker_factory, name)
            agents, initialization_errors = {}, {}
            for i in range(count):
                try:
                    agents[i] = worker_factory(i)
                except Exception as exc:
                    initialization_errors[i] = str(exc)
            if len(initialization_errors) == count:
                raise RuntimeError("all agent factories failed: " + str(initialization_errors))
            active = {}
            replies.put(
                {
                    "type": "ready",
                    "pid": os.getpid(),
                    "initialization_errors": initialization_errors,
                    "numpy_loaded": numpy.__name__ in sys.modules,
                    "torch_loaded": "torch" in sys.modules,
                    "isaac_loaded": any(
                        n.startswith(("isaaclab", "isaacsim", "omni.")) for n in sys.modules
                    ),
                }
            )

            async def respond(request):
                started = time.monotonic()
                result = {
                    k: request[k]
                    for k in (
                        "env_id",
                        "episode_id",
                        "request_id",
                        "observed_s",
                        "frame_capture_started_s",
                    )
                }
                from rbench.evaluation.usage import capture_usage

                with capture_usage(enabled=request["env_id"] in metered_envs) as ledger:
                    try:
                        if request["env_id"] in initialization_errors:
                            result["error_kind"] = "initialization"
                            raise RuntimeError(initialization_errors[request["env_id"]])
                        agent = agents[request["env_id"]]
                        if inspect.iscoroutinefunction(agent) or inspect.iscoroutinefunction(
                            getattr(agent, "__call__", None)
                        ):
                            value = agent(request)
                        else:
                            value = await asyncio.to_thread(agent, request)
                        if inspect.isawaitable(value):
                            value = await value
                        result.update(type="reply", trajectory=value)
                    except Exception as exc:
                        from rbench.evaluation.drain import remote_work_unconfirmed

                        result.update(
                            type="error",
                            error=str(exc),
                            remote_work_unconfirmed=remote_work_unconfirmed(exc),
                        )
                if ledger.enabled:
                    result["model_usage"] = ledger.to_dict()["entries"]
                result.update(inference_started_s=started, returned_s=time.monotonic())
                replies.put_nowait(result)

            while True:
                request = await asyncio.to_thread(requests.get)
                if request is None:
                    break
                i = request["env_id"]
                if i in active and not active[i].done():
                    raise RuntimeError("multiple requests in flight for one environment")
                active[i] = asyncio.create_task(respond(request))
            # The parent bounds the grace period. Let accepted requests deliver
            # their receipts, including synchronous work running in to_thread.
            await asyncio.gather(*active.values())

        try:
            asyncio.run(work())
        except BaseException as exc:
            replies.put({"type": "worker_error", "error": repr(exc)})


class ResourceMeter:
    def __init__(self):
        self.samples = []
        self.pids = {os.getpid()}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="resource-meter", daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            try:
                gpu = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                memory = {
                    str(int(index)): int(used)
                    for line in gpu.stdout.splitlines()
                    if line.strip()
                    for index, used in [line.split(",", 1)]
                }
                if not memory:
                    raise ValueError("empty NVIDIA memory inventory")
                rss_by_pid = {}
                for pid in tuple(self.pids):
                    try:
                        rss_by_pid[pid] = int(
                            Path(f"/proc/{pid}/statm").read_text().split()[1]
                        ) * os.sysconf("SC_PAGE_SIZE")
                    except OSError:
                        continue
                rss = sum(rss_by_pid.values())
                self.samples.append(
                    {
                        "monotonic_s": time.monotonic(),
                        "rss_bytes": rss,
                        "rss_by_pid_bytes": rss_by_pid,
                        "gpu_used_mib": memory[min(memory, key=int)],
                        "gpu_used_mib_by_nvml_index": memory,
                    }
                )
            except (ValueError, OSError, subprocess.TimeoutExpired):
                pass
            self.stop.wait(0.5)

    def close(self):
        self.stop.set()
        self.thread.join(5)

    def summary(self, *, start_s=None, end_s=None):
        """Summarize all samples or an episode time window without additional device queries."""
        window = start_s is not None or end_s is not None
        samples = (
            [
                sample
                for sample in self.samples
                if (start_s is None or sample["monotonic_s"] >= start_s)
                and (end_s is None or sample["monotonic_s"] <= end_s)
            ]
            if window
            else self.samples
        )
        default = None if window else 0
        result = {
            "gpu_peak_mib": max((s["gpu_used_mib"] for s in samples), default=default),
            "gpu_peak_mib_by_nvml_index": self._gpu_memory_peaks(samples),
            "rss_peak_bytes": max((s["rss_bytes"] for s in samples), default=default),
        }
        if window:
            result["samples"] = len(samples)
        return result

    @staticmethod
    def _gpu_memory_peaks(samples):
        """Device totals indexed by NVML ID, not memory attributed to one process."""
        peaks = {}
        for sample in samples:
            for device, used in sample.get("gpu_used_mib_by_nvml_index", {}).items():
                peaks[device] = max(peaks.get(device, 0), used)
        return peaks

    @staticmethod
    def summarize_values(values):
        if not values:
            return {}
        values = sorted(values)
        return {
            "count": len(values),
            "mean": sum(values) / len(values),
            "p95": values[int((len(values) - 1) * 0.95)],
            "max": values[-1],
        }


def __getattr__(name):
    """Preserve historical imports while all environments use the common implementation."""
    if name in {"ParallelRun", "RBenchEnvironment", "EnvironmentSlot"}:
        from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment

        return EnvironmentSlot if name == "EnvironmentSlot" else RBenchEnvironment
    raise AttributeError(name)
