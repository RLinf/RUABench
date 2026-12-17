"""Share Isaac physics stepping while independently routing each environment's Agent requests."""

import mmap
import multiprocessing as mp
import os
import pickle
import subprocess
import threading
import time
import traceback
from dataclasses import dataclass
from importlib import import_module
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

from ruabench.core.clock import RealtimeOverrun
from ruabench.core.resources import fd_readiness
from ruabench.env.planner.arm_actions import pending_chunk_ids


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
        from ruabench.env.camera import CameraUtils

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
        self._recv_block = None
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

        if value.reusable and self._recv_block is not None and self._recv_block[0] == value.name:
            block = self._recv_block[1]
        else:
            if value.reusable and self._recv_block is not None:
                self._recv_block[1].close()
                self._recv_block = None
            block = SharedMemory(name=value.name)
            if (
                value.reusable
                and value.tracker_id
                and (os.fstat(resource_tracker.getfd()).st_ino != value.tracker_id)
            ):
                # An independently launched receiver must not own the sender's reusable allocation.
                resource_tracker.unregister(block._name, "shared_memory")
            if value.reusable:
                self._recv_block = (value.name, block)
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
        if self._recv_block is not None:
            self._recv_block[1].close()
            self._recv_block = None
        if self._block is not None:
            self._block.close()
            self._block = None
        self.connection.close()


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


def environment_worker(
    config,
    action_mode,
    source_factory,
    connection,
    *,
    environment_override,
    shared_replies,
    parent_pid=None,
):
    """Keep Isaac application creation and stepping on its process's main thread."""
    import numpy as np

    from ruabench.core.resources import watch_parent_process
    from ruabench.env.session import SimulationSession

    env_ref = [None]

    def _on_parent_exit():
        current = env_ref[0]
        if current is not None:
            current.infrastructure_error = current.infrastructure_error or "parent process exited"
            current.cancel()

    watchdog_stop = watch_parent_process(parent_pid, on_parent_exit=_on_parent_exit, grace_s=4.0)

    connection = shared_replies(connection, reuse_buffers=True)
    session = None
    env = None
    try:
        session = SimulationSession()
        if environment_override is not None:
            env = environment_override(
                config, session=session, source_factory=source_factory, action_mode=action_mode
            )
        else:
            env = session.create_environment(
                config, source_factory=source_factory, action_mode=action_mode
            )
        env_ref[0] = env
        env.collection_readiness = False
        pending = None
        env._iterator = None
        manual = False
        offline = config.run.mode == "offline"
        control_period_s = 1 / config.run.control_hz
        physics_hz = config.environment.simulation.physics_hz

        def observation_ready():
            # Ended slots have frozen observations. Remaining slots share one renderer.
            return (
                offline
                or not any(slot.active for slot in env.slots)
                or env.visual_observation_ready()
            )

        while True:
            if parent_pid is not None and os.getppid() != parent_pid:
                break
            ready = connection.poll()
            if not ready and (
                not manual
                or not env._initialized
                or (offline and pending is None)
                or env.infrastructure_error is not None
            ):
                ready = connection.poll(0.1)
            # The public SDK serializes RPCs; a deferred visual response owns this
            # connection until it completes, including across a queued reset.
            if ready and pending is None:
                operation, arguments = connection.recv()
                try:
                    if operation != "close" and env.infrastructure_error:
                        raise RuntimeError(env.infrastructure_error)
                    if operation == "close":
                        env.close()
                        connection.send(("ok", None))
                        break
                    if operation == "run":
                        report = env.run(**arguments, _retain=True)
                        connection.send(("ok", report))
                        continue
                    if operation == "reset":
                        if pending is not None:
                            raise RuntimeError("reset cannot interrupt a synchronous chunk request")
                        env._reset_selection(**arguments)
                        manual = True
                        env._manual = True
                        result = env.reset(**arguments)
                        if any(slot.actions is None for slot in env.slots):
                            setup_started = time.monotonic()
                            env.build_action_controllers()
                            env._finish_setup(setup_started)
                        if env._iterator is None:
                            env._iterator = env._iterations(resume=env.epoch is not None)
                        connection.send(("ok", result))
                    elif operation in {"action_spec", "observation_spec"}:
                        connection.send(("ok", getattr(env, operation)))
                    elif operation == "record_model_usage":
                        connection.send(("ok", env.record_model_usage(**arguments)))
                    elif operation == "observe":
                        if not manual or not env._initialized or observation_ready():
                            connection.send(("ok", env.observe(_transport=True)))
                        else:
                            pending = "observe"
                    elif operation in {"chunk_step", "finish"}:
                        if pending is not None:
                            raise RuntimeError("a step request is already active")
                        if operation == "finish":
                            env._finish_manual_actions()
                            # No action keys: complete this RPC when all slots reach a terminal.
                            pending = (None, 0, env.steps)
                        else:
                            keys, size = env._submit_chunk(arguments["actions"])
                            pending = (keys, size, env.steps)
                    else:
                        raise ValueError("unknown environment operation")
                except Exception:
                    connection.send(("error", traceback.format_exc()))
            if not manual or not env._initialized:
                continue
            if (
                not env.infrastructure_error
                and env._iterator is not None
                and any(s.active for s in env.slots)
            ):
                if not offline or pending is not None:
                    try:
                        next(env._iterator)
                    except StopIteration:
                        env._iterator = None
                    except RealtimeOverrun as exc:
                        env._invalidate_overrun(exc)
                        env._iterator = None
                    except Exception:
                        env.invalidate_remaining(traceback.format_exc())
                        env._iterator = None
            elif not ready and pending is None:
                connection.poll(0.01)
            if env.infrastructure_error:
                if pending is not None:
                    connection.send(("error", env.infrastructure_error))
                    pending = None
                continue
            if pending == "observe":
                if observation_ready():
                    connection.send(("ok", env.observe(_transport=True)))
                    pending = None
            elif pending is not None:
                keys, size, start = pending
                if keys is None:
                    finished = not any(slot.active for slot in env.slots)
                else:
                    finished = all(
                        key is None or not slot.active or key not in pending_chunk_ids(slot.actions)
                        for slot, key in zip(env.slots, keys)
                    )
                if any(not slot.valid for slot in env.slots):
                    failures = {slot.index: slot.outcome for slot in env.slots if not slot.valid}
                    connection.send(("error", f"action execution failed: {failures}"))
                    pending = None
                elif finished and observation_ready():
                    observation = env.observe(_transport=True)
                    info = env._info()
                    terminated = np.asarray(
                        [not s.active and s.outcome in {"success", "failure"} for s in env.slots]
                    )
                    truncated = np.asarray(
                        [
                            not s.active and s.outcome not in {"success", "failure"}
                            for s in env.slots
                        ]
                    )
                    reward = env._reward(info["success"])
                    if keys is None:
                        connection.send(("ok", (observation, reward, terminated, truncated, info)))
                        pending = None
                        continue
                    mask = np.zeros((len(env.slots), size), dtype=bool)
                    duration = np.zeros((len(env.slots), size), dtype=np.float64)
                    step_rewards = np.zeros((len(env.slots), size), dtype=np.float32)
                    step_term = np.zeros_like(mask)
                    step_trunc = np.zeros_like(mask)
                    for slot, key in zip(env.slots, keys):
                        records = env._action_records.pop(key, []) if key else []
                        elapsed = (env.steps - slot.start_step) / physics_hz
                        for record in records:
                            j = record["index"]
                            mask[slot.index, j] = True
                            duration[slot.index, j] = max(
                                0,
                                min(
                                    control_period_s,
                                    elapsed - record["execution_start_sim_s"],
                                ),
                            )
                        valid = np.flatnonzero(mask[slot.index])
                        if len(valid):
                            j = valid[-1]
                            step_rewards[slot.index, j] = reward[slot.index]
                            step_term[slot.index, j] = terminated[slot.index]
                            step_trunc[slot.index, j] = truncated[slot.index]
                    info["chunk"] = {
                        "valid_mask": mask,
                        "executed_actions": mask.sum(axis=1),
                        "duration_s": duration,
                        "rewards": step_rewards,
                        "terminated": step_term,
                        "truncated": step_trunc,
                        "elapsed_sim_time_s": np.full(
                            len(env.slots),
                            (env.steps - start) / physics_hz,
                        ),
                    }
                    connection.send(("ok", (observation, reward, terminated, truncated, info)))
                    pending = None
            if (
                env._iterator is None
                and not env.infrastructure_error
                and any(s.active for s in env.slots)
            ):
                # A partial reset after every previous slot terminated starts another run segment.
                env._iterator = env._iterations(resume=True)
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        try:
            connection.send(("error", traceback.format_exc()))
        except (EOFError, BrokenPipeError):
            pass
    finally:
        try:
            try:
                if env is not None:
                    env.close()
            finally:
                try:
                    connection.close()
                finally:
                    if session is not None:
                        session.close()
        finally:
            if watchdog_stop is not None:
                watchdog_stop.set()


class RemoteEnvClient:
    """Own the caller-side worker process, shared-memory pipe, and serialized RPCs."""

    def __init__(self, connection, process, *, rpc_lock=None):
        self.connection = connection
        self.process = process
        self.rpc_lock = rpc_lock if rpc_lock is not None else threading.Lock()
        self.closed = False
        self._join_done = None

    @classmethod
    def spawn(cls, *, worker, args, name="RUABenchEnvironment", parent_pid=None):
        context = mp.get_context("spawn")
        connection, remote = context.Pipe()
        shared = SharedReplies(connection, reuse_buffers=True)
        worker_args = (*args, remote, parent_pid) if parent_pid is not None else (*args, remote)
        process = context.Process(
            target=worker,
            args=worker_args,
            name=name,
        )
        process.start()
        remote.close()
        return cls(shared, process)

    def call(self, operation, **arguments):
        with self.rpc_lock:
            return self.exchange(operation, arguments)

    def exchange(self, operation, arguments):
        if self.closed:
            raise RuntimeError("environment is closed")
        self.connection.send((operation, arguments))
        while not self.connection.poll(0.1):
            if not self.process.is_alive():
                raise RuntimeError(f"simulation worker exited ({self.process.exitcode})")
        reply = self.connection.recv()
        if reply[0] == "error":
            raise RuntimeError(reply[1])
        return reply[1]

    def _join_process(self):
        self.process.join(timeout=30)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=10)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(timeout=5)
        if not self.process.is_alive():
            self.process.close()

    def close(self):
        wait_event = None
        join_done = None
        should_join = False
        try:
            with self.rpc_lock:
                if self.closed:
                    wait_event = self._join_done
                else:
                    join_done = threading.Event()
                    should_join = True
                    self._join_done = join_done
                    try:
                        if self.process.is_alive():
                            self.exchange("close", {})
                    finally:
                        self.closed = True
                        self.connection.close()
        finally:
            if should_join:
                try:
                    self._join_process()
                finally:
                    join_done.set()
        if wait_event is not None:
            wait_event.wait()


def _rpc(self, operation, **arguments):
    client = getattr(self, "_remote_client", None)
    if client is not None:
        return client.call(operation, **arguments)
    with self._rpc_lock:
        return self._exchange(operation, arguments)


def _exchange(self, operation, arguments):
    client = getattr(self, "_remote_client", None)
    if client is not None:
        return client.exchange(operation, arguments)
    if self._closed:
        raise RuntimeError("environment is closed")
    self._connection.send((operation, arguments))
    while not self._connection.poll(0.1):
        if not self._process.is_alive():
            raise RuntimeError(f"simulation worker exited ({self._process.exitcode})")
    reply = self._connection.recv()
    if reply[0] == "error":
        raise RuntimeError(reply[1])
    return reply[1]


def __getattr__(name):
    """Preserve historical imports while all environments use the common implementation."""
    if name in {"ParallelRun", "RUABenchEnvironment", "EnvironmentSlot"}:
        environment = import_module("ruabench.runner.environment")
        return getattr(environment, "RUABenchEnvironment" if name == "ParallelRun" else name)
    raise AttributeError(name)
