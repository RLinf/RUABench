"""Planner and IK subprocess transport and worker protocol."""

import json
import time
from concurrent.futures import Future
from math import isfinite
from pathlib import Path
from time import monotonic

from ruabench.env.planner.curobo.backend import CuroboBackend
from ruabench.env.planner.curobo.model import IKBackend, model_identity


class ProcessPlanner:
    """JSON worker with bounded queues; submit/poll never wait for CUDA planning."""

    # Native planning retains separately bounded planning and execution phases.
    split_phase_timeouts = True

    def __init__(self, config, robot, output_dir, *, parallel=False, robots=None):
        import queue

        self.config, self.robot = dict(config), robot
        self.robots = list(robots) if robots is not None else [robot]
        self.parallel = parallel
        self.output_dir = Path(output_dir)
        self.process = None
        self.metadata = {}
        self.log = None
        self.requests, self.replies = queue.Queue(1), queue.Queue(8)
        self.closed = False
        self.error = None
        self.threads = []
        self.trace = None
        self._receipts = {}
        self.completion_receipt = None

    worker_kind = "planner"
    _reply_clock = staticmethod(monotonic)

    def start(self, scene=None, current=None):
        import os
        import subprocess
        import threading
        import time
        from queue import Empty

        if self.process is not None or self.closed:
            raise RuntimeError("planner cannot start twice")
        if not self.config.get("python") or not Path(self.config["python"]).is_file():
            raise FileNotFoundError("robot.motion.python must name the existing cuRobo interpreter")
        cache = self.config.get("cache_dir") or str(self.output_dir / "planner-cache")
        self.config["cache_dir"] = cache
        if not cache or not str(Path(cache).resolve()).isascii():
            raise ValueError("robot.motion.cache_dir must be an ASCII directory")

        from ruabench.core.resources import (
            compiler_environment,
            simulation_cpu_affinity,
            temporary_paths,
        )

        environment = compiler_environment(os.environ)
        if environment.get("RUABENCH_PLANNER_TRACE") == "1":
            from ruabench.env.planner.curobo.trace import PlannerTrace

            trace_root = self.output_dir / "planner-trace"
            trace_root.mkdir(exist_ok=False)
            self.trace = PlannerTrace(trace_root, "client")
            environment["RUABENCH_PLANNER_TRACE_DIR"] = str(trace_root.resolve())
        else:
            environment.pop("RUABENCH_PLANNER_TRACE_DIR", None)
        self.log = (self.output_dir / "planner.log").open("w", encoding="utf-8")
        environment["PYTHONUNBUFFERED"] = "1"
        environment["RUABENCH_PARENT_PID"] = str(os.getpid())
        (self.output_dir / "planner-environment.json").write_text(
            json.dumps(temporary_paths(environment), indent=2) + "\n", encoding="utf-8"
        )
        if self.parallel:
            environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        environment["PYTHONPATH"] = (
            str(Path(__file__).resolve().parents[4])
            + os.pathsep
            + environment.get("PYTHONPATH", "")
        )
        # cuRobo geometry kernels still use implicit CUDA 0; mask only the new worker.
        ordinal = int(self.config["device"].split(":")[-1]) if ":" in self.config["device"] else 0
        visible = environment.get("CUDA_VISIBLE_DEVICES")
        environment["CUDA_VISIBLE_DEVICES"] = (
            str(ordinal) if visible is None else visible.split(",")[ordinal].strip()
        )
        import numpy as np

        worker_config = {**self.config, "device": "cuda:0"}
        for key, value in worker_config.items():
            if isinstance(value, np.integer):
                worker_config[key] = int(value)
            elif isinstance(value, np.floating):
                worker_config[key] = float(value)
        # Spawn with the worker mask so even threads created during imports inherit it.
        with simulation_cpu_affinity(worker=self.worker_kind):
            self.process = subprocess.Popen(
                # -m normally prepends cwd ahead of PYTHONPATH. A caller launched
                # from a different checkout would then load that checkout's worker
                # instead of the package that owns this transport. Python >=3.11
                # safe-path mode honors our explicit package root without changing
                # cwd (and therefore without reinterpreting relative cache paths).
                [self.config["python"], "-P", "-m", "ruabench.env.planner.curobo"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                text=True,
                encoding="utf-8",
                env=environment,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            self.threads = [
                threading.Thread(target=self._write, daemon=True),
                threading.Thread(target=self._read, daemon=True),
            ]
            for thread in self.threads:
                thread.start()
        self.requests.put_nowait(
            {
                "type": "initialize",
                "worker_kind": self.worker_kind,
                "parallel": self.parallel,
                "config": worker_config,
                "robot": self.robot,
                "robots": self.robots,
                "scene": scene,
                "identity": getattr(self, "request_identity", None),
                "current": current,
            }
        )
        deadline = time.monotonic() + self.config["startup_timeout_s"]
        while time.monotonic() < deadline:
            self._check()
            try:
                reply = self.replies.get(timeout=0.05)
            except Empty:
                continue
            if reply.get("type") != "ready":
                raise RuntimeError(reply.get("error", "planner initialization failed"))
            self.metadata = {**reply["metadata"], "requested_device": self.config["device"]}
            return
        raise TimeoutError("planner startup timeout")

    def warm_world(self, scene):
        import time
        from queue import Empty

        if scene is None or not scene.get("world"):
            return
        self._check()
        self.requests.put_nowait({"type": "warm_world", "scene": scene})
        deadline = time.monotonic() + self.config["startup_timeout_s"]
        while time.monotonic() < deadline:
            self._check()
            try:
                reply = self.replies.get(timeout=0.05)
            except Empty:
                continue
            if reply.get("type") != "warmed":
                raise RuntimeError(reply.get("error", "planner world warmup failed"))
            return
        raise TimeoutError("planner world warmup timeout")

    def _check(self):
        if (
            self.error
            or self.closed
            or (self.process is not None and self.process.poll() is not None)
        ):
            raise RuntimeError(self.error or "planner process unavailable")

    def _write(self):
        from queue import Empty

        try:
            while True:
                try:
                    packet = self.requests.get(timeout=0.1)
                except Empty:
                    continue
                if packet is None:
                    self.process.stdin.close()
                    return
                wire = json.dumps(packet, allow_nan=False) + "\n"
                trace = getattr(self, "trace", None)
                if trace:
                    trace.packet("send", wire)
                self.process.stdin.write(wire)
                self.process.stdin.flush()
                if trace:
                    trace.event("flushed", command_id=packet.get("command_id"))
        except Exception as error:
            self.error = str(error)
        finally:
            if not self.process.stdin.closed:
                self.process.stdin.close()

    def _read(self):
        from queue import Full

        try:
            for line in self.process.stdout:
                if not line.startswith("RUABENCH_REPLY "):
                    self.log.write(line)
                    continue
                try:
                    trace = getattr(self, "trace", None)
                    if trace:
                        trace.packet("received", line.removeprefix("RUABENCH_REPLY "))
                    reply = json.loads(line.removeprefix("RUABENCH_REPLY "))
                    receipt = self._receipts.pop(reply.get("command_id"), None)
                    if receipt is not None:
                        receipt.set_result(self._reply_clock())
                    self.replies.put_nowait(reply)
                except Full:
                    raise RuntimeError("planner reply queue full") from None
        except Exception as error:
            self.error = str(error)

    def _submit_with_receipt(self, packet):
        # Install before publishing: a fast local worker may reply immediately.
        command_id = packet["command_id"]
        receipt = Future()
        self._receipts[command_id] = receipt
        try:
            self.requests.put_nowait(packet)
        except Exception:
            self._receipts.pop(command_id, None)
            raise
        self.completion_receipt = receipt
        return receipt

    def submit(self, command_id, goal, current, scene, *, robot=None):
        from dataclasses import asdict

        from ruabench.core.types import EEGoal, JointGoal

        self._check()
        if not isinstance(goal, (EEGoal, JointGoal)):
            raise ValueError("planner accepts EE or qpos goals")
        trace = getattr(self, "trace", None)
        if trace:
            trace.event("submitted", command_id=command_id)
        return self._submit_with_receipt(
            {
                "command_id": command_id,
                "kind": "ee" if isinstance(goal, EEGoal) else "qpos",
                "robot": robot,
                "goal": asdict(goal),
                "current_positions_rad": list(current),
                "scene": scene,
                "identity": getattr(self, "request_identity", None),
            }
        )

    def poll(self):
        from queue import Empty

        self._check()
        try:
            return self.replies.get_nowait()
        except Empty:
            return None

    def close(self):
        if self.closed:
            return
        self.closed = True
        import subprocess

        try:
            if self.process is not None:
                if self.process.poll() is None:
                    # Prefer EOF so an active shared-MPS solve can finish normally.
                    self.requests.put(None, timeout=2)
                try:
                    self.process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    # The episode is already stopped. Escalate teardown below
                    # without replacing its result with a graceful-exit timeout.
                    # Failure to reap the process still propagates from finally.
                    self.metadata["shutdown_escalated"] = True
                    trace = getattr(self, "trace", None)
                    if trace:
                        trace.event("shutdown_escalated", reason="graceful_exit_timeout")
        finally:
            try:
                if self.process is not None and self.process.poll() is None:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=5)
            finally:
                if self.process is not None:
                    for stream in (self.process.stdin, self.process.stdout):
                        stream.close()
                for thread in self.threads:
                    thread.join(timeout=2)
                if self.log is not None:
                    self.log.close()


class ProcessIK(ProcessPlanner):
    """Independent pose-to-joints worker using the existing process transport."""

    worker_kind = "ik"

    def start(self, *, current):
        from copy import deepcopy

        self._initial_robot = deepcopy(self.robot)
        super().start(current=current)

    def submit(self, command_id, goal, current):
        from ruabench.core.types import EEGoal

        if not isinstance(goal, EEGoal):
            raise ValueError("IK accepts EE goals")
        if goal.robot_id != self.robot["robot_id"] or goal.tool_frame != self.robot["tool_frame"]:
            raise ValueError("IK goal must use the configured robot and TCP")
        self._check()
        from copy import deepcopy

        # EEGoal and Pose are frozen and own tuples; do not recursively copy their scalars.
        packet = dict(
            command_id=command_id,
            goal={**vars(goal), "pose": dict(vars(goal.pose))},
            current_positions_rad=list(current),
        )
        # The worker already owns its startup robot; retain per-request overrides when it changes.
        if self.robot != getattr(self, "_initial_robot", None):
            packet["robot"] = deepcopy(self.robot)
        return self._submit_with_receipt(packet)


class SharedIKHandle:
    """Per-arm handle multiplexing EE IK solves onto one slot-shared ProcessIK worker."""

    def __init__(self, worker, robot):
        from collections import deque
        from copy import deepcopy

        self.worker = worker
        self.robot = deepcopy(robot)
        self.arm_id = robot["robot_id"]
        self.closed = False
        self._replies = deque()

    @property
    def process(self):
        return self.worker.process

    @property
    def metadata(self):
        return self.worker.metadata

    def submit(self, command_id, goal, current):
        from copy import deepcopy

        from ruabench.core.types import EEGoal

        if self.closed:
            raise RuntimeError("IK process unavailable")
        if not isinstance(goal, EEGoal):
            raise ValueError("IK accepts EE goals")
        if goal.robot_id != self.robot["robot_id"] or goal.tool_frame != self.robot["tool_frame"]:
            raise ValueError("IK goal must use the configured robot and TCP")
        self.worker._check()
        packet = dict(
            command_id=command_id,
            identity=self.arm_id,
            goal={**vars(goal), "pose": dict(vars(goal.pose))},
            current_positions_rad=list(current),
        )
        if self.robot != getattr(self.worker, "_initial_robot", None):
            packet["robot"] = deepcopy(self.robot)
        self.worker.requests.put_nowait(packet)

    def poll(self):
        if self.closed:
            raise RuntimeError("IK process unavailable")
        self.worker.pump()
        return self._replies.popleft() if self._replies else None

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._replies.clear()
        self.worker._release_handle(self.arm_id)


class SharedIKWorker(ProcessIK):
    """Slot-shared IK subprocess serving homogeneous arms without duplicating CUDA contexts."""

    def __init__(self, config, robot, output_dir):
        import queue

        super().__init__(config, robot, output_dir)
        self.requests = queue.Queue(16)
        self.replies = queue.Queue(16)
        self._handles = {}
        self._open_arms = set()

    def handle(self, robot):
        if model_identity(robot)[1:] != model_identity(self.robot)[1:]:
            raise ValueError("shared IK requires identical planner model, joints, and tool frame")
        arm_id = robot["robot_id"]
        if arm_id in self._open_arms:
            raise ValueError(f"duplicate shared IK handle for arm {arm_id}")
        handle = SharedIKHandle(self, robot)
        self._handles[arm_id] = handle
        self._open_arms.add(arm_id)
        return handle

    def pump(self):
        from queue import Empty

        self._check()
        while True:
            try:
                reply = self.replies.get_nowait()
            except Empty:
                return
            identity = reply.get("identity")
            target = self._handles.get(identity)
            if target is None and len(self._handles) == 1:
                target = next(iter(self._handles.values()))
            if target is None:
                raise RuntimeError(f"shared IK reply missing valid arm identity: {identity!r}")
            if not target.closed:
                target._replies.append(reply)

    def _release_handle(self, arm_id):
        self._open_arms.discard(arm_id)
        if not self._open_arms:
            self.close()


def worker_main():
    import os
    import sys
    import tempfile

    from ruabench.core.resources import temporary_paths, watch_parent_process
    from ruabench.env.planner.curobo.trace import worker_trace

    raw_parent = os.environ.get("RUABENCH_PARENT_PID", "")
    parent_pid = int(raw_parent) if raw_parent.isdigit() else None
    watchdog_stop = watch_parent_process(parent_pid, grace_s=3.0)

    # stderr only: stdout is the planner protocol. This executes before importing
    # torch/cuRobo/Warp and their compiler subprocesses inherit these variables.
    print(
        "RUABENCH_COMPILER_ENV "
        + json.dumps({**temporary_paths(os.environ), "gettempdir": tempfile.gettempdir()}),
        file=sys.stderr,
        flush=True,
    )

    backend, parallel_mode = None, False
    trace = worker_trace()

    def reply(value):
        wire = json.dumps(value, allow_nan=False)
        if trace:
            trace.packet("reply", wire + "\n")
        print("RUABENCH_REPLY " + wire, flush=True)

    try:
        for line in sys.stdin:
            packet = json.loads(line)
            if trace:
                trace.packet("received", line)
                request_started = time.monotonic_ns()
                trace.event("request_started", command_id=packet.get("command_id"))
            try:
                if packet.get("type") == "initialize":
                    if packet.get("worker_kind") == "ik":
                        backend = IKBackend(packet["config"], packet["robot"])
                        backend.warm(packet["current"])
                        reply({"type": "ready", "metadata": backend.metadata})
                        continue
                    parallel_mode = packet.get("parallel", False)
                    if parallel_mode:
                        import torch

                        torch.set_num_threads(1)
                        torch.set_num_interop_threads(1)
                    backend = CuroboBackend(
                        packet["config"],
                        packet.get("robots", [packet["robot"]]),
                        initial_scene=packet.get("scene"),
                        parallel=parallel_mode,
                    )
                    backend.diagnostic_trace = trace
                    if packet.get("scene") is not None:
                        planner = backend.planners[packet["robot"]["robot_id"]]
                        backend._update_world(planner, packet["scene"]["world"])
                        warm = backend.plan(
                            {
                                "command_id": -1,
                                "kind": "qpos",
                                "goal": {
                                    "robot_id": packet["robot"]["robot_id"],
                                    "joint_names": packet["robot"]["joint_names"],
                                    "positions_rad": packet["current"],
                                },
                                "current_positions_rad": packet["current"],
                                "scene": packet["scene"],
                            }
                        )
                        if not warm["success"]:
                            raise RuntimeError(
                                f"scene warmup rejected current robot state: {warm.get('error')}"
                            )
                    if parallel_mode:
                        backend.prewarm_scene(packet["scene"], packet["current"], packet["robot"])
                        backend.metadata.update(
                            torch_threads=backend.torch.get_num_threads(),
                            torch_interop_threads=backend.torch.get_num_interop_threads(),
                        )
                    reply({"type": "ready", "metadata": backend.metadata})
                elif packet.get("type") == "warm_world":
                    if backend is None:
                        raise RuntimeError("planner not initialized")
                    if not isinstance(backend, IKBackend) and packet.get("scene") is not None:
                        normalized = backend.SceneCfg.create(
                            packet["scene"]["world"]
                        ).get_collision_check_world()
                        for cached_planner in backend.planner_cache.values():
                            cached_planner.update_world(normalized)
                        backend.torch.cuda.synchronize(backend.device.device)
                    reply({"type": "warmed"})
                else:
                    if backend is None:
                        raise RuntimeError("planner not initialized")
                    if isinstance(backend, IKBackend):
                        reply(
                            {
                                **backend.solve(packet),
                                "command_id": packet["command_id"],
                                "identity": packet.get("identity"),
                            }
                        )
                        continue
                    if packet.get("robot") is not None:
                        robot = packet["robot"]
                        if model_identity(robot) != model_identity(
                            backend.robots[robot["robot_id"]]
                        ):
                            raise ValueError("planner request changed the initialized robot model")
                        backend.robots[robot["robot_id"]] = robot
                    import os

                    test_delay = float(os.environ.get("RUABENCH_PLANNER_TEST_DELAY_S", "0"))
                    if not isfinite(test_delay) or not 0 <= test_delay <= 2:
                        raise ValueError("planner test delay must be in 0..2 seconds")
                    if test_delay:
                        if trace:
                            trace.event(
                                "test_delay_started",
                                command_id=packet["command_id"],
                                requested_delay_s=test_delay,
                            )
                        time.sleep(test_delay)
                        if trace:
                            trace.event("test_delay_finished", command_id=packet["command_id"])
                    reply(
                        {
                            **backend.plan(packet),
                            "command_id": packet["command_id"],
                            "identity": packet.get("identity"),
                        }
                    )
            except Exception as error:
                import traceback

                traceback.print_exc(file=sys.stderr)
                reply(
                    {
                        "success": False,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                        "command_id": packet.get("command_id"),
                        "identity": packet.get("identity"),
                    }
                )
            finally:
                if trace:
                    trace.event(
                        "request_finished",
                        command_id=packet.get("command_id"),
                        request_wall_s=(time.monotonic_ns() - request_started) / 1e9,
                    )
    finally:
        try:
            if backend:
                if backend.torch.cuda.is_initialized():
                    backend.torch.cuda.synchronize(backend.device.device)
                backend.close()
        finally:
            if watchdog_stop is not None:
                watchdog_stop.set()
