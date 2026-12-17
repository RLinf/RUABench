"""Run a model factory through the same interactive environment API as Agents.

The worker still owns model imports. This client only observes, predicts and
executes native chunks; InteractiveBridge owns timing, feedback and termination.
"""

import asyncio
import gc
import inspect
import json
import logging
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

from ruabench.core.resources import fd_readiness, watch_parent_process
from ruabench.runner.vla_adapter import is_policy_finish


class AgentProcess:
    DRAIN_TIMEOUT_S = 5.0

    def __init__(self, count, factory, *, metered_envs=()):
        ctx = mp.get_context("spawn")
        self.requests, self.replies = ctx.Queue(2 * count), ctx.Queue(2 * count + 1)
        self._publish_lock = threading.Lock()
        self._closing = False
        self.process = ctx.Process(
            target=AgentProcess._run,
            args=(factory, self.requests, self.replies, count, metered_envs, os.getpid()),
            name="RUABenchAgents",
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
        did_not_exit = False
        forced = False
        if self.process.is_alive():
            forced = True
            self.process.terminate()
            self.process.join(5)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(5)
            did_not_exit = self.process.is_alive()
        for channel in (self.requests, self.replies):
            while True:
                try:
                    message = channel.get_nowait()
                    if channel is self.replies:
                        collect(message)
                except queue.Empty:
                    break
            if forced:
                channel.cancel_join_thread()
            channel.close()
            if not forced:
                channel.join_thread()
        self.requests = self.replies = None
        if not self.process.is_alive():
            self.process.close()
        self._exit_ready = None
        self.closed = True
        gc.collect()
        if did_not_exit:
            raise RuntimeError("agent worker did not exit")
        return late_replies

    @staticmethod
    def _run(factory, requests, replies, count, metered_envs, parent_pid=None):
        """Load policy models in the worker, outside the simulation thread."""

        watchdog_stop = watch_parent_process(parent_pid, grace_s=3.0)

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
                from ruabench.runner.evaluation.metrics.usage import capture_usage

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
                        if isinstance(value, dict):
                            value = value.copy()
                            for field in (
                                "model_inference_s",
                                "world_rollout_s",
                                "action_decode_s",
                            ):
                                if field in value:
                                    result[field] = value.pop(field)
                        result.update(type="reply", trajectory=value)
                    except Exception as exc:
                        from ruabench.runner.evaluation.drain import remote_work_unconfirmed

                        result.update(
                            type="error",
                            error=str(exc),
                            remote_work_unconfirmed=remote_work_unconfirmed(exc),
                        )
                if ledger.enabled:
                    result["model_usage"] = ledger.to_dict()["entries"]
                result.update(inference_started_s=started, returned_s=time.monotonic())
                replies.put_nowait(result)

            def _next_request():
                while True:
                    if parent_pid is not None and os.getppid() != parent_pid:
                        return None
                    try:
                        return requests.get(timeout=0.5)
                    except queue.Empty:
                        continue

            while True:
                request = await asyncio.to_thread(_next_request)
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
            if parent_pid is None or os.getppid() == parent_pid:
                replies.put({"type": "worker_error", "error": repr(exc)})
        finally:
            if watchdog_stop is not None:
                watchdog_stop.set()


class PolicyFailure(ValueError):
    """The model returned an error or a prediction that cannot be executed."""


class InteractivePolicyClient:
    def __init__(self, bridge, factory, output, *, worker=None):
        self.bridge = bridge
        self.owns_worker = worker is None
        self.worker = AgentProcess(1, factory) if worker is None else worker
        self.output = Path(output)
        self.error = None
        self.thread = threading.Thread(target=self._run, name="vla-interactive", daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        try:
            metadata = self.bridge.get_metadata(timeout_s=900)
            if self.bridge.closed.is_set():
                return
            self.output.mkdir(parents=True, exist_ok=True)
            with (self.output / "policy-events.jsonl").open("a") as log:
                self._write(log, type="policy_metadata", metadata=metadata)
                self.evaluate(log)
        except Exception as exc:
            # A native terminal verdict may arrive while a client is awaiting RPC.
            if not self.bridge.closed.is_set():
                logging.getLogger(__name__).warning("Policy client failed: %s", exc)
                self.error = exc
                self.bridge.policy_failure = isinstance(exc, PolicyFailure)
                self.bridge.policy_error = str(exc)
                self.bridge.close(f"policy client failed: {exc}")

    def evaluate(self, log):
        observation = self.bridge.call("observe")
        self.identity = {key: observation[key] for key in ("env_id", "episode_id")}
        sequence = 0
        while observation["status"]["active"] and not self.bridge.closed.is_set():
            request = {**observation, "request_id": sequence}
            if not self.worker.publish(request):
                raise RuntimeError("policy worker request queue is full")
            self._write(
                log,
                type="inference_requested",
                request_id=sequence,
                sim_time_s=observation["sim_time_s"],
                captured_sim_time_s=observation["captured_sim_time_s"],
            )
            reply = None
            while not self.bridge.closed.is_set() and reply is None:
                for value in self.worker.poll():
                    if value.get("type") == "worker_error":
                        raise RuntimeError(value.get("error", "policy worker failed"))
                    if any(
                        value.get(k) != request[k] for k in ("env_id", "episode_id", "request_id")
                    ):
                        raise ValueError("policy reply does not match the observation")
                    reply = value
                if reply is None:
                    self.bridge.closed.wait(0.001)
            if reply is None or self.bridge.closed.is_set():
                return
            # Read public proprioception to measure whether reasoning advanced time.
            state = self.bridge.call("motion_state")
            self._write(
                log,
                type="inference_returned",
                request_id=sequence,
                sim_time_s=state["sim_time_s"],
                inference_s=reply["returned_s"] - reply["inference_started_s"],
            )
            if not state["status"]["active"]:
                return
            if reply["type"] != "reply":
                if reply.get("error_kind") == "initialization":
                    raise RuntimeError(
                        f"policy initialization: {reply.get('error', 'unknown error')}"
                    )
                raise PolicyFailure(reply.get("error", "policy inference failed"))
            prediction = reply["trajectory"]
            if is_policy_finish(prediction):
                self.bridge.call(
                    "finish",
                    {"env_id": request["env_id"], "episode_id": request["episode_id"]},
                    timeout_s=None,
                )
                return
            if (
                not isinstance(prediction, dict)
                or len({"actions", "arms"} & prediction.keys()) != 1
            ):
                raise PolicyFailure(
                    "interactive VLA requires one native single-arm or named-arm payload"
                )
            try:
                observation = self.bridge.call(
                    "execute",
                    {
                        **prediction,
                        "env_id": request["env_id"],
                        "episode_id": request["episode_id"],
                        "observed_sim_time_s": request["captured_sim_time_s"],
                    },
                )
            except (ValueError, TypeError, KeyError) as exc:
                raise PolicyFailure(str(exc)) from exc
            self._write(
                log,
                type="execute_returned",
                request_id=sequence,
                sim_time_s=observation["sim_time_s"],
                status=observation["status"],
                action_result=observation.get("action_result"),
            )
            sequence += 1

    def _write(self, log, **event):
        log.write(
            json.dumps({**getattr(self, "identity", {}), **event, "monotonic_s": time.monotonic()})
            + "\n"
        )
        log.flush()

    def close(self):
        self.bridge.close()
        if self.thread.ident is not None:
            self.thread.join(timeout=5)
        if self.owns_worker:
            self.worker.close()
        if self.thread.is_alive():
            raise RuntimeError("interactive policy client did not stop")


class PolicyWorkerRouter:
    """Demultiplex one worker's replies without letting clients steal replies."""

    def __init__(self, count, factory, *, metered_envs=()):
        self.factory = factory
        self.metered_envs = metered_envs
        self.worker = None
        self.clients = []
        self.closed = False
        self.metric_events = []
        self.lock = threading.Lock()
        self.replies = [[] for _ in range(count)]

    def start(self):
        if self.worker is None:
            self.worker = AgentProcess(
                len(self.replies), self.factory, metered_envs=self.metered_envs
            )
        return self.worker

    def _receipt(self, reply):
        # Keep only accounting fields. Images and action chunks belong to the client.
        self.metric_events.append(
            {
                k: reply[k]
                for k in (
                    "env_id",
                    "episode_id",
                    "request_id",
                    "type",
                    "inference_started_s",
                    "returned_s",
                    "model_inference_s",
                    "world_rollout_s",
                    "action_decode_s",
                    "model_usage",
                    "remote_work_unconfirmed",
                )
                if k in reply
            }
        )

    def apply_metrics(self, slots):
        # Only the physics owner changes EpisodeMetrics, including during shutdown.
        with self.lock:
            events, self.metric_events = self.metric_events, []
        for event in events:
            slot = slots[event["env_id"]]
            if slot.episode_id == event["episode_id"]:
                if event["type"] == "requested":
                    slot.metrics.policy_requested(event["request_id"], event["sim_time_s"])
                else:
                    slot.metrics.policy_returned(event)

    def endpoint(self, env_id):
        router = self

        class Endpoint:
            def publish(self, request):
                if request.get("env_id") != env_id:
                    raise ValueError("policy request belongs to another environment")
                with router.lock:
                    if not router.worker.publish(request):
                        return False
                    router.metric_events.append(
                        {
                            "type": "requested",
                            "env_id": env_id,
                            "episode_id": request["episode_id"],
                            "request_id": request["request_id"],
                            "sim_time_s": request.get("sim_time_s"),
                        }
                    )
                    return True

            def poll(self):
                with router.lock:
                    for reply in router.worker.poll():
                        index = reply.get("env_id")
                        if (
                            isinstance(index, (bool, np.bool_))
                            or not isinstance(index, (int, np.integer))
                            or not 0 <= index < len(router.replies)
                        ):
                            raise RuntimeError("policy worker returned an invalid environment")
                        router._receipt(reply)
                        router.replies[index].append(reply)
                    result, router.replies[env_id] = router.replies[env_id], []
                    return result

        return Endpoint()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            for client in self.clients:
                client.close()
        finally:
            if self.worker is not None:
                for reply in self.worker.close() or ():
                    self._receipt(reply)


def run_policy(run, *, retain=False):
    """Shared CLI/SDK owner lifecycle for one or many model-controlled slots."""
    from ruabench.runner.interactive import InteractiveBridgeGroup

    factory = run.factory
    bridge = InteractiveBridgeGroup(len(run.seeds))
    metered = tuple(
        i for i, config in enumerate(run.episode_configs) if run._method_kind(config) == "agent"
    )
    router = PolicyWorkerRouter(len(run.seeds), factory, metered_envs=metered)
    clients = router.clients
    previous_bridge = run.command_bridge
    try:
        run.factory = None
        run._policy_router = router
        run.command_bridge = bridge
        for i, endpoint in enumerate(bridge.bridges):
            directory = Path(run.output) / f"env_{i}"
            clients.append(
                InteractivePolicyClient(endpoint, factory, directory, worker=router.endpoint(i))
            )
        for client in clients:
            client.start()
        if run._initialized:
            # SDK reset/step -> policy handoff reuses the world, not old routing state.
            started = time.monotonic()
            for slot in run.slots:
                slot.actions.cancel()
                slot.actions.fixed_action_period = False
            bridge.prepare(run)
            run._finish_setup(started)
        result = run.run(_retain=retain)
        for client in clients:
            if client.error is not None and not isinstance(client.error, PolicyFailure):
                raise RuntimeError(f"interactive policy failed: {client.error}") from client.error
        return result
    finally:
        bridge.close()
        try:
            router.close()
        finally:
            run._policy_router = None
            run.factory = factory
            run.command_bridge = previous_bridge
