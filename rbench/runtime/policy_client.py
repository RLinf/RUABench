"""Run a model factory through the same interactive environment API as Agents.

The worker still owns model imports. This client only observes, predicts and
executes native chunks; InteractiveBridge owns timing, feedback and termination.
"""

import json
import threading
import time
from pathlib import Path

from rbench.runtime.parallel import AgentProcess
from rbench.runtime.vla import is_policy_finish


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
            if not isinstance(prediction, dict) or "actions" not in prediction:
                raise PolicyFailure("interactive VLA requires a native actions payload")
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
                    "returned_s",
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
                    slot.metrics.outstanding = event["request_id"]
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
                        }
                    )
                    return True

            def poll(self):
                with router.lock:
                    for reply in router.worker.poll():
                        index = reply.get("env_id")
                        if type(index) is not int or not 0 <= index < len(router.replies):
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
    from rbench.runtime.interactive import InteractiveBridgeGroup

    factory = run.factory
    bridge = InteractiveBridgeGroup(len(run.seeds))
    metered = tuple(
        i for i, config in enumerate(run.episode_configs) if run._method_kind(config) == "agent"
    )
    router = PolicyWorkerRouter(len(run.seeds), factory, metered_envs=metered)
    clients = router.clients
    previous_bridge = run.command_bridge
    try:
        if run.agent is not None:
            run.agent.close()
            run.agent = None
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
