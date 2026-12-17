"""Run native RUABench on the main thread; RPC workers only submit requests."""

import _thread
import argparse
import inspect
import math
import os
import signal
import threading
import time

from robots._ruabench_common.environment import DEFAULT_FINAL_EVALUATION_TIMEOUT_S

try:
    from rpent.robots.components.env_facade_base import BaseEnvFacade
except ModuleNotFoundError as exc:
    if exc.name != "rpent.robots.components":
        raise
    from rpent.components.env.facade import BaseEnvFacade


class RUABenchEnvFacade(BaseEnvFacade):
    def __init__(self, bridge, *, final_evaluation_timeout_s=DEFAULT_FINAL_EVALUATION_TIMEOUT_S):
        if not math.isfinite(final_evaluation_timeout_s) or final_evaluation_timeout_s <= 0:
            raise ValueError("final evaluation timeout must be positive and finite")
        self.final_evaluation_timeout_s = final_evaluation_timeout_s
        self._pending_receipts = set()
        self._acknowledged_receipts = set()
        self.bridge = bridge
        self._environment_locks = {}
        self._environment_locks_guard = threading.Lock()
        super().__init__()

    def _dispatch_nosession(self, method, args, kwargs):
        # The upstream facade has one global writer lock. Holding it while an
        # env waits at an offline barrier prevents peer clients from submitting
        # their actions. Serialize mutations per environment instead.
        handler = self._rpc.get(method)
        if handler is None:
            raise ValueError(f"unknown RPC method: {method!r}")
        bound = inspect.signature(handler).bind(*args, **kwargs)
        env_id = bound.arguments.get("env_id", 0)
        self._environment(env_id)
        if method in self._readonly_methods or method in {"env.finish", "env.close"}:
            return handler(*args, **kwargs)
        with self._environment_locks_guard:
            lock = self._environment_locks.setdefault(env_id, threading.Lock())
        with lock:
            return handler(*args, **kwargs)

    def _register_rpc(self):
        super()._register_rpc()
        self._rpc.update(
            {
                "env.observe": self.observe,
                "env.ack_final_evaluation": self.ack_final_evaluation,
                "env.motion_state": self.motion_state,
                "env.plan_path": self.plan_path,
                "env.execute": self.execute,
                "env.gripper": self.gripper,
                "env.finish": self.finish,
                "env.wait": self.wait,
                "env.close": self.close_environment,
            }
        )
        self._readonly_methods.add("env.observe")
        self._readonly_methods.add("env.motion_state")

    def _environment(self, env_id=0):
        if hasattr(self.bridge, "select"):
            return self.bridge.select(env_id)
        if env_id.__class__ is not int or env_id != 0:
            raise ValueError("unknown environment")
        return self.bridge

    def get_env_meta(self, env_id=0, *, receipt_for=None):
        meta = self._environment(env_id).get_metadata()
        if receipt_for is not None:
            if meta["episode_id"] != receipt_for:
                raise ValueError("receipt requested for a different episode")
            key = (env_id, receipt_for)
            with self._environment_locks_guard:
                if key not in self._acknowledged_receipts:
                    self._pending_receipts.add(key)
        return {**meta, "final_evaluation_timeout_s": self.final_evaluation_timeout_s}

    def ack_final_evaluation(self, episode_id, env_id=0):
        if self._environment(env_id).final_evaluation(episode_id) is None:
            raise ValueError("episode has no archived evaluation")
        key = (env_id, episode_id)
        with self._environment_locks_guard:
            self._pending_receipts.discard(key)
            self._acknowledged_receipts.add(key)
        return True

    def wait_for_controllers(self):
        """Keep terminal RPCs alive for registered controllers, up to the server's deadline."""
        start = time.monotonic()
        slots = len(self.bridge.bridges) if hasattr(self.bridge, "bridges") else 1
        while not self._shutdown_event.is_set():
            with self._environment_locks_guard:
                if len(self._acknowledged_receipts) == slots:
                    return
                # Legacy clients don't register; keep their original shutdown grace.
                grace = self.final_evaluation_timeout_s if self._pending_receipts else 30
            remaining = grace - (time.monotonic() - start)
            if remaining <= 0:
                return
            self._shutdown_event.wait(min(1.0, remaining))

    def get_action_spec(self, env_id=0):
        spec = self.get_env_meta(env_id)["action_spec"]
        limits = spec["joint_limits_rad"]
        width = spec["gripper_width_m"][1]
        count = len(spec["joint_names"])
        bounds = {
            "joint_abs": ([pair[0] for pair in limits], [pair[1] for pair in limits]),
            "joint_delta": ([None] * count, [None] * count),
            "ee_abs": ([None] * 3 + [-1.0] * 4, [None] * 3 + [1.0] * 4),
            "ee_delta": ([None] * 6, [None] * 6),
        }
        return {
            kind: {
                "low": low + [0.0],
                "high": high + [width],
                "description": f"{kind}; robot-base frame; final value is gripper width in meters",
            }
            for kind, (low, high) in bounds.items()
        }

    def close_environment(self, env_id=0, episode_id=None):
        payload = {} if episode_id is None else {"episode_id": episode_id}
        return self._environment(env_id).call("close", payload)

    def get_task_language(self, env_id=0):
        return self.get_env_meta(env_id)["instruction"]

    @staticmethod
    def _stamp_terminal(environment, observation):
        if "evaluation" in observation and environment.episode_start_s is not None:
            # The selected episode owns the monotonic clock for its drain receipt.
            return {
                **observation,
                "evaluation_observed_s": time.monotonic() - environment.episode_start_s,
            }
        return observation

    def observe(self, env_id=0, *, final_evaluation=False, episode_id=None):
        environment = self._environment(env_id)
        if final_evaluation:
            record = environment.final_evaluation(episode_id)
            if record is None:
                record = {"episode_id": episode_id, "evaluation": None}
            return self._stamp_terminal(environment, record)
        return self._stamp_terminal(environment, environment.call("observe"))

    def motion_state(self, env_id=0):
        return self._environment(env_id).call("motion_state")

    def plan_path(self, payload, env_id=0):
        return self._environment(env_id).call("plan_path", payload)

    def execute(self, payload, env_id=0):
        return self._environment(env_id).call("execute", payload)

    def gripper(self, payload, env_id=0):
        return self._environment(env_id).call("gripper", payload)

    def wait(self, payload, env_id=0):
        return self._environment(env_id).call("wait", payload)

    def finish(self, wait_for_terminal=True, env_id=0, episode_id=None):
        payload = {"wait_for_terminal": wait_for_terminal}
        if episode_id is not None:
            payload["episode_id"] = episode_id
        environment = self._environment(env_id)
        return self._stamp_terminal(environment, environment.call("finish", payload))

    def reset(self, env_id=0):
        raise ValueError(
            "evaluation reset is owned by RUABench; use the SDK owner reset or a new process"
        )

    @staticmethod
    def _step_result(observation):
        status = observation["status"]
        done = not status["active"]
        terminated = done and status["outcome"] in {"success", "failure"}
        info = {
            **status,
            "env_id": observation.get("env_id"),
            "episode_id": observation["episode_id"],
        }
        return observation, float(status["success"]), terminated, done and not terminated, info

    def step(self, action, *, env_id=0, episode_id=None, action_type="joint_abs", capture=False):
        result = self.chunk_step(
            [action], env_id=env_id, episode_id=episode_id, action_type=action_type
        )
        return {"result": result} if capture else result

    def chunk_step(
        self,
        actions,
        *,
        env_id=0,
        episode_id=None,
        action_type="joint_abs",
        return_all_frames=False,
    ):
        try:
            from rpent.robots.components.action_spec import validate_action
        except ModuleNotFoundError as exc:
            if exc.name != "rpent.robots.components":
                raise
            from rpent.components.env.action_spec import validate_action

        if return_all_frames.__class__ is not bool:
            raise ValueError("return_all_frames must be boolean")
        if not 1 <= len(actions) <= 256:
            raise ValueError("chunk must contain 1..256 actions")
        if return_all_frames and action_type.endswith("delta") and len(actions) > 1:
            raise ValueError(
                "per-step frames for delta chunks would change the chunk-start reference; use return_all_frames=False"
            )
        metadata = self.get_env_meta(env_id)
        specs = self.get_action_spec(env_id)
        if action_type not in specs:
            raise ValueError("unknown action type")
        # Validate the complete chunk before submitting any part of it.
        vectors = [validate_action(row, specs[action_type]).tolist() for row in actions]
        native = [
            {
                "robot_id": metadata["robot_id"],
                "kind": action_type,
                "values": row[:-1],
                "gripper_width_m": row[-1],
                "duration_s": 1 / metadata["control_hz"],
                "joint_names": metadata["joint_names"] if action_type.startswith("joint") else [],
            }
            for row in vectors
        ]
        batches = [[action] for action in native] if return_all_frames else [native]
        frames = []
        for batch in batches:
            payload = {
                "actions": batch,
                "episode_id": metadata["episode_id"] if episode_id is None else episode_id,
            }
            if action_type.endswith("delta"):
                payload["delta_reference"] = "chunk_start"
            result = self._step_result(self.execute(payload, env_id=env_id))
            frames.append(result[0])
            if result[2] or result[3]:
                break
        return (frames, *result[1:]) if return_all_frames else result

    def render_camera(self, camera_name, env_id=0, **kwargs):
        observation = self.observe(env_id)
        frames = observation.get("frames") or {}
        if camera_name == "main":
            image = frames.get("external")
        elif camera_name == "wrist":
            env = self._environment(env_id)
            primary = (
                env.get_metadata().get("primary_wrist_camera")
                if hasattr(env, "get_metadata")
                else None
            )
            wrist_key = next(
                (name for name in (primary, "wrist") if name is not None and name in frames),
                next((name for name in frames if name != "external"), None),
            )
            image = frames.get(wrist_key) if wrist_key is not None else None
        else:
            image = frames.get(camera_name) if camera_name != "external" else None
        if image is None:
            raise ValueError("camera must be main, wrist, or an available named wrist")
        return {
            "image": image,
            "sim_time_s": observation["captured_sim_time_s"],
            "frame_id": observation["frame_id"],
        }

    def get_camera_meta(self, camera_name, env_id=0, **kwargs):
        names = {"main": "external", "wrist": "wrist"}
        cameras = self.observe(env_id).get("cameras", {})
        name = names.get(camera_name, camera_name)
        if name not in cameras and camera_name not in names:
            raise ValueError("camera must be main, wrist, or an available named wrist")
        return cameras.get(name, {})

    def close(self):
        self.bridge.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8785)
    parser.add_argument("--parent-watch", action="store_true")
    parser.add_argument(
        "--final-evaluation-timeout-s",
        type=float,
        default=DEFAULT_FINAL_EVALUATION_TIMEOUT_S,
        help="Controller archive wait budget and maximum post-run retention for unacknowledged results",
    )
    parser.add_argument("episode_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    parent_pid = os.getppid() if args.parent_watch else None
    from ruabench.core.resources import watch_parent_process
    from ruabench.env.session import SimulationSession, configure_warp_cache
    from ruabench.runner import resolve_episode
    from ruabench.runner.cli import episode_parser
    from ruabench.runner.environment import RUABenchEnvironment
    from ruabench.runner.interactive import InteractiveBridgeGroup

    tokens = args.episode_args
    if tokens[:1] == ["--"]:
        tokens = tokens[1:]
    native_parser = episode_parser()
    native_parser.allow_abbrev = False
    values = vars(native_parser.parse_args(tokens))
    if values.get("policy_factory"):
        parser.error("RPent owns the policy; do not supply --policy-factory")
    values.update(mode=values.get("mode") or "realtime", evaluation_method_kind="agent")
    config = resolve_episode(values, parallel="layout" not in values)
    configure_warp_cache()
    bridge = InteractiveBridgeGroup(config.run.num_envs, plan_paths=True)
    facade = RUABenchEnvFacade(bridge, final_evaluation_timeout_s=args.final_evaluation_timeout_s)
    session = SimulationSession()
    run = RUABenchEnvironment(session, config, command_bridge=bridge)
    session.parallel = run
    session.exit_code = 1

    def serve():
        try:
            # Per-environment RPC locks never lock the physics owner or peer clients.
            facade.serve(
                transport="http", host="127.0.0.1", port=args.port, parent_watch=args.parent_watch
            )
        finally:
            bridge.close("RPC server stopped")
            run.cancel()

    server = threading.Thread(target=serve, name="rpent-rpc", daemon=True)
    server.start()

    def stop_server(*_):
        run.cancel()
        facade._shutdown_event.set()

    def handle_signal(*_):
        stop_server()
        if not getattr(run, "_initialized", False):
            raise KeyboardInterrupt("server stopped during initialization")

    parent_exited = False

    def on_parent_exit():
        nonlocal parent_exited
        parent_exited = True
        run.infrastructure_error = run.infrastructure_error or "parent process exited"
        stop_server()
        if not getattr(run, "_initialized", False):
            _thread.interrupt_main(signal.SIGTERM)

    watchdog_stop = watch_parent_process(parent_pid, on_parent_exit=on_parent_exit, grace_s=4.5)
    previous = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[sig] = signal.signal(sig, handle_signal)
    try:
        report = run.run()
        session.exit_code = 0 if report["valid"] else 1
        # Native task end can precede the model reply. Allow terminal queries until shutdown.
        facade.wait_for_controllers()
        return session.exit_code
    finally:
        try:
            bridge.close()
            facade._shutdown_event.set()
            server.join(timeout=1.5 if parent_exited else 5)
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            session.close()
        finally:
            if watchdog_stop is not None:
                watchdog_stop.set()


if __name__ == "__main__":
    raise SystemExit(main())
