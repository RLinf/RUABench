"""Owned environment startup using RPent's subprocess lifecycle helpers."""

import os
import shlex
import sys
import time
from pathlib import Path

import rpent
from robots.rbench.environment import DEFAULT_FINAL_EVALUATION_TIMEOUT_S
from rpent.evaluation import write_json_atomic
from rpent.robots.runtime import try_spawn_server, try_wait_server
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.rpc import make_rpc_client


def episode_args(args, output_dir):
    """Keep episode identity and timing unambiguous; pass other native flags through."""
    extra = shlex.split(getattr(args, "env_args", "") or "")
    reserved = {
        "--task",
        "--scene",
        "--seed",
        "--layout",
        "--save-replay",
        "--mode",
        "--difficulty",
        "--time-scale",
        "--output",
        "--policy-factory",
        "--expert",
        "--no-expert",
        "--check-config",
        "--resolve-only",
    }
    for token in extra:
        if token == "--" or token.split("=", 1)[0] in reserved:
            raise ValueError(f"{token} is not allowed in --env-args; use adapter options")
    layout = getattr(args, "layout", None)
    if layout is not None:
        identity = ["--layout", str(Path(layout).resolve())]
    else:
        identity = ["--task", args.task, "--seed", str(getattr(args, "seed", None) or 0)]
        if getattr(args, "scene", None) is not None:
            identity.extend(("--scene", args.scene))
    if getattr(args, "save_replay", False):
        extra.append("--save-replay")
    command = [
        *identity,
        "--mode",
        args._rbench_prompt_mode,
        "--output",
        str(Path(output_dir).resolve() / "environment"),
    ]
    time_scale = getattr(args, "_rbench_time_scale", None)
    difficulty = getattr(args, "_rbench_difficulty", None)
    if args._rbench_prompt_mode == "realtime" and time_scale is not None:
        command.extend(["--time-scale", str(time_scale)])
    if getattr(args, "difficulty", None) is not None and difficulty is not None:
        command.extend(["--difficulty", str(difficulty)])
    return [*command, *extra]


class RBenchDaemon(ProcessDaemon):
    """Allow native video/result finalization before forced process termination."""

    def __init__(self, *, rpc, shutdown_timeout_s, **kwargs):
        super().__init__(**kwargs)
        self.rpc = rpc
        self.shutdown_timeout_s = shutdown_timeout_s

    def stop(self, timeout=None):
        if self._proc is not None and self._proc.poll() is None:
            try:
                self.rpc.call("shutdown", timeout_s=5)
            except Exception:
                # Startup failure or a server that has already exited needs no RPC.
                pass
        super().stop(timeout=self.shutdown_timeout_s if timeout is None else timeout)


def start_environment(args, output_dir, events, validate_metadata):
    """Start and validate, without observing or starting the episode clock."""
    output_dir = Path(output_dir).resolve()
    root = Path(__file__).resolve().parents[5]
    rp_root = Path(rpent.__file__).resolve().parent.parent
    port = pick_free_port()
    endpoint = f"http://127.0.0.1:{port}"
    rpc = make_rpc_client(endpoint)
    command = [
        getattr(args, "env_python", None) or sys.executable,
        "-m",
        "robots.rbench.env_server",
        "--port",
        str(port),
        "--parent-watch",
        "--final-evaluation-timeout-s",
        str(
            max(
                DEFAULT_FINAL_EVALUATION_TIMEOUT_S,
                (getattr(args, "planner_timeout_s", 0) or 0)
                + getattr(args, "shutdown_timeout_s", 120),
            )
        ),
        "--",
        *episode_args(args, output_dir),
    ]
    overrides = {
        "PYTHONPATH": os.pathsep.join([str(root), str(rp_root), os.environ.get("PYTHONPATH", "")]),
    }
    # An explicitly configured cache is respected. Otherwise isolate owned workers.
    if not os.environ.get("RBENCH_KIT_CACHE"):
        overrides["RBENCH_KIT_CACHE"] = str(output_dir / "kit-cache")
    daemon = RBenchDaemon(
        name="rbench_env",
        cmd=command,
        rpc=rpc,
        shutdown_timeout_s=getattr(args, "shutdown_timeout_s", 120),
        env_overrides=overrides,
        cwd=str(root),
        log_path=str(output_dir / "environment-server.log"),
    )
    owned = {}
    deadline = time.monotonic() + getattr(args, "startup_timeout_s", 900)

    def spawn():
        daemon.start()
        return daemon, rpc

    def connect():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("environment startup budget expired before metadata was ready")
        meta = rpc.call("env.get_env_meta", timeout_s=remaining)
        validate_metadata(meta)
        write_json_atomic(
            output_dir / "rbench-launch.json",
            {
                "ownership": "owned",
                "endpoint": endpoint,
                "command": command,
                "metadata": meta,
            },
        )
        return {"rpc": rpc, "metadata": meta}

    try_spawn_server(owned, events, "env", spawn)
    runtime = try_wait_server(
        owned,
        events,
        "env",
        rpc,
        daemon,
        getattr(args, "startup_timeout_s", 900),
        post_fn=connect,
    )
    return list(owned.values()), runtime
