"""Official RPent registration for owned or borrowed RBench environments."""

import json
import math
from dataclasses import asdict
from pathlib import Path

from robots.rbench.evaluation import write_controller_metrics
from robots.rbench.prompts.system import TIMING, system_prompt
from robots.rbench.prompts.user import user_prompt
from rpent.evaluation import write_json_atomic
from rpent.memory import MemoryManager
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.utils.rpc import make_rpc_client, wait_for_ready


def get_robot_spec():
    return RobotSpec(
        name="rbench",
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=_add_cli_args,
        validate_args=_validate_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        prepare_memory=_prepare_memory,
        finalize_run=_finalize_run,
    )


_DIFFICULTY_PRESETS = {
    "offline": ("offline", None),
    "relaxed": ("realtime", 0.125),
    "easy": ("realtime", 0.25),
    "medium": ("realtime", 0.5),
    "realtime": ("realtime", 1.0),
}
_DIFFICULTY_ALIASES = {"middle": "medium", "hard": "realtime"}
_DIFFICULTY_CHOICES = (
    "offline",
    "relaxed",
    "easy",
    "medium",
    "middle",
    "realtime",
    "hard",
    "custom",
)


def _normalize_difficulty(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            "--difficulty must be one of offline, relaxed, easy, medium (alias: middle), "
            "realtime (alias: hard), or custom"
        )
    key = value.strip().lower()
    canonical = _DIFFICULTY_ALIASES.get(key, key)
    if canonical in _DIFFICULTY_PRESETS or canonical == "custom":
        return canonical
    raise ValueError(
        f"unknown difficulty preset {value!r}; choose from offline, relaxed, easy, "
        "medium (alias: middle), realtime (alias: hard), or custom"
    )


def _infer_difficulty(mode, time_scale):
    if mode == "offline":
        return "offline"
    scale = 1.0 if time_scale is None else float(time_scale)
    for name, (preset_mode, preset_scale) in _DIFFICULTY_PRESETS.items():
        if preset_mode == "realtime" and preset_scale is not None:
            if math.isclose(scale, preset_scale, rel_tol=1e-6, abs_tol=1e-9):
                return name
    return "custom"


def _add_cli_args(parser, use_dashboard):
    # RBench full-run budget; keep the native task deadline independent.
    parser.set_defaults(max_turns=100, planner_timeout_s=4800)
    parser.add_argument(
        "--env-endpoint",
        help="Borrow an existing RBench endpoint; otherwise start an owned environment",
    )
    parser.add_argument("--evaluation-method", help="Method ID in the unified evaluation manifest")
    parser.add_argument("--task", help="Native task ID for an automatically started environment")
    parser.add_argument("--layout", type=Path, help="Start from a frozen evaluation layout")
    parser.add_argument("--scene", choices=("warehouse", "laboratory", "home"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--timing-mode", choices=tuple(TIMING))
    parser.add_argument(
        "--difficulty",
        choices=_DIFFICULTY_CHOICES,
        default=None,
        help=(
            "Difficulty preset: offline, relaxed (1/8x), easy (1/4x), "
            "medium/middle (1/2x), realtime/hard (1x), or custom (requires --time-scale)"
        ),
    )
    parser.add_argument(
        "--time-scale",
        type=float,
        default=None,
        help="Simulation speed in (0, 1] for realtime mode",
    )
    parser.add_argument(
        "--save-replay", action="store_true", help="Record an owned offline episode"
    )
    parser.add_argument(
        "--env-id", type=int, default=0, help="Environment slot in a borrowed group"
    )
    parser.add_argument("--env-python", help="Python with RBench, Isaac and RPent installed")
    parser.add_argument("--env-args", default="", help="Quoted additional native episode flags")
    parser.add_argument("--startup-timeout-s", type=float, default=900)
    parser.add_argument("--shutdown-timeout-s", type=float, default=120)


def _metadata_time_scale(metadata, mode):
    if mode == "offline":
        return None
    difficulty = metadata.get("difficulty")
    if isinstance(difficulty, dict) and difficulty.get("time_scale") is not None:
        return float(difficulty["time_scale"])
    return 1.0


def _validate_args(args):
    layout = getattr(args, "layout", None)
    endpoint = getattr(args, "env_endpoint", None)
    if not (endpoint or getattr(args, "task", None) or layout):
        raise ValueError("supply --task or --layout for startup, or --env-endpoint to borrow")
    if layout is not None and any(
        getattr(args, name, None) is not None for name in ("task", "scene", "seed", "env_endpoint")
    ):
        raise ValueError("--layout already defines the task, scene and seed for owned startup")
    env_id = getattr(args, "env_id", 0)
    if type(env_id) is not int or env_id < 0:
        raise ValueError("--env-id must be nonnegative")
    if env_id and not getattr(args, "env_endpoint", None):
        raise ValueError("--env-id selects a borrowed environment; use --env-endpoint")
    if getattr(args, "seed", None) is not None and args.seed < 0:
        raise ValueError("--seed must be nonnegative")
    time_scale = getattr(args, "time_scale", None)
    difficulty = _normalize_difficulty(getattr(args, "difficulty", None))
    timing_mode = getattr(args, "timing_mode", None)
    if time_scale is not None:
        if (
            type(time_scale) not in (int, float)
            or not math.isfinite(time_scale)
            or not 0 < time_scale <= 1.0
        ):
            raise ValueError("--time-scale must be finite and in (0, 1]")
        if timing_mode == "offline" and abs(time_scale - 1.0) > 1e-12:
            raise ValueError("--time-scale != 1.0 is only valid in realtime mode")
    if difficulty == "custom":
        if timing_mode == "offline":
            raise ValueError("--difficulty custom is only valid in realtime mode")
        if time_scale is None and not getattr(args, "env_endpoint", None):
            raise ValueError("--difficulty custom requires an explicit --time-scale in (0, 1]")
    elif difficulty is not None:
        preset_mode, preset_scale = _DIFFICULTY_PRESETS[difficulty]
        if timing_mode is not None and timing_mode != preset_mode:
            raise ValueError(f"--difficulty {difficulty} requires --timing-mode {preset_mode}")
        if time_scale is not None:
            expected_scale = 1.0 if preset_scale is None else preset_scale
            if abs(float(time_scale) - expected_scale) > 1e-9:
                raise ValueError(
                    f"--difficulty {difficulty} fixes time_scale={expected_scale:g}; "
                    "use --difficulty custom for a custom --time-scale"
                )
    if getattr(args, "save_replay", False) and (
        endpoint or (timing_mode != "offline" and difficulty != "offline")
    ):
        raise ValueError(
            "--save-replay requires owned startup with --timing-mode offline or --difficulty offline"
        )
    for name in ("startup_timeout_s", "shutdown_timeout_s"):
        value = getattr(args, name, 900 if name == "startup_timeout_s" else 120)
        if not 0 < value < float("inf"):
            raise ValueError(f"--{name.replace('_', '-')} must be positive and finite")
    if getattr(args, "env_endpoint", None) and any(
        getattr(args, name, None) is not None for name in ("task", "scene", "seed", "env_python")
    ):
        raise ValueError(
            "task/scene/seed/env-python are launch options; endpoint is already configured"
        )
    if getattr(args, "env_endpoint", None) and getattr(args, "env_args", ""):
        raise ValueError("--env-args cannot modify a borrowed environment")


def _parse_config(args):
    _validate_args(args)
    if args.planner == "flash" or args.explore:
        raise ValueError(
            "RBench currently supports single-episode evaluation, not Flash or exploration"
        )
    output = Path(args.output_dir or "outputs/rpent-rbench").resolve()
    return RunConfig(
        recipe_tag="rbench",
        output_dir=output,
        prompt_vars={},
        task_desc={
            "environment": "rbench",
            "endpoint": args.env_endpoint,
            "env_id": getattr(args, "env_id", 0),
            "evaluation_method": getattr(args, "evaluation_method", None),
        },
    )


def _prepare_memory(args, config):
    # No implicit HF task-skill download or test-time memory carryover.
    config.prompt_vars["memory_dir"] = str(config.output_dir / "memory")
    # Official RPent renders before init_runtime. Owned startup uses the explicit
    # launch mode now, then verifies server metadata before the first observation.
    requested_scale = getattr(args, "time_scale", None)
    requested_difficulty = _normalize_difficulty(getattr(args, "difficulty", None))
    if getattr(args, "env_endpoint", None):
        _, metadata = _connect(args.env_endpoint, getattr(args, "env_id", 0))
        mode = metadata.get("mode")
        requested = getattr(args, "timing_mode", None)
        if requested is not None and requested != mode:
            raise ValueError("requested timing mode does not match borrowed environment")
        config.task_desc.update(task_id=metadata.get("task_id"), seed=metadata.get("seed"))
    else:
        metadata = None
        if requested_difficulty in _DIFFICULTY_PRESETS:
            mode = _DIFFICULTY_PRESETS[requested_difficulty][0]
        elif requested_difficulty == "custom":
            mode = "realtime"
        else:
            mode = getattr(args, "timing_mode", None) or "realtime"
        layout_path = getattr(args, "layout", None)
        if layout_path is not None:
            layout = json.loads(layout_path.read_text(encoding="utf-8"))
            args._rbench_layout_identity = layout["task_id"], layout["source_seed"]
            config.task_desc.update(
                task_id=layout["task_id"],
                scene=layout["resolved"]["environment"]["scene"]["kind"],
                seed=layout["source_seed"],
                layout_id=layout["layout_id"],
            )
        else:
            config.task_desc.update(task_id=args.task, seed=args.seed or 0)
            if args.scene is not None:
                config.task_desc["scene"] = args.scene
    if mode not in TIMING:
        raise ValueError("RBench environment must report mode offline or realtime")
    if metadata is not None:
        effective_scale = _metadata_time_scale(metadata, mode)
        server_preset = (metadata.get("difficulty") or {}).get("preset")
        effective_preset = (
            _normalize_difficulty(server_preset)
            if isinstance(server_preset, str)
            else _infer_difficulty(mode, effective_scale)
        )
        if requested_difficulty == "custom":
            if mode != "realtime":
                raise ValueError("requested difficulty does not match borrowed environment")
        elif requested_difficulty is not None:
            preset_mode, preset_scale = _DIFFICULTY_PRESETS[requested_difficulty]
            if mode != preset_mode or (
                preset_scale is not None
                and (effective_scale is None or abs(effective_scale - preset_scale) > 1e-9)
            ):
                raise ValueError("requested difficulty does not match borrowed environment")
        if requested_scale is not None:
            if mode == "offline":
                if abs(requested_scale - 1.0) > 1e-12:
                    raise ValueError("--time-scale != 1.0 is only valid in realtime mode")
            elif effective_scale is None or abs(float(requested_scale) - effective_scale) > 1e-9:
                raise ValueError("requested time scale does not match borrowed environment")
    elif requested_difficulty in _DIFFICULTY_PRESETS:
        effective_scale = _DIFFICULTY_PRESETS[requested_difficulty][1]
        effective_preset = requested_difficulty
    elif requested_difficulty == "custom":
        effective_scale = float(requested_scale)
        effective_preset = "custom"
    elif mode == "offline":
        if requested_scale is not None and abs(requested_scale - 1.0) > 1e-12:
            raise ValueError("--time-scale != 1.0 is only valid in realtime mode")
        effective_scale = None
        effective_preset = "offline"
    else:
        effective_scale = 1.0 if requested_scale is None else float(requested_scale)
        effective_preset = _infer_difficulty(mode, effective_scale)
    config.prompt_vars["timing_mode"] = mode
    config.task_desc["timing_mode"] = mode
    config.task_desc["time_scale"] = effective_scale
    config.task_desc["difficulty"] = {
        "schema": "rbench.difficulty.v1",
        "preset": effective_preset,
        "timing_mode": mode,
        "time_scale": effective_scale,
    }
    args._rbench_prompt_mode = mode
    args._rbench_time_scale = effective_scale
    args._rbench_difficulty = effective_preset


def _connect(endpoint, env_id=0):
    rpc = make_rpc_client(endpoint)
    wait_for_ready(rpc, timeout_s=300)
    return rpc, rpc.call("env.get_env_meta", kwargs={"env_id": env_id}, timeout_s=900)


def _init_runtime(args, output_dir, dashboard_events, components):
    if components is not None:
        raise ValueError("RBench Dashboard lifecycle is not supported yet")

    def validate(metadata):
        mode = getattr(args, "_rbench_prompt_mode", None)
        if metadata.get("mode") != mode:
            raise ValueError("RBench environment timing mode changed after prompt preparation")
        expected_scale = getattr(args, "_rbench_time_scale", None if mode == "offline" else 1.0)
        actual_scale = _metadata_time_scale(metadata, mode)
        if (expected_scale is None) != (actual_scale is None) or (
            expected_scale is not None
            and actual_scale is not None
            and abs(expected_scale - actual_scale) > 1e-9
        ):
            raise ValueError("RBench environment time scale changed after prompt preparation")
        if not getattr(args, "env_endpoint", None):
            expected = getattr(args, "_rbench_layout_identity", (args.task, args.seed or 0))
            if (metadata.get("task_id"), metadata.get("seed")) != expected:
                raise ValueError(
                    "RBench environment task or seed differs from launch configuration"
                )

    if not getattr(args, "env_endpoint", None):
        from robots.rbench.environment.runtime import start_environment

        return start_environment(args, output_dir, dashboard_events, validate)
    rpc, metadata = _connect(args.env_endpoint, getattr(args, "env_id", 0))
    validate(metadata)
    return [], {"rpc": rpc, "metadata": metadata}


def get_toolkit(*, runtime_kwargs, dashboard_events, config):
    from robots.rbench.environment.env_client import RBenchEnvClient
    from robots.rbench.tools.toolkit import RBenchToolkit

    env = RBenchEnvClient(runtime_kwargs["rpc"], runtime_kwargs["metadata"])
    return RBenchToolkit(
        env=env,
        dashboard_events=dashboard_events,
        memory=MemoryManager(root=config.prompt_vars["memory_dir"]),
        output_dir=config.output_dir,
    )


def _finalize_run(context):
    record = asdict(context)
    record["output_dir"] = str(context.output_dir)
    reports = sorted(Path(context.output_dir).glob("trajectories/*/codex-compat.json"))
    if reports:
        # Retain the official importer's original diagnostic alongside the repair.
        record["stats"] = {
            **record["stats"],
            "rbench_codex_compat": [json.loads(path.read_text()) for path in reports],
        }
    metrics_path = write_controller_metrics(context)
    if metrics_path is not None:
        status = json.loads(metrics_path.read_text())["status"]
        record["environment_success"] = (
            status == "success" if status in {"success", "failure"} else None
        )
    elif context.task_desc.get("endpoint") and context.environment_metrics.get("episode_id"):
        record["environment_success"] = None
    return write_json_atomic(context.output_dir / "rbench-result.json", record)
