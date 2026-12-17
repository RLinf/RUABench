"""Parse native episode arguments and translate flags into config overlays."""

import argparse
import os
from pathlib import Path

import yaml
from omegaconf.errors import OmegaConfBaseException


def episode_parser(*, method_kinds, difficulty_choices) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an Isaac task with the environment count selected by runtime YAML.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--config", type=Path, help="task YAML; relative paths use its directory")
    parser.add_argument(
        "--runtime-config",
        type=Path,
        help="runtime YAML; defaults to ruabench/configs/runtime.yaml",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="print resolved configuration without starting Isaac",
    )
    parser.add_argument(
        "--resolve-only",
        action="store_true",
        help="save final configuration without starting Isaac",
    )
    parser.add_argument(
        "--evaluation-method-kind", choices=method_kinds, help="Only agent methods report tokens"
    )
    parser.add_argument("--evaluation-method", help="Method label used in evaluation summaries")
    parser.add_argument(
        "--evaluation-checkpoint", help="Checkpoint identifier for the trial manifest"
    )

    parser.add_argument("--robot-config", type=Path, help="robot configuration overlay YAML")
    parser.add_argument("--camera-config", type=Path, help="camera configuration overlay YAML")
    parser.add_argument(
        "--rendering-config", type=Path, help="rendering configuration overlay YAML"
    )
    parser.add_argument(
        "--enable-planner",
        action="store_true",
        help="enable optional cuRobo planning for the robot",
    )
    parser.add_argument("--policy-factory", help="VLA worker factory as module:function")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument(
        "--save-layout",
        action="store_true",
        help="export the initial evaluation layout of an episode",
    )
    layout.add_argument("--layout", type=Path, help="load a frozen evaluation layout")
    parser.add_argument("--task", help="registered task ID; use --config for a YAML path")
    parser.add_argument("--scene", choices=("warehouse", "laboratory", "home"))
    for name in ("panda-usd", "output", "hdr", "planner-python", "planner-cache"):
        parser.add_argument(f"--{name}", type=Path)
    for name in (
        "steps",
        "seed",
        "width",
        "height",
        "joint-control-hz",
        "control-hz",
        "camera-hz",
        "physics-hz",
        "eval-hz",
        "solver-batch-size",
    ):
        parser.add_argument(f"--{name}", type=int)
    for name in (
        "max-lag",
        "time-scale",
        "pickup-jitter-x",
        "pickup-jitter-y",
        "planner-goal-timeout",
    ):
        parser.add_argument(f"--{name}", type=float)
    for name in (
        "camera",
        "depth",
        "contact-sensor",
        "tactile-feedback",
        "profile-timing",
    ):
        parser.add_argument(f"--{name}", action=argparse.BooleanOptionalAction)
    for name, choices in {
        "camera-view": ("source", "near", "agent"),
        "mode": ("offline", "realtime"),
    }.items():
        parser.add_argument(f"--{name}", choices=choices)
    parser.add_argument(
        "--difficulty",
        choices=difficulty_choices,
        help=(
            "difficulty preset: offline, low (1/8x), medium (1/4x), "
            "realtime (1x), or custom (requires --time-scale)"
        ),
    )
    parser.add_argument("--device")
    parser.add_argument("--gpu-id", type=int, help="RTX and cuRobo GPU index")
    parser.add_argument(
        "--render-phase-s",
        type=float,
        help="optional SDK submission phase in seconds; realtime only",
    )
    parser.add_argument(
        "--variant",
        help="select a variant embedded in task.yaml, for example random",
    )
    parser.add_argument(
        "--asset-combination", help="pin a declared compatible combination for reproduction"
    )
    parser.add_argument(
        "--device-config",
        type=Path,
        help="optional device role YAML; otherwise retain simulation/robot/rendering devices",
    )
    parser.add_argument(
        "--device-group", type=int, help="group index in the device configuration; default 0"
    )
    parser.add_argument(
        "--parallel-physics-threads",
        type=int,
        help="PhysX CPU worker threads (also used with GPU dynamics); defaults: CPU physics 8, GPU physics 2",
    )
    return parser


def cli_overrides(args, *, physics_hz, resolve_difficulty):
    bindings = {
        "simulation": {
            "physics_hz": "physics_hz",
            "eval_hz": "eval_hz",
            "solver_batch_size": "solver_batch_size",
            "device": "device",
            "contact_sensor": "contact_sensor",
            "tactile_feedback": "tactile_feedback",
            "profile_timing": "profile_timing",
        },
        "robot": {"panda_usd": "usd_path", "joint_control_hz": "joint_control_hz"},
        "camera": {
            "camera": "enabled",
            "depth": "depth",
            "camera_view": "view",
            "width": "width",
            "height": "height",
            "camera_hz": "frequency_hz",
        },
        "scene": {"scene": "kind"},
        "rendering": {"hdr": "hdr", "render_phase_s": "submission_phase_s"},
        "runtime": {
            "parallel_physics_threads": "parallel_physics_threads",
            "output": "output",
            "seed": "seed",
            "mode": "mode",
            "time_scale": "time_scale",
            "difficulty": "difficulty",
            "max_lag": "max_lag_s",
            "control_hz": "control_hz",
            "evaluation_method": "evaluation_method",
            "evaluation_method_kind": "evaluation_method_kind",
            "evaluation_checkpoint": "evaluation_checkpoint",
        },
        "policy": {},
    }
    overrides = {
        group: {field: args[option] for option, field in fields.items() if option in args}
        for group, fields in bindings.items()
    }
    if "difficulty" in args:
        resolved_mode, resolved_scale, resolved_preset = resolve_difficulty(
            difficulty=args["difficulty"],
            mode=args.get("mode"),
            time_scale=args.get("time_scale"),
        )
        overrides["runtime"]["mode"] = resolved_mode
        overrides["runtime"]["time_scale"] = resolved_scale
        overrides["runtime"]["difficulty"] = resolved_preset
    if "gpu_id" in args:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        ordinal = visible.split(",").index(str(args["gpu_id"])) if visible else args["gpu_id"]
        overrides["rendering"]["gpu_id"] = ordinal
    if "policy_factory" in args:
        # VLA and WAM use the same process worker. Reporting uses evaluation_method_kind.
        overrides["policy"].update(kind="vla", factory=args["policy_factory"])
    if "planner_goal_timeout" in args:
        if args["planner_goal_timeout"] <= 0:
            raise ValueError("--planner-goal-timeout must be positive")
        overrides["robot"].setdefault("motion", {})["goal_timeout_s"] = args["planner_goal_timeout"]
    for option, field in (("planner_python", "python"), ("planner_cache", "cache_dir")):
        if option in args:
            overrides["robot"].setdefault("motion", {})[field] = args[option]
    if "steps" in args:
        if args["steps"] < 1 or physics_hz <= 0:
            raise ValueError("--steps and physics_hz must be positive")
        overrides["runtime"]["max_env_steps"] = args["steps"]
    return overrides


def parse_episode_args(argv, *, parser, resolve_episode):
    args = vars(parser.parse_args(argv))
    if args.get("resolve_only") and "output" not in args:
        parser.error("--resolve-only requires an explicit --output directory")
    try:
        return resolve_episode(args), args.get("check_config", False) or args.get(
            "resolve_only", False
        )
    except (ValueError, TypeError, OSError, yaml.YAMLError, OmegaConfBaseException) as exc:
        parser.error(str(exc))
