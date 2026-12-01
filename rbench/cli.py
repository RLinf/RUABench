"""Installed task inventory and native episode entry point."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import yaml
from omegaconf.errors import OmegaConfBaseException

from rbench.evaluation.usage import METHOD_KINDS
from rbench.task.registry import TASK_IDS as TASK_IDS
from rbench.task.registry import public_task_id as public_task_id
from rbench.task.registry import tasks as tasks
from rbench.utils.config import read_yaml, resource_root_path


def task_instruction(task_id, task_type):
    """Resolve instance-based descriptions without starting the simulator."""
    instruction = getattr(task_type, "instruction", None)
    if not isinstance(instruction, str):
        from rbench.runner import resolve_episode

        config = resolve_episode(task_id)
        instruction = task_type(config.task).instruction
    if not isinstance(instruction, str):
        raise TypeError(f"{task_id} instruction must be text")
    return instruction


def load_index():
    folder = resource_root_path() / "assets/catalog"
    manifest = read_yaml(folder / "index.yaml")
    if manifest.get("schema") != "rbench.asset_index_manifest.v1":
        raise ValueError("Unsupported asset index manifest")
    entries = []
    identities = set()
    for category, info in manifest["categories"].items():
        path = (folder / info["file"]).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Category file must be inside the asset index")
        document = read_yaml(path)
        if (
            document.get("schema") != "rbench.asset_index.v1"
            or document.get("category") != category
        ):
            raise ValueError("Invalid asset category: " + category)
        if len(document["entries"]) != info["entries"]:
            raise ValueError("Asset category count mismatch: " + category)
        for row in document["entries"]:
            if row["id"] in identities:
                raise ValueError("Duplicate asset index ID: " + row["id"])
            identities.add(row["id"])
            entries.append({"category": category, **row})
    return manifest, entries


def asset_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", help="semantic category, e.g. containers or robots")
    parser.add_argument("--id", help="exact browsing ID, e.g. native:isaac/panda")
    parser.add_argument("--json", action="store_true", help="emit entries as JSON")
    args = parser.parse_args(argv)
    try:
        manifest, rows = load_index()
        if args.category:
            if args.category not in manifest["categories"]:
                raise ValueError(
                    "Unknown category; choose from " + ", ".join(manifest["categories"])
                )
            rows = [r for r in rows if r["category"] == args.category]
        if args.id:
            rows = [r for r in rows if r["id"] == args.id]
            if not rows:
                raise ValueError("Unknown asset index ID in the selected category: " + args.id)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(rows, indent=2))
    elif args.category or args.id:
        for row in rows:
            print(f"{row['id']}  [{row['representation']}]  {row['source']}")
            if args.id:
                print(json.dumps(row, indent=2))
    else:
        for category, info in manifest["categories"].items():
            print(f"{category:16} {info['entries']:3} entries")
        package = manifest["warehouse_package"]
        print(
            f"Current warehouse package: {package['asset_versions']} selected versions (including component/style variants)."
        )
        print(
            "Use --category NAME or --id ID to inspect entries; add --json for complete metadata."
        )
    return 0


def episode_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an Isaac task with the environment count selected by runtime YAML.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--config", type=Path, help="task YAML; relative paths use its directory")
    parser.add_argument(
        "--runtime-config", type=Path, help="runtime YAML; defaults to rbench/configs/runtime.yaml"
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
        "--evaluation-method-kind", choices=METHOD_KINDS, help="Only agent methods report tokens"
    )
    parser.add_argument("--evaluation-method", help="Method label used in evaluation summaries")
    parser.add_argument(
        "--evaluation-checkpoint", help="Checkpoint identifier for the trial manifest"
    )

    parser.add_argument("--robot-config", type=Path, help="robot configuration overlay YAML")
    parser.add_argument("--camera-config", type=Path, help="camera configuration overlay YAML")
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
        help="export the initial layout of a successful expert episode",
    )
    layout.add_argument("--layout", type=Path, help="load a frozen evaluation layout")
    parser.add_argument(
        "--save-replay", action="store_true", help="save a playable offline episode"
    )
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
    for name in ("camera", "depth", "expert", "contact-sensor", "profile-timing", "hdf5"):
        parser.add_argument(f"--{name}", action=argparse.BooleanOptionalAction)
    for name, choices in {
        "camera-view": ("source", "near", "agent"),
        "mode": ("offline", "realtime"),
    }.items():
        parser.add_argument(f"--{name}", choices=choices)
    from rbench.runtime.clock import DIFFICULTY_CHOICES

    parser.add_argument(
        "--difficulty",
        choices=DIFFICULTY_CHOICES,
        help=(
            "difficulty preset: offline, relaxed (1/8x), easy (1/4x), "
            "medium/middle (1/2x), realtime/hard (1x), or custom (requires --time-scale)"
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
        "--asset-combination", help="pin a declared compatible combination for replay"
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
    parser.add_argument(
        "--parallel-planners", type=int, help="shared cuRobo workers for --expert parallel runs"
    )
    return parser


def cli_overrides(args, *, physics_hz):
    bindings = {
        "simulation": {
            "physics_hz": "physics_hz",
            "solver_batch_size": "solver_batch_size",
            "device": "device",
            "contact_sensor": "contact_sensor",
            "profile_timing": "profile_timing",
        },
        "robot": {"panda_usd": "panda_usd", "joint_control_hz": "joint_control_hz"},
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
            "hdf5": "record_hdf5",
            "parallel_physics_threads": "parallel_physics_threads",
            "parallel_planners": "parallel_planners",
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
        from rbench.runtime.clock import resolve_difficulty_settings

        resolved_mode, resolved_scale, resolved_preset = resolve_difficulty_settings(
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
        if "layout" in args:
            overrides["robot"].setdefault("motion", {})["device"] = f"cuda:{ordinal}"
    if "policy_factory" in args:
        if "expert" in args:
            raise ValueError("--policy-factory cannot be combined with --expert/--no-expert")
        overrides["policy"].update(kind="vla", factory=args["policy_factory"])
        overrides["runtime"]["finish_expert_after_success"] = False
    if "expert" in args:
        overrides["policy"]["kind"] = "expert" if args["expert"] else "none"
        if not args["expert"]:
            overrides["runtime"]["finish_expert_after_success"] = False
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


def parse_episode_args(argv: Sequence[str] | None = None):
    from rbench.runner import resolve_episode

    parser = episode_parser()
    args = vars(parser.parse_args(argv))
    if args.get("resolve_only") and "output" not in args:
        parser.error("--resolve-only requires an explicit --output directory")
    try:
        return resolve_episode(args), args.get("check_config", False) or args.get(
            "resolve_only", False
        )
    except (ValueError, TypeError, OSError, yaml.YAMLError, OmegaConfBaseException) as exc:
        parser.error(str(exc))


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(argv) if argv is not None else sys.argv[1:]
    if arguments and arguments[0] == "metrics":
        from rbench.evaluation.summary import main as metrics_main

        metrics_main(arguments[1:])
        return 0
    if arguments and arguments[0] == "assets":
        return asset_main(arguments[1:])
    if arguments and arguments[0] == "run":
        completed = subprocess.run(
            [sys.executable, "-m", "rbench.runner", *arguments[1:]], check=False
        )
        return completed.returncode
    if arguments and arguments[0] == "eval":
        from rbench.evaluation import main as evaluate

        return evaluate(arguments[1:])
    if arguments and arguments[0] == "replay":
        completed = subprocess.run(
            [sys.executable, "-m", "rbench.recording.replay", *arguments[1:]], check=False
        )
        return completed.returncode
    parser = argparse.ArgumentParser(prog="rbench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("metrics", help="summarize native trial metrics against a manifest")
    commands.add_parser("assets", help="browse asset categories and source references")
    commands.add_parser("eval", help="evaluate a VLA or RPent agent offline")
    commands.add_parser("replay", help="replay recorded controls in Isaac")
    inventory = commands.add_parser("list", help="list installed tasks")
    inventory.add_argument("--json", action="store_true")
    commands.add_parser(
        "run",
        help="run one native Isaac episode",
        epilog=(
            "Use --task 'task 01' and --check-config to preview. "
            "Explicit flags override YAML. Full options: python -m rbench.runner --help."
        ),
    )
    args, extras = parser.parse_known_args(arguments)
    if args.command == "list":
        if extras:
            parser.error(f"unknown arguments: {' '.join(extras)}")
        found = tasks()
        rows = [
            {
                "task_id": public_task_id(task_id),
                "config_id": task_id,
                "instruction": task_instruction(task_id, found[task_id]),
            }
            for task_id in [
                *filter(found.__contains__, TASK_IDS),
                *sorted(set(found) - set(TASK_IDS)),
            ]
        ]
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for row in rows:
                print(f"{row['task_id']}: {row['instruction']}")
        return 0
    parser.error("unknown command")
    return 2
