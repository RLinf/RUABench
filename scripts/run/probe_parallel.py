"""Prepare and launch device groups through the ordinary task runner."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from rbench.runner import device_placements


def prepare_commands(args):
    """Write explicit per-group placements without launching native applications."""
    from rbench.cli import episode_parser
    from rbench.runner import resolve_episode

    if args.runtime_wrapper is None:
        raise ValueError("prepare requires --runtime-wrapper with native dependencies")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("experiment plan output must be empty")
    path = args.device_config or Path(__file__).resolve().parents[2] / "rbench/configs/devices.yaml"
    devices, placements = device_placements(path, expert=args.expert)
    mode = "cpu" if devices["env"] == "cpu" else "gpu"
    planner_args = (
        ["--planner-python", str(args.planner_python.absolute())]
        if args.planner_python is not None
        else []
    )
    from omegaconf import OmegaConf

    base = resolve_episode(
        args.task,
        runtime_config=args.runtime_config
        or Path(__file__).resolve().parents[2] / "rbench/configs/runtime.yaml",
        device_config=path,
        expert=args.expert,
        parallel=True,
        **({"seed": args.seed} if args.seed is not None else {}),
    )
    count = base.run.num_envs
    planners = args.planners if args.planners is not None else base.run.parallel_planners
    if args.episode_manifest is None:
        if len(placements) > 1:
            raise ValueError("multiple groups require an explicit global episode manifest")
        episodes = [dict(episode_id=str(i), seed=seed) for i, seed in enumerate(base.run.seeds)]
    else:
        episodes = json.loads(args.episode_manifest.read_text())
    if (
        not isinstance(episodes, list)
        or len(episodes) != count * len(placements)
        or any(
            not isinstance(e, dict)
            or set(e) != {"episode_id", "seed"}
            or not isinstance(e["episode_id"], str)
            or not e["episode_id"]
            or type(e["seed"]) is not int
            or e["seed"] < 0
            for e in episodes
        )
        or len({e["episode_id"] for e in episodes}) != len(episodes)
    ):
        raise ValueError("manifest requires one unique episode_id and nonnegative seed per slot")
    output.mkdir(parents=True, exist_ok=True)
    runs = []
    for group, placement in enumerate(placements):
        tag = f"{mode}-physics-group{group}"
        group_episodes = episodes[group * count : (group + 1) * count]
        seeds = [episode["seed"] for episode in group_episodes]
        runtime_path = output / (tag + "-runtime.yaml")
        values = OmegaConf.to_container(base.run, resolve=True)
        # Recompute duration from the step budget after resolving the worker physics rate.
        values.pop("max_sim_time_s", None)
        values.update(num_envs=count, seeds=seeds)
        OmegaConf.save(OmegaConf.create(values), runtime_path)
        argv = [
            "--task",
            args.task,
            "--runtime-config",
            str(runtime_path),
            "--expert" if args.expert else "--no-expert",
            "--mode",
            "realtime",
            "--physics-hz",
            "200",
            "--joint-control-hz",
            "200",
            "--control-hz",
            str(values["control_hz"]),
            "--device-config",
            str(path.resolve()),
            "--device-group",
            str(group),
            "--parallel-planners",
            str(planners),
            *(["--steps", str(args.steps)] if args.steps is not None else []),
            "--output",
            str(output / tag),
            *planner_args,
        ]
        config = resolve_episode(vars(episode_parser().parse_args(argv)), parallel=True)
        runs.append(
            {
                "tag": tag,
                "physics": mode,
                "group_id": group,
                **placement,
                "seeds": seeds,
                "episodes": group_episodes,
                "output": str(output / tag),
                "expected_steps": config.run.max_env_steps,
                "cpu_threads": args.cpu_threads_per_group,
                "performance_status": "not_measured_for_placement",
                "capacity_verified": False,
                "command": [str(args.runtime_wrapper.absolute()), "-m", "rbench.runner", *argv],
                "resolved": config.as_dict(),
            }
        )
    manifest = {
        "schema": "rbench.parallel_plan.v5",
        "prepare_only": True,
        "device_config": str(path.absolute()),
        "devices": devices,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "source_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        "gpu_index_space": "caller-visible CUDA ordinals, resolved to RTX by PCI identity at native startup",
        "group_execution": "independent instances; no cross-group physics or model reply barrier",
        "device_assignment": "round-robin per role; each group owns its renderer and planner pool",
        "runs": runs,
        "preconditions": [
            "Use the same CUDA_VISIBLE_DEVICES ordering for preparation and execution",
            "Verify actual PCI identities, driver support and no unrelated GPU workloads",
            "CPU budgets apply per application; account for two Isaac applications and planner workers per group",
            "MPS lifecycle and planner budgets remain explicit external configuration",
        ],
        "scope": "Formal task commands; not a full-duration capacity or task-success guarantee. "
        "One physical SimulationContext per group; no single instance spanning several physics GPUs.",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "commands.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "prepared_groups": len(runs),
                "started_groups": 0,
                "manifest": str(output / "commands.json"),
            }
        )
    )
    return manifest


def run_groups(args):
    """Resolve configuration once, then delegate application lifecycle ownership."""
    from rbench.runtime.parallel import DeviceGroupRunner

    manifest = prepare_commands(args)
    summary = DeviceGroupRunner(manifest["runs"], args.output, timeout_s=args.timeout).run()
    print(json.dumps(summary, indent=2))
    return 0 if summary["valid"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="registered task ID")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=360)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument(
        "--prepare", action="store_true", help="resolve group commands without launching"
    )
    operation.add_argument(
        "--run-groups", action="store_true", help="launch independent device groups"
    )
    parser.add_argument(
        "--device-config", type=Path, help="YAML role pools; default: rbench/configs/devices.yaml"
    )
    parser.add_argument(
        "--runtime-config", type=Path, help="runtime YAML containing num_envs and seeds"
    )
    parser.add_argument(
        "--steps",
        type=int,
        help="explicit physics-step limit; otherwise preserve runtime configuration",
    )
    parser.add_argument(
        "--episode-manifest",
        type=Path,
        help="JSON list of {episode_id, seed}; required for multiple groups",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--planners", type=int)
    parser.add_argument("--cpu-threads-per-group", type=int)
    parser.add_argument("--expert", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--runtime-wrapper", type=Path)
    parser.add_argument("--planner-python", type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    if args.planners is not None and args.planners < 1 or args.seed is not None and args.seed < 0:
        parser.error("planners must be positive; seed must be nonnegative")
    if args.cpu_threads_per_group is not None and args.cpu_threads_per_group < 1:
        parser.error("cpu-threads-per-group must be positive")
    if args.steps is not None and args.steps < 1:
        parser.error("steps must be positive")
    if args.run_groups:
        raise SystemExit(run_groups(args))
    prepare_commands(args)
