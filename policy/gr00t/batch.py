"""Run GR00T episodes by task, execution mode, scene and seed."""

import argparse
import json
import sys
from itertools import product
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument(
        "--modes", "--mode", nargs="+", choices=["realtime", "offline"], default=["realtime"]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--scene", choices=["warehouse", "laboratory", "home"], default="warehouse")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("native_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    native_args = args.native_args
    if native_args[:1] == ["--"]:
        native_args = native_args[1:]
    owned = {"--task", "--mode", "--seed", "--scene", "--output"}
    if any(value.split("=", 1)[0] in owned for value in native_args):
        parser.error("Native arguments cannot override task, mode, seed, scene or output")
    directory = Path(__file__).resolve().parent
    repo = directory.parents[1]
    catalogue = json.loads((repo / "rbench/task/catalogue.json").read_text())
    known = {task["task_id"] for task in catalogue}
    if set(args.tasks) - known:
        parser.error(f"Unknown tasks: {sorted(set(args.tasks) - known)}")
    commands = []
    for task, mode, seed in product(
        dict.fromkeys(args.tasks), dict.fromkeys(args.modes), dict.fromkeys(args.seeds)
    ):
        output = args.output.resolve() / mode / task / args.scene / f"seed-{seed}"
        if output.exists() and any(output.iterdir()):
            parser.error(f"Output already contains data: {output}")
        commands.append(
            [
                str(directory / "eval.sh"),
                *native_args,
                "--mode",
                mode,
                "--task",
                task,
                "--scene",
                args.scene,
                "--seed",
                str(seed),
                "--output",
                str(output),
            ]
        )
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return
    # The documented direct script entry point must use this checkout.
    sys.path.insert(0, str(repo))
    from rbench.evaluation.realtime_retry import run_policy_commands

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "launches.jsonl").open("a") as log:
        run_policy_commands(commands, log)


if __name__ == "__main__":
    main()
