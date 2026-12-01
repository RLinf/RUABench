"""Run an explicitly selected task/seed suite without overwriting prior episodes."""

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--scene", choices=["warehouse", "laboratory", "home"], default="warehouse")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("native_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    native_args = args.native_args
    if native_args[:1] == ["--"]:
        native_args = native_args[1:]
    owned = {"--task", "--seed", "--scene", "--output"}
    if any(value.split("=", 1)[0] in owned for value in native_args):
        parser.error("Native arguments cannot override task, seed, scene or output")
    repo = Path(__file__).resolve().parents[2]
    catalogue = json.loads((repo / "rbench/task/catalogue.json").read_text())
    known = {task["task_id"] for task in catalogue}
    if set(args.tasks) - known:
        parser.error(f"Unknown tasks: {sorted(set(args.tasks) - known)}")
    commands = []
    for task in dict.fromkeys(args.tasks):
        for seed in dict.fromkeys(args.seeds):
            output = args.output.resolve() / task / args.scene / f"seed-{seed}"
            if output.exists() and any(output.iterdir()):
                parser.error(f"Output already contains data: {output}")
            commands.append(
                [
                    str(repo / "policy/openvla_oft/eval.sh"),
                    *native_args,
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
