"""Run one offline evaluation with a repository policy or the RPent agent."""

import argparse
import subprocess
import sys
from pathlib import Path

VLA_FACTORIES = {
    "pi05": "policy.pi05.adapter:build_policy",
    "openvla-oft": "policy.openvla_oft.client:create",
    "gr00t": "policy.gr00t.client:create",
}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rbench eval", description=__doc__)
    controllers = parser.add_subparsers(dest="controller", required=True)
    for name, choices in (("vla", VLA_FACTORIES), ("agent", ("rpent",))):
        command = controllers.add_parser(name, allow_abbrev=False)
        command.add_argument("policy", choices=tuple(choices))
        identity = command.add_mutually_exclusive_group(required=True)
        identity.add_argument("--task", help="native task ID")
        identity.add_argument("--layout", type=Path, help="frozen evaluation layout")
        command.add_argument("--scene", choices=("warehouse", "laboratory", "home"))
        command.add_argument("--seed", type=int)
        command.add_argument("--mode", choices=("offline",), default="offline")
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--save-replay", action="store_true", help="record a replay package")
        if name == "agent":
            command.add_argument("--rpent-bin", default="rpent", help="installed RPent executable")
            command.epilog = (
                "Pass RPent options such as --planner and --model directly. "
                "Pass native Isaac options in --env-args."
            )
        else:
            command.epilog = "Other flags are passed to rbench run."
    args, extra = parser.parse_known_args(argv)
    if args.layout is not None and (args.scene is not None or args.seed is not None):
        parser.error("--layout already specifies the scene and seed")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error(f"output directory must be empty: {args.output}")
    reserved = {
        "--",
        "--expert",
        "--no-expert",
        "--policy-factory",
        "--robot",
        "--timing-mode",
        "--output-dir",
        "--env-endpoint",
        "--env-id",
    }
    if blocked := next((arg for arg in extra if arg.split("=", 1)[0] in reserved), None):
        parser.error(f"{blocked} is controlled by rbench eval")
    if args.layout is not None:
        episode = ["--layout", str(args.layout.resolve())]
    else:
        episode = [
            "--task",
            args.task,
            "--seed",
            str(args.seed if args.seed is not None else 0),
        ]
        if args.scene is not None:
            episode.extend(("--scene", args.scene))
    if args.save_replay:
        episode.append("--save-replay")
    if args.controller == "vla":
        command = [
            sys.executable,
            "-m",
            "rbench.runner",
            "--policy-factory",
            VLA_FACTORIES[args.policy],
            "--mode",
            args.mode,
            "--output",
            str(args.output),
            *episode,
            *extra,
        ]
        if args.layout is None:
            command.append("--camera")
    else:
        command = [
            args.rpent_bin,
            "--robot",
            "rbench",
            "--timing-mode",
            args.mode,
            "--output-dir",
            str(args.output.resolve()),
            *episode,
            *extra,
        ]
    try:
        return subprocess.run(command, check=False).returncode
    except FileNotFoundError as error:
        parser.error(str(error))
