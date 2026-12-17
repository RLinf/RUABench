"""Installed task inventory and native episode CLI entry points."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path

from ruabench.core.clock import DIFFICULTY_CHOICES, resolve_difficulty_settings
from ruabench.core.config import get_task_registry
from ruabench.core.language import language_resource
from ruabench.env.session import SimulationSession, configure_warp_cache
from ruabench.runner.evaluation.metrics.usage import METHOD_KINDS as METHOD_KINDS


def task_instruction(task_id, task_type=None):
    """Resolve public task instructions from language.yaml without starting the simulator."""
    resource = language_resource(task_id)
    if not resource or not resource.get("instructions"):
        raise ValueError(f"{task_id} is missing language.yaml instructions")
    instruction = resource["instructions"][0]
    if not isinstance(instruction, str):
        raise TypeError(f"{task_id} instruction must be text")
    return instruction


def episode_parser() -> argparse.ArgumentParser:
    from ruabench.runner import arguments

    return arguments.episode_parser(
        method_kinds=METHOD_KINDS, difficulty_choices=DIFFICULTY_CHOICES
    )


def cli_overrides(args, *, physics_hz):
    from ruabench.runner import arguments

    return arguments.cli_overrides(
        args, physics_hz=physics_hz, resolve_difficulty=resolve_difficulty_settings
    )


def parse_episode_args(argv: Sequence[str] | None = None):
    from ruabench.runner import arguments
    from ruabench.runner import config as runtime_config

    return arguments.parse_episode_args(
        argv, parser=episode_parser(), resolve_episode=runtime_config.resolve_episode
    )


def run_main(argv=None, *, session=None, prepare_only=False) -> int:
    from ruabench.runner import arguments
    from ruabench.runner import config as runtime_config

    argv = sys.argv[1:] if argv is None else list(argv)
    parser = arguments.episode_parser(
        method_kinds=METHOD_KINDS, difficulty_choices=DIFFICULTY_CHOICES
    )
    config, check_only = arguments.parse_episode_args(
        argv, parser=parser, resolve_episode=runtime_config.resolve_episode
    )
    run, policy = config.run, config.policy
    if (session is not None or prepare_only) and (run.num_envs != 1 or policy.kind == "vla"):
        raise ValueError("session reuse requires a single environment without a VLA")

    save_only = "--resolve-only" in argv
    if check_only and not save_only:
        print(json.dumps(config.as_dict(), indent=2))
        return 0
    output = Path(run.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise SystemExit(f"output directory must be empty: {output}")
    resolved = output / "resolved_config.json"
    if save_only:
        output.mkdir(parents=True, exist_ok=False)
        config.write(output / "resolved.yaml")
        result = json.dumps(config.as_dict(), indent=2)
        resolved.write_text(result + "\n", encoding="utf-8")
        print(result)
        return 0
    owns_session = session is None
    session = SimulationSession() if owns_session else session
    session.exit_code = 1
    try:
        configure_warp_cache()
        result = (
            session.run_environment(config, source_factory=policy.factory)
            if policy.kind == "vla"
            else session.run_environment(
                config, prepare_only=prepare_only, record_readiness=not owns_session or prepare_only
            )
        )
        if not resolved.exists():
            resolved.write_text(json.dumps(config.as_dict(), indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        session.exit_code = (
            0
            if prepare_only
            or (result["valid"] and (owns_session or result["outcome"] == "success"))
            else 2
            if result["valid"]
            else 1
        )
        return session.exit_code
    except Exception:
        output.mkdir(parents=True, exist_ok=True)
        if not (output / "resolved.yaml").exists():
            config.write(output / "resolved.yaml")
        if not resolved.exists():
            resolved.write_text(json.dumps(config.as_dict(), indent=2) + "\n", encoding="utf-8")
        failure = traceback.format_exc()
        (output / "failure.txt").write_text(failure, encoding="utf-8")
        print(failure, flush=True)
        raise
    finally:
        if owns_session:
            session.close()


def main(argv: Sequence[str] | None = None) -> int:
    argv_list = list(argv) if argv is not None else sys.argv[1:]
    if argv_list and argv_list[0] == "metrics":
        from ruabench.runner.evaluation.report.summary import main as metrics_main

        metrics_main(argv_list[1:])
        return 0
    if argv_list and argv_list[0] == "run":
        return run_main(argv_list[1:])
    if argv_list and argv_list[0] == "eval":
        from ruabench.runner.evaluation import main as evaluate

        return evaluate(argv_list[1:])
    parser = argparse.ArgumentParser(prog="ruabench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("metrics", help="summarize native trial metrics against a manifest")
    commands.add_parser("eval", help="evaluate a VLA, WAM, or agent offline or realtime")
    inventory = commands.add_parser("list", help="list installed tasks")
    inventory.add_argument("--json", action="store_true")
    commands.add_parser(
        "run",
        help="run one native Isaac episode",
        epilog=(
            "Use --task 'task 01' and --check-config to preview. "
            "Explicit flags override YAML. Full options: python -m ruabench.runner --help."
        ),
    )
    args, extras = parser.parse_known_args(argv_list)
    if args.command == "list":
        if extras:
            parser.error(f"unknown arguments: {' '.join(extras)}")
        registry = get_task_registry()
        found = registry.tasks()
        rows = [
            {
                "task_id": registry.public_task_id(task_id),
                "config_id": task_id,
                "instruction": task_instruction(task_id, found[task_id]),
            }
            for task_id in [
                *filter(found.__contains__, registry.TASK_IDS),
                *sorted(set(found) - set(registry.TASK_IDS)),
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


def __getattr__(name: str):
    if name in {"TASK_IDS", "public_task_id", "tasks"}:
        return getattr(get_task_registry(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    raise SystemExit(main())
