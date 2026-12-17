"""Launch a policy against a native task, frozen layout, or evaluation suite."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .policy_spec import (
    POLICY_KINDS,
    discover_policy_names,
    load_policy_spec,
    load_spec_from_module,
)
from .run.batch import DEFAULT_SUITE_SENTINEL, add_suite_arguments, run_suite
from .run.episode import build_controller_command, build_worker_command, episode_arguments
from .run.layouts import detect_task_embodiment, resolve_single_layout_embodiment, task_track

_RESERVED_FLAGS = {
    "--",
    "--policy-factory",
    "--robot",
    "--timing-mode",
    "--output-dir",
    "--env-endpoint",
    "--env-id",
    "--evaluation-method-kind",
    "--evaluation-checkpoint",
}

_EMBODIMENTS = ("panda_gripper", "fr3_sharpa", "dual_arx5_gripper", "dual_arx5_sharpa")


def _print_eval_overview(prefix: argparse.ArgumentParser) -> None:
    prefix.print_help()
    print("\nBuilt-in policies:")
    for kind in POLICY_KINDS:
        names = ", ".join(discover_policy_names(kind)) or "(none)"
        print(f"  {kind:<5}  {names}")
    print(f"\nEmbodiments: {', '.join(_EMBODIMENTS)}")
    print(
        "\nExamples:\n"
        "  ruabench eval vla pi05 --suite --speeds offline,realtime --output runs/pi05\n"
        "  ruabench eval vla pi05 --task C-TR-01 --port 8780 --output runs/ct01\n"
        "  ruabench eval vla pi05 --suite --help"
    )


def _print_single_episode_summary(output: Path) -> None:
    result_path = output / "result.json"
    if not result_path.is_file():
        return
    try:
        report = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(report, dict):
        return
    envs = report.get("environments")
    env0 = envs[0] if isinstance(envs, list) and envs and isinstance(envs[0], dict) else report
    task = env0.get("task_id") or report.get("task_id") or "-"
    mode = env0.get("mode") or report.get("mode") or "-"
    outcome = env0.get("outcome") or report.get("outcome") or "-"
    score = (env0.get("task_result") or {}).get("score")
    score_text = f"{float(score):.1f}" if isinstance(score, (int, float)) else "-"
    rtf = env0.get("rtf") if env0.get("rtf") is not None else report.get("rtf")
    rtf_text = f"{float(rtf):.2f}" if isinstance(rtf, (int, float)) else "-"
    print(
        f"\nEpisode summary: task={task} mode={mode} outcome={outcome} "
        f"score={score_text} rtf={rtf_text} output={output}",
        flush=True,
    )


def _parse_source(argv):
    prefix = argparse.ArgumentParser(prog="ruabench eval", description=__doc__, add_help=False)
    prefix.add_argument("--spec", metavar="MODULE")
    prefix.add_argument("kind", nargs="?", choices=POLICY_KINDS)
    prefix.add_argument("policy", nargs="?")
    if not argv or argv[0] in {"-h", "--help"}:
        _print_eval_overview(prefix)
        return prefix, None, []
    if argv[0] == "--spec" or argv[0].startswith("--spec="):
        n = 2 if argv[0] == "--spec" else 1
        source = prefix.parse_args(argv[:n])
        return prefix, load_spec_from_module(source.spec), argv[n:]
    source = prefix.parse_args(argv[:2])
    if not source.policy:
        prefix.error("provide a policy name or --spec MODULE")
    return prefix, load_policy_spec(source.kind, source.policy), argv[2:]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        parser, spec, options = _parse_source(argv)
    except (ImportError, ValueError) as error:
        argparse.ArgumentParser(prog="ruabench eval").error(str(error))
    if spec is None:
        return 0
    is_suite = any(arg.split("=", 1)[0] in {"--suite", "--local-layouts"} for arg in options)
    parser = argparse.ArgumentParser(
        prog=f"ruabench eval {spec.kind} {spec.name}",
        description=__doc__,
        epilog=(
            None
            if is_suite
            else "Pass --suite (or --suite --help) to run a frozen suite with automatic summary tables."
        ),
        allow_abbrev=False,
    )
    if spec.kind == "agent":
        parser.set_defaults(endpoint=None, port=None)
        if is_suite:
            parser.add_argument("--endpoint", help=argparse.SUPPRESS)
        parser.add_argument(
            "--rpent-bin" if spec.name == "rpent" else "--controller-bin",
            dest="rpent_bin",
            help="path to the agent controller executable",
        )
    else:
        parser.set_defaults(rpent_bin=None)
        address = parser.add_mutually_exclusive_group()
        address.add_argument(
            "--endpoint", help="policy server URL (HTTP(S) or WS(S)), overriding the environment"
        )
        address.add_argument(
            "--port",
            type=int,
            help="replace only the port (1-65535) in the configured or default policy URL",
        )
    if is_suite:
        parser.add_argument(
            "--suite",
            nargs="?",
            const=DEFAULT_SUITE_SENTINEL,
            help="official suite (omit value), local suite directory, or pinned 40-char HF revision",
        )
        parser.add_argument(
            "--speeds",
            help="comma-separated speed tiers: offline,low,medium,realtime (default: offline)",
        )
        add_suite_arguments(parser, auto_run=spec.auto_run_suite)
    else:
        identity = parser.add_mutually_exclusive_group(required=True)
        identity.add_argument("--task", help="native task ID")
        identity.add_argument("--layout", type=Path, help="frozen evaluation layout")
        parser.add_argument("--embodiment", help="worker entry to use instead of layout detection")
        parser.add_argument("--scene", choices=("warehouse", "laboratory", "home"))
        parser.add_argument("--seed", type=int)
        parser.add_argument("--mode", choices=("offline", "realtime"))
        parser.add_argument("--checkpoint", help="model revision or checkpoint identifier")
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args(options)
    if spec.auto_run_suite and any(arg.split("=", 1)[0] in {"--run", "--summary"} for arg in extra):
        parser.error("omit --run and --summary; suites run and report results automatically")
    if spec.auto_run_suite and is_suite and any(arg.split("=", 1)[0] == "--limit" for arg in extra):
        parser.error("select layouts with --tasks, --scene and --layout-index")
    if blocked := next((arg for arg in extra if arg.split("=", 1)[0] in _RESERVED_FLAGS), None):
        parser.error(f"{blocked} is controlled by ruabench eval")
    try:
        override = args.endpoint is not None or args.port is not None
        if override and spec.kind != "agent" and not spec.endpoint_env:
            parser.error(f"{spec.name} must declare endpoint_env to override its policy URL")
        if is_suite:
            return run_suite(spec, args, extra=extra)
        endpoint = spec.resolve_endpoint(args.endpoint, port=args.port) if override else None
        if args.layout is not None and (args.scene is not None or args.seed is not None):
            parser.error("--layout already specifies the scene and seed")
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            parser.error(f"output directory must be empty: {args.output}")
        mode = args.mode
        if mode is None and not any(arg.split("=", 1)[0] == "--difficulty" for arg in extra):
            mode = "offline"
        if args.task is not None:
            args.embodiment = task_track([args.task], args.embodiment)
        episode = dict(
            layout=args.layout,
            task=args.task,
            seed=args.seed or 0,
            scene=args.scene,
        )
        if spec.kind == "agent":
            embodiment = args.embodiment
            if spec.controller_robots and args.layout is not None:
                embodiment = resolve_single_layout_embodiment(args.layout, embodiment, spec=spec)
            elif spec.controller_robots and embodiment is None and args.task is not None:
                embodiment = detect_task_embodiment(args.task)
            controller_extra = list(extra)
            if args.checkpoint is not None:
                controller_extra.extend(("--evaluation-checkpoint", args.checkpoint))
            command = build_controller_command(
                spec,
                episode=episode_arguments(**episode),
                output=args.output,
                mode=mode,
                extra=controller_extra,
                controller_bin=args.rpent_bin,
                embodiment=embodiment,
            )
        else:
            command = build_worker_command(
                spec,
                output=args.output,
                embodiment=args.embodiment,
                mode=mode,
                checkpoint=args.checkpoint,
                extra=extra,
                **episode,
            )
        if args.dry_run:
            print(json.dumps(command))
            return 0
        run_kwargs: dict = {"check": False}
        if endpoint is not None:
            run_kwargs["env"] = {**os.environ, spec.endpoint_env: endpoint}
        rc = subprocess.run(command, **run_kwargs).returncode
        _print_single_episode_summary(args.output)
        return rc
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
