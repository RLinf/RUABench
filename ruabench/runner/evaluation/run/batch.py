"""Plan, execute, resume, and verify fixed-layout evaluation suites."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ruabench.runner.evaluation.metrics.anytime import verify_progress
from ruabench.runner.evaluation.metrics.episode_metrics import write_json_atomic
from ruabench.runner.evaluation.policy_spec import PolicySpec, default_contract_for, resolve_entry
from ruabench.runner.evaluation.report.summary import summarize_results
from ruabench.runner.evaluation.report.table import write_summary_tables
from ruabench.runner.evaluation.report.validation import (
    batch_result,
    read_batch_attempts,
    read_result_object,
    retryable_attempt,
    settle_attempts,
    validate_completed_trial,
    validate_trial_result,
    verify_task_log,
)
from ruabench.runner.recording.eval_layout import layout_source

from .episode import build_controller_command, build_worker_command
from .layouts import (
    ALL_SCENES,
    ASSET_REPO,
    HERE,
    LAYOUT_RUNTIME_DEFAULTS,
    asset_source,
    build_identity,
    check_layout,
    identity_matches,
    load_layout_source,
    member,
    read_json,
    resolve_assets,
    select_trials,
    sha256_bytes,
    task_track,
    trial_id,
)
from .probe import probe_endpoint as probe_endpoint
from .speeds import resolve_tier

FIXED_RUNTIME: dict[str, Any] = {
    "startup_timeout_s": 900,
    "cpu_threads": 4,
    "camera_hz": 20,
}


@contextmanager
def trial_lock(trial: Path):
    trial.parent.mkdir(parents=True, exist_ok=True)
    with trial.with_suffix(".lock").open("w", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _trial_env(
    *,
    spec: PolicySpec,
    endpoint: str | None,
    assets: Path,
    gpu: int,
    kit_cache: Path | None,
    cpu_threads: int,
    startup_timeout_s: int,
    contract: Path | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["RUABENCH_USD_ASSETS"] = str(assets)
    if spec.endpoint_env and endpoint is not None:
        env[spec.endpoint_env] = endpoint
    if spec.contract_env and contract is not None:
        env[spec.contract_env] = str(contract.resolve())
    if kit_cache is not None:
        kit_cache.mkdir(parents=True, exist_ok=True)
        env["RUABENCH_KIT_CACHE"] = str(kit_cache.resolve())
    env["RUABENCH_CPU_THREADS"] = str(cpu_threads)
    env["OMP_NUM_THREADS"] = str(cpu_threads)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PXR_WORK_THREAD_LIMIT"] = str(cpu_threads)
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    env["ACCEPT_EULA"] = "Y"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["RUABENCH_COLLECTION_STARTED_S"] = str(time.monotonic())
    env["RUABENCH_COLLECTION_STARTUP_TIMEOUT_S"] = str(startup_timeout_s)
    existing_py = env.get("PYTHONPATH", "")
    repo_str = str(HERE)
    env["PYTHONPATH"] = f"{repo_str}:{existing_py}" if existing_py else repo_str
    return env


def run_realtime_batch(output, seeds, launch, *, allow_retry=True):
    """Call launch(output, seeds) and score only native per-environment results.

    The caller supplies an identical task, scene, policy and evaluation budget
    for each invocation. Each launch creates a fresh native environment and
    fresh policy sessions for the requested seeds.
    """
    seeds = tuple(seeds)
    if (
        not seeds
        or any(
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or seed < 0
            for seed in seeds
        )
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Expected a nonempty list of unique nonnegative integer seeds")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(output.iterdir()):
            raise ValueError(f"Output already contains data: {output}")
        seen_ids = set()
        first = read_batch_attempts(output, seeds, launch(output, seeds), seen_ids, 1)
        retry_seeds = tuple(
            seed for seed in seeds if allow_retry and retryable_attempt(first[seed])
        )
        retry = {}
        if retry_seeds:
            retry_output = output / "retry-1"
            retry_output.mkdir()
            retry = read_batch_attempts(
                retry_output, retry_seeds, launch(retry_output, retry_seeds), seen_ids, 2
            )
        episodes = [
            settle_attempts(seed, [first[seed], retry[seed]] if seed in retry else [first[seed]])
            for seed in seeds
        ]
        result = batch_result(episodes)
        write_json_atomic(output / "realtime_attempts.json", result)
        return result
    finally:
        os.close(fd)


def _policy_mode(command):
    mode = "realtime"
    for index, value in enumerate(command[:-1]):
        if value == "--mode":
            mode = command[index + 1]
        elif value.startswith("--mode="):
            mode = value.split("=", 1)[1]
    return mode


def _policy_config(command):
    # The policy wrapper resolves CLI and runtime YAML precedence without starting the simulator.
    return json.loads(subprocess.check_output([*command, "--check-config"], text=True))


def run_policy_commands(commands, log):
    """Check the effective seed plan before launching the first episode in a suite."""
    plans = []
    seen = set()
    for command in commands:
        config = None
        if _policy_mode(command) == "realtime":
            config = _policy_config(command)
            task, scene = config["task"]["id"], config["environment"]["scene"]["kind"]
            method = config["run"].get("evaluation_method") or command[0]
            for seed in config["run"]["seeds"]:
                condition = (method, task, scene, seed)
                if condition in seen:
                    raise ValueError(
                        f"Overlapping realtime seed {seed} for {task}/{scene}. "
                        "Choose non-overlapping batch start seeds for this environment count."
                    )
                seen.add(condition)
        plans.append((command, config))
    for command, config in plans:
        run_policy_command(command, log, config=config)


def run_policy_command(command, log, *, config=None):
    """Preserve the policy batch launch ledger as well as the retry settlement."""
    output = Path(command[-1])
    if _policy_mode(command) != "realtime":
        returncode = subprocess.run(command, check=False).returncode
        result_path = output / "env_0/result.json"
        result, error = read_result_object(result_path)
        if error == "result_missing":
            top_result_path = output / "result.json"
            if top_result_path.is_file():
                result_path = top_result_path
                result, error = read_result_object(result_path)
        record = {"command": command, "returncode": returncode, "result_path": str(result_path)}
        if error is None:
            for key in ("valid", "outcome", "infrastructure_error", "task_result"):
                record[key] = result.get(key)
        else:
            record[error] = True
        for candidate in (output / "failure.txt", output / "env_0/failure.txt"):
            if candidate.is_file():
                record["failure_path"] = str(candidate)
                record["failure"] = candidate.read_text(encoding="utf-8")
                break
        log.write(json.dumps(record) + "\n")
        log.flush()
        return

    if config is None:
        config = _policy_config(command)
    seeds = tuple(config["run"]["seeds"])
    commands = {}

    def launch(path, attempt_seeds):
        flags = list(command[:-2])  # Both policy batch entry points append --output PATH.
        if attempt_seeds != seeds:
            # Native runtime.seeds can be nonconsecutive. Keep the original shared HDR when
            # the former env_0 is absent, along with the initial run's other runtime settings.
            runtime = dict(
                config["run"],
                seed=attempt_seeds[0],
                seeds=list(attempt_seeds),
                num_envs=len(attempt_seeds),
            )
            retry_config = output / "retry-1-runtime.yaml"
            write_json_atomic(retry_config, runtime)
            index = flags.index("--seed")
            del flags[index : index + 2]
            flags.extend(("--runtime-config", str(retry_config)))
            flags.extend(("--hdr", config["environment"]["rendering"]["background"]["texture"]))
        attempt_command = [*flags, "--output", str(path)]
        commands[str(path)] = attempt_command
        return subprocess.run(attempt_command, check=False).returncode

    result = run_realtime_batch(output, seeds, launch)
    for episode in result["episodes"]:
        for attempt in episode["attempts"]:
            record = {"command": commands[attempt["output"]], **attempt}
            if attempt.get("result_error") == "result_missing":
                record["result_missing"] = True
            log.write(json.dumps(record) + "\n")
    log.flush()


DEFAULT_CACHE_DIR = Path.home() / ".cache" / "ruabench"


def add_suite_arguments(parser: argparse.ArgumentParser, *, auto_run: bool):
    parser.add_argument(
        "--tier",
        "--difficulty",
        dest="tier",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--embodiment",
        help=(
            "embodiment track: panda_gripper, fr3_sharpa, dual_arx5_gripper, dual_arx5_sharpa "
            "(inferred from selected tasks, otherwise panda_gripper)"
        ),
    )
    parser.add_argument(
        "--output",
        dest="results",
        type=Path,
        help="evaluation results directory",
    )
    parser.add_argument(
        "--results",
        dest="results",
        type=Path,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--checkpoint",
        help="checkpoint identifier recorded in evaluation outputs",
    )
    parser.add_argument("--method", help=argparse.SUPPRESS)
    parser.add_argument(
        "--contract",
        type=Path,
        help="optional model contract YAML",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="physical GPU index for Isaac RTX rendering (default: 0)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        help="asset download cache directory (default: ~/.cache/ruabench)",
    )
    parser.add_argument(
        "--asset-root",
        type=Path,
        help=(
            "pre-downloaded assets directory "
            "(overrides RUABENCH_USD_ASSETS, local ./assets, and HF download)"
        ),
    )
    parser.add_argument(
        "--env-python",
        type=Path,
        default=Path(sys.executable),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--planner-python",
        type=Path,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--planner-cache",
        type=Path,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--kit-cache",
        type=Path,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--tasks", dest="task", action="append", default=[], help="task ID filter (repeatable)"
    )
    parser.add_argument(
        "--scope",
        type=Path,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--scene",
        action="append",
        choices=ALL_SCENES,
        default=[],
        help="scene filter (repeatable; default: all 3 scenes)",
    )
    parser.add_argument(
        "--layout-index",
        action="append",
        type=int,
        default=[],
        help="layout index filter 0..4 (repeatable; default: all 5 indices)",
    )
    parser.add_argument("--shard", type=int, default=0, help="zero-based worker shard index")
    parser.add_argument("--shards", type=int, default=1, help="total worker shard count")
    parser.set_defaults(limit=None)
    if not auto_run:
        parser.add_argument("--limit", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--startup-timeout-s",
        type=int,
        default=FIXED_RUNTIME["startup_timeout_s"],
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=FIXED_RUNTIME["cpu_threads"],
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="record failed trials into failed_trials.tsv and continue remaining trials",
    )
    parser.add_argument(
        "--skip-endpoint-probe",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--dry-run", action="store_true", help="print commands without launching")
    actions.add_argument(
        "--check-config",
        action="store_true",
        help="run native config preflight on selected trials without launching simulation",
    )
    parser.set_defaults(run=False, summary=False)
    if not auto_run:
        actions.add_argument("--run", action="store_true", help=argparse.SUPPRESS)
        actions.add_argument(
            "--summary",
            action="store_true",
            help="re-aggregate completed trials without launching simulation",
        )


def run_suite(spec: PolicySpec, args: argparse.Namespace, *, extra=()) -> int:
    if (
        not args.suite
        or re.fullmatch(r"[0-9a-fA-F]{40}", args.suite)
        or not Path(args.suite).is_dir()
    ):
        raise ValueError(f"--suite requires an existing local directory, got {args.suite!r}")
    args.suite = Path(args.suite).resolve()
    tiers = [resolve_tier(value) for value in (args.speeds or args.tier or "offline").split(",")]
    if len({tier["difficulty"] for tier in tiers}) != len(tiers):
        raise ValueError("duplicate evaluation speed")
    failures = 0
    written_summaries: list[tuple[Path, Path]] = []
    for tier in tiers:
        options = argparse.Namespace(**vars(args))
        failures += _run_tier(spec, options, tier, extra, written_summaries=written_summaries)
    if written_summaries:
        by_root: dict[Path, list[Path]] = {}
        for root, path in written_summaries:
            by_root.setdefault(root, []).append(path)
        for root, paths in by_root.items():
            _, _, terminal = write_summary_tables(root, paths)
            print(terminal, flush=True)
    return 1 if failures else 0


def _check_trial_exit(worker: subprocess.CompletedProcess, trial: Path, kind: str) -> None:
    """Let validate_trial_result certify method failures despite the native valid=False exit."""
    if worker.returncode == 1 and kind in {"vla", "wam"}:
        env = trial / "environment"
        top, _ = read_result_object(env / "result.json")
        native, _ = read_result_object(env / "env_0" / "result.json")
        if (
            top.get("num_envs") == 1
            and top.get("valid") is False
            and native.get("valid") is False
            and all(
                top.get(key) == native.get(key)
                for key in ("task_id", "seed", "layout_id", "outcome")
            )
            and top.get("infrastructure_error") is None
            and top.get("infrastructure_reason") is None
            and top.get("cleanup_errors") == []
            and not (env / "failure.txt").exists()
            and not (env / "env_0" / "failure.txt").exists()
        ):
            return
    worker.check_returncode()


def _run_tier(spec, args, tier, extra, *, written_summaries=None):
    if not (args.check_config or args.dry_run or args.summary):
        args.run = True
    explicit_cache = args.cache
    asset_cache = explicit_cache if explicit_cache is not None else DEFAULT_CACHE_DIR

    tasks = list(args.task)
    if args.scope is not None:
        scope_tasks = read_json(args.scope)
        if not isinstance(scope_tasks, list) or not all(isinstance(t, str) for t in scope_tasks):
            raise ValueError("--scope must contain a JSON array of task ID strings")
        tasks = list(dict.fromkeys([*tasks, *scope_tasks]))

    embodiment = task_track(tasks, args.embodiment) or "panda_gripper"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", embodiment):
        raise ValueError("--embodiment must be a single manifest directory name")
    factory = resolve_entry(spec, embodiment) if spec.kind != "agent" else None
    version_doc, manifest_path, table, fetch = load_layout_source(
        local_layouts=args.suite, embodiment=embodiment
    )
    default_contract = default_contract_for(spec, embodiment)
    contract_path = (
        args.contract
        or (
            Path(value)
            if spec.contract_env and (value := os.environ.get(spec.contract_env))
            else None
        )
        or default_contract
    )
    expected_metadata = (
        spec.load_contract(contract_path)
        if spec.load_contract and (contract_path is not None or not spec.default_contracts)
        else {}
    )
    contract_metadata = expected_metadata if "contract" in expected_metadata else None
    default_ckpt = _default_checkpoint_for(
        spec,
        embodiment=embodiment,
        contract_path=contract_path,
        default_contract=default_contract,
    )
    if (
        (contract_metadata or spec.checkpoint_metadata_key)
        and (args.run or args.summary)
        and not args.checkpoint
        and (
            not default_ckpt
            or (spec.checkpoint_metadata_key and args.run and args.skip_endpoint_probe)
        )
    ):
        raise ValueError(f"--checkpoint is required to identify the {spec.name} weights")
    method = args.method or f"{spec.kind}/{spec.name}/{tier['tag']}-v1"
    if spec.controller_suite_options is not None:
        checkpoint, extra = spec.controller_suite_options(
            extra=extra,
            checkpoint=args.checkpoint,
            planner_python=args.planner_python,
            planner_cache=args.planner_cache,
        )
    else:
        checkpoint = args.checkpoint or default_ckpt or _checkpoint_id(spec, contract_metadata)
    endpoint = None if args.summary else spec.resolve_endpoint(args.endpoint, port=args.port)

    rows, missing_tasks = select_trials(
        table,
        embodiment=embodiment,
        tasks=tasks,
        scenes=args.scene,
        layout_indices=args.layout_index,
        shard=args.shard,
        shards=args.shards,
        limit=args.limit,
    )
    source_embodiment = layout_source(version_doc, table)
    mirrored = source_embodiment != embodiment
    protocol = spec.controller_layout_protocols.get(embodiment)
    if mirrored:
        if spec.kind == "agent":
            supported = spec.controller_layout_sources.get(embodiment) == source_embodiment
        else:
            supported = (source_embodiment, embodiment) == ("panda_gripper", "fr3_sharpa")
            protocol = protocol or {"robot_profile": embodiment}
        if not supported:
            raise ValueError(f"unsupported layout overlay: {source_embodiment} to {embodiment}")
    if spec.kind in {"vla", "wam"}:
        # Match the worker's BooleanOptionalAction without mutating the registered defaults.
        for flag in reversed(extra):
            if flag in {"--tactile-feedback", "--no-tactile-feedback"}:
                tactile_value = flag == "--tactile-feedback"
                protocol = (
                    {**protocol, "tactile_feedback": tactile_value}
                    if protocol is not None
                    else {"tactile_feedback": tactile_value}
                )
                break
    if mirrored and protocol is None:
        raise ValueError(
            f"{spec.name} has no registered protocol for mirrored {embodiment} layouts"
        )
    layout_condition = (
        {
            "source_embodiment": source_embodiment,
            "embodiment": embodiment,
            "protocol": {**protocol, "overlay": embodiment if mirrored else None},
        }
        if protocol is not None
        else None
    )
    asset_info = version_doc.get("assets") or {}
    if not isinstance(asset_info, dict):
        raise ValueError(f"unexpected paired asset metadata in version.json: {asset_info!r}")
    asset_repo = asset_info.get("repository", ASSET_REPO)
    subdir, asset_revision = asset_source(asset_repo, asset_info.get("revision"))
    if asset_info.get("asset_root", subdir) != subdir:
        raise ValueError(f"unexpected paired asset root in version.json: {asset_info}")
    release = version_doc.get("release")
    manifest_sha = sha256_bytes(manifest_path.read_bytes())

    # Preserve optional provenance from older local snapshots in result receipts.
    marker = member(args.suite, ".layouts_revision")
    layout_rev_recorded = marker.read_text(encoding="utf-8").strip() if marker.is_file() else None

    controller_bin = getattr(args, "rpent_bin", None) if spec.kind == "agent" else None
    results_root = args.results.resolve() if args.results is not None else None
    if results_root is not None and spec.auto_run_suite:
        results_root = member(results_root, embodiment)
    tier_root = results_root / tier["difficulty"] if results_root is not None else None

    def trial_directory(row):
        if spec.auto_run_suite:
            current = member(results_root, Path(trial_id(row)) / tier["difficulty"])
            if not current.exists():
                # Older suites stored the tier before the task, sometimes under an explicit
                # embodiment output root. Only resume receipts for this exact manifest.
                for root in (tier_root, args.results.resolve() / tier["difficulty"]):
                    legacy = member(root, trial_id(row))
                    receipt = legacy / "started.json"
                    if (
                        receipt.is_file()
                        and read_json(receipt).get("manifest_sha256") == manifest_sha
                    ):
                        return legacy
            return current
        return member(tier_root, trial_id(row))

    planned_physics_profiles = dict(
        Counter(
            row.get("physics_profile") or LAYOUT_RUNTIME_DEFAULTS["physics_profile"] for row in rows
        )
    )
    coverage = {
        "policy": spec.name,
        **({"layout_condition": layout_condition} if layout_condition else {}),
        **({"contract": contract_metadata["contract"]} if contract_metadata else {}),
        **({"extra_args": list(extra)} if extra else {}),
        **({"controller_bin": controller_bin} if controller_bin is not None else {}),
        "layout_runtime": {},
        "planned_physics_profiles": planned_physics_profiles,
        "difficulty": tier["difficulty"],
        "mode": tier["mode"],
        "time_scale": tier["time_scale"],
        "method": method,
        "checkpoint": checkpoint,
        "release": release,
        "layout_revision": layout_rev_recorded,
        "asset_repo": asset_repo,
        "asset_revision": asset_revision,
        "manifest_sha256": manifest_sha,
        "selected_trials": len(rows),
        "selected_tasks": sorted({r["task"] for r in rows}),
        "selected_scenes": sorted({r["scene"] for r in rows}),
        "missing_tasks": missing_tasks,
        "shard": args.shard,
        "shards": args.shards,
        "limit": args.limit,
    }
    if not args.dry_run:
        print(json.dumps(coverage, indent=2), flush=True)
    if tier_root is not None and not (args.summary or args.dry_run):
        tier_root.mkdir(parents=True, exist_ok=True)
        scope_id = sha256_bytes(json.dumps(coverage, sort_keys=True).encode("utf-8"))[:16]
        write_json_atomic(tier_root / f"coverage-{scope_id}.json", coverage)

    def identity_for(row):
        return build_identity(
            row,
            spec=spec,
            factory=factory,
            tier=tier,
            method=method,
            checkpoint=checkpoint,
            layout_revision=layout_rev_recorded,
            asset_repo=asset_repo,
            asset_revision=asset_revision,
            manifest_sha256=manifest_sha,
            release=release,
            contract_metadata=contract_metadata,
            extra_args=extra,
            controller_bin=controller_bin,
            layout_condition=layout_condition,
        )

    def write_summary():
        if tier_root is None or results_root is None:
            raise ValueError("--summary requires --output")
        is_shard_run = args.shards > 1 and not args.summary
        summary_path = summarize_results(
            rows,
            tier_root=tier_root,
            policy=spec.name,
            tier=tier,
            method=method,
            checkpoint=checkpoint,
            layout_revision=layout_rev_recorded,
            asset_revision=asset_revision,
            manifest_sha256=manifest_sha,
            release=release,
            factory=factory,
            method_kind=spec.kind,
            require_model_timing=spec.reports_model_timing,
            summary_filename=(
                f"summary-shard-{args.shard}-of-{args.shards}.json"
                if is_shard_run
                else "summary.json"
            ),
            trial_directory=trial_directory,
            layout_condition=layout_condition,
            matches_identity=lambda row, recorded: identity_matches(recorded, identity_for(row)),
        )
        if is_shard_run:
            performance = read_json(summary_path)["performance"]
            print(
                f"{tier['difficulty']} (shard {args.shard + 1}/{args.shards}): "
                f"valid={performance['valid']}/{performance['planned']} "
                f"successes={performance['successes']} "
                f"native_sr_macro={performance['native_sr_macro']} "
                f"mean_score={performance['mean_score']}  {summary_path}",
                flush=True,
            )
            return
        if written_summaries is not None:
            written_summaries.append((results_root, summary_path))
            return
        _, _, terminal = write_summary_tables(results_root, [summary_path])
        print(terminal, flush=True)

    def checked_layout(row):
        layout = fetch(f"embodiments/{embodiment}/{row['path']}")
        check_layout(
            layout,
            row,
            contract_metadata=contract_metadata,
            expected_embodiment=source_embodiment,
            target_embodiment=embodiment,
        )
        return layout

    def trials():
        for row in rows:
            yield row, checked_layout(row), trial_directory(row)

    if args.summary:
        # Check the local bytes even when no worker will replay the layout.
        for row in rows:
            checked_layout(row)
        write_summary()
        return 0

    if not (args.run or args.check_config or args.dry_run):
        return 0
    if not rows:
        raise ValueError("no matching trials selected")
    if tier_root is None:
        raise ValueError("suite execution and dry-run require --output")
    if args.gpu is None and not args.dry_run:
        raise ValueError("suite execution requires --gpu")

    def command_for(layout, trial):
        if spec.kind == "agent":
            if args.check_config:
                raise ValueError("--check-config is only supported by worker-driven suites")
            episode = [
                "--layout",
                str(layout),
                "--difficulty",
                tier["difficulty"],
                "--evaluation-method",
                method,
                "--env-python",
                str(args.env_python),
            ]
            if not any(
                token == "--startup-timeout-s" or token.startswith("--startup-timeout-s=")
                for token in extra
            ):
                episode.extend(("--startup-timeout-s", str(args.startup_timeout_s)))
            return build_controller_command(
                spec,
                episode=episode,
                output=trial,
                mode=None,
                extra=extra,
                controller_bin=args.rpent_bin,
                embodiment=embodiment,
            )
        return build_worker_command(
            spec,
            env_python=args.env_python,
            layout=layout,
            trial=trial,
            embodiment=embodiment,
            tier=tier,
            gpu=args.gpu,
            method=method,
            checkpoint=checkpoint,
            planner_python=args.planner_python,
            planner_cache=args.planner_cache,
            check_config=args.check_config,
            extra=extra,
        )

    if args.dry_run:
        print(json.dumps([command_for(layout, trial) for _, layout, trial in trials()], indent=2))
        return 0

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if args.gpu < 0 or (visible and str(args.gpu) not in visible.split(",")):
        raise ValueError(
            f"physical GPU {args.gpu} is not visible (CUDA_VISIBLE_DEVICES={visible!r})"
        )

    assets = resolve_assets(
        asset_root=args.asset_root,
        asset_revision=asset_revision,
        cache=asset_cache,
        asset_repo=asset_repo,
        use_local_checkout_assets=explicit_cache is None,
    )

    def _is_completed(row, trial):
        done = trial / "completed.json"
        if not done.is_file():
            return False
        try:
            return identity_matches(read_json(done), identity_for(row))
        except (OSError, ValueError):
            return False

    all_completed = args.run and all(_is_completed(row, trial_directory(row)) for row in rows)
    server_metadata = None
    if endpoint and spec.probe_path and not args.skip_endpoint_probe and not all_completed:
        if spec.checkpoint_metadata_key and (args.checkpoint or default_ckpt):
            expected_metadata = {**expected_metadata, spec.checkpoint_metadata_key: checkpoint}
        server_metadata = probe_endpoint(spec, endpoint, expected_metadata=expected_metadata)
        if args.run and server_metadata.get("backend") == "mock":
            raise ValueError("a mock endpoint cannot produce a formal evaluation result")

    def env_for_trial():
        return _trial_env(
            spec=spec,
            endpoint=endpoint,
            assets=assets,
            gpu=args.gpu,
            kit_cache=args.kit_cache,
            cpu_threads=args.cpu_threads,
            startup_timeout_s=args.startup_timeout_s,
            contract=contract_path,
        )

    if args.check_config:
        for row, layout, trial in trials():
            subprocess.run(command_for(layout, trial), cwd=HERE, env=env_for_trial(), check=True)
            print(
                f"PREFLIGHT_OK {trial_id(row)} layout_index={row.get('layout_index')} "
                f"{tier['mode']} {tier['difficulty']} {tier['time_scale']}",
                flush=True,
            )
        return 0

    failures = 0
    failed_log = tier_root / "failed_trials.tsv"
    for row, layout, trial in trials():
        tid = trial_id(row)
        ident = identity_for(row)
        with trial_lock(trial):
            done = trial / "completed.json"
            if done.is_file() and identity_matches(read_json(done), ident):
                recorded = read_json(done)
                validate_completed_trial(
                    trial,
                    row,
                    recorded,
                    tier=tier,
                    method=method,
                    method_kind=spec.kind,
                    layout_condition=layout_condition,
                    require_model_timing=spec.reports_model_timing,
                )
                print(f"SKIP_COMPLETED {tid} ({tier['difficulty']})", flush=True)
                continue
            if done.is_file():
                raise ValueError(f"changed evaluation inputs for completed trial: {trial}")
            if trial.is_dir():
                if not any(
                    (trial / name).is_file() for name in ("started.json", "incomplete.json")
                ):
                    raise ValueError(f"existing trial directory has no resume receipt: {trial}")
                # Preserve interrupted runs and their logs before starting a fresh episode.
                trial.rename(trial.with_name(f"{trial.name}.incomplete-{time.time_ns()}"))
            trial.mkdir(exist_ok=False)
            cmd = command_for(layout, trial)
            write_json_atomic(
                trial / "started.json",
                {
                    **ident,
                    "argv": cmd,
                    "endpoint": endpoint,
                    "server_metadata": server_metadata,
                    "host": socket.gethostname(),
                    "gpu": args.gpu,
                    "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
            )
            try:
                print(f"RUN {tid} ({tier['difficulty']}) :: {shlex.join(cmd)}", flush=True)
                with (trial / "console.log").open("w", encoding="utf-8") as log:
                    worker = subprocess.run(
                        cmd,
                        cwd=HERE,
                        env=env_for_trial(),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                _check_trial_exit(worker, trial, spec.kind)
                metrics = validate_trial_result(
                    trial,
                    row,
                    tier=tier,
                    method=method,
                    method_kind=spec.kind,
                    layout_condition=layout_condition,
                )
                if spec.kind != "agent":
                    verify_task_log(trial, metrics, require_model_timing=spec.reports_model_timing)
                frozen_run = read_json(layout).get("protocol") or {}
                if any(
                    metrics["budget"].get(k) != frozen_run[k]
                    for k in ("max_sim_time_s", "max_env_steps")
                    if frozen_run.get(k) is not None
                ):
                    raise ValueError(f"AT-Score budget differs from fixed layout: {trial}")

                write_json_atomic(
                    done,
                    {
                        **ident,
                        **({"task_log_version": 2} if spec.kind != "agent" else {}),
                        "anytime_progress_sha256": (
                            verify_progress(metrics, tier)
                            if spec.kind != "agent" or "anytime_progress" in metrics
                            else None
                        ),
                        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    },
                )
                score = (metrics.get("task_score") or {}).get("total")
                print(
                    f"DONE {tid} ({tier['difficulty']}) status={metrics['status']} score={score}",
                    flush=True,
                )
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
                diagnostics: dict[str, Any] = {
                    "trial_id": tid,
                    "error": str(exc),
                    "failed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                env_dir = trial / "environment"
                env0_res = env_dir / "env_0" / "result.json"
                top_res = env_dir / "result.json"
                res_path = (
                    env0_res if env0_res.is_file() else (top_res if top_res.is_file() else None)
                )
                if res_path is not None:
                    try:
                        rep = read_json(res_path)
                    except (OSError, ValueError):
                        rep = None
                    if isinstance(rep, dict):
                        diagnostics.update(
                            result_file=str(res_path.relative_to(trial)),
                            valid=rep.get("valid"),
                            outcome=rep.get("outcome"),
                            infrastructure_error=rep.get("infrastructure_error"),
                            infrastructure_reason=rep.get("infrastructure_reason"),
                        )
                failure_summary = None
                for candidate in (env_dir / "failure.txt", env_dir / "env_0" / "failure.txt"):
                    if candidate.is_file():
                        try:
                            lines = candidate.read_text(
                                encoding="utf-8", errors="replace"
                            ).splitlines()
                        except OSError:
                            lines = []
                        non_empty = [line.strip() for line in lines if line.strip()]
                        if non_empty:
                            diagnostics["failure_log"] = str(candidate.relative_to(trial))
                            diagnostics["failure_log_tail"] = "\n".join(lines[-20:])
                            failure_summary = non_empty[-1]
                        break
                for ep_path in sorted(
                    (env_dir / "env_0" / "episodes").glob("*/episode_metrics.json")
                ):
                    ep = read_json(ep_path)
                    diagnostics.update(
                        metrics=str(ep_path.relative_to(trial)),
                        status=ep.get("status"),
                        stop_reason=ep.get("stop_reason"),
                    )
                write_json_atomic(trial / "incomplete.json", diagnostics)
                failures += 1
                summary_text = (
                    f"{exc} ({failure_summary})"
                    if failure_summary and failure_summary not in str(exc)
                    else str(exc)
                )
                with failed_log.open("a", encoding="utf-8") as f:
                    f.write(
                        f"{diagnostics['failed_utc']}\t{tid}\t{tier['difficulty']}\t{summary_text}\n"
                    )
                if not args.continue_on_error:
                    raise
                print(f"FAILED {tid} ({tier['difficulty']}): {exc}", flush=True)

    write_summary()
    return 1 if failures else 0


def _default_checkpoint_for(
    spec: PolicySpec,
    *,
    embodiment: str,
    contract_path: Path | None,
    default_contract: Path | None,
) -> str | None:
    if spec.default_checkpoint:
        return spec.default_checkpoint
    uses_default_panda_contract = embodiment == "panda_gripper" and (
        contract_path is None
        or (
            default_contract is not None
            and contract_path.exists()
            and default_contract.exists()
            and contract_path.resolve() == default_contract.resolve()
        )
    )
    if uses_default_panda_contract and spec.default_model_repo and spec.default_model_subpath:
        revision_suffix = f"@{spec.default_model_revision}" if spec.default_model_revision else ""
        return f"{spec.default_model_repo}{revision_suffix}:{spec.default_model_subpath}"
    return None


def _checkpoint_id(spec, contract_metadata):
    if spec.default_checkpoint:
        return spec.default_checkpoint
    if not contract_metadata and spec.default_model_repo and spec.default_model_subpath:
        revision_suffix = f"@{spec.default_model_revision}" if spec.default_model_revision else ""
        return f"{spec.default_model_repo}{revision_suffix}:{spec.default_model_subpath}"
    return spec.name
