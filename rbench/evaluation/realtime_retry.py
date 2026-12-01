"""Retry native Realtime timing failures once per planned environment."""

import fcntl
import json
import os
import subprocess
from collections import Counter
from math import isfinite
from pathlib import Path

from .native import TASK_TERMINALS, write_json_atomic

_RETRY_REASONS = frozenset({"realtime_image_timeout", "realtime_clock_overrun"})


def _read_object(path):
    try:
        # Some task diagnostics use IEEE sentinels for unavailable measurements.
        result = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
    except FileNotFoundError:
        return {}, "result_missing"
    except (OSError, ValueError):
        return {}, "result_unreadable"
    if not isinstance(result, dict):
        return {}, "result_unreadable"
    return result, None


def _score(result, metrics):
    outcome = result.get("outcome")
    if (
        outcome == "infrastructure_invalid"
        or result.get("infrastructure_error")
        or result.get("infrastructure_reason")
    ):
        return None
    if result.get("valid") is True and outcome in TASK_TERMINALS:
        if metrics:
            success = outcome == "success"
            if (
                metrics.get("status") != ("success" if success else "failure")
                or metrics.get("native_verdict") is not success
            ):
                return None
            breakdown = metrics.get("task_score")
            score = breakdown.get("total") if isinstance(breakdown, dict) else None
            if result.get("final_score") is not None and result["final_score"] != score:
                return None
        else:
            task_result = result.get("task_result")
            score = result.get("final_score")
            if score is None and isinstance(task_result, dict):
                score = task_result.get("score")
    elif result.get("valid") is False:
        # A native, explicitly certified controller failure still has a task score.
        if (
            metrics.get("verdict_source") != "RBench.method_failure"
            or metrics.get("status") != "failure"
            or metrics.get("native_verdict") is not False
            or metrics.get("run_id") != result["episode_id"]
            or metrics.get("seed") != result["seed"]
            or metrics.get("task") != result.get("task_id")
        ):
            return None
        breakdown = metrics.get("task_score")
        score = breakdown.get("total") if isinstance(breakdown, dict) else None
    else:
        return None
    if type(score) is int and 0 <= score <= 100 and (score == 100) == (outcome == "success"):
        return score
    return None


def _attempts(output, seeds, returncode, seen_ids, attempt_number):
    paths = [output / f"env_{env_id}/result.json" for env_id in range(len(seeds))]
    reports = [_read_object(path) for path in paths]
    id_counts = Counter(
        result["episode_id"]
        for result, error in reports
        if error is None and isinstance(result.get("episode_id"), str)
    )
    attempts = {}
    for env_id, (seed, path, (result, error)) in enumerate(zip(seeds, paths, reports, strict=True)):
        episode_id = result.get("episode_id")
        if error is None:
            if (
                type(result.get("seed")) is not int
                or result["seed"] != seed
                or type(result.get("env_id")) is not int
                or result["env_id"] != env_id
                or not isinstance(episode_id, str)
                or not episode_id
                or "/" in episode_id
                or episode_id in {".", ".."}
                or id_counts[episode_id] != 1
                or episode_id in seen_ids
            ):
                error = "result_identity_mismatch"
        metrics = {}
        if error is None:
            metrics, metrics_error = _read_object(
                path.parent / "episodes" / episode_id / "episode_metrics.json"
            )
            if metrics_error == "result_unreadable" or not isinstance(
                metrics.get("execution", {}), dict
            ):
                error = "metrics_unreadable"
            elif metrics and (metrics.get("run_id"), metrics.get("task"), metrics.get("seed")) != (
                episode_id,
                result.get("task_id"),
                seed,
            ):
                error = "metrics_identity_mismatch"
        score = _score(result, metrics) if error is None else None
        sim = result.get("sim_time_s")
        wall = result.get("wall_time_s")
        rtf = None
        if (
            type(sim) in (int, float)
            and type(wall) in (int, float)
            and isfinite(sim)
            and isfinite(wall)
            and sim >= 0
            and wall > 0
        ):
            rtf = sim / wall
        attempt = {
            "number": attempt_number,
            "output": str(output),
            "result_path": str(path),
            "returncode": returncode,
            "num_envs": len(seeds),
            "env_id": env_id,
            "episode_id": episode_id,
            "seed": seed,
            "task": result.get("task_id"),
            "layout_id": result.get("layout_id"),
            "valid": result.get("valid"),
            "outcome": result.get("outcome"),
            "infrastructure_error": result.get("infrastructure_error"),
            "infrastructure_reason": result.get("infrastructure_reason"),
            "task_result": result.get("task_result"),
            "sim_time_s": sim,
            "wall_time_s": wall,
            "rtf": rtf,
            "final_score": score,
        }
        if metrics and error is None:
            attempt["condition"] = {
                key: metrics.get(key)
                for key in (
                    "scene",
                    "budget",
                    "method",
                    "method_kind",
                    "checkpoint",
                    "instruction_version",
                )
            }
            # A replacement can run with fewer slots. Its visual and timing contract must match.
            attempt["condition"]["execution"] = {
                key: value
                for key, value in metrics.get("execution", {}).items()
                if key != "num_envs"
            }
        if error is not None:
            attempt["result_error"] = error
        attempts[seed] = attempt
    seen_ids.update(id_counts)
    return attempts


def _retryable(attempt):
    reason = attempt["infrastructure_reason"]
    return (
        "result_error" not in attempt
        and attempt["valid"] is False
        and attempt["outcome"] == "infrastructure_invalid"
        and isinstance(reason, str)
        and reason in _RETRY_REASONS
    )


def _settle(seed, attempts):
    if len(attempts) == 2:
        first, retry = attempts
        if (
            first["task"] != retry["task"]
            or first["layout_id"] != retry["layout_id"]
            or first.get("condition") != retry.get("condition")
        ) and "result_error" not in retry:
            retry["result_error"] = "retry_condition_mismatch"
            retry["final_score"] = None
    accepted = next((a for a in attempts if a["final_score"] is not None), None)
    return {
        "seed": seed,
        "outcome": accepted["outcome"] if accepted else "evaluation_incomplete",
        "final_score": accepted["final_score"] if accepted else None,
        "selected_attempt": accepted["number"] if accepted else None,
        "attempts": attempts,
    }


def _batch_result(episodes):
    valid = sum(episode["selected_attempt"] is not None for episode in episodes)
    scores = [episode["final_score"] for episode in episodes if episode["final_score"] is not None]
    successes = sum(episode["outcome"] == "success" for episode in episodes)
    return {
        "planned": len(episodes),
        "valid": valid,
        "unresolved": len(episodes) - valid,
        "coverage": valid / len(episodes),
        "success_rate": successes / valid if valid else None,
        "mean_score": sum(scores) / valid if valid else None,
        "episodes": episodes,
    }


def verify_batch(path):
    """Rebuild a saved settlement from the adjacent native runs, even after relocation."""
    output = path.parent
    ledger = json.loads(path.read_text())
    if not isinstance(ledger, dict) or not isinstance(ledger.get("episodes"), list):
        raise ValueError(f"Invalid realtime settlement: {path}")
    for episode in ledger["episodes"]:
        if (
            not isinstance(episode, dict)
            or not isinstance(episode.get("attempts"), list)
            or not all(isinstance(a, dict) for a in episode["attempts"])
        ):
            raise ValueError(f"Invalid attempt list in realtime settlement: {path}")
    seeds = [episode["seed"] for episode in ledger["episodes"]]
    if (
        not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError(f"Invalid realtime settlement seeds: {path}")
    seen = set()

    def load(folder, expected, number):
        slots = {item.name for item in folder.glob("env_*") if item.is_dir()}
        if slots - {f"env_{i}" for i in range(len(expected))}:
            raise ValueError(f"Native slot inventory disagrees with settlement: {folder}")
        attempts = _attempts(folder, expected, None, seen, number)
        for attempt in attempts.values():
            # A launch can exit before this slot writes anything. The comparison
            # below still requires the original ledger to have recorded this absence.
            if attempt.get("result_error") == "result_missing":
                continue
            if attempt.get("result_error") or not attempt.get("condition"):
                raise ValueError(
                    f"Missing or inconsistent native evidence: {attempt['result_path']}"
                )
        return attempts

    first = load(output, seeds, 1)
    retry_dir = output / "retry-1"
    retries = {}
    if retry_dir.exists():
        eligible = [seed for seed in seeds if _retryable(first[seed])]
        if not eligible:
            raise ValueError(f"Retry without an eligible native timing failure: {retry_dir}")
        retries = load(retry_dir, eligible, 2)
    rebuilt = [
        _settle(seed, [first[seed], retries[seed]] if seed in retries else [first[seed]])
        for seed in seeds
    ]

    # Recorded command paths and process exit codes do not certify native outcomes.
    # Compare all scoring inputs, per-slot decisions and totals, including number types.
    def comparable(summary):
        return {
            **summary,
            "episodes": [
                {
                    **episode,
                    "attempts": [
                        {
                            k: v
                            for k, v in a.items()
                            if k not in {"output", "result_path", "returncode"}
                        }
                        for a in episode["attempts"]
                    ],
                }
                for episode in summary["episodes"]
            ],
        }

    if json.dumps(comparable(ledger), sort_keys=True) != json.dumps(
        comparable(_batch_result(rebuilt)), sort_keys=True
    ):
        raise ValueError(f"Realtime settlement disagrees with native evidence: {path}")
    return rebuilt


def run_realtime_batch(output, seeds, launch, *, allow_retry=True):
    """Call launch(output, seeds) and score only native per-environment results.

    The caller supplies an identical task, scene, policy and evaluation budget
    for each invocation. Each launch creates a fresh native environment and
    fresh policy sessions for the requested seeds.
    """
    seeds = tuple(seeds)
    if (
        not seeds
        or any(type(seed) is not int or seed < 0 for seed in seeds)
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
        first = _attempts(output, seeds, launch(output, seeds), seen_ids, 1)
        retry_seeds = tuple(seed for seed in seeds if allow_retry and _retryable(first[seed]))
        retry = {}
        if retry_seeds:
            retry_output = output / "retry-1"
            retry_output.mkdir()
            retry = _attempts(
                retry_output, retry_seeds, launch(retry_output, retry_seeds), seen_ids, 2
            )
        episodes = [
            _settle(seed, [first[seed], retry[seed]] if seed in retry else [first[seed]])
            for seed in seeds
        ]
        result = _batch_result(episodes)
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
        result, error = _read_object(result_path)
        record = {"command": command, "returncode": returncode, "result_path": str(result_path)}
        if error is None:
            for key in ("valid", "outcome", "infrastructure_error", "task_result"):
                record[key] = result.get(key)
        else:
            record[error] = True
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
