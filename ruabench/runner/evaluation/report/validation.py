"""Validate externally supplied episode values before including them in a summary."""

import json
import math
from collections import Counter
from collections.abc import Mapping
from math import isclose, isfinite
from pathlib import Path
from typing import Any

import numpy as np

from ruabench.runner.evaluation.metrics.anytime import verify_progress
from ruabench.runner.evaluation.metrics.episode_metrics import TASK_TERMINALS

from .trial import member, read_json, trial_id


def _number(value, name, minimum=0, maximum=None):
    if value is None:
        return
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or (isinstance(value, (float, np.floating)) and not isfinite(value))
    ):
        raise ValueError(f"{name} must be a finite number")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is out of range: {value!r}")


def _after(first, second):
    # Durations may have been rounded separately for serialization.
    return (
        first is not None
        and second is not None
        and first > second
        and not isclose(first, second, rel_tol=1e-9, abs_tol=1e-6)
    )


def canonical_environment(record):
    """Use one benchmark identity for comparisons without rewriting stored metrics."""
    name = record.get("environment")
    return "ruabench" if name == "rbench" else name


def _verdict_source(record):
    source = record.get("verdict_source")
    if isinstance(source, str) and source.startswith("RBench."):
        return "RUABench." + source.removeprefix("RBench.")
    return source


def validate_episode(record):
    status = record["status"]
    verdict = {"success": True, "failure": False, "unresolved": None, "infra_invalid": None}
    if status not in verdict:
        raise ValueError(f"Invalid episode status {status!r}")
    if record["native_verdict"] is not verdict[status]:
        if status == "success":
            raise ValueError("Success requires a positive native verdict")
        raise ValueError(f"Inconsistent native verdict for {status}: {record['native_verdict']!r}")
    source = _verdict_source(record)
    native_status = record.get("native_task_status")
    if source == "RUABench.TaskResult.status" and (
        status not in {"success", "failure"} or native_status != status
    ):
        raise ValueError(f"Native task status {native_status!r} contradicts {status!r}")
    if (
        source in {"RUABench.method_failure", "RUABench.runtime_outcome"}
        and native_status == "success"
    ):
        raise ValueError("A native task success contradicts a method or runtime failure")
    if source == "RUABench.method_failure" and status != "failure":
        raise ValueError("A method failure must have a failure verdict")
    if source == "RUABench.runtime_outcome" and status != "failure":
        raise ValueError("A runtime stop cannot certify a native success")
    if isinstance(record["seed"], (bool, np.bool_)) or not isinstance(
        record["seed"], (int, np.integer)
    ):
        raise ValueError("Expected an integer record seed")
    run_id = record["run_id"]
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("Expected a nonempty run_id")
    if not isinstance(record.get("manual_intervention", False), (bool, np.bool_)):
        raise ValueError("manual_intervention must be a boolean")

    score = record.get("task_score")
    if score is not None:
        if not isinstance(score, Mapping):
            raise ValueError("task_score must be an object")
        total = score.get("total")
        _number(total, "task_score.total", maximum=100)
        if canonical_environment(record) == "ruabench" and total is not None:
            if (status == "success" and total != 100) or (status == "failure" and total == 100):
                raise ValueError(f"Invalid RUABench score {total} for {status}")
        for group in (
            "points",
            "weights",
            "checks",
            "current_checks",
        ):
            if not isinstance(score.get(group, {}), Mapping):
                raise ValueError(f"task_score.{group} must be an object")
        for group in ("points", "weights"):
            for name, value in score.get(group, {}).items():
                _number(value, f"task_score.{group}.{name}", maximum=100)
        for name, points in score.get("points", {}).items():
            weight = score.get("weights", {}).get(name)
            if weight is not None and points is not None and points > weight:
                raise ValueError(f"Subtask {name!r} points {points} exceed weight {weight}")
        # Failure can cap an earned subtotal of 100 at 99.
        adjustment = score.get("completion_adjustment")
        _number(adjustment, "completion_adjustment", minimum=-100, maximum=100)
        points = score.get("points", {})
        weights = score.get("weights", {})
        if (
            canonical_environment(record) == "ruabench"
            and total is not None
            and adjustment is not None
            and weights
            and set(points) == set(weights)
            and all(value is not None for value in points.values())
            and all(value is not None for value in weights.values())
            and isclose(math.fsum(weights.values()), 100.0, abs_tol=1e-6)
            and not isclose(math.fsum(points.values()) + adjustment, total, abs_tol=1e-6)
        ):
            raise ValueError(
                f"Inconsistent RUABench task_score total {total}: "
                f"points sum {math.fsum(points.values())} + completion_adjustment {adjustment}"
            )
        for group in ("checks", "current_checks"):
            for name, value in score.get(group, {}).items():
                if value is not None and not isinstance(value, (bool, np.bool_)):
                    raise ValueError(f"task_score.{group}.{name} must be a boolean")

    timing = record["timing"]
    if not isinstance(timing, Mapping):
        raise ValueError("timing must be an object")
    for name in ("run_s", "stop_s", "tail_s", "success_s", "observed_s"):
        _number(timing[name], f"timing.{name}")
    run, stop, tail = timing["run_s"], timing["stop_s"], timing["tail_s"]
    success, observed = timing["success_s"], timing["observed_s"]
    if success is not None and status != "success":
        raise ValueError(f"Only a successful episode may have success_s, got {status}")
    if (
        _after(stop, run)
        or _after(success, stop)
        or _after(success, run)
        or any(_after(value, observed) for value in (run, stop, success))
    ):
        raise ValueError(f"Out-of-order episode timing for {run_id}")
    executor = timing.get("executor_run_s")
    _number(executor, "timing.executor_run_s")
    if _after(stop, executor) or _after(executor, observed):
        raise ValueError(f"Out-of-order executor timing for {run_id}")
    if tail is not None and (
        stop is None or run is None or not isclose(run, stop + tail, rel_tol=1e-9, abs_tol=1e-6)
    ):
        raise ValueError("tail_s requires run_s equal to stop_s + tail_s")


def _summarize_timing(values):
    if not values:
        return {}
    values = sorted(values)
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p95": values[int((len(values) - 1) * 0.95)],
        "max": values[-1],
    }


_RETRY_REASONS = frozenset({"realtime_image_timeout", "realtime_clock_overrun"})


def read_result_object(path):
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
        or result.get("infrastructure_error") is not None
        or result.get("infrastructure_reason") is not None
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
        episode_id = result.get("episode_id")
        if (
            outcome not in ("agent_error", "agent_invalid_action")
            or not isinstance(episode_id, str)
            or not episode_id.strip()
            or not result.get("task_id")
            or any(
                isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer))
                for seed in (result.get("seed"), metrics.get("seed"))
            )
            or metrics.get("infrastructure_reason") is not None
            or metrics.get("infrastructure_error") is not None
            or metrics.get("native_task_status") == "success"
            or metrics.get("stop_reason", outcome) != outcome
            or _verdict_source(metrics) != "RUABench.method_failure"
            or metrics.get("status") != "failure"
            or metrics.get("native_verdict") is not False
            or metrics.get("run_id") != episode_id
            or metrics.get("seed") != result["seed"]
            or metrics.get("task") != result.get("task_id")
        ):
            return None
        breakdown = metrics.get("task_score")
        score = breakdown.get("total") if isinstance(breakdown, dict) else None
    else:
        return None
    if (
        not isinstance(score, (bool, np.bool_))
        and isinstance(score, (int, np.integer))
        and 0 <= score <= 100
        and (score == 100) == (outcome == "success")
    ):
        return score
    return None


def read_batch_attempts(output, seeds, returncode, seen_ids, attempt_number):
    paths = [output / f"env_{env_id}/result.json" for env_id in range(len(seeds))]
    reports = [read_result_object(path) for path in paths]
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
                isinstance((guard_value := result.get("seed")), (bool, np.bool_))
                or not isinstance(guard_value, (int, np.integer))
                or result["seed"] != seed
                or isinstance((guard_value := result.get("env_id")), (bool, np.bool_))
                or not isinstance(guard_value, (int, np.integer))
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
            metrics, metrics_error = read_result_object(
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
            elif metrics and metrics.get("execution", {}).get(
                "collider_pack_version"
            ) != result.get("collider_pack_version"):
                error = "metrics_identity_mismatch"
        score = _score(result, metrics) if error is None else None
        sim = result.get("sim_time_s")
        wall = result.get("wall_time_s")
        rtf = None
        if (
            not isinstance(sim, (bool, np.bool_))
            and isinstance(sim, (int, float, np.integer, np.floating))
            and not isinstance(wall, (bool, np.bool_))
            and isinstance(wall, (int, float, np.integer, np.floating))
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


def retryable_attempt(attempt):
    reason = attempt["infrastructure_reason"]
    return (
        "result_error" not in attempt
        and attempt["valid"] is False
        and attempt["outcome"] == "infrastructure_invalid"
        and isinstance(reason, str)
        and reason in _RETRY_REASONS
    )


def settle_attempts(seed, attempts):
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


def batch_result(episodes):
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
        or any(
            isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) or s < 0
            for s in seeds
        )
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError(f"Invalid realtime settlement seeds: {path}")
    seen = set()

    def load(folder, expected, number):
        slots = {item.name for item in folder.glob("env_*") if item.is_dir()}
        if slots - {f"env_{i}" for i in range(len(expected))}:
            raise ValueError(f"Native slot inventory disagrees with settlement: {folder}")
        attempts = read_batch_attempts(folder, expected, None, seen, number)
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
        eligible = [seed for seed in seeds if retryable_attempt(first[seed])]
        if not eligible:
            raise ValueError(f"Retry without an eligible native timing failure: {retry_dir}")
        retries = load(retry_dir, eligible, 2)
    rebuilt = [
        settle_attempts(seed, [first[seed], retries[seed]] if seed in retries else [first[seed]])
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
        comparable(batch_result(rebuilt)), sort_keys=True
    ):
        raise ValueError(f"Realtime settlement disagrees with native evidence: {path}")
    return rebuilt


def validate_trial_result(
    trial: Path,
    row: dict[str, Any],
    *,
    tier: dict[str, Any],
    method: str,
    method_kind: str = "vla",
    layout_condition: dict | None = None,
) -> dict[str, Any]:
    """Validate native episode artifacts and return the verified episode_metrics record."""
    env_dir = trial / "environment"
    env0_report_path = env_dir / "env_0" / "result.json"
    if not env0_report_path.is_file():
        raise ValueError(f"missing native env_0/result.json: {env0_report_path}")
    report = read_json(env0_report_path)
    physics_snapshot(report)
    if layout_condition:
        protocol = read_json(env_dir / "result.json").get("layout_protocol") or {}
        expected = {**layout_condition["protocol"], "source_sha256": row["sha256"]}
        actual = {key: protocol[key] for key in expected if key in protocol}
        if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(
                f"native layout protocol differs from the evaluation protocol: {trial}"
            )

    episode_files = sorted((env_dir / "env_0" / "episodes").glob("*/episode_metrics.json"))
    if len(episode_files) != 1:
        raise ValueError(
            f"expected exactly 1 episode_metrics.json under {env_dir}, found {len(episode_files)}"
        )
    metrics = read_json(episode_files[0])
    version = (metrics.get("execution") or {}).get("collider_pack_version")
    if version != report.get("collider_pack_version"):
        raise ValueError(
            f"episode metrics and native report disagree on collider_pack_version: {trial}"
        )

    difficulty = report.get("difficulty") or {}
    raw_scale = difficulty.get("time_scale")
    scale_ok = (
        raw_scale is None
        or (
            not isinstance(raw_scale, (bool, np.bool_))
            and isinstance(raw_scale, (int, float, np.integer, np.floating))
            and math.isclose(float(raw_scale), tier["time_scale"], rel_tol=1e-6, abs_tol=1e-9)
        )
        if tier["mode"] == "offline"
        else (
            not isinstance(raw_scale, (bool, np.bool_))
            and isinstance(raw_scale, (int, float, np.integer, np.floating))
            and math.isclose(float(raw_scale), tier["time_scale"], rel_tol=1e-6, abs_tol=1e-9)
        )
    )
    outcome = report.get("outcome")
    budget_expired = False
    if outcome == "timeout" and report.get("valid") is True:
        top = read_json(env_dir / "result.json")
        budget = metrics["budget"]
        steps = budget["max_env_steps"]
        hz = metrics["execution"]["physics_hz"]
        budget_expired = (
            not isinstance(steps, (bool, np.bool_))
            and isinstance(steps, (int, np.integer))
            and steps > 0
            and hz > 0
            and metrics["status"] == "failure"
            and metrics["native_verdict"] is False
            and metrics["stop_reason"] == top["outcome"] == outcome
            and top["valid"] is True
            and top["physics_steps"] == steps
            and math.isclose(top["sim_time_s"], report["sim_time_s"], abs_tol=1e-8, rel_tol=0)
            and math.isclose(report["sim_time_s"], steps / hz, abs_tol=1e-8, rel_tol=0)
            and math.isclose(
                report["sim_time_s"], budget["max_sim_time_s"], abs_tol=1e-8, rel_tol=0
            )
            and not isinstance(metrics["task_score"]["total"], (bool, np.bool_))
            and isinstance(metrics["task_score"]["total"], (int, float, np.integer, np.floating))
            and math.isfinite(metrics["task_score"]["total"])
        )
    if report.get("valid") is False:
        accepted = _score(report, metrics) is not None
    else:
        accepted = report.get("valid") is True and (
            outcome == metrics.get("status") or budget_expired
        )
    if (
        metrics.get("status") not in {"success", "failure"}
        or metrics.get("task") != row["task"]
        or metrics.get("scene") != row["scene"]
        or metrics.get("seed") != row["seed"]
        or metrics.get("method") != method
        or metrics.get("method_kind") != method_kind
        or report.get("infrastructure_error") is not None
        or report.get("infrastructure_reason") is not None
        or not accepted
        or report.get("layout_id") != row["layout_id"]
        or report.get("seed") != row["seed"]
        or report.get("mode") != tier["mode"]
        or difficulty.get("preset") != tier["difficulty"]
        or not scale_ok
    ):
        raise ValueError(
            f"invalid or incomplete native trial result: {trial} "
            f"(status={metrics.get('status')!r}, valid={report.get('valid')!r}, "
            f"outcome={report.get('outcome')!r}, infra_err={report.get('infrastructure_error')!r})"
        )
    schema_version = metrics.get("schema_version")
    if (
        isinstance(schema_version, (bool, np.bool_))
        or not isinstance(schema_version, (int, np.integer))
        or schema_version != 1
    ):
        raise ValueError(f"unsupported episode schema_version {schema_version!r}: {trial}")
    if metrics.get("trial_id") != trial_id(row):
        raise ValueError(
            f"episode trial_id {metrics.get('trial_id')!r} does not match {trial_id(row)!r}: "
            f"{trial}"
        )
    if canonical_environment(metrics) != "ruabench":
        raise ValueError(
            f"unexpected episode environment {canonical_environment(metrics)!r}: {trial}"
        )
    metrics_mode = metrics.get("mode")
    budget = metrics.get("budget", {})
    if not isinstance(budget, Mapping):
        raise ValueError("budget must be an object")
    budget_mode = budget.get("mode")
    if metrics_mode is not None and budget_mode is not None and metrics_mode != budget_mode:
        raise ValueError(f"mode conflicts with budget.mode for {metrics['trial_id']}")
    resolved_mode = budget_mode if metrics_mode is None else metrics_mode
    if resolved_mode is not None and resolved_mode != tier["mode"]:
        raise ValueError(
            f"episode mode {resolved_mode!r} does not match tier mode {tier['mode']!r}: {trial}"
        )
    validate_episode(metrics)
    return metrics


def validate_completed_trial(
    trial: Path,
    row: dict[str, Any],
    recorded: dict[str, Any],
    *,
    tier: dict[str, Any],
    method: str,
    method_kind: str = "vla",
    layout_condition: dict | None = None,
    require_model_timing: bool = False,
) -> dict[str, Any]:
    """Validate a completed trial and its receipt consistently across resume and summary."""
    metrics = validate_trial_result(
        trial,
        row,
        tier=tier,
        method=method,
        method_kind=method_kind,
        layout_condition=layout_condition,
    )
    if recorded.get("collider_pack_version") != (metrics.get("execution") or {}).get(
        "collider_pack_version"
    ):
        raise ValueError(f"receipt and episode metrics disagree on collider_pack_version: {trial}")
    if recorded.get("task_log_version") in (1, 2):
        verify_task_log(trial, metrics, require_model_timing=require_model_timing)
    verify_progress_receipt(recorded, metrics, tier)
    return metrics


def physics_snapshot(report):
    profile = report.get("physics_profile", "frozen")
    overrides = report.get("physics_profile_overrides", [])
    if profile != "frozen" or overrides != []:
        raise ValueError("fixed-layout evaluation requires frozen physics without overrides")
    return profile, overrides


def verify_task_log(trial, metrics, *, require_model_timing: bool = False):
    timing = metrics["timing"]
    summary = timing["model_requests"]
    ep = member(trial / "environment/env_0/episodes", metrics["run_id"])
    ledger = read_json(member(ep, summary["file"]))
    requests = ledger["requests"]
    by_id = {r["request_id"]: r for r in requests}
    if (
        ledger["episode_id"] != metrics["run_id"]
        or len(requests) != summary["requests"]
        or len(by_id) != len(requests)
    ):
        raise ValueError(f"request ledger differs from episode: {ep}")
    submitted = []
    with (trial / "environment/env_0/policy-events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("episode_id") != metrics["run_id"] or event.get("env_id") != 0:
                continue
            if event["type"] == "inference_requested":
                submitted.append(event["request_id"])
            elif event["type"] == "inference_returned":
                receipt = by_id.get(event["request_id"])
                if receipt is None or receipt["model_request_wall_s"] != event["inference_s"]:
                    raise ValueError(f"policy and worker request timing differ: {ep}")
    if submitted != list(by_id):
        raise ValueError(f"policy and worker request IDs differ: {ep}")
    for r in requests:
        wall, model = r["model_request_wall_s"], r["model_inference_s"]
        if r["status"] not in {"completed", "error", "unconfirmed"}:
            raise ValueError(f"invalid request status: {ep}")
        for field in ("world_rollout_s", "action_decode_s"):
            if field in r:
                if model is None or r["status"] != "completed":
                    raise ValueError(f"{field} requires completed server inference: {ep}")
                _number(r[field], field, maximum=model)
        if r["status"] == "unconfirmed":
            if wall is not None or model is not None:
                raise ValueError(f"unconfirmed request has a duration: {ep}")
            continue
        if (
            not isinstance(wall, (int, float))
            or not math.isfinite(wall)
            or wall < 0
            or (wall != r["worker_returned_monotonic_s"] - r["worker_started_monotonic_s"])
        ):
            raise ValueError(f"invalid worker request duration: {ep}")
        if model is None:
            if require_model_timing and r["status"] == "completed":
                raise ValueError(f"missing required server timing: {ep}")
        else:
            _number(model, "server inference duration", maximum=wall + 1e-6)
    for field, count in (
        ("model_inference_s", "server_timed_requests"),
        ("model_request_wall_s", "timed_requests"),
    ):
        values = [r[field] for r in requests if r[field] is not None]
        if timing[field] != _summarize_timing(values) or len(values) != summary[count]:
            raise ValueError(f"request timing summary differs from ledger: {field}")
    native = read_json(trial / "environment/env_0/result.json")
    if (
        native["episode_id"] != metrics["run_id"]
        or not math.isclose(timing["terminal_sim_s"], native["sim_time_s"], abs_tol=1e-8, rel_tol=0)
        or timing["stop_s"] is None
        or not math.isfinite(timing["stop_s"])
        or timing["stop_s"] < 0
        or native["inference_s"] != timing["model_request_wall_s"]
        or native["model_inference_s"] != timing["model_inference_s"]
    ):
        raise ValueError(f"invalid task terminal timing: {ep}")
    for value, limit in (
        (timing["success_s"], timing["stop_s"]),
        (timing["success_sim_s"], timing["terminal_sim_s"] + 1e-8),
    ):
        if (value is not None) != (metrics["native_verdict"] is True) or (
            value is not None and not 0 <= value <= limit
        ):
            raise ValueError(f"invalid time to task success: {ep}")
    score = metrics["task_score"]
    if (
        isinstance(score["total"], (bool, np.bool_))
        or not isinstance(score["total"], (int, float, np.integer, np.floating))
        or not math.isfinite(score["total"])
        or (native["task_result"]["score"] != score["total"])
    ):
        raise ValueError(f"native score differs from task result: {ep}")
    for name, done in score["checks"].items() | score["current_checks"].items():
        if name not in score["subtask_first_completion"] or (
            done and score["subtask_first_completion"][name] is None
        ):
            raise ValueError(f"missing native subtask observation: {ep}/{name}")
    for stamp in score["subtask_first_completion"].values():
        if stamp is not None and not (
            0 <= stamp["first_wall_s"] <= timing["stop_s"]
            and 0 <= stamp["first_sim_s"] <= timing["terminal_sim_s"] + 1e-8
        ):
            raise ValueError(f"subtask timestamp outside episode: {ep}")


def verify_progress_receipt(recorded, metrics, tier):
    if recorded.get("task_log_version") == 2 or "anytime_progress" in metrics:
        if verify_progress(metrics, tier) != recorded.get("anytime_progress_sha256"):
            raise ValueError("changed or missing AT-Score receipt")


def action_event_counts(path):
    """Count shared control ticks once and retain the per-arm evidence."""
    keys = {
        "action_chunk_accepted": ("action_chunks", ("chunk_id",)),
        "action_applied": ("actions_applied", ("chunk_id", "index")),
        "action_buffer_underrun": ("action_buffer_underrun", ("sim_time_s",)),
    }
    counts = {name: 0 for name, _ in keys.values()}
    if not path.is_file():
        return dict.fromkeys(counts)
    per_arm = {}
    shared = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            info = keys.get(event.get("type"))
            if info is None:
                continue
            name, identity = info
            arm = event.get("arm_id")
            if arm is not None:
                if arm not in per_arm:
                    per_arm[arm] = dict.fromkeys(counts, 0)
                per_arm[arm][name] += 1
                key = (name, *(event[field] for field in identity))
                if key in shared:
                    continue
                shared.add(key)
            counts[name] += 1
    if per_arm:
        counts["action_counts_by_arm"] = per_arm
    return counts


def trial_audit_row(
    trial: Path,
    row: dict[str, Any],
    metrics: dict[str, Any],
    recorded: dict[str, Any] | None = None,
) -> dict[str, Any]:
    env_dir = trial / "environment"
    report = read_json(env_dir / "env_0" / "result.json")
    top_path = env_dir / "result.json"
    top = read_json(top_path) if top_path.is_file() else {}

    sim_time_s = report.get("sim_time_s")
    wall_time_s = report.get("wall_time_s")
    rtf = report.get("rtf")
    if rtf is None and sim_time_s is not None and wall_time_s:
        rtf = round(float(sim_time_s) / float(wall_time_s), 6)

    videos = report.get("videos") or top.get("videos") or {}
    video_dropped = sum(int(v.get("dropped", 0)) for v in videos.values() if isinstance(v, dict))
    action_counts = action_event_counts(env_dir / "env_0" / "events.jsonl")
    action_counts.pop("action_counts_by_arm", None)
    profile, overrides = physics_snapshot(top)
    task_score = metrics.get("task_score") or {}
    rec = recorded or {}
    episode_metrics = (
        Path("environment/env_0/episodes") / metrics["run_id"] / "episode_metrics.json"
    )
    requests = (metrics.get("timing") or {}).get("model_requests")
    progress = {} if report.get("mode") == "offline" else metrics.get("anytime_progress") or {}
    return {
        "run_id": metrics["run_id"],
        "episode_metrics": str(episode_metrics),
        "model_request_log": str(episode_metrics.with_name(requests["file"])) if requests else None,
        "trial_id": trial_id(row),
        "task": row["task"],
        "scene": row["scene"],
        "layout_index": row.get("layout_index"),
        "seed": row["seed"],
        "layout_id": row["layout_id"],
        "layout_sha256": row["sha256"],
        "status": metrics.get("status"),
        "valid": report.get("valid"),
        "outcome": report.get("outcome"),
        "score": task_score.get("total"),
        "at_score": progress.get("at_score"),
        "t_max_wall_s": progress.get("t_max_wall_s"),
        "score_points": task_score.get("points"),
        "subtask_first_completion": task_score.get("subtask_first_completion"),
        "without_completion_flag": task_score.get("without_completion_flag"),
        "timing": metrics.get("timing"),
        "mode": report.get("mode"),
        **(
            {"collider_pack_version": report["collider_pack_version"]}
            if "collider_pack_version" in report
            else {}
        ),
        "difficulty": (report.get("difficulty") or {}).get("preset"),
        "time_scale": (report.get("difficulty") or {}).get("time_scale"),
        "sim_time_s": sim_time_s,
        "wall_time_s": wall_time_s,
        "rtf": rtf,
        "max_lag_s": (
            report["max_lag_s"] if report.get("max_lag_s") is not None else top.get("max_lag_s")
        ),
        "image_age_s": top.get("image_age_s"),
        "max_pending_image_age_s": top.get("max_pending_image_age_s"),
        "image_age_budget_s": top.get("image_age_budget_s"),
        "queue_priority": top.get("queue_priority"),
        "physics_profile": profile,
        "physics_profile_overrides": overrides,
        "parallel_physics_threads_requested": top.get("parallel_physics_threads_requested"),
        "parallel_physics_threads_actual": top.get("parallel_physics_threads_actual"),
        "render_phase_s": (
            top["render_phase_s"]
            if top.get("render_phase_s") is not None
            else (top.get("resolved_config") or {})
            .get("environment", {})
            .get("rendering", {})
            .get("submission_phase_s")
        ),
        "render_queue": top.get("render_queue"),
        "inference_s": report.get("inference_s"),
        "model_inference_s": report.get("model_inference_s"),
        "reply_to_action_s": report.get("reply_to_action_s"),
        **action_counts,
        "video_dropped": video_dropped,
        "videos": videos,
        "checkpoint": metrics.get("checkpoint") or rec.get("checkpoint"),
        **({"policy_mode": metrics["policy_mode"]} if "policy_mode" in metrics else {}),
        **({"no_am": metrics["no_am"]} if "no_am" in metrics else {}),
        "trial_release": rec.get("release"),
        "trial_layout_revision": rec.get("layout_revision"),
        "asset_revision": rec.get("asset_revision"),
    }
