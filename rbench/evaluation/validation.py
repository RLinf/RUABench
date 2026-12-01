"""Validate externally supplied episode values before including them in a summary."""

from collections.abc import Mapping
from math import isclose, isfinite


def _number(value, name, minimum=0, maximum=None):
    if value is None:
        return
    if type(value) not in (int, float) or (type(value) is float and not isfinite(value)):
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


def validate_episode(record):
    status = record["status"]
    verdict = {"success": True, "failure": False, "unresolved": None, "infra_invalid": None}
    if status not in verdict:
        raise ValueError(f"Invalid episode status {status!r}")
    if record["native_verdict"] is not verdict[status]:
        if status == "success":
            raise ValueError("Success requires a positive native verdict")
        raise ValueError(f"Inconsistent native verdict for {status}: {record['native_verdict']!r}")
    source = record.get("verdict_source")
    native_status = record.get("native_task_status")
    if source == "RBench.TaskResult.status" and (
        status not in {"success", "failure"} or native_status != status
    ):
        raise ValueError(f"Native task status {native_status!r} contradicts {status!r}")
    if source in {"RBench.method_failure", "RBench.runtime_outcome"} and native_status == "success":
        raise ValueError("A native task success contradicts a method or runtime failure")
    if source == "RBench.method_failure" and status != "failure":
        raise ValueError("A method failure must have a failure verdict")
    if source == "RBench.runtime_outcome" and status != "failure":
        raise ValueError("A runtime stop cannot certify a native success")
    if type(record["seed"]) is not int:
        raise ValueError("Expected an integer record seed")
    run_id = record["run_id"]
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("Expected a nonempty run_id")
    if type(record.get("manual_intervention", False)) is not bool:
        raise ValueError("manual_intervention must be a boolean")

    score = record.get("task_score")
    if score is not None:
        if not isinstance(score, Mapping):
            raise ValueError("task_score must be an object")
        total = score.get("total")
        _number(total, "task_score.total", maximum=100)
        if record.get("environment") == "rbench" and total is not None:
            if (status == "success" and total != 100) or (status == "failure" and total == 100):
                raise ValueError(f"Invalid RBench score {total} for {status}")
        for group in (
            "points",
            "points_before_expert_failure",
            "weights",
            "checks",
            "current_checks",
        ):
            if not isinstance(score.get(group, {}), Mapping):
                raise ValueError(f"task_score.{group} must be an object")
        for group in ("points", "points_before_expert_failure", "weights"):
            for name, value in score.get(group, {}).items():
                _number(value, f"task_score.{group}.{name}", maximum=100)
        for group in ("points", "points_before_expert_failure"):
            for name, points in score.get(group, {}).items():
                weight = score.get("weights", {}).get(name)
                if weight is not None and points is not None and points > weight:
                    raise ValueError(f"Subtask {name!r} points {points} exceed weight {weight}")
        if "points_before_expert_failure" in score:
            awarded = score.get("points", {})
            if (
                awarded.keys() != score["points_before_expert_failure"].keys()
                or any(value != 0 for value in awarded.values())
                or total != 0
            ):
                raise ValueError("Forfeited expert points require matching zero-credit components")
        # Failure can cap an earned subtotal of 100 at 99.
        _number(
            score.get("completion_adjustment"), "completion_adjustment", minimum=-100, maximum=100
        )
        for group in ("checks", "current_checks"):
            for name, value in score.get(group, {}).items():
                if value is not None and type(value) is not bool:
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
