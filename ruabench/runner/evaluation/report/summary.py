"""Summarize versioned episode metrics against a predeclared test manifest.

Episode success rates and pass/fail checks use 95% Wilson score intervals.
Score means and the macro success rate (Macro SR) use 95% Student's t
intervals with n - 1 degrees of freedom. The standard error is the sample
standard deviation divided by the square root of n. We omit t intervals
when n is less than two or the standard error is zero.

For Macro SR, n is the number of tasks. Its uncertainty measures variation
between tasks and does not estimate rollout noise on a fixed suite.
"""

from __future__ import annotations

import argparse
import math
import os
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from statistics import mean, median, quantiles, stdev
from sys import float_info
from typing import Any

import numpy as np
import scipy.stats

from ruabench.runner.evaluation.metrics.episode_metrics import write_json_atomic
from ruabench.runner.evaluation.metrics.usage import (
    imported_usage,
    resolve_method_kind,
    unmetered_token_status,
)

from .trial import member, read_json, trial_id
from .validation import (
    canonical_environment,
    trial_audit_row,
    validate_completed_trial,
    validate_episode,
    verify_batch,
)

_Z95 = 1.959963984540054


def _scalar(value):
    """Convert validated NumPy scalars for statistics and strict JSON output."""
    if isinstance(value, np.floating):
        return float(value)
    return value.item() if isinstance(value, np.generic) else value


def _wilson_ci95(successes: int, valid: int) -> tuple[float | None, float | None]:
    if not valid:
        return None, None
    z2 = _Z95**2
    center = successes + z2 / 2
    margin = _Z95 * math.sqrt(successes * (valid - successes) / valid + z2 / 4)
    # Keep the exact endpoints even when the final addition rounds down.
    low = (center - margin) / (valid + z2) if successes else 0.0
    high = (center + margin) / (valid + z2) if successes < valid else 1.0
    return max(0.0, low), min(1.0, high)


def _pooled_stats(successes: int, valid: int) -> dict:
    low, high = _wilson_ci95(successes, valid)
    return {
        "valid": valid,
        "successes": successes,
        "native_sr_pooled": successes / valid if valid else None,
        "native_sr_pooled_ci95_low": low,
        "native_sr_pooled_ci95_high": high,
    }


def _sample_spread(values):
    if len(values) < 2:
        return None, None
    std = stdev(values)
    return std, std / math.sqrt(len(values))


def _mean_uncertainty(values, average):
    """Return sample standard deviation, standard error and 95% t bounds."""
    std, se = _sample_spread(values)
    if se is None or se == 0:
        return std, se, None, None
    margin = float(scipy.stats.t.ppf(0.975, len(values) - 1)) * se
    return std, se, average - margin, average + margin


def _mode(data):
    mode = data.get("mode")
    budget = data.get("budget", {})
    if not isinstance(budget, Mapping):
        raise ValueError("budget must be an object")
    budget_mode = budget.get("mode")
    if mode is not None and budget_mode is not None and mode != budget_mode:
        raise ValueError(f"mode conflicts with budget.mode for {data['trial_id']}")
    mode = budget_mode if mode is None else mode
    if mode is not None and mode not in ("offline", "realtime"):
        raise ValueError(f"Unsupported mode {mode!r}")
    return mode


def _distribution(values: list[float], expected: int) -> dict[str, Any]:
    """Report the linear-interpolated 90th percentile of measured durations."""
    result: dict[str, Any] = {
        "measured": len(values),
        "missing": expected - len(values),
        "median": None,
        "p90": None,
    }
    if values:
        # Inclusive deciles form weighted sums up to ten times the largest duration.
        scale = max(values)
        if scale > float_info.max / 10:
            values = [value / scale for value in values]
        else:
            scale = 1
        result["median"] = median(values) * scale
        p90 = quantiles(values, n=10, method="inclusive")[8] if len(values) > 1 else values[0]
        result["p90"] = p90 * scale
    return result


def _token_breakdown(records: list[dict]) -> dict:
    coverage: Counter[str] = Counter()
    breakdown: dict[tuple, dict] = {}
    for record in records:
        ledger = record["token_ledger"]
        if not isinstance(ledger, Mapping) or not isinstance(ledger.get("entries"), list):
            raise ValueError(f"Expected an agent token ledger for {record['run_id']}")
        entries, episode_coverage = imported_usage(ledger)
        coverage[episode_coverage] += 1
        for entry in entries:
            # Partial episodes retain observed subtotals in their own rows.
            fields = ("provider", "model", "tokenizer", "modality", "stage", "module")
            identity = {f: entry.get(f) for f in fields}
            if any(value is not None and not isinstance(value, str) for value in identity.values()):
                raise ValueError("Token ledger labels must be strings")
            identity["episode_coverage"] = episode_coverage
            key = tuple(identity.values())
            row = breakdown.setdefault(
                key, {**identity, "input_tokens": None, "output_tokens": None}
            )
            for side in ("input_tokens", "output_tokens"):
                count = entry.get(side)
                if count is not None:
                    row[side] = (row[side] or 0) + int(count)
    return {
        "episode_counts": {
            s: coverage[s] for s in ("complete", "partial", "unknown", "not_applicable")
        },
        "observed_totals": list(breakdown.values()),
    }


def _scores(records):
    scores = [r.get("task_score") or {} for r in records]

    def distribution(values, *, is_check=False):
        measured = [_scalar(v) for v in values if v is not None]
        average = mean(measured) if measured else None
        if is_check:
            std, se = _sample_spread(measured)
            low, high = _wilson_ci95(sum(bool(v) for v in measured), len(measured))
        else:
            std, se, low, high = _mean_uncertainty(measured, average)
        return {
            "mean": average,
            "std": std,
            "se": se,
            "ci95_low": low,
            "ci95_high": high,
            "measured": len(measured),
            "missing": len(values) - len(measured),
        }

    weight_keys = {k for s in scores for k in s.get("weights", {})}
    points = sorted(weight_keys | {k for s in scores for k in s.get("points", {})})
    checks = sorted(weight_keys | {k for s in scores for k in s.get("checks", {})})
    current_checks = sorted({k for s in scores for k in s.get("current_checks", {})})
    weights = {
        k: sorted({_scalar(v) for s in scores if (v := s.get("weights", {}).get(k)) is not None})
        for k in sorted(weight_keys)
    }
    breakdown_count = sum(bool(s.get("points") or s.get("checks")) for s in scores)
    return {
        "breakdown_measured": breakdown_count,
        "breakdown_missing": len(scores) - breakdown_count,
        "total": distribution([s.get("total") for s in scores]),
        "weights": weights,
        "points": {k: distribution([s.get("points", {}).get(k) for s in scores]) for k in points},
        "completion_adjustment": distribution([s.get("completion_adjustment") for s in scores]),
        "current_checks": {
            k: distribution([s.get("current_checks", {}).get(k) for s in scores], is_check=True)
            for k in current_checks
        },
        "checks": {
            k: distribution([s.get("checks", {}).get(k) for s in scores], is_check=True)
            for k in checks
        },
    }


def _unresolved_environment_start(record: Mapping[str, Any]) -> bool:
    """Whether this unscored attempt ended during environment initialization."""
    return (
        record["status"] == "unresolved"
        and record.get("stop_reason") == "environment_initialization_failed"
        and not record.get("manual_intervention", False)
        and record["timing"]["observed_s"] is None
        and record["native_verdict"] is None
    )


def _infrastructure_reviews(spec: dict, attempts: list[dict]) -> list[dict]:
    """Validate external rulings against this condition's immutable attempts."""
    reviews = spec.get("infrastructure_reviews", {})
    if not isinstance(reviews, Mapping):
        raise ValueError("infrastructure_reviews must map run IDs to reasons")
    by_id = {record["run_id"]: record for record in attempts}
    audit = []
    for run_id, reason in reviews.items():
        if not isinstance(run_id, str) or run_id not in by_id:
            raise ValueError(
                f"Unknown infrastructure review run_id {run_id!r} for {spec['trial_id']}"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"An infrastructure review requires a nonempty reason for {run_id!r}")
        if not _unresolved_environment_start(by_id[run_id]):
            raise ValueError(
                "Infrastructure review requires an unresolved environment initialization "
                f"failure for {run_id!r}"
            )
        original = by_id[run_id]
        for replacement in attempts:
            if replacement["status"] not in {"success", "failure"} or replacement.get(
                "manual_intervention"
            ):
                continue
            for field in ("environment", "budget", "checkpoint", "instruction_version"):
                if original.get(field) is not None and original[field] != replacement.get(field):
                    raise ValueError(f"Mismatched {field} for replacement of {run_id}")
        audit.append(
            {
                "trial_id": spec["trial_id"],
                "method": spec["method"],
                "run_id": run_id,
                "original_status": "unresolved",
                "effective_status": "infra_invalid",
                "reason": reason.strip(),
            }
        )
    return audit


def _cell(planned: list[tuple[dict, list[dict]]], method_kind: str) -> dict:
    accepted = []
    infra = 0
    assisted = 0
    for spec, attempts in planned:
        scores = []
        for record in attempts:
            if record.get("manual_intervention", False):
                assisted += 1
            elif record["status"] == "infra_invalid" or record["run_id"] in spec.get(
                "infrastructure_reviews", {}
            ):
                infra += 1
            else:
                scores.append(record)
        if len(scores) > 1:
            raise ValueError(
                f"Multiple non-infrastructure attempts for {spec['trial_id']} / {spec['method']}"
            )
        if scores and scores[0]["status"] != "unresolved":
            accepted.append(scores[0])
    successes = [r for r in accepted if r["status"] == "success"]
    low, high = _wilson_ci95(len(successes), len(accepted))

    def durations(group: list[dict], field: str) -> dict:
        return _distribution(
            [_scalar(r["timing"][field]) for r in group if r["timing"][field] is not None],
            len(group),
        )

    return {
        "planned": len(planned),
        "valid": len(accepted),
        "successes": len(successes),
        "failures": len(accepted) - len(successes),
        "infra_invalid_attempts": infra,
        "assisted_attempts": assisted,
        "unresolved": len(planned) - len(accepted),
        "native_sr": len(successes) / len(accepted) if accepted else None,
        "native_sr_ci95_low": low,
        "native_sr_ci95_high": high,
        "task_scores": _scores(accepted),
        "tail_s": durations(accepted, "tail_s"),
        "run_s": durations(accepted, "run_s"),
        "success_s": durations(successes, "success_s"),
        "token_usage": _token_breakdown(accepted)
        if method_kind == "agent"
        else unmetered_token_status(method_kind),
    }


def _method_stats(tasks, scene_rates):
    complete = all(task["unresolved"] == 0 for task in tasks)
    counts = [task["valid"] for task in tasks]
    successes = sum(task["successes"] for task in tasks)

    # Preserve the macro average: equal weight per scene, then equal weight per task.
    rates = [mean(scenes) for scenes in scene_rates.values()] if complete else []
    macro = mean(rates) if rates else None
    _, se, macro_low, macro_high = _mean_uncertainty(rates, macro)
    return {
        "complete": complete,
        "planned": sum(task["planned"] for task in tasks),
        **_pooled_stats(successes, sum(counts)),
        "min_valid_per_task": min(counts),
        "max_valid_per_task": max(counts),
        "native_sr_macro": macro,
        "native_sr_macro_se": se,
        "native_sr_macro_ci95_low": max(0.0, macro_low) if macro_low is not None else None,
        "native_sr_macro_ci95_high": min(1.0, macro_high) if macro_high is not None else None,
    }


def _high_variance_tasks(tasks):
    """Rank measured tasks by score spread and include Bernoulli variance p(1-p)."""
    ranked = []
    for task in tasks:
        score = task["task_scores"]["total"]
        if score["measured"] < 2:
            continue
        rate = task["native_sr"]
        ranked.append(
            {
                "task": task["task"],
                "method": task["method"],
                "environment": task["environment"],
                "mode": task["mode"],
                "valid": task["valid"],
                "measured": score["measured"],
                "score_std": score["std"],
                "native_sr": rate,
                "sr_variance": rate * (1 - rate),
            }
        )
    return sorted(ranked, key=lambda row: (-row["score_std"], row["task"]))


def summarize(trials: Iterable[Mapping[str, Any]], records: Iterable[dict]) -> dict:
    """Match each method and planned condition to its unique scored attempt.

    A replacement may accompany infrastructure-invalid attempts. Reject duplicates,
    unplanned runs and conflicting trial metadata instead of choosing a result.
    """
    return _summarize(trials, records, {}, set())


def _summarize(trials, records, registered_widths, missing_starts):
    planned = defaultdict(dict)
    for trial in trials:
        spec = dict(trial)
        for field in ("method", "trial_id", "task", "scene"):
            if not isinstance(spec.get(field), str) or not spec[field].strip():
                raise ValueError(f"Expected a nonempty manifest field {field!r}")
        if isinstance((guard_value := spec.get("seed")), (bool, np.bool_)) or not isinstance(
            guard_value, (int, np.integer)
        ):
            raise ValueError("Expected an integer manifest seed")
        key = (spec["method"], spec["trial_id"])
        mode = _mode(spec)
        environment = canonical_environment(spec)
        if environment is not None and (
            not isinstance(environment, str) or not environment.strip()
        ):
            raise ValueError("Expected a nonempty manifest environment")
        registrations = planned[key]
        if (environment, mode) in registrations:
            raise ValueError(f"Duplicate manifest entry {key} in {environment!r}, mode {mode!r}")
        # Omitted fields in a legacy registration may match any value. Reject
        # overlapping registrations even if no record has arrived yet.
        for other_environment, other_mode in registrations:
            if (environment == other_environment or None in (environment, other_environment)) and (
                mode == other_mode or None in (mode, other_mode)
            ):
                raise ValueError(
                    f"Ambiguous manifest entry for {key}: specify environment and mode"
                )
        registrations[environment, mode] = (spec, [])
    if not planned:
        raise ValueError("Empty trial manifest")
    seen = set()
    for record in records:
        key = (record["method"], record["trial_id"])
        if (
            isinstance(record["schema_version"], (bool, np.bool_))
            or not isinstance(record["schema_version"], (int, np.integer))
            or record["schema_version"] != 1
            or key not in planned
        ):
            raise ValueError(f"Unsupported or unplanned episode {key}")
        validate_episode(record)
        rid = record["run_id"]
        if rid in seen:
            raise ValueError(f"Duplicate run_id {rid}")
        seen.add(rid)
        registrations = planned[key]
        environment = canonical_environment(record)
        mode = _mode(record)
        for selector in ((environment, mode), (environment, None), (None, mode), (None, None)):
            if selector in registrations:
                spec, attempts = registrations[selector]
                break
        else:
            raise ValueError(f"Unplanned mode {mode!r} or environment {environment!r} for {key}")
        if "execution" in spec:
            actual = record.get("execution") or {}
            if not isinstance(actual, Mapping) or not isinstance(spec["execution"], Mapping):
                raise ValueError("execution must be an object")
            for name, expected in spec["execution"].items():
                if name == "num_envs" and rid in registered_widths:
                    observed = registered_widths[rid]
                elif name not in actual and rid in missing_starts:
                    continue  # An uncertified start has no observed execution setting here.
                elif name in actual:
                    observed = actual[name]
                else:
                    raise ValueError(f"Mismatched execution.{name} for {key}")
                if expected != observed:
                    raise ValueError(f"Mismatched execution.{name} for {key}")
        if (
            "method_kind" in spec
            and "method_kind" in record
            and spec["method_kind"] != record["method_kind"]
        ):
            raise ValueError(f"Mismatched method_kind for {key}")
        for field in (
            "task",
            "scene",
            "seed",
            "budget",
            "checkpoint",
            "instruction_version",
        ):
            # A pre-reset attempt can lack the instruction and worker checkpoint
            # that ready episodes verify. Its registered task, seed, and budgets
            # are checked even when a reviewer later rules it invalid.
            if (
                field in spec
                and field in {"instruction_version", "checkpoint"}
                and record.get(field) is None
                and _unresolved_environment_start(record)
            ):
                continue
            if field in spec and spec[field] != record[field]:
                raise ValueError(f"Mismatched {field} for {key}")
        if environment != record.get("environment"):
            record = dict(record, environment=environment)
        attempts.append(record)
    # Older single-benchmark manifests may omit the environment. A missing
    # episode in a multi-benchmark batch needs an explicit assignment.
    items = [item for registrations in planned.values() for item in registrations.values()]
    known_environments = set()
    for spec, attempts in items:
        environments = {
            e
            for e in (
                canonical_environment(spec),
                *(r.get("environment") for r in attempts),
            )
            if e is not None
        }
        if len(environments) > 1:
            raise ValueError(f"Conflicting environments for {spec['trial_id']}")
        if environments:
            spec["environment"] = environments.pop()
            known_environments.add(spec["environment"])
    # A single old registration without a mode can adopt the mode of its
    # matched records. A missing legacy trial may inherit a unique mode only.
    known_modes = defaultdict(set)
    known_kinds = defaultdict(set)
    for spec, attempts in items:
        if spec.get("environment") is None:
            if len(known_environments) > 1:
                raise ValueError(f"Specify environment in manifest for {spec['trial_id']}")
            spec["environment"] = next(iter(known_environments), None)
        group = (spec["method"], spec["environment"])
        modes = {_mode(data) for data in (spec, *attempts)} - {None}
        if len(modes) > 1:
            raise ValueError(f"Multiple modes for {spec['trial_id']}; register each mode")
        spec["mode"] = next(iter(modes), None)
        known_modes[group].update(modes)
        kinds = {data["method_kind"] for data in (spec, *attempts) if "method_kind" in data}
        if len(kinds) > 1:
            raise ValueError(f"Conflicting method_kind for {spec['trial_id']}")
        known_kinds[group].update(kinds)

    cells = defaultdict(list)
    conditions = {}
    reviews = []
    for spec, attempts in items:
        method, environment, mode = spec["method"], spec["environment"], spec["mode"]
        group = (method, environment)
        if mode is None:
            if len(known_modes[group]) > 1:
                raise ValueError(f"Specify mode in manifest for {spec['trial_id']}")
            mode = next(iter(known_modes[group]), None)
        condition = (environment, method, mode, spec["task"], spec["scene"], spec["seed"])
        if condition in conditions:
            raise ValueError(
                f"Duplicate trial condition {condition}: {conditions[condition]!r} and "
                f"{spec['trial_id']!r}. Register reruns under the same trial_id."
            )
        conditions[condition] = spec["trial_id"]
        kinds = known_kinds[group]
        if len(kinds) > 1:
            raise ValueError(f"Conflicting method_kind for {method} in {environment}")
        kind = resolve_method_kind(next(iter(kinds), None), method=method)
        reviews.extend(
            {**review, "environment": environment, "mode": mode}
            for review in _infrastructure_reviews(spec, attempts)
        )
        cells[(method, environment, mode, kind, spec["task"], spec["scene"])].append(
            (spec, attempts)
        )
    rows = []
    scene_rates = defaultdict(lambda: defaultdict(list))
    tasks = defaultdict(list)
    for (method, environment, mode, kind, task, scene), trials_in_cell in cells.items():
        group = (method, environment, mode, kind)
        identity = dict(method=method, environment=environment, mode=mode, method_kind=kind)
        row = {**identity, "task": task, "scene": scene, **_cell(trials_in_cell, kind)}
        rows.append(row)
        scene_rates[group][task].append(row["native_sr"])
        tasks[(*group, task)].extend(trials_in_cell)
    task_rows = []
    methods = defaultdict(list)
    for (method, environment, mode, kind, task), trials_in_task in tasks.items():
        identity = dict(method=method, environment=environment, mode=mode, method_kind=kind)
        row = {**identity, "task": task, **_cell(trials_in_task, kind)}
        task_rows.append(row)
        methods[method, environment, mode, kind].append(row)
    by_method = []
    for group, method_tasks in methods.items():
        method, environment, mode, kind = group
        by_method.append(
            {
                "method": method,
                "environment": environment,
                "mode": mode,
                "method_kind": kind,
                **_method_stats(method_tasks, scene_rates[group]),
                "high_variance_tasks": _high_variance_tasks(method_tasks),
            }
        )
    return {
        "schema_version": 1,
        "cells": rows,
        "tasks": task_rows,
        "methods": by_method,
        "high_variance_tasks": _high_variance_tasks(task_rows),
        "infrastructure_reviews": reviews,
    }


def _result_files(root):
    """Follow directory aliases once, keeping ledger paths relative to the user's view."""
    seen = set()
    metrics = set()
    ledgers = []
    for folder, dirs, names in os.walk(root, followlinks=True):
        directory = Path(folder)
        stat = directory.stat()
        identity = stat.st_dev, stat.st_ino
        if identity in seen:
            dirs.clear()
            continue
        seen.add(identity)
        dirs.sort()
        if "episode_metrics.json" in names:
            metrics.add((directory / "episode_metrics.json").resolve())
        if "realtime_attempts.json" in names:
            ledgers.append(directory / "realtime_attempts.json")
    return metrics, sorted(ledgers)


def _summarize_directory(trials, root):
    root = root.resolve()
    files, ledgers = _result_files(root)
    if not ledgers:
        return summarize(trials, (read_json(path) for path in sorted(files)))
    records = []
    registered_widths = {}
    missing_starts = set()
    audit = []
    batch_conditions = set()
    run_ids = set()

    def condition(record):
        return (
            canonical_environment(record),
            record["method"],
            _mode(record),
            record["task"],
            record["scene"],
            record["seed"],
        )

    for ledger in ledgers:
        processed = set()
        episodes = verify_batch(ledger)
        # All slots in a policy batch share method, task and scene. A launch that
        # exits before producing any result may have none of those identifiers.
        conditions = {
            (a["condition"]["method"], a["task"], a["condition"]["scene"])
            for episode in episodes
            for a in episode["attempts"][:1]
            if "condition" in a
        }
        for episode in episodes:
            original = episode["attempts"][0]
            for attempt in episode["attempts"]:
                native = Path(attempt["result_path"])
                missing = attempt.get("result_error") == "result_missing"
                audit_row = {
                    "seed": attempt["seed"],
                    "attempt": attempt["number"],
                    "planned_num_envs": original["num_envs"],
                    "num_envs": attempt["num_envs"],
                    "reason": attempt.get("result_error") or attempt["infrastructure_reason"],
                }
                if missing:
                    audit_row["expected_result"] = str(native.relative_to(root))
                    startup = list(native.parent.glob("episodes/*/episode_metrics.json"))
                    if len(startup) > 1:
                        raise ValueError(f"Ambiguous startup metrics for missing result: {native}")
                    if not startup:
                        if attempt["number"] == 1 and len(conditions) == 1:
                            method, task, scene = next(iter(conditions))
                            key = ("ruabench", method, "realtime", task, scene, attempt["seed"])
                            if key in batch_conditions:
                                raise ValueError(f"Duplicate realtime batch condition: {key}")
                            batch_conditions.add(key)
                        audit.append(
                            {
                                **audit_row,
                                "path": str(ledger.relative_to(root)),
                                "run_id": None,
                                "trial_id": None,
                                "selected": False,
                                "native_status": None,
                                "native_score": None,
                            }
                        )
                        continue
                    path = startup[0]
                else:
                    path = (
                        native.parent / "episodes" / attempt["episode_id"] / "episode_metrics.json"
                    )
                # A child alias can be visited before the ledger's own directory.
                canonical = path.resolve()
                record = read_json(path)
                validate_episode(record)
                execution = record.get("execution") or {}
                score = (record.get("task_score") or {}).get("total")
                if missing and not (
                    _unresolved_environment_start(record)
                    and score is None
                    and canonical_environment(record) == "ruabench"
                    and all(
                        key in record for key in ("method", "trial_id", "task", "scene", "seed")
                    )
                    and record["trial_id"] == trial_id(record)
                    and record["run_id"] == path.parent.name
                    and record["seed"] == attempt["seed"]
                    and (
                        not conditions
                        or (record["method"], record["task"], record["scene"]) in conditions
                    )
                ):
                    raise ValueError(f"Uncertified episode metrics without a native result: {path}")
                if (
                    _mode(record) != "realtime"
                    or isinstance(record["seed"], (bool, np.bool_))
                    or not isinstance(record["seed"], (int, np.integer))
                    or (
                        (not missing or "num_envs" in execution)
                        and (
                            isinstance((guard_value := execution.get("num_envs")), (bool, np.bool_))
                            or not isinstance(guard_value, (int, np.integer))
                            or execution["num_envs"] != attempt["num_envs"]
                        )
                    )
                    or record["run_id"] in run_ids
                    or canonical not in files
                ):
                    raise ValueError(f"Inconsistent native batch identity or execution: {path}")
                run_ids.add(record["run_id"])
                processed.add(canonical)
                if attempt["number"] == 1:
                    key = condition(record)
                    if key in batch_conditions:
                        raise ValueError(f"Duplicate realtime batch condition: {key}")
                    batch_conditions.add(key)
                selected = attempt["number"] == episode["selected_attempt"]
                if attempt.get("result_error") != "retry_condition_mismatch":
                    if selected != (record["status"] in {"success", "failure"}):
                        raise ValueError(f"Unscored metrics disagree with native verdict: {path}")
                    if attempt["infrastructure_reason"] and record["status"] != "infra_invalid":
                        raise ValueError(f"Inconsistent native infrastructure finding: {path}")
                    records.append(record)
                    if missing:
                        missing_starts.add(record["run_id"])
                    if missing or (
                        attempt["number"] == 2 and attempt["num_envs"] < original["num_envs"]
                    ):
                        registered_widths[record["run_id"]] = original["num_envs"]
                audit.append(
                    {
                        **audit_row,
                        "path": str(path.relative_to(root)),
                        "run_id": record["run_id"],
                        "trial_id": record["trial_id"],
                        "selected": selected,
                        "native_status": record["status"],
                        "native_score": score,
                    }
                )
        batch_files, _ = _result_files(ledger.parent)
        if processed != batch_files:
            raise ValueError(f"Unexpected episode metrics under realtime settlement: {ledger}")
        files.difference_update(processed)
    for path in sorted(files):
        record = read_json(path)
        if condition(record) in batch_conditions or record["run_id"] in run_ids:
            raise ValueError(f"Extra episode outside its realtime settlement: {path}")
        records.append(record)
    result = _summarize(trials, records, registered_widths, missing_starts)
    if audit:
        result["realtime_batch_attempts"] = audit
    return result


def summarize_results(
    rows: list[dict[str, Any]],
    *,
    tier_root: Path,
    policy: str,
    tier: dict[str, Any],
    method: str,
    checkpoint: str,
    layout_revision: str | None,
    asset_revision: str,
    manifest_sha256: str,
    release: str | None,
    factory: str | None,
    method_kind: str,
    matches_identity: Callable[[dict[str, Any], dict[str, Any]], bool],
    require_model_timing: bool = False,
    summary_filename: str = "summary.json",
    trial_directory: Callable[[dict[str, Any]], Path] | None = None,
    layout_condition: dict | None = None,
) -> Path:
    plan: list[dict[str, Any]] = []
    metrics_list: list[dict[str, Any]] = []
    trial_records: list[dict[str, Any]] = []
    missing_trials: list[str] = []
    incomplete_trials: list[str] = []

    for row in rows:
        tid = trial_id(row)
        plan.append(
            {
                "trial_id": tid,
                "task": row["task"],
                "scene": row["scene"],
                "seed": row["seed"],
                "mode": tier["mode"],
                "method": method,
                "method_kind": method_kind,
                "environment": "ruabench",
            }
        )
        trial = trial_directory(row) if trial_directory else member(tier_root, tid)
        done = trial / "completed.json"
        if done.is_file():
            recorded = read_json(done)
            if not matches_identity(row, recorded):
                raise ValueError(f"changed evaluation inputs for completed trial: {trial}")
            metrics = validate_completed_trial(
                trial,
                row,
                recorded,
                tier=tier,
                method=method,
                method_kind=method_kind,
                layout_condition=layout_condition,
                require_model_timing=require_model_timing,
            )
            metrics_list.append(metrics)
            trial_records.append(trial_audit_row(trial, row, metrics, recorded))
        elif (trial / "incomplete.json").is_file() or (trial / "started.json").is_file():
            incomplete_trials.append(tid)
        else:
            missing_trials.append(tid)

    report = summarize(plan, metrics_list)
    scores = [
        score
        for metrics in metrics_list
        if (score := (metrics.get("task_score") or {}).get("total")) is not None
    ]
    method_stats = report["methods"][0]
    average = sum(scores) / len(scores) if scores else None
    std, se, low, high = _mean_uncertainty(scores, average)
    report["performance"] = {
        "planned": len(rows),
        **_pooled_stats(sum(m["status"] == "success" for m in metrics_list), len(metrics_list)),
        **{k: v for k, v in method_stats.items() if k.startswith("native_sr_macro")},
        "min_valid_per_task": method_stats["min_valid_per_task"],
        "max_valid_per_task": method_stats["max_valid_per_task"],
        "scored": len(scores),
        "mean_score": average,
        "std_score": std,
        "score_se": se,
        "score_ci95_low": low,
        "score_ci95_high": high,
    }
    if layout_condition:
        report["layout_condition"] = layout_condition
    measured = {r["trial_id"]: r["at_score"] for r in trial_records if r["at_score"] is not None}

    def coverage(planned):
        values = [measured[r["trial_id"]] for r in planned if r["trial_id"] in measured]
        average = math.fsum(values) / len(values) if values else None
        std, se, low, high = _mean_uncertainty(values, average)
        return {
            "planned": len(planned),
            "scored": len(values),
            "mean_at_score": average,
            "std_at_score": std,
            "at_score_se": se,
            "at_score_ci95_low": low,
            "at_score_ci95_high": high,
        }

    report["anytime_progress"] = coverage(plan)
    for method_row in report["methods"]:
        method_row["anytime_progress"] = report["anytime_progress"]
    for cell in report["cells"]:
        cell["anytime_progress"] = coverage(
            [r for r in plan if (r["task"], r["scene"]) == (cell["task"], cell["scene"])]
        )
    for group in report["tasks"]:
        group["anytime_progress"] = coverage([r for r in plan if r["task"] == group["task"]])
    report["scope"] = {
        "policy": policy,
        "factory": factory,
        "difficulty": tier["difficulty"],
        "mode": tier["mode"],
        "time_scale": tier["time_scale"],
        "method": method,
        "method_kind": method_kind,
        "checkpoint": checkpoint,
        "release": release,
        "layout_revision": layout_revision,
        "asset_revision": asset_revision,
        "manifest_sha256": manifest_sha256,
        "admitted": len(rows),
        "completed": len(metrics_list),
        "physics_profile_counts": {
            name: sum(record["physics_profile"] == name for record in trial_records)
            for name in ("frozen", "realtime_v1")
        },
        "incomplete": len(incomplete_trials),
        "missing": len(missing_trials),
        "incomplete_trials": incomplete_trials,
        "missing_trials": missing_trials,
    }
    report["trial_records"] = trial_records
    tier_root.mkdir(parents=True, exist_ok=True)
    summary_path = tier_root / summary_filename
    write_json_atomic(summary_path, report)
    return summary_path


def main(argv=None) -> None:
    """Write a JSON summary of the episode files under the supplied run directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON object with a trials array")
    parser.add_argument("runs", type=Path, help="Root of the episode run directories")
    parser.add_argument("output", type=Path, help="Destination summary JSON")
    args = parser.parse_args(argv)
    try:
        if not args.runs.is_dir():
            raise ValueError(f"Missing runs directory: {args.runs}")
        manifest = read_json(args.manifest)
        result = _summarize_directory(manifest["trials"], args.runs)
        write_json_atomic(args.output, result)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
