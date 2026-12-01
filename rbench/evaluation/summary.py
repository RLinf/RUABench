# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Summarize versioned episode metrics against a predeclared test manifest."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import mean, median, quantiles
from typing import Any

from rbench.evaluation.native import write_json_atomic
from rbench.evaluation.realtime_retry import verify_batch
from rbench.evaluation.usage import imported_usage, resolve_method_kind, unmetered_token_status
from rbench.evaluation.validation import validate_episode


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
        result["median"] = median(values)
        result["p90"] = (
            quantiles(values, n=10, method="inclusive")[8] if len(values) > 1 else values[0]
        )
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
                    row[side] = (row[side] or 0) + count
    return {
        "episode_counts": {
            s: coverage[s] for s in ("complete", "partial", "unknown", "not_applicable")
        },
        "observed_totals": list(breakdown.values()),
    }


def _scores(records):
    scores = [r.get("task_score") or {} for r in records]

    def distribution(values):
        measured = [v for v in values if v is not None]
        return {
            "mean": mean(measured) if measured else None,
            "measured": len(measured),
            "missing": len(values) - len(measured),
        }

    weight_keys = {k for s in scores for k in s.get("weights", {})}
    points = sorted(weight_keys | {k for s in scores for k in s.get("points", {})})
    checks = sorted(weight_keys | {k for s in scores for k in s.get("checks", {})})
    current_checks = sorted({k for s in scores for k in s.get("current_checks", {})})
    weights = {
        k: sorted({s["weights"][k] for s in scores if s.get("weights", {}).get(k) is not None})
        for k in sorted(weight_keys)
    }
    breakdown_count = sum(bool(s.get("points") or s.get("checks")) for s in scores)
    before_failure = [
        s["points_before_expert_failure"] for s in scores if "points_before_expert_failure" in s
    ]
    forfeited_keys = sorted({key for snapshot in before_failure for key in snapshot})
    result = {
        "breakdown_measured": breakdown_count,
        "breakdown_missing": len(scores) - breakdown_count,
        "total": distribution([s.get("total") for s in scores]),
        "weights": weights,
        "points": {k: distribution([s.get("points", {}).get(k) for s in scores]) for k in points},
        "completion_adjustment": distribution([s.get("completion_adjustment") for s in scores]),
        "current_checks": {
            k: distribution([s.get("current_checks", {}).get(k) for s in scores])
            for k in current_checks
        },
        "checks": {k: distribution([s.get("checks", {}).get(k) for s in scores]) for k in checks},
    }
    if forfeited_keys:
        result["points_before_expert_failure"] = {
            k: distribution([snapshot.get(k) for snapshot in before_failure])
            for k in forfeited_keys
        }
    return result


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
                f"Infrastructure review requires an unresolved environment initialization failure for {run_id!r}"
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

    def durations(group: list[dict], field: str) -> dict:
        return _distribution(
            [r["timing"][field] for r in group if r["timing"][field] is not None],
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
        "task_scores": _scores(accepted),
        "tail_s": durations(accepted, "tail_s"),
        "run_s": durations(accepted, "run_s"),
        "success_s": durations(successes, "success_s"),
        "token_usage": _token_breakdown(accepted)
        if method_kind == "agent"
        else unmetered_token_status(method_kind),
    }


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
        if type(spec.get("seed")) is not int:
            raise ValueError("Expected an integer manifest seed")
        key = (spec["method"], spec["trial_id"])
        mode = _mode(spec)
        environment = spec.get("environment")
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
            type(record["schema_version"]) is not int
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
        environment = record.get("environment")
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
        attempts.append(record)
    # Older single-benchmark manifests may omit the environment. A missing
    # episode in a multi-benchmark batch needs an explicit assignment.
    items = [item for registrations in planned.values() for item in registrations.values()]
    known_environments = set()
    for spec, attempts in items:
        environments = {
            e
            for e in (
                spec.get("environment"),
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
    methods = defaultdict(list)
    tasks = defaultdict(list)
    for (method, environment, mode, kind, task, scene), trials_in_cell in cells.items():
        group = (method, environment, mode, kind)
        identity = dict(method=method, environment=environment, mode=mode, method_kind=kind)
        row = {**identity, "task": task, "scene": scene, **_cell(trials_in_cell, kind)}
        rows.append(row)
        methods[group].append(row)
        tasks[(*group, task)].extend(trials_in_cell)
    by_method = []
    for (method, environment, mode, kind), group in methods.items():
        complete = all(row["unresolved"] == 0 for row in group)
        per_task = defaultdict(list)
        if complete:
            for row in group:
                per_task[row["task"]].append(row["native_sr"])
        by_method.append(
            {
                "method": method,
                "environment": environment,
                "mode": mode,
                "method_kind": kind,
                "complete": complete,
                "native_sr_macro": mean(mean(rates) for rates in per_task.values())
                if complete
                else None,
            }
        )
    return {
        "schema_version": 1,
        "cells": rows,
        "tasks": [
            {
                "method": method,
                "environment": env,
                "mode": mode,
                "method_kind": kind,
                "task": task,
                **_cell(trials_in_task, kind),
            }
            for (method, env, mode, kind, task), trials_in_task in tasks.items()
        ],
        "methods": by_method,
        "infrastructure_reviews": reviews,
    }


def _summarize_directory(trials, root):
    root = root.resolve()
    files = set(root.rglob("episode_metrics.json"))
    ledgers = sorted(root.rglob("realtime_attempts.json"))
    if not ledgers:
        return summarize(trials, (json.loads(path.read_text()) for path in sorted(files)))
    records = []
    registered_widths = {}
    missing_starts = set()
    audit = []
    batch_conditions = set()
    run_ids = set()

    def condition(record):
        return (
            record.get("environment"),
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
                            key = ("rbench", method, "realtime", task, scene, attempt["seed"])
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
                record = json.loads(path.read_text())
                validate_episode(record)
                execution = record.get("execution") or {}
                score = (record.get("task_score") or {}).get("total")
                if missing and not (
                    _unresolved_environment_start(record)
                    and score is None
                    and record.get("environment") == "rbench"
                    and record["trial_id"] == f"{record['task']}/{record['scene']}/{record['seed']}"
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
                    or type(record["seed"]) is not int
                    or (
                        (not missing or "num_envs" in execution)
                        and (
                            type(execution.get("num_envs")) is not int
                            or execution["num_envs"] != attempt["num_envs"]
                        )
                    )
                    or record["run_id"] in run_ids
                    or path not in files
                ):
                    raise ValueError(f"Inconsistent native batch identity or execution: {path}")
                run_ids.add(record["run_id"])
                processed.add(path)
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
        if processed != set(ledger.parent.rglob("episode_metrics.json")):
            raise ValueError(f"Unexpected episode metrics under realtime settlement: {ledger}")
        files.difference_update(processed)
    for path in sorted(files):
        record = json.loads(path.read_text())
        if condition(record) in batch_conditions or record["run_id"] in run_ids:
            raise ValueError(f"Extra episode outside its realtime settlement: {path}")
        records.append(record)
    result = _summarize(trials, records, registered_widths, missing_starts)
    if audit:
        result["realtime_batch_attempts"] = audit
    return result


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
        manifest = json.loads(args.manifest.read_text())
        result = _summarize_directory(manifest["trials"], args.runs)
        write_json_atomic(args.output, result)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
