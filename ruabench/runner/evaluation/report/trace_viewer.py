"""Render one run directory as a self-contained static HTML trace viewer.

The page has no external assets and needs no server. Everything read from a run
is untrusted: JSON is escaped before it is embedded, the page only writes text
nodes, and trace payload references cannot leave their trace bundle.

This module uses only the standard library and imports nothing from RUABench, so
it can also be executed directly by file path where simulator dependencies are
not installed.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

BUNDLE_SCHEMA = "ruabench.trace-viewer.v1"
DEFAULT_MAX_PAYLOAD_CHARS = 8000

_MAX_DEPTH = 100
_METRICS_NAME = "episode_metrics.json"
_TRACE_NAME = "trace.jsonl"
_SUMMARY_NAME = "summary.json"
_SUMMARY_FIELDS = ("scope", "performance", "anytime_progress", "layout_condition")
_PAYLOAD_FIELDS = (
    "request_payload",
    "response_payload",
    "partial_response_payload",
    "invocation_payload",
    "result_payload",
)
_TRACE_FIELDS = {
    "inference_started": ("inference_call_id", "request_payload"),
    "inference_completed": ("inference_call_id",),
    "inference_failed": ("inference_call_id",),
    "inference_cancelled": ("inference_call_id",),
    "tool_call_started": ("tool_call_id", "requester", "kind", "summary"),
    "tool_call_ended": ("tool_call_id", "status"),
    "code_cell_started": ("runtime_cell_id", "model_visible_call_id"),
    "mcp_tool_call_correlation_assigned": ("tool_call_id", "mcp_call_id"),
}
_PROGRESS_SCHEMAS = ("ruabench.anytime-progress.v1", "rbench.anytime-progress.v1")
_TOKEN_COVERAGE = ("complete", "partial", "unknown", "not_applicable")
_TIMEOUT_REASON = re.compile(r"time[\s_-]*out|timed[\s_-]*out|watchdog|deadline|overrun", re.I)
_TIMING_FLAG = re.compile(r"clock_lag|frame_age|image_age|lag_s$|time_scale|overrun", re.I)
_TRIAGE_RANK = {"failure": 0, "timeout": 0, "infra": 0, "unresolved": 1, "success": 2}
_SPANS = {
    "inference_started": ("inference", "inference_call_id", "start"),
    "inference_completed": ("inference", "inference_call_id", "end"),
    "inference_failed": ("inference", "inference_call_id", "end"),
    "inference_cancelled": ("inference", "inference_call_id", "end"),
    "tool_call_started": ("tool", "tool_call_id", "start"),
    "tool_call_ended": ("tool", "tool_call_id", "end"),
}
# RecursionError covers hostile nesting; UnicodeError is a ValueError.
_READ_ERRORS = (OSError, ValueError, RecursionError)
# What replaying an untrusted record can raise when its fields are absent or mistyped.
_RECORD_ERRORS = (ArithmeticError, AttributeError, LookupError, TypeError, ValueError)


def _number(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:  # An integer too large for timing arithmetic.
        return None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sanitize(value: Any, depth: int = _MAX_DEPTH) -> Any:
    """Copy a JSON value, replacing the non-finite floats Python accepts with null."""
    if depth < 0:
        raise ValueError("JSON is nested too deeply")
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item, depth - 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item, depth - 1) for item in value]
    return value


def _read_json(path: Path) -> Any:
    return _sanitize(json.loads(path.read_text(encoding="utf-8")))


def _clip(value: Any, limit: int) -> dict[str, Any]:
    """Render a value as display text of at most ``limit`` characters."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    return {"text": text[:limit], "truncated": len(text) > limit, "original_chars": len(text)}


def _label(value: Any, limit: int = 240) -> str:
    """Reduce a scalar or tagged object to one short line."""
    if value is None:
        return ""
    if isinstance(value, Mapping):
        parts = [
            str(value[key])
            for key in ("type", "label", "server", "tool", "name", "message", "input_preview")
            if isinstance(value.get(key), (str, int, float))
        ]
        value = " ".join(parts) if parts else json.dumps(value, ensure_ascii=False)
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


# Artifact discovery


def _walk(root: Path) -> Iterator[tuple[Path, list[str]]]:
    """Visit each physical directory once, following aliases without looping."""
    seen = set()
    for folder, dirs, names in os.walk(root, followlinks=True):
        directory = Path(folder)
        try:
            stat = directory.stat()
        except OSError:
            dirs.clear()
            continue
        identity = stat.st_dev, stat.st_ino
        if identity in seen:
            dirs.clear()
            continue
        seen.add(identity)
        dirs.sort()
        yield directory, names


def _discover(root: Path) -> tuple[list[Path], list[Path], list[Path]]:
    metrics: dict[Path, Path] = {}
    traces, summaries = [], []
    for directory, names in _walk(root):
        if _METRICS_NAME in names:
            path = directory / _METRICS_NAME
            metrics.setdefault(path.resolve(), path)
        if _TRACE_NAME in names:
            traces.append(directory / _TRACE_NAME)
        if _SUMMARY_NAME in names:
            summaries.append(directory / _SUMMARY_NAME)
    return sorted(metrics.values()), sorted(traces), sorted(summaries)


def _trial_home(folder: Path) -> Path | None:
    """Return the output directory of the trial that wrote an episode directory.

    The runner writes ``<trial>/[environment/[env_N/]]episodes/<run_id>``.
    """
    if folder.parent.name != "episodes":
        return None
    home = folder.parent.parent
    if re.fullmatch(r"env_\d+", home.name) and home.parent.name == "environment":
        home = home.parent
    return home.parent if home.name == "environment" else home


def _within_trial(path: Path, trial_id: str) -> bool:
    """Whether consecutive directories of a relative path spell the trial ID."""
    wanted = tuple(trial_id.split("/"))
    parts = path.parts
    return all(wanted) and any(
        parts[i : i + len(wanted)] == wanted for i in range(len(parts) - len(wanted) + 1)
    )


def _trace_owners(
    traces: list[Path],
    root: Path,
    folders: Mapping[Path, int | None],
    episodes: list[dict[str, Any]],
) -> dict[Path, int | None]:
    """Match traces to episodes by containment or by an explicit run or trial ID.

    ``folders`` maps unreadable episodes to None. Anything unproven also maps to
    None: guessing could show another episode's trace.
    """

    def unique(key):
        counts = Counter(e[key] for e in episodes)
        return {e[key]: i for i, e in enumerate(episodes) if counts[e[key]] == 1}

    run_ids, trial_ids = unique("run_id"), unique("trial_id")
    homes = defaultdict(list)
    for folder, index in folders.items():
        if (home := _trial_home(folder)) is not None:
            homes[home].append(index)
    home_of = {index: home for home, indexes in homes.items() for index in indexes}
    folder_of = {index: folder for folder, index in folders.items()}
    # RPent records each task of a trial in <trial>/trajectories/<task>.
    recorded_tasks = defaultdict(set)
    for trace in traces:
        for ancestor in trace.parents:
            if ancestor.name == "trajectories":
                branch = trace.parent.relative_to(ancestor).parts
                recorded_tasks[ancestor].add(branch[:1])

    def owner(trace):
        ancestors = [p for p in trace.parents if p.is_relative_to(root)]
        for ancestor in ancestors:
            if ancestor in folders:
                return folders[ancestor]
        for ancestor in ancestors:
            if ancestor != root and ancestor.name in run_ids:
                return run_ids[ancestor.name]
        for ancestor in ancestors:
            if ancestor.name == "trajectories" and ancestor.parent in homes:
                # An extra episode or task means that some attempt went unrecorded.
                indexes = homes[ancestor.parent]
                single = len(indexes) == len(recorded_tasks[ancestor]) == 1
                return indexes[0] if single else None
        relative = trace.parent.relative_to(root)
        matches = [i for name, i in trial_ids.items() if _within_trial(relative, name)]
        if len(matches) != 1:
            return None
        (index,) = matches
        # Other attempts and tiers repeat a trial ID. If the episode is itself stored
        # under that ID, only its own trial directory identifies the attempt.
        folder = folder_of[index]
        if _within_trial(folder.relative_to(root), episodes[index]["trial_id"]):
            home = home_of.get(index, folder)
            return index if trace.is_relative_to(home) else None
        return index

    return {trace: owner(trace) for trace in traces}


# Trace bundles


def _payload_target(trace_path: Path, reference: str) -> Path:
    """Resolve a payload reference, refusing everything outside its trace bundle."""
    windows = PureWindowsPath(reference)
    if PurePosixPath(reference).is_absolute() or windows.drive or windows.root:
        raise ValueError("absolute payload path")
    if ".." in windows.parts:
        raise ValueError("parent traversal in payload path")
    target = (trace_path.parent / reference).resolve()
    if not target.is_relative_to(trace_path.parent.resolve()):
        raise ValueError("payload path escapes the trace bundle")
    return target


def _payload_problem(kind: str, field: str, value: Any) -> str | None:
    if not isinstance(value, Mapping):
        return "payload must be an object"
    if field == "request_payload" and not isinstance(value.get("input"), list):
        return "inference request has no input list"
    if (
        kind.startswith("inference_")
        and field in ("response_payload", "partial_response_payload")
        and not isinstance(value.get("output_items"), list)
    ):
        return "inference response has no output_items list"
    return None


def _load_payload(
    trace_path: Path, kind: str, field: str, reference: Any, limit: int
) -> dict[str, Any]:
    raw = reference.get("path") if isinstance(reference, Mapping) else reference
    record = {"field": field, "path": _label(raw), "status": "error"}
    if not isinstance(raw, str) or not raw:
        return {**record, "reason": "payload reference has no path"}
    try:
        target = _payload_target(trace_path, raw)
    except (OSError, ValueError, RuntimeError) as exc:
        # Symlink loops and malformed names cannot be proven safe either.
        return {**record, "status": "blocked", "reason": f"blocked unsafe path: {exc}"}
    if not target.is_file():
        return {**record, "status": "missing", "reason": "payload file not found"}
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {**record, "reason": f"unreadable payload: {type(exc).__name__}"}
    try:
        value = _sanitize(json.loads(text))
    except (ValueError, RecursionError):
        return {**record, "status": "invalid", "reason": "not valid JSON", **_clip(text, limit)}
    # Only the recognized event kinds define what their payloads contain.
    problem = _payload_problem(kind, field, value) if kind in _TRACE_FIELDS else None
    if problem:
        return {**record, "status": "invalid", "reason": problem, **_clip(value, limit)}
    return {**record, "status": "ok", **_clip(value, limit)}


def _event_summary(kind: str, payload: Mapping[str, Any]) -> str:
    if kind.startswith("inference_"):
        keys = ("model", "provider_name", "error", "reason", "inference_call_id")
    elif kind == "tool_call_started":
        keys = ("kind", "summary", "tool_call_id")
    elif kind == "code_cell_started":
        keys = ("runtime_cell_id", "model_visible_call_id")
    elif kind == "mcp_tool_call_correlation_assigned":
        keys = ("tool_call_id", "mcp_call_id")
    else:
        keys = ("summary", "name", "error", "reason", "tool_call_id", "message")
    return " / ".join(filter(None, (_label(payload.get(key), 160) for key in keys)))


def _event_problems(event: Mapping[str, Any]) -> Iterator[str]:
    """Yield departures from the envelope and event fields the trace importer requires."""
    if "schema_version" not in event:
        yield "missing event field schema_version"
    elif not _is_int(event["schema_version"]) or event["schema_version"] not in (1, 2):
        yield f"unsupported schema_version {_label(event['schema_version'], 40) or 'null'}"
    if not _is_int(event.get("seq")):
        yield "missing or invalid event sequence"
    for key in ("wall_time_unix_ms", "rollout_id", "thread_id", "payload"):
        if event.get(key) is None:
            yield f"missing event field {key}"
    if event.get("wall_time_unix_ms") is not None and _number(event["wall_time_unix_ms"]) is None:
        yield "invalid wall_time_unix_ms"
    payload = event.get("payload")
    if payload is None:
        return
    if not isinstance(payload, Mapping):
        yield "event payload must be an object"
        return
    kind = payload.get("type")
    if not isinstance(kind, str) or not kind:
        yield "missing event payload type"
        return
    for key in _TRACE_FIELDS.get(kind, ()):
        if key not in payload:
            yield f"{kind}: missing {key}"
    if kind == "tool_call_started" and "requester" in payload:
        requester = _mapping(payload["requester"])
        if requester.get("type") not in ("model", "code_cell"):
            yield "unsupported tool requester"
        elif requester["type"] == "code_cell" and (
            "runtime_cell_id" not in requester or "code_mode_runtime_tool_id" not in payload
        ):
            yield "incomplete code-cell tool identity"


def _span_identity(value: Any) -> str:
    """Keep a correlation ID whole. Shortening it could merge distinct calls."""
    return str(value) if isinstance(value, str) or _is_int(value) else ""


def _load_trace(path: Path, root: Path, limit: int) -> dict[str, Any]:
    relative = path.relative_to(root).as_posix()
    warnings: list[str] = []
    events: list[dict[str, Any]] = []
    result = {"path": relative, "events": events, "warnings": warnings}
    try:
        if not path.resolve().is_relative_to(path.parent.resolve()):
            warnings.append(f"{relative}: blocked a trace file linked from outside its bundle")
            return result
        with path.open(encoding="utf-8", errors="replace") as stream:
            lines = list(stream)
    except (OSError, RuntimeError) as exc:
        warnings.append(f"{relative}: unreadable trace ({type(exc).__name__})")
        return result
    problems: dict[str, list[int]] = defaultdict(list)
    versions, sequences = set(), set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            event = _sanitize(json.loads(line))
        except (ValueError, RecursionError):
            event = None
        if not isinstance(event, Mapping):
            warnings.append(f"{relative}: skipped malformed line {number}")
            continue
        for problem in _event_problems(event):
            problems[problem].append(number)
        if _is_int(event.get("schema_version")):
            versions.add(event["schema_version"])
        if _is_int(event.get("seq")):
            if event["seq"] in sequences:
                problems["duplicate event sequence"].append(number)
            sequences.add(event["seq"])
        payload = _mapping(event.get("payload"))
        kind = str(payload.get("type") or event.get("type") or "unknown")
        kind_status = kind.removeprefix("inference_") if kind.startswith("inference_") else ""
        span = _SPANS.get(kind)
        payloads = [
            _load_payload(path, kind, field, payload[field], limit)
            for field in _PAYLOAD_FIELDS
            if payload.get(field) is not None
        ]
        for record in payloads:
            if record["status"] == "invalid":
                problems[f"{record['field']}: {record['reason']}"].append(number)
        events.append(
            {
                "seq": _number(event.get("seq")),
                "wall_ms": _number(event.get("wall_time_unix_ms")),
                "kind": kind,
                "summary": _event_summary(kind, payload),
                "status": _label(payload.get("status"), 80) or kind_status,
                "span_id": _span_identity(payload.get(span[1])) if span else "",
                "detail": _clip(payload or event, limit),
                "payloads": payloads,
            }
        )
    if len(versions) > 1:
        warnings.append(f"{relative}: mixed schema_version values in one bundle")
    if not events:
        warnings.append(f"{relative}: empty trace")
    for problem, found in problems.items():
        more = f" and {len(found) - 1} more" if len(found) > 1 else ""
        warnings.append(f"{relative}: {problem} (line {found[0]}{more})")
    events.sort(key=lambda e: (e["seq"] is None, e["seq"] or 0))
    return result


def _union(intervals: Iterable[tuple[float, float]]) -> float:
    """Total covered time, counting concurrent work once."""
    total, reached = 0.0, -math.inf
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, reached))
        reached = max(reached, end)
    return total


def _merge_traces(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine an episode's bundles on one relative clock and time their spans."""

    def started(bundle):
        return min((e["wall_ms"] for e in bundle["events"] if e["wall_ms"] is not None), default=0)

    bundles = sorted(bundles, key=lambda b: (started(b), b["path"]))
    clock = [e["wall_ms"] for b in bundles for e in b["events"] if e["wall_ms"] is not None]
    origin = min(clock, default=0)
    events: list[dict[str, Any]] = []
    spans: dict[str, list[tuple[float, float]]] = {"inference": [], "tool": []}
    unclosed = 0
    for index, bundle in enumerate(bundles):
        opened: dict[tuple[str, str], float] = {}
        for event in bundle["events"]:
            wall = event.pop("wall_ms")
            identity = event.pop("span_id")
            time_s = None if wall is None else (wall - origin) / 1000
            event.update(bundle=index, time_s=time_s, duration_s=None)
            events.append(event)
            span = _SPANS.get(event["kind"])
            if span is None or not identity or time_s is None:
                continue
            key = span[0], identity
            if span[2] == "start":
                opened[key] = time_s
            elif key in opened:
                start = opened.pop(key)
                event["duration_s"] = max(0.0, time_s - start)
                spans[span[0]].append((start, max(start, time_s)))
        unclosed += len(opened)
    window = (max(clock) - origin) / 1000 if clock else 0.0
    breakdown = None
    if window > 0 and any(spans.values()):
        inference = _union(spans["inference"])
        busy = _union(spans["inference"] + spans["tool"])
        breakdown = {
            "source": "trace",
            "window_s": window,
            "inference_s": inference,
            "tool_s": busy - inference,
            "overhead_s": max(0.0, window - busy),
            "unclosed_spans": unclosed,
        }
    return {
        "sources": [bundle["path"] for bundle in bundles],
        "events": events,
        "warnings": [warning for bundle in bundles for warning in bundle["warnings"]],
        "breakdown": breakdown,
    }


# Episode normalization


def _outcome(metrics: Mapping[str, Any]) -> str:
    status = metrics.get("status")
    if status == "infra_invalid":
        return "infra"
    if status == "success":
        return "success"
    if status == "failure":
        timed_out = _TIMEOUT_REASON.search(str(metrics.get("stop_reason") or ""))
        return "timeout" if timed_out else "failure"
    return "unresolved"


def _timing_breakdown(timing: Mapping[str, Any]) -> dict[str, Any] | None:
    """Divide elapsed time from recorded episode timing when no trace spans exist."""
    elapsed = _number(timing.get("run_s"))
    if elapsed is None:
        elapsed = _number(timing.get("observed_s"))
    if elapsed is None or elapsed <= 0:
        return None
    requests = _mapping(timing.get("model_request_wall_s"))
    count, average = _number(requests.get("count")), _number(requests.get("mean"))
    if count is not None and average is not None and 0 <= count * average <= elapsed:
        inference = count * average
        # Actuation is not timed separately, so it stays in the remainder.
        return {
            "source": "model_requests",
            "window_s": elapsed,
            "inference_s": inference,
            "tool_s": None,
            "overhead_s": elapsed - inference,
            "unclosed_spans": 0,
        }
    stop, tail = _number(timing.get("stop_s")), _number(timing.get("tail_s"))
    if stop is not None and tail is not None and stop >= 0 and tail >= 0 and stop + tail > 0:
        return {"source": "timing", "window_s": stop + tail, "active_s": stop, "tail_s": tail}
    return None


def _token_level(entry: Mapping[str, Any]) -> str:
    """Validate the counters of one ledger entry and return their coverage."""
    counters = entry.get("input_tokens"), entry.get("output_tokens")
    if any(v is not None and (not _is_int(v) or v < 0) for v in counters):
        raise ValueError("token counts must be nonnegative integers or null")
    observed = sum(v is not None for v in counters)
    level = entry.get("coverage")
    # Early exports could label unobserved requests as partial.
    if level is None or (level == "partial" and not observed):
        level = ("unknown", "partial", "complete")[observed]
    if level not in _TOKEN_COVERAGE:
        raise ValueError("unknown token coverage")
    if (level == "complete" and observed < 2) or (
        level in ("unknown", "not_applicable") and observed
    ):
        raise ValueError(f"{level} token coverage contradicts its counters")
    return level


def _unique_usage(ledger: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], str]:
    """Collapse repeated exports of a request, as ``usage.imported_usage`` does."""
    declared = ledger.get("coverage")
    if declared not in _TOKEN_COVERAGE:
        raise ValueError("unknown token coverage")
    if not isinstance(ledger.get("entries"), list):
        raise ValueError("token ledger has no entries list")
    entries, levels, seen = [], set(), {}
    measured = anonymous = 0
    for entry in ledger["entries"]:
        if not isinstance(entry, Mapping):
            raise ValueError("token ledger entries must be objects")
        level = _token_level(entry)
        observed = entry.get("input_tokens") is not None or entry.get("output_tokens") is not None
        key = entry.get("provider"), entry.get("module"), entry.get("request_id")
        if any(label is not None and not isinstance(label, str) for label in key):
            raise ValueError("token request labels must be strings")
        if key[2] is not None:
            if not key[2].strip():
                raise ValueError("token request_id must be nonempty")
            if key in seen:
                if seen[key] != entry:
                    raise ValueError(
                        f"conflicting token snapshots for request {_label(key[2], 80)}"
                    )
                continue
            seen[key] = entry
        else:
            anonymous += observed
        measured += observed
        entries.append(entry)
        levels.add(level)
    if anonymous and measured > 1:
        raise ValueError("multiple measured token entries require request_id")
    applicable = levels - {"not_applicable"}
    if applicable:
        coverage = applicable.pop() if len(applicable) == 1 else "partial"
    else:
        coverage = "not_applicable" if levels else "unknown"
    if declared in ("unknown", "not_applicable") and coverage in ("partial", "complete"):
        raise ValueError(f"unexpected token counts with {declared} coverage")
    # Older exporters could signal a missing request only on the episode.
    if declared == "partial" and coverage == "complete":
        coverage = "partial"
    return entries, coverage


def _token_totals(ledger: Any) -> tuple[dict[str, Any], str | None]:
    """Return the ledger totals, or no totals and the reason they cannot be trusted."""
    if not isinstance(ledger, Mapping):
        label = "not_applicable" if ledger == "-" else _label(ledger, 80) or "missing"
        return {"coverage": label, "input": None, "output": None, "entries": 0}, None
    try:
        entries, coverage = _unique_usage(ledger)
    except ValueError as exc:
        raw = ledger.get("entries")
        return {
            "coverage": _label(ledger.get("coverage"), 80) or "unknown",
            "input": None,
            "output": None,
            "entries": len(raw) if isinstance(raw, list) else 0,
        }, str(exc)

    def total(key):
        values = [e[key] for e in entries if e.get(key) is not None]
        return sum(values) if values else None

    return {
        "coverage": coverage,
        "input": total("input_tokens"),
        "output": total("output_tokens"),
        "entries": len(entries),
    }, None


def _replay_progress(
    events: list[Any], weights: Mapping[str, Any], horizon: float, verdict: bool | None
) -> dict[str, Any]:
    """Recompute a progress curve and its area, as ``anytime.calculate`` does."""
    peaks: dict[str, float] = {}
    height = wall = sim = 0.0
    curve, increments = [], []
    for event in events:
        t, s = _number(event["wall_s"]), _number(event["sim_s"])
        score, status, points = event["native_score"], event["native_status"], event["points"]
        if (
            t is None
            or s is None
            or t < wall
            or s < sim
            or not _is_int(score)
            or not 0 <= score <= 100
            or status not in ("success", "running", "failure")
            or (score == 100) != (status == "success")
            or any(
                name not in weights or _number(value) is None or not 0 <= value <= weights[name]
                for name, value in points.items()
            )
        ):
            raise ValueError("invalid native observation")
        wall, sim = t, s
        # A native settlement may void displayed points. It cannot grant new milestones.
        if sum(points.values()) <= score:
            for name, value in points.items():
                peaks[name] = max(peaks.get(name, 0), value)
        # 99 is the largest legal score without success.
        reached = (
            100.0
            if status == "success"
            else max(height, float(score), min(99.0, float(sum(peaks.values()))))
        )
        curve.append({**event, "progress": reached})
        increments.append((reached - height) * max(0, horizon - t))
        height = reached
    area = math.fsum(increments) if verdict is not None and curve else None
    return {
        "t_max_wall_s": horizon,
        "events": curve,
        "area_wall_s": area,
        "at_score": None if area is None else area / horizon,
    }


def _check_progress(metrics: Mapping[str, Any]) -> None:
    """Raise unless the recorded curve and AT-Score follow from the native episode."""
    trace = metrics["anytime_progress"]
    if not isinstance(trace, Mapping) or trace.get("schema") not in _PROGRESS_SCHEMAS:
        raise ValueError("unsupported schema")
    limit = _number(metrics["budget"]["max_sim_time_s"])
    scale = _number(metrics["execution"]["time_scale"])
    if limit is None or scale is None or limit <= 0 or scale <= 0:
        raise ValueError("invalid horizon or time scale")
    task_score, verdict, timing = (
        metrics["task_score"],
        metrics["native_verdict"],
        metrics["timing"],
    )
    weights = task_score["weights"]
    # The replay sets every progress height again, so the recorded ones are verified.
    expected = _replay_progress(trace["events"], weights, limit / scale, verdict)
    if {"schema": trace["schema"], **expected} != trace:
        raise ValueError("recorded AT-Score or progress differs from the recomputed curve")
    if verdict is None:
        return  # An unscored attempt keeps its curve without an AT-Score.
    if not trace["events"]:
        raise ValueError("no native observations")
    last = trace["events"][-1]
    if (
        last["native_score"] != task_score["total"]
        or last["native_status"] != metrics["native_task_status"]
        or last["points"] != {k: v for k, v in task_score["points"].items() if k in weights}
        or last["wall_s"] > timing["stop_s"]
        or last["sim_s"] > timing["terminal_sim_s"] + 1e-8
    ):
        raise ValueError("curve differs from the native episode")
    success = next((e for e in trace["events"] if e["native_status"] == "success"), None)
    if (success is not None) != verdict or (
        success is not None
        and (
            success["wall_s"] != timing["success_s"]
            or not math.isclose(success["sim_s"], timing["success_sim_s"], abs_tol=1e-8, rel_tol=0)
        )
    ):
        raise ValueError("success time differs from native timing")


def _record_problem(metrics: Mapping[str, Any]) -> str | None:
    """Explain why a record is unsupported or inconsistent, if it is."""
    version = metrics.get("schema_version")
    if not _is_int(version) or version != 1:
        return f"unsupported episode schema_version {_label(version, 40) or 'null'}"
    verdicts = {"success": True, "failure": False, "unresolved": None, "infra_invalid": None}
    status = metrics.get("status")
    if not isinstance(status, str) or status not in verdicts:
        return "unsupported episode status"
    if metrics.get("native_verdict") is not verdicts[status]:
        return f"native_verdict contradicts status {status}"
    if not isinstance(metrics.get("manual_intervention", False), bool):
        return "manual_intervention must be a boolean"
    score = _number(_mapping(metrics.get("task_score")).get("total"))
    if score is not None:
        contradicts = (status == "success" and score != 100) or (
            status == "failure" and score == 100
        )
        native = metrics.get("environment") in ("ruabench", "rbench")
        if not 0 <= score <= 100 or (native and contradicts):
            return f"task_score.total {score} is invalid for status {status}"
    if metrics.get("anytime_progress") is not None:
        try:
            _check_progress(metrics)
        except KeyError as exc:
            return f"anytime_progress: missing field {_label(exc.args[0], 80)}"
        except ValueError as exc:
            return f"anytime_progress: {exc}"
        except _RECORD_ERRORS:
            return "anytime_progress: malformed record"
    return None


def _timing_flags(metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {"name": key, "value": value}
        for section in (metrics.get("execution"), metrics.get("timing"), metrics)
        for key, value in _mapping(section).items()
        if _TIMING_FLAG.search(key) and value is not None
    ]


def _episode(
    metrics: dict[str, Any], path: Path, root: Path, warnings: list[str]
) -> dict[str, Any]:
    def text(key):
        value = metrics.get(key)
        return "" if value is None else str(value)

    source = path.relative_to(root).as_posix()
    outcome = _outcome(metrics)
    assisted = bool(metrics.get("manual_intervention"))
    problem = _record_problem(metrics)
    if problem:
        warnings.append(f"{source}: excluded from headline statistics: {problem}")
    tokens, token_problem = _token_totals(metrics.get("token_ledger"))
    if token_problem:
        warnings.append(f"{source}: token totals are unavailable: {token_problem}")
    # Headline statistics cover the same attempts that the run summary accepts.
    exclusion = problem or (
        "manual intervention"
        if assisted
        else {"infra": "infrastructure invalid", "unresolved": "unresolved"}.get(outcome)
    )
    reasons = " ".join((text("stop_reason"), text("infrastructure_reason")))
    task_id = text("task") or "unknown task"
    trial = text("trial_id") or f"{task_id}/{text('scene')}/{text('seed')}"
    return {
        "source": source,
        "run_id": text("run_id") or path.parent.name,
        "trial_id": trial,
        "task": task_id,
        "scene": text("scene"),
        "method": text("method"),
        "mode": text("mode") or str(_mapping(metrics.get("budget")).get("mode") or ""),
        "outcome": outcome,
        "timed_out": outcome == "timeout"
        or (outcome != "success" and bool(_TIMEOUT_REASON.search(reasons))),
        "score": _number(_mapping(metrics.get("task_score")).get("total")),
        "at_score": _number(_mapping(metrics.get("anytime_progress")).get("at_score")),
        "assisted": assisted,
        "exclusion": exclusion,
        "high_variance": False,
        "tokens": tokens,
        "flags": _timing_flags(metrics),
        "metrics": metrics,
        "trace": None,
        "breakdown": _timing_breakdown(_mapping(metrics.get("timing"))),
    }


def _mark_variance(episodes: list[dict[str, Any]]) -> None:
    """Flag tasks with mixed scored outcomes or a nonzero score spread."""
    tasks = defaultdict(list)
    for episode in episodes:
        tasks[episode["task"]].append(episode)
    for group in tasks.values():
        # Excluded attempts say nothing about variation in the policy.
        eligible = [e for e in group if e["exclusion"] is None]
        outcomes = {e["outcome"] for e in eligible}
        scores = {e["score"] for e in eligible if e["score"] is not None}
        if len(outcomes) > 1 or len(scores) > 1:
            for episode in group:
                episode["high_variance"] = True


def _mean(values: Iterable[float | None]) -> float | None:
    measured = [value for value in values if value is not None]
    return math.fsum(measured) / len(measured) if measured else None


def load_run_bundle(
    run_dir: str | Path, max_payload_chars: int = DEFAULT_MAX_PAYLOAD_CHARS
) -> dict[str, Any]:
    """Load every episode under ``run_dir`` as a JSON-ready viewer bundle.

    Raises:
        ValueError: If the directory is missing or has no readable episode metrics.
    """
    if (
        isinstance(max_payload_chars, bool)
        or not isinstance(max_payload_chars, int)
        or max_payload_chars < 1
    ):
        raise ValueError("max_payload_chars must be a positive integer")
    if not Path(run_dir).is_dir():
        raise ValueError(f"Missing run directory: {run_dir}")
    root = Path(run_dir).resolve()
    metric_paths, trace_paths, summary_paths = _discover(root)
    if not metric_paths:
        raise ValueError(f"No {_METRICS_NAME} files found under {run_dir}")

    warnings: list[str] = []
    episodes: list[dict[str, Any]] = []
    folders: dict[Path, int | None] = {}
    for path in metric_paths:
        try:
            metrics = _read_json(path)
            if not isinstance(metrics, dict):
                raise ValueError("expected a JSON object")
        except _READ_ERRORS as exc:
            warnings.append(f"{path.relative_to(root)}: unreadable metrics ({type(exc).__name__})")
            folders[path.parent] = None
            continue
        folders[path.parent] = len(episodes)
        episodes.append(_episode(metrics, path, root, warnings))
    if not episodes:
        raise ValueError(f"No readable {_METRICS_NAME} files under {run_dir}")

    summaries = []
    for path in summary_paths:
        try:
            data = _read_json(path)
        except _READ_ERRORS as exc:
            warnings.append(f"{path.relative_to(root)}: unreadable summary ({type(exc).__name__})")
            continue
        found = {k: v for k, v in _mapping(data).items() if k in _SUMMARY_FIELDS}
        if found:
            summaries.append({"path": path.relative_to(root).as_posix(), **found})

    owned = defaultdict(list)
    for path, owner in _trace_owners(trace_paths, root, folders, episodes).items():
        if owner is None:
            warnings.append(
                f"{path.relative_to(root)}: unattached trace does not match a single episode"
            )
        else:
            owned[owner].append(_load_trace(path, root, max_payload_chars))
    for index, bundles in owned.items():
        trace = _merge_traces(bundles)
        episodes[index]["breakdown"] = trace.pop("breakdown") or episodes[index]["breakdown"]
        episodes[index]["trace"] = trace

    _mark_variance(episodes)
    episodes.sort(key=lambda e: (_TRIAGE_RANK[e["outcome"]], e["task"], e["trial_id"], e["run_id"]))
    counts = Counter(e["outcome"] for e in episodes)
    eligible = [e for e in episodes if e["exclusion"] is None]
    return {
        "schema": BUNDLE_SCHEMA,
        "run_name": root.name,
        "max_payload_chars": max_payload_chars,
        "summaries": summaries,
        "totals": {
            "episodes": len(episodes),
            **{name: counts[name] for name in _TRIAGE_RANK},
            "assisted": sum(e["assisted"] for e in episodes),
            "eligible": len(eligible),
            "mean_score": _mean(e["score"] for e in eligible),
            "mean_at_score": _mean(e["at_score"] for e in eligible),
        },
        "warnings": warnings,
        "episodes": episodes,
    }


# HTML

_CSS = r"""
:root {
  color-scheme: dark;
  --ground: #0b0d10; --surface: #13161b; --raised: #1b2028; --line: #252c36;
  --ink: #f3f5f8; --muted: #8b949e; --accent: #58a6ff;
  --good: #3fb950; --bad: #f85149; --warn: #d29922;
  --tool: #d2698f; --rest: #6e7681;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body {
  margin: 0; background: var(--ground); color: var(--ink);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
}
h1, h2, h3, p, dl, dd { margin: 0; }
h1 { font-size: 15px; font-weight: 600; }
h2 { font-size: 20px; font-weight: 600; line-height: 1.3; overflow-wrap: anywhere; }
h3 { font-size: 14px; font-weight: 600; }
button, select, input { font: inherit; color: inherit; }
button { cursor: pointer; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.muted { color: var(--muted); }
.mono { font-family: var(--mono); font-size: 12px; }
.wrap { overflow-wrap: anywhere; }

.top { border-bottom: 1px solid var(--line); padding: 14px 20px; }
.top-row { display: flex; flex-wrap: wrap; gap: 12px 32px; align-items: flex-end; justify-content: space-between; }
.identity { min-width: 0; flex: 1 1 280px; }
.meta { display: flex; flex-wrap: wrap; gap: 0 18px; }
.meta span { min-width: 0; }
.stats { display: flex; flex-wrap: wrap; gap: 10px 24px; }
.stats dt, .facts dt { color: var(--muted); font-size: 12px; }
.stats dd { font-size: 17px; font-weight: 600; font-variant-numeric: tabular-nums; }
.warnings { margin-top: 10px; color: var(--muted); font-size: 13px; }
.warnings summary { cursor: pointer; color: var(--warn); }
.warnings ul { margin: 6px 0 0; padding-left: 18px; }

.layout { display: grid; grid-template-columns: 336px minmax(0, 1fr); align-items: start; }
.sidebar {
  position: sticky; top: 0; height: 100vh; display: flex; flex-direction: column;
  border-right: 1px solid var(--line); min-width: 0;
}
.controls { padding: 14px 16px; display: grid; gap: 10px; border-bottom: 1px solid var(--line); }
.controls input, .controls select {
  width: 100%; min-width: 0; padding: 7px 10px; background: var(--surface);
  border: 1px solid var(--line); border-radius: 6px;
}
.controls input::placeholder { color: var(--muted); }
.filters { display: flex; flex-wrap: wrap; gap: 6px; }
.filters button, .action {
  padding: 4px 10px; background: transparent; border: 1px solid var(--line);
  border-radius: 6px; font-size: 13px; color: var(--muted);
}
.filters button:hover, .action:hover { background: var(--raised); color: var(--ink); }
.filters button[aria-pressed="true"] { border-color: var(--accent); color: var(--ink); background: var(--raised); }
.action { color: var(--ink); white-space: nowrap; }
.list { overflow-y: auto; flex: 1; min-height: 0; }
.episode {
  display: grid; grid-template-columns: 8px minmax(0, 1fr) auto; gap: 0 10px; width: 100%;
  padding: 9px 16px; text-align: left; background: transparent; border: 0;
  border-bottom: 1px solid var(--line); align-items: baseline;
}
.episode:hover { background: var(--surface); }
.episode[aria-current="true"] { background: var(--raised); }
.episode:focus-visible { outline-offset: -2px; }
.episode .name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.episode .sub { grid-column: 2 / 4; color: var(--muted); font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); display: inline-block; flex: none; }
.dot.success { background: var(--good); }
.dot.failure { background: var(--bad); }
.dot.timeout, .dot.infra { background: var(--warn); }
.empty { padding: 20px 16px; color: var(--muted); }

.detail { padding: 20px 28px 48px; min-width: 0; max-width: 1180px; }
.detail-head { display: flex; flex-wrap: wrap; gap: 12px 20px; justify-content: space-between; align-items: flex-start; }
.detail-head > div { min-width: 0; flex: 1 1 260px; }
.verdict { display: flex; flex-wrap: wrap; gap: 4px 8px; align-items: center; margin-top: 6px; }
section { margin-top: 28px; }
.section-head { display: flex; flex-wrap: wrap; gap: 4px 16px; justify-content: space-between; align-items: baseline; margin-bottom: 10px; }
.facts { display: grid; grid-template-columns: repeat(auto-fill, minmax(132px, 1fr)); gap: 12px 20px; }
.facts dd { font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.facts + .facts, .bar-block, .bar-block + .facts, .note + .facts { margin-top: 14px; }
.bar { display: flex; gap: 2px; height: 14px; }
.bar span { min-width: 2px; }
.bar span:last-child { border-radius: 0 4px 4px 0; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 20px; margin-top: 8px; font-size: 13px; font-variant-numeric: tabular-nums; }
.legend span { display: inline-flex; align-items: center; gap: 7px; }
.key { width: 10px; height: 10px; border-radius: 2px; flex: none; }
.key.thin { height: 2px; width: 14px; border-radius: 0; }
.c-inference { background: var(--accent); } .c-tool { background: var(--tool); } .c-rest { background: var(--rest); }
.note { margin-top: 8px; font-size: 13px; color: var(--muted); }
.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; }
.blank { padding: 22px 18px; color: var(--muted); }

.chart { position: relative; padding: 10px 8px 4px; }
.chart svg { display: block; width: 100%; touch-action: pan-y; }
.chart text { fill: var(--muted); font: 11px system-ui, sans-serif; font-variant-numeric: tabular-nums; }
.tip {
  position: absolute; pointer-events: none; background: var(--raised); border: 1px solid var(--line);
  border-radius: 6px; padding: 8px 10px; font-size: 12px; width: 210px; max-width: calc(100% - 16px);
}
.tip div { display: flex; justify-content: space-between; gap: 12px; }
.tip span { min-width: 0; overflow-wrap: anywhere; }
.tip span:last-child { font-variant-numeric: tabular-nums; text-align: right; }

.scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: 8px 14px; text-align: right; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { color: var(--muted); font-weight: 500; font-size: 12px; }
th:first-child, td:first-child { text-align: left; white-space: normal; overflow-wrap: anywhere; min-width: 120px; }
tbody th { color: inherit; font-size: inherit; font-weight: 400; }
tbody tr:last-child > * { border-bottom: 0; }

.event { border-bottom: 1px solid var(--line); }
.event:last-child { border-bottom: 0; }
.event summary {
  display: grid; grid-template-columns: 44px 72px minmax(150px, 230px) minmax(0, 1fr) auto; gap: 12px;
  padding: 8px 14px; cursor: pointer; list-style: none; align-items: baseline;
}
.event summary::-webkit-details-marker { display: none; }
.event summary:hover, .event[open] > summary { background: var(--raised); }
.event summary > span { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.event .num { font-variant-numeric: tabular-nums; color: var(--muted); }
.event-body { padding: 4px 14px 14px; display: grid; gap: 12px; }
.payload-head { display: flex; flex-wrap: wrap; gap: 4px 12px; align-items: center; justify-content: space-between; margin: 8px 0 6px; font-size: 13px; }
.payload-head > span { min-width: 0; overflow-wrap: anywhere; }
pre {
  margin: 0; padding: 10px 12px; background: var(--ground); border: 1px solid var(--line); border-radius: 6px;
  font: 12px/1.5 var(--mono); white-space: pre-wrap; overflow-wrap: anywhere; max-height: 220px; overflow-y: auto;
}
pre.full { max-height: none; }
.is-warn { color: var(--warn); } .is-bad { color: var(--bad); }
.more { width: 100%; padding: 10px; background: transparent; border: 0; color: var(--accent); }

@media (max-width: 860px) {
  .top { padding: 12px 16px; }
  .layout { grid-template-columns: minmax(0, 1fr); }
  .sidebar { position: static; height: auto; border-right: 0; border-bottom: 1px solid var(--line); }
  .list { max-height: 264px; }
  .detail { padding: 18px 16px 40px; }
  .stats { gap: 8px 20px; }
  .facts { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .controls input, .controls select { font-size: 16px; }
  .filters button { padding: 7px 10px; }
  .event summary { grid-template-columns: 34px minmax(0, 1fr) auto; gap: 2px 10px; }
  .event summary .kind { grid-column: 2; grid-row: 1; }
  .event summary .state { grid-column: 3; grid-row: 1; }
  .event summary .when { grid-column: 3; grid-row: 2; text-align: right; }
  .event summary .what { grid-column: 2; grid-row: 2; }
  th, td { padding: 8px 10px; }
  .tip { position: static; width: auto; max-width: none; margin-top: 6px; }
}
"""

_JS = r"""
(function () {
  'use strict';
  const data = JSON.parse(document.getElementById('ruabench-trace-data').textContent);
  const $ = (id) => document.getElementById(id);
  const SVG = 'http://www.w3.org/2000/svg';
  const LABELS = {
    success: 'Success', failure: 'Failure', timeout: 'Timeout',
    infra: 'Infrastructure invalid', unresolved: 'Unresolved'
  };
  const FILTERS = [
    ['all', 'All', () => true],
    ['triage', 'Failures First', () => true],
    ['timeouts', 'Timeouts / Watchdogs', (e) => e.timed_out],
    ['unresolved', 'Unresolved / Infra', (e) => e.outcome === 'unresolved' || e.outcome === 'infra'],
    ['variance', 'High-Variance Tasks', (e) => e.high_variance]
  ];
  const EVENT_PAGE = 250;
  const state = { filter: 'triage', task: '', query: '', episode: null };

  // Every untrusted value goes through textContent. Nothing here parses markup.
  function el(tag, className, content) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    for (const child of [].concat(content === undefined || content === null ? [] : content)) {
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }
  function svg(tag, attributes, text) {
    const node = document.createElementNS(SVG, tag);
    for (const key of Object.keys(attributes)) node.setAttribute(key, attributes[key]);
    if (text !== undefined) node.textContent = String(text);
    return node;
  }
  const obj = (v) => (v && typeof v === 'object' && !Array.isArray(v) ? v : {});
  const own = (o, k) => (Object.prototype.hasOwnProperty.call(o, k) ? o[k] : undefined);
  const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
  const num = (v, digits) => (isNum(v)
    ? v.toLocaleString('en-US', { maximumFractionDigits: digits === undefined ? 2 : digits }) : '-');
  const sec = (v) => (isNum(v) ? num(v) + ' s' : '-');
  const show = (v) => (v === null || v === undefined || v === '' ? '-'
    : isNum(v) ? num(v, 4) : typeof v === 'object' ? JSON.stringify(v) : String(v));
  const unique = (values) => Array.from(new Set(values.filter((v) => v !== null && v !== undefined && v !== '')));

  function facts(rows) {
    const list = el('dl', 'facts');
    for (const [name, value] of rows) list.append(el('div', '', [el('dt', '', name), el('dd', '', value)]));
    return list;
  }
  function section(title, aside) {
    const node = el('section');
    const head = el('div', 'section-head', el('h3', '', title));
    if (aside) head.append(el('span', 'muted wrap', aside));
    node.append(head);
    return node;
  }

  function renderTop() {
    $('run-name').textContent = data.run_name || 'Run';
    const scopes = data.summaries.map((s) => obj(s.scope));
    const field = (key, own_) => unique(scopes.map((s) => s[key]).concat(own_ ? data.episodes.map((e) => e[own_]) : []));
    const parts = [
      ['Method', field('method', 'method')], ['Mode', field('mode', 'mode')],
      ['Difficulty', field('difficulty')], ['Checkpoint', field('checkpoint')], ['Release', field('release')],
      ['Layout', unique(data.summaries.map((s) => {
        const layout = s.layout_condition;
        return layout && typeof layout === 'object' ? layout.name || layout.id || JSON.stringify(layout) : layout;
      }))]
    ].filter((p) => p[1].length).map((p) => el('span', '', p[0] + ': ' + p[1].map(show).join(', ')));
    $('run-meta').append(...parts);

    const t = data.totals;
    const stats = [['Episodes', t.episodes], ['Success', t.success], ['Failure', t.failure],
      ['Timeout', t.timeout], ['Unresolved / infra', t.unresolved + t.infra], ['Mean score', num(t.mean_score, 1)]];
    if (isNum(t.mean_at_score)) stats.push(['Mean AT-Score', num(t.mean_at_score, 1)]);
    if (t.assisted) stats.splice(5, 0, ['Assisted', t.assisted]);
    const planned = data.summaries.map((s) => obj(s.performance).planned).filter(isNum);
    if (planned.length) stats.splice(1, 0, ['Planned', planned.reduce((a, b) => a + b, 0)]);
    for (const [name, value] of stats) $('run-stats').append(el('div', '', [el('dt', '', name), el('dd', '', value)]));

    if (data.warnings.length) {
      const list = el('ul', '', data.warnings.map((w) => el('li', 'wrap', w)));
      const label = data.warnings.length === 1 ? '1 warning' : data.warnings.length + ' warnings';
      $('warnings').append(el('summary', '', label), list);
      $('warnings').hidden = false;
    }
  }

  function visible() {
    const accepts = FILTERS.find((f) => f[0] === state.filter)[2];
    const query = state.query.trim().toLowerCase();
    const rows = data.episodes.filter((e) => accepts(e) && (!state.task || e.task === state.task) &&
      (!query || [e.run_id, e.trial_id, e.task, e.scene, e.metrics.stop_reason, e.metrics.native_task_reason]
        .some((v) => v !== null && v !== undefined && String(v).toLowerCase().includes(query))));
    // Episodes arrive in triage order. All uses the recorded trial order instead.
    if (state.filter === 'all') rows.sort((a, b) => (a.source < b.source ? -1 : a.source > b.source ? 1 : 0));
    return rows;
  }

  function renderList() {
    const rows = visible();
    $('count').textContent = rows.length + ' of ' + data.episodes.length + ' episodes';
    for (const button of $('filters').children) {
      button.setAttribute('aria-pressed', String(button.dataset.filter === state.filter));
    }
    $('episodes').replaceChildren(...rows.map((e) => {
      const button = el('button', 'episode', [
        el('span', 'dot ' + e.outcome), el('span', 'name', e.task),
        el('span', 'mono', isNum(e.score) ? num(e.score, 1) : '-'),
        el('span', 'sub', LABELS[e.outcome] + ' / ' + e.trial_id)
      ]);
      button.type = 'button';
      button.title = e.run_id;
      button.setAttribute('aria-current', String(e === state.episode));
      button.addEventListener('click', () => {
        select(e);
        if (window.matchMedia('(max-width: 860px)').matches) $('detail').scrollIntoView();
      });
      button.episode = e;
      return button;
    }));
    if (!rows.length) $('episodes').append(el('p', 'empty', 'No episodes match these filters.'));
    if (!rows.includes(state.episode)) select(rows[0] || null);
  }

  function select(episode) {
    state.episode = episode;
    for (const row of $('episodes').children) row.setAttribute('aria-current', String(row.episode === episode));
    renderDetail();
  }

  async function copy(text, button) {
    let done = false;
    try {
      await navigator.clipboard.writeText(text);
      done = true;
    } catch (error) {
      // Clipboard access may be unavailable for pages opened from disk.
      const area = el('textarea');
      area.value = text;
      document.body.append(area);
      area.select();
      done = document.execCommand('copy');
      area.remove();
    }
    const label = button.textContent;
    button.textContent = done ? 'Copied' : 'Copy failed';
    button.disabled = true;
    setTimeout(() => { button.textContent = label; button.disabled = false; }, 1400);
  }

  function renderDetail() {
    const root = $('detail');
    const e = state.episode;
    root.replaceChildren();
    if (!e) {
      root.append(el('p', 'muted', 'Select an episode to inspect it.'));
      return;
    }
    const m = e.metrics;
    const button = el('button', 'action', 'Copy Episode JSON');
    button.type = 'button';
    button.addEventListener('click', () => copy(JSON.stringify(m, null, 2), button));
    root.append(el('div', 'detail-head', [
      el('div', '', [
        el('h2', '', e.task),
        el('div', 'verdict', [el('span', 'dot ' + e.outcome), el('span', '', LABELS[e.outcome]),
          el('span', 'muted wrap', e.trial_id)]),
        el('p', 'mono muted wrap', e.run_id)
      ]), button]));
    const reasons = [['Score', num(e.score, 1)]];
    if (isNum(e.at_score)) reasons.push(['AT-Score', num(e.at_score, 1)]);
    reasons.push(['Stop reason', show(m.stop_reason)], ['Task reason', show(m.native_task_reason)]);
    if (m.infrastructure_reason) reasons.push(['Infrastructure reason', show(m.infrastructure_reason)]);
    if (e.exclusion) reasons.push(['Excluded from headline statistics', show(e.exclusion)]);
    const outcome = el('section');
    outcome.append(facts(reasons));
    root.append(outcome, renderTiming(e), renderProgress(e), renderSubtasks(e), renderTrace(e));
  }

  function renderTiming(e) {
    const timing = obj(e.metrics.timing);
    const node = section('Timing');
    const rows = [['Run', 'run_s'], ['Observed', 'observed_s'], ['Stopped', 'stop_s'], ['Tail', 'tail_s'], ['Success', 'success_s']]
      .map(([name, key]) => [name, sec(timing[key])]);
    if (isNum(timing.executor_run_s)) rows.push(['Executor run', sec(timing.executor_run_s)]);
    node.append(facts(rows));

    const b = e.breakdown;
    if (b) {
      const parts = b.source === 'timing'
        ? [['inference', 'Until stop', b.active_s], ['rest', 'Tail after stop', b.tail_s]]
        : [['inference', 'Inference', b.inference_s], ['tool', 'Tools / actuation', b.tool_s],
          ['rest', isNum(b.tool_s) ? 'Overhead' : 'Actuation and overhead', b.overhead_s]].filter((p) => isNum(p[2]));
      const bar = el('div', 'bar');
      const legend = el('div', 'legend');
      for (const [key, name, value] of parts) {
        const share = (100 * value) / b.window_s;
        if (value > 0) {
          const part = el('span', 'c-' + key);
          part.style.flex = value + ' 1 0';
          part.title = name + ': ' + sec(value);
          bar.append(part);
        }
        legend.append(el('span', '', [el('i', 'key c-' + key), name + ' ' + sec(value) + ' (' + num(share, 1) + '%)']));
      }
      bar.setAttribute('role', 'img');
      bar.setAttribute('aria-label', legend.textContent);
      let note = b.source === 'trace'
        ? 'Shares of the ' + sec(b.window_s) + ' trace window. Tool time that overlaps inference counts as inference.'
        : b.source === 'timing' ? 'Inference and tool time were not recorded for this episode.'
          : 'Shares of ' + sec(b.window_s) + ' elapsed, from recorded model request times.';
      if (b.unclosed_spans) note += ' ' + b.unclosed_spans + ' unfinished span(s) are counted as overhead.';
      node.append(el('div', 'bar-block', [bar, legend, el('p', 'note', note)]));
    } else {
      node.append(el('p', 'note', 'No inference or tool spans were recorded for a time breakdown.'));
    }

    const t = e.tokens;
    const extra = [['Token coverage', t.coverage.replace(/_/g, ' ')]];
    if (t.entries) {
      const bound = t.coverage === 'partial' ? ' (partial)' : '';
      extra.push(['Input tokens', num(t.input, 0) + (isNum(t.input) ? bound : '')],
        ['Output tokens', num(t.output, 0) + (isNum(t.output) ? bound : '')], ['Ledger entries', num(t.entries, 0)]);
    }
    for (const flag of e.flags) extra.push([flag.name, show(flag.value)]);
    node.append(facts(extra));
    return node;
  }

  function renderProgress(e) {
    const progress = obj(e.metrics.anytime_progress);
    const horizon = progress.t_max_wall_s;
    const node = section('Progress over wall time', isNum(horizon) ? 'Horizon ' + sec(horizon) : '');
    const events = (Array.isArray(progress.events) ? progress.events : []).map(obj)
      .filter((p) => isNum(p.wall_s)).sort((a, b) => a.wall_s - b.wall_s);
    if (!events.length || !events.some((p) => isNum(p.progress) || isNum(p.native_score))) {
      const why = e.metrics.anytime_progress ? 'No scored observations were recorded before this episode ended.'
        : 'No anytime_progress curve was recorded for this episode.';
      node.append(el('p', 'panel blank', why));
      return node;
    }
    const panel = el('div', 'panel chart');
    node.append(panel);
    const height = (p) => (isNum(p.progress) ? p.progress : isNum(p.native_score) ? p.native_score : 0);
    const differs = events.some((p) => isNum(p.native_score) && p.native_score !== height(p));
    if (differs) {
      const line = el('i', 'key thin c-inference');
      const raw = el('i', 'key thin c-rest');
      node.append(el('div', 'legend', [el('span', '', [line, 'Progress']), el('span', '', [raw, 'Native score'])]));
    }
    requestAnimationFrame(() => drawCurve(panel, events, horizon, height, differs, e));
    return node;
  }

  let redraw = null;
  let drawnWidth = 0;
  window.addEventListener('resize', () => { if (redraw) redraw(false); });

  function drawCurve(panel, events, horizon, height, differs, episode) {
    let chosen = null;
    let pinned = false;
    redraw = (force) => {
      if (!panel.isConnected) return;
      const width = Math.max(240, panel.clientWidth - 16);
      if (!force && width === drawnWidth) return;
      drawnWidth = width;
      const H = 240, left = 34, right = 14, top = 12, bottom = 28;
      const last = events[events.length - 1].wall_s;
      const max = Math.max(isNum(horizon) ? horizon : 0, last, 1e-6);
      const x = (t) => left + (Math.max(0, t) / max) * (width - left - right);
      const y = (v) => top + (1 - Math.min(100, Math.max(0, v)) / 100) * (H - top - bottom);
      const root = svg('svg', { viewBox: '0 0 ' + width + ' ' + H, height: H, role: 'img', tabindex: 0,
        'aria-label': 'Step curve of task progress over ' + sec(max) + ', ending at ' + num(height(events[events.length - 1]), 1) +
          ' of 100. Use the arrow keys to inspect observations.' });
      for (const value of [0, 25, 50, 75, 100]) {
        root.append(svg('line', { x1: left, x2: width - right, y1: y(value), y2: y(value), stroke: '#252c36' }),
          svg('text', { x: left - 8, y: y(value) + 4, 'text-anchor': 'end' }, value));
      }
      const count = width < 480 ? 3 : 6;
      const raw = max / count;
      const unit = Math.pow(10, Math.floor(Math.log10(raw)));
      const step = unit * [1, 2, 5, 10].find((k) => k * unit >= raw);
      for (let i = 0; i * step <= max * 1.0001; i += 1) {
        const at = x(i * step);
        root.append(svg('text', { x: at, y: H - 8, 'text-anchor': at > width - 40 ? 'end' : 'middle' }, num(i * step, 6) + ' s'));
      }
      const path = (value) => {
        let d = 'M' + x(0) + ' ' + y(0);
        for (const p of events) d += 'H' + x(p.wall_s) + 'V' + y(value(p));
        return d + 'H' + x(max);
      };
      root.append(svg('path', { d: path(height) + 'V' + y(0) + 'H' + x(0) + 'Z', fill: '#58a6ff', 'fill-opacity': 0.1 }));
      if (differs) {
        let held = 0;
        const native = path((p) => { held = isNum(p.native_score) ? p.native_score : held; return held; });
        root.append(svg('path', { d: native, fill: 'none', stroke: '#6e7681', 'stroke-width': 1.5 }));
      }
      root.append(svg('path', { d: path(height), fill: 'none', stroke: '#58a6ff', 'stroke-width': 2, 'stroke-linejoin': 'round' }));
      const cursor = svg('line', { y1: top, y2: H - bottom, stroke: '#8b949e', visibility: 'hidden' });
      root.append(cursor);
      let previous = 0;
      events.forEach((p) => {
        if (height(p) > previous) {
          root.append(svg('circle', { class: 'milestone', cx: x(p.wall_s), cy: y(height(p)), r: 4.5, stroke: '#13161b', 'stroke-width': 2,
            fill: p.native_status === 'success' ? '#3fb950' : '#58a6ff' }));
        }
        previous = Math.max(previous, height(p));
      });
      const focus = svg('circle', { r: 6, fill: 'none', stroke: '#f3f5f8', 'stroke-width': 2, visibility: 'hidden' });
      root.append(focus);
      const tip = el('div', 'tip');
      tip.hidden = true;

      const inspect = (index) => {
        chosen = index;
        const hide = index === null;
        tip.hidden = hide;
        for (const mark of [cursor, focus]) mark.setAttribute('visibility', hide ? 'hidden' : 'visible');
        if (hide) return;
        const p = events[index];
        const at = x(p.wall_s);
        cursor.setAttribute('x1', at);
        cursor.setAttribute('x2', at);
        focus.setAttribute('cx', at);
        focus.setAttribute('cy', y(height(p)));
        const points = obj(p.points);
        const rows = [['Wall time', sec(p.wall_s)], ['Sim time', sec(p.sim_s)], ['Native score', num(p.native_score)],
          ['Progress', num(p.progress)], ['Native status', show(p.native_status)]]
          .concat(Object.keys(points).map((name) => [name, num(points[name]) + ' pts']));
        tip.replaceChildren(...rows.map((r) => el('div', '', [el('span', 'muted', r[0]), el('span', '', r[1])])));
        const place = at + 22 + tip.offsetWidth > width ? at - tip.offsetWidth - 6 : at + 22;
        tip.style.left = Math.max(8, place) + 'px';
        tip.style.top = '14px';
      };
      const nearest = (pointer) => {
        const box = root.getBoundingClientRect();
        const px = ((pointer.clientX - box.left) / box.width) * width;
        let best = 0;
        events.forEach((p, i) => { if (Math.abs(x(p.wall_s) - px) <= Math.abs(x(events[best].wall_s) - px)) best = i; });
        return best;
      };
      root.addEventListener('pointermove', (event) => { if (!pinned) inspect(nearest(event)); });
      root.addEventListener('pointerleave', () => { if (!pinned) inspect(null); });
      root.addEventListener('click', (event) => {
        const index = nearest(event);
        pinned = !(pinned && index === chosen);
        inspect(index);
      });
      root.addEventListener('keydown', (event) => {
        const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
        if (move) {
          event.preventDefault();
          pinned = true;
          inspect(chosen === null ? 0 : Math.min(events.length - 1, Math.max(0, chosen + move)));
        } else if (event.key === 'Escape') {
          pinned = false;
          inspect(null);
        }
      });
      panel.replaceChildren(root, tip);
      if (chosen !== null) inspect(chosen);
    };
    if (state.episode === episode) redraw(true);
  }

  function renderSubtasks(e) {
    const score = obj(e.metrics.task_score);
    const [weights, points, checks, current, first] =
      ['weights', 'points', 'checks', 'current_checks', 'subtask_first_completion'].map((k) => obj(score[k]));
    const names = unique([weights, points, checks, current, first].flatMap(Object.keys));
    const node = section('Subtask milestones');
    if (!names.length) {
      node.append(el('p', 'panel blank', 'No subtask breakdown was recorded.'));
      return node;
    }
    const flag = (v) => (v === true ? 'Yes' : v === false ? 'No' : '-');
    const table = el('table');
    table.append(el('thead', '', el('tr', '', ['Subtask', 'Points', 'Weight', 'Completed', 'Currently met', 'First wall', 'First sim']
      .map((name) => { const th = el('th', '', name); th.scope = 'col'; return th; }))));
    table.append(el('tbody', '', names.map((name) => {
      const when = obj(own(first, name));
      const head = el('th', '', name);
      head.scope = 'row';
      return el('tr', '', [head].concat([num(own(points, name)), num(own(weights, name)), flag(own(checks, name)),
        flag(own(current, name)), sec(when.first_wall_s), sec(when.first_sim_s)].map((v) => el('td', '', v))));
    })));
    node.append(el('div', 'panel scroll', table));
    if (isNum(score.completion_adjustment)) node.append(el('p', 'note', 'Completion adjustment: ' + num(score.completion_adjustment)));
    return node;
  }

  function payloadView(title, record) {
    const head = el('div', 'payload-head', el('span', '', [title, el('span', 'mono muted', record.path ? '  ' + record.path : '')]));
    const node = el('div', '', head);
    if (record.reason) head.append(el('span', record.status === 'blocked' || record.status === 'invalid' ? 'is-bad' : 'is-warn', record.reason));
    if (record.text === undefined) return node;
    const pre = el('pre', '', record.text);
    pre.tabIndex = 0;
    node.append(pre);
    if (record.truncated) {
      head.append(el('span', 'is-warn', 'Truncated: ' + num(record.text.length, 0) + ' of ' + num(record.original_chars, 0) + ' characters'));
    }
    if (record.text.length > 600 || record.text.split('\n').length > 11) {
      const toggle = el('button', 'action', 'Expand');
      toggle.type = 'button';
      toggle.setAttribute('aria-expanded', 'false');
      toggle.addEventListener('click', () => {
        const full = pre.classList.toggle('full');
        toggle.textContent = full ? 'Collapse' : 'Expand';
        toggle.setAttribute('aria-expanded', String(full));
      });
      head.append(toggle);
    }
    return node;
  }

  function eventRow(event) {
    const row = el('details', 'event');
    const status = event.status + (isNum(event.duration_s) ? ' ' + sec(event.duration_s) : '');
    const bad = /fail|error|cancel|denied|abort/i.test(event.status);
    const kind = el('span', 'kind', event.kind);
    kind.title = event.kind;
    row.append(el('summary', '', [
      el('span', 'num seq', event.seq === null ? '-' : event.seq),
      el('span', 'num when', isNum(event.time_s) ? '+' + num(event.time_s) + ' s' : '-'),
      kind, el('span', 'what muted', event.summary), el('span', 'state' + (bad ? ' is-bad' : ' muted'), status)
    ]));
    row.addEventListener('toggle', () => {
      if (!row.open || row.children.length > 1) return;
      const body = el('div', 'event-body');
      for (const payload of event.payloads) {
        const title = payload.field.replace(/_payload$/, '').replace(/_/g, ' ');
        body.append(payloadView(title.charAt(0).toUpperCase() + title.slice(1), payload));
      }
      body.append(payloadView('Event', event.detail));
      row.append(body);
    });
    return row;
  }

  function renderTrace(e) {
    const trace = e.trace;
    const events = trace ? trace.events : [];
    const node = section('Trace timeline', events.length ? events.length + ' events, timed from the first trace event' : '');
    if (trace && trace.warnings.length) {
      node.append(el('details', 'warnings', [el('summary', '', trace.warnings.length + ' trace warning(s)'),
        el('ul', '', trace.warnings.map((w) => el('li', 'wrap', w)))]));
    }
    if (!events.length) {
      node.append(el('p', 'panel blank', trace ? 'The trace has no readable events.' : 'No model trace was recorded for this episode.'));
      return node;
    }
    const panel = el('div', 'panel');
    let next = 0;
    const more = el('button', 'more');
    more.type = 'button';
    const page = () => {
      const rows = [];
      for (const event of events.slice(next, next + EVENT_PAGE)) {
        if (trace.sources.length > 1 && (!next || events[next - 1].bundle !== event.bundle)) {
          rows.push(el('p', 'payload-head mono muted wrap event', '  ' + trace.sources[event.bundle]));
        }
        rows.push(eventRow(event));
        next += 1;
      }
      more.before(...rows);
      more.textContent = 'Show ' + Math.min(EVENT_PAGE, events.length - next) + ' more events';
      more.hidden = next >= events.length;
    };
    panel.append(more);
    more.addEventListener('click', page);
    page();
    node.append(panel);
    return node;
  }

  for (const [key, name, accepts] of FILTERS) {
    const count = key === 'all' || key === 'triage' ? '' : ' ' + data.episodes.filter(accepts).length;
    const button = el('button', '', name + count);
    button.type = 'button';
    button.dataset.filter = key;
    button.addEventListener('click', () => { state.filter = key; renderList(); });
    $('filters').append(button);
  }
  for (const task of unique(data.episodes.map((e) => e.task)).sort()) {
    const option = el('option', '', task);
    option.value = task;
    $('task').append(option);
  }
  $('task').addEventListener('change', (event) => { state.task = event.target.value; renderList(); });
  $('search').addEventListener('input', (event) => { state.query = event.target.value; renderList(); });
  renderTop();
  renderList();
})();
"""

_BODY = """<header class="top">
<div class="top-row">
<div class="identity"><h1 id="run-name" class="wrap"></h1><p id="run-meta" class="meta muted wrap"></p></div>
<dl id="run-stats" class="stats"></dl>
</div>
<details id="warnings" class="warnings" hidden></details>
</header>
<div class="layout">
<nav class="sidebar" aria-label="Episodes">
<div class="controls">
<input id="search" type="search" placeholder="Search episodes" aria-label="Search episodes">
<select id="task" aria-label="Task"><option value="">All tasks</option></select>
<div id="filters" class="filters" role="group" aria-label="Quick filters"></div>
<span id="count" class="muted" role="status"></span>
</div>
<div id="episodes" class="list"></div>
</nav>
<main id="detail" class="detail"></main>
</div>
<noscript><p class="empty">This report needs JavaScript to display its episodes.</p></noscript>
"""


def _embed_json(value: Any) -> str:
    """Encode JSON so that no content can end or alter its script element."""
    text = json.dumps(
        # The bundle wraps already bounded records in a few levels of its own.
        _sanitize(value, _MAX_DEPTH + 16),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    for raw, escaped in (
        ("</", "<\\/"),
        ("<", "\\u003c"),
        (">", "\\u003e"),
        ("&", "\\u0026"),
        ("\u2028", "\\u2028"),
        ("\u2029", "\\u2029"),
    ):
        text = text.replace(raw, escaped)
    return text


def _csp_hash(source: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(source.encode()).digest()).decode() + "'"


def render_trace_viewer_html(bundle: Mapping[str, Any]) -> str:
    """Return the complete page for a bundle from :func:`load_run_bundle`."""
    # The policy admits only this script and stylesheet, and no network access.
    policy = (
        f"default-src 'none'; script-src {_csp_hash(_JS)}; style-src {_csp_hash(_CSS)}; "
        "base-uri 'none'; form-action 'none'"
    )
    return "".join(
        (
            '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n',
            f'<meta http-equiv="Content-Security-Policy" content="{policy}">\n',
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n',
            "<title>RUABench trace viewer</title>\n<style>",
            _CSS,
            "</style>\n</head>\n<body>\n",
            _BODY,
            '<script id="ruabench-trace-data" type="application/json">',
            _embed_json(bundle),
            "</script>\n<script>",
            _JS,
            "</script>\n</body>\n</html>\n",
        )
    )


def generate_trace_viewer(
    run_dir: str | Path,
    out_path: str | Path,
    max_payload_chars: int = DEFAULT_MAX_PAYLOAD_CHARS,
) -> Path:
    """Write the viewer for ``run_dir`` atomically and return its path."""
    page = render_trace_viewer_html(load_run_bundle(run_dir, max_payload_chars))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=out_path.parent, delete=False
    )
    try:
        with temporary as stream:
            stream.write(page)
        os.replace(temporary.name, out_path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return out_path


def main(argv: list[str] | None = None) -> None:
    """Write a static HTML viewer for the episodes under a run directory."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("run_dir", type=Path, help="Root of the episode run directories")
    parser.add_argument("--out", type=Path, required=True, help="Destination HTML file")
    parser.add_argument(
        "--max-payload-chars",
        type=int,
        default=DEFAULT_MAX_PAYLOAD_CHARS,
        help="Characters kept from each trace payload (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    try:
        written = generate_trace_viewer(args.run_dir, args.out, args.max_payload_chars)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(f"Wrote {written}")


if __name__ == "__main__":
    main()
