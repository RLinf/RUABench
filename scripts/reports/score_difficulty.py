"""Aggregate RBench time-scale difficulty curves, S/R scores, and latency summaries."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

REPORT_SCHEMA = "rbench.difficulty_report.v1"
DEFAULT_SCALES: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0)
PRESET_SCALES: dict[str, float] = {
    "relaxed": 0.125,
    "easy": 0.25,
    "medium": 0.5,
    "realtime": 1.0,
}
PRESET_ALIASES: dict[str, str] = {
    "middle": "medium",
    "hard": "realtime",
}


def _preset_for_scale(scale: float) -> str:
    for name, value in PRESET_SCALES.items():
        if math.isclose(scale, value, rel_tol=1e-6, abs_tol=1e-9):
            return name
    return "custom"


def _parse_scale_arg(token: str) -> float:
    key = token.strip().lower()
    canonical = PRESET_ALIASES.get(key, key)
    if canonical in PRESET_SCALES:
        return PRESET_SCALES[canonical]
    if canonical in {"offline", "custom"}:
        raise argparse.ArgumentTypeError(
            f"{token!r} is not a numeric realtime scale; pass a float in (0, 1] or one of "
            "relaxed, easy, medium/middle, realtime/hard"
        )
    try:
        value = float(token)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid scale {token!r}; pass a float in (0, 1] or one of "
            "relaxed, easy, medium/middle, realtime/hard"
        ) from exc
    if not math.isfinite(value) or not 0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"scale must be finite and in (0, 1], got {token!r}")
    return value


@dataclass(frozen=True)
class EpisodeRecord:
    task_id: str
    episode_id: str | None
    seed: int | None
    timing_mode: str
    time_scale: float | None
    valid: bool
    outcome: str
    success: bool
    progress: float
    sim_time_s: float | None
    wall_time_s: float | None
    rtf: float | None
    target_rtf: float | None
    pace_ratio: float | None
    max_lag_s: float | None
    inference_mean_s: float | None
    inference_p95_s: float | None
    inference_max_s: float | None
    device: str | None
    source: str


def _validate_scales(scales: Sequence[float]) -> tuple[float, ...]:
    if not scales:
        raise ValueError("at least one time scale is required")
    cleaned: list[float] = []
    for raw in scales:
        if type(raw) not in (int, float) or not math.isfinite(raw) or not 0 < raw <= 1.0:
            raise ValueError(f"time scale must be finite and in (0, 1], got {raw!r}")
        cleaned.append(float(raw))
    ordered = tuple(sorted(cleaned))
    for prev, curr in zip(ordered, ordered[1:]):
        if math.isclose(prev, curr, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(f"duplicate time scales: {prev} and {curr}")
    return ordered


def _is_log_spaced(scales: Sequence[float], *, rel_tol: float = 1e-3) -> bool:
    if len(scales) <= 2:
        return True
    ratios = [b / a for a, b in zip(scales, scales[1:])]
    first = ratios[0]
    return all(math.isclose(r, first, rel_tol=rel_tol) for r in ratios[1:])


def _format_scale(scale: float) -> str:
    inv = 1.0 / scale
    nearest = round(inv)
    if nearest >= 2 and math.isclose(inv, nearest, rel_tol=1e-6, abs_tol=1e-9):
        return f"1/{nearest}"
    if math.isclose(scale, 1.0, rel_tol=1e-6, abs_tol=1e-9):
        return "1"
    return f"{scale:g}"


def _extract_difficulty(
    record: dict[str, Any], parent: dict[str, Any] | None = None
) -> tuple[str, float | None]:
    for source in (record, parent or {}):
        difficulty = source.get("difficulty")
        if isinstance(difficulty, dict) and difficulty.get("timing_mode") in {
            "offline",
            "realtime",
        }:
            mode = str(difficulty["timing_mode"])
            if mode == "offline":
                return "offline", None
            raw_scale = difficulty.get("time_scale", 1.0)
            return "realtime", float(1.0 if raw_scale is None else raw_scale)

    resolved_run = (
        record.get("resolved_config", {}).get("run")
        or (parent or {}).get("resolved_config", {}).get("run")
        or {}
    )
    mode = str(
        record.get("mode") or (parent or {}).get("mode") or resolved_run.get("mode") or "realtime"
    )
    if mode == "offline":
        return "offline", None
    raw_scale = record.get("target_rtf")
    if raw_scale is None and parent is not None:
        raw_scale = parent.get("target_rtf")
    if raw_scale is None:
        raw_scale = resolved_run.get("time_scale", 1.0)
    return "realtime", float(1.0 if raw_scale is None else raw_scale)


def _float_or_none(value: Any) -> float | None:
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    return None


def _episode_from_dict(
    record: dict[str, Any], source: Path, parent: dict[str, Any] | None = None
) -> EpisodeRecord | None:
    if record.get("reset_before_termination"):
        return None
    task_id = record.get("task_id") or (parent or {}).get("task_id")
    if not isinstance(task_id, str) or not task_id:
        return None
    if "outcome" not in record and "valid" not in record:
        return None
    timing_mode, time_scale = _extract_difficulty(record, parent)
    valid = bool(record.get("valid", False))
    outcome = str(record.get("outcome") or "unknown")
    success = valid and outcome == "success"
    task_result = record.get("task_result")
    score = task_result.get("score") if isinstance(task_result, dict) else None
    if type(score) in (int, float) and math.isfinite(score):
        progress = max(0.0, min(1.0, float(score) / 100.0))
    else:
        progress = 1.0 if success else 0.0
    inference = record.get("inference_s") if isinstance(record.get("inference_s"), dict) else {}
    sim_time_s = _float_or_none(record.get("sim_time_s"))
    wall_time_s = _float_or_none(record.get("wall_time_s"))
    rtf = _float_or_none(record.get("rtf"))
    if rtf is None and sim_time_s is not None and wall_time_s and wall_time_s > 0:
        rtf = sim_time_s / wall_time_s
    target_rtf = _float_or_none(record.get("target_rtf"))
    if target_rtf is None:
        target_rtf = time_scale if timing_mode == "realtime" else None
    pace_ratio = _float_or_none(record.get("pace_ratio"))
    if pace_ratio is None and rtf is not None and target_rtf:
        pace_ratio = rtf / target_rtf
    max_lag_s = _float_or_none(record.get("max_lag_s"))
    if max_lag_s is None and parent is not None:
        max_lag_s = _float_or_none(parent.get("max_lag_s"))
    device = record.get("device") or (parent or {}).get("device")
    seed = record.get("seed")
    return EpisodeRecord(
        task_id=task_id,
        episode_id=record.get("episode_id") if isinstance(record.get("episode_id"), str) else None,
        seed=seed if type(seed) is int else None,
        timing_mode=timing_mode,
        time_scale=time_scale,
        valid=valid,
        outcome=outcome,
        success=success,
        progress=progress,
        sim_time_s=sim_time_s,
        wall_time_s=wall_time_s,
        rtf=rtf,
        target_rtf=target_rtf,
        pace_ratio=pace_ratio,
        max_lag_s=max_lag_s,
        inference_mean_s=_float_or_none(inference.get("mean")),
        inference_p95_s=_float_or_none(inference.get("p95")),
        inference_max_s=_float_or_none(inference.get("max")),
        device=str(device) if device is not None else None,
        source=str(source),
    )


def _episode_from_rpent(record: dict[str, Any], source: Path) -> EpisodeRecord | None:
    task = record.get("task_desc")
    metrics = record.get("environment_metrics")
    if not isinstance(task, dict) or not isinstance(metrics, dict):
        return None
    status = metrics.get("environment_status")
    if not isinstance(status, dict) or status.get("active") is not False:
        return None
    return _episode_from_dict(
        {
            "task_id": task.get("task_id"),
            "seed": task.get("seed"),
            "mode": task.get("timing_mode"),
            "difficulty": task.get("difficulty"),
            "target_rtf": task.get("time_scale"),
            "episode_id": metrics.get("episode_id"),
            "sim_time_s": metrics.get("sim_time_s"),
            "valid": status.get("valid"),
            "outcome": status.get("outcome"),
        },
        source,
    )


def discover_result_files(paths: Sequence[Path | str]) -> list[Path]:
    """Find native and RPent reports, preferring native summaries for duplicate episodes."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        path = Path(raw).resolve()
        if path.is_file():
            if path not in seen:
                seen.add(path)
                found.append(path)
        elif path.is_dir():
            for name in ("result.json", "rbench-result.json"):
                for candidate in path.rglob(name):
                    resolved = candidate.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        found.append(resolved)
        else:
            raise FileNotFoundError(f"input path does not exist: {raw}")
    found.sort(key=lambda p: (p.name == "rbench-result.json", len(p.parts), str(p)))
    return found


def load_episodes(paths: Sequence[Path | str]) -> list[EpisodeRecord]:
    """Load and deduplicate episode records from native and RPent reports."""
    episodes: list[EpisodeRecord] = []
    seen_ids: set[str] = set()
    for path in discover_result_files(paths):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        entries = payload.get("environments")
        if isinstance(entries, list) and entries:
            candidates = [
                _episode_from_dict(item, path, parent=payload)
                for item in entries
                if isinstance(item, dict)
            ]
        elif payload.get("robot_name") == "rbench":
            candidates = [_episode_from_rpent(payload, path)]
        else:
            candidates = [_episode_from_dict(payload, path)]
        for episode in candidates:
            if episode is None:
                continue
            if episode.episode_id is not None:
                if episode.episode_id in seen_ids:
                    continue
                seen_ids.add(episode.episode_id)
            episodes.append(episode)
    return episodes


def _match_scale(value: float, scales: Sequence[float]) -> float | None:
    for target in scales:
        if math.isclose(value, target, rel_tol=1e-6, abs_tol=1e-9):
            return target
    return None


def _summarize_bucket(records: Sequence[EpisodeRecord]) -> dict[str, Any]:
    valid_records = [r for r in records if r.valid]
    invalid_records = [r for r in records if not r.valid]
    valid_count = len(valid_records)
    successes = sum(1 for r in valid_records if r.success)
    return {
        "total_episodes": len(records),
        "valid_episodes": valid_count,
        "invalid_episodes": len(invalid_records),
        "invalid_outcomes": dict(Counter(r.outcome for r in invalid_records)),
        "seeds": sorted({r.seed for r in valid_records if r.seed is not None}),
        "successes": successes,
        "sr": (successes / valid_count) if valid_count else None,
        "progress": (sum(r.progress for r in valid_records) / valid_count if valid_count else None),
    }


def _mean(values: Sequence[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def aggregate_difficulty(
    episodes: Sequence[EpisodeRecord],
    *,
    scales: Sequence[float] = DEFAULT_SCALES,
    allow_partial: bool = False,
    system_name: str | None = None,
    deployment_note: str | None = None,
) -> dict[str, Any]:
    """Compute per-task and macro-averaged difficulty curves, S, and R."""
    ladder = _validate_scales(scales)
    scale_keys = [str(s) for s in ladder]
    grouped: dict[str, dict[str, list[EpisodeRecord]]] = defaultdict(lambda: defaultdict(list))
    unmatched: list[dict[str, Any]] = []

    for ep in episodes:
        if ep.timing_mode == "offline":
            grouped[ep.task_id]["offline"].append(ep)
            continue
        matched = _match_scale(ep.time_scale if ep.time_scale is not None else 1.0, ladder)
        if matched is None:
            unmatched.append(
                {
                    "task_id": ep.task_id,
                    "episode_id": ep.episode_id,
                    "seed": ep.seed,
                    "time_scale": ep.time_scale,
                    "source": ep.source,
                }
            )
            continue
        grouped[ep.task_id][str(matched)].append(ep)

    tasks_out: dict[str, dict[str, Any]] = {}
    for task_id in sorted(grouped):
        buckets = grouped[task_id]
        offline_summary = _summarize_bucket(buckets.get("offline", ()))
        tiers = {key: _summarize_bucket(buckets.get(key, ())) for key in scale_keys}
        present_sr = [tiers[key]["sr"] for key in scale_keys if tiers[key]["sr"] is not None]
        present_prog = [
            tiers[key]["progress"] for key in scale_keys if tiers[key]["progress"] is not None
        ]
        complete_realtime = len(present_sr) == len(ladder)
        can_score = complete_realtime or (allow_partial and bool(present_sr))
        time_score_s = _mean(present_sr) if can_score else None
        prog_score_s = _mean(present_prog) if can_score else None
        sr_offline = offline_summary["sr"]
        prog_offline = offline_summary["progress"]
        retention_r = (
            time_score_s / sr_offline
            if time_score_s is not None and sr_offline is not None and sr_offline > 0
            else None
        )
        prog_retention_r = (
            prog_score_s / prog_offline
            if prog_score_s is not None and prog_offline is not None and prog_offline > 0
            else None
        )
        tasks_out[task_id] = {
            "offline": offline_summary,
            "tiers": tiers,
            "complete_realtime": complete_realtime,
            "has_offline": sr_offline is not None,
            "time_score_S": time_score_s,
            "sr_offline": sr_offline,
            "speed_retention_R": retention_r,
            "progress_time_score_S": prog_score_s,
            "progress_offline": prog_offline,
            "progress_retention_R": prog_retention_r,
        }

    per_scale: dict[str, dict[str, Any]] = {}
    for key, scale in zip(scale_keys, ladder):
        task_srs = [
            t["tiers"][key]["sr"] for t in tasks_out.values() if t["tiers"][key]["sr"] is not None
        ]
        task_progs = [
            t["tiers"][key]["progress"]
            for t in tasks_out.values()
            if t["tiers"][key]["progress"] is not None
        ]
        per_scale[key] = {
            "time_scale": scale,
            "label": _format_scale(scale),
            "tasks_covered": len(task_srs),
            "sr_macro_mean": _mean(task_srs),
            "progress_macro_mean": _mean(task_progs),
        }

    scored_tasks = [t for t in tasks_out.values() if t["time_score_S"] is not None]
    offline_tasks = [t for t in tasks_out.values() if t["sr_offline"] is not None]
    paired_tasks = [
        t
        for t in tasks_out.values()
        if t["time_score_S"] is not None and t["sr_offline"] is not None
    ]

    overall_s = _mean([t["time_score_S"] for t in scored_tasks])
    overall_offline = _mean([t["sr_offline"] for t in offline_tasks])
    paired_s = _mean([t["time_score_S"] for t in paired_tasks])
    paired_offline = _mean([t["sr_offline"] for t in paired_tasks])
    overall_r = (
        paired_s / paired_offline
        if paired_s is not None and paired_offline is not None and paired_offline > 0
        else None
    )
    per_task_r_values = [
        t["speed_retention_R"] for t in paired_tasks if t["speed_retention_R"] is not None
    ]

    overall_prog_s = _mean(
        [t["progress_time_score_S"] for t in scored_tasks if t["progress_time_score_S"] is not None]
    )
    overall_prog_offline = _mean(
        [t["progress_offline"] for t in offline_tasks if t["progress_offline"] is not None]
    )
    paired_prog_s = _mean(
        [t["progress_time_score_S"] for t in paired_tasks if t["progress_time_score_S"] is not None]
    )
    paired_prog_offline = _mean(
        [t["progress_offline"] for t in paired_tasks if t["progress_offline"] is not None]
    )
    overall_prog_r = (
        paired_prog_s / paired_prog_offline
        if paired_prog_s is not None and paired_prog_offline is not None and paired_prog_offline > 0
        else None
    )

    valid_eps = [ep for ep in episodes if ep.valid]
    invalid_eps = [ep for ep in episodes if not ep.valid]
    inf_means = [ep.inference_mean_s for ep in valid_eps if ep.inference_mean_s is not None]
    inf_p95s = [ep.inference_p95_s for ep in valid_eps if ep.inference_p95_s is not None]
    inf_maxs = [ep.inference_max_s for ep in valid_eps if ep.inference_max_s is not None]
    lags = [
        ep.max_lag_s
        for ep in valid_eps
        if ep.max_lag_s is not None and ep.timing_mode == "realtime"
    ]

    return {
        "schema": REPORT_SCHEMA,
        "system_name": system_name,
        "deployment_note": deployment_note,
        "scales": list(ladder),
        "scale_labels": [_format_scale(s) for s in ladder],
        "preset_labels": [_preset_for_scale(s) for s in ladder],
        "log_spaced": _is_log_spaced(ladder),
        "allow_partial": allow_partial,
        "episodes_loaded": len(episodes),
        "valid_episodes": len(valid_eps),
        "invalid_episodes": len(invalid_eps),
        "invalid_outcomes": dict(Counter(ep.outcome for ep in invalid_eps)),
        "unmatched_episodes": unmatched,
        "overall": {
            "tasks_total": len(tasks_out),
            "tasks_scored": len(scored_tasks),
            "tasks_with_offline": len(offline_tasks),
            "tasks_paired": len(paired_tasks),
            "time_score_S": overall_s,
            "sr_offline": overall_offline,
            "speed_retention_R": overall_r,
            "speed_retention_R_definition": "ratio_of_task_means_over_paired_tasks",
            "speed_retention_R_per_task_mean": _mean(per_task_r_values),
            "progress_time_score_S": overall_prog_s,
            "progress_offline": overall_prog_offline,
            "progress_retention_R": overall_prog_r,
            "per_scale": per_scale,
        },
        "tasks": tasks_out,
        "runtime_diagnostics": {
            "devices": sorted({ep.device for ep in episodes if ep.device}),
            "inference_mean_s": _mean(inf_means),
            "inference_p95_max_s": max(inf_p95s) if inf_p95s else None,
            "inference_max_s": max(inf_maxs) if inf_maxs else None,
            "realtime_max_lag_s": max(lags) if lags else None,
        },
    }


def _fmt_metric(value: float | None, *, multiplier: int = 1) -> str:
    return "N/A" if value is None else f"{value * multiplier:.3f}"


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact GitHub-flavored Markdown summary table."""
    lines: list[str] = []
    title = (
        f"# RBench Time-Scale Difficulty Report — {report['system_name']}"
        if report.get("system_name")
        else "# RBench Time-Scale Difficulty Report"
    )
    lines.append(title)
    lines.append("")
    if report.get("deployment_note"):
        lines.append(f"- **Deployment**: {report['deployment_note']}")
    preset_labels = report.get("preset_labels") or [_preset_for_scale(s) for s in report["scales"]]
    scales_str = ", ".join(
        f"{preset} ({lbl})" if preset != "custom" else lbl
        for preset, lbl in zip(preset_labels, report["scale_labels"])
    )
    lines.append(
        f"- **Scales**: `[{scales_str}]` "
        f"({'log-spaced' if report['log_spaced'] else 'WARNING: not log-spaced'})"
    )
    lines.append(
        f"- **Episodes**: {report['valid_episodes']} valid / {report['episodes_loaded']} total "
        f"({report['invalid_episodes']} invalid excluded)"
    )
    if report["unmatched_episodes"]:
        lines.append(
            f"- **Unmatched time scales**: {len(report['unmatched_episodes'])} episodes outside configured scales"
        )
    diag = report["runtime_diagnostics"]
    if diag["inference_mean_s"] is not None:
        lines.append(
            f"- **Inference latency**: mean={diag['inference_mean_s']:.3f}s, "
            f"max-p95={_fmt_metric(diag['inference_p95_max_s'])}s, "
            f"max={_fmt_metric(diag['inference_max_s'])}s"
        )
    lines.append("")

    overall = report["overall"]
    lines.append("## Overall Summary (Macro-Averaged Across Tasks)")
    lines.append("")
    lines.append(
        "| Metric | Offline | "
        + " | ".join(f"ρ={lbl}" for lbl in report["scale_labels"])
        + " | S | R |"
    )
    lines.append("|---|---:|" + "---:|" * len(report["scale_labels"]) + "---:|---:|")
    sr_cells = [
        _fmt_metric(overall["per_scale"][str(s)]["sr_macro_mean"]) for s in report["scales"]
    ]
    prog_cells = [
        _fmt_metric(overall["per_scale"][str(s)]["progress_macro_mean"], multiplier=100)
        for s in report["scales"]
    ]
    lines.append(
        "| Success Rate (SR) | "
        + _fmt_metric(overall["sr_offline"])
        + " | "
        + " | ".join(sr_cells)
        + f" | {_fmt_metric(overall['time_score_S'])} | {_fmt_metric(overall['speed_retention_R'])} |"
    )
    lines.append(
        "| Progress Score (/100) | "
        + _fmt_metric(overall["progress_offline"], multiplier=100)
        + " | "
        + " | ".join(prog_cells)
        + f" | {_fmt_metric(overall['progress_time_score_S'], multiplier=100)}"
        + f" | {_fmt_metric(overall['progress_retention_R'])} |"
    )
    lines.append("")

    lines.append("## Per-Task Success Rate Breakdown")
    lines.append("")
    lines.append(
        "| Task | Offline | "
        + " | ".join(f"ρ={lbl}" for lbl in report["scale_labels"])
        + " | S | R | Complete |"
    )
    lines.append("|---|---:|" + "---:|" * len(report["scale_labels"]) + "---:|---:|:---:|")
    for task_id, row in report["tasks"].items():
        cells = [_fmt_metric(row["tiers"][str(s)]["sr"]) for s in report["scales"]]
        status = "yes" if row["complete_realtime"] else "partial"
        lines.append(
            f"| `{task_id}` | {_fmt_metric(row['sr_offline'])} | "
            + " | ".join(cells)
            + f" | {_fmt_metric(row['time_score_S'])} | {_fmt_metric(row['speed_retention_R'])} | {status} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Directories or native result.json and RPent rbench-result.json files to scan",
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        type=_parse_scale_arg,
        default=list(DEFAULT_SCALES),
        help=(
            "Log-spaced realtime time scales or preset names: relaxed (0.125), easy (0.25), "
            "medium/middle (0.5), realtime/hard (1.0), or floats in (0, 1] "
            "(default: 0.125 0.25 0.5 1.0)"
        ),
    )
    parser.add_argument("--system-name", default=None, help="Optional system label for the report")
    parser.add_argument(
        "--deployment-note",
        default=None,
        help="Optional hardware/network latency configuration note",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Compute S over available scales even when a task misses some tiers",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report")
    parser.add_argument(
        "--markdown-out", type=Path, default=None, help="Write Markdown summary table"
    )
    args = parser.parse_args(argv)
    episodes = load_episodes(args.input)
    if not episodes:
        parser.error("no completed RBench episodes found in the supplied results")
    report = aggregate_difficulty(
        episodes,
        scales=args.scales,
        allow_partial=args.allow_partial,
        system_name=args.system_name,
        deployment_note=args.deployment_note,
    )
    markdown = render_markdown(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
