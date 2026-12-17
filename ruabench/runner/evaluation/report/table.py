"""Render human-readable terminal, Markdown, and CSV tables from suite summary.json files."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ruabench.runner.evaluation.metrics.episode_metrics import write_json_atomic

TIER_ORDER: tuple[str, ...] = ("offline", "low", "medium", "realtime")
_TIER_RANK = {name: idx for idx, name in enumerate(TIER_ORDER)}


def _tier_sort_key(summary: Mapping[str, Any]) -> tuple[int, str]:
    difficulty = str((summary.get("scope") or {}).get("difficulty") or "")
    return (_TIER_RANK.get(difficulty, len(TIER_ORDER)), difficulty)


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100:.1f}%" if value is not None else "-"


def _fmt_score(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "-"


def _fmt_at(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "-"


def _fmt_sec(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "-"


def _tier_label(summary: Mapping[str, Any]) -> str:
    scope = summary.get("scope") or {}
    difficulty = str(scope.get("difficulty") or "unknown")
    mode = scope.get("mode")
    scale = scope.get("time_scale")
    if mode == "realtime" and scale is not None:
        return f"{difficulty} ({scale:g}x)"
    return difficulty


def _header_lines(summaries: Sequence[Mapping[str, Any]]) -> list[str]:
    if not summaries:
        return []
    scope = summaries[0].get("scope") or {}
    layout_cond = summaries[0].get("layout_condition") or {}
    methods = {
        str((s.get("scope") or {}).get("method"))
        for s in summaries
        if (s.get("scope") or {}).get("method")
    }
    parts: list[str] = []
    if len(methods) == 1:
        method = next(iter(methods))
        parts.append(f"Method: {method}")
        if (policy := scope.get("policy")) and policy != method:
            parts.append(f"Policy: {policy}")
    elif policy := scope.get("policy"):
        parts.append(f"Policy: {policy}")
    if embodiment := layout_cond.get("embodiment"):
        parts.append(f"Embodiment: {embodiment}")
    if checkpoint := scope.get("checkpoint"):
        parts.append(f"Checkpoint: {checkpoint}")
    return [" | ".join(parts)] if parts else []


def _tier_rows(summaries: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[list[str]]]:
    headers = [
        "Tier",
        "Valid",
        "Successes",
        "Macro SR",
        "Mean Score",
        "Mean AT-Score",
        "Incomplete",
        "Missing",
    ]
    rows: list[list[str]] = []
    for summary in summaries:
        scope = summary.get("scope") or {}
        perf = summary.get("performance") or {}
        at = summary.get("anytime_progress") or {}
        planned = int(perf.get("planned", 0))
        valid = int(perf.get("valid", 0))
        successes = int(perf.get("successes", 0))
        rows.append(
            [
                _tier_label(summary),
                f"{valid}/{planned}",
                str(successes),
                _fmt_pct(perf.get("native_sr_macro")),
                _fmt_score(perf.get("mean_score")),
                _fmt_at(at.get("mean_at_score")),
                str(int(scope.get("incomplete", 0))),
                str(int(scope.get("missing", 0))),
            ]
        )
    return headers, rows


def _task_rows(summaries: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[list[str]]]:
    task_maps: list[dict[str, Mapping[str, Any]]] = []
    all_tasks: list[str] = []
    seen: set[str] = set()
    for summary in summaries:
        mapping: dict[str, Mapping[str, Any]] = {}
        for row in summary.get("tasks") or ():
            name = str(row["task"])
            mapping[name] = row
            if name not in seen:
                seen.add(name)
                all_tasks.append(name)
        task_maps.append(mapping)
    all_tasks.sort()

    if len(summaries) == 1:
        headers = [
            "Task",
            "Valid",
            "SR",
            "Score",
            "AT-Score",
            "Run Med (s)",
            "Success Med (s)",
        ]
        rows: list[list[str]] = []
        mapping = task_maps[0]
        for task in all_tasks:
            row = mapping[task]
            score = ((row.get("task_scores") or {}).get("total") or {}).get("mean")
            at_score = (row.get("anytime_progress") or {}).get("mean_at_score")
            run_med = (row.get("run_s") or {}).get("median")
            succ_med = (row.get("success_s") or {}).get("median")
            rows.append(
                [
                    task,
                    f"{int(row.get('valid', 0))}/{int(row.get('planned', 0))}",
                    _fmt_pct(row.get("native_sr")),
                    _fmt_score(score),
                    _fmt_at(at_score),
                    _fmt_sec(run_med),
                    _fmt_sec(succ_med),
                ]
            )
        return headers, rows

    headers = ["Task"]
    tier_has_at: list[bool] = []
    for summary in summaries:
        has_at = (summary.get("anytime_progress") or {}).get("mean_at_score") is not None
        tier_has_at.append(has_at)
        suffix = "SR / Score / AT" if has_at else "SR / Score"
        headers.append(f"{_tier_label(summary)} ({suffix})")
    rows = []
    for task in all_tasks:
        line = [task]
        for has_at, mapping in zip(tier_has_at, task_maps, strict=True):
            row = mapping.get(task)
            if row is None:
                line.append("-")
                continue
            score = ((row.get("task_scores") or {}).get("total") or {}).get("mean")
            at_score = (row.get("anytime_progress") or {}).get("mean_at_score")
            sr_text = _fmt_pct(row.get("native_sr"))
            score_text = _fmt_score(score)
            if has_at:
                line.append(f"{sr_text} / {score_text} / {_fmt_at(at_score)}")
            else:
                line.append(f"{sr_text} / {score_text}")
        rows.append(line)
    return headers, rows


def _format_markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    aligns = ["---"] + ["---:" for _ in headers[1:]]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def _format_ascii_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def render_row(cells: Sequence[str]) -> str:
        parts = []
        for idx, cell in enumerate(cells):
            parts.append(cell.ljust(widths[idx]) if idx == 0 else cell.rjust(widths[idx]))
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    return [render_row(headers), sep, *(render_row(row) for row in rows)]


def render_summary_markdown(summaries: Sequence[Mapping[str, Any]]) -> str:
    ordered = sorted(summaries, key=_tier_sort_key)
    lines = ["# RUABench Evaluation Summary", ""]
    if header := _header_lines(ordered):
        lines.extend(header)
        lines.append("")
    lines.append("## Overall by Tier")
    lines.append("")
    t_headers, t_rows = _tier_rows(ordered)
    lines.extend(_format_markdown_table(t_headers, t_rows))
    k_headers, k_rows = _task_rows(ordered)
    if k_rows:
        lines.extend(["", "## Per-Task Breakdown", ""])
        lines.extend(_format_markdown_table(k_headers, k_rows))
    lines.append("")
    return "\n".join(lines)


def render_summary_terminal(
    summaries: Sequence[Mapping[str, Any]],
    *,
    md_path: Path | None = None,
    csv_path: Path | None = None,
    summary_paths: Sequence[Path] = (),
) -> str:
    ordered = sorted(summaries, key=_tier_sort_key)
    lines: list[str] = [""]
    if header := _header_lines(ordered):
        lines.extend(header)
    t_headers, t_rows = _tier_rows(ordered)
    lines.extend(_format_ascii_table(t_headers, t_rows))
    k_headers, k_rows = _task_rows(ordered)
    if k_rows:
        lines.append("")
        lines.extend(_format_ascii_table(k_headers, k_rows))
    saved: list[str] = []
    if md_path is not None:
        saved.append(f"markdown: {md_path}")
    if csv_path is not None:
        saved.append(f"csv: {csv_path}")
    for path in summary_paths:
        saved.append(f"json: {path}")
    if saved:
        lines.append("")
        lines.append("Saved reports:")
        lines.extend(f"  {item}" for item in saved)
    return "\n".join(lines)


def render_summary_csv(summaries: Sequence[Mapping[str, Any]]) -> str:
    ordered = sorted(summaries, key=_tier_sort_key)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "tier",
            "mode",
            "time_scale",
            "task",
            "planned",
            "valid",
            "successes",
            "failures",
            "unresolved",
            "infra_invalid_attempts",
            "native_sr",
            "mean_score",
            "mean_at_score",
            "run_median_s",
            "success_median_s",
        ]
    )
    for summary in ordered:
        scope = summary.get("scope") or {}
        tier = scope.get("difficulty", "")
        mode = scope.get("mode", "")
        time_scale = scope.get("time_scale", "")
        for row in sorted(summary.get("tasks") or (), key=lambda r: str(r["task"])):
            score = ((row.get("task_scores") or {}).get("total") or {}).get("mean")
            at_score = (row.get("anytime_progress") or {}).get("mean_at_score")
            run_med = (row.get("run_s") or {}).get("median")
            succ_med = (row.get("success_s") or {}).get("median")
            writer.writerow(
                [
                    tier,
                    mode,
                    time_scale,
                    row["task"],
                    row.get("planned", 0),
                    row.get("valid", 0),
                    row.get("successes", 0),
                    row.get("failures", 0),
                    row.get("unresolved", 0),
                    row.get("infra_invalid_attempts", 0),
                    "" if row.get("native_sr") is None else f"{row['native_sr']:.6f}",
                    "" if score is None else f"{score:.4f}",
                    "" if at_score is None else f"{at_score:.4f}",
                    "" if run_med is None else f"{run_med:.4f}",
                    "" if succ_med is None else f"{succ_med:.4f}",
                ]
            )
    return buf.getvalue()


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_summary_tables(
    results_root: Path,
    summary_paths: Sequence[Path],
) -> tuple[Path, Path, str]:
    """Load tier summary.json files, write summary_table.md and .csv, and return terminal text."""
    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in summary_paths:
        resolved = path.resolve()
        if resolved not in seen and resolved.is_file():
            seen.add(resolved)
            deduped.append(resolved)
    if not deduped:
        raise ValueError("no summary.json files available to format")
    loaded = [json.loads(path.read_text(encoding="utf-8")) for path in deduped]
    paired = sorted(zip(loaded, deduped, strict=True), key=lambda pair: _tier_sort_key(pair[0]))
    summaries = [pair[0] for pair in paired]
    ordered_paths = [pair[1] for pair in paired]
    md_path = results_root / "summary_table.md"
    csv_path = results_root / "summary_table.csv"
    _write_text_atomic(md_path, render_summary_markdown(summaries))
    _write_text_atomic(csv_path, render_summary_csv(summaries))
    terminal = render_summary_terminal(
        summaries,
        md_path=md_path,
        csv_path=csv_path,
        summary_paths=ordered_paths,
    )
    return md_path, csv_path, terminal


__all__ = [
    "TIER_ORDER",
    "render_summary_csv",
    "render_summary_markdown",
    "render_summary_terminal",
    "write_json_atomic",
    "write_summary_tables",
]
