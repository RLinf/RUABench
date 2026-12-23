"""Render human-readable terminal, Markdown, and CSV tables from suite summary.json files."""

from __future__ import annotations

import argparse
import csv
import io
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ruabench.runner.evaluation.metrics.episode_metrics import write_json_atomic

from .trial import read_json

TIER_ORDER: tuple[str, ...] = ("offline", "low", "medium", "realtime")
_TIER_RANK = {name: idx for idx, name in enumerate(TIER_ORDER)}
_CI_NOTE = (
    "Brackets show 95% confidence intervals. ± shows one standard error. "
    "For Macro SR, n is the number of tasks. Its uncertainty measures variation "
    "between tasks and does not estimate rollout noise on a fixed suite."
)


def _tier_sort_key(summary: Mapping[str, Any]) -> tuple[int, str]:
    difficulty = str((summary.get("scope") or {}).get("difficulty") or "")
    return (_TIER_RANK.get(difficulty, len(TIER_ORDER)), difficulty)


def _fmt_sr(data: Mapping[str, Any], key: str, include_ci: bool) -> str:
    value = data.get(key)
    if value is None:
        return "-"
    text = f"{value * 100:.1f}%"
    if include_ci:
        if (se := data.get(f"{key}_se")) is not None:
            text += f" ± {se * 100:.1f}%"
        low, high = data.get(f"{key}_ci95_low"), data.get(f"{key}_ci95_high")
        if low is not None and high is not None:
            text += f" [{low * 100:.1f}, {high * 100:.1f}]"
    return text


def _fmt_score(value: float | None, se: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.1f} ± {se:.1f}" if se is not None else f"{value:.1f}"


def _task_metrics(row: Mapping[str, Any], include_ci: bool) -> tuple[str, str, str]:
    score = (row.get("task_scores") or {}).get("total") or {}
    at = row.get("anytime_progress") or {}
    return (
        _fmt_sr(row, "native_sr", include_ci),
        _fmt_score(score.get("mean"), score.get("se") if include_ci else None),
        _fmt_score(at.get("mean_at_score"), at.get("at_score_se") if include_ci else None),
    )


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


def _performance(summary: Mapping[str, Any], include_ci: bool) -> Mapping[str, Any]:
    # A manifest summary can have method statistics without a suite performance row.
    perf = summary.get("performance") or {}
    methods = summary.get("methods") or ()
    if include_ci and not perf and len(methods) == 1:
        return methods[0]
    return perf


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


def _tier_rows(
    summaries: Sequence[Mapping[str, Any]], include_ci: bool
) -> tuple[list[str], list[list[str]]]:
    headers = [
        "Tier",
        "Valid",
        "Successes",
        *(["Min/Max n", "Pooled SR"] if include_ci else []),
        "Macro SR",
        "Mean Score",
        "Mean AT-Score",
        "Incomplete",
        "Missing",
    ]
    rows: list[list[str]] = []
    for summary in summaries:
        scope = summary.get("scope") or {}
        perf = _performance(summary, include_ci)
        at = summary.get("anytime_progress") or {}
        planned = int(perf.get("planned", 0))
        valid = int(perf.get("valid", 0))
        successes = int(perf.get("successes", 0))
        extra = []
        if include_ci:
            low, high = perf.get("min_valid_per_task"), perf.get("max_valid_per_task")
            extra.append(f"{low}/{high}" if low is not None and high is not None else "-")
            extra.append(_fmt_sr(perf, "native_sr_pooled", include_ci))
        rows.append(
            [
                _tier_label(summary),
                f"{valid}/{planned}",
                str(successes),
                *extra,
                _fmt_sr(perf, "native_sr_macro", include_ci),
                _fmt_score(perf.get("mean_score"), perf.get("score_se") if include_ci else None),
                _fmt_score(at.get("mean_at_score"), at.get("at_score_se") if include_ci else None),
                str(int(scope.get("incomplete", 0))),
                str(int(scope.get("missing", 0))),
            ]
        )
    return headers, rows


def _task_rows(
    summaries: Sequence[Mapping[str, Any]], include_ci: bool
) -> tuple[list[str], list[list[str]]]:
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
            run_med = (row.get("run_s") or {}).get("median")
            succ_med = (row.get("success_s") or {}).get("median")
            rows.append(
                [
                    task,
                    f"{int(row.get('valid', 0))}/{int(row.get('planned', 0))}",
                    *_task_metrics(row, include_ci),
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
            metrics = _task_metrics(row, include_ci)
            line.append(" / ".join(metrics if has_at else metrics[:2]))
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


def render_summary_markdown(
    summaries: Sequence[Mapping[str, Any]], *, include_ci: bool = False
) -> str:
    ordered = sorted(summaries, key=_tier_sort_key)
    lines = ["# RUABench Evaluation Summary", ""]
    if header := _header_lines(ordered):
        lines.extend(header)
        lines.append("")
    if include_ci:
        lines.extend([_CI_NOTE, ""])
    lines.append("## Overall by Tier")
    lines.append("")
    t_headers, t_rows = _tier_rows(ordered, include_ci)
    lines.extend(_format_markdown_table(t_headers, t_rows))
    k_headers, k_rows = _task_rows(ordered, include_ci)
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
    include_ci: bool = False,
) -> str:
    ordered = sorted(summaries, key=_tier_sort_key)
    lines: list[str] = [""]
    if header := _header_lines(ordered):
        lines.extend(header)
    if include_ci:
        lines.append(_CI_NOTE)
    t_headers, t_rows = _tier_rows(ordered, include_ci)
    lines.extend(_format_ascii_table(t_headers, t_rows))
    k_headers, k_rows = _task_rows(ordered, include_ci)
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


def render_summary_csv(summaries: Sequence[Mapping[str, Any]], *, include_ci: bool = False) -> str:
    ordered = sorted(summaries, key=_tier_sort_key)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    task_rates = ("native_sr_ci95_low", "native_sr_ci95_high")
    score_fields = ("std", "ci95_low", "ci95_high")
    tier_rates = (
        "native_sr_pooled",
        "native_sr_pooled_ci95_low",
        "native_sr_pooled_ci95_high",
        "native_sr_macro",
        "native_sr_macro_se",
        "native_sr_macro_ci95_low",
        "native_sr_macro_ci95_high",
    )
    counts = ("min_valid_per_task", "max_valid_per_task")
    extra_headers = [
        *task_rates,
        *(f"score_{key}" for key in score_fields),
        *(f"at_score_{key}" for key in score_fields),
        *tier_rates,
        *counts,
    ]

    def fields(data, keys, places):
        return ["" if data.get(k) is None else f"{data[k]:.{places}f}" for k in keys]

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
            *(extra_headers if include_ci else []),
        ]
    )
    for summary in ordered:
        scope = summary.get("scope") or {}
        tier = scope.get("difficulty", "")
        mode = scope.get("mode", "")
        time_scale = scope.get("time_scale", "")
        perf = _performance(summary, include_ci)
        for row in sorted(summary.get("tasks") or (), key=lambda r: str(r["task"])):
            total = (row.get("task_scores") or {}).get("total") or {}
            at = row.get("anytime_progress") or {}
            score = total.get("mean")
            at_score = at.get("mean_at_score")
            run_med = (row.get("run_s") or {}).get("median")
            succ_med = (row.get("success_s") or {}).get("median")
            extra = []
            if include_ci:
                extra = [
                    *fields(row, task_rates, 6),
                    *fields(total, score_fields, 4),
                    *fields(at, ("std_at_score", "at_score_ci95_low", "at_score_ci95_high"), 4),
                    *fields(perf, tier_rates, 6),
                    *(perf.get(k) for k in counts),
                ]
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
                    *extra,
                ]
            )
    return buf.getvalue()


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _unique_summary_paths(paths: Sequence[Path]) -> list[Path]:
    return list(dict.fromkeys(path.resolve() for path in paths))


def write_summary_tables(
    results_root: Path,
    summary_paths: Sequence[Path],
    *,
    include_ci: bool = False,
) -> tuple[Path, Path, str]:
    """Load tier summary.json files, write summary_table.md and .csv, and return terminal text."""
    deduped = [path for path in _unique_summary_paths(summary_paths) if path.is_file()]
    if not deduped:
        raise ValueError("no summary.json files available to format")
    loaded = [read_json(path) for path in deduped]
    paired = sorted(zip(loaded, deduped, strict=True), key=lambda pair: _tier_sort_key(pair[0]))
    summaries = [pair[0] for pair in paired]
    ordered_paths = [pair[1] for pair in paired]
    md_path = results_root / "summary_table.md"
    csv_path = results_root / "summary_table.csv"
    _write_text_atomic(md_path, render_summary_markdown(summaries, include_ci=include_ci))
    _write_text_atomic(csv_path, render_summary_csv(summaries, include_ci=include_ci))
    terminal = render_summary_terminal(
        summaries,
        md_path=md_path,
        csv_path=csv_path,
        summary_paths=ordered_paths,
        include_ci=include_ci,
    )
    return md_path, csv_path, terminal


def main(argv=None) -> None:
    """Print one table for the supplied tier summary files."""
    renderers = {
        "terminal": render_summary_terminal,
        "markdown": render_summary_markdown,
        "csv": render_summary_csv,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ci", action="store_true", help="show 95%% intervals and sample coverage")
    parser.add_argument("--format", choices=renderers, default="terminal")
    parser.add_argument("summaries", type=Path, nargs="+", help="tier summary JSON files")
    args = parser.parse_args(argv)
    try:
        summaries = [read_json(path) for path in _unique_summary_paths(args.summaries)]
        if not all(isinstance(summary, Mapping) for summary in summaries):
            raise ValueError("expected a JSON object in each summary file")
        text = renderers[args.format](summaries, include_ci=args.ci)
    except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(text, end="\n" if args.format == "terminal" else "")


__all__ = [
    "TIER_ORDER",
    "main",
    "render_summary_csv",
    "render_summary_markdown",
    "render_summary_terminal",
    "write_json_atomic",
    "write_summary_tables",
]


if __name__ == "__main__":
    main()
