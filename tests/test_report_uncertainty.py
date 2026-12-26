"""Check uncertainty estimates and the opt-in summary table formats."""

import csv
import io
import json
import math

import numpy as np
import pytest

from ruabench.runner.evaluation.metrics.anytime import calculate, verify_progress
from ruabench.runner.evaluation.metrics.episode_metrics import write_json_atomic
from ruabench.runner.evaluation.report import summary, table
from ruabench.runner.evaluation.report.trial import read_json, trial_id

TIER = {"mode": "offline", "difficulty": "offline", "time_scale": 1.0}
T95_DF1 = 12.706204736432095


def _trial(task, seed, scene="table"):
    row = {"task": task, "scene": scene, "seed": seed}
    return dict(
        row,
        trial_id=trial_id(row),
        method="baseline",
        method_kind="baseline",
        environment="ruabench",
        mode="offline",
    )


def _episode(trial, score):
    success = score == 100
    return dict(
        trial,
        schema_version=1,
        run_id=f"run-{trial['task']}-{trial['scene']}-{trial['seed']}",
        status="success" if success else "failure",
        native_verdict=success,
        task_score={"total": score, "points": {}, "weights": {}},
        timing={
            "run_s": 2,
            "stop_s": 1,
            "tail_s": 1,
            "success_s": 1 if success else None,
            "success_sim_s": 1 if success else None,
            "observed_s": 2,
            "terminal_sim_s": 1,
        },
    )


def _write_tier(root, tasks):
    """Build a tier with one progress event halfway through each measured episode."""
    rows = []
    for task, scores in tasks.items():
        for seed, score in enumerate(scores):
            trial = _trial(task, seed)
            rows.append(dict(trial, layout_id="table", sha256="test"))
            if score is None:
                continue
            metrics = _episode(trial, score)
            status = metrics["status"]
            event = dict(wall_s=1, sim_s=1, native_status=status, native_score=score, points={})
            metrics.update(
                native_task_status=status,
                budget={"max_sim_time_s": 2},
                execution={"time_scale": 1.0},
                anytime_progress=calculate([event], {}, 2, metrics["native_verdict"]),
            )
            folder = root / trial["trial_id"]
            env = folder / "environment/env_0"
            result = dict(
                valid=True,
                outcome=status,
                layout_id="table",
                seed=seed,
                mode="offline",
                difficulty={"preset": "offline"},
            )
            write_json_atomic(env / "result.json", result)
            write_json_atomic(
                env / "episodes" / metrics["run_id"] / "episode_metrics.json", metrics
            )
            receipt = {"anytime_progress_sha256": verify_progress(metrics, TIER)}
            write_json_atomic(folder / "completed.json", receipt)

    return summary.summarize_results(
        rows,
        tier_root=root,
        policy="baseline",
        tier=TIER,
        method="baseline",
        checkpoint="",
        layout_revision=None,
        asset_revision="test",
        manifest_sha256="test",
        release=None,
        factory=None,
        method_kind="baseline",
        matches_identity=lambda row, recorded: True,
    )


@pytest.mark.parametrize(
    "successes,valid,low,high",
    [
        (0, 10, 0.0, 0.277532799863),
        (10, 10, 0.722467200137, 1.0),
        (2, 42, 0.013157524909, 0.157898523970),
        (1000, 1000, 0.996173241514, 1.0),
    ],
)
def test_wilson_intervals(successes, valid, low, high):
    trials = [_trial("pick", i) for i in range(valid)]
    records = [_episode(t, 100 if t["seed"] < successes else 0) for t in trials]
    report = summary.summarize(trials, records)
    for row in (report["tasks"][0], report["cells"][0]):
        assert row["native_sr"] == successes / valid
        assert 0 <= row["native_sr_ci95_low"] <= row["native_sr"] <= row["native_sr_ci95_high"] <= 1
        assert row["native_sr_ci95_low"] == pytest.approx(low, abs=1e-12)
        assert row["native_sr_ci95_high"] == pytest.approx(high, abs=1e-12)
    if successes == 2:
        text = table.render_summary_terminal([report], include_ci=True)
        assert text.count("4.8% [1.3, 15.8]") == 2


@pytest.mark.parametrize("score", [None, 100])
def test_zero_or_one_observation(tmp_path, score):
    report = read_json(_write_tier(tmp_path, {"pick": [score]}))
    json.dumps(report, allow_nan=False)
    valid = int(score is not None)
    bounds = (pytest.approx(0.206549314377), 1.0) if valid else (None, None)
    for row in (report["cells"][0], report["tasks"][0]):
        assert row["valid"] == valid
        assert (row["native_sr_ci95_low"], row["native_sr_ci95_high"]) == bounds
        total = row["task_scores"]["total"]
        assert total["measured"] == valid
        assert total["std"] is total["se"] is total["ci95_low"] is total["ci95_high"] is None
    perf, method = report["performance"], report["methods"][0]
    for row in (perf, method):
        assert row["min_valid_per_task"] == row["max_valid_per_task"] == valid
        assert row["native_sr_pooled"] == (1.0 if valid else None)
        assert (row["native_sr_pooled_ci95_low"], row["native_sr_pooled_ci95_high"]) == bounds
        assert row["native_sr_macro_se"] is None
        assert row["native_sr_macro_ci95_low"] is row["native_sr_macro_ci95_high"] is None
    assert perf["std_score"] is perf["score_ci95_low"] is perf["score_ci95_high"] is None
    for row in (report, method, report["cells"][0], report["tasks"][0]):
        at = row["anytime_progress"]
        assert at["scored"] == valid
        assert at["std_at_score"] is at["at_score_ci95_low"] is at["at_score_ci95_high"] is None
    assert report["high_variance_tasks"] == method["high_variance_tasks"] == []


def test_score_components_use_measured_sample_size():
    trials = [_trial("pick", i) for i in range(3)]
    records = [_episode(t, score) for t, score in zip(trials, [0, 20, None], strict=True)]
    for record, value in zip(records[:2], [0, 1], strict=True):
        record["task_score"].update(
            points={"lift": 18 * value},
            completion_adjustment=2 * value,
            current_checks={"lift": bool(value)},
            checks={"lift": bool(value)},
        )
    report = summary.summarize(trials, records)
    json.dumps(report, allow_nan=False)
    scores = report["tasks"][0]["task_scores"]
    for stats, average in [
        (scores["total"], 10),
        (scores["points"]["lift"], 9),
        (scores["completion_adjustment"], 1),
    ]:
        assert (stats["measured"], stats["missing"]) == (2, 1)
        assert stats["mean"] == average
        assert stats["std"] == pytest.approx(average * math.sqrt(2))
        assert stats["se"] == pytest.approx(average)
        assert stats["ci95_low"] == pytest.approx(average * (1 - T95_DF1))
        assert stats["ci95_high"] == pytest.approx(average * (1 + T95_DF1))
    for key in ("checks", "current_checks"):
        stats = scores[key]["lift"]
        assert (stats["measured"], stats["missing"]) == (2, 1)
        assert stats["mean"] == 0.5
        assert stats["std"] == pytest.approx(math.sqrt(0.5))
        assert stats["se"] == pytest.approx(0.5)
        assert stats["ci95_low"] == pytest.approx(0.094531205734, abs=1e-12)
        assert stats["ci95_high"] == pytest.approx(0.905468794266, abs=1e-12)


def test_finite_json_with_numpy_scalars_and_large_durations():
    trials = [dict(_trial("pick", i), method_kind="agent", method="agent") for i in range(2)]
    records = [_episode(t, 20) for t in trials]
    for record in records:
        record["timing"].update(run_s=1e308, tail_s=None, observed_s=1e308)
        record["task_score"].update(
            total=np.int64(20),
            points={"lift": np.float32(20)},
            weights={"lift": np.int64(20)},
            checks={"lift": np.bool_(True)},
        )
        record["token_ledger"] = {
            "coverage": "complete",
            "entries": [{"input_tokens": np.int64(5), "output_tokens": np.int64(2)}],
        }
    report = summary.summarize(trials, records)
    json.dumps(report, allow_nan=False)
    task = report["tasks"][0]
    assert task["run_s"]["median"] == task["run_s"]["p90"] == 1e308
    total = task["task_scores"]["total"]
    assert total["std"] == total["se"] == 0.0
    assert total["ci95_low"] is total["ci95_high"] is None
    check = task["task_scores"]["checks"]["lift"]
    assert check["std"] == check["se"] == 0.0
    assert check["ci95_low"] == pytest.approx(0.342380227507, abs=1e-12)
    assert check["ci95_high"] == 1.0


def test_uneven_task_coverage_and_variance(tmp_path):
    tasks = {"a": [100], "b": [100] * 7 + [80] * 8, "c": [0, 100]}
    report = read_json(_write_tier(tmp_path, tasks))
    json.dumps(report, allow_nan=False)
    method = report["methods"][0]
    for row in (method, report["performance"]):
        assert (row["min_valid_per_task"], row["max_valid_per_task"]) == (1, 15)
        assert row["native_sr_pooled"] == 9 / 18
        assert row["native_sr_pooled_ci95_low"] == pytest.approx(0.290310215052)
        assert row["native_sr_pooled_ci95_high"] == pytest.approx(0.709689784948)
        assert row["native_sr_macro"] == pytest.approx((1 + 7 / 15 + 0.5) / 3)
        assert row["native_sr_macro_se"] == pytest.approx(0.172490829958)
        assert row["native_sr_macro_ci95_low"] == 0.0
        assert row["native_sr_macro_ci95_high"] == 1.0
    ranked = report["high_variance_tasks"]
    assert ranked == method["high_variance_tasks"]
    assert [r["task"] for r in ranked] == ["c", "b"]
    assert ranked[0]["score_std"] == pytest.approx(math.sqrt(5000))
    assert ranked[0]["sr_variance"] == 0.25
    assert ranked[1]["sr_variance"] == pytest.approx(7 * 8 / 15**2)
    assert ranked[1]["measured"] == 15
    at = report["tasks"][2]["anytime_progress"]
    assert at["std_at_score"] == pytest.approx(math.sqrt(1250))
    assert at["at_score_ci95_low"] == pytest.approx(25 - T95_DF1 * 25)
    assert at["at_score_ci95_high"] == pytest.approx(25 + T95_DF1 * 25)


def test_macro_interval_uses_task_count(tmp_path):
    tasks = {"a": [100, 100, 0, 0, 0], "b": [100, 0], "c": [100, 100, 100, 0, 0]}
    report = read_json(_write_tier(tmp_path, tasks))
    # Task rates of 0.4, 0.5 and 0.6 give two degrees of freedom across 12 rollouts.
    for row in (report["methods"][0], report["performance"]):
        assert row["native_sr_macro"] == 0.5
        assert row["native_sr_macro_se"] == pytest.approx(0.1 / math.sqrt(3))
        assert row["native_sr_macro_ci95_low"] == pytest.approx(0.251586228828, abs=1e-10)
        assert row["native_sr_macro_ci95_high"] == pytest.approx(0.748413771172, abs=1e-10)


@pytest.mark.parametrize("scores,rate", [([100, 100], 1.0), ([100, 0], 0.5)])
def test_equal_task_rates_omit_macro_interval(tmp_path, scores, rate):
    report = read_json(_write_tier(tmp_path, {"a": scores, "b": scores * 2}))
    for row in (report["methods"][0], report["performance"]):
        assert row["native_sr_macro"] == rate
        assert row["native_sr_macro_se"] == 0.0
        assert row["native_sr_macro_ci95_low"] is row["native_sr_macro_ci95_high"] is None
        assert row["native_sr_pooled_ci95_low"] < rate
    for render in (table.render_summary_terminal, table.render_summary_markdown):
        text = render([report], include_ci=True)
        assert f"{rate:.1%} ± 0.0%" in text
        assert f"{rate:.1%} ± 0.0% [" not in text


def test_macro_weights_scenes_equally_and_requires_complete_tasks():
    trials = [_trial("a", 0, "shelf"), *[_trial("a", i) for i in range(3)], _trial("b", 0)]
    records = [_episode(t, score) for t, score in zip(trials, [100, 0, 0, 0, 100], strict=True)]
    report = summary.summarize(trials, records)
    method = report["methods"][0]
    assert report["tasks"][0]["native_sr"] == 0.25
    assert method["native_sr_pooled"] == 0.4
    assert method["native_sr_macro"] == 0.75
    assert method["native_sr_macro_se"] == pytest.approx(0.25)
    assert method["native_sr_macro_ci95_high"] == 1.0

    partial = summary.summarize(trials, records[:-1])["methods"][0]
    assert partial["min_valid_per_task"] == 0
    assert partial["max_valid_per_task"] == 4
    assert partial["native_sr_pooled"] == 0.25
    assert partial["native_sr_pooled_ci95_low"] == pytest.approx(0.04558726081)
    assert partial["native_sr_macro"] is partial["native_sr_macro_se"] is None
    assert partial["native_sr_macro_ci95_low"] is partial["native_sr_macro_ci95_high"] is None


def test_default_tables_are_unchanged(tmp_path):
    reports = [read_json(_write_tier(tmp_path, {"pick": [100, 20]}))]
    terminal = """
Method: baseline
Tier    | Valid | Successes | Macro SR | Mean Score | Mean AT-Score | Incomplete | Missing
--------+-------+-----------+----------+------------+---------------+------------+--------
offline |   2/2 |         1 |    50.0% |       60.0 |          30.0 |          0 |       0

Task | Valid |    SR | Score | AT-Score | Run Med (s) | Success Med (s)
-----+-------+-------+-------+----------+-------------+----------------
pick |   2/2 | 50.0% |  60.0 |     30.0 |         2.0 |             1.0"""
    markdown = """# RUABench Evaluation Summary

Method: baseline

## Overall by Tier

| Tier | Valid | Successes | Macro SR | Mean Score | Mean AT-Score | Incomplete | Missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| offline | 2/2 | 1 | 50.0% | 60.0 | 30.0 | 0 | 0 |

## Per-Task Breakdown

| Task | Valid | SR | Score | AT-Score | Run Med (s) | Success Med (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pick | 2/2 | 50.0% | 60.0 | 30.0 | 2.0 | 1.0 |
"""
    csv_text = (
        "tier,mode,time_scale,task,planned,valid,successes,failures,unresolved,"
        "infra_invalid_attempts,native_sr,mean_score,mean_at_score,run_median_s,success_median_s\n"
        "offline,offline,1.0,pick,2,2,1,1,0,0,0.500000,60.0000,30.0000,2.0000,1.0000\n"
    )
    for render, expected in [
        (table.render_summary_terminal, terminal),
        (table.render_summary_markdown, markdown),
        (table.render_summary_csv, csv_text),
    ]:
        assert render(reports) == render(reports, include_ci=False) == expected


def test_opt_in_tables_and_files(tmp_path):
    path = _write_tier(tmp_path, {"pick": [100, 20], "place": [100]})
    reports = [read_json(path)]
    md, csv_path, terminal = table.write_summary_tables(tmp_path, [path, path], include_ci=True)
    markdown = md.read_text(encoding="utf-8")
    assert markdown == table.render_summary_markdown(reports, include_ci=True)
    assert terminal.startswith(table.render_summary_terminal(reports, include_ci=True))
    for text in (terminal, markdown):
        assert "95% confidence intervals" in text
        assert "For Macro SR, n is the number of tasks" in text
        assert "variation between tasks" in text
        assert "Min/Max n" in text and "1/2" in text
        assert "Pooled SR" in text and "66.7% [20.8, 93.9]" in text
        assert "75.0% ± 25.0% [0.0, 100.0]" in text
        assert "50.0% [9.5, 90.5]" in text
        assert "60.0 ± 40.0" in text and "30.0 ± 20.0" in text

    csv_text = csv_path.read_text(encoding="utf-8")
    assert csv_text == table.render_summary_csv(reports, include_ci=True)
    assert csv_text.startswith(table.render_summary_csv(reports).splitlines()[0] + ",")
    pick, place = csv.DictReader(io.StringIO(csv_text))
    assert (pick["native_sr_ci95_low"], pick["native_sr_ci95_high"]) == ("0.094531", "0.905469")
    assert (pick["score_std"], pick["at_score_std"]) == ("56.5685", "28.2843")
    assert (pick["score_ci95_low"], pick["at_score_ci95_high"]) == ("-448.2482", "284.1241")
    assert (pick["min_valid_per_task"], pick["max_valid_per_task"]) == ("1", "2")
    assert pick["native_sr_macro_se"] == "0.250000"
    assert place["score_std"] == place["at_score_ci95_high"] == ""


def test_table_cli(tmp_path, capsys):
    first = _write_tier(tmp_path, {"pick": [100, 20]})
    report = read_json(first)
    table.main([str(first)])
    assert capsys.readouterr().out == table.render_summary_terminal([report]) + "\n"
    alias = tmp_path / "alias.json"
    alias.symlink_to(first)
    second = tmp_path / "low.json"
    low = {**report, "scope": {"difficulty": "low", "mode": "realtime", "time_scale": 0.5}}
    write_json_atomic(second, low)
    for fmt, render in [
        ("terminal", table.render_summary_terminal),
        ("markdown", table.render_summary_markdown),
        ("csv", table.render_summary_csv),
    ]:
        table.main(["--ci", "--format", fmt, str(second), str(first), str(alias), str(second)])
        output = capsys.readouterr().out
        assert output == render([report, low], include_ci=True).rstrip("\n") + "\n"
        if fmt != "csv":
            assert "50.0% [9.5, 90.5] / 60.0 ± 40.0 / 30.0 ± 20.0" in output
    with pytest.raises(SystemExit) as exit_info:
        table.main(["--help"])
    assert exit_info.value.code == 0
    assert "95%" in capsys.readouterr().out


@pytest.mark.parametrize(
    "contents",
    [None, "{", "[]", '{"scope": "offline"}'],
    ids=["missing-file", "invalid-json", "non-object-root", "malformed-scope"],
)
def test_table_cli_input_errors(tmp_path, capsys, contents):
    path = tmp_path / "summary.json"
    if contents is not None:
        path.write_text(contents, encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        table.main([str(path)])
    assert exit_info.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "error:" in output.err
    assert "Traceback" not in output.err
