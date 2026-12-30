"""Exercise the installed metrics command with local trial records."""

import json


def test_metrics_reports_missing_trials_and_rejects_duplicate_attempts(tmp_path, run_cli):
    trial = {
        "method": "vla/pi05",
        "method_kind": "vla",
        "mode": "offline",
        "task": "C-TR-01",
        "scene": "warehouse",
        "trial_id": "first",
        "seed": 42,
    }
    trials = [trial, dict(trial, trial_id="second", seed=43)]
    (tmp_path / "plan.json").write_text(json.dumps({"trials": trials}))
    record = {
        **trial,
        "schema_version": 1,
        "run_id": "original",
        "status": "success",
        "native_verdict": True,
        "timing": {"run_s": 2, "stop_s": 2, "success_s": 1, "tail_s": 0, "observed_s": 2},
    }
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "episode_metrics.json").write_text(json.dumps(record))
    run_cli("metrics", "plan.json", "runs", "summary.json")
    summary = json.loads((tmp_path / "summary.json").read_text())
    (cell,) = summary["cells"]
    assert (cell["planned"], cell["successes"], cell["unresolved"]) == (2, 1, 1)
    assert summary["methods"][0]["native_sr_macro"] is None

    retry = runs / "retry"
    retry.mkdir()
    (retry / "episode_metrics.json").write_text(json.dumps(dict(record, run_id="retry")))
    result = run_cli("metrics", "plan.json", "runs", "rejected.json", expected=2)
    assert "Multiple non-infrastructure attempts" in result.stderr
    assert not (tmp_path / "rejected.json").exists()
