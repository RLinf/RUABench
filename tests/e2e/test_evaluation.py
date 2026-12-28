"""Exercise installed evaluation entry points without a simulator or policy service."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest


def _cli(cwd, *args, expected=0):
    result = subprocess.run(
        [sys.executable, "-I", "-m", "ruabench", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == expected, result.stderr
    return result


@pytest.fixture
def suite(tmp_path, monkeypatch):
    # Use the packaged policy contract even on a configured developer machine.
    monkeypatch.delenv("RUABENCH_PI05_CONTRACT", raising=False)
    monkeypatch.delenv("RUABENCH_PI05_ENDPOINT", raising=False)
    root = tmp_path / "layouts"
    robot = root / "panda_gripper"
    robot.mkdir(parents=True)
    (root / "version.json").write_text("{}")
    trials = []
    # Only the frozen identity and camera protocol are needed for planning.
    for index in (2, 0, 1):
        layout = {
            "schema": "eval_layout.v2",
            "embodiment": robot.name,
            "task_id": "C-TR-01",
            "scene": "warehouse",
            "source_seed": 42 + index,
            "layout_id": f"trial-{index}",
            "protocol": {"physics_hz": 200, "camera_hz": 20},
        }
        path = robot / f"{index}.json"
        path.write_text(json.dumps(layout))
        trials.append(
            {
                "path": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "layout_index": index,
                "layout_id": layout["layout_id"],
                "task": layout["task_id"],
                "scene": layout["scene"],
                "seed": layout["source_seed"],
            }
        )
    table = {"schema": "layout-table.v1", "embodiment": robot.name, "trials": trials}
    (robot / "manifest.json").write_text(json.dumps(table))
    return robot


PLAN = ("eval", "vla", "pi05", "--suite", "layouts", "--output", "runs", "--dry-run")


def test_suite_plans_disjoint_ordered_shards(tmp_path, suite):
    outputs = []
    for shard, expected in enumerate([["0.json", "2.json"], ["1.json"]]):
        result = _cli(
            tmp_path, *PLAN, "--shards", "2", "--shard", str(shard), "--speeds", "realtime"
        )
        commands = json.loads(result.stdout)
        assert [Path(cmd[cmd.index("--layout") + 1]) for cmd in commands] == [
            suite / filename for filename in expected
        ]
        for cmd in commands:
            assert cmd[cmd.index("--difficulty") + 1] == "realtime"
            outputs.append(cmd[cmd.index("--output") + 1])
    assert len(set(outputs)) == 3
    assert not (tmp_path / "runs").exists()


def test_suite_rejects_changed_layout(tmp_path, suite):
    # Keep the metadata identical but invalidate the manifest's byte digest.
    with (suite / "0.json").open("a") as layout:
        layout.write("\n")
    result = _cli(tmp_path, *PLAN, expected=2)
    assert "layout identity mismatch" in result.stderr
    assert not (tmp_path / "runs").exists()


def test_metrics_reports_missing_trials_and_rejects_duplicate_attempts(tmp_path):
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
    _cli(tmp_path, "metrics", "plan.json", "runs", "summary.json")
    summary = json.loads((tmp_path / "summary.json").read_text())
    (cell,) = summary["cells"]
    assert (cell["planned"], cell["successes"], cell["unresolved"]) == (2, 1, 1)
    assert summary["methods"][0]["native_sr_macro"] is None

    retry = runs / "retry"
    retry.mkdir()
    (retry / "episode_metrics.json").write_text(json.dumps(dict(record, run_id="retry")))
    result = _cli(tmp_path, "metrics", "plan.json", "runs", "rejected.json", expected=2)
    assert "Multiple non-infrastructure attempts" in result.stderr
    assert not (tmp_path / "rejected.json").exists()
