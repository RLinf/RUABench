"""Exercise installed evaluation entry points without a simulator or policy service."""

import hashlib
import json
from pathlib import Path

import pytest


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


def test_suite_plans_disjoint_ordered_shards(tmp_path, suite, run_cli):
    outputs = []
    for shard, expected in enumerate([["0.json", "2.json"], ["1.json"]]):
        result = run_cli(*PLAN, "--shards", "2", "--shard", str(shard), "--speeds", "realtime")
        commands = json.loads(result.stdout)
        assert [Path(cmd[cmd.index("--layout") + 1]) for cmd in commands] == [
            suite / filename for filename in expected
        ]
        for cmd in commands:
            assert cmd[cmd.index("--difficulty") + 1] == "realtime"
            outputs.append(cmd[cmd.index("--output") + 1])
    assert len(set(outputs)) == 3
    assert not (tmp_path / "runs").exists()


def test_suite_rejects_changed_layout(tmp_path, suite, run_cli):
    # Keep the metadata identical but invalidate the manifest's byte digest.
    with (suite / "0.json").open("a") as layout:
        layout.write("\n")
    result = run_cli(*PLAN, expected=2)
    assert "layout identity mismatch" in result.stderr
    assert not (tmp_path / "runs").exists()
