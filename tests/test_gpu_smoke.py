"""Exercise the manual smoke test's guards without Isaac or a GPU."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/gpu_smoke.py"
check_result = runpy.run_path(str(SCRIPT))["check_result"]


def test_rejects_short_sha_and_never_reuses_output(tmp_path):
    output = tmp_path / "smoke"
    cmd = [sys.executable, str(SCRIPT), "--sha", "abc1234", "--output", str(output)]
    failed = subprocess.run(cmd, capture_output=True, text=True)
    assert failed.returncode != 0 and "40-character" in failed.stderr
    receipt = (output / "summary.json").read_text()
    assert json.loads(receipt)["passed"] is False
    assert not (output / "episode").exists()
    cmd[3] = "another"
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert (output / "summary.json").read_text() == receipt


def test_requires_five_actual_steps_and_a_rendered_frame():
    report = {
        "schema": "ruabench.parallel.v2",
        "task_id": "C-TR-01",
        "num_envs": 1,
        "valid": True,
        "outcome": "timeout",
        "infrastructure_error": None,
        "cleanup_errors": [],
        "max_env_steps": 5,
        "physics_steps": 5,
        "render_gpu_effective": 0,
        "device_roles": {"renderer": {"rtx_gpu_index": 0}},
    }
    check_result(report)
    for invalid in (
        {"task_id": "C-TR-02"},
        {"valid": False},
        {"infrastructure_error": "renderer crashed"},
        {"cleanup_errors": ["cleanup failed"]},
        {"physics_steps": 4},
        {"physics_steps": 6},
        {"render_gpu_effective": None},
        {"render_gpu_effective": 1},
    ):
        with pytest.raises(ValueError):
            check_result({**report, **invalid})
