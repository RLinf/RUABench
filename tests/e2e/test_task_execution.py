"""Run an explicitly selected task through the public offline expert entry.

RBENCH_TEST_TASK=C-TR-01 RBENCH_TEST_SEED=0 python -m pytest tests/e2e -q
With no RBENCH_TEST_TASK, the test skips without launching Isaac.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_task_execution(tmp_path):
    task_name = os.environ.get("RBENCH_TEST_TASK")
    if not task_name:
        pytest.skip("Set RBENCH_TEST_TASK to run an Isaac episode")
    output = tmp_path / "episode"
    command = [
        sys.executable,
        "-m",
        "rbench",
        "run",
        "--task",
        task_name,
        "--seed",
        str(int(os.environ.get("RBENCH_TEST_SEED", "0"))),
        "--mode",
        "offline",
        "--expert",
        "--output",
        str(output),
    ]
    log_path = tmp_path / "run.log"
    with log_path.open("w") as log:
        completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    assert completed.returncode == 0, f"Task failed; output: {output}; log: {log_path}"
    result = json.loads((output / "result.json").read_text())
    assert result["valid"], result
    environments = result["environments"]
    assert len(environments) == result["num_envs"] > 0, result
    assert all(row["valid"] and row["outcome"] == "success" for row in environments), result
