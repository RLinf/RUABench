"""Run the installed CLI in each test's own working directory."""

import subprocess
import sys

import pytest


@pytest.fixture
def run_cli(tmp_path):
    def run(*args, expected=0):
        result = subprocess.run(
            [sys.executable, "-I", "-m", "ruabench", *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == expected, result.stderr
        return result

    return run
