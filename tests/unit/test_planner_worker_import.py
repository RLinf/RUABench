"""A planner subprocess must use its parent package, not another checkout in cwd."""

import subprocess
import sys

import pytest

from rbench.motion.curobo import ProcessIK, ProcessPlanner


@pytest.mark.parametrize("transport", [ProcessPlanner, ProcessIK])
def test_worker_cannot_be_shadowed_by_another_checkout(tmp_path, monkeypatch, transport):
    checkout = tmp_path / "other-checkout"
    package = checkout / "rbench"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('raise RuntimeError("WRONG_CHECKOUT")\n')
    monkeypatch.chdir(checkout)
    monkeypatch.delenv("RBENCH_PLANNER_TRACE", raising=False)
    monkeypatch.delenv("RBENCH_PLANNER_GPU_ASSIGNMENT", raising=False)
    monkeypatch.delenv("RBENCH_GPU_ASSIGNMENT", raising=False)
    output = tmp_path / "output"
    output.mkdir()
    native_popen = subprocess.Popen

    class WorkerChecked(Exception):
        pass

    def check_import(command, **kwargs):
        # An empty protocol stream imports the actual worker module but does
        # not initialize CUDA, so this regression runs on CPU-only machines.
        with native_popen(
            command,
            env=kwargs["env"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as worker:
            stdout, stderr = worker.communicate(timeout=20)
            assert worker.returncode == 0, (stdout, stderr)
            assert "RBENCH_COMPILER_ENV" in stderr
            assert "WRONG_CHECKOUT" not in stderr
        raise WorkerChecked

    monkeypatch.setattr(subprocess, "Popen", check_import)
    planner = transport(
        {"python": sys.executable, "cache_dir": None, "device": "cuda:0"},
        {},
        output,
    )
    try:
        with pytest.raises(WorkerChecked):
            planner.start(current=[])
    finally:
        if planner.log is not None:
            planner.log.close()
