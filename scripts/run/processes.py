"""CPU/GPU allocation, subprocess isolation and recorded-run helpers."""

import hashlib
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

from rbench.runtime.deployment import (
    idle_gpu as idle_gpu,
)
from rbench.runtime.deployment import (
    physical_assignment as physical_assignment,
)
from rbench.runtime.deployment import (
    require_no_graphics_process as require_no_graphics_process,
)
from rbench.runtime.resources import compiler_environment, temporary_paths

ROOT = Path(__file__).resolve().parents[2]


def environment(output, graphics, gpu, threads):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["RBENCH_VIDEO_RECOVERY"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "PXR_WORK_THREAD_LIMIT",
        "RBENCH_CPU_THREADS",
    ):
        env[name] = str(threads)
    for name, relative in {
        "XDG_CACHE_HOME": "cache/xdg",
        "XDG_CONFIG_HOME": "cache/config",
        "XDG_DATA_HOME": "cache/data",
        "WARP_CACHE_PATH": "cache/warp",
        "TORCH_EXTENSIONS_DIR": "cache/torch",
        "CUDA_CACHE_PATH": "cache/cuda",
        "RBENCH_TEXTURE_CACHE": "cache/textures",
        "RBENCH_KIT_ROOT": "cache/kit",
        "PIP_CACHE_DIR": "cache/pip",
    }.items():
        path = output / relative
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env = compiler_environment(env)
    (output / "temporary-environment.json").write_text(
        json.dumps(temporary_paths(env), indent=2) + "\n"
    )
    env["PYTHONPATH"] = str(ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env["RBENCH_USD_ASSETS"] = str(ROOT / "assets")
    if graphics is not None:
        libs = [
            graphics / ".cache/system-libs/root/usr/lib/x86_64-linux-gnu",
            graphics / ".cache/nvidia-535.179/extracted",
        ]
        env["LD_LIBRARY_PATH"] = ":".join(map(str, libs)) + (
            ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
        )
        env["VK_ICD_FILENAMES"] = str(graphics / ".cache/nvidia-535.179/nvidia_icd.local.json")
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(
            graphics / ".cache/nvidia-535.179/egl_nvidia.local.json"
        )
    return env


def run_job(command, log_path, env, timeout):
    """Own and terminate only the subprocess group created for this job."""
    with log_path.open("x") as log:
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            return process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            if isinstance(error, KeyboardInterrupt):
                raise
            return 124
        finally:
            stop_job(process)


def cpu_budget(requested=None):
    cpus = sorted(os.sched_getaffinity(0))
    limits = [("affinity", len(cpus))]
    # Account for all visible v2 ancestors, not only the leaf cgroup.
    group = next(
        (
            line.split(":", 2)[2]
            for line in Path("/proc/self/cgroup").read_text().splitlines()
            if line.startswith("0::")
        ),
        "/",
    )
    base = Path("/sys/fs/cgroup")
    leaf = base / group.lstrip("/")
    for parent in (leaf, *leaf.parents):
        if parent != base and base not in parent.parents:
            continue
        path = parent / "cpu.max"
        if path.is_file():
            quota, period = path.read_text().split()
            if quota != "max":
                limits.append((str(path), float(quota) / float(period)))
    legacy = base / "cpu"
    if (legacy / "cpu.cfs_quota_us").is_file():
        quota = int((legacy / "cpu.cfs_quota_us").read_text())
        if quota > 0:
            limits.append((str(legacy), quota / int((legacy / "cpu.cfs_period_us").read_text())))
    available = math.floor(min(value for _, value in limits))
    budget = min(available, 16) if requested is None else requested
    if not 8 <= budget <= available:
        raise ValueError(f"two jobs require CPU budget 8..{available}; requested {budget}")
    # Native/Kit, planner, and encoder pools per job plus coordinator reserve.
    threads = max(1, min(3, (budget - 2) // 6))
    return {
        "limits": limits,
        "budget": budget,
        "threads_per_pool": threads,
        "affinities": [cpus[:budget:2], cpus[1:budget:2]],
    }


def fingerprint(root):
    result = {}
    for directory in ("rbench", "scripts", "outputs/static-overlay"):
        for path in sorted((root / directory).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                result[path.relative_to(root).as_posix()] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
    for name in ("pyproject.toml",):
        result[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    return result


def stop_job(process):
    """Stop the owned session group, including children whose launcher has exited."""
    if getattr(process, "_rbench_group_stopped", False):
        return

    def group_running():
        process.poll()
        for path in Path("/proc").glob("[0-9]*/stat"):
            try:
                # comm can contain spaces or parentheses; fields after it start
                # with state, parent PID and process-group ID.
                fields = path.read_text().rsplit(") ", 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            if int(fields[2]) == process.pid and fields[0] not in {"Z", "X"}:
                return True
        return False

    for sig, timeout in ((signal.SIGINT, 40), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + timeout
        while group_running():
            if time.monotonic() >= deadline:
                break
            time.sleep(0.1)
        else:
            break
    if group_running():
        raise RuntimeError(f"owned process group {process.pid} did not stop")
    process._rbench_group_stopped = True
