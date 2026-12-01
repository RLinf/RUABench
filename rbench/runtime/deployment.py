"""Local review deployment helpers; no task policy or remote dispatch."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from rbench.runtime.gpu_evidence import normalize_uuid, vulkan_devices
from rbench.runtime.resources import compiler_environment, temporary_paths

ROOT = Path(__file__).resolve().parents[2]


def idle_gpu(gpu, max_used_mib):
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,uuid",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=20)
    rows = list(csv.reader(result.stdout.splitlines()))
    row = next((r for r in rows if r[0].strip() == str(gpu)), None)
    if row is None or int(row[2]) > max_used_mib or int(row[4]) > 5:
        raise RuntimeError(
            f"selected GPU {gpu} is absent or busy; no jobs launched: {result.stdout}"
        )
    processes = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    if any(p and p[0].strip() == row[5].strip() for p in csv.reader(processes.stdout.splitlines())):
        raise RuntimeError(
            f"selected GPU has an existing compute process; no jobs launched: {processes.stdout}"
        )
    return result.stdout + "\nCompute applications:\n" + processes.stdout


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
        graphics = Path(graphics).resolve()
        libs = [
            graphics / ".cache/system-libs/root/usr/lib/x86_64-linux-gnu",
            graphics / ".cache/nvidia-535.179/extracted",
        ]
        icd = graphics / ".cache/nvidia-535.179/nvidia_icd.local.json"
        egl = graphics / ".cache/nvidia-535.179/egl_nvidia.local.json"
        for path in (*libs, icd, egl):
            if not path.exists():
                raise FileNotFoundError(f"explicit graphics override is incomplete: {path}")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(map(str, libs)) + (
            os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
        )
        env["VK_ICD_FILENAMES"] = str(icd)
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(egl)
    return env


def fingerprint(root):
    result = {}
    for directory in ("rbench", "scripts"):
        for path in sorted((root / directory).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                result[path.relative_to(root).as_posix()] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
    for name in ("pyproject.toml",):
        result[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    return result


def freeze_sources(source, target):
    before = fingerprint(source)
    target.mkdir()
    for name in ("rbench", "scripts"):
        shutil.copytree(
            source / name, target / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
    shutil.copy2(source / "pyproject.toml", target / "pyproject.toml")
    (target / "assets").symlink_to((source / "assets").resolve(), target_is_directory=True)
    if fingerprint(source) != before or fingerprint(target) != before:
        raise RuntimeError("source changed while freezing; no GPU job allowed")
    return before


def physical_assignment(gpu, gpu_text, vk_text):
    rows = list(csv.reader(gpu_text.splitlines()))
    row = next((r for r in rows if int(r[0]) == gpu), None)
    if row is None:
        raise ValueError(f"physical GPU {gpu} is missing")
    identity = normalize_uuid(row[1].strip())
    devices = vulkan_devices(vk_text)
    matches = [i for i, u in devices.items() if u == identity]
    if len(matches) != 1:
        raise ValueError(f"physical UUID has no unique Vulkan match: {identity}")
    return {
        "physical_index": gpu,
        "physical_uuid": row[1].strip(),
        "name": row[2].strip(),
        "vulkan_index": matches[0],
        "vulkan_devices": devices,
        "cuda_logical_device": "cuda:0",
    }


def require_no_graphics_process(gpu):
    result = subprocess.run(
        ["nvidia-smi", "pmon", "-i", str(gpu), "-c", "1"],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    rows = [
        line.split()
        for line in result.stdout.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not rows or any(len(r) < 2 or r[0] != str(gpu) or r[1] != "-" for r in rows):
        raise RuntimeError(f"GPU {gpu} process guard busy/unavailable: {result.stdout}")
    return result.stdout


def gpu_lease_root():
    root = Path(
        os.environ.get("RBENCH_GPU_LEASE_DIR", Path(tempfile.gettempdir()) / "rbench-gpu-leases")
    )
    root.mkdir(parents=True, exist_ok=True)
    return root


def vulkan_probe(graphics=None):
    if graphics is not None:
        path = Path(graphics) / ".cache/system-libs/root/usr/bin/vulkaninfo"
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path)
    path = shutil.which("vulkaninfo")
    if path is None:
        raise FileNotFoundError("vulkaninfo is required; configure PATH or --graphics-root")
    return path
