"""Opt-in deployment GPU identity checks; imports no simulator at module load."""

import json
import os
import re
import uuid
from pathlib import Path


def normalize_uuid(value):
    if isinstance(value, bytes):
        return str(uuid.UUID(bytes=value))
    return str(uuid.UUID(str(value).removeprefix("GPU-")))


def vulkan_devices(text):
    result = {}
    for match in re.finditer(r"(?m)^GPU(\d+):\s*\n([\s\S]*?)(?=^GPU\d+:|\Z)", text):
        identity = re.search(r"deviceUUID\s*=\s*([\da-fA-F-]+)", match[2])
        if identity:
            result[int(match[1])] = normalize_uuid(identity[1])
    if not result or len(set(result.values())) != len(result):
        raise ValueError("missing/ambiguous Vulkan device UUIDs")
    return result


def kit_active_devices(text, devices):
    """Resolve the SDK's truncated Active-table UUIDs, not merely its ordinal."""
    result = {}
    for block in text.split(
        "|---------------------------------------------------------------------------------------------|"
    ):
        row = re.search(r"\|\s*(\d+)\s*\|[^\n]*\|\s*Yes:\s*\d+\s*\|", block)
        if not row:
            continue
        prefix = re.search(r"\|\s*([0-9a-fA-F]{8,})\.\.\s*\|", block)
        if not prefix:
            raise ValueError("Kit Active GPU table has no UUID prefix")
        matches = [u for u in devices.values() if u.startswith(prefix[1].lower())]
        if len(matches) != 1:
            raise ValueError("ambiguous Kit Active GPU UUID")
        result[int(row[1])] = matches[0]
    if len(result) != 1:
        raise ValueError("expected exactly one actual Active rendering GPU")
    return result


def assignment():
    path = os.environ.get("RBENCH_GPU_ASSIGNMENT")
    return json.loads(Path(path).read_text()) if path else None


def render_gpu_index(physical):
    assigned = assignment()
    if assigned is None:
        return physical
    if assigned["physical_index"] != physical:
        raise ValueError("GPU assignment/physical request mismatch")
    return assigned["vulkan_index"]


def cuda_identity(torch, device):
    assigned = assignment()
    if assigned is None:
        return None
    if Path(assigned["source_root"]).resolve() != Path(__file__).resolve().parents[2]:
        raise RuntimeError("GPU worker imported code outside the frozen source root")
    expected = normalize_uuid(assigned["physical_uuid"])
    actual = normalize_uuid(torch.cuda.get_device_properties(device).uuid)
    if actual != expected or torch.cuda.current_device() != 0:
        raise RuntimeError(f"CUDA identity mismatch: expected {expected}, actual {actual}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(assigned["physical_index"]):
        raise RuntimeError("CUDA_VISIBLE_DEVICES changed after assignment")
    return {"device": str(device), "uuid": actual, "pid": os.getpid()}


def record_runtime_gpu(output, config, *, kit_log=None):
    assigned = assignment()
    if assigned is None:
        return
    import carb.settings
    import torch

    record = {"assignment": assigned, "verified": False}
    path = Path(output) / "gpu-runtime.json"
    try:
        record["cuda"] = cuda_identity(torch, "cuda:0")
        record["planner_device_requested"] = config.robot.motion.device
        if config.robot.motion.device != "cuda:0":
            raise RuntimeError("masked planner must request logical cuda:0")
        active = carb.settings.get_settings().get("/renderer/activeGpu")
        record["renderer_active_setting"] = active
        log = Path(kit_log) if kit_log is not None else Path(os.environ["RBENCH_GPU_LOG"])
        record["kit_log"] = str(log)
        record["kit_active"] = kit_active_devices(
            log.read_text(errors="replace"),
            {int(k): v for k, v in assigned["vulkan_devices"].items()},
        )
        if active != assigned["vulkan_index"] or set(record["kit_active"].values()) != {
            normalize_uuid(assigned["physical_uuid"])
        }:
            raise RuntimeError("actual Vulkan/Kit rendering GPU mismatches assignment")
        record["verified"] = True
    except BaseException as error:
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        path.write_text(json.dumps(record, indent=2) + "\n")
