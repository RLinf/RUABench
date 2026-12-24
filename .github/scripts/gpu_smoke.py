"""Run the manual C-TR-01 camera smoke test from a clean, reviewed checkout.

Activate the Isaac environment, set CUDA_VISIBLE_DEVICES to one allocated GPU
and RUABENCH_USD_ASSETS to the asset bundle (default: ./assets), then run:
    python .github/scripts/gpu_smoke.py --sha <reviewed-commit> --output outputs/smoke-01
"""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASK = "C-TR-01"
STEPS = 5


def check_checkout(sha):
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("pass the full 40-character reviewed commit SHA")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if sha != head:
        raise ValueError(f"reviewed commit differs from HEAD {head}")
    if subprocess.check_output(["git", "status", "--porcelain", "-uall"], cwd=ROOT):
        raise ValueError("checkout must be clean, including untracked files")


def check_result(report):
    """The step budget may expire before the task succeeds. Require actual GPU rendering."""
    if (
        report["schema"] != "ruabench.parallel.v2"
        or report["task_id"] != TASK
        or report["num_envs"] != 1
        or report["valid"] is not True
        or report["infrastructure_error"] is not None
        or report["cleanup_errors"] != []
    ):
        raise ValueError("invalid episode or infrastructure failure in episode/result.json")
    if report["max_env_steps"] != STEPS or report["physics_steps"] != STEPS:
        raise ValueError(f"expected {STEPS} physics steps, got {report['physics_steps']}")
    gpu = report["render_gpu_effective"]
    if (
        type(gpu) is not int
        or gpu < 0
        or gpu != report["device_roles"]["renderer"]["rtx_gpu_index"]
    ):
        raise ValueError("missing or inconsistent GPU rendering evidence")


def run(sha, output, summary):
    check_checkout(sha)
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", device):
        raise ValueError("set CUDA_VISIBLE_DEVICES to one allocated GPU index or UUID")
    assets = Path(os.environ.get("RUABENCH_USD_ASSETS") or ROOT / "assets").expanduser().resolve()
    manifest = (assets / "ASSET_VERSION.json").read_bytes()
    if json.loads(manifest)["dataset"] != "RLinf/RUABench":
        raise ValueError("unexpected asset dataset")
    summary["assets"] = str(assets)
    summary["asset_version_sha256"] = hashlib.sha256(manifest).hexdigest()
    summary["versions"] = {name: version(name) for name in ("isaacsim", "isaaclab", "torch")}
    summary["gpu_inventory"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version", "--format=csv,noheader"],
        text=True,
        timeout=30,
    ).splitlines()
    if not summary["gpu_inventory"]:
        raise ValueError("nvidia-smi found no GPUs")

    episode = output / "episode"
    cmd = [
        sys.executable,
        "-m",
        "ruabench",
        "run",
        "--task",
        TASK,
        "--steps",
        str(STEPS),
        "--camera",
        "--output",
        str(episode),
    ]
    summary["command"] = cmd
    env = dict(os.environ, RUABENCH_USD_ASSETS=str(assets))
    config = output / "config.json"
    with config.open("w") as stdout, (output / "config.log").open("w") as stderr:
        subprocess.run(
            [*cmd, "--check-config"],
            cwd=ROOT,
            env=env,
            check=True,
            stdout=stdout,
            stderr=stderr,
            timeout=120,
        )
    resolved = json.loads(config.read_text())
    if (
        resolved["task"]["id"] != TASK
        or resolved["run"]["max_env_steps"] != STEPS
        or resolved["environment"]["camera"]["enabled"] is not True
    ):
        raise ValueError("unexpected task, step budget or camera settings in config.json")

    with (output / "run.log").open("w") as log:
        subprocess.run(
            cmd, cwd=ROOT, env=env, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=1200
        )
    result = (episode / "result.json").read_bytes()
    report = json.loads(result)
    check_result(report)
    check_checkout(sha)
    summary["result_sha256"] = hashlib.sha256(result).hexdigest()
    summary["physics_steps"] = report["physics_steps"]
    summary["render_gpu_effective"] = report["render_gpu_effective"]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sha", required=True, help="Full reviewed Git commit SHA")
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New directory under outputs/ or outside the checkout",
    )
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "outputs"):
        parser.error("choose a new directory under outputs/ or outside the checkout")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        parser.error(str(error))

    summary = {
        "passed": False,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "sha": args.sha,
        "python": platform.python_version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        run(args.sha, output, summary)
        summary["passed"] = True
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ImportError,
        subprocess.SubprocessError,
    ) as error:
        summary["error"] = str(error)
        print(f"GPU smoke test failed: {error}", file=sys.stderr)
    finally:
        summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
        receipt = output / "summary.json"
        receipt.write_text(json.dumps(summary, indent=2) + "\n")
        print(receipt)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
