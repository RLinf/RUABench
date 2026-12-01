"""Isaac load/reset/step checks without video; this does not certify task success."""

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path


def batches(args):
    """Bound RTX stage lifetime so large catalogs do not retain stale renderer state."""
    from rbench.task.registry import tasks as tasks
    from scripts.build_assets.package import write_json

    names = args.tasks or sorted(tasks())
    workers = args.output / "workers"
    workers.mkdir(exist_ok=True)
    rows = []
    for start in range(0, len(names), args.batch_size):
        group = names[start : start + args.batch_size]
        folder = Path(tempfile.mkdtemp(prefix="batch-", dir=workers))
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--tasks",
            *group,
            "--steps",
            str(args.steps),
            "--seed",
            str(args.seed),
            "--output",
            str(folder),
        ]
        if args.screenshots:
            command.append("--screenshots")
        with (folder / "isaac.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        report = folder / "report.json"
        current = (
            {r["task"]: r for r in json.loads(report.read_text(encoding="utf-8"))}
            if report.exists()
            else {}
        )
        for name in group:
            row = current.get(
                name,
                {"task": name, "passed": False, "error": "Isaac exited before producing a result"},
            )
            row["process_exit"] = result.returncode
            row["log"] = (folder / "isaac.log").relative_to(args.output).as_posix()
            if result.returncode:
                row["passed"] = False
                row.setdefault("error", "Isaac subprocess did not exit cleanly")
            rows.append(row)
            if (folder / f"{name}.png").exists():
                shutil.copyfile(folder / f"{name}.png", args.output / f"{name}.png")
        write_json(args.output / "report.json", rows)
        print(
            f"USD_BATCH {len(rows)}/{len(names)}: {sum(r['passed'] for r in rows)} passed",
            flush=True,
        )
    return 0 if all(r["passed"] for r in rows) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--output", type=Path, default=Path("outputs/usd-scenes"))
    parser.add_argument("--screenshots", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if args.screenshots and not args.worker:
        return batches(args)
    from rbench.env.session import configure_warp_cache, texture_cache_kit_args

    configure_warp_cache()
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True, enable_cameras=args.screenshots, kit_args=texture_cache_kit_args()
    ).app
    from isaacsim.core.utils.stage import create_new_stage

    from rbench.env.world import IsaacWorld
    from rbench.runner import resolve_episode
    from rbench.task.registry import create_task as create_task
    from rbench.task.registry import tasks as tasks

    rows = []
    try:
        for name in args.tasks or sorted(tasks()):
            world = None
            try:
                create_new_stage()
                cfg = resolve_episode(
                    name,
                    camera=args.screenshots,
                    width=320,
                    height=240,
                    output=str((args.output / name).resolve()),
                    device="cpu",
                )
                task = create_task(name, cfg.task)
                task.sample_episode(args.seed)
                world = IsaacWorld(cfg.environment)
                world.build(task.scene_spec())
                world.reset()
                task.reset(world.reset_context(), random.Random(args.seed))
                for _ in range(args.steps):
                    world.step_physics(1 / cfg.environment.simulation.physics_hz)
                state = world.get_state()
                for entity, data in state["entities"].items():
                    if any(not math.isfinite(v) for v in data["position"]):
                        raise ValueError(f"Nonfinite position: {entity}")
                    if data["position"][2] < -1:
                        raise ValueError(f"Entity fell below scene: {entity}")
                if args.screenshots:
                    from PIL import Image

                    Image.fromarray(world.capture()).save(args.output / f"{name}.png")
                row = {
                    "seed": args.seed,
                    "task": name,
                    "passed": True,
                    "steps": args.steps,
                    "entities": len(state["entities"]),
                    "task_success": "not_tested",
                }
            except Exception:
                row = {"task": name, "passed": False, "error": traceback.format_exc()}
            finally:
                if world is not None:
                    world.close()
            rows.append(row)
            (args.output / "report.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(f"USD_CHECK {name}: {row['passed']}", flush=True)
    finally:
        app.close()
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
