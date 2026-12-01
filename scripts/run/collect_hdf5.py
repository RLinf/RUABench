"""Collect independent expert episodes, retaining one SDK session across seeds."""

import argparse
import json
import math
import os
import secrets
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from rbench.runtime.resources import RuntimeCacheLease

ROOT = Path(__file__).resolve().parents[2]


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_native(command, *, output, startup_timeout, shutdown_timeout=30, **options):
    """Enforce first-observation and final shutdown deadlines independently."""
    options.pop("check", None)
    started = float(options["env"].get("RBENCH_COLLECTION_STARTED_S", time.monotonic()))
    options["env"] = {**options["env"], "RBENCH_COLLECTION_STARTED_S": str(started)}
    process = subprocess.Popen(command, start_new_session=True, **options)
    progress = output.with_name(output.name + ".progress.json")
    try:
        while process.poll() is None:
            stage = {}
            if progress.exists():
                try:
                    stage = json.loads(progress.read_text())
                except (OSError, json.JSONDecodeError):
                    pass
            shutdown = stage.get("phase") == "done"
            limit = shutdown_timeout if shutdown else startup_timeout
            deadline = float(stage.get("started_s", started)) + limit
            observation = None
            if not shutdown:
                ready = Path(stage.get("episode_output", str(output))) / "readiness.json"
                if ready.is_file():
                    try:
                        observation = json.loads(ready.read_text())
                    except (OSError, json.JSONDecodeError):
                        pass
            missed = (
                observation["monotonic_s"] > deadline
                if observation is not None
                else time.monotonic() > deadline
            )
            if missed:
                reason = "shutdown_timeout" if shutdown else "startup_timeout"
                save_json(
                    output.with_name(output.name + "." + reason.replace("_", "-") + ".json"),
                    {"status": reason, "stage": stage, "limit_s": limit},
                )
                return subprocess.CompletedProcess(command, 124)
            time.sleep(0.05)
        return subprocess.CompletedProcess(command, process.returncode)
    finally:
        if process.poll() is None:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()


class CollectionWorker:
    """Own one application; each seed receives its own scene and recording."""

    def __init__(self, args, seeds, output):
        self.args, self.seeds, self.output = args, seeds, output

    @staticmethod
    def package_episode(output, report):
        """Keep native records in place; publish the dataset files without re-encoding."""
        from rbench.recording.hdf5 import EpisodeLayout
        from scripts.run.upload_hdf5 import inspect_episode

        for source, destination in (
            ("episode.hdf5", "trajectory.hdf5"),
            ("review.mp4", "videos/external.mp4"),
            ("wrist.mp4", "videos/wrist.mp4"),
        ):
            path = output / source
            if path.is_file():
                target = output / destination
                if target.exists():
                    raise FileExistsError(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.rename(target)
        eligible = report["valid"] and report["outcome"] == "success"
        try:
            metadata, _ = inspect_episode(output / "trajectory.hdf5", require_eligible=eligible)
        except (ValueError, KeyError, OSError) as error:
            if eligible:
                raise
            config = json.loads((output / "resolved_config.json").read_text())
            kind = config["environment"]["scene"]["kind"]
            metadata = {
                "schema": "rbench.hf.episode.v1",
                "task_id": config["task"]["id"],
                "scene": EpisodeLayout.scene_name(kind),
                "scene_kind": kind,
                "seed": report["seed"],
                "success": False,
                "valid": report["valid"],
                "training_eligible": False,
                "runtime_config": config,
                "result": report,
                "validation": {"passed": False, "reason": str(error)},
            }
        match = EpisodeLayout.EPISODE.fullmatch(output.name)
        metadata["episode"] = int(match[1])
        save_json(output / "metadata.json", metadata)
        report["hdf5"] = "trajectory.hdf5"
        save_json(output / "result.json", report)
        (output / "index.html").write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            "<title>Expert HDF5 episode</title><h1>Expert HDF5 episode</h1>"
            f"<p>Seed {report['seed']}; successful training episode: {eligible}.</p>"
            '<video controls width="460" src="videos/external.mp4"></video> '
            '<video controls width="460" src="videos/wrist.mp4"></video>'
            '<p><a href="trajectory.hdf5">HDF5</a> · '
            '<a href="metadata.json">Metadata</a> · <a href="result.json">Result</a></p>'
            "</html>",
            encoding="utf-8",
        )

    def episode_arguments(self, seed, output):
        command = [
            "--task",
            self.args.task,
            "--seed",
            str(seed),
            "--gpu-id",
            str(self.args.gpu_id),
            "--output",
            str(output),
            "--mode",
            "offline",
            "--camera",
            "--camera-view",
            "agent",
            "--planner-cache",
            str(self.args.planner_cache.absolute()),
        ]
        command += ["--no-expert"] if self.args.startup_only else ["--expert", "--hdf5"]
        for name in (
            "width",
            "height",
            "camera_hz",
            "steps",
            "planner_python",
            "planner_goal_timeout",
            "scene",
            "physics_hz",
            "joint_control_hz",
            "control_hz",
            "parallel_physics_threads",
            "device_config",
        ):
            value = getattr(self.args, name, None)
            if value is not None:
                command += ["--" + name.replace("_", "-"), str(value)]
        return command

    def run(self):
        from rbench.env.session import SimulationSession
        from rbench.runner import main as run_episode

        session = SimulationSession()
        episodes = []
        status = 0
        try:
            for index, seed in enumerate(self.seeds):
                paths = getattr(self.args, "episode_outputs", None)
                output = Path(paths[index]) if paths else self.output
                started = (
                    float(os.environ.get("RBENCH_COLLECTION_STARTED_S", time.monotonic()))
                    if index == 0
                    else time.monotonic()
                )
                progress = {
                    "phase": "preparing",
                    "index": index,
                    "seed": seed,
                    "started_s": started,
                    "episode_output": str(output),
                }
                save_json(self.output.with_name(self.output.name + ".progress.json"), progress)
                os.environ["RBENCH_COLLECTION_STARTED_S"] = str(started)
                command = self.episode_arguments(seed, output)
                code = run_episode(command, session=session, prepare_only=self.args.startup_only)
                ready = json.loads((output / "readiness.json").read_text())
                elapsed = ready["monotonic_s"] - started
                eligible = code == 0
                report = None
                if not self.args.startup_only:
                    report = json.loads((output / "result.json").read_text())
                    eligible = eligible and report["valid"] and report["outcome"] == "success"
                    self.package_episode(output, report)
                episodes.append(
                    {
                        "seed": seed,
                        "output": str(output),
                        "prepare_s": elapsed,
                        "preparation": "first_start" if index == 0 else "changed_seed_reset",
                        "ready": True,
                        "training_eligible": eligible and not self.args.startup_only,
                        "outcome": report["outcome"] if report is not None else "startup_probe",
                    }
                )
                status = max(status, 0 if eligible else 2)
                save_json(
                    self.output / "collection.json",
                    {
                        "startup_only": self.args.startup_only,
                        "episodes": episodes,
                        "requested_seeds": self.seeds,
                        "status": "running",
                    },
                )
        finally:
            save_json(
                self.output / "collection.json",
                {
                    "startup_only": self.args.startup_only,
                    "episodes": episodes,
                    "requested_seeds": self.seeds,
                    "status": "completed" if len(episodes) == len(self.seeds) else "incomplete",
                },
            )
            save_json(
                self.output.with_name(self.output.name + ".progress.json"),
                {"phase": "done", "started_s": time.monotonic()},
            )
            session.exit_code = status if len(episodes) == len(self.seeds) else 1
            session.close()
        return status


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="task 1")
    parser.add_argument("--scene", choices=("warehouse", "laboratory", "home"))
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--seed", type=int, help="Random seed when omitted")
    choice.add_argument(
        "--seeds", type=int, nargs="+", help="Collect these seeds in one SDK session"
    )
    parser.add_argument(
        "--episode-start", type=int, default=1, help="Minimum episode index per task and scene"
    )
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--device-config", type=Path, help="Existing device role YAML for the collected episode"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "dataset",
        help="Dataset root; append new task/scene episodes without overwriting existing attempts",
    )
    parser.add_argument("--isaac-python", default=sys.executable)
    planner = ROOT / ".venv-planner" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    parser.add_argument(
        "--planner-python",
        default=os.environ.get("RBENCH_PLANNER_PYTHON")
        or (str(planner) if planner.is_file() else None),
    )
    parser.add_argument("--planner-cache", type=Path, default=ROOT / "outputs/planner-cache")
    parser.add_argument("--cache-dir", type=Path, help="Persistent SDK cache pool")
    parser.add_argument(
        "--planner-goal-timeout", type=float, help="Offline planning wait limit in seconds"
    )
    parser.add_argument(
        "--cache-template",
        type=Path,
        help="Completed worker cache snapshot (physics/renderer); seed new private slots only",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=300,
        help="Maximum wall seconds until each seed's first valid observation",
    )
    parser.add_argument(
        "--shutdown-timeout",
        type=float,
        default=30,
        help="Maximum wall seconds for SDK exit after episode files are finalized",
    )
    parser.add_argument(
        "--startup-only",
        action="store_true",
        help="Probe offline startup/reset without an expert or training dataset",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--episode-outputs", nargs="+", help=argparse.SUPPRESS)
    parser.add_argument("--camera-hz", type=int, help="Override the shared camera frequency")
    parser.add_argument("--offline-planning-timeout", type=float)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--steps", type=int)
    for name in ("physics-hz", "joint-control-hz", "control-hz", "parallel-physics-threads"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args(argv)
    for name in ("offline_planning_timeout", "startup_timeout", "shutdown_timeout"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error("--" + name.replace("_", "-") + " must be positive and finite")
    if not args.planner_python and not args.check_config and not args.startup_only:
        parser.error(
            "Set --planner-python or RBENCH_PLANNER_PYTHON, or install .venv-planner first."
        )
    seeds = args.seeds or [secrets.randbelow(2**31) if args.seed is None else args.seed]
    if any(seed < 0 for seed in seeds):
        parser.error("Seeds must be nonnegative")
    if args.episode_start < 0:
        parser.error("Episode start must be nonnegative")
    output = args.output.absolute()
    if args.worker:
        if not args.episode_outputs or len(args.episode_outputs) != len(seeds):
            parser.error("Worker requires one reserved output directory per seed")
        return CollectionWorker(args, seeds, output).run()
    from rbench.cli import parse_episode_args
    from rbench.recording.hdf5 import EpisodeLayout

    worker = CollectionWorker(args, seeds, output)
    if args.check_config:
        for seed in seeds:
            config, _ = parse_episode_args(
                worker.episode_arguments(seed, output) + ["--check-config"]
            )
            print(json.dumps(config.as_dict(), indent=2))
        return 0
    config, _ = parse_episode_args(worker.episode_arguments(seeds[0], output) + ["--check-config"])
    outputs = [
        EpisodeLayout.reserve(
            output,
            config.task_id,
            config.environment.scene.kind,
            seed,
            start_index=args.episode_start,
        )
        for seed in seeds
    ]
    output = outputs[0]
    command = [
        args.isaac_python,
        "-m",
        "scripts.run.collect_hdf5",
        "--worker",
        "--task",
        args.task,
        "--gpu-id",
        str(args.gpu_id),
        "--output",
        str(output),
        "--planner-cache",
        str(args.planner_cache.absolute()),
        "--episode-outputs",
        *map(str, outputs),
    ]
    command += ["--seed", str(seeds[0])] if len(seeds) == 1 else ["--seeds", *map(str, seeds)]
    for name in (
        "width",
        "height",
        "camera_hz",
        "steps",
        "planner_python",
        "planner_goal_timeout",
        "scene",
        "physics_hz",
        "joint_control_hz",
        "control_hz",
        "parallel_physics_threads",
        "device_config",
    ):
        value = getattr(args, name)
        if value is not None:
            command += ["--" + name.replace("_", "-"), str(value)]
    if args.startup_only:
        command += ["--startup-only"]
    env = dict(os.environ)
    env["RBENCH_COLLECTION_STARTED_S"] = str(started)
    env["RBENCH_COLLECTION_STARTUP_TIMEOUT_S"] = str(args.startup_timeout)
    if args.offline_planning_timeout is not None:
        env["RBENCH_OFFLINE_PLANNING_TIMEOUT_S"] = str(args.offline_planning_timeout)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    print(f"Seeds: {seeds}\nEpisodes:\n" + "\n".join(map(str, outputs)), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = output.with_name(output.name + ".run.log")
    with ExitStack() as resources:
        lease = None
        if (
            args.cache_dir is not None
            or args.cache_template is not None
            or not env.get("RBENCH_KIT_CACHE")
        ):
            base = (
                args.cache_dir
                or Path(env.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "rbench" / "kit"
            )
            lease = resources.enter_context(RuntimeCacheLease(base, template=args.cache_template))
            env["RBENCH_KIT_CACHE"] = str(lease.path)
        options = (
            {"pass_fds": (lease.fileno(),)} if lease is not None and os.name == "posix" else {}
        )
        with log_path.open("x") as log:
            try:
                result = run_native(
                    command,
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                    output=output,
                    startup_timeout=args.startup_timeout,
                    shutdown_timeout=args.shutdown_timeout,
                    **options,
                )
            finally:
                output.mkdir(parents=True, exist_ok=True)
                save_json(
                    output / "launch.json",
                    {
                        "seed": seeds[0],
                        "seeds": seeds,
                        "command": command,
                        "sdk_cache": env.get("RBENCH_KIT_CACHE"),
                        "sdk_cache_template": str(args.cache_template)
                        if args.cache_template
                        else None,
                        "sdk_cache_preparation_s": lease.preparation_s if lease is not None else 0,
                        "startup_timeout_s": args.startup_timeout,
                        "shutdown_timeout_s": args.shutdown_timeout,
                        "startup_only": args.startup_only,
                        "offline_planning_timeout_s": env.get("RBENCH_OFFLINE_PLANNING_TIMEOUT_S"),
                    },
                )
    log_path.rename(output / "run.log")
    progress = output.with_name(output.name + ".progress.json")
    if progress.exists():
        progress.rename(output / "collection-progress.json")
    if result.returncode:
        manifest = output / "collection.json"
        finalized = manifest.is_file() and json.loads(manifest.read_text())["status"] == "completed"
        if result.returncode != 2 or not finalized:
            print(f"Collection did not finalize. Inspect {output / 'run.log'}", file=sys.stderr)
            return result.returncode
    manifest = output / "collection.json"
    if manifest.is_file():
        collection = json.loads(manifest.read_text())
        late = [
            episode
            for episode in collection.get("episodes", [])
            if episode["prepare_s"] > args.startup_timeout
        ]
        if late:
            save_json(
                output.with_name(output.name + ".startup-timeout.json"),
                {"status": "startup_timeout", "episodes": late, "limit_s": args.startup_timeout},
            )
            return 124
    if args.startup_only or len(seeds) > 1:
        manifest = output / "collection.json"
        if not manifest.is_file():
            print("Worker exited without a finalized collection manifest.", file=sys.stderr)
            return 1
        report = json.loads(manifest.read_text())
        return result.returncode if report["status"] == "completed" else 1
    if not (output / "trajectory.hdf5").is_file():
        print(f"Collection did not finalize. Inspect {output / 'run.log'}", file=sys.stderr)
        return 1
    report = json.loads((output / "result.json").read_text())
    eligible = report["valid"] and report["outcome"] == "success"
    print(
        f"Outcome: {report['outcome']}; training eligible: {eligible}\nHDF5: {output / 'trajectory.hdf5'}"
    )
    print(f"Preview: python -m http.server 8766 --bind 127.0.0.1 --directory {output}")
    return 0 if eligible else 2


if __name__ == "__main__":
    raise SystemExit(main())
