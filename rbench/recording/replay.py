"""Validate and execute a saved offline episode."""

import argparse
import json
from dataclasses import dataclass
from math import isclose
from pathlib import Path

import numpy as np

from rbench.recording.eval_layout import FILENAME


def _result_fields(report):
    task = report.get("task_result") or {}
    return {
        "outcome": report["outcome"],
        "status": task.get("status"),
        "reason": task.get("reason"),
        "score": task.get("score"),
        "sim_time_s": report["sim_time_s"],
    }


@dataclass
class ReplayTrace:
    layout_id: str
    physics_hz: int
    targets: np.ndarray
    velocities: np.ndarray
    effort: np.ndarray
    tools: dict
    source: dict
    action_source_stopped_step: int | None = None
    allow_joint_abs_outside_limits: bool = False
    finish_expert_after_success: bool = False

    @property
    def steps(self):
        return len(self.targets)

    @classmethod
    def read(cls, directory, config):
        import h5py

        from rbench.env.robots import get_robot_profile

        path = Path(directory) / "episode.hdf5"
        if not path.is_file() and path.with_suffix(".hdf5.partial").is_file():
            raise ValueError("an unfinished HDF5 recording cannot be replayed")
        with h5py.File(path, "r") as file:
            attrs = file.attrs
            layout_id = config.layout["layout_id"]
            if attrs.get("schema") != "rbench.expert.hdf5.v1" or not (
                attrs.get("complete") and attrs.get("valid")
            ):
                raise ValueError("replay requires a complete, valid HDF5 recording")
            if (
                attrs.get("layout_id") != layout_id
                or attrs.get("task_id") != config.task_id
                or attrs.get("seed") != config.run.seed
            ):
                raise ValueError("HDF5 recording does not match the evaluation layout")
            profile = get_robot_profile(config.environment.robot.get("profile", "panda"))
            names = [*profile.arm_joint_names, "finger_gap_m"]
            if not profile.supports_gripper_width or json.loads(attrs["joint_names_json"]) != names:
                raise ValueError("HDF5 joint names do not match the replay robot")
            physics_hz = config.environment.simulation.physics_hz
            if attrs.get("physics_hz") != physics_hz:
                raise ValueError("HDF5 physics frequency does not match the evaluation layout")
            report = json.loads(attrs["result_json"])
            steps = report.get("physics_steps")
            if (
                report.get("layout_id") != layout_id
                or type(steps) is not int
                or not 0 <= steps <= config.run.max_env_steps
                or not report.get("valid")
                or not isclose(report["sim_time_s"], steps / physics_hz, abs_tol=1e-8, rel_tol=0)
            ):
                raise ValueError("HDF5 episode result has inconsistent layout or step count")
            times = _numeric(file, "control/timestamp", (steps,))
            targets = _numeric(file, "control/action", (steps, len(names)))
            velocity = _numeric(file, "control/arm_velocity_target_rad_s", (steps, len(names) - 1))
            effort = _numeric(file, "control/gripper_closing_effort_n", (steps,))
            if not np.allclose(times * physics_hz, np.arange(steps), atol=1e-6, rtol=0):
                raise ValueError(
                    "HDF5 control timestamps must cover consecutive physics steps from zero"
                )
            if np.any(
                (targets[:, -1] < 0) | (targets[:, -1] > profile.gripper_max_width_m)
            ) or np.any((effort < 0) | (effort > 20)):
                raise ValueError("HDF5 contains invalid gripper targets")
            entities = {entity["entity_id"] for entity in config.layout["scene"]["entities"]}
            tools = _read_tools(file, steps, entities)
            stop_step = attrs.get("action_source_stopped_step")
            if stop_step is not None and (
                not isinstance(stop_step, (int, np.integer)) or not 0 <= stop_step <= steps
            ):
                raise ValueError("HDF5 action-source stop step falls outside the recorded episode")
            controller = attrs.get("controller", "expert")
            recorded_run = report.get("resolved_config", {}).get("run", {})
        return cls(
            layout_id,
            physics_hz,
            targets,
            velocity,
            effort,
            tools,
            _result_fields(report),
            int(stop_step) if stop_step is not None else None,
            allow_joint_abs_outside_limits=controller == "vla",
            finish_expert_after_success=(
                controller == "expert" and recorded_run.get("finish_expert_after_success", False)
            ),
        )

    def apply(self, step, world):
        robot = world.robot
        record = self.targets[step].tolist()
        robot.set_validated_arm_trajectory(
            record[:-1],
            self.velocities[step].tolist(),
            enforce_joint_limits=not self.allow_joint_abs_outside_limits,
        )
        robot.set_gripper(record[-1])
        robot.set_gripper_closing_effort(float(self.effort[step]))
        for entity, speed, duration in self.tools.get(step, ()):
            world.command_tool(entity, speed, duration)

    def comparison(self, report, applied_steps):
        # Startup can fail before the runtime creates an environment to report.
        playback = _result_fields(report) if "outcome" in report else None
        differences = []
        if playback is not None:
            differences = [
                name
                for name in ("outcome", "status", "reason", "score")
                if playback[name] != self.source[name]
            ]
            if abs(playback["sim_time_s"] - self.source["sim_time_s"]) > 1 / self.physics_hz + 1e-9:
                differences.append("sim_time_s")
            if applied_steps != self.steps:
                differences.append("control_steps")
        return {
            "layout_id": self.layout_id,
            "source": self.source,
            "playback": playback,
            "recorded_steps": self.steps,
            "applied_steps": applied_steps,
            "matches": report["valid"] and playback is not None and not differences,
            "differences": differences,
        }


def _numeric(file, name, shape):
    dataset = file.get(name)
    if dataset is None or dataset.shape != shape or dataset.dtype.kind not in "iuf":
        raise ValueError(f"HDF5 replay requires {name} with shape {shape}")
    values = dataset[:]
    if not np.isfinite(values).all():
        raise ValueError(f"HDF5 dataset {name} contains non-finite values")
    return values


def _read_tools(file, steps, entities):
    group = file.get("control/tools")
    if group is None:
        return {}
    count = len(group["step"])
    indices = _numeric(group, "step", (count,))
    names = group["entity_id"].asstr()[:]
    speeds = _numeric(group, "speed_m_s", (count,))
    durations = _numeric(group, "duration_s", (count,))
    if (
        indices.dtype.kind not in "iu"
        or names.shape != (count,)
        or np.any((indices < 0) | (indices >= steps))
        or np.any(durations <= 0)
        or any(name not in entities for name in names)
    ):
        raise ValueError("invalid tool commands in HDF5 replay")
    commands = {}
    for index, name, speed, duration in zip(indices, names, speeds, durations):
        commands.setdefault(int(index), []).append((name, float(speed), float(duration)))
    return commands


def main(argv=None):
    from rbench.runner import SimulationSession, configure_warp_cache, resolve_episode
    from rbench.runtime.environment import RBenchEnvironment

    parser = argparse.ArgumentParser(
        description=__doc__,
        prog="rbench replay",
        epilog="Exit codes: 0 match, 1 runtime failure, 2 invalid arguments or inputs, 3 mismatch.",
    )
    parser.add_argument(
        "episode", type=Path, help="directory containing eval_layout.json and episode.hdf5"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="empty directory for replay results"
    )
    parser.add_argument("--gpu-id", type=int, help="rendering GPU")
    args = parser.parse_args(argv)
    try:
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            raise ValueError(f"output directory must be empty: {args.output}")
        options = dict(
            layout=args.episode / FILENAME, expert=False, mode="offline", output=args.output
        )
        if args.gpu_id is not None:
            options["gpu_id"] = args.gpu_id
        config = resolve_episode(options)
        trace = ReplayTrace.read(args.episode, config)
    except (ImportError, OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    configure_warp_cache()
    session = SimulationSession()
    session.exit_code = 1
    try:
        environment = RBenchEnvironment(session, config, replay=trace)
        session.environment_run = environment
        report = environment.run()
        print(json.dumps(report, indent=2))
        if report["valid"]:
            session.exit_code = 0 if report["replay"]["matches"] else 3
        return session.exit_code
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
