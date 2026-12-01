"""Exercise named dexterous actions in native physics, without a task expert.

Uses the production ActionController and MotionExecutor, including interpolation,
validation, cancellation and feedback. This is not a grasp or task-success test,
nor a throughput benchmark or a test of an external teleoperation transport.
"""

import argparse
import hashlib
import json
import math
import sys
import traceback
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.run.check_fr3_sharpa import capture_pair, displaced_target, save_json

ROOT = Path(__file__).resolve().parents[2]


def tracking_summary(start, target, samples, index):
    """Report selected-joint response and motion of all nonselected joints."""
    values = np.asarray(samples, dtype=float)
    start, target = np.asarray(start), np.asarray(target)
    if values.ndim != 2 or values.shape[1] != len(start) or not len(values):
        raise ValueError("samples must contain complete measured hand vectors")
    others = [i for i in range(len(start)) if i != index]
    return {
        "selected_motion_rad": float(np.max(np.abs(values[:, index] - start[index]))),
        "selected_final_error_rad": float(abs(values[-1, index] - target[index])),
        "max_final_error_rad": float(np.max(np.abs(values[-1] - target))),
        "other_joint_motion_rad": [float(np.max(np.abs(values[:, i] - start[i]))) for i in others],
        "max_other_joint_motion_rad": float(
            np.max(np.abs(values[:, others] - start[others])) if others else 0
        ),
    }


def asset_identity(usd_path):
    """Identify the selected assembly and adjacent provenance, without naming guesses."""
    path = Path(usd_path).resolve()
    result = {"usd_path": str(path), "usd_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    provenance = path.parent / "UPSTREAM.json"
    if provenance.exists():
        result["upstream"] = json.loads(provenance.read_text())
    return result


def run_probe(config, args, output):
    from omegaconf import OmegaConf

    from rbench.env.session import SimulationSession
    from rbench.motion.actions import ActionController, RobotAction
    from rbench.motion.executor import MotionExecutor
    from rbench.task.registry import create_task
    from rbench.task.shared.background_clutter import reset_background_clutter

    task = create_task(config.task_id, config.runtime_task)
    task.sample_episode(args.seed)
    session = SimulationSession()
    # Kit may terminate Python during close(), so publish the status first.
    session.exit_code = 1
    writers, events, samples, scans = {}, [], [], []
    checkpoints = {}
    started = perf_counter()
    identity = asset_identity(config.environment.robot.usd_path)

    def checkpoint(event, **values):
        row = {"event": event, **values}
        with (output / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)

    try:
        checkpoint("launching")
        world = session.launch(config.environment)
        spec = task.scene_spec()
        if args.diagnostic_lift_m:
            spec = replace(
                spec,
                entities=tuple(
                    replace(
                        entity,
                        position=(
                            entity.position[0],
                            entity.position[1],
                            entity.position[2] + args.diagnostic_lift_m,
                        ),
                    )
                    if entity.role == "robot"
                    else entity
                    for entity in spec.entities
                ),
            )
        world.build(spec)

        def reset():
            world.reset()
            world.reset_appearance()
            context = world.reset_context()
            task.reset(context, task.rng)
            reset_background_clutter(task, context)
            if hasattr(task, "visual_commands_at_reset"):
                world.apply_devices(
                    task.visual_commands_at_reset({**world.get_state(), **task.state_fields()})
                )
            world.camera.set_frame_processors(getattr(task, "frame_processors", ()))
            world.prepare_recording()

        reset()
        robot = world.robot
        if robot.supports_gripper_width:
            raise ValueError("probe requires independently controlled hand joints")
        names, arm_names = tuple(robot.hand_joint_names), tuple(robot.joint_names)
        selected = tuple(args.hand_joints or names)
        if len(set(selected)) != len(selected) or not set(selected).issubset(names):
            raise ValueError("requested scan joints must be distinct known hand joints")
        hand_initial = np.asarray(robot.hand_positions())
        arm_initial = np.asarray(robot.arm_positions())
        home = np.clip(hand_initial, *np.asarray(robot.hand_joint_limits).T)
        motion = MotionExecutor(
            robot,
            None,
            None,
            OmegaConf.to_container(config.environment.robot.motion, resolve=True),
            emit=events.append,
        )
        controller = ActionController(
            robot,
            motion,
            control_hz=config.environment.robot.joint_control_hz,
            interpolation_fraction=0.7,
            fixed_action_period=False,
            emit=events.append,
        )
        checkpoints["initial"] = capture_pair(world, output, "initial")
        if args.video:
            import cv2

            for name in ("main", "wrist"):
                writer = cv2.VideoWriter(
                    str(output / f"{name}.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    10,
                    (config.environment.camera.width, config.environment.camera.height),
                )
                writers[name] = writer
                if not writer.isOpened():
                    raise RuntimeError(f"cannot open {name} video")
        dt = world.physics_dt
        boundary_steps = max(1, round(1 / config.environment.robot.joint_control_hz / dt))
        step_count = 0

        def tick(label):
            nonlocal step_count
            state = world.get_state()
            controller.update(state, control_boundary=step_count % boundary_steps == 0)
            if controller.error:
                raise RuntimeError(controller.error)
            world.apply_devices(task.update({**state, **task.state_fields()}, dt))
            world.step_physics(dt)
            step_count += 1
            row = {
                "label": label,
                "sim_time_s": world.get_state()["sim_time_s"],
                "hand_rad": list(robot.hand_positions()),
                "arm_rad": list(robot.arm_positions()),
            }
            samples.append(row)
            if writers and step_count % max(1, round(0.1 / dt)) == 0:
                main = world.capture()
                for name, rgb in (("main", main), ("wrist", world.camera.wrist_frame)):
                    if rgb is None:
                        raise RuntimeError(f"missing {name} video frame")
                    writers[name].write(np.asarray(rgb)[..., :3][..., ::-1])
            return row

        sequence = 0

        def execute(action, label):
            nonlocal sequence
            sequence += 1
            controller.accept_chunk(
                {"actions": [action]}, world.get_state(), chunk_id=str(sequence)
            )
            rows = []
            deadline = world.get_state()["sim_time_s"] + action.duration_s + 1
            while not controller.ready_for_observation:
                rows.append(tick(label))
                if world.get_state()["sim_time_s"] > deadline:
                    raise RuntimeError(f"action did not complete: {label}")
            for _ in range(round(args.settle_s / dt)):
                rows.append(tick(label + ":settle"))
            return rows

        def hand_action(target, kind="hand_abs", duration=None):
            return RobotAction(
                robot.robot_id,
                kind,
                tuple(float(q) for q in target),
                duration or args.duration_s,
                names,
            )

        for name in selected:
            index = names.index(name)
            start = list(robot.hand_positions())
            target = displaced_target(home, robot.hand_joint_limits, index, args.displacement_rad)
            rows = execute(hand_action(target), "scan:" + name)
            metrics = tracking_summary(start, target, [row["hand_rad"] for row in rows], index)
            metrics.update(
                name=name,
                target_rad=target.tolist(),
                start_rad=start,
                observed_rad=list(robot.hand_positions()),
                passed=(
                    metrics["selected_motion_rad"] >= args.displacement_rad * 0.5
                    and metrics["max_final_error_rad"] <= args.tracking_tolerance_rad
                    and metrics["max_other_joint_motion_rad"] <= args.crosstalk_tolerance_rad
                ),
            )
            checkpoints[f"joint-{index:02d}"] = capture_pair(world, output, f"joint-{index:02d}")
            execute(hand_action(home), "return:" + name)
            metrics["return_error_rad"] = float(
                np.max(np.abs(np.asarray(robot.hand_positions()) - home))
            )
            metrics["passed"] = bool(
                metrics["passed"] and metrics["return_error_rad"] <= args.tracking_tolerance_rad
            )
            scans.append(metrics)
            checkpoint("joint_checked", **metrics)

        target = displaced_target(home, robot.hand_joint_limits, 0, args.displacement_rad)
        delta = target - np.asarray(robot.hand_positions())
        execute(hand_action(delta, "hand_delta"), "hand_delta")
        delta_error = float(np.max(np.abs(np.asarray(robot.hand_positions()) - target)))
        execute(hand_action(home), "delta_return")
        arm_index = len(arm_names) - 1
        arm_target = displaced_target(arm_initial, robot.joint_limits, arm_index, 0.03)
        combined = RobotAction(
            robot.robot_id,
            "joint_abs",
            tuple(float(q) for q in arm_target),
            args.duration_s,
            arm_names,
            hand_joint_names=names,
            hand_positions_rad=tuple(float(q) for q in target),
        )
        execute(combined, "joint_plus_hand")
        combined_errors = {
            "arm_rad": float(np.max(np.abs(np.asarray(robot.arm_positions()) - arm_target))),
            "hand_rad": float(np.max(np.abs(np.asarray(robot.hand_positions()) - target))),
        }
        execute(
            RobotAction(
                robot.robot_id,
                "joint_abs",
                tuple(float(q) for q in arm_initial),
                args.duration_s,
                arm_names,
                hand_joint_names=names,
                hand_positions_rad=tuple(float(q) for q in home),
            ),
            "combined_return",
        )

        bad = home.copy()
        bad[0] = robot.hand_joint_limits[0][1] + 0.1
        accepted_before = controller.sequence
        rejection = None
        try:
            controller.accept_chunk(
                {"actions": [hand_action(bad)]}, world.get_state(), chunk_id="invalid"
            )
        except ValueError as error:
            rejection = str(error)
        invalid_atomic = bool(
            rejection
            and controller.ready_for_observation
            and controller.sequence == accepted_before
        )
        if not invalid_atomic:
            raise RuntimeError("invalid target was not atomically rejected")

        controller.accept_chunk(
            {"actions": [hand_action(target, duration=2 * args.duration_s)]},
            world.get_state(),
            chunk_id="cancel",
        )
        for _ in range(max(1, round(args.duration_s * 0.35 / dt))):
            tick("cancel_before")
        cancel_pose = np.asarray(robot.hand_positions())
        controller.cancel()
        for _ in range(max(1, round(args.settle_s / dt))):
            tick("cancel_after")
        cancel_drift = float(np.max(np.abs(np.asarray(robot.hand_positions()) - cancel_pose)))
        cancel_ok = controller.ready_for_observation and motion.status == "cancelled"
        checkpoints["final"] = capture_pair(world, output, "final")
        before_reset_time = world.get_state()["sim_time_s"]
        reset()
        checkpoints["reset"] = capture_pair(world, output, "reset")
        reset_error = max(
            float(np.max(np.abs(np.asarray(robot.hand_positions()) - hand_initial))),
            float(np.max(np.abs(np.asarray(robot.arm_positions()) - arm_initial))),
        )
        checks = {
            "requested_hand_joints_checked": len(scans) == len(selected),
            "all_joint_scans_passed": all(row["passed"] for row in scans),
            "hand_delta_tracks": delta_error <= args.tracking_tolerance_rad,
            "combined_arm_and_hand_track": max(combined_errors.values())
            <= args.tracking_tolerance_rad,
            "invalid_target_rejected_atomically": invalid_atomic,
            "cancellation_clears_queue": bool(cancel_ok),
            "cancellation_holds_pose": cancel_drift <= args.tracking_tolerance_rad,
            "reset_positions": reset_error <= 1e-4,
            "reset_time_zero": world.get_state()["sim_time_s"] == 0,
            "paired_cameras": True,
        }
        report = {
            "schema": "rbench.dexterous_control.probe.v1",
            "scope": "Production ActionController/MotionExecutor with native physics; not task success, grasping, external RPC or realtime throughput validation.",
            "asset": identity,
            "robot": robot.description(),
            "command_argv": [sys.executable, *sys.argv],
            "task_id": config.task_id,
            "seed": args.seed,
            "all_hand_joints_checked": len(scans) == len(names),
            "diagnostic_overrides": {
                "robot_lift_m": args.diagnostic_lift_m,
                "solver_type": args.diagnostic_solver_type,
                "selected_joints": selected,
            },
            "hand_joint_names": names,
            "scans": scans,
            "checks": checks,
            "passed": all(checks.values()),
            "delta_error_rad": delta_error,
            "combined_errors": combined_errors,
            "invalid_rejection": rejection,
            "cancel_drift_rad": cancel_drift,
            "reset_error_rad": reset_error,
            "sim_time_s_before_reset": before_reset_time,
            "wall_time_s": perf_counter() - started,
            "camera_samples": checkpoints,
            "samples": samples,
            "limits": {
                "tracking_rad": args.tracking_tolerance_rad,
                "crosstalk_rad": args.crosstalk_tolerance_rad,
            },
        }
        save_json(output / "result.json", report)
        checkpoint("completed", checks=checks)
        session.exit_code = 0 if report["passed"] else 2
        return session.exit_code
    except BaseException as error:
        save_json(
            output / "failure.json",
            {
                "type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    finally:
        with (output / "actions.jsonl").open("w") as stream:
            for event in events:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
        for writer in writers.values():
            writer.release()
        session.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="D-LEAK-02")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scene", choices=("warehouse", "laboratory", "home"), default="warehouse")
    parser.add_argument(
        "--robot-config", type=Path, default=ROOT / "rbench/configs/robots/fr3_sharpa.yaml"
    )
    parser.add_argument(
        "--camera-config", type=Path, default=ROOT / "rbench/configs/cameras/fr3_sharpa.yaml"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--video", action="store_true")
    parser.add_argument(
        "--hand-joints", nargs="+", help="diagnostic subset; default tests every joint"
    )
    parser.add_argument(
        "--diagnostic-lift-m",
        type=float,
        default=0.0,
        help="diagnostic only: lift fixed robot above scene objects; self-collision remains enabled",
    )
    parser.add_argument(
        "--diagnostic-solver-type",
        type=int,
        choices=(0, 1),
        help="diagnostic only: override PGS/TGS, never a task configuration edit",
    )
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--duration-s", type=float, default=0.75)
    parser.add_argument("--settle-s", type=float, default=0.25)
    parser.add_argument("--displacement-rad", type=float, default=0.12)
    parser.add_argument("--tracking-tolerance-rad", type=float, default=0.04)
    parser.add_argument("--crosstalk-tolerance-rad", type=float, default=0.05)
    args = parser.parse_args(argv)
    for name, upper in (
        ("duration_s", 5),
        ("settle_s", 3),
        ("displacement_rad", 0.25),
        ("tracking_tolerance_rad", 0.1),
        ("crosstalk_tolerance_rad", 0.1),
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 < value <= upper:
            parser.error(f"{name} must be positive and at most {upper}")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if not math.isfinite(args.diagnostic_lift_m) or not 0 <= args.diagnostic_lift_m <= 2:
        parser.error("diagnostic lift must be between 0 and 2 meters")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("output directory must be empty")
    from rbench.runner import resolve_episode

    config = resolve_episode(
        args.task,
        seed=args.seed,
        scene=args.scene,
        robot_config=args.robot_config,
        camera_config=args.camera_config,
        device=args.device,
        gpu_id=args.gpu_id,
        expert=False,
        hdf5=False,
        camera=True,
        contact_sensor=True,
        output=output,
    )
    if args.diagnostic_solver_type is not None:
        config.environment.simulation.physx.solver_type = args.diagnostic_solver_type
    output.mkdir(parents=True, exist_ok=True)
    config.write(output / "resolved.yaml")
    if args.check_config:
        print(output / "resolved.yaml")
        return 0
    return run_probe(config, args, output)


if __name__ == "__main__":
    raise SystemExit(main())
