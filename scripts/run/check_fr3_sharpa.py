"""Inspect FR3/Sharpa loading, joint control, cameras and reset without a task expert.

This is a bounded engineering probe, not a task demonstration or benchmark score.
The probe advances native physics and task processes; it does not certify realtime
performance. No teleoperation service or dataset collector is started.
"""

import argparse
import json
import math
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def displaced_target(initial, limits, index, delta):
    """Use a bounded displacement, reversing direction near an upper joint limit."""
    target = np.asarray(initial, dtype=float).copy()
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("probe displacement must be positive and finite")
    low, high = limits[index]
    start = target[index]
    candidates = [start + delta, start - delta]
    finish = next((value for value in candidates if low <= value <= high), None)
    if finish is None:
        raise ValueError("probe displacement exceeds the selected joint's available travel")
    target[index] = finish
    return target


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def depth_summary(depth, image_shape):
    """Check a scalar metric-depth plane, keeping no-hit pixels explicit."""
    values = np.asarray(depth)
    if values.ndim != 2 or values.shape != tuple(image_shape[:2]):
        raise ValueError("depth must be an HxW plane matching RGB")
    if not np.issubdtype(values.dtype, np.floating):
        raise ValueError("metric depth must use a floating-point dtype")
    if np.any(values < 0):
        raise ValueError("metric optical-axis depth cannot be negative")
    valid = np.isfinite(values) & (values > 0)
    if not valid.any():
        raise ValueError("depth contains no finite positive pixels")
    return {
        "shape": list(values.shape),
        "dtype": str(values.dtype),
        "units": "m",
        "semantics": "optical_axis_distance",
        "finite_positive_fraction": float(valid.mean()),
        "min_valid_m": float(values[valid].min()),
        "max_valid_m": float(values[valid].max()),
    }


def capture_pair(world, output, label):
    import cv2

    main = world.capture()
    wrist = world.camera.wrist_frame
    if main is None or wrist is None:
        raise RuntimeError("probe requires both main and wrist RGB observations")
    from rbench.env.camera import CameraUtils

    for name, frame in (("main", main), ("wrist", wrist)):
        pixels = np.asarray(frame)
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] < 3:
            raise ValueError(f"invalid {name} RGB frame")
        if not CameraUtils.rgb_has_variation(pixels):
            raise RuntimeError(f"{name} camera returned a blank or nearly constant frame")
        path = output / f"{label}-{name}.png"
        if not cv2.imwrite(str(path), pixels[..., :3][..., ::-1]):
            raise OSError(f"could not save {path}")
    result = {
        "sim_time_s": world.get_state()["sim_time_s"],
        "main": world.camera.camera_pose(world.camera.config.view),
        "wrist_pose": world.camera.wrist_poses[0],
        "wrist_parent_frame": world.camera.config.wrist.parent_frame,
        "images": {name: f"{label}-{name}.png" for name in ("main", "wrist")},
    }
    if getattr(world.camera.config, "depth", False):
        depths = {"main": world.camera.depth_frame, "wrist": world.camera.wrist_depth_frame}
        result["depth"] = {
            name: depth_summary(depths[name], rgb.shape)
            for name, rgb in (("main", main), ("wrist", wrist))
        }
        filename = f"{label}-depth.npz"
        np.savez_compressed(
            output / filename, **{f"{name}_m": value for name, value in depths.items()}
        )
        result["depth_file"] = filename
    return result


def run_probe(config, args, output):
    from rbench.env.session import SimulationSession
    from rbench.task.registry import create_task
    from rbench.task.shared.background_clutter import reset_background_clutter

    task = create_task(config.task_id, config.runtime_task)
    task.sample_episode(args.seed)
    session = SimulationSession()
    # Kit can exit Python during close(), before this function returns its status.
    session.exit_code = 1
    videos = {}

    def checkpoint(event, **fields):
        row = {"event": event, **fields}
        with (output / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)

    try:
        checkpoint("launching", task_id=config.task_id)
        world = session.launch(config.environment)
        world.build(task.scene_spec())
        checkpoint("world_built")

        def reset():
            world.reset()
            world.reset_appearance()
            context = world.reset_context()
            task.reset(context, task.rng)
            reset_background_clutter(task, context)
            visual_reset = getattr(task, "visual_commands_at_reset", None)
            if visual_reset is not None:
                world.apply_devices(visual_reset({**world.get_state(), **task.state_fields()}))
            world.camera.set_frame_processors(getattr(task, "frame_processors", ()))
            world.prepare_recording()

        reset()
        robot = world.robot
        if args.arm_joint is None:
            args.arm_joint = robot.joint_names[-1]
        if args.hand_joint not in robot.hand_joint_names:
            raise ValueError(f"unknown hand joint: {args.hand_joint}")
        if args.arm_joint not in robot.joint_names:
            raise ValueError(f"unknown arm joint: {args.arm_joint}")
        hand_index = robot.hand_joint_names.index(args.hand_joint)
        arm_index = robot.joint_names.index(args.arm_joint)
        hand_initial = np.asarray(robot.hand_positions())
        arm_initial = np.asarray(robot.arm_positions())
        hand_target = displaced_target(
            hand_initial, robot.hand_joint_limits, hand_index, args.hand_delta_rad
        )
        arm_target = displaced_target(
            arm_initial, robot.joint_limits, arm_index, args.arm_delta_rad
        )
        images = {"initial": capture_pair(world, output, "initial")}
        checkpoint("initial_captured", arm=arm_initial.tolist(), hand=hand_initial.tolist())
        if args.video:
            import cv2

            for name in ("main", "wrist"):
                writer = cv2.VideoWriter(
                    str(output / f"{name}.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    20,
                    (config.environment.camera.width, config.environment.camera.height),
                )
                videos[name] = writer
                if not writer.isOpened():
                    raise RuntimeError(f"could not open {name} video writer")
        samples = []
        evaluation_count = 0
        last_evaluation = None
        dt = world.physics_dt
        count = max(1, round(args.phase_s / dt))
        started = perf_counter()
        for phase in ("hold", "move", "return", "settle"):
            for step in range(count):
                fraction = (step + 1) / count
                scale = fraction if phase == "move" else 1 - fraction if phase == "return" else 0
                robot.set_hand_positions(
                    (hand_initial + scale * (hand_target - hand_initial)).tolist()
                )
                robot.set_arm_positions((arm_initial + scale * (arm_target - arm_initial)).tolist())
                state = world.get_state()
                world.apply_devices(task.update({**state, **task.state_fields()}, dt))
                world.step_physics(dt)
                state = world.get_state()
                last_evaluation = asdict(task.evaluate({**state, **task.state_fields()}))
                if str(last_evaluation["status"]) not in {"running", "success", "failure"}:
                    raise ValueError("task.evaluate returned an invalid status")
                evaluation_count += 1
                if videos and (step + 1) % max(1, round(0.05 / dt)) == 0:
                    frame = world.capture()
                    for name, rgb in (("main", frame), ("wrist", world.camera.wrist_frame)):
                        if rgb is None:
                            raise RuntimeError(f"{name} video frame is unavailable")
                        videos[name].write(np.asarray(rgb)[..., :3][..., ::-1])
                if step % max(1, round(0.05 / dt)) == 0 or step == count - 1:
                    samples.append(
                        {
                            "phase": phase,
                            "sim_time_s": state["sim_time_s"],
                            "arm": list(robot.arm_positions()),
                            "hand": list(robot.hand_positions()),
                        }
                    )
            images[phase] = capture_pair(world, output, phase)
            checkpoint("phase_captured", phase=phase, sim_time_s=world.get_state()["sim_time_s"])
        elapsed = perf_counter() - started
        before_reset = world.get_state()["sim_time_s"]
        arm_peak = float(
            max(abs(row["arm"][arm_index] - arm_initial[arm_index]) for row in samples)
        )
        hand_peak = float(
            max(abs(row["hand"][hand_index] - hand_initial[hand_index]) for row in samples)
        )
        reset()
        images["reset"] = capture_pair(world, output, "reset")
        reset_error = max(
            float(np.max(np.abs(np.asarray(robot.hand_positions()) - hand_initial))),
            float(np.max(np.abs(np.asarray(robot.arm_positions()) - arm_initial))),
        )
        checks = {
            "arm_motion_observed": arm_peak >= args.arm_delta_rad * 0.25,
            "hand_motion_observed": hand_peak >= args.hand_delta_rad * 0.25,
            "joint_reset_matches_initial": reset_error <= 1e-4,
            "reset_sim_time_zero": world.get_state()["sim_time_s"] == 0,
            "paired_cameras": True,
            "task_evaluation_exercised": evaluation_count == 4 * count,
        }
        report = {
            "schema": "rbench.fr3_sharpa.probe.v1",
            "task_id": config.task_id,
            "seed": args.seed,
            "robot_profile": config.environment.robot.profile,
            "robot": robot.description(),
            "arm_joint": args.arm_joint,
            "hand_joint": args.hand_joint,
            "requested_arm_delta_rad": args.arm_delta_rad,
            "requested_hand_delta_rad": args.hand_delta_rad,
            "phase_duration_s": args.phase_s,
            "depth_enabled": bool(config.environment.camera.depth),
            "command_argv": [sys.executable, *sys.argv],
            "arm_initial_rad": arm_initial.tolist(),
            "arm_target_rad": arm_target.tolist(),
            "hand_initial_rad": hand_initial.tolist(),
            "hand_target_rad": hand_target.tolist(),
            "arm_motion_rad": arm_peak,
            "hand_motion_rad": hand_peak,
            "joint_reset_error_rad": reset_error,
            "checks": checks,
            "probe_passed": all(checks.values()),
            "task_success_evaluated": True,
            "task_success_claimed": False,
            "task_evaluation_count": evaluation_count,
            "last_task_evaluation": last_evaluation,
            "realtime_validated": False,
            "sim_time_s_before_reset": before_reset,
            "probe_wall_time_s": elapsed,
            "camera_samples": images,
            "samples": samples,
            "videos": {name: f"{name}.mp4" for name in videos},
            "note": "Bounded joint-control probe; no task expert, teleoperation or dataset collection.",
        }
        save_json(output / "result.json", report)
        checkpoint("completed", checks=checks)
        session.exit_code = 0 if report["probe_passed"] else 2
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
        checkpoint("failed", error=str(error))
        raise
    finally:
        for writer in videos.values():
            writer.release()
        session.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="C-TR-01")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scene", choices=("warehouse", "laboratory", "home"), default="warehouse")
    parser.add_argument(
        "--robot-config", type=Path, default=ROOT / "rbench/configs/robots/fr3_sharpa.yaml"
    )
    parser.add_argument(
        "--camera-config", type=Path, default=ROOT / "rbench/configs/cameras/fr3_sharpa.yaml"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--video", action="store_true", help="also save main/wrist videos at 20 Hz")
    parser.add_argument("--depth", action="store_true", help="check and save paired metric depth")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--hand-joint", default="right_index_MCP_FE")
    parser.add_argument("--arm-joint", help="arm joint to probe; defaults to the final arm joint")
    parser.add_argument("--hand-delta-rad", type=float, default=0.12)
    parser.add_argument("--arm-delta-rad", type=float, default=0.03)
    parser.add_argument("--phase-s", type=float, default=1.0)
    args = parser.parse_args(argv)
    for name, upper in (("hand_delta_rad", 0.35), ("arm_delta_rad", 0.15), ("phase_s", 10)):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 < value <= upper:
            parser.error(f"{name} must be finite, positive and at most {upper}")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("output must be an empty directory")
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
        **({"depth": True} if args.depth else {}),
    )
    if config.environment.robot.profile != "fr3_sharpa":
        parser.error("probe requires the fr3_sharpa robot profile")
    output.mkdir(parents=True, exist_ok=True)
    config.write(output / "resolved.yaml")
    if args.check_config:
        print(f"Resolved FR3/Sharpa configuration: {output / 'resolved.yaml'}")
        return 0
    try:
        return run_probe(config, args, output)
    except Exception as error:
        if not (output / "failure.json").exists():
            save_json(output / "failure.json", {"error": f"{type(error).__name__}: {error}"})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
