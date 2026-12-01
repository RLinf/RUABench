"""Inspect composed task assets with preview, smoke and joint-motion probes.

These probes inspect assets without running an expert episode. Complete tasks
use `python -m rbench run`.
"""

import argparse
import json
from pathlib import Path
from random import Random

from scripts.check_assets.engineered_asset_evidence import (
    VARIANT,
    ProbeVideo,
    dump,
    handle_termination,
    load_manifest,
    verify_loaded,
    verify_selection,
)


def focus_framing(selection, *, sweep=False):
    """Fit actual composed candidate bounds, including the full slider sweep."""
    import numpy as np

    points = []
    for item in selection["selected"]:
        geometry = (
            (item.get("collision") or {}).get("bounds")
            or item.get("bounds")
            or json.loads(Path(item["absolute_usd"]).with_name("metadata.json").read_text())[
                "geometry"
            ]
        )
        low, high = geometry["bounds_min_m"], geometry["bounds_max_m"]
        origin = np.asarray(item["position_m"])
        for x in (low[0], high[0]):
            for y in (low[1], high[1]):
                for z in (low[2], high[2]):
                    points.append(origin + [x, y, z])
        if sweep and item["entity_id"] == "carrier0":
            points += [p + [0, 1.8, 0] for p in points[-8:]]
    low, high = np.min(points, axis=0), np.max(points, axis=0)
    target = (low + high) / 2
    radius = max(float(np.linalg.norm(high - low) / 2), 0.09)
    direction = np.array([0.85, -0.65, 0.8])
    direction /= np.linalg.norm(direction)
    distance = radius * 3.6
    return {
        "position_m": (target + distance * direction).tolist(),
        "target_m": target.tolist(),
        "up_vector": [0, 0, 1],
        "vertical_fov_degrees": 42.0,
        "image_size": [960, 720],
        "bound_min_m": low.tolist(),
        "bound_max_m": high.tolist(),
        "note": "CAD frustum fit only; native occlusion/appearance need preview review",
    }


def local_review_environment(environment, framing):
    """Give this probe a mutable environment without touching resolved task config."""
    from omegaconf import OmegaConf

    from rbench.env.camera import look_at_orientation

    local = OmegaConf.create(OmegaConf.to_container(environment, resolve=True))
    camera = local.camera
    camera.position_m = list(framing["position_m"])
    camera.target_m = list(framing["target_m"])
    camera.up_vector = list(framing["up_vector"])
    camera.vertical_fov_degrees = framing["vertical_fov_degrees"]
    camera.width, camera.height = framing["image_size"]
    camera.orientation_wxyz = list(
        look_at_orientation(camera.position_m, camera.target_m, camera.up_vector)
    )
    OmegaConf.set_struct(local, True)
    return local


def diagnostic(args, cfg, selection, output):
    from rbench.env.scene.scene_types import (
        JointAngleCommand,
        JointPositionCommand,
        JointVelocityCommand,
    )
    from rbench.env.session import SimulationSession
    from rbench.task.registry import create_task as create_task
    from scripts.check_assets.inspect import collider_shape_overlay

    task = create_task(args.task, cfg.task)
    task.sample_episode(args.seed)
    view = focus_framing(selection, sweep=args.mode == "motion" or args.sweep_camera)
    if args.configured_camera:
        camera = cfg.environment.camera
        view = {
            "position_m": list(camera.position_m),
            "target_m": list(camera.target_m),
            "up_vector": list(camera.up_vector),
            "vertical_fov_degrees": camera.vertical_fov_degrees,
            "image_size": [camera.width, camera.height],
        }
    dump(output / "camera.json", view)
    session, video = SimulationSession(), None
    error = None
    try:
        world = session.launch(local_review_environment(cfg.environment, view))
        world.build(task.scene_spec())
        world.reset()
        task.reset(world.reset_context(), Random(args.seed))
        dump(output / "loaded-assets.json", verify_loaded(world, selection))
        dump(output / "selection.json", selection)
        video = ProbeVideo(output / "clip", args.task, args.mode, seed=args.seed)
        video.capture(world, force=True, phase="initial")
        from PIL import Image

        Image.fromarray(world.capture()).save(output / "initial.png")
        spec_by_id = {e.entity_id: e for e in task.scene_spec().entities}
        joint = next((r for r in selection["selected"] if r["role"] == "mechanism"), None)
        p = spec_by_id[joint["entity_id"]].parameters if joint else {}
        velocity = p.get("drive_mode") == "velocity"
        duration = (
            (2 * p["travel_m"] / p["velocity_limit_m_s"] + 3)
            if args.mode == "motion" and velocity
            else 6
            if args.mode == "motion"
            else args.duration_s
        )
        dt = world.sim.get_physics_dt()
        steps = round(duration / dt)
        samples = []
        for step in range(steps):
            t = step * dt
            if args.mode == "motion" and joint:
                name = joint["entity_id"]
                if velocity:
                    travel_time = p["travel_m"] / p["velocity_limit_m_s"]
                    speed = (
                        0
                        if t < 1 or t > 2 * travel_time + 2
                        else p["velocity_limit_m_s"]
                        if t < travel_time + 1
                        else -p["velocity_limit_m_s"]
                    )
                    command = JointVelocityCommand(name, speed)
                elif "angle_limits_rad" in p:
                    a, b = p["angle_limits_rad"]
                    target = a if t < 2 else b if t < 4 else a
                    command = JointAngleCommand(name, target)
                else:
                    target = 0 if t < 2 or t >= 4 else p["travel_m"]
                    command = JointPositionCommand(name, target)
                world.apply_devices((command,))
            world.step_physics(dt)
            video.capture(world)
            if step % 25 == 0 or step == steps - 1:
                state = world.get_state()
                samples.append(
                    {
                        "time_s": state["sim_time_s"],
                        "entities": state["entities"],
                        "contacts": state.get("contact_pairs", []),
                    }
                )
        Image.fromarray(world.capture()).save(output / "final.png")
        video.capture(world, force=True, phase="final_observation")
        # Recreate visual-only overlays at the final physical pose. They show
        # composed authored shapes, not a claim of inspected PhysX cooked mesh.
        overlay, count = collider_shape_overlay(
            world.sim.stage, [r["prim_path"] for r in selection["selected"]]
        )
        Image.fromarray(world.capture()).save(output / "colliders.png")
        for _ in range(12):
            video.capture(world, force=True, phase="authored_collider_overlay_static")
        world.sim.stage.RemovePrim(overlay)
        checks = {}
        if args.mode == "motion" and joint:
            key = "angle_rad" if "angle_limits_rad" in p else "displacement_m"
            values = [s["entities"][joint["entity_id"]][key] for s in samples]
            limits = p.get("angle_limits_rad", [0, p.get("travel_m", 0)])
            tolerance = 0.03 if key == "angle_rad" else 0.005
            checks = {
                "joint": joint["entity_id"],
                "observed_min": min(values),
                "observed_max": max(values),
                "declared_limits": list(limits),
                "diagnostic_endpoint_tolerance": tolerance,
                "full_travel_observed": min(values) <= limits[0] + tolerance
                and max(values) >= limits[1] - tolerance,
                "note": "motor-driven isolated motion, not robot operation; no task scoring change",
            }
        dump(
            output / "result.json",
            {
                "task": args.task,
                "seed": args.seed,
                "variant": VARIANT,
                "condition": args.mode,
                "selection": selection,
                "checks": checks,
                "samples": samples,
                "overlay_count": count,
                "video": "clip/review.mp4",
                "human_review": "pending",
            },
        )
        return 0 if args.mode != "motion" or checks.get("full_travel_observed", True) else 1
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        dump(output / "failure.json", {"error": error})
        raise
    finally:
        try:
            if video:
                video.close(error)
        finally:
            session.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(load_manifest()), required=True)
    parser.add_argument("--mode", choices=("preview", "smoke", "motion"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--planner-python", type=Path)
    parser.add_argument("--planner-cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration-s", type=float, default=2.0)
    parser.add_argument(
        "--configured-camera", action="store_true", help="preview explicit diagnostic expert camera"
    )
    parser.add_argument(
        "--sweep-camera",
        action="store_true",
        help="preview the motion test's swept camera envelope",
    )
    parser.add_argument(
        "--config", type=Path, help="diagnostic expert-only recipe; still strict asset checked"
    )
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        parser.error("new output directory required")
    if not 0.25 <= args.duration_s <= 5:
        parser.error("preview/smoke duration must be .25..5s")
    from rbench.cli import parse_episode_args

    cli = ["--config", str(args.config)] if args.config else ["--task", args.task]
    cli += [
        "--seed",
        str(args.seed),
        "--output",
        str(output),
        "--gpu-id",
        str(args.gpu_id),
        "--camera",
        "--camera-view",
        "agent",
        "--device",
        "cpu",
        "--mode",
        "offline",
        "--contact-sensor",
    ]
    cli += ["--no-expert"]
    if args.planner_python:
        cli += ["--planner-python", str(args.planner_python)]
    if args.planner_cache:
        cli += ["--planner-cache", str(args.planner_cache)]
    cfg, _ = parse_episode_args(cli)
    if cfg.task_id != args.task:
        raise ValueError("config/task mismatch")
    selection = verify_selection(cfg, args.seed, inspect_collisions=False)
    output.mkdir(parents=True)
    cfg.write(output / "resolved.yaml")
    dump(output / "selection.json", selection)
    handle_termination()
    return diagnostic(args, cfg, selection, output)


if __name__ == "__main__":
    raise SystemExit(main())
