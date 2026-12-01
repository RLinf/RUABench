"""Native gallery and full-main-view 224px cue evidence for Task55.

Default only creates a capture plan. --render starts Isaac and is supplied after
mechanical acceptance. These captures advance zero physics steps and cannot
establish contact, friction, transport, collision safety or task success.
"""

import argparse
import hashlib
import importlib.util
import json
import traceback
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[2]


def frame_record(record, item, usd, stem, eye, center, fov):
    """Allow verified series fields to be refreshed without duplicate kwargs."""
    frame = dict(record)
    frame.update(
        kind=item["kind"],
        view=item["view"],
        image=stem + ".png",
        usd_sha256=hashlib.sha256(usd.read_bytes()).hexdigest(),
        camera=dict(position_m=eye.tolist(), target_m=center, vertical_fov_degrees=fov),
        physics_steps=0,
    )
    manifest = json.loads(usd.with_name("asset.json").read_text())
    frame["bundle_hashes"] = {
        name: hashlib.sha256((usd.parent / name).resolve().read_bytes()).hexdigest()
        for name in [*manifest["files"], *manifest.get("dependencies", [])]
    }
    return frame


def capture_plan(data, quick=False, fixture_back_only=False):
    if fixture_back_only:
        records = [r for r in data["records"] if r["entity"] == "burette"]
        designs = list(dict.fromkeys(r["design"] for r in records))
        assert len(designs) == 5
        return [
            dict(
                record=next(
                    r
                    for r in records
                    if r["design"] == design
                    and r["texture"] == "smooth_satin"
                    and r["color"] == "ivory"
                ),
                kind="design",
                view="back",
                collision_overlay=True,
            )
            for design in designs
        ]
    captures = []
    for entity in ("burette", "valve", "receiver"):
        records = [r for r in data["records"] if r["entity"] == entity]
        designs = list(dict.fromkeys(r["design"] for r in records))
        textures = list(dict.fromkeys(r["texture"] for r in records))
        colors = list(dict.fromkeys(r["color"] for r in records))
        for design in designs[:1] if quick else designs:
            preferred_color = dict(burette="ivory", valve="navy", receiver="white")[entity]
            item = next(
                r for r in records if r["design"] == design and r["color"] == preferred_color
            )
            for view in ["front"] if quick else ("front", "side", "back"):
                captures.append(dict(record=item, kind="design", view=view, collision_overlay=True))
        for texture in textures:
            for color in colors[:2] if quick else colors:
                item = next(
                    r
                    for r in records
                    if (r["design"], r["texture"], r["color"]) == (designs[0], texture, color)
                )
                captures.append(
                    dict(record=item, kind="appearance", view="front", collision_overlay=False)
                )
    return captures


def render(args, data, plan):
    import numpy as np
    from omegaconf import OmegaConf
    from PIL import Image

    from rbench.env.camera import look_at_orientation
    from rbench.env.session import SimulationSession
    from rbench.task.registry import create_task as create_task

    spec = importlib.util.spec_from_file_location("burette_collision_review", args.collision_helper)
    collision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collision)
    resolved = json.loads(args.resolved.read_text())
    env = OmegaConf.create(resolved["environment"])
    env.output_dir = str(args.output / "world")
    env.rendering.gpu_id = args.gpu
    # Retain actual benchmark main-camera intrinsics and pose for cue captures.
    cfg = OmegaConf.create(resolved["task"])
    task = create_task("L-TITRATE-01", cfg)
    task.sample_episode(0)
    session = SimulationSession()
    frames = []
    progress_stage = "launch"
    try:
        world = session.launch(env)
        world.build(task.scene_spec())
        world.reset()
        task.reset(world.reset_context(), Random(0))
        from pxr import Gf, UsdGeom

        def settled_rgb():
            for _ in range(args.samples):
                world.sim.render()
            return world.capture()

        main_states = (
            ()
            if args.fixture_back_only
            else (("initial_yellow", 0), ("endpoint_green", 1), ("overdose_blue", 1.2))
        )
        for label, fraction in main_states:
            progress_stage = "main_cue:" + label
            task._reset_model()
            while task.model.snapshot()["committed_ratio"] < fraction:
                task.model.advance(0.02, 0.5)
            task.model.advance(25, 0)
            world.apply_devices(task.visual_commands())
            pixels = settled_rgb()
            stem = "main-" + label
            Image.fromarray(pixels).save(args.output / (stem + ".png"))
            Image.fromarray(pixels).resize((224, 224), Image.Resampling.LANCZOS).save(
                args.output / (stem + "-224.png")
            )
            frames.append(
                dict(
                    kind="main_cue",
                    state=label,
                    process=task.model.snapshot(),
                    image=stem + ".png",
                    image_224=stem + "-224.png",
                    transformation="entire main frame resized to224x224, no crop or recolor",
                    camera=world.camera.camera_pose(view=world.camera.config.view),
                    native_shape=list(pixels.shape),
                    physics_steps=0,
                    visual_readability="pending_human_review",
                )
            )
            (args.output / "progress.json").write_text(
                json.dumps(dict(stage=progress_stage, frames=frames), indent=2) + "\n"
            )
        stage = world.sim.stage
        for name, obj in world.scene.objects.items():
            # Preserve table and workcell; isolate only task apparatus originals.
            if name in {"burette", "valve", "receiver"}:
                UsdGeom.Imageable(stage.GetPrimAtPath(obj.prim_path)).MakeInvisible()
        robot_prim = stage.GetPrimAtPath("/World/Robot")
        if robot_prim:
            UsdGeom.Imageable(robot_prim).MakeInvisible()
        previous = None
        fov = world.camera.camera_pose(view=world.camera.config.view)["vertical_fov_degrees"]
        for index, item in enumerate(plan):
            progress_stage = f"isolated:{index}:setup"
            if previous:
                stage.GetPrimAtPath(previous).SetActive(False)
            record = item["record"]
            usd = ROOT / "assets" / record["bundle"] / "asset.usd"
            identity = f"/World/BuretteAttributeInspection{index:04d}"
            prim = UsdGeom.Xform.Define(stage, identity).GetPrim()
            prim.GetReferences().AddReference(str(usd))
            entity = record["entity"]
            root_z = 0.94 if entity == "valve" else 0.8
            # Every isolated fixture-back view needs the previously audited
            # +0.30m photography shift to keep its camera inside the workcell
            # wall. Actual benchmark and source-asset poses stay unchanged.
            root_x = 0.30 if entity == "burette" and item["view"] == "back" else 0.0
            UsdGeom.Xformable(prim).AddTranslateOp(opSuffix="inspection").Set(
                Gf.Vec3d(root_x, 0, root_z)
            )
            previous = identity
            if entity in {"receiver", "burette"}:
                import yaml

                if entity == "receiver":
                    vessel = yaml.safe_load(usd.with_name("parameters.yaml").read_text())[
                        "parameters"
                    ]["liquid_vessel"]
                    height = 0.000100 / vessel["section_area_m2"]
                    floor = vessel["floor_m"]
                else:
                    parameters = yaml.safe_load(usd.with_name("parameters.yaml").read_text())[
                        "parameters"
                    ]
                    column = parameters.get("burette_column", {})
                    height = (
                        column.get("initial_ml", 40.0)
                        * 1e-6
                        / (np.pi * column.get("inner_radius_m", 0.009) ** 2)
                    )
                    floor = column.get("bottom_m", 0.245)
                xf = UsdGeom.Xformable(stage.GetPrimAtPath(identity + "/liquid"))
                scale = None
                for op in xf.GetOrderedXformOps():
                    if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                        scale = op
                    elif op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                        op.Set(Gf.Vec3d(0, 0, floor + height / 2))
                if scale is None:
                    scale = xf.AddScaleOp(precision=UsdGeom.XformOp.PrecisionFloat)
                scale.Set(Gf.Vec3f(1, 1, height / 0.002))
                meniscus = stage.GetPrimAtPath(identity + "/meniscus")
                if meniscus:
                    for op in UsdGeom.Xformable(meniscus).GetOrderedXformOps():
                        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                            op.Set(Gf.Vec3d(0, 0, floor + height))
                    UsdGeom.Imageable(meniscus).MakeVisible()
            if entity == "burette":
                center, distance = [0, -0.045, 1.068], 1.03
            elif entity == "valve":
                center, distance = [0, 0.040, 0.94], 0.29
            else:
                center, distance = [0, 0, 0.85], 0.32
            if item["kind"] == "appearance" and entity == "burette":
                center, distance = [-0.035, -0.110, 0.835], 0.35
            center[0] += root_x
            direction = np.asarray(
                dict(front=[1, 0.55, 0.30], side=[0.10, 1, 0.28], back=[-1, -0.55, 0.30])[
                    item["view"]
                ],
                float,
            )
            eye = np.asarray(center) + distance * direction / np.linalg.norm(direction)
            camera = world.camera
            camera.config.position_m = eye.tolist()
            camera.config.orientation_wxyz = list(look_at_orientation(eye, center))
            camera.set_camera_pose(camera.camera, world.sim.device, view=camera.config.view)
            pixels = settled_rgb()
            stem = f"{entity}-{record['design']}-{record['texture']}-{record['color']}-{item['kind']}-{item['view']}"
            Image.fromarray(pixels).save(args.output / (stem + ".png"))
            progress_stage = f"isolated:{index}:bundle_record"
            frame = frame_record(record, item, usd, stem, eye, center, fov)
            frame.update(
                inspection_root_translation_m=[root_x, 0, root_z],
                inspection_scope="supplemental isolated fixture-back translation only; original table/walls retained; original task/asset poses unchanged"
                if root_x
                else "original isolated gallery placement",
            )
            if item["collision_overlay"]:
                progress_stage = f"isolated:{index}:collision_projection"
                points, shapes = collision.collision_lines(stage, [identity], {})
                Image.fromarray(
                    collision.project_collision_lines(pixels, points, eye, center, fov)
                ).save(args.output / (stem + "-collision.png"))
                frame.update(
                    overlay=stem + "-collision.png",
                    collision_shapes=shapes,
                    collision_scope="authored enabled analytic primitives and reconstructed hulls; x-ray projection; not cooked PhysX/contact offset evidence",
                )
            frames.append(frame)
            progress_stage = f"isolated:{index}:persist_progress"
            (args.output / "progress.json").write_text(
                json.dumps(dict(stage=progress_stage, frames=frames), indent=2) + "\n"
            )
            print("CAPTURED", len(frames), stem, flush=True)
        assert world.steps == 0
        report = dict(
            scope=__doc__,
            frames=frames,
            physics_steps=0,
            render_samples_per_capture=args.samples,
            source_hashes={
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [Path(__file__), args.resolved, args.series, args.collision_helper]
            },
            acceptance="visuals require human review; physical evidence belongs to separate native episodes",
            capture_mode="fixture_back_only_supplement"
            if args.fixture_back_only
            else "complete_gallery",
        )
        (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    except BaseException:
        # Kit shutdown may terminate the process before an outer traceback is
        # printed. Persist diagnostics before touching SimulationApp.close().
        failure = traceback.format_exc()
        (args.output / "failure.txt").write_text(f"stage={progress_stage}\n" + failure)
        (args.output / "progress.json").write_text(
            json.dumps(dict(status="failed", stage=progress_stage, frames=frames), indent=2) + "\n"
        )
        print(failure, flush=True)
        raise
    finally:
        try:
            session.close()
        except BaseException:
            (args.output / "close-failure.txt").write_text(traceback.format_exc())
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--series", type=Path, required=True)
    p.add_argument("--resolved", type=Path, required=True)
    p.add_argument("--collision-helper", type=Path, default=Path(__file__).with_name("inspect.py"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=3)
    p.add_argument("--samples", type=int, default=30)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--fixture-back-only", action="store_true")
    p.add_argument("--entity", choices=("burette", "valve", "receiver"))
    p.add_argument("--render", action="store_true")
    args = p.parse_args()
    data = json.loads(args.series.read_text())
    plan = capture_plan(data, args.quick, args.fixture_back_only)
    if args.entity:
        plan = [item for item in plan if item["record"]["entity"] == args.entity]
    for item in plan:
        entity = item["record"]["entity"]
        item["inspection_root_translation_m"] = [
            0.30 if entity == "burette" and item["view"] == "back" else 0.0,
            0,
            0.94 if entity == "valve" else 0.8,
        ]
    if args.fixture_back_only and args.render and any(args.output.glob("*.png")):
        p.error(
            "Supplemental fixture-back output already contains PNGs; preserve it and choose a new directory"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "capture-plan.json").write_text(
        json.dumps(
            dict(
                captures=plan,
                isolated_images=len(plan),
                collision_overlays=sum(c["collision_overlay"] for c in plan),
                main_states=0 if args.fixture_back_only else 3,
                main_224_images=0 if args.fixture_back_only else 3,
                fixture_root_X_translation_m=0.30 if args.fixture_back_only else 0,
                fixture_back_root_X_translation_m=0.30,
                status="plan_only_no_GPU",
            ),
            indent=2,
        )
        + "\n"
    )
    if args.render:
        assert data["status"] == "authored_and_CPU_verified_native_gallery_pending"
        render(args, data, plan)
    else:
        print(
            "PLAN ONLY",
            len(plan),
            f"isolated +{0 if args.fixture_back_only else 3} main; no GPU launched",
        )


if __name__ == "__main__":
    main()
