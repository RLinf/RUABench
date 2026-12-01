"""Export native task component geometry for static review without importing Isaac."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from omegaconf import OmegaConf

from rbench.env.scene.assets import AssetResolver
from rbench.runner import resolve_episode
from rbench.task.registry import tasks as tasks


def export_task(config, output):
    from pxr import Sdf, Usd, UsdGeom

    from rbench.env.scene.assets import AssetLibrary, bind_reference, transform
    from rbench.env.scene.scene_manager import load_workcell as assemble
    from rbench.task.registry import create_task as create_task
    from scripts.build_assets.build_scenes import SceneWriter

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.Open(Sdf.Layer.CreateNew(str(output / "scene.usd"), args={"format": "usdc"}))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    task = create_task(config.task_id, config.task)
    task.sample_episode(config.run.seed)
    spec = task.scene_spec()
    profile = OmegaConf.to_container(config.environment.scene.workcell, resolve=True)
    report = assemble(stage, profile, conveyor=any(e.role == "conveyor" for e in spec.entities))
    UsdGeom.Xform.Define(stage, "/World/Task")
    UsdGeom.Xform.Define(stage, "/World/PreviewRobot")
    writer = SceneWriter(stage, root_path="/World/PreviewRobot")
    binding = profile["robot_preview"]
    robot = next(e for e in spec.entities if e.role == "robot")
    writer.add(AssetLibrary(profile["asset_library"]), "robot", binding["asset"], robot.position)
    omissions = []
    resolver = AssetResolver()
    bounds = {}

    for entity in spec.entities:
        if (
            entity.role in {"robot", "conveyor"}
            or entity.entity_id in config.environment.scene.bindings
        ):
            continue
        asset = resolver.resolve(entity)
        entity = replace(entity, parameters=asset.parameters)
        path = "/World/Task/" + entity.entity_id
        if asset.kind == "mounted_tool":
            omissions.append(
                {"entity": entity.entity_id, "reason": "Requires native hand articulation pose"}
            )
            continue
        bind_reference(
            stage,
            path,
            AssetResolver().resolve(entity, files=True).usd_path,
            position=entity.position,
        )
        bound = (
            UsdGeom.BBoxCache(0, ["default", "render"])
            .ComputeWorldBound(stage.GetPrimAtPath(path))
            .ComputeAlignedRange()
        )
        if not bound.IsEmpty():
            bounds[entity.entity_id] = {"min": list(bound.GetMin()), "max": list(bound.GetMax())}
    camera = config.environment.camera
    cam = UsdGeom.Camera.Define(stage, "/World/AgentView")
    transform(cam.GetPrim(), camera.position_m, camera.orientation_wxyz)
    import math

    cam.CreateVerticalApertureAttr(24)
    cam.CreateHorizontalApertureAttr(24 * camera.width / camera.height)
    cam.CreateFocalLengthAttr(12 / math.tan(math.radians(camera.vertical_fov_degrees) / 2))
    report.update(
        task_id=config.task_id,
        robot_preview_included=True,
        overview_camera=profile.get("overview_camera"),
        agent_camera={
            "position_m": list(camera.position_m),
            "target_m": list(camera.target_m),
            "fov_deg": camera.vertical_fov_degrees,
        },
        entity_bounds=bounds,
        omissions=omissions,
        limitations=[
            "Static component geometry at declared initial poses; no physics or task reset executed",
            "Panda uses the reviewed FK pose; task-specific articulation initialization is not simulated",
            "Joint travel, trajectories and native success require Isaac acceptance",
        ],
    )
    stage.GetRootLayer().Save()
    (output / "asset_bindings.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "resolved_config.json").write_text(json.dumps(config.as_dict(), indent=2) + "\n")
    return report


def export(item):
    task_id, root = item
    report = export_task(resolve_episode(task_id), Path(root) / task_id)
    return {
        "task_id": task_id,
        "omissions": report["omissions"],
        "entities": len(report["entity_bounds"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    selected = args.tasks or sorted(tasks())
    if len(set(selected)) != len(selected) or set(selected) - tasks().keys():
        parser.error("Task IDs must be unique and registered")
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(export, [(task, str(args.output)) for task in selected]))
    (args.output / "inventory.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
