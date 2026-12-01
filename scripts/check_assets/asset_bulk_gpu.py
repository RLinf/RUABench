"""Persistent GPU workers for bulk isolated before/after asset fixtures."""

import argparse
import gc
import json
import math
import os
import sqlite3
import time
import traceback
from pathlib import Path

import numpy as np
import yaml
from omegaconf import read_write

R = Path(__file__).resolve().parents[2]


def dump(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, indent=2, ensure_ascii=False))


def recipe(folder):
    d = (
        yaml.safe_load((folder / "parameters.yaml").read_text())
        if (folder / "parameters.yaml").exists()
        else {
            "asset_id": "bulk_visual_fixture",
            "parameters": {
                "usd_path": json.loads((folder / "asset.json").read_text()).get("usd", "asset.usd")
            },
        }
    )
    for key in ("usd_path", "visual_usd_path"):
        if key in d["parameters"]:
            d["parameters"][key] = str((folder / d["parameters"][key]).resolve())
    # Fixture contact aliases are distinct from the robot task aliases.
    d["parameters"].pop("support_contacts", None)
    d["parameters"].pop("excluded_entity_collisions", None)
    d["parameters"]["collider_contacts"] = True
    return d


def config(out, gpu, eye, target):
    from rbench.env.camera import look_at_orientation
    from rbench.runner import resolve_episode

    c = resolve_episode(
        {
            "config": str(R / "rbench/task/config/W-U01/task.yaml"),
            "seed": 0,
            "camera": True,
            "mode": "offline",
            "gpu_id": gpu,
            "width": 640,
            "height": 480,
            "camera_hz": 10,
            "output": str(out),
        }
    )
    with read_write(c.environment.camera):
        c.environment.camera.position_m = [float(v) for v in eye]
        c.environment.camera.orientation_wxyz = list(look_at_orientation(eye, target))
        c.environment.camera.vertical_fov_degrees = 38
    with read_write(c.environment.robot.motion):
        c.environment.robot.motion.device = "cuda:0"
    return c


def pair(item, out, gpu, session, initial):
    import omni.usd
    import torch
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from rbench.env.camera import look_at_orientation
    from rbench.env.scene.scene_types import BodyWrenchCommand, EntitySpec, SceneSpec
    from rbench.env.world import IsaacWorld
    from rbench.recording.writers import FrameRecorder

    key = item["key"]
    dest = out / "renders" / key
    dest.mkdir(parents=True, exist_ok=False)
    bounds = np.array(item["bounds"])
    center = bounds.mean(0)
    size = bounds[1] - bounds[0]
    z = float(0.8 - bounds[0, 2] + 0.0002)
    if key == "drawer":
        z = 0.805
    target = center + np.array([0, 0, z])
    radius = max(float(max(size)), 0.13) * 1.9
    eyes = [
        target + radius * np.array([0.75, -1, 0.65]),
        target + radius * np.array([-0.8, 0.8, 0.8]),
    ]
    functional = False
    allstates = {}
    metrics = {}
    wall = time.perf_counter()
    for side in ["before", "after"]:
        sd = dest / side
        sd.mkdir()
        folder = R / item["source"] if side == "before" else Path(item["portable"])
        d = recipe(folder)
        c = config(sd, gpu, eyes[0], target)
        if item.get("inspection_fixture") == "isolated":
            with read_write(c.environment.scene):
                c.environment.scene.imports = []
                c.environment.scene.bindings = {}
        if item.get("diagnostic_usd_only"):
            entry = json.loads((folder / "asset.json").read_text()).get("usd") or "asset.usd"
            with read_write(c.environment.scene):
                c.environment.scene.imports = [
                    {
                        "asset_path": str(folder / entry),
                        "prim_path": "/World/Objects/sample",
                        "position": [0, 0, z],
                    }
                ]
        if initial[0] is not None:
            world = initial[0]
            initial[0] = None
            world.config = c.environment
            world.close()
            world = IsaacWorld(c.environment)
        else:
            world = IsaacWorld(c.environment)
        if item.get("inspection_fixture") == "isolated":
            native_load_scene = world.scene.load_scene

            def load_isolated_scene(spec, sim):
                native_load_scene(spec, sim)
                sim.stage.GetPrimAtPath("/World/Workcell").SetActive(False)

            world.scene.load_scene = load_isolated_scene
        rec = None
        sensors = {}
        states = []
        contacts = 0
        raw_events = {"headers": 0, "first": []}
        try:
            omni.usd.get_context().new_stage()
            assert not omni.usd.get_context().get_stage().GetPrimAtPath("/World/Objects/sample")
            role = (
                "mechanism"
                if item["loader_kind"] in ("slider", "hinge", "joint_chain", "mounted_tool")
                else "static"
            )
            entities = [EntitySpec("sample", role, d["asset_id"], (0, 0, z), d["parameters"])]
            if item.get("diagnostic_usd_only"):
                entities = []
            payload = None
            if key in ("mug07", "tray"):
                path = (
                    R
                    / "assets/models"
                    / (
                        "open_task51_53/variants/task51_orange_ball/v2"
                        if key == "mug07"
                        else "open_assets_task45_46/distractor_ycb_005_tomato_soup_can/v2"
                    )
                )
                payload = recipe(path)
                entities.append(
                    EntitySpec(
                        "payload",
                        "movable",
                        payload["asset_id"],
                        (0, 0, 1.1),
                        payload["parameters"],
                    )
                )
            if payload:
                native_build = world.scene.build_entities

                def build_with_reports(*args, **kwargs):
                    native_build(*args, **kwargs)
                    from pxr import PhysxSchema

                    from rbench.env.scene.scene_manager import ContactPairs

                    for obj in world.scene.objects.values():
                        for prim in Usd.PrimRange(world.sim.stage.GetPrimAtPath(obj.prim_path)):
                            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                                PhysxSchema.PhysxContactReportAPI.Apply(
                                    prim
                                ).CreateThresholdAttr().Set(0.0)
                    if world.scene.contact_pairs is None:
                        world.scene.contact_pairs = ContactPairs(
                            world.sim.stage,
                            entity_paths={k: v.prim_path for k, v in world.scene.objects.items()},
                            robot_paths=(),
                        )
                    pairs = world.scene.contact_pairs
                    receive = pairs._receive

                    def receive_raw(headers, data):
                        from pxr import PhysicsSchemaTools

                        raw_events["headers"] += len(headers)
                        if len(raw_events["first"]) < 12:
                            for h in headers:
                                raw_events["first"].append(
                                    {
                                        "paths": [
                                            str(PhysicsSchemaTools.intToSdfPath(v))
                                            for v in (h.collider0, h.collider1)
                                        ],
                                        "separations": [
                                            float(v.separation)
                                            for v in data[
                                                h.contact_data_offset : h.contact_data_offset
                                                + h.num_contact_data
                                            ]
                                        ],
                                    }
                                )
                        return receive(headers, data)

                    pairs.subscription = None
                    pairs._receive = receive_raw
                    pairs.bind()
                    from isaaclab.sensors import ContactSensor, ContactSensorCfg

                    sensors["payload"] = ContactSensor(
                        ContactSensorCfg(
                            prim_path=world.scene.objects["payload"].prim_path, update_period=0
                        )
                    )

                world.scene.build_entities = build_with_reports
            if item.get("inspection_fixture") == "isolated":
                native_build_fixture = world.scene.build_entities

                def build_isolated_fixture(*args, **kwargs):
                    stage = world.sim.stage
                    floor = UsdGeom.Cube.Define(stage, "/World/InspectionFloor")
                    floor.CreateSizeAttr(1)
                    floor.CreateDisplayColorAttr([(0.36, 0.38, 0.40)])
                    floor.AddTranslateOp().Set((0, 0, 0.789))
                    floor.AddScaleOp().Set((10, 10, 0.02))
                    if d["parameters"].get("reuse_prim") and not item.get("diagnostic_usd_only"):
                        from rbench.env.scene.assets import bind_reference

                        bind_reference(
                            stage,
                            "/World/Objects/sample",
                            d["parameters"]["usd_path"],
                            position=(0, 0, z),
                        )
                    return native_build_fixture(*args, **kwargs)

                world.scene.build_entities = build_isolated_fixture
            world.build(SceneSpec(tuple(entities), {}, "bulk_asset_visual_fixture"))
            world.reset()

            def local_points(obj, contains=None):
                root = world.sim.stage.GetPrimAtPath(obj.prim_path)
                cache = UsdGeom.XformCache()
                inv = cache.GetLocalToWorldTransform(root).GetInverse()
                pts = []
                for p in Usd.PrimRange(root):
                    if (
                        p.HasAPI(UsdPhysics.CollisionAPI)
                        and p.IsA(UsdGeom.Mesh)
                        and (contains is None or contains in str(p.GetPath()))
                    ):
                        m = cache.GetLocalToWorldTransform(p) * inv
                        pts.extend(
                            [
                                list(m.Transform(Gf.Vec3d(*map(float, v))))
                                for v in UsdGeom.Mesh(p).GetPointsAttr().Get()
                            ]
                        )
                return np.array(pts)

            if payload:
                pp = local_points(world.scene.objects["payload"])
                if key == "tray":
                    floor = float(
                        local_points(world.scene.objects["sample"], "body_floor")[:, 2].max()
                    )
                    pz = z + floor - float(pp[:, 2].min()) + 0.005
                else:
                    pz = z + float(bounds[1, 2]) + 0.04
                world.scene.objects["payload"].set_pose((0, 0, pz))
            for sensor in sensors.values():
                sensor.reset()
            for vi, eye in enumerate(eyes):
                world.camera.camera.set_world_poses(
                    torch.tensor([eye.tolist()], device=world.sim.device),
                    torch.tensor([look_at_orientation(eye, target)], device=world.sim.device),
                    convention="opengl",
                )
                for _ in range(12):
                    pixels = world.capture()
                Image.fromarray(pixels).save(sd / f"view-{vi}.png")
            world.camera.camera.set_world_poses(
                torch.tensor([eyes[0].tolist()], device=world.sim.device),
                torch.tensor([look_at_orientation(eyes[0], target)], device=world.sim.device),
                convention="opengl",
            )
            for _ in range(5):
                world.capture()
            if functional:
                rec = FrameRecorder(sd / "video", fps=10, capacity=8)
                travel = d["parameters"].get("travel_m", 0)
                duration = 6.0 if key != "drawer" else 6.0 + 2 * travel / 0.03
                phases = (
                    [
                        (2.0, 0.0, 0.0),
                        (travel / 0.03, 0.0, travel),
                        (2.0, travel, travel),
                        (travel / 0.03, travel, 0.0),
                        (2.0, 0.0, 0.0),
                    ]
                    if key == "drawer"
                    else []
                )
                for step in range(round(duration / 0.002) + 1):
                    t = step * 0.002
                    if key == "drawer":
                        clock = t
                        goal = 0
                        for dur, a, b in phases:
                            if clock <= dur:
                                goal = a + (b - a) * min(1, clock / dur)
                                break
                            clock -= dur
                        state = world.get_state()["entities"]["sample"]
                        q = state["displacement_m"]
                        ff = -1 if goal <= 0 else (1 if goal >= travel else 0)
                        force = max(
                            -5, min(5, 400 * (goal - q) - 6 * state["joint_velocity_m_s"] + ff)
                        )
                        world.scene.objects["sample"].body.root_physx_view.wake_up()
                        world.apply_devices(
                            [BodyWrenchCommand("sample", tuple(force * v for v in state["axis"]))]
                        )
                    if step % 20 == 0:
                        states.append({"time_s": t, "entities": world.get_state()["entities"]})
                    if step % 50 == 0:
                        rec.submit(
                            world.capture(),
                            t,
                            block=True,
                            labels=(
                                f"{key} | {side} | {t:.2f}s",
                                "CPU PhysX / unchanged asset physics",
                            ),
                        )
                    if step < round(duration / 0.002):
                        world.step_physics(0.002)
                        for sensor in sensors.values():
                            sensor.update(0.002)
                        if (
                            payload
                            and world.scene.contact_pairs
                            and any(
                                any("/payload" in p for p in pair)
                                and any("/sample" in p for p in pair)
                                for pair in world.scene.contact_pairs.get_pairs()
                            )
                        ):
                            contacts += 1
                issues = []
                m = {"contact_steps": contacts, "raw_events": raw_events, "duration_s": duration}
                if payload:
                    pos = np.array(
                        [s["entities"]["payload"]["position"] for s in states if s["time_s"] >= 2]
                    )
                    vel = np.array(
                        [s["entities"]["payload"]["velocity"] for s in states if s["time_s"] >= 2]
                    )
                    drift = float(np.max(np.linalg.norm(pos - pos[-1], axis=1)))
                    speed = float(np.max(np.linalg.norm(vel, axis=1)))
                    m.update(
                        drift_m=drift, speed_m_s=speed, final_payload_position=pos[-1].tolist()
                    )
                    if drift > 0.002 or speed > 0.02 or contacts == 0:
                        issues.append("load not settled or no actual sample contact")
                    if key == "mug07" and (
                        np.linalg.norm(pos[-1, :2]) > 0.045 or not z < pos[-1, 2] < z + bounds[1, 2]
                    ):
                        issues.append("ball outside mug")
                else:
                    qs = [s["entities"]["sample"]["displacement_m"] for s in states]
                    m.update(joint_range=[min(qs), max(qs)], travel=travel, final_q=qs[-1])
                    if (
                        min(qs) < -1e-5
                        or max(qs) > travel + 1e-5
                        or abs(max(qs) - travel) > 0.002
                        or abs(qs[-1]) > 0.002
                    ):
                        issues.append("drawer did not complete open/close within limits")
                    handle_errors = []
                    nonaxial = []
                    rot = []
                    for s in states:
                        e = s["entities"]["sample"]
                        offset = np.array(d["parameters"]["handle_offset_m"])
                        expected = np.array(e["position"]) + np.array(e["rotation"]) @ offset
                        handle_errors.append(np.linalg.norm(expected - e["handle_position"]))
                        delta = np.array(e["position"]) - [0, 0, z]
                        nonaxial.append(
                            np.linalg.norm(delta - e["displacement_m"] * np.array(e["axis"]))
                        )
                        q = e["orientation_wxyz"]
                        rot.append(2 * math.atan2(np.linalg.norm(q[1:]), abs(q[0])))
                    m.update(
                        handle_error_m=float(max(handle_errors)),
                        nonaxial_error_m=float(max(nonaxial)),
                        angular_error_rad=float(max(rot)),
                    )
                    if max(handle_errors + nonaxial + rot) > 1e-5:
                        issues.append("drawer handle or constrained degrees of freedom mismatch")
                metrics[side] = {
                    "status": "passed" if not issues else "failed",
                    "issues": issues,
                    **m,
                }
                allstates[side] = states
                dump(sd / "truth.json", states)
            dump(
                sd / "fixture.json",
                {
                    "source": str(folder),
                    "z": z,
                    "eyes": [e.tolist() for e in eyes],
                    "target": target.tolist(),
                    "world_cleared": True,
                    "contact_aliases": "task-specific contact aliases removed in fixture only; physical values unchanged",
                },
            )
        finally:
            if rec:
                rec.close()
            world.close()
            world = None
            gc.collect()
            omni.usd.get_context().new_stage()
            session.app.update()
    result = {
        "key": key,
        "gpu": gpu,
        "pid": os.getpid(),
        "wall_s": time.perf_counter() - wall,
        "visual_status": "rendered_pending_review",
        "functional": metrics,
        "scene_reset_between_sides": True,
        "inspection_fixture": item.get("inspection_fixture", "warehouse"),
        "diagnostic_usd_only": item.get("diagnostic_usd_only", False),
        "prior_failure": item.get("prior_failure"),
    }
    if functional:

        def flatten(v, p=""):
            if isinstance(v, dict):
                return {q: y for k, x in v.items() for q, y in flatten(x, p + "/" + k).items()}
            if isinstance(v, (list, tuple)):
                return {
                    q: y for k, x in enumerate(v) for q, y in flatten(x, p + "/" + str(k)).items()
                }
            return {p: float(v)} if isinstance(v, (int, float)) and not isinstance(v, bool) else {}

        a = flatten(allstates["before"])
        b = flatten(allstates["after"])
        assert a.keys() == b.keys()
        delta = max(abs(a[k] - b[k]) for k in a)
        result["max_state_difference"] = delta
        result["functional_status"] = (
            "passed"
            if delta <= 1e-5 and all(m["status"] == "passed" for m in metrics.values())
            else "failed"
        )
    dump(dest / "result.json", result)
    return result


def main():
    global R
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=R)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", type=int, required=True)
    args = p.parse_args()
    out = args.output.resolve()
    gpu = args.gpu
    R = args.root.resolve()
    if not (R / "rbench/task/config/W-U01/task.yaml").is_file():
        raise ValueError("Invalid RBench --root")
    if not (out / "queue.sqlite").is_file():
        raise FileNotFoundError(out / "queue.sqlite")
    from rbench.env.session import SimulationSession
    from rbench.runtime.gpu_evidence import record_runtime_gpu

    c = config(out / "workers" / str(gpu), gpu, (0.4, -0.5, 1.2), (0, 0, 0.85))
    session = SimulationSession()
    start = time.perf_counter()
    initial = [session.launch(c.environment)]
    record_runtime_gpu(out / "workers" / str(gpu), c.environment)
    dump(
        out / "workers" / str(gpu) / "startup.json",
        {"startup_s": time.perf_counter() - start, "pid": os.getpid()},
    )
    db = sqlite3.connect(out / "queue.sqlite", timeout=60)
    completed = 0
    try:
        while True:
            db.execute("BEGIN IMMEDIATE")
            phase = db.execute("select phase from control").fetchone()[0]
            row = db.execute(
                "select key,item from jobs where status='pending' and (pilot=? or ? in ('full','feeding')) order by ordinal limit 1",
                (gpu, phase),
            ).fetchone()
            if row:
                db.execute(
                    "update jobs set status='running',gpu=?,started=? where key=?",
                    (gpu, time.time(), row[0]),
                )
                db.commit()
            else:
                pending = db.execute(
                    "select count(*) from jobs where status in ('pending','running')"
                ).fetchone()[0]
                db.commit()
                if phase == "stop" or (phase == "full" and not pending):
                    break
                time.sleep(1)
                continue
            key, item = row
            item = json.loads(item)
            try:
                result = pair(item, out, gpu, session, initial)
                status = "done"
            except Exception as exc:
                result = {
                    "key": key,
                    "gpu": gpu,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                status = "failed"
                dump(out / "renders" / key / "error.json", result)
            db.execute(
                "update jobs set status=?,finished=?,result=? where key=?",
                (status, time.time(), json.dumps(result), key),
            )
            db.commit()
            print(key, status, flush=True)
            completed += 1
            if completed >= int(os.environ.get("RBENCH_WORKER_JOB_LIMIT", "20")):
                break
            # Asset-specific failure does not prevent other independent checks.
            if status == "failed" and "CUDA" in result.get("error", ""):
                break
    finally:
        session.close()


if __name__ == "__main__":
    main()
