"""Physical grasp/lift/release engineering probe; no benchmark expert or attachment.

A free 30 g object starts on a narrow pedestal. Named finger position targets
close around it; arm joint targets lift and return the hand. Gravity, contact and
friction alone move the sphere. Pass/fail uses native SceneObject contact/support
observations, never requested poses or rendering-only movement.
"""

import argparse
import hashlib
import json
import math
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def hand_closure_record(joint_names, open_positions, nominal_positions, close_scale):
    """Record the exact interpolation used for control, separately from the preset."""
    effective = np.asarray(open_positions) + close_scale * (
        np.asarray(nominal_positions) - np.asarray(open_positions)
    )
    return {
        "close_scale": float(close_scale),
        "open_hand_targets_rad": dict(zip(joint_names, map(float, open_positions))),
        "closed_hand_targets_rad": dict(zip(joint_names, map(float, nominal_positions))),
        "effective_closed_hand_targets_rad": dict(zip(joint_names, map(float, effective))),
    }


def urdf_poses(path, positions):
    """Small diagnostic FK reader; used only to place the initial test fixture."""
    from scipy.spatial.transform import Rotation

    joints = ET.parse(path).getroot().findall("joint")
    children = {j.find("child").get("link") for j in joints}
    parents = {j.find("parent").get("link") for j in joints}
    roots = parents - children
    if len(roots) != 1:
        raise ValueError("diagnostic URDF must have one root")
    poses = {roots.pop(): np.eye(4)}
    while joints:
        pending = []
        for joint in joints:
            parent = joint.find("parent").get("link")
            if parent not in poses:
                pending.append(joint)
                continue
            origin = joint.find("origin")
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                transform[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
            kind = joint.get("type")
            motion = np.eye(4)
            if kind == "revolute":
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                motion[:3, :3] = Rotation.from_rotvec(
                    axis * positions.get(joint.get("name"), 0)
                ).as_matrix()
            elif kind != "fixed":
                raise ValueError(f"unsupported diagnostic joint: {kind}")
            poses[joint.find("child").get("link")] = poses[parent] @ transform @ motion
        if len(pending) == len(joints):
            raise ValueError("unresolved URDF joint tree")
        joints = pending
    return poses


def evaluate_samples(samples, initial_height, *, hold_s=1.0, lift_m=0.05):
    """Require continuous measured suspension, followed by real supported release."""
    longest = 0.0
    start = None
    for row in samples:
        eligible = (
            row["phase"] == "hold"
            and row["object"]["position"][2] - initial_height >= lift_m
            and row["object"]["grasped"]
            and max(row["object"].get("support_contact_n", {}).values(), default=0) < 0.01
        )
        if eligible:
            start = row["time_s"] if start is None else start
            longest = max(longest, row["time_s"] - start)
        else:
            start = None
    final = samples[-1]
    force = final["object"].get("contact_force_n") or {}
    return {
        "lifted_at_least_5cm_and_held_1s": longest >= hold_s - 1e-8,
        "released_hand_contact": force.get("hand_max_n", math.inf) < 0.1,
        "not_grasped_after_release": not final["object"]["grasped"],
        "supported_after_release": final["object"].get("support_contact_n", {}).get("receiver", 0)
        > 0.05,
        "hand_open_after_release": final["robot"]["release_ready"],
        "object_settled_after_release": bool(np.linalg.norm(final["object"]["velocity"]) < 0.025),
    }


def run(args):
    from omegaconf import OmegaConf

    from rbench.env.camera import CameraManager, CameraUtils
    from rbench.env.robot import RobotManager
    from rbench.env.scene.objects import SceneObject
    from rbench.env.scene.scene_types import EntitySpec
    from rbench.env.session import SimulationSession
    from rbench.runner import prepare_paths

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = OmegaConf.create({})
    for name in ("robot", "camera", "simulation", "rendering"):
        path = ROOT / "rbench/configs" / f"{name}.yaml"
        config[name] = prepare_paths(OmegaConf.load(path), name, path)
    path = args.robot_config.resolve()
    config.robot = OmegaConf.merge(config.robot, prepare_paths(OmegaConf.load(path), "robot", path))
    config.camera = OmegaConf.merge(config.camera, OmegaConf.load(args.camera_config))
    config.camera.orientation_wxyz = CameraUtils.resolve_orientation(
        config.camera.position_m,
        config.camera.target_m,
        config.camera.up_vector,
        config.camera.orientation_wxyz,
    )
    config.rendering.gpu_id = args.gpu_id
    config.rendering.settings.carb_settings = {}
    config.simulation.device = "cpu"
    config.output_dir = str(output)
    robot = RobotManager(config.robot)
    if robot.supports_gripper_width:
        raise ValueError("probe requires a dexterous hand")
    urdf = robot.asset_path.parent / "fr3_sharpa_planner.urdf"
    initial_positions = dict(robot.profile.initial_joint_positions)
    initial_positions.update(
        zip(
            robot.joint_names if hasattr(robot, "joint_names") else robot.profile.arm_joint_names,
            args.arm_initial,
        )
    )
    poses = urdf_poses(urdf, initial_positions)
    center = poses[robot.tool_frame] @ np.array([*args.center_local, 1.0])
    center[:3] += np.asarray(config.robot.position_m)
    radius = args.radius
    pedestal_top = center[2] - radius
    base_z = 0.82
    pedestal_height = pedestal_top - base_z
    if pedestal_height <= 0.02:
        raise ValueError("diagnostic pedestal must stand above the table")
    session = SimulationSession()
    # Kit can exit Python during close(); publish the result before shutdown.
    session.exit_code = 1
    videos = {}
    camera = None
    rows = []
    try:
        session.launch(config, create_world=False, physics_threads=4)
        import cv2
        from isaaclab.assets import RigidObject, RigidObjectCfg
        from isaaclab.sensors import ContactSensor, ContactSensorCfg
        from isaaclab.sim import (
            CollisionPropertiesCfg,
            CuboidCfg,
            DomeLightCfg,
            GroundPlaneCfg,
            MassPropertiesCfg,
            PreviewSurfaceCfg,
            RigidBodyMaterialCfg,
            RigidBodyPropertiesCfg,
            SimulationCfg,
            SimulationContext,
            SphereCfg,
        )

        sim = SimulationContext(SimulationCfg(dt=0.005, device="cpu", use_fabric=True))
        GroundPlaneCfg().func("/World/Ground", GroundPlaneCfg())
        light = DomeLightCfg(intensity=1800, color=(0.85, 0.9, 1))
        light.func("/World/Light", light)
        material = RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.7, restitution=0)
        for name, size, position in (
            ("Table", (0.9, 1.2, 0.04), (0, 0, 0.8)),
            ("Stand", (0.25, 0.24, 0.85), (-0.56, 0, 0.427)),
        ):
            shape = CuboidCfg(
                size=size,
                collision_props=CollisionPropertiesCfg(),
                visual_material=PreviewSurfaceCfg(diffuse_color=(0.33, 0.36, 0.38)),
            )
            shape.func(f"/World/{name}", shape, translation=position)
        robot.build(
            EntitySpec("panda", "robot", robot.profile.asset_id, tuple(config.robot.position_m)),
            sim,
        )
        pedestal = RigidObject(
            RigidObjectCfg(
                prim_path="/World/Pedestal",
                spawn=CuboidCfg(
                    size=(0.025, 0.06, float(pedestal_height)),
                    rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True),
                    collision_props=CollisionPropertiesCfg(),
                    physics_material=material,
                    visual_material=PreviewSurfaceCfg(diffuse_color=(0.25, 0.45, 0.6)),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(float(center[0]), float(center[1]), float(base_z + pedestal_height / 2))
                ),
            )
        )
        from isaaclab.sim import define_rigid_body_properties
        from pxr import UsdGeom

        receiver_center = center[:3].copy()
        base_xy = np.asarray(config.robot.position_m[:2])
        turn = np.array([[math.cos(0.4), -math.sin(0.4)], [math.sin(0.4), math.cos(0.4)]])
        receiver_center[:2] = base_xy + turn @ (center[:2] - base_xy)
        receiver_top = pedestal_top - 0.03
        UsdGeom.Xform.Define(sim.stage, "/World/Receiver")
        for name, size, offset in (
            ("floor", (0.24, 0.24, 0.012), (0, 0, -0.006)),
            ("x0", (0.01, 0.25, 0.08), (-0.125, 0, 0.04)),
            ("x1", (0.01, 0.25, 0.08), (0.125, 0, 0.04)),
            ("y0", (0.24, 0.01, 0.08), (0, -0.125, 0.04)),
            ("y1", (0.24, 0.01, 0.08), (0, 0.125, 0.04)),
        ):
            shape = CuboidCfg(
                size=size,
                collision_props=CollisionPropertiesCfg(),
                physics_material=material,
                visual_material=PreviewSurfaceCfg(diffuse_color=(0.2, 0.55, 0.7)),
            )
            shape.func(
                "/World/Receiver/" + name,
                shape,
                translation=(
                    float(receiver_center[0] + offset[0]),
                    float(receiver_center[1] + offset[1]),
                    float(receiver_top + offset[2]),
                ),
            )
        define_rigid_body_properties(
            "/World/Receiver", RigidBodyPropertiesCfg(kinematic_enabled=True)
        )
        receiver = RigidObject(RigidObjectCfg(prim_path="/World/Receiver", spawn=None))
        body = RigidObject(
            RigidObjectCfg(
                prim_path="/World/GraspProbe",
                spawn=(SphereCfg if args.shape == "sphere" else CuboidCfg)(
                    **(
                        {"radius": radius}
                        if args.shape == "sphere"
                        else {"size": (2 * radius,) * 3}
                    ),
                    activate_contact_sensors=True,
                    rigid_props=RigidBodyPropertiesCfg(sleep_threshold=0.0),
                    collision_props=CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0),
                    mass_props=MassPropertiesCfg(mass=0.03),
                    physics_material=material,
                    visual_material=PreviewSurfaceCfg(diffuse_color=(0.9, 0.15, 0.04)),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(map(float, center[:3]))),
            )
        )
        sensor = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/GraspProbe",
                update_period=0,
                filter_prim_paths_expr=[*robot.contact_paths, "/World/Pedestal", "/World/Receiver"],
            )
        )
        spec = EntitySpec(
            "sphere",
            "movable",
            "diagnostic/sphere",
            tuple(map(float, center[:3])),
            {"half_size": [radius] * 3, "mass_kg": 0.03},
        )
        obj = SceneObject(spec, sim, "/World/GraspProbe", body=body, contact=sensor)
        obj.support_names = ("pedestal", "receiver")
        camera = CameraManager(config.camera)
        camera.build({})
        sim.reset()
        pedestal.update(0.005)
        receiver.update(0.005)
        robot.initialize(0.005)
        robot.reset()
        import torch

        from rbench.motion.types import ordered_positions

        ordered_positions(
            robot.joint_names, args.arm_initial, robot.joint_names, robot.joint_limits
        )
        initial_tensor = robot.articulation.data.default_joint_pos.clone()
        initial_tensor[robot.env_index, list(robot.arm_ids)] = torch.tensor(args.arm_initial)
        robot.articulation.write_joint_state_to_sim(
            initial_tensor, torch.zeros_like(initial_tensor)
        )
        robot.articulation.update(0.005)
        robot._initialize_control()
        robot.articulation._rbench_state_cache = None
        camera.update_wrist([robot.frame_pose(config.camera.wrist.parent_frame)])
        camera.initialize(sim)
        arm0 = np.asarray(robot.arm_positions())
        arm_lift = arm0.copy()
        arm_lift[1] += args.lift_joint2
        open_hand = np.asarray(robot.hand_positions())
        closed = dict(zip(robot.hand_joint_names, open_hand))
        for finger in ("index", "middle", "ring", "pinky"):
            closed.update(
                {
                    f"right_{finger}_MCP_FE": 0.7,
                    f"right_{finger}_PIP": 1.0,
                    f"right_{finger}_DIP": 0.6,
                }
            )
        closed.update(
            right_thumb_CMC_FE=1.24,
            right_thumb_CMC_AA=0.34,
            right_thumb_MCP_FE=0.93,
            right_thumb_MCP_AA=0.34,
            right_thumb_IP=0.05,
        )
        closed_hand = np.asarray(
            robot.validate_hand_positions([float(closed[n]) for n in robot.hand_joint_names])
        )
        hand_closure = hand_closure_record(
            robot.hand_joint_names, open_hand, closed_hand, args.close_scale
        )
        closed_hand = np.asarray(
            [hand_closure["effective_closed_hand_targets_rad"][n] for n in robot.hand_joint_names]
        )
        for name in ("main", "wrist"):
            videos[name] = cv2.VideoWriter(
                str(output / f"{name}.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                20,
                (config.camera.width, config.camera.height),
            )
            if not videos[name].isOpened():
                raise RuntimeError("video writer failed")
        now = 0.0
        transfer = arm_lift.copy()
        transfer[0] += 0.4
        placed = arm0.copy()
        placed[0] += 0.4
        phases = [
            ("settle", 0.5, arm0, arm0, 0, 0),
            ("close", 1.5, arm0, arm0, 0, 1),
            ("prelift", 0.5, arm0, arm0, 1, 1),
            ("lift", 1.5, arm0, arm_lift, 1, 1),
            ("hold", 1.25, arm_lift, arm_lift, 1, 1),
            ("transfer", 1.5, arm_lift, transfer, 1, 1),
            ("lower", 1.5, transfer, placed, 1, 1),
            ("open", 2.5, placed, placed, 1, 0),
            ("withdraw", 1.5, placed, transfer, 0, 0),
            ("released", 1.0, transfer, transfer, 0, 0),
        ]
        for phase, seconds, arm_start, arm_end, hand_start, hand_end in phases:
            for step in range(round(seconds / 0.005)):
                alpha = (step + 1) / round(seconds / 0.005)
                smooth = alpha * alpha * (3 - 2 * alpha)
                arm_target = arm_start + smooth * (arm_end - arm_start)
                h = hand_start + smooth * (hand_end - hand_start)
                robot.set_arm_positions(arm_target.tolist())
                robot.set_hand_positions((open_hand + h * (closed_hand - open_hand)).tolist())
                robot.control()
                sim.step(render=False)
                robot.update(0.005)
                obj.update(0.005)
                now += 0.005
                robot_state = robot.get_state()
                row = {
                    "time_s": now,
                    "phase": phase,
                    "robot": robot_state,
                    "object": obj.get_state(robot_state),
                }
                rows.append(row)
                if step % 10 == 0:
                    camera.update_wrist([robot.frame_pose(config.camera.wrist.parent_frame)])
                    rgb = camera.capture(sim)
                    for name, frame in (("main", rgb), ("wrist", camera.wrist_frame)):
                        videos[name].write(np.asarray(frame)[..., :3][..., ::-1])
            print(
                json.dumps({"phase": phase, "time_s": now, "object": rows[-1]["object"]}),
                flush=True,
            )
            for name, frame in (("main", rgb), ("wrist", camera.wrist_frame)):
                cv2.imwrite(
                    str(output / f"{phase}-{name}.png"), np.asarray(frame)[..., :3][..., ::-1]
                )
        checks = evaluate_samples(rows, rows[round(0.5 / 0.005) - 1]["object"]["position"][2])
        result = {
            "scope": "Physical engineering grasp probe; not a benchmark policy or task expert.",
            "robot": robot.description(),
            "asset_sha256": hashlib.sha256(robot.asset_path.read_bytes()).hexdigest(),
            "object_mass_kg": 0.03,
            "arguments": {
                name: str(value) if isinstance(value, Path) else value
                for name, value in vars(args).items()
            },
            "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
            "radius_m": radius,
            "initial_center_m": center[:3].tolist(),
            **hand_closure,
            "object_shape": args.shape,
            "arm_lift_rad": arm_lift.tolist(),
            "checks": checks,
            "passed": all(checks.values()),
            "samples": rows,
        }
        (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        session.exit_code = 0 if result["passed"] else 2
        return session.exit_code
    except BaseException:
        (output / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        for video in videos.values():
            video.release()
        if camera is not None:
            camera.close()
        robot.close()
        session.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, default=2)
    parser.add_argument(
        "--robot-config", type=Path, default=ROOT / "rbench/configs/robots/fr3_sharpa.yaml"
    )
    parser.add_argument(
        "--camera-config", type=Path, default=ROOT / "rbench/configs/cameras/fr3_sharpa.yaml"
    )
    parser.add_argument("--center-local", type=float, nargs=3, default=(0.039, 0.022, 0.126))
    parser.add_argument("--radius", type=float, default=0.024)
    parser.add_argument("--close-scale", type=float, default=0.8)
    parser.add_argument("--shape", choices=("box", "sphere"), default="box")
    parser.add_argument(
        "--arm-initial", type=float, nargs=7, default=(0, 0.5, 0, -1.5, 0, 3.57, 0.8)
    )
    parser.add_argument("--lift-joint2", type=float, default=-0.18)
    args = parser.parse_args(argv)
    if (
        not 0.01 <= args.radius <= 0.05
        or not 0 < args.close_scale <= 1
        or not math.isfinite(args.lift_joint2)
        or abs(args.lift_joint2) > 0.3
        or not all(map(math.isfinite, (*args.center_local, *args.arm_initial)))
    ):
        parser.error("invalid diagnostic geometry")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
