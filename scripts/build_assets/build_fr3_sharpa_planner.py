"""Derive the planning URDF from the pinned composed FR3/Wave01 USD.

Normal installation uses --urdf-only and preserves the reviewed, versioned
planning YAML. Regenerating that YAML requires an explicit fitted sphere file;
coarse AABB spheres are never silently substituted for the reviewed model.
Run with pxr, numpy, scipy and PyYAML. Mesh export additionally uses trimesh.
"""

from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET
from itertools import product
from math import radians
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation


def transform(position, quaternion):
    matrix = np.eye(4)
    imaginary = quaternion.GetImaginary()
    matrix[:3, :3] = Rotation.from_quat([*imaginary, quaternion.GetReal()]).as_matrix()
    matrix[:3, 3] = position
    return matrix


def origin(element, matrix):
    ET.SubElement(
        element,
        "origin",
        {
            "xyz": " ".join(f"{x:.12g}" for x in matrix[:3, 3]),
            "rpy": " ".join(
                f"{x:.12g}" for x in Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz")
            ),
        },
    )


def collision_spheres(body, mesh_directory=None):
    body_inverse = (
        UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    )
    result = []
    for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not prim.IsA(UsdGeom.Mesh):
            raise ValueError(f"unsupported collider: {prim.GetPath()}")
        matrix = (
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            * body_inverse
        )
        points = np.asarray(
            [matrix.Transform(Gf.Vec3d(*p)) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
        )
        if mesh_directory is not None:
            import trimesh

            mesh = UsdGeom.Mesh(prim)
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            faces, offset = [], 0
            for count in mesh.GetFaceVertexCountsAttr().Get():
                polygon = indices[offset : offset + count]
                faces.extend((polygon[0], polygon[i], polygon[i + 1]) for i in range(1, count - 1))
                offset += count
            mesh_directory.mkdir(parents=True, exist_ok=True)
            trimesh.Trimesh(vertices=points, faces=faces, process=False).export(
                mesh_directory / (body.GetName() + ".ply")
            )
        low, high = points.min(axis=0), points.max(axis=0)
        step = 0.04 if body.GetName().startswith("fr3_") else 0.018
        counts = np.maximum(1, np.ceil((high - low) / step).astype(int))
        width = (high - low) / counts
        radius = float(np.linalg.norm(width) / 2 + 0.0001)
        for index in product(*(range(int(n)) for n in counts)):
            center = low + (np.asarray(index) + 0.5) * width
            result.append({"center": center.tolist(), "radius": radius})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-directory", type=Path, required=True)
    parser.add_argument(
        "--urdf-only", action="store_true", help="preserve the versioned planner YAML"
    )
    parser.add_argument("--config-output", type=Path)
    parser.add_argument("--sphere-cover", type=Path)
    parser.add_argument("--export-meshes", action="store_true")
    args = parser.parse_args()
    if not args.urdf_only and (args.config_output is None or args.sphere_cover is None):
        parser.error("use --urdf-only, or provide both --config-output and --sphere-cover")
    if args.urdf_only and (args.config_output is not None or args.sphere_cover is not None):
        parser.error("--urdf-only cannot be combined with planner YAML regeneration")
    stage = Usd.Stage.Open(str(args.asset_directory / "FR3_Sharpa_right.usd"))
    if stage.GetCompositionErrors():
        raise ValueError("cannot export an incomplete composed asset")
    bodies = {str(p.GetPath()): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = [UsdPhysics.Joint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
    robot = ET.Element("robot", name="fr3_sharpa")
    for body in bodies.values():
        ET.SubElement(robot, "link", name=body.GetName())
    movable = []
    fixed_pairs, joint_pairs = [], []
    fk = {"fr3_link0": np.eye(4)}
    pending = []
    for joint in joints:
        targets0, targets1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not targets0:  # Fixed root to the world is not part of the URDF tree.
            continue
        if len(targets0) != 1 or len(targets1) != 1:
            raise ValueError(f"ambiguous joint bodies: {joint.GetPath()}")
        parent, child = bodies[str(targets0[0])].GetName(), bodies[str(targets1[0])].GetName()
        p = joint.GetPrim()
        kind = "revolute" if p.IsA(UsdPhysics.RevoluteJoint) else "fixed"
        if kind == "fixed" and not p.IsA(UsdPhysics.FixedJoint):
            raise ValueError(f"unsupported joint: {p.GetPath()}")
        t0 = transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
        t1 = transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
        if kind == "revolute" and not np.allclose(t1[:3, 3], 0.0, atol=1e-6):
            raise ValueError("revolute body1 translation needs a separate joint frame")
        t = t0 @ np.linalg.inv(t1)
        element = ET.SubElement(robot, "joint", name=p.GetName(), type=kind)
        ET.SubElement(element, "parent", link=parent)
        ET.SubElement(element, "child", link=child)
        origin(element, t)
        pending.append((parent, child, t))
        joint_pairs.append((parent, child))
        if kind == "revolute":
            movable.append(p.GetName())
            revolute = UsdPhysics.RevoluteJoint(p)
            axis = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}[revolute.GetAxisAttr().Get()]
            # USD joint axes live in the joint frame. URDF rotates in the child
            # link frame, so convert the axis using the body1 joint orientation.
            child_axis = t1[:3, :3] @ axis
            ET.SubElement(element, "axis", xyz=" ".join(f"{x:.12g}" for x in child_axis))
            force = UsdPhysics.DriveAPI(p, "angular").GetMaxForceAttr().Get()
            speed = p.GetAttribute("physxJoint:maxJointVelocity").Get()
            if force is None or speed is None:
                raise ValueError(f"missing effort/velocity limit: {p.GetName()}")
            ET.SubElement(
                element,
                "limit",
                {
                    "lower": str(radians(revolute.GetLowerLimitAttr().Get())),
                    "upper": str(radians(revolute.GetUpperLimitAttr().Get())),
                    "effort": str(force),
                    "velocity": str(radians(speed)),
                },
            )
        else:
            fixed_pairs.append((parent, child))
    while pending:
        progress = False
        for record in pending[:]:
            parent, child, t = record
            if parent in fk:
                fk[child] = fk[parent] @ t
                pending.remove(record)
                progress = True
        if not progress:
            raise ValueError("USD joints do not form a rooted kinematic tree")
    max_translation_error = max_rotation_error = 0.0
    root_inverse = (
        UsdGeom.Xformable(next(p for p in bodies.values() if p.GetName() == "fr3_link0"))
        .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        .GetInverse()
    )
    for body in bodies.values():
        measured = np.array(
            UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            * root_inverse
        ).T
        expected = fk[body.GetName()]
        max_translation_error = max(
            max_translation_error, float(np.linalg.norm(measured[:3, 3] - expected[:3, 3]))
        )
        max_rotation_error = max(
            max_rotation_error,
            float(Rotation.from_matrix(measured[:3, :3] @ expected[:3, :3].T).magnitude()),
        )
    # Published joint frames and authored mesh transforms have small float32
    # differences. Check within 20 um / 0.001 rad and report the measured error.
    if max_translation_error > 2e-5 or max_rotation_error > 1e-3:
        raise ValueError(
            f"export FK differs from USD: {max_translation_error}, {max_rotation_error}"
        )
    ET.indent(robot)
    urdf = args.asset_directory / "fr3_sharpa_planner.urdf"
    ET.ElementTree(robot).write(urdf, encoding="utf-8", xml_declaration=True)
    if args.export_meshes:
        for body in bodies.values():
            collision_spheres(body, args.asset_directory / "planner_meshes")
    if args.urdf_only:
        print(
            json.dumps(
                {
                    "urdf": str(urdf),
                    "movable_joints": len(movable),
                    "rest_pose_max_translation_error_m": max_translation_error,
                    "rest_pose_max_rotation_error_rad": max_rotation_error,
                    "planner_yaml_modified": False,
                },
                indent=2,
            )
        )
        return
    covers = {
        body.GetName(): collision_spheres(body, args.asset_directory / "planner_meshes")
        for body in bodies.values()
    }
    covers = {name: values for name, values in covers.items() if values}
    cover_description = "conservative collision-mesh AABB grid; live planner validation pending"
    if args.sphere_cover is not None:
        fitted = json.loads(args.sphere_cover.read_text())
        if set(fitted["spheres"]) != set(covers):
            raise ValueError("fitted spheres do not cover the collision body set")
        covers = fitted["spheres"]
        cover_description = (
            "cuRobo MorphIt fit to actual collision meshes; locked-hand rigid composite; "
            f"see {args.sphere_cover.name}"
        )
    # Fixed-connected bodies form one physical assembly. Connected assemblies
    # are excluded exactly as joint collision-disabled bodies in the simulator.
    group = {p.GetName(): p.GetName() for p in bodies.values()}
    for parent, child in fixed_pairs:
        old, new = group[child], group[parent]
        group = {name: new if value == old else value for name, value in group.items()}
    adjacent = {frozenset((group[a], group[b])) for a, b in joint_pairs}
    ignore = {
        a: [
            b
            for b in covers
            if b != a
            and (
                group[a] == group[b]
                or frozenset((group[a], group[b])) in adjacent
                # All 22 hand joints are locked at their measured positions for
                # this arm-only planner. Hand-internal distances cannot change
                # along a seven-arm-joint path; treat the locked hand as one
                # rigid composite. Keep hand-arm and hand-world collision checks.
                or (a.startswith("right_") and b.startswith("right_"))
            )
        ]
        for a in covers
    }
    arm = [f"fr3_joint{i}" for i in range(1, 8)]
    hand = [name for name in movable if name not in arm]
    names = arm + hand
    initial = [0.0, 0.0, 0.0, radians(-130), 0.0, np.pi, 0.0] + [0.0] * len(hand)
    config = {
        "robot_cfg": {
            "kinematics": {
                "format_version": 2.0,
                "urdf_path": os.path.relpath(urdf, args.config_output.parent),
                "asset_root_path": os.path.relpath(args.asset_directory, args.config_output.parent),
                "base_link": "fr3_link0",
                "tool_frames": ["right_hand_C_MC"],
                "collision_link_names": list(covers) + ["attached_object"],
                "mesh_link_names": [],
                "collision_spheres": covers,
                "collision_sphere_buffer": 0.0,
                "grasp_contact_link_names": [name for name in covers if name.startswith("right_")]
                + ["attached_object"],
                "extra_collision_spheres": {"attached_object": 4},
                "extra_links": {
                    "attached_object": {
                        "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
                        "joint_name": "attach_joint",
                        "joint_type": "FIXED",
                        "link_name": "attached_object",
                        "parent_link_name": "right_hand_C_MC",
                    }
                },
                "lock_joints": dict.fromkeys(hand, 0.0),
                "self_collision_buffer": dict.fromkeys(list(covers) + ["attached_object"], 0.0),
                "self_collision_ignore": ignore,
                "use_global_cumul": True,
                "cspace": {
                    "joint_names": names,
                    "default_joint_position": initial,
                    "cspace_distance_weight": [1] * len(names),
                    "null_space_weight": [1] * len(names),
                    "max_acceleration": 15.0,
                    "max_jerk": 500.0,
                },
            }
        }
    }
    args.config_output.parent.mkdir(parents=True, exist_ok=True)
    args.config_output.write_text(yaml.safe_dump(config, sort_keys=False))
    report = {
        "movable_joints": len(movable),
        "arm_joints": len(arm),
        "hand_joints": len(hand),
        "collision_bodies": len(covers),
        "collision_spheres": sum(map(len, covers.values())),
        "rest_pose_max_translation_error_m": max_translation_error,
        "rest_pose_max_rotation_error_rad": max_rotation_error,
        "collision_cover": cover_description,
    }
    (args.asset_directory / "PLANNER_BUILD.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
