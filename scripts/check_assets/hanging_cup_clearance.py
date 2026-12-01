"""Static clearance at a source-derived cup grasp; native rollout is still required."""

import json
from math import cos, pi, sin
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from rbench.task.tasks.w_u07 import bundle as bundle
from rbench.task.tasks.w_u07 import geometry as geometry
from scripts.build_assets.panda_hand_calibration import SOURCE, native_points


def finger_points():
    stage = Usd.Stage.Open(str(SOURCE))
    cache = UsdGeom.XformCache()
    result = {}
    hand = next(
        p
        for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
        if p.GetName() == "panda_hand"
    )
    hand_inverse = cache.GetLocalToWorldTransform(hand).GetInverse()
    for name, opening in [("panda_leftfinger", 0.04), ("panda_rightfinger", -0.04)]:
        root = next(
            p
            for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
            if p.GetName() == name
        )
        inverse = cache.GetLocalToWorldTransform(root).GetInverse()
        transform = cache.GetLocalToWorldTransform(root) * hand_inverse
        points = []
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                matrix = cache.GetLocalToWorldTransform(prim) * inverse
                points.extend(
                    matrix.Transform(Gf.Vec3d(v)) for v in UsdGeom.Mesh(prim).GetPointsAttr().Get()
                )
        result[name] = (np.asarray(points), opening, float(transform.ExtractTranslation()[2]))
    return result


def overlap(a, b):
    equations = np.concatenate([ConvexHull(a).equations, ConvexHull(b).equations])
    result = linprog(
        [0, 0, 0],
        A_ub=equations[:, :3],
        b_ub=-equations[:, 3],
        bounds=[(None, None)] * 3,
        method="highs",
    )
    if result.status not in [0, 2]:
        raise ValueError(result.message)
    return result.status == 0


def inspect(mug, yaw, clearance):
    palm, _ = native_points()
    fingers = finger_points()
    info = geometry(mug)
    finger_mid = np.asarray(info["body_grasp_local_m"]) + [0, 0, clearance]
    rotation = np.array([[cos(yaw), sin(yaw), 0], [sin(yaw), -cos(yaw), 0], [0, 0, -1]])
    depth = next(iter(fingers.values()))[2]
    hand = finger_mid - rotation.dot([0, 0, depth])
    shapes = {"panda_hand": palm.dot(rotation.T) + hand}
    shapes.update(
        {
            name: points.dot(rotation.T) + finger_mid + rotation.dot([0, opening, 0])
            for name, (points, opening, _) in fingers.items()
        }
    )
    cup = Usd.Stage.Open(str(bundle(mug) / "asset.usd"))
    pieces = [
        (str(p.GetName()), np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=float))
        for p in cup.Traverse()
        if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)
    ]
    collisions = {name: [] for name in shapes}
    for name, points in shapes.items():
        low, high = points.min(0), points.max(0)
        for identity, vertices in pieces:
            if np.any(vertices.max(0) < low) or np.any(vertices.min(0) > high):
                continue
            if overlap(points, vertices):
                collisions[name].append(identity)
    return dict(
        mug=mug,
        yaw_rad=yaw,
        clearance_m=clearance,
        initial_open_finger_gap_m=0.08,
        collisions=collisions,
    )


if __name__ == "__main__":
    rows = []
    for mug in ["M01", "M02", "M04"]:
        g = geometry(mug)
        for degrees in [-35, 0, 35]:
            clearance = (
                g["bounds_max_m"][2] - g["body_grasp_local_m"][2] + 0.05384900048375141 - 0.012
            )
            row = inspect(mug, degrees * pi / 180, clearance)
            rows.append(row)
            print(json.dumps(row), flush=True)
    target = Path("outputs/task49-grasp-diagnostics/static-pad-clearance.json")
    target.write_text(json.dumps(rows, indent=2))
