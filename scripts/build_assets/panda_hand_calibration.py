"""Measure native Panda geometry and write offline coverage and grasp-frame evidence."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "assets/models/robots/panda/v1/panda_instanceable.usd"


def native_points():
    stage = Usd.Stage.Open(str(SOURCE))
    cache = UsdGeom.XformCache()
    hand = next(
        p
        for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
        if p.GetName() == "panda_hand"
    )
    inverse = cache.GetLocalToWorldTransform(hand).GetInverse()
    points = []
    paths = []
    for prim in Usd.PrimRange(hand, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
            transform = cache.GetLocalToWorldTransform(prim) * inverse
            points.extend(
                transform.Transform(Gf.Vec3d(v)) for v in UsdGeom.Mesh(prim).GetPointsAttr().Get()
            )
            paths.append(str(prim.GetPath()))
    return np.asarray(points, dtype=float), paths


def author_grasp_frame():
    """Measure the actual native fingertip below the public finger-link midpoint."""
    stage = Usd.Stage.Open(str(SOURCE))
    cache = UsdGeom.XformCache()
    records = []
    for name in ["panda_leftfinger", "panda_rightfinger"]:
        link = next(
            p
            for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
            if p.GetName() == name
        )
        inverse = cache.GetLocalToWorldTransform(link).GetInverse()
        points, paths = [], []
        for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                transform = cache.GetLocalToWorldTransform(prim) * inverse
                points.extend(
                    transform.Transform(Gf.Vec3d(v))
                    for v in UsdGeom.Mesh(prim).GetPointsAttr().Get()
                )
                paths.append(str(prim.GetPath()))
        vertices = np.asarray(points, dtype=float)
        records.append(
            dict(
                link=name,
                source_collider_paths=paths,
                local_min_m=vertices.min(0).tolist(),
                local_max_m=vertices.max(0).tolist(),
                source_collision_points_sha256=hashlib.sha256(vertices.tobytes()).hexdigest(),
            )
        )
    depths = [r["local_max_m"][2] for r in records]
    if abs(depths[0] - depths[1]) > 1e-6:
        raise ValueError(
            "The Task49 symmetric fingertip calibration requires equal native finger lengths"
        )
    folder = ROOT / "assets/models/robots/panda/variants/task49_native_hand_cover/v1"
    data = dict(
        source_usd=str(SOURCE.relative_to(ROOT)),
        source_usd_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        reference="Public finger_mid_position is the average finger-link origin, not the physical fingertip.",
        tip_depth_from_finger_mid_m=min(depths),
        target_cup_overlap_m=0.012,
        fingers=records,
    )
    (folder / "grasp_frame.json").write_text(json.dumps(data, indent=2))
    print("Native fingertip calibration", min(depths), "target cup overlap", 0.012, flush=True)


def make_cover(points, spacing=0.01):
    lower, upper = points.min(0), points.max(0)
    count = np.maximum(np.ceil((upper - lower) / spacing).astype(int), 1)
    half = (upper - lower) / (2 * count)
    axes = [lower[i] + (np.arange(count[i]) + 0.5) * (2 * half[i]) for i in range(3)]
    centers = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    hull = ConvexHull(points)
    normal = hull.equations[:, :3]
    offset = hull.equations[:, 3]
    # Any hull-intersecting cell satisfies these plane tests. Keeping extra
    # corner cells is conservative. Its circumsphere covers the whole cell.
    keep = np.all(centers @ normal.T + offset - np.abs(normal) @ half <= 1e-10, axis=1)
    radius = float(np.linalg.norm(half) + 1e-6)
    return [{"center": p.tolist(), "radius": radius} for p in centers[keep]]


def main():
    points, paths = native_points()
    cover = make_cover(points)
    centers = np.array([s["center"] for s in cover])
    r = np.array([s["radius"] for s in cover])
    deficit = (np.linalg.norm(points[:, None, :] - centers, axis=-1) - r).min(1)
    assert deficit.max() <= 0
    folder = ROOT / "assets/models/robots/panda/variants/task49_native_hand_cover/v1"
    folder.mkdir(parents=True, exist_ok=True)
    data = {
        "source_usd": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "source_collider_paths": paths,
        "native_local_points_m": points.tolist(),
        "spacing_m": 0.01,
        "method": "circumspheres of conservatively retained convex-hull grid cells; solid volume cover",
        "link": "panda_hand",
        "sphere_count": len(cover),
        "maximum_vertex_deficit_m": float(deficit.max()),
        "spheres": cover,
    }
    (folder / "coverage.json").write_text(json.dumps(data, indent=2))
    print("Native hand spheres", len(cover), "radius", r[0], "vertex deficit", deficit.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grasp-only", action="store_true")
    args = parser.parse_args()
    if not args.grasp_only:
        main()
    author_grasp_frame()
