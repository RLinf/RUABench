"""Fit hidden convex contact pieces to each source tray's curved visual shell."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt
from scipy.spatial import ConvexHull

from scripts.build_assets.asset_paths import authoring_library
from scripts.build_assets.package import refresh_dependencies


def visual_triangles(stage):
    root = stage.GetDefaultPrim()
    matrix = np.asarray(UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0))
    inverse = np.linalg.inv(matrix)
    scale = np.linalg.norm(matrix[:3, :3], axis=1)
    triangles = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == "invisible":
            continue
        if UsdGeom.Imageable(prim).ComputePurpose() not in ["default", "render"]:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        transform = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)) @ inverse
        points = (points @ transform[:3, :3] + transform[3, :3]) * scale
        faces, cursor = [], 0
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        for size in mesh.GetFaceVertexCountsAttr().Get():
            face = indices[cursor : cursor + size]
            cursor += size
            faces.extend([face[0], face[j], face[j + 1]] for j in range(1, size - 1))
        triangles.append(points[np.asarray(faces)])
    return np.concatenate(triangles), scale


def clip_polygon(points, normal, value):
    result = []
    for a, b in zip(points, points[1:] + points[:1]):
        da, db = np.dot(a, normal) - value, np.dot(b, normal) - value
        if da >= -1e-10:
            result.append(a)
        if (da > 0 and db < 0) or (da < 0 and db > 0):
            result.append(a + (b - a) * da / (da - db))
    return result


def cell_points(triangles, a, b, low, high):
    planes = [
        (np.array([-np.sin(a), np.cos(a), 0]), 0),
        (np.array([np.sin(b), -np.cos(b), 0]), 0),
        (np.array([0, 0, 1]), low),
        (np.array([0, 0, -1]), -high),
    ]
    selected = np.ones(len(triangles), dtype=bool)
    for n, value in planes:
        selected &= ((triangles @ n) >= value - 1e-10).any(axis=1)
    points = []
    for tri in triangles[selected]:
        poly = list(tri)
        for n, value in planes:
            if not poly:
                break
            poly = clip_polygon(poly, n, value)
        points.extend(poly)
    return np.unique(np.round(points, 4), axis=0) if points else np.empty((0, 3))


def wall_cells(triangles, a, b, low, high, boundary, floor, depth=0):
    points = cell_points(triangles, a, b, low, high)
    if len(points) < 4 or np.linalg.matrix_rank(points - points[0], tol=1e-9) < 3:
        return []
    if low <= floor + 0.000501:
        anchors = []
        planes = [np.array([-np.sin(a), np.cos(a)]), np.array([np.sin(b), -np.cos(b)])]
        for first, last in zip(boundary, np.roll(boundary, -1, axis=0)):
            t0, t1 = 0.0, 1.0
            direction = last - first
            for normal in planes:
                value = np.dot(first, normal)
                rate = np.dot(direction, normal)
                if abs(rate) < 1e-12:
                    if value < -1e-10:
                        t0, t1 = 1.0, 0.0
                elif rate > 0:
                    t0 = max(t0, -value / rate)
                else:
                    t1 = min(t1, -value / rate)
            if t0 <= t1:
                anchors.extend(
                    [[*(first + t0 * direction), floor], [*(first + t1 * direction), floor]]
                )
        if anchors:
            points = np.vstack([points, np.asarray(anchors)])
    hull = ConvexHull(points)
    points = points[hull.vertices]
    if high - low <= 0.004 and len(points) <= 64:
        return [points]
    if depth >= 12:
        raise ValueError("Could not fit a bounded native convex piece")
    if high - low > 0.002:
        mid = (low + high) / 2
        return wall_cells(triangles, a, b, low, mid, boundary, floor, depth + 1) + wall_cells(
            triangles, a, b, mid, high, boundary, floor, depth + 1
        )
    mid = (a + b) / 2
    return wall_cells(triangles, a, mid, low, high, boundary, floor, depth + 1) + wall_cells(
        triangles, mid, b, low, high, boundary, floor, depth + 1
    )


def prepare(root, variant):
    family = root / "assets/models/containers/shipping_tray"
    old, new = family / f"variants/{variant}/v1", family / f"variants/{variant}/v2"
    if new.exists():
        raise FileExistsError(new)
    new.mkdir(parents=True)
    original = Usd.Stage.Open(str(old / "asset.usd"))
    triangles, scale = visual_triangles(original)
    params = yaml.safe_load((old / "parameters.yaml").read_text())
    p = params["parameters"]
    floor = p["support_height_m"]
    stage = Usd.Stage.CreateNew(str(new / "asset.usd"))
    model = UsdGeom.Xform.Define(stage, "/Model")
    model.GetPrim().GetReferences().AddReference("../v1/asset.usd")
    stage.SetDefaultPrim(model.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    for prim in Usd.PrimRange(model.GetPrim()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    flat = triangles[
        (np.ptp(triangles[:, :, 2], axis=1) < 1e-5)
        & (abs(triangles[:, :, 2].mean(axis=1) - floor) < 1e-4)
    ]
    xy = np.unique(np.round(flat[:, :, :2].reshape(-1, 2), 4), axis=0)
    xy = xy[ConvexHull(xy).vertices]
    boundary = xy.copy()
    bottom = float(triangles[:, :, 2].min())
    surface = []
    for a, b in zip(xy, np.roll(xy, -1, axis=0)):
        # Floor fan follows the boundary of the actual flat inner support area.
        surface.append([[0, 0, floor], [*a, floor], [*b, floor]])
    surface = np.asarray(surface)
    cells = []
    for i in range(8):
        a, b = i * 2 * np.pi / 8, (i + 1) * 2 * np.pi / 8
        points = cell_points(surface, a, b, floor - 0.0001, floor + 0.0001)
        xy = points[:, :2]
        cells.append(
            (
                "floor",
                np.vstack(
                    [np.c_[xy, np.full(len(xy), bottom)], np.c_[xy, np.full(len(xy), floor)]]
                ),
            )
        )
    for i in range(32):
        a, b = i * 2 * np.pi / 32, (i + 1) * 2 * np.pi / 32
        cells.extend(
            ("wall", p)
            for p in wall_cells(
                triangles, a, b, floor + 0.0005, float(triangles[:, :, 2].max()), boundary, floor
            )
        )
    pieces = []
    for index, (kind, points) in enumerate(cells):
        hull = ConvexHull(points)
        points = points[hull.vertices]
        hull = ConvexHull(points)
        faces = hull.simplices.copy()
        if len(points) > 64:
            raise ValueError(f"{kind}: native hull budget exceeded")
        for face in faces:
            a, b, c = points[face]
            if np.dot(np.cross(b - a, c - a), (a + b + c) / 3 - points.mean(axis=0)) < 0:
                face[1], face[2] = face[2], face[1]
        mesh = UsdGeom.Mesh.Define(stage, f"/Model/ContactGeometry/{kind}_{index:03d}")
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v) for v in points / scale]))
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdGeom.Imageable(mesh).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        mesh.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        mesh.GetPrim().CreateAttribute(
            "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
        ).Set(0.001)
        mesh.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(
            0.0003
        )
        pieces.append(dict(prim=str(mesh.GetPath()), vertices=len(points)))
    UsdPhysics.MassAPI.Apply(model.GetPrim()).CreateDiagonalInertiaAttr(Gf.Vec3f(0))
    stage.GetRootLayer().Save()
    # Keep the annotated cavity envelope. A conservative pickup rectangle is
    # not the container boundary used to accept a supported carton footprint.
    source_meta = json.loads((old / "metadata.json").read_text())
    p["interior_half_size"] = list(source_meta["features"]["interior_half_size_m"])
    for part in p["parts"]:
        part["collision"] = False
    (new / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    manifest = json.loads((old / "asset.json").read_text())
    manifest.update(
        version=2, files=["asset.usd", "parameters.yaml", "metadata.json", "asset.json"]
    )
    manifest["acceptance"] = dict(
        collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
    )
    manifest["provenance"] = copy.deepcopy(manifest["provenance"])
    manifest["provenance"]["adaptation"] = [
        "Original visual mesh, texture, scale and explicit mass retained.",
        "Replace five rectangular colliders with floor and adaptive wall convex pieces clipped from the visible shell.",
        "Retain the annotated cavity envelope for containment; no external visual resizing.",
    ]
    manifest.setdefault("units", "m_kg_s")
    manifest.setdefault("metadata", "metadata.json")
    (new / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    meta = json.loads((old / "metadata.json").read_text())
    meta.pop("native_task_evidence", None)
    meta["acceptance"] = dict(collision="not_checked", native="not_checked")
    meta["collision_geometry"] = dict(
        method="visible_shell_angular_convex_partition",
        floor_pieces=8,
        wall_pieces=len(pieces) - 8,
        max_vertices=max(x["vertices"] for x in pieces),
        vertex_rounding_m=0.0001,
        contact_offset_m=0.001,
        rest_offset_m=0.0003,
        max_wall_band_height_m=0.004,
        pieces=pieces,
    )
    for key in ("physics", "visual", "geometry", "active", "passive"):
        meta.setdefault(key, {})
    (new / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    refresh_dependencies(new / "asset.json")
    print(
        variant,
        "pieces",
        len(pieces),
        "max vertices",
        max(x["vertices"] for x in pieces),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        required=True,
        help="Staging tree containing assets/; never the production checkout",
    )
    args = parser.parse_args()
    try:
        root = authoring_library(args.library, Path(__file__).resolve().parents[2])
    except ValueError as error:
        parser.error(str(error))
    for variant in ["robodojo_packing", "robodojo_packing_white"]:
        prepare(root, variant)
