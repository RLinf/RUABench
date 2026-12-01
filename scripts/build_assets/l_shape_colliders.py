"""Match Task 53 L collision hulls to the unchanged beveled visual surface."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull

from scripts.build_assets.source_object_assets import box, clip_polygon, write_json

NAMES = {"part0": "task53_l_unequal", "part1": "task53_l_equal"}


def triangles(mesh):
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    faces = []
    cursor = 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        face = indices[cursor : cursor + count]
        faces.extend([face[0], face[i], face[i + 1]] for i in range(1, count - 1))
        cursor += count
    return points, np.asarray(faces, dtype=int)


def split_hulls(points, faces):
    # x+y=38 mm passes through the re-entrant vertex at every bevel ring.
    # Each half is convex; no bevel is introduced at the internal dividing face.
    result = []
    for sign in [1.0, -1.0]:
        normal = sign * np.array([1.0, 1.0, 0.0])
        limit = sign * 0.038
        fragments = [clip_polygon(t, normal, limit) for t in points[faces]]
        vertices = np.unique(np.concatenate([p for p in fragments if len(p)]).round(11), axis=0)
        hull = ConvexHull(vertices)
        vertices = vertices[hull.vertices]
        hull = ConvexHull(vertices)
        oriented = hull.simplices.copy()
        for i, face in enumerate(oriented):
            a, b, c = vertices[face]
            if np.dot(np.cross(b - a, c - a), hull.equations[i, :3]) < 0:
                oriented[i] = face[[0, 2, 1]]
        result.append((vertices, oriented))
    return result


def record_asset_paths(repo):
    root = repo / "assets/models/mechanisms/catch_assembly"
    paths = {eid: root / "variants" / name / "v2/parameters.yaml" for eid, name in NAMES.items()}
    if not all(p.exists() for p in paths.values()):
        return build(repo)
    coverage = root / "coverage.json"
    data = json.loads(coverage.read_text())
    for eid, path in paths.items():
        data["53"][eid] = str(path.relative_to(repo))
    write_json(coverage, data)
    return paths


def build(repo):
    root = repo / "assets/models/mechanisms/catch_assembly/variants"
    if any((root / n / "v2").exists() for n in NAMES.values()):
        raise FileExistsError("Preserve existing v2 assets; use a new output version")
    for name in NAMES.values():
        src = root / name / "v1"
        dst = root / name / "v2"
        shutil.copytree(src, dst)
        stage = Usd.Stage.Open(str(dst / "asset.usd"))
        visual = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/body_visual"))
        points, faces = triangles(visual)
        hulls = split_hulls(points, faces)
        params = yaml.safe_load((dst / "parameters.yaml").read_text())
        p = params["parameters"]
        p["parts"] = []
        physics = UsdShade.Material.Define(stage, "/Model/collision_material")
        mat = UsdPhysics.MaterialAPI.Apply(physics.GetPrim())
        mat.CreateStaticFrictionAttr(0.6)
        mat.CreateDynamicFrictionAttr(0.5)
        mat.CreateRestitutionAttr(0.0)
        for label, (vertices, facets) in zip(["long", "leg"], hulls, strict=True):
            stage.RemovePrim("/Model/" + label)
            mesh = UsdGeom.Mesh.Define(stage, "/Model/" + label + "/geometry")
            mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in vertices])
            mesh.CreateFaceVertexCountsAttr([3] * len(facets))
            mesh.CreateFaceVertexIndicesAttr(facets.ravel().tolist())
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
            mesh.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
            mesh.GetPrim().CreateAttribute(
                "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
            ).Set(0.00025)
            mesh.GetPrim().CreateAttribute(
                "physxCollision:restOffset", Sdf.ValueTypeNames.Float
            ).Set(0.0)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
                physics, materialPurpose="physics"
            )
            lo, hi = vertices.min(0), vertices.max(0)
            item = box(label, hi - lo, (hi + lo) / 2, p["color"])
            item.update(
                visible=False,
                physics_material={
                    "static_friction": 0.6,
                    "dynamic_friction": 0.5,
                    "restitution": 0.0,
                },
            )
            p["parts"].append(item)
        p["collision_geometry_status"] = (
            "USD convex meshes are authoritative; parts half_size fields describe planning bounds only"
        )
        stage.GetRootLayer().Save()
        (dst / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
        record = json.loads((dst / "asset.json").read_text())
        record.update(version=2, acceptance={"geometry": "authored", "native": "pending"})
        record["collision_representation"] = {
            "kind": "two convex meshes",
            "bevel_m": 0.0008,
            "matches": "body_visual",
            "contact_offset_m": 0.00025,
            "rest_offset_m": 0.0,
        }
        record["adaptations"].append(
            {
                "authorship": "collision hulls split directly from the unchanged visible beveled mesh",
                "split_plane": "x + y = 0.038 m",
                "collision_parts": 2,
                "collision_approximation": "convexHull per convex part",
                "bevel_m": 0.0008,
                "visual_mesh_changed": False,
                "contact_offset_m": 0.00025,
                "rest_offset_m": 0.0,
                "supersedes": "v1 straight-edged box colliders",
            }
        )
        write_json(dst / "asset.json", record)
        print("authored", name, "v2", [(len(v), len(f)) for v, f in hulls], flush=True)
    return record_asset_paths(repo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    a = ap.parse_args()
    build(a.repo.resolve())
