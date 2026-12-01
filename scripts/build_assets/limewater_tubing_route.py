"""Keep fixed gas ports while routing the inlet hose outside the gripper corridor."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.interpolate import PchipInterpolator

from scripts.build_assets.package import refresh_dependencies

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "assets/models/laboratory/limewater_hardware/variants/tubing"
ROUTE = np.array(
    [
        [-0.196, -0.28, 0.281],
        [-0.182, -0.30, 0.265],
        [-0.19, -0.335, 0.18],
        [-0.20, -0.335, 0.08],
        [-0.20, -0.26, 0.05],
        [-0.20, -0.14, 0.05],
        [-0.175, -0.10, 0.05],
        [-0.146, -0.10, 0.05],
    ]
)


def build_clearance_route():
    source, folder = BASE / "v3", BASE / "v4"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    if path.exists():
        raise FileExistsError(path)
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Model")
    root.GetPrim().GetReferences().AddReference("../v3/asset.usd", "/Model")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    prim = stage.GetPrimAtPath("/Model/visual/tubing_meter_to_valve/meter_to_valve")
    mesh = UsdGeom.Mesh(prim)
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    inverse = transform.GetInverse()
    count = len(mesh.GetPointsAttr().Get()) // 12
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ROUTE, axis=0), axis=1))]
    curve = PchipInterpolator(distance, ROUTE, axis=0)
    centers = curve(np.linspace(0, distance[-1], count))
    tangents = np.gradient(centers, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    normal = np.cross(tangents[0], [0, 0, 1])
    normal /= np.linalg.norm(normal)
    points, normals = [], []
    for center, tangent in zip(centers, tangents):
        normal -= tangent * np.dot(normal, tangent)
        normal /= np.linalg.norm(normal)
        binormal = np.cross(tangent, normal)
        for angle in np.arange(12) * 2 * np.pi / 12:
            radial = np.cos(angle) * normal + np.sin(angle) * binormal
            points.append(inverse.Transform(Gf.Vec3d(*(center + 0.003 * radial))))
            normals.append(inverse.TransformDir(Gf.Vec3d(*radial)))
    mesh.GetPointsAttr().Set(points)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation("vertex")
    mesh.CreateExtentAttr([np.min(points, axis=0).tolist(), np.max(points, axis=0).tolist()])
    copied, faces, caps = closed_copy(mesh)
    collider = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/collision/meter_to_valve"))
    collider.GetPointsAttr().Set(copied)
    collider.GetFaceVertexCountsAttr().Set([len(face) for face in faces])
    collider.GetFaceVertexIndicesAttr().Set([i for face in faces for i in face])
    collider.CreateExtentAttr([np.min(copied, axis=0).tolist(), np.max(copied, axis=0).tolist()])
    assert caps == 2
    stage.GetRootLayer().Save()
    recipe = yaml.safe_load((source / "parameters.yaml").read_text())
    (folder / "parameters.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    meta = json.loads((source / "metadata.json").read_text())
    meta["source"]["route_generator"] = "scripts/build_assets/limewater_tubing_route.py"
    meta["source"]["route_version"] = "v4"
    meta["geometry"]["inlet_hose_control_points_m"] = ROUTE.tolist()
    meta["geometry"]["inlet_hose_outer_radius_m"] = 0.003
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    provenance = json.loads((source / "source.json").read_text())
    provenance.update(
        generator="scripts/build_assets/limewater_tubing_route.py",
        scope="Only meter-to-valve hose rerouted with the same ports and radius, visual and collision updated together.",
    )
    (folder / "source.json").write_text(json.dumps(provenance, indent=2) + "\n")
    manifest = deepcopy(json.loads((source / "asset.json").read_text()))
    manifest["version"] = 4
    manifest.pop("dependencies", None)
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    print("GAS_ROUTE_GRIPPER_CLEARANCE_READY", folder)


def closed_copy(mesh):
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())
    points = [transform.Transform(Gf.Vec3d(*p)) for p in mesh.GetPointsAttr().Get()]
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    faces, cursor = [], 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        faces.append(indices[cursor : cursor + count])
        cursor += count
    edges = defaultdict(list)
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            edges[tuple(sorted((a, b)))].append((a, b))
    following = {a: b for pairs in edges.values() if len(pairs) == 1 for a, b in pairs}
    caps = []
    while following:
        start = next(iter(following))
        loop, current = [start], following.pop(start)
        while current != start:
            loop.append(current)
            current = following.pop(current)
        caps.append(list(reversed(loop)))
    faces.extend(caps)
    counts = Counter(
        tuple(sorted((a, b))) for face in faces for a, b in zip(face, face[1:] + face[:1])
    )
    if not counts or any(count != 2 for count in counts.values()):
        raise ValueError("Gas-route collider must be a closed manifold")
    return points, faces, len(caps)


def build_collision_meshes():
    source = BASE / "v2"
    folder = BASE / "v3"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing version: {path}")
    old = Usd.Stage.Open(str(source / "asset.usd"))
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Model")
    root.GetPrim().GetReferences().AddReference("../v2/asset.usd", "/Model")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    records = []
    for prim in old.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or "flow_arrow" in str(prim.GetPath()):
            continue
        points, faces, caps = closed_copy(UsdGeom.Mesh(prim))
        mesh = UsdGeom.Mesh.Define(stage, "/Model/collision/" + prim.GetName())
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
        mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
        mesh.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        mesh.GetPrim().CreateAttribute(
            "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
        ).Set(0.0004)
        mesh.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(
            0.0
        )
        records.append(
            {
                "name": prim.GetName(),
                "prim_path": str(mesh.GetPath()),
                "source_visual_prim": str(prim.GetPath()),
                "collision": True,
                "visible": False,
                "approximation": "none",
                "closed_manifold": True,
                "end_caps_added": caps,
                "vertices": len(points),
                "faces": len(faces),
            }
        )
    assert len(records) == 6
    stage.GetRootLayer().Save()
    recipe = yaml.safe_load((source / "parameters.yaml").read_text())
    recipe["parameters"]["collision_meshes"] = records
    (folder / "parameters.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    metadata = deepcopy(json.loads((source / "metadata.json").read_text()))
    metadata["physics"].update(collision_mesh_count=6, rigid_route_approximation=True)
    metadata["passive"]["functions"] = [
        "Fixed gas-route exterior blocks robot traversal",
        "Rigid check-valve housing and glass dip tube",
        "Visible gas route and submerged outlet retained",
    ]
    metadata["passive"]["limitations"] = [
        "Hoses are fixed rigid obstacles; not deformable or pullable",
        "Small end cross-sections closed only in invisible collision copies",
    ]
    metadata["source"]["collision_generator"] = "scripts/build_assets/limewater_tubing_collision.py"
    metadata["source"]["collision_version"] = "v3"
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    source_record = {
        "generator": "scripts/build_assets/limewater_tubing_collision.py",
        "visual_source": "../v2/asset.usd",
        "visual_source_sha256": hashlib.sha256((source / "asset.usd").read_bytes()).hexdigest(),
        "scope": "Existing parameterized route retained, adding closed collision-only exterior copies.",
    }
    (folder / "source.json").write_text(json.dumps(source_record, indent=2) + "\n")
    manifest = {
        "asset_id": "limewater_fixed_gas_route",
        "version": 3,
        "family": "limewater_fixed_gas_route",
        "variant": "laboratory_baseline_physical_materials_graphite",
        "category": "tools",
        "units": "m_kg_s",
        "usd": "asset.usd",
        "parameters": "parameters.yaml",
        "metadata": "metadata.json",
        "source": "source.json",
        "license": "Apache-2.0",
        "files": ["asset.usd", "parameters.yaml", "metadata.json", "source.json"],
        "acceptance": {
            "collision_overlay": "not_checked",
            "functions": "not_checked",
            "robot_video": "not_checked",
        },
    }
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    print("FIXED_GAS_ROUTE_COLLISIONS_READY", folder, len(records))


def build_endpoint_route():
    folder = BASE / "v2"
    folder.mkdir(parents=True, exist_ok=True)
    source = folder.parent / "v1"
    stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
    root = stage.DefinePrim("/Model", "Xform")
    stage.SetDefaultPrim(root)
    root.GetReferences().AddReference("../v1/asset.usd", "/Model")
    visual = stage.OverridePrim("/Model/visual")
    visual.GetReferences().SetReferences(
        [Sdf.Reference("../../../designs/baseline/v3/tubing.usdc", "/Model")]
    )
    stage.GetRootLayer().Save()
    parameters = yaml.safe_load((source / "parameters.yaml").read_text())
    (folder / "parameters.yaml").write_text(yaml.safe_dump(parameters, sort_keys=False))
    meta = json.loads((source / "metadata.json").read_text())
    meta["source"] = {
        "type": "parameterized authoring",
        "generator": "scripts/build_assets/limewater_geometry.py",
        "version": "v3",
        "meter_position_m": [-0.22, -0.28, 0.8],
    }
    meta["passive"] = {"functions": ["fixed visual gas route; not deformable or pullable"]}
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("ENDPOINT_TUBING_READY")


def main():
    parser = argparse.ArgumentParser(
        description="Build the fixed gas route, closed collisions and gripper clearance in order."
    )
    parser.parse_args()
    build_endpoint_route()
    build_collision_meshes()
    build_clearance_route()


if __name__ == "__main__":
    main()
