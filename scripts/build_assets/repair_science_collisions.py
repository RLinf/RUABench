"""Create v2 candidates for missing beaker lips and separation outlet collisions.

Keeps v1 immutable. Visible geometry, mass, grasp references and process settings
are preserved. Supplemental convex hulls follow only the protruding beaker lip;
static outlet walls use hollow triangle meshes rather than a solid plug.
"""

import argparse
import json
import math
import shutil

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull

from scripts.build_assets.geometry import physx
from scripts.build_assets.mixing_assets import ROOT
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register


def lip_colliders(stage, metadata):
    glass = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/glass/geometry"))
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(glass.GetPrim()))
    vertices = np.asarray(glass.GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3]
    height = metadata["geometry"]["height_m"]
    radius = metadata["geometry"]["radius_m"]
    rim = metadata["geometry"]["liquid_vessel"]["rim_m"]
    indices = list(glass.GetFaceVertexIndicesAttr().Get())
    groups = {}
    offset = 0
    # Sector patches include inner and outer glass surfaces. Partitioning avoids
    # bridging the pouring trough with one convex hull over the whole lip.
    for count in glass.GetFaceVertexCountsAttr().Get():
        face = indices[offset : offset + count]
        offset += count
        a = vertices[face]
        if a[:, 2].min() < rim - height * 0.13 or a[:, 0].min() > -radius * 1.02:
            continue
        center = a.mean(0)
        angle = math.atan2(center[1], -center[0])
        sector = math.floor(angle / (math.pi / 32))
        groups.setdefault(sector, set()).update(face)
    records = []
    for sector, ids in sorted(groups.items()):
        points = vertices[sorted(ids)]
        hull = ConvexHull(points)
        # Keep only hull vertices and orient the triangle winding outwards.
        faces = hull.simplices.copy()
        for i, face in enumerate(faces):
            a, b, c = points[face]
            if np.dot(np.cross(b - a, c - a), hull.equations[i, :3]) < 0:
                faces[i] = face[::-1]
        name = f"collision_lip_{len(records):02d}"
        path = "/Model/" + name
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr(faces.flatten().tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        physx(
            mesh.GetPrim(),
            "PhysxCollisionAPI",
            {
                "physxCollision:contactOffset": (Sdf.ValueTypeNames.Float, 0.0002),
                "physxCollision:restOffset": (Sdf.ValueTypeNames.Float, 0.0),
            },
        )
        material, _ = UsdShade.MaterialBindingAPI(
            stage.GetPrimAtPath("/Model/collision_wall_0/geometry")
        ).ComputeBoundMaterial("physics")
        if material:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
                material, materialPurpose="physics"
            )
        records.append({"path": path, "vertices": len(points), "faces": len(faces)})
    assert records
    return records


def hollow_outlet(stage, path, radius, half_height):
    # Exact static annular mesh: keep the existing outlet appearance and leave
    # the lumen open. A convex cylinder would seal this functional opening.
    n = 32
    inner = radius * 0.70
    points = [
        (r * math.cos(i * 2 * math.pi / n), r * math.sin(i * 2 * math.pi / n), z)
        for r in (radius, inner)
        for z in (-half_height, half_height)
        for i in range(n)
    ]
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.extend(
            [
                [i, j, n + j, n + i],
                [2 * n + j, 2 * n + i, 3 * n + i, 3 * n + j],
                [i, 2 * n + i, 2 * n + j, j],
                [n + j, 3 * n + j, 3 * n + i, n + i],
            ]
        )
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
    physx(
        mesh.GetPrim(),
        "PhysxCollisionAPI",
        {
            "physxCollision:contactOffset": (Sdf.ValueTypeNames.Float, 0.0002),
            "physxCollision:restOffset": (Sdf.ValueTypeNames.Float, 0.0),
        },
    )
    return {"path": path, "inner_radius_m": inner, "outer_radius_m": radius}


def build(source):
    target = source.with_name("v2")
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target)
    meta = json.loads((target / "metadata.json").read_text())
    manifest = json.loads((target / "asset.json").read_text())
    params = yaml.safe_load((target / "parameters.yaml").read_text())
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    family = manifest["family"]
    if family == "transfer_beaker":
        records = lip_colliders(stage, meta)
        description = "Original floor and wall colliders plus sector hulls of the visible pouring lip; open cavity retained."
    elif family == "status_beacon":
        path = "/Model/light/geometry"
        lens = stage.GetPrimAtPath(path)
        UsdPhysics.CollisionAPI.Apply(lens).CreateCollisionEnabledAttr(True)
        if lens.IsA(UsdGeom.Mesh):
            UsdPhysics.MeshCollisionAPI.Apply(lens).CreateApproximationAttr("convexHull")
        material = UsdShade.Material(stage.GetPrimAtPath("/Model/light/Material"))
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(1.0)
        physics.CreateDynamicFrictionAttr(1.0)
        physics.CreateRestitutionAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(lens).Bind(material, materialPurpose="physics")
        next(p for p in params["parameters"]["parts"] if p["name"] == "light")["collision"] = True
        records = [{"path": path, "geometry": lens.GetTypeName()}]
        description = "Enable solid indicator-lens collision on the unchanged visible geometry."
    else:
        parent = "/Model/outlet" if family == "separatory_funnel" else "/Model/fixed/outlet_tip"
        cylinder = UsdGeom.Cylinder(stage.GetPrimAtPath(parent + "/geometry"))
        records = [
            hollow_outlet(
                stage,
                parent + "/collision_wall",
                float(cylinder.GetRadiusAttr().Get()),
                float(cylinder.GetHeightAttr().Get()) / 2,
            )
        ]
        description = "Hollow static outlet-wall collision; visible tube and open lumen retained."
    stage.GetRootLayer().Save()
    # Explicit native USD selection avoids accidentally rebuilding the old
    # primitive recipe, which cannot represent the supplemental hull geometry.
    params["parameters"]["usd_path"] = "asset.usd"
    (target / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    meta["collision_revision"] = {"version": 2, "description": description, "supplemental": records}
    (target / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest.update(
        version=2,
        author_script="scripts/build_assets/repair_science_collisions.py",
        acceptance=dict.fromkeys(("collision_overlay", "functions", "robot_video"), "not_checked"),
    )
    (target / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(target / "asset.json")
    return target


def fit_funnel_connector(source):
    """End the connector at the valve seat, above its rotating spindle."""
    target = source.with_name("v3")
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target)
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    outlet = stage.GetPrimAtPath("/Model/outlet")
    xform = UsdGeom.Xformable(outlet)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.004))
    cylinder = UsdGeom.Cylinder(stage.GetPrimAtPath("/Model/outlet/geometry"))
    cylinder.GetHeightAttr().Set(0.008)
    stage.RemovePrim("/Model/outlet/collision_wall")
    record = hollow_outlet(stage, "/Model/outlet/collision_wall", 0.004, 0.004)
    stage.GetRootLayer().Save()
    path = target / "parameters.yaml"
    parameters = yaml.safe_load(path.read_text())
    part = next(p for p in parameters["parameters"]["parts"] if p["name"] == "outlet")
    part["position"][2] = -0.004
    part["half_size"][2] = 0.004
    path.write_text(yaml.safe_dump(parameters, sort_keys=False))
    path = target / "metadata.json"
    meta = json.loads(path.read_text())
    meta["collision_revision"] = dict(
        version=3,
        description="8 mm hollow connector ends at the valve seat; removes the previous tube/spindle overlap.",
        supplemental=[record],
    )
    path.write_text(json.dumps(meta, indent=2) + "\n")
    path = target / "asset.json"
    manifest = json.loads(path.read_text())
    manifest["version"] = 3
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(path)
    return target


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--family",
        choices=("transfer_beaker", "separatory_funnel", "separation_stopcock", "status_beacon"),
        required=True,
    )
    p.add_argument("--variant")
    p.add_argument("--register", action="store_true")
    a = p.parse_args()
    category = (
        "furniture"
        if a.family == "status_beacon"
        else "mechanisms"
        if a.family == "separation_stopcock"
        else "containers"
    )
    base = ROOT / f"assets/models/{category}/{a.family}/variants"
    sources = list(base.glob((a.variant or "*") + "/v1"))
    if a.family == "transfer_beaker":
        sources = [
            s
            for s in sources
            if json.loads((s / "metadata.json").read_text())["visual"]["attributes"]["design"]
            in ("low_spout", "tall_spout", "heavy_wall")
        ]
    assert sources
    bundles = [build(s) for s in sorted(sources)]
    if a.register:
        register(bundles)
    print(json.dumps([str(p.relative_to(ROOT)) for p in bundles], indent=2))


if __name__ == "__main__":
    main()
