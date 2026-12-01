"""Use an explicit convex contact disk for the thin laboratory receiver bottom."""

import argparse
import json
import math
import shutil
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from scripts.build_assets.package import refresh_dependencies, write_json


def update_description(target):
    target = Path(target)
    source = json.loads((target / "SOURCE.json").read_text())
    source["contact_adaptation"] = (
        "v3 replaces the implicit thin cylinder collider with a 64-sided convex disk of the same size and frame; source visible meshes, materials, mass and wall collisions are retained."
    )
    write_json(target / "SOURCE.json", source)
    metadata = json.loads((target / "metadata.json").read_text())
    metadata["source"] = source
    metadata["physics"]["collision"] = (
        "source open annulus; explicit 64-sided convex floor disk; implicit floor cylinder collision disabled"
    )
    write_json(target / "metadata.json", metadata)


def build(root):
    source = Path(root) / "models/containers/laboratory_receiver/variants/artvip_clear_63mm/v2"
    target = source.parent / "v3"
    target.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.CreateNew(str(target / "asset.usd"))
    model = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(model.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    model.GetPrim().GetReferences().AddReference("../v2/asset.usd", "/Model")
    UsdPhysics.CollisionAPI(
        stage.GetPrimAtPath("/Model/collision_floor/geometry")
    ).CreateCollisionEnabledAttr(False)
    mesh = UsdGeom.Mesh.Define(stage, "/Model/collision_floor/ContactDisk")
    # This child inherits the source floor's 0.75 scale and 1.5 mm translation.
    count = 64
    vertices = [
        Gf.Vec3f(
            0.041875 * math.cos(2 * math.pi * i / count),
            0.041875 * math.sin(2 * math.pi * i / count),
            z,
        )
        for z in (-0.002, 0.002)
        for i in range(count)
    ]
    faces = [list(reversed(range(count))), list(range(count, 2 * count))]
    faces.extend([[i, (i + 1) % count, (i + 1) % count + count, i + count] for i in range(count)])
    mesh.CreatePointsAttr(vertices)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateVisibilityAttr("invisible")
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.0005)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0)
    stage.GetRootLayer().Save()
    for name in ("parameters.yaml", "metadata.json", "SOURCE.json", "LICENSE.txt"):
        shutil.copy2(source / name, target / name)
    update_description(target)
    meta = json.loads((source / "asset.json").read_text())
    meta.update(
        asset_id="laboratory_receiver_artvip_clear_63mm_v3",
        version=3,
        author_script="scripts/build_assets/build_composed_receiver_floor.py",
    )
    meta["acceptance"] = dict.fromkeys(
        ("collision_overlay", "functions", "robot_video"), "not_checked"
    )
    write_json(target / "asset.json", meta)
    refresh_dependencies(target / "asset.json")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", required=True, type=Path)
    build(parser.parse_args().asset_root)
