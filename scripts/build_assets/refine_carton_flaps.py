"""Restore mutual flap contact while retaining the source carton visuals."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from rbench.env.scene.assets import AssetLibrary
from scripts.build_assets.asset_paths import authoring_library
from scripts.build_assets.package import refresh_dependencies, register


def triangles(stage, root):
    matrix = np.asarray(UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0))
    inverse = np.linalg.inv(matrix)
    result = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        image = UsdGeom.Imageable(prim)
        if image.ComputeVisibility() == "invisible" or image.ComputePurpose() not in (
            "default",
            "render",
        ):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        transform = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)) @ inverse
        points = points @ transform[:3, :3] + transform[3, :3]
        cursor = 0
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        for count in mesh.GetFaceVertexCountsAttr().Get():
            face = indices[cursor : cursor + count]
            cursor += count
            result.extend(points[[face[0], face[j], face[j + 1]]] for j in range(1, count - 1))
    return result


def prepare(root, variant):
    family = root / "assets/models/objects/shipping_carton"
    old, new = [family / f"variants/{variant}/v{version}" for version in (1, 2)]
    if new.exists():
        raise FileExistsError(new)
    new.mkdir(parents=True)
    stage = Usd.Stage.CreateNew(str(new / "asset.usd"))
    model = UsdGeom.Xform.Define(stage, "/root")
    model.GetPrim().GetReferences().AddReference("../v1/asset.usd")
    stage.SetDefaultPrim(model.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    flaps = [p for p in model.GetPrim().GetChildren() if p.GetName().startswith("E_leaves")]
    paths = {p.GetPath() for p in flaps}
    records = []
    for flap in flaps:
        relation = UsdPhysics.FilteredPairsAPI.Apply(flap).CreateFilteredPairsRel()
        relation.SetTargets([p for p in relation.GetTargets() if p not in paths])
        enabled = 0
        for prim in Usd.PrimRange(flap):
            if (
                prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
            ):
                prim.AddAppliedSchema("PhysxCollisionAPI")
                prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(
                    0.0015
                )
                prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(
                    0.0005
                )
                enabled += 1
        records.append(
            dict(prim=str(flap.GetPath()), source_colliders_retained=enabled, rest_offset_m=0.0005)
        )
    stage.GetRootLayer().Save()
    for path in [old / "parameters.yaml", *(old / "recipes").glob("*.yaml")]:
        target = new / path.relative_to(old)
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(path.read_bytes())
    for name in ("east", "west"):
        recipe = new / f"recipes/{name}.yaml"
        data = yaml.safe_load(recipe.read_text())
        pivot = data["parameters"]["hinge_pivot_local_m"]
        joint = next(
            UsdPhysics.RevoluteJoint(p)
            for p in stage.Traverse()
            if p.IsA(UsdPhysics.RevoluteJoint)
            and np.allclose(UsdPhysics.RevoluteJoint(p).GetLocalPos0Attr().Get(), pivot, atol=1e-6)
        )
        flap = stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0])
        transform = UsdGeom.Xformable(flap)
        matrix = Gf.Matrix4d(transform.GetLocalTransformation())
        row = Gf.Vec4d(matrix[3])
        row[2] -= 0.006
        matrix.SetRow(3, row)
        transform.ClearXformOpOrder()
        transform.AddTransformOp(opSuffix="stacking").Set(matrix)
        origin = Gf.Vec3f(joint.GetLocalPos0Attr().Get())
        origin[2] -= 0.006
        joint.CreateLocalPos0Attr(origin)
        pivot[2] -= 0.006
        recipe.write_text(yaml.safe_dump(data, sort_keys=False))
    stage.GetRootLayer().Save()
    meta = copy.deepcopy(json.loads((old / "metadata.json").read_text()))
    meta.pop("native_task_evidence", None)
    meta["flap_contacts"] = records
    meta["inner_flap_hinge_drop_m"] = 0.006
    meta["acceptance"] = dict(collision="not_checked", grasp="not_checked", native="not_checked")
    for key in ("physics", "visual", "geometry", "active", "passive"):
        meta.setdefault(key, {})
    (new / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = json.loads((old / "asset.json").read_text())
    manifest.update(
        version=2,
        files=[
            "asset.usd",
            "asset.json",
            "metadata.json",
            "parameters.yaml",
            *[f"recipes/{n}.yaml" for n in ("east", "west", "north", "south")],
        ],
    )
    manifest["adaptations"] = [
        *manifest.get("adaptations", []),
        "Restore mutual flap collision and retain the original enabled convex collision shapes. Original local visual meshes and textures retained. Lower inner flap hinge frames 6 mm for board-thickness stacking; mass and task limits unchanged.",
    ]
    manifest["acceptance"] = dict(
        collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
    )
    manifest.setdefault("units", "m_kg_s")
    manifest.setdefault("metadata", "metadata.json")
    (new / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(new / "asset.json")
    register(
        AssetLibrary(root / "assets"),
        new.relative_to(root / "assets").as_posix(),
        json.loads((new / "asset.json").read_text()),
    )
    print(variant, records, flush=True)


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
    for variant in ("artvip_packing", "artvip_packing_tall"):
        prepare(root, variant)
