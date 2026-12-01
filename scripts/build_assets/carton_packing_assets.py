"""Package original everyday props and a larger passive shipping carton."""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

from scripts.build_assets.asset_paths import authoring_library
from scripts.build_assets.package import refresh_dependencies

REVISION = "269457a3b42d8d0ae69898a601f2c1487c2f826e"


def dump(path, data):
    path.write_text(
        yaml.safe_dump(data, sort_keys=False)
        if path.suffix == ".yaml"
        else json.dumps(data, indent=2) + "\n"
    )


def manifest(folder, family, variant, source, changes):
    dump(
        folder / "metadata.json",
        dict(
            physics={},
            visual={},
            geometry={},
            active={},
            passive={},
            units="m_kg_s",
            quaternion_order="WXYZ",
            source=source,
            adaptations=changes,
            acceptance=dict(collision="not_checked", grasp="not_checked", native="not_checked"),
        ),
    )
    dump(
        folder / "asset.json",
        dict(
            asset_id=f"{family}_{variant}",
            version=1,
            units="m_kg_s",
            category="objects",
            family=family,
            variant=variant,
            usd="asset.usd",
            parameters="parameters.yaml",
            metadata="metadata.json",
            files=["asset.usd", "asset.json", "metadata.json", "parameters.yaml"],
            runtime_dependencies=["OmniPBR.mdl", "gltf/pbr.mdl"],
            provenance=dict(source=source, license="Apache-2.0", adaptation=changes),
            acceptance=dict(
                collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
            ),
        ),
    )
    refresh_dependencies(folder / "asset.json")


def scale_carton(root, source_variant="artvip_native", target_variant="artvip_packing", factor=4.0):
    old = root / f"assets/models/objects/shipping_carton/variants/{source_variant}/v2"
    new = old.parents[1] / target_variant / "v1"
    new.mkdir(parents=True)
    stage = Usd.Stage.Open(str(old / "asset.usd"))
    stage.GetRootLayer().Export(str(new / "asset.usd"))
    stage = Usd.Stage.Open(str(new / "asset.usd"))
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            mesh.GetPointsAttr().Set(
                Vt.Vec3fArray([v * factor for v in mesh.GetPointsAttr().Get()])
            )
            if mesh.GetExtentAttr().HasAuthoredValue():
                mesh.GetExtentAttr().Set([v * factor for v in mesh.GetExtentAttr().Get()])
        if prim.IsA(UsdGeom.Xformable):
            for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    op.Set(op.Get() * factor)
        for attr in prim.GetAttributes():
            name = attr.GetName()
            value = attr.Get()
            if isinstance(value, Sdf.AssetPath) and value.path:
                resolved = (old / value.path).resolve()
                attr.Set(Sdf.AssetPath(os.path.relpath(resolved, new)))
            elif (
                name in ("physics:localPos0", "physics:localPos1", "physics:centerOfMass")
                and value is not None
            ):
                attr.Set(value * factor)
            elif name == "physics:mass" and value is not None:
                attr.Set(value * factor**2)
            elif name == "physics:diagonalInertia" and value is not None:
                attr.Set(value * factor**4)
    stage.GetRootLayer().Save()
    for rel in [
        "parameters.yaml",
        *[str(p.relative_to(old)) for p in (old / "recipes").glob("*.yaml")],
    ]:
        data = yaml.safe_load((old / rel).read_text())
        p = data["parameters"]
        for key in ("half_size", "grasp_local_offset_m", "hinge_pivot_local_m"):
            if key in p:
                p[key] = [v * factor for v in p[key]]
        for key in ("grasp_offset_m", "mesh_attachment_radius_m"):
            if key in p:
                p[key] *= factor
        p["mass_kg"] *= factor**2
        if "hinge_inertia_kg_m2" in p:
            p["hinge_inertia_kg_m2"] *= factor**4
        if "hinge_friction_nm" in p:
            p["hinge_friction_nm"] *= factor**3
        if "hinge_damping_nm_s" in p:
            p["hinge_damping_nm_s"] *= factor**3
        for part in p["parts"]:
            for key in ("half_size", "position"):
                part[key] = [v * factor for v in part[key]]
        if rel == "parameters.yaml":
            p["interior_half_size"] = (
                [0.148, 0.118, 0.148] if source_variant == "artvip_native" else [0.148, 0.086, 0.20]
            )
            p["support_height_m"] = 0.012
        (new / rel).parent.mkdir(exist_ok=True)
        dump(new / rel, data)
    manifest(
        new,
        "shipping_carton",
        target_variant,
        f"ArtVIP through {source_variant}/v2; Apache-2.0",
        [
            f"Uniform geometry and hinge-frame scaling x{factor}; source textures unchanged.",
            "Shell masses scale with surface area; inertia with mass times length squared.",
            "Interior clearance is conservative and requires native contact verification.",
        ],
    )
    return new


def deduplicate_flap_colliders(stage):
    """Remove identical convex hull instances, preserving their geometry union."""
    from scipy.spatial import ConvexHull

    removed = []
    for root in stage.GetPrimAtPath("/root").GetChildren():
        if not root.GetName().startswith("E_leaves"):
            continue
        inv = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0).GetInverse()
        seen = {}
        for p in Usd.PrimRange(root):
            if (
                not p.IsA(UsdGeom.Mesh)
                or not p.HasAPI(UsdPhysics.CollisionAPI)
                or not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
            ):
                continue
            if UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() != "convexHull":
                continue
            matrix = np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0) * inv)
            points = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=float)
            points = points @ matrix[:3, :3] + matrix[3, :3]
            points = np.unique(np.round(points, 9), axis=0)
            if len(points) < 4:
                continue
            points = points[ConvexHull(points).vertices]
            key = tuple(sorted(map(tuple, points)))
            if key in seen:
                UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
                removed.append({"disabled": str(p.GetPath()), "identical_geometry_kept": seen[key]})
            else:
                seen[key] = str(p.GetPath())
    return removed


def open_shell(folder, *, hx, hy, height, thickness):
    """Fit hidden colliders to the existing cardboard shell and keep its cavity open."""
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    body = stage.GetPrimAtPath("/root/E_body_1")
    for prim in Usd.PrimRange(body):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    if "artvip_packing_tall" in str(folder):
        cap = UsdGeom.Xformable(stage.GetPrimAtPath("/root/E_body_1/P_c81e897df293c1cc"))
        cap.ClearXformOpOrder()
        cap.AddTranslateOp(opSuffix="open_bottom").Set(Gf.Vec3d(0, 0, thickness - height))
    parts = [dict(name="floor", position=[0, 0, thickness / 2], half_size=[hx, hy, thickness / 2])]
    for name, axis, sign in (("east", 0, 1), ("west", 0, -1), ("north", 1, 1), ("south", 1, -1)):
        half = [hx - thickness, hy - thickness, (height - thickness) / 2]
        half[axis] = thickness / 2
        center = [0, 0, (height + thickness) / 2]
        center[axis] = sign * ([hx, hy][axis] - thickness / 2)
        parts.append(dict(name=name, position=center, half_size=half))
    for part in parts:
        cube = UsdGeom.Cube.Define(stage, "/root/E_body_1/PackingCollision/" + part["name"])
        cube.CreateSizeAttr(2)
        cube.ClearXformOpOrder()
        cube.AddTranslateOp().Set(Gf.Vec3d(*part["position"]))
        cube.AddScaleOp().Set(Gf.Vec3f(*part["half_size"]))
        UsdGeom.Imageable(cube).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
        cube.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        cube.GetPrim().CreateAttribute(
            "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
        ).Set(0.001)
        cube.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0)
        part.update(visible=False, collision=True, color=[0.4, 0.4, 0.4])
    mass = UsdPhysics.MassAPI.Apply(body)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, height / 2))
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint):
            joint = UsdPhysics.RevoluteJoint(prim)
            if joint.GetLowerLimitAttr().Get() == -90:
                joint.CreateLowerLimitAttr(-120)
    deduplicate_flap_colliders(stage)
    stage.GetRootLayer().Save()
    for recipe in (folder / "recipes").glob("*.yaml"):
        document = yaml.safe_load(recipe.read_text())
        document["parameters"]["initial_angle_rad"] = float(np.deg2rad(110))
        document["parameters"]["mesh_attachment_radius_m"] = 0.024
        dump(recipe, document)
    parameters = yaml.safe_load((folder / "parameters.yaml").read_text())
    parameters["parameters"].update(
        parts=parts,
        support_height_m=thickness,
        interior_half_size=[hx - thickness, hy - thickness, height - thickness],
        carry_jointed_links=True,
        carry_supported_objects=True,
        thin_attachment_radius_m=0.012,
        physics_material=dict(static_friction=0.8, dynamic_friction=0.65, restitution=0),
    )
    dump(folder / "parameters.yaml", parameters)
    north = folder / "recipes/north.yaml"
    parameters = yaml.safe_load(north.read_text())
    part = parameters["parameters"]["parts"][0]
    parameters["parameters"]["grasp_local_offset_m"] = [
        part["position"][0],
        part["position"][1] - part["half_size"][1] - 0.022,
        part["position"][2],
    ]
    dump(north, parameters)
    refresh_dependencies(folder / "asset.json")


def containment(stage, folder):
    """Preserve outer geometry for containment tests, including tilted irregular cargo."""
    from scipy.spatial import ConvexHull

    meshes = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0))
        meshes.append(vertices @ matrix[:3, :3] + matrix[3, :3])
    points = np.concatenate(meshes)
    points = points[ConvexHull(points).vertices]
    points = np.unique(np.round(points, 4), axis=0)
    points = points[ConvexHull(points).vertices]
    np.savez_compressed(folder / "containment.npz", vertices=points)
    return len(points)


def props(root, source):
    result = {}
    for name in ("can", "stapler", "figurine", "wooden_toy", "game_machine", "owl", "mug"):
        family = root / "assets/models/objects" / ("spray_can" if name == "can" else name)
        design = family / "designs/robodojo/00000"
        design.mkdir(parents=True, exist_ok=True)
        for filename in ("object.usdz", "metadata.json"):
            if not (design / filename).exists():
                shutil.copy2(source / name / filename, design / filename)
        folder = family / "variants/robodojo_00000/v1"
        folder.mkdir(parents=True)
        stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
        model = UsdGeom.Xform.Define(stage, "/Model")
        stage.SetDefaultPrim(model.GetPrim())
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, "Z")
        item = UsdGeom.Xform.Define(stage, "/Model/source")
        item.GetPrim().GetReferences().ClearReferences()
        item.GetPrim().GetReferences().AddReference(os.path.relpath(design / "object.usdz", folder))
        item.ClearXformOpOrder()
        orientation = None
        if name == "game_machine":
            orientation = item.AddOrientOp(opSuffix="stable")
            orientation.Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90).GetQuat()))
        bound = (
            UsdGeom.BBoxCache(0, ["default", "render"])
            .ComputeWorldBound(item.GetPrim())
            .ComputeAlignedRange()
        )
        lower, upper = np.asarray(bound.GetMin()), np.asarray(bound.GetMax())
        size = upper - lower
        offset = -(lower + upper) / 2
        offset[2] = -lower[2]
        translation = item.AddTranslateOp(opSuffix="center")
        translation.Set(Gf.Vec3d(*offset))
        item.SetXformOpOrder([translation, *([orientation] if orientation else [])])
        for prim in Usd.PrimRange(item.GetPrim()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        meta = json.loads((design / "metadata.json").read_text())
        mass, friction = float(meta["physics"]["mass"]), float(meta["physics"]["friction"])
        if mass <= 0 or friction <= 0:
            raise ValueError(f"Missing positive source mass/friction for {name}")
        UsdPhysics.RigidBodyAPI.Apply(model.GetPrim())
        UsdPhysics.MassAPI.Apply(model.GetPrim()).CreateMassAttr(mass)
        stage.GetRootLayer().Save()
        grasp = [0, 0, float(size[2]) + 0.0216]
        if name == "game_machine":
            grasp[2] += 0.01
        if name == "mug":
            grasp = [float(offset[0]) + 0.069, float(offset[1]), float(offset[2]) + 0.015 + 0.0316]
        count = containment(stage, folder)
        parameters = dict(
            usd_path="asset.usd",
            half_size=(size / 2).tolist(),
            mass_kg=mass,
            parts=[
                dict(
                    name="source_bounds",
                    position=[0, 0, float(size[2] / 2)],
                    half_size=(size / 2).tolist(),
                    visible=False,
                    collision=False,
                    color=[0.4, 0.4, 0.4],
                )
            ],
            grasp_local_offset_m=grasp,
            robot_contact=True,
            collider_contacts=True,
            support_contacts=["base", "table_support", "tray"],
            physics_material=dict(
                static_friction=friction, dynamic_friction=friction, restitution=0
            ),
            containment_geometry="containment.npz",
            containment_padding_m=0.000087,
        )
        dump(folder / "parameters.yaml", dict(asset_id="template/compound", parameters=parameters))
        url = f"https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/{REVISION}/Assets/Object/RoboDojo/Rigid/{name}/00000"
        manifest(
            folder,
            family.name,
            "robodojo_00000",
            url,
            [
                "Original mesh, UVs, textures, collision geometry, mass and friction retained.",
                "Root frame centered in XY and placed on the support plane; handheld console lies flat.",
                "Grasp anchor is the Panda finger-midpoint frame; native manipulation needs separate acceptance.",
            ],
        )
        m = json.loads((folder / "asset.json").read_text())
        m["files"].append("containment.npz")
        dump(folder / "asset.json", m)
        result[name] = dict(size_m=size.tolist(), mass_kg=mass, containment_vertices=count)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Selected source folders, each with object.usdz and metadata.json",
    )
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
    for source_variant, target, scale, hx, hy, height, thickness in [
        ("artvip_native", "artvip_packing", 4, 0.160475982, 0.13, 0.160880785, 0.004163701),
        ("artvip_carton3", "artvip_packing_tall", 3, 0.160901642, 0.0975, 0.195, 0.003),
    ]:
        folder = scale_carton(root, source_variant, target, scale)
        open_shell(folder, hx=hx, hy=hy, height=height, thickness=thickness)
    print(json.dumps(props(root, args.source), indent=2))
