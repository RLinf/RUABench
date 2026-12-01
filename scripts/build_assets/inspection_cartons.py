"""Build the selected task1 carton presets without modifying shared ArtVIP assets.

The four flaps are fixed in the selected viewing pose. They are not articulated
opening skills. Visuals keep source UV/materials; nine collision panels are baked
into the one rigid container so no nonuniformly scaled articulation is introduced.
"""

import argparse
import json
import os
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "assets/models/objects/shipping_carton/variants/artvip_cardboard/v2"
OUTPUT = ROOT / "assets/models/containers/inspection_carton/variants"
SCALE = (3.0, 5.0, 2.0)
AXES = {"east": (0, 1, 0), "west": (0, -1, 0), "north": (-1, 0, 0), "south": (1, 0, 0)}
CORNERS = [
    (-1, -1, -1),
    (1, -1, -1),
    (1, 1, -1),
    (-1, 1, -1),
    (-1, -1, 1),
    (1, -1, 1),
    (1, 1, 1),
    (-1, 1, 1),
]
FACES = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]


def build(name, angle, *, scale=SCALE, rotate_z=90, mass_kg=0.45, kinematic=False):
    if rotate_z not in (0, 90):
        raise ValueError("Only axis-aligned carton presets are supported")
    body = [0.14 * scale[0], 0.065 * scale[1], 0.085 * scale[2]]
    interior = [0.137 * scale[0], 0.062 * scale[1]]
    if rotate_z == 90:
        body[:2] = body[1::-1]
        interior.reverse()
    floor = 0.0015 * scale[2]
    out = OUTPUT / name / "v1"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "asset.usda"
    if dest.exists():
        dest.unlink()
    stage = Usd.Stage.CreateNew(str(dest))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    visual = UsdGeom.Xform.Define(stage, "/Model/Visual")
    visual.GetPrim().GetReferences().AddReference(
        os.path.relpath(SOURCE / "asset.usd", out), "/Model"
    )
    visual.AddRotateZOp().Set(rotate_z)
    visual.AddScaleOp().Set(scale)
    for link, axis in AXES.items():
        stage.GetPrimAtPath("/Model/Visual/" + link).GetAttribute("xformOp:orient").Set(
            Gf.Quatf(Gf.Rotation(Gf.Vec3d(*axis), angle).GetQuat())
        )
    cache = UsdGeom.XformCache()
    colliders = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            if not prim.IsA(UsdGeom.Cube):
                raise ValueError("unexpected source collider " + str(prim.GetPath()))
            size = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
            matrix = cache.GetLocalToWorldTransform(prim)
            points = [tuple(matrix.Transform(Gf.Vec3d(*c) * size)) for c in CORNERS]
            colliders.append((str(prim.GetPath()), points))
    # Remove source links' body APIs, joints and collider instances in this derived
    # layer. Visual geometry/texture connections remain original references.
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
            continue
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.SetActive(False)
            continue
        for api in [UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI]:
            if prim.HasAPI(api):
                prim.RemoveAPI(api)
    UsdPhysics.RigidBodyAPI.Apply(root).CreateKinematicEnabledAttr(kinematic)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass_kg)
    mat = UsdShade.Material.Define(stage, "/Model/PhysicsMaterial")
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(0.65)
    pm.CreateDynamicFrictionAttr(0.5)
    pm.CreateRestitutionAttr(0)
    for i, (source, points) in enumerate(colliders):
        mesh = UsdGeom.Mesh.Define(stage, f"/Model/Collisions/panel_{i}")
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr(FACES)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat, materialPurpose="physics")
    stage.GetRootLayer().Save()
    recipe = {
        "asset_id": "usd/inspection_carton",
        "parameters": {
            "usd_path": "asset.usda",
            "half_size": [body[0] / 2, body[1] / 2],
            "floor_half_height": floor / 2,
            "mass_kg": mass_kg,
            "parts": [],
            "robot_contact": True,
            "support_contacts": [] if kinematic else ["conveyor"],
            "support_height_m": floor,
            "grasp_local_offset_m": [0, 0, body[2]],
        },
    }
    (out / "parameters.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "units": "m_kg_s",
                "geometry": {
                    "body_size_m": body,
                    "interior_xy_min_m": interior,
                    "floor_height_m": floor,
                },
                "passive": {
                    "interior": {
                        "frame": "Model",
                        "center_m": [0, 0, (body[2] + floor) / 2],
                        "half_size_m": [interior[0] / 2, interior[1] / 2, (body[2] - floor) / 2],
                        "consumer": "task-specific carton content placement",
                    },
                    "opening": {
                        "frame": "Model",
                        "height_m": body[2],
                        "pose": name,
                        "flap_angle_deg": angle,
                    },
                },
                "active": {},
                "declared_functions": ["rigid open-top support", "fixed flap preset"],
                "not_supported": ["online flap articulation", "automatic content recognition"],
                "physics": {
                    "mass_kg": mass_kg,
                    "mass_source": "engineering estimate; not measured source mass",
                    "colliders": len(colliders),
                    "collision_method": "source nine panel boxes transformed to baked convex meshes",
                },
                "acceptance": {
                    "collision_overlay": "pending",
                    "functions": "pending",
                    "robot_video": "pending",
                },
            },
            indent=2,
        )
        + "\n"
    )
    (out / "asset.json").write_text(
        json.dumps(
            {
                "asset_id": "inspection_carton_" + name,
                "family": "inspection_carton",
                "variant": name,
                "version": 1,
                "usd": "asset.usda",
                "parameters": "parameters.yaml",
                "dependencies": [os.path.relpath(SOURCE / "asset.usd", out)],
                "provenance": {
                    "source": json.loads((SOURCE / "asset.json").read_text())["provenance"],
                    "author_script": "scripts/build_assets/inspection_cartons.py",
                    "changes": f"Body size {body} m, fixed flap preset, source visual/UV/materials retained, nine rigid collider panels baked. Fixed presets intentionally do not declare opening joint functionality.",
                },
            },
            indent=2,
        )
        + "\n"
    )
    return {"variant": name, "colliders": len(colliders), "path": str(dest.relative_to(ROOT))}


def build_low():
    results = [
        build("task1_low_open", 130, scale=(3.0, 5.0, 1.2), mass_kg=0.36),
        build("task1_low_half_open", 55, scale=(3.0, 5.0, 1.2), mass_kg=0.36),
    ]
    for item in results:
        path = OUTPUT / item["variant"] / "v1/asset.json"
        record = json.loads(path.read_text())
        record["provenance"]["author_script"] = "scripts/build_assets/inspection_cartons.py"
        path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--low", action="store_true", help="build the lower carton pair")
    if parser.parse_args().low:
        build_low()
    else:
        print(
            json.dumps(
                [build("artvip_large_open", 130), build("artvip_large_half_open", 55)], indent=2
            )
        )
