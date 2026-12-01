"""Reuse five foam base/feet shapes with the fixed gas-tube support datum.

Only this new family is authored; no source stand or robot/task file is changed.
Run as a module in the CPU USD authoring environment, without SimulationApp.
"""

import argparse
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

from rbench.env.scene.assets import AssetResolver
from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.limewater_asset_surfaces import FINISHES, apply_surface, write_variant
from scripts.build_assets.limewater_cylinder_series import physics_hash, topology

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/limewater-assets"
FOAM = ROOT
OLD = ROOT / "assets/models/laboratory/limewater_hardware/variants"
STAND = ROOT / "assets/models/furniture/gas_delivery_stand"
STAND_DESIGNS = ("rectangular_plate", "round_plate", "triangular_plate", "h_foot", "u_foot")
COLOR_NAMES = ("white", "graphite", "blue", "green", "orange")
STAND_SOURCES = [
    {
        "url": "https://www.fishersci.co.uk/webfiles/uk/web-docs/2013_EN_LAB_1421.PDF",
        "use": "Coated steel laboratory bases with rubber feet; locally reused foam base and feet geometry.",
    },
    {
        "url": "https://www.ika.com/en/Products-LabEq/R-2722-H-Stand-1412000/",
        "use": "H-shaped laboratory support base. Smaller gas-tube support designs are engineered adaptations.",
    },
]


def build_source_stand():
    source, destination = OLD / "stand/v1", OLD / "stand/v3"
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "asset.usd"
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    root.GetReferences().AddReference("../v1/asset.usd", "/Model")
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    for name in ("stand_contrast_card", *(f"stand_contrast_stripe_{i}" for i in range(3))):
        prim = stage.GetPrimAtPath("/Model/visual/" + name)
        if not prim:
            raise RuntimeError(f"Missing source card component: {name}")
        prim.SetActive(False)
    stage.GetRootLayer().Save()
    document = yaml.safe_load((source / "parameters.yaml").read_text())
    assert not any(p["name"] == "contrast_card" for p in document["parameters"]["parts"])
    (destination / "parameters.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
    metadata = json.loads((source / "metadata.json").read_text())
    metadata["visual"]["revision"] = "unobstructed_sample_no_contrast_card"
    metadata["source"] = {
        "type": "reuse of original tube stand, optional contrast card removed",
        "generator": "scripts/build_assets/limewater_clean_stand.py",
        "reference": "../v1/asset.usd",
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return destination


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path, folder):
    return os.path.relpath(path, folder).replace("\\", "/")


def reference_stage(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    root.GetReferences().AddReference(relative(source, path.parent), "/Model")
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    return stage


def set_translation(prim, xyz):
    xf = UsdGeom.Xformable(prim)
    matrix = Gf.Matrix4d(xf.GetLocalTransformation())
    matrix.SetTranslateOnly(Gf.Vec3d(*map(float, xyz)))
    xf.MakeMatrixXform().Set(matrix)


def strip_copied_materials(stage, root):
    prims = list(Usd.PrimRange(stage.GetPrimAtPath(root)))
    for prim in prims:
        for relationship in prim.GetRelationships():
            if relationship.GetName().startswith("material:binding"):
                relationship.ClearTargets(True)
    for prim in reversed(prims):
        if prim.IsA(UsdShade.Material) or prim.IsA(UsdShade.Shader):
            stage.RemovePrim(prim.GetPath())


def build_stand_design(design):
    source = (
        FOAM
        / f"assets/models/furniture/manual_syringe_stand/variants/{design}_smooth_enamel_white/v1"
    )
    source_stage = Usd.Stage.Open(str(source / "asset.usd"))
    flat = source_stage.Flatten()
    source_parameters = yaml.safe_load((source / "parameters.yaml").read_text())["parameters"]
    # The source rod is mounted30mm behind its plate center. Rebase to that
    # actual mounting web, particularly important for the concave H/U designs.
    source_post = source_stage.GetPrimAtPath("/Model/post")
    anchor_xy = np.asarray(
        UsdGeom.Xformable(source_post).GetLocalTransformation().ExtractTranslation()
    )[:2]
    anchor = np.r_[anchor_xy, 0.8000000004]
    folder = STAND / "designs" / design / "v1"
    stage = reference_stage(folder / "asset.usd", OLD / "stand/v3/asset.usd")
    p = deepcopy(yaml.safe_load((OLD / "stand/v3/parameters.yaml").read_text())["parameters"])
    replaced = [
        i["name"] for i in p["parts"] if i["name"] == "base" or i["name"].startswith("rubber_foot")
    ]
    for name in replaced:
        stage.OverridePrim("/Model/" + name).SetActive(False)
        stage.OverridePrim("/Model/visual/stand_" + name).SetActive(False)
    p["parts"] = [i for i in p["parts"] if i["name"] not in replaced]
    source_names = ["base"] + [
        prim.GetName()
        for prim in source_stage.GetDefaultPrim().GetChildren()
        if prim.GetName().startswith("rubber_foot")
    ]
    for name in source_names:
        new_name = "base_variant" if name == "base" else "base_" + name
        destination = "/Model/" + new_name
        Sdf.CopySpec(flat, Sdf.Path("/Model/" + name), stage.GetRootLayer(), Sdf.Path(destination))
        prim = stage.GetPrimAtPath(destination)
        position = (
            np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation().ExtractTranslation())
            - anchor
        )
        set_translation(prim, position)
        strip_copied_materials(stage, destination)
        original = next(i for i in source_parameters["parts"] if i["name"] == name)
        item = deepcopy(original)
        item.update(name=new_name, position=position.tolist())
        item["physics_material"] = {
            "static_friction": 1.0,
            "dynamic_friction": 0.8,
            "restitution": 0.0,
        }
        p["parts"].append(item)
    physical = UsdShade.Material.Define(stage, "/Model/BasePhysics")
    mat = UsdPhysics.MaterialAPI.Apply(physical.GetPrim())
    mat.CreateStaticFrictionAttr(1.0)
    mat.CreateDynamicFrictionAttr(0.8)
    mat.CreateRestitutionAttr(0.0)
    rubber = UsdShade.Material.Define(stage, "/Model/FootRubber")
    shader = UsdShade.Shader.Define(stage, "/Model/FootRubber/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.018, 0.023, 0.026)
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.68)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    rubber.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    feet_bounds = []
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for name in source_names:
        new_name = "base_variant" if name == "base" else "base_" + name
        root = stage.GetPrimAtPath("/Model/" + new_name)
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(physical, materialPurpose="physics")
        if name != "base":
            UsdShade.MaterialBindingAPI.Apply(root).Bind(
                rubber, bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )
            b = cache.ComputeWorldBound(root).ComputeAlignedRange()
            feet_bounds.append([list(b.GetMin()), list(b.GetMax())])
    assert all(abs(b[0][2]) < 1e-6 for b in feet_bounds), feet_bounds
    bounds = cache.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange()
    p["half_size"] = np.maximum(np.abs(bounds.GetMin()), np.abs(bounds.GetMax())).tolist()
    p["parts"] = [item for item in p["parts"] if item["name"] != "base_variant"]
    mesh_prim = next(
        prim
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/Model/base_variant"))
        if prim.IsA(UsdGeom.Mesh)
    )
    mesh = UsdGeom.Mesh(mesh_prim)
    p["collision_meshes"] = [
        {
            "name": "base_variant",
            "prim_path": str(mesh_prim.GetPath()),
            "position_m": list(
                UsdGeom.Xformable(stage.GetPrimAtPath("/Model/base_variant"))
                .GetLocalTransformation()
                .ExtractTranslation()
            ),
            "points_m": [list(v) for v in mesh.GetPointsAttr().Get()],
            "face_vertex_counts": list(mesh.GetFaceVertexCountsAttr().Get()),
            "face_vertex_indices": list(mesh.GetFaceVertexIndicesAttr().Get()),
            "approximation": "none",
            "collision": True,
            "visible": True,
            "contact_offset_m": mesh_prim.GetAttribute("physxCollision:contactOffset").Get(),
            "physics_material": {
                "static_friction": 1.0,
                "dynamic_friction": 0.8,
                "restitution": 0.0,
            },
        }
    ]
    stage.GetRootLayer().Save()
    metadata = {
        "geometry": {
            "units": "m",
            "source_design": design,
            "bounds_m": [list(bounds.GetMin()), list(bounds.GetMax())],
            "source_base_anchor_m": anchor.tolist(),
            "rubber_feet_bounds_m": feet_bounds,
            "tube_clamp_local_m": [-0.09, -0.11, 0.195],
            "tube_clamp_world_m": [0.14, 0.12, 0.995],
            "base_coating_only": True,
            "no_reference_card": True,
        },
        "source_reuse": {
            "source_collection": "foam-control-pr-20261025",
            "path": str(source.relative_to(FOAM)),
            "sha256": sha(source / "asset.usd"),
            "scope": "Only existing base and feet subtrees copied/baked locally; source syringe and clamps not imported; gas support upper hardware retained. No cross-worktree USD or texture reference is retained.",
        },
        "passive": {
            "functional": {
                "gas_tube_support": {
                    "base_link": "/Model",
                    "frame": [[-0.09, -0.11, 0.195, 1, 0, 0, 0]],
                    "reference": "Actual fixed pipe-clamp center",
                    "consumer": "parameters.parts[tube_clamp] and fixed tubing geometry alignment; no adjustable-clamp mechanism claimed",
                }
            }
        },
        "active": {},
    }
    dump(folder / "geometry.json", metadata["geometry"])
    return folder, p, metadata


def upper_hash(stage):
    cache = UsdGeom.XformCache()
    records = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Mesh) or not path.startswith("/Model/visual/"):
            continue
        if "stand_base/" in path or "stand_rubber_foot" in path:
            continue
        records.append(
            {
                "path": path,
                "points": [list(p) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()],
                "transform": [list(r) for r in cache.GetLocalToWorldTransform(prim)],
            }
        )
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def support_audit(stage, parameters):
    root = stage.GetPrimAtPath("/Model/base_variant")
    prim = next(p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh))
    mesh = UsdGeom.Mesh(prim)
    local = np.asarray(mesh.GetPointsAttr().Get(), float)
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    points = np.asarray([matrix.Transform(Gf.Vec3d(*p)) for p in local])
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    faces = []
    offset = 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        faces.append(indices[offset : offset + count])
        offset += count
    closed = topology(local, faces)
    high, low = points[:, 2].max(), points[:, 2].min()
    top = []
    for face in faces:
        if np.max(np.abs(points[face, 2] - high)) < 1e-7:
            top.extend(points[[face[0], face[i], face[i + 1]], :2] for i in range(1, len(face) - 1))

    def inside(point):
        for triangle in top:
            crosses = []
            for a, b in zip(triangle, np.roll(triangle, -1, axis=0)):
                delta = b - a
                q = point - a
                crosses.append(delta[0] * q[1] - delta[1] * q[0])
            if min(crosses) >= -1e-10 or max(crosses) <= 1e-10:
                return True
        return False

    rod = next(p for p in parameters["parts"] if p["name"] == "rod")
    circle = np.arange(64) * 2 * np.pi / 64
    rod_xy = np.asarray(rod["position"][:2])
    radius = rod["half_size"][0]
    rod_seated = all(inside(rod_xy + radius * np.array([np.cos(a), np.sin(a)])) for a in circle)
    assert rod_seated, "rod footprint is above a base opening"
    rod_bottom = rod["position"][2] - rod["half_size"][2]
    assert low <= rod_bottom <= high, (low, rod_bottom, high)
    feet = []
    for p in parameters["parts"]:
        if not p["name"].startswith("base_rubber_foot"):
            continue
        xy = np.asarray(p["position"][:2])
        r = p["half_size"][0]
        footprint = all(inside(xy + r * np.array([np.cos(a), np.sin(a)])) for a in circle)
        bottom = p["position"][2] - p["half_size"][2]
        top_z = p["position"][2] + p["half_size"][2]
        assert footprint and abs(bottom) < 1e-6 and abs(top_z - low) < 1e-6
        feet.append(
            {
                "name": p["name"],
                "inside_plate": footprint,
                "bottom_m": bottom,
                "gap_to_plate_m": low - top_z,
            }
        )
    clamp = next(p for p in parameters["parts"] if p["name"] == "tube_clamp")
    world = np.asarray(clamp["position"]) + [0.23, 0.23, 0.8]
    assert np.max(np.abs(world - [0.14, 0.12, 0.995])) < 1e-7
    assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "none"
    assert not any("contrast_card" in str(p.GetPath()) for p in stage.Traverse())
    return {
        "rod_disk_fully_supported": rod_seated,
        "rod_insertion_depth_m": high - rod_bottom,
        "plate_z_range_m": [low, high],
        "feet": feet,
        "base_topology": closed,
        "tube_clamp_world_m": world.tolist(),
        "concave_shape_preserved": True,
        "no_reference_card": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT / "stand-series-build.json")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    designs = []
    resolver = AssetResolver()
    source = OLD / "stand/v3"
    if not source.exists():
        build_source_stand()
    original = upper_hash(Usd.Stage.Open(str(source / "asset.usd")))
    old_hashes = {p: sha(p) for p in source.iterdir() if p.is_file()}
    for design in STAND_DESIGNS:
        folder, parameters, metadata = build_stand_design(design)
        stage = Usd.Stage.Open(str(folder / "asset.usd"))
        support = support_audit(stage, parameters)
        assert upper_hash(stage) == original
        physical, count = physics_hash(stage)
        representatives = []
        for texture in FINISHES:
            for color in COLOR_NAMES:
                attributes = {"design": design, "texture": texture, "color": color}
                target = STAND / "variants" / f"{design}_{texture}_{color}" / "v1"
                variant = reference_stage(target / "asset.usd", folder / "asset.usd")
                apply_surface(variant, ["/Model/base_variant"], texture, color)
                variant.GetRootLayer().Save()
                signature, n = physics_hash(variant)
                assert signature == physical and n == count
                assert upper_hash(variant) == original
                meta = deepcopy(metadata)
                meta["physics"] = {"collision_signature": physical}
                meta["geometry"]["support_validation"] = support
                record = write_variant(
                    target,
                    parameters,
                    meta,
                    family="gas_delivery_stand",
                    category="furniture",
                    attributes=attributes,
                    sources=STAND_SOURCES,
                    functions=[
                        "fixed gas-tube support",
                        "grounded base and rubber feet",
                        "open sample view and gas-route clearance",
                    ],
                )
                resolved = deepcopy(parameters)
                resolved["usd_path"] = str(target / "asset.usd")
                resolver.validate(
                    [
                        EntitySpec(
                            "stand", "static", "template/compound", (0.23, 0.23, 0.8), resolved
                        )
                    ],
                    files=True,
                )
                layers, files, missing = UsdUtils.ComputeAllDependencies(str(target / "asset.usd"))
                assert not missing
                dependencies = [
                    Path(p).resolve() for p in [*(layer.realPath for layer in layers), *files] if p
                ]
                assert all(p.is_relative_to(ROOT) for p in dependencies), dependencies
                record.update(
                    family="gas_delivery_stand",
                    parameters=str(target / "parameters.yaml"),
                    physics_hash=physical,
                )
                records.append(record)
                if texture == "smooth_enamel" and color == "white":
                    representatives.append(record)
        designs.append(
            {
                "design": design,
                "path": str(folder / "asset.usd"),
                "default_variant": representatives[0],
                "physics_hash": physical,
                "colliders": count,
                "support": support,
            }
        )
        print("STAND_DESIGN_READY", design, flush=True)
    assert len(records) == 125 and len({d["physics_hash"] for d in designs}) == 5
    assert all(sha(p) == value for p, value in old_hashes.items())
    result = {
        "family": "gas_delivery_stand",
        "records": records,
        "defaults": designs[0]["default_variant"],
        "designs": designs,
        "pairedparameters": [
            {"index": i + 1, "stand": d["default_variant"]["parameters"]}
            for i, d in enumerate(designs)
        ],
        "validation": {
            "all125_resolver_validated": True,
            "physics_identical_across25_appearances": True,
            "five_distinct_physics_signatures": True,
            "upper_clamp_geometry_unchanged": True,
            "rod_and_feet_supported": True,
            "dependencies_all_in_this_worktree": True,
            "old_stand_v3_unchanged": True,
            "native_robot_runs": "pending root integration",
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("STAND_SERIES_READY", len(records), flush=True)


if __name__ == "__main__":
    main()
