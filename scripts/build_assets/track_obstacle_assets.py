"""Package complete RoboDojo objects for selective obstacle manipulation."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

RECIPES = {
    "cup": ("containers", "tumbler", "compact", 0.6, (0, 1, 2)),
    "bottle": ("containers", "bottle", "compact", 0.35, (0, 1, 2)),
    "toy_car": ("objects", "toy_car", "wooden_miniature", 0.23, (0, 1, 2)),
    "eraser": ("objects", "eraser", "wrapped_low", 0.69, (2, 0, 1)),
    "correction_tape": ("objects", "correction_tape", "compact", 0.4, (0, 1, 2)),
}
SOURCE_PATHS = {
    "cup": "Rigid/cup/00007",
    "bottle": "Rigid/bottle/00022",
    "toy_car": "Rigid/toy_car/00001",
    "eraser": "Clutter/eraser/00000",
    "correction_tape": "Rigid/correction_tape/00000",
}


def bounds(stage, prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return box.GetMin(), box.GetMax()


def package(root, sources, revision, key, license_file):
    category, family, variant, scale, order = RECIPES[key]
    folder = root / "assets/models" / category / family / "variants" / variant / "v1"
    if folder.exists():
        raise FileExistsError(folder)
    original = sources / key / "object.usdz"
    upstream = json.loads((sources / key / "upstream-metadata.json").read_text())
    source_stage = Usd.Stage.Open(str(original))
    lo, hi = bounds(source_stage, source_stage.GetDefaultPrim())
    center = (lo + hi) / 2
    matrix = Gf.Matrix4d(0)
    for axis, source_axis in enumerate(order):
        matrix[source_axis, axis] = scale
        matrix[3, axis] = -center[source_axis] * scale
    matrix[3, 3] = 1
    folder.mkdir(parents=True)
    (folder / "parts").mkdir()
    (folder / "designs").mkdir()
    shutil.copy2(license_file, folder / "designs/LICENSE.txt")
    shutil.copy2(original, folder / "parts/source.usdz")
    shutil.copy2(sources / key / "upstream-metadata.json", folder / "designs/metadata.json")
    layer = Sdf.Layer.CreateNew(str(folder / "asset.usd"), args={"format": "usdc"})
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    body = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(body)
    UsdPhysics.RigidBodyAPI.Apply(body)
    source = UsdGeom.Xform.Define(stage, "/Model/Source").GetPrim()
    source.GetReferences().AddReference("parts/source.usdz")
    UsdGeom.Xformable(source).MakeMatrixXform().Set(matrix)
    for prim in Usd.PrimRange(source):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(UsdPhysics.MassAPI):
            prim.RemoveAPI(UsdPhysics.MassAPI)
    original_mass = upstream.get("physics", {}).get("mass")
    mass = original_mass * scale**3 if original_mass is not None else 0.004
    mass_note = (
        "Upstream mass scaled by the cube of uniform length scale."
        if original_mass is not None
        else "Estimated 4 g for the miniature solid rubber eraser; not an upstream measurement."
    )
    UsdPhysics.MassAPI.Apply(body).CreateMassAttr(mass)
    material = UsdShade.Material.Define(stage, "/Model/ContactMaterial")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(0.6)
    physics.CreateDynamicFrictionAttr(0.5)
    physics.CreateRestitutionAttr(0)
    colliders = []
    for prim in Usd.PrimRange(source):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
            # Convex collision shapes use one physical material, not render-face partitions.
            for child in prim.GetChildren():
                if child.IsA(UsdGeom.Subset):
                    child.SetActive(False)
            colliders.append(str(prim.GetPath()))
    lo, hi = bounds(stage, body)
    half = [float((hi[i] - lo[i]) / 2) for i in range(3)]
    params = {
        "usd_path": "asset.usd",
        "half_size": half,
        "mass_kg": mass,
        "grasp_offset_m": 0.050
        if key == "toy_car"
        else (
            0.052 if key in {"eraser", "correction_tape"} else (0.060 if key == "bottle" else 0.045)
        ),
        "parts": [
            {
                "name": "Source",
                "position": [0, 0, 0],
                "half_size": half,
                "color": [0.5, 0.5, 0.5],
                "collision": True,
            }
        ],
        "physics_material": {"static_friction": 0.6, "dynamic_friction": 0.5, "restitution": 0},
    }
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/compound", "parameters": params}, sort_keys=False)
    )
    asset_id = family + "_" + variant
    url = (
        "https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/"
        + revision
        + "/Assets/Object/RoboDojo/"
        + SOURCE_PATHS[key]
    )
    (folder / "designs/NOTICE.txt").write_text(
        "# Source\n\nRoboDojo-Benchmark/RoboDojo: "
        + url
        + "\n\nDataset card declares Apache-2.0. Original embedded model metadata and materials "
        "remain in the required runtime USDZ dependency. The source metadata is preserved here.\n"
    )
    metadata = {
        "physics": {"rigid_bodies": ["/Model"], "colliders": colliders, "mass_note": mass_note},
        "geometry": {"bbox_m": [list(lo), list(hi)], "uniform_scale": scale, "axis_order": order},
        "visual": {"usd": "asset.usd", "upstream_materials": "preserved"},
        "passive": {
            "functional": {
                "grasp_reference": {
                    "base_link": "/Model",
                    "frame": [[0, 0, params["grasp_offset_m"], 1, 0, 0, 0]],
                }
            }
        },
    }
    if key in {"toy_car", "bottle"}:
        metadata["passive"]["functional"]["grasp_reference"].update(
            recommended_pre_grasp_width_m=0.030 if key == "toy_car" else 0.050,
            recommended_gripper_yaw_rad=0.0,
        )
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    stage.GetRootLayer().Save()
    manifest = {
        "asset_id": asset_id,
        "version": 1,
        "category": category,
        "family": family,
        "variant": variant,
        "units": "m_kg_s",
        "usd": "asset.usd",
        "parameters": "parameters.yaml",
        "provenance": {
            "sources": [
                {
                    "source": "RoboDojo",
                    "path": SOURCE_PATHS[key],
                    "url": url,
                    "dataset_revision": revision,
                    "sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
                }
            ],
            "adaptation": "Uniform scale and axis alignment of complete visuals and original "
            "collision meshes. No added grasp geometry. Existing task contact material; "
            "collision-only render subsets disabled to retain one physical material per shape.",
            "mass_note": mass_note,
            "license": "See designs/NOTICE.txt and preserved source metadata",
        },
        "acceptance": {"functions": "not_checked", "robot_video": "not_checked"},
        "dependencies": ["parts/source.usdz"],
    }
    _, _, unresolved = UsdUtils.ComputeAllDependencies(str(folder / "asset.usd"))
    manifest["runtime_dependencies"] = sorted(
        p for p in unresolved if p in {"OmniPBR.mdl", "gltf/pbr.mdl"}
    )
    manifest["dependencies"] = ["parts/source.usdz"]
    manifest["files"] = sorted(
        [
            "asset.json",
            *(
                str(p.relative_to(folder))
                for p in folder.rglob("*")
                if p.is_file()
                and not any(part.startswith("._") for part in p.relative_to(folder).parts)
            ),
        ]
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return asset_id + "@1", str(folder.relative_to(root / "assets")), category


def tall_vehicle(root, source_variant, variant, license_file):
    """Uniformly resize a complete vehicle to 32 mm high, including its original colliders."""
    source = root / "assets/models/objects/track_obstacle/variants" / source_variant / "v2"
    folder = root / "assets/models/objects/toy_vehicle/variants" / variant / "v1"
    if folder.exists():
        raise FileExistsError(folder)
    shutil.copytree(source, folder, ignore=shutil.ignore_patterns("._*"))
    (folder / "designs").mkdir(exist_ok=True)
    shutil.copy2(license_file, folder / "designs/LICENSE.txt")
    recipe = yaml.safe_load((folder / "parameters.yaml").read_text())
    parameters = recipe["parameters"]
    scale = 0.032 / (2 * parameters["half_size"][2])
    parameters["half_size"] = [v * scale for v in parameters["half_size"]]
    parameters["mass_kg"] *= scale**3
    for part in parameters["parts"]:
        for name in ("position", "half_size"):
            part[name] = [v * scale for v in part[name]]
    (folder / "parameters.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    xform = UsdGeom.Xformable(stage.GetPrimAtPath("/Model/Source"))
    transform = xform.GetLocalTransformation() * Gf.Matrix4d().SetScale(Gf.Vec3d(scale))
    xform.MakeMatrixXform().Set(transform)
    old = folder / "textures/object.usdz"
    if old.exists():
        (folder / "parts").mkdir(exist_ok=True)
        shutil.move(old, folder / "parts/source.usdz")
        UsdUtils.ModifyAssetPaths(
            stage.GetRootLayer(),
            lambda p: "parts/source.usdz" if p == "textures/object.usdz" else p,
        )
    UsdPhysics.MassAPI.Apply(stage.GetDefaultPrim()).CreateMassAttr(parameters["mass_kg"])
    stage.GetRootLayer().Save()
    metadata = json.loads((folder / "metadata.json").read_text())
    metadata["visual"]["attributes"]["variant"] = variant
    metadata["geometry"]["bbox_m"] = [
        [v * scale for v in row] for row in metadata["geometry"]["bbox_m"]
    ]
    metadata.pop("native_probe", None)
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = json.loads((folder / "asset.json").read_text())
    asset_id = "toy_vehicle_" + variant
    manifest.update(asset_id=asset_id, family="toy_vehicle", variant=variant, version=1)
    manifest["provenance"]["adaptation"] += (
        f" Uniformly resize complete geometry and collision by {scale:.12g} to 32 mm height; "
        "scale mass by volume; preserve source materials and contact friction."
    )
    manifest["acceptance"] = dict(functions="not_checked", robot_video="not_checked")
    _, _, unresolved = UsdUtils.ComputeAllDependencies(str(folder / "asset.usd"))
    manifest["runtime_dependencies"] = sorted(
        p for p in unresolved if p in {"OmniPBR.mdl", "gltf/pbr.mdl"}
    )
    manifest["dependencies"] = ["parts/source.usdz"]
    manifest["files"] = sorted(
        str(p.relative_to(folder))
        for p in folder.rglob("*")
        if p.is_file() and not any(v.startswith("._") for v in p.relative_to(folder).parts)
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return asset_id + "@1", str(folder.relative_to(root / "assets")), "objects"


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--license-file", type=Path, required=True)
    parser.add_argument("--only-tall-vehicles", action="store_true")
    args = parser.parse_args()
    if args.only_tall_vehicles:
        entries = [
            tall_vehicle(args.root, "robodojo_red_van", "tall_van", args.license_file),
            tall_vehicle(args.root, "robodojo_yellow_bus", "tall_bus", args.license_file),
        ]
    else:
        if args.sources is None or args.revision is None:
            parser.error("--sources and --revision are required for source packages")
        entries = [
            package(args.root, args.sources, args.revision, key, args.license_file)
            for key in RECIPES
        ]
    folder = args.root / "assets/catalog/warehouse"
    path = folder / "registry.json"
    registry = json.loads(path.read_text())
    for name, bundle, category in entries:
        registry["assets"][name] = {"bundle": bundle, "category": category, "version": 1}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(registry, indent=2) + "\n")
    temporary.replace(path)
    path = folder / "manufactured_assets.yaml"
    registry = yaml.safe_load(path.read_text())
    for name, bundle, _ in entries:
        registry["assets"][name] = {"asset": name, "bundle": bundle}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(yaml.safe_dump(registry, sort_keys=False))
    temporary.replace(path)
    for entry in entries:
        print(*entry)


if __name__ == "__main__":
    main()
