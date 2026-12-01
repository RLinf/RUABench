"""Package additional intact source cups and toy vehicles for the two task pools."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils


def package(
    root, sources, revision, source_path, family, variant, scale, *, inverted=False, license_file
):
    category = "containers" if family == "tumbler" else "objects"
    folder = root / "assets/models" / category / family / "variants" / variant / "v1"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "parts").mkdir()
    (folder / "designs").mkdir()
    shutil.copy2(license_file, folder / "designs/LICENSE.txt")
    src = sources / source_path
    shutil.copy2(src / "object.usdz", folder / "parts/source.usdz")
    shutil.copy2(src / "metadata.json", folder / "designs/metadata.json")
    upstream = json.loads((src / "metadata.json").read_text())
    original = Usd.Stage.Open(str(src / "object.usdz"))
    bbox = (
        UsdGeom.BBoxCache(0, ["default", "render"])
        .ComputeWorldBound(original.GetDefaultPrim())
        .ComputeAlignedRange()
    )
    lo, hi = bbox.GetMin(), bbox.GetMax()
    center = (lo + hi) / 2
    matrix = Gf.Matrix4d().SetScale(
        Gf.Vec3d(scale, -scale if inverted else scale, -scale if inverted else scale)
    )
    # Inverted cups retain the source mouth centre and use the mouth plane as Z=0.
    matrix.SetTranslateOnly(
        Gf.Vec3d(
            -center[0] * scale if not inverted else 0,
            -center[1] * scale if not inverted else 0,
            hi[2] * scale if inverted else -center[2] * scale,
        )
    )
    stage = Usd.Stage.Open(Sdf.Layer.CreateNew(str(folder / "asset.usd"), args={"format": "usdc"}))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    body = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(body)
    UsdPhysics.RigidBodyAPI.Apply(body)
    source = UsdGeom.Xform.Define(stage, "/Model/Source").GetPrim()
    source.GetReferences().AddReference("parts/source.usdz")
    UsdGeom.Xformable(source).MakeMatrixXform().Set(matrix)
    for prim in Usd.PrimRange(source):
        for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI):
            if prim.HasAPI(api):
                prim.RemoveAPI(api)
    original_mass = upstream.get("physics", {}).get("mass")
    mass = original_mass * scale**3 if original_mass is not None else 0.03
    mass_note = (
        "Upstream mass scaled by uniform volume."
        if original_mass is not None
        else "Estimated 30 g for the scaled mug; source has no mass measurement."
    )
    UsdPhysics.MassAPI.Apply(body).CreateMassAttr(mass)
    material = UsdShade.Material.Define(stage, "/Model/ContactMaterial")
    physical = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physical.CreateStaticFrictionAttr(0.6)
    physical.CreateDynamicFrictionAttr(0.5)
    physical.CreateRestitutionAttr(0)
    colliders = []
    for prim in Usd.PrimRange(source):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders.append(str(prim.GetPath()))
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
            for child in prim.GetChildren():
                if child.IsA(UsdGeom.Subset):
                    child.SetActive(False)
    box = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(body).ComputeAlignedRange()
    half = list(box.GetSize() / 2)
    height = float(box.GetSize()[2])
    params = dict(
        usd_path="asset.usd",
        half_size=half,
        mass_kg=mass,
        parts=[
            dict(
                name="Source",
                position=list((box.GetMin() + box.GetMax()) / 2),
                half_size=half,
                color=[0.5, 0.5, 0.5],
                collision=True,
            )
        ],
        physics_material=dict(static_friction=0.6, dynamic_friction=0.5, restitution=0),
    )
    if inverted:
        params.update(grasp_local_offset_m=[0, 0, height + 0.014], thin_attachment_radius_m=0.008)
    else:
        params["grasp_offset_m"] = 0.05
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    url = f"https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/{revision}/Assets/Object/RoboDojo/{source_path}"
    (folder / "designs/NOTICE.txt").write_text(
        f"# Source\n\nRoboDojo-Benchmark/RoboDojo, {url}\n\nDataset card declares Apache-2.0. Source metadata, textures and original collision meshes remain in the runtime USDZ.\n"
    )
    (folder / "metadata.json").write_text(
        json.dumps(
            dict(
                geometry=dict(
                    bbox_m=[list(box.GetMin()), list(box.GetMax())],
                    uniform_scale=scale,
                    inverted=inverted,
                ),
                physics=dict(colliders=colliders, mass_note=mass_note),
            ),
            indent=2,
        )
        + "\n"
    )
    stage.GetRootLayer().Save()
    asset_id = family + "_" + variant
    manifest = dict(
        asset_id=asset_id,
        version=1,
        category=category,
        family=family,
        variant=variant,
        units="m_kg_s",
        usd="asset.usd",
        parameters="parameters.yaml",
        dependencies=["parts/source.usdz"],
        provenance=dict(
            sources=[
                dict(
                    source="RoboDojo",
                    path=source_path,
                    url=url,
                    dataset_revision=revision,
                    sha256=hashlib.sha256((src / "object.usdz").read_bytes()).hexdigest(),
                )
            ],
            license="See designs/NOTICE.txt and source metadata",
            adaptation="Uniform scale and rigid alignment of complete original visual and collision meshes; no added grasp geometry; existing task contact material.",
            mass_note=mass_note,
        ),
        acceptance=dict(functions="not_checked", robot_video="not_checked"),
    )
    _, _, unresolved = UsdUtils.ComputeAllDependencies(str(folder / "asset.usd"))
    manifest["runtime_dependencies"] = sorted(
        p for p in unresolved if p in {"OmniPBR.mdl", "gltf/pbr.mdl"}
    )
    manifest["files"] = sorted(
        [
            "asset.json",
            *(
                str(p.relative_to(folder))
                for p in folder.rglob("*")
                if p.is_file() and not p.name.startswith("._")
            ),
        ]
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return asset_id + "@1", str(folder.relative_to(root / "assets")), category


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--license-file", type=Path, required=True)
    parser.add_argument(
        "--include-historical", action="store_true", help="Also recreate the retired handled cup"
    )
    args = parser.parse_args()
    recipes = [
        ("Rigid/cup/00001", "tumbler", "faceted_inverted", 0.95, True),
        ("Rigid/toy_car/00002", "toy_vehicle", "wide_car", 0.032 / 0.04096512123942375, False),
        ("Rigid/toy_car/00000", "toy_car", "miniature_bus", 0.009 / 0.04267200082540512, False),
        (
            "Rigid/toy_car/00002",
            "toy_car",
            "miniature_roadster",
            0.009 / 0.04096512123942375,
            False,
        ),
    ]
    if args.include_historical:
        recipes.append(("Clutter/cup/00002", "tumbler", "handled_inverted", 0.68, True))
    entries = [
        package(
            args.root,
            args.sources,
            args.revision,
            *row[:4],
            inverted=row[4],
            license_file=args.license_file,
        )
        for row in recipes
    ]
    folder = args.root / "assets/catalog/warehouse"
    registry = json.loads((folder / "registry.json").read_text())
    for name, bundle, category in entries:
        registry["assets"][name] = dict(bundle=bundle, category=category, version=1)
    (folder / "registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    registry = yaml.safe_load((folder / "manufactured_assets.yaml").read_text())
    for name, bundle, _ in entries:
        registry["assets"][name] = dict(asset=name, bundle=bundle)
    (folder / "manufactured_assets.yaml").write_text(yaml.safe_dump(registry, sort_keys=False))
    print(json.dumps(entries, indent=2))


if __name__ == "__main__":
    main()
