"""Prepare empty and solid sorting boxes from an existing source shell."""

import argparse
import copy
import json
from pathlib import Path

import trimesh
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from shapely.geometry import box

from rbench.env.scene.assets import AssetLibrary
from scripts.build_assets.asset_bulk import copy_graph
from scripts.build_assets.functional_metadata import complete_metadata
from scripts.build_assets.package import refresh_dependencies, register


def rounded_rectangle(hx, hy, radius):
    return box(-hx + radius, -hy + radius, hx - radius, hy - radius).buffer(radius, quad_segs=8)


def mesh(stage, path, polygon, bottom, height, collision=False):
    shape = trimesh.creation.extrude_polygon(polygon, height, engine="earcut")
    shape.vertices[:, 2] += bottom
    prim = UsdGeom.Mesh.Define(stage, path)
    prim.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in shape.vertices])
    prim.CreateFaceVertexCountsAttr([3] * len(shape.faces))
    prim.CreateFaceVertexIndicesAttr(shape.faces.flatten().tolist())
    prim.CreateSubdivisionSchemeAttr("none")
    prim.CreateExtentAttr([Gf.Vec3f(*map(float, v)) for v in shape.bounds])
    if collision:
        UsdPhysics.CollisionAPI.Apply(prim.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(prim.GetPrim()).CreateApproximationAttr("convexHull")
        prim.MakeInvisible()
    return prim


def material(stage, path, color):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def write_package(folder, params, metadata, manifest):
    for part in params["parameters"].get("parts", []):
        part.setdefault("color", [0.65, 0.67, 0.69])
    (folder / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    metadata = complete_metadata(
        Usd.Stage.Open(str(folder / "asset.usd")), metadata, params["parameters"]
    )
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest.update(usd="asset.usd", parameters="parameters.yaml", metadata="metadata.json")
    manifest["files"] = sorted(
        {
            "asset.json",
            *(
                str(p.relative_to(folder))
                for p in folder.rglob("*")
                if p.is_file() and not any(v.startswith("._") for v in p.parts)
            ),
        }
    )
    manifest["acceptance"] = {"status": "candidate", "robot_video": "not_checked"}
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")


def build_decoy(source, folder, solid):
    copy_graph(source, folder, "asset.usd")
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    root = stage.GetDefaultPrim().GetPath().pathString
    UsdGeom.Imageable(stage.GetPrimAtPath(root + "/Visual/GeneratedMesh")).MakeInvisible()
    for prim in stage.Traverse():
        if prim.GetPath().pathString.startswith(root + "/Collision/") and prim.GetName().startswith(
            ("end", "side")
        ):
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
    if solid:
        outline = rounded_rectangle(0.1, 0.072, 0.004)
        visual = mesh(stage, root + "/Visual/SolidFill", outline, 0.008, 0.038)
        UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(
            material(stage, root + "/FillMaterial", (0.7, 0.7, 0.7))
        )
        mesh(stage, root + "/Collision/SolidFill", outline, 0.008, 0.038, True)
    stage.GetRootLayer().Save()
    params = yaml.safe_load((source / "parameters.yaml").read_text())
    params["parameters"]["parts"] = [
        p for p in params["parameters"]["parts"] if not p["name"].startswith(("end", "side"))
    ]
    for name in ("nominal_length_m", "channel_half_size"):
        params["parameters"].pop(name, None)
    if solid:
        params["parameters"]["parts"].append(
            {
                "name": "solid_fill",
                "position": [0, 0, 0.027],
                "half_size": [0.1, 0.072, 0.019],
                "collision": True,
                "visible": False,
            }
        )
    manifest = copy.deepcopy(json.loads((source / "asset.json").read_text()))
    kind = "solid" if solid else "empty"
    manifest.update(asset_id="sorting_carrier_" + kind, version=1, variant=kind)
    manifest["provenance"]["derived_from"] = "length_channel_carrier_160@2"
    manifest["provenance"]["modification"] = (
        "Keep original shell; replace channel with " + kind + " interior"
    )
    # Source attribution records are part of the package even when not USD dependencies.
    import shutil

    if (source / "designs").exists():
        shutil.copytree(
            source / "designs",
            folder / "designs",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("._*"),
        )
    (folder / "designs/base_asset.json").write_bytes((source / "asset.json").read_bytes())
    provenance = manifest["provenance"]
    provenance["historical_inner_channel_generation"] = {
        key: provenance.pop(key)
        for key in ("generator", "reference_generator")
        if key in provenance
    }
    provenance["adapter"] = "scripts.build_assets.covered_sorting"
    manifest["provenance"]["source_asset"] = "designs/base_asset.json"
    manifest["provenance"]["source_record_scope"] = (
        "SOURCE.json describes historical inner-channel generation. The current outer shell is the retained RoboDojo basket USDZ; embedded notices remain unchanged."
    )
    (folder / "SOURCE_NOTICES.txt").write_text(
        "Derived from the existing length_channel_carrier_160@2.\n"
        "Current outer shell: RoboDojo basket/00002. Original USDZ, UV and embedded notices retained.\n"
        "https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo\n"
        "Historical inner-channel generation provenance remains in designs/. No new rights are asserted.\n"
    )
    manifest.pop("dependencies", None)
    metadata = {"interior": kind, "source_shell": "RoboDojo basket/00002"}
    if solid:
        fill = next(p for p in params["parameters"]["parts"] if p["name"] == "solid_fill")
        metadata["geometry"] = {"support_height_m": fill["position"][2] + fill["half_size"][2]}
    write_package(folder, params, metadata, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    models = args.root.resolve() / "assets/models"
    source = models / "containers/sorting_carrier/variants/length_160/v2"
    targets = [
        models / f"containers/sorting_carrier/variants/{kind}/v1" for kind in ("empty", "solid")
    ]
    if any(p.exists() for p in targets):
        raise FileExistsError(
            "Choose new package versions; existing packages are never overwritten"
        )
    for target, solid in zip(targets, (False, True)):
        build_decoy(source, target, solid)
    library = AssetLibrary(args.root.resolve() / "assets")
    for target in targets:
        register(
            library,
            target.relative_to(library.root),
            json.loads((target / "asset.json").read_text()),
        )
    catalogue = library.root / "catalog/warehouse/manufactured_assets.yaml"
    document = yaml.safe_load(catalogue.read_text())
    for target in targets:
        meta = json.loads((target / "asset.json").read_text())
        key = f"{meta['asset_id']}@{meta['version']}"
        document["assets"][key] = {
            "asset": key,
            "bundle": target.relative_to(library.root).as_posix(),
        }
    catalogue.write_text(yaml.safe_dump(document, sort_keys=False))


if __name__ == "__main__":
    main()
