"""Build upright parcel size classes, sharing existing design meshes and surfaces.

Run after author_manufactured_assets.py. Length/width/height are asset X/Y/Z.
Dimensions include decorative meshes; mass is an explicit unmeasured payload estimate.
"""

import copy
import json
import os
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from scripts.build_assets.package import refresh_dependencies, write_json

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
CATALOG = ASSETS / "catalog/warehouse/manufactured_designs.yaml"
SIZES = {
    "large": {"display_name": "Large Parcel", "dimensions_m": [0.14, 0.064, 0.10], "mass_kg": 0.35},
    "extra_large": {
        "display_name": "Extra Large Parcel",
        "dimensions_m": [0.24, 0.068, 0.20],
        "mass_kg": 0.75,
    },
}


def build():
    catalog = yaml.safe_load(CATALOG.read_text())
    spec = catalog["families"]["parcel"]
    root = ASSETS / spec["root"]
    spec["display_name"] = "Small Parcel"
    spec["size_classes"] = {}
    for size, definition in SIZES.items():
        spec["size_classes"][size] = {**definition, "assets": {}}
    for name in spec["assets"]:
        source = root / "variants" / name / "v1"
        small_meta = json.loads((source / "asset.json").read_text())
        small_meta.update(display_name="Small Parcel", size_class="small")
        write_json(source / "asset.json", small_meta)
        original = Usd.Stage.Open(str(source / "asset.usd"))
        bounds = (
            UsdGeom.BBoxCache(0, ["default", "render"])
            .ComputeWorldBound(original.GetDefaultPrim())
            .ComputeAlignedRange()
        )
        for size, definition in SIZES.items():
            variant = size + "_" + name
            variant_root = root / "variants" / variant
            current = sorted(variant_root.glob("v[0-9]*"), key=lambda p: int(p.name[1:]))
            if current and int(current[-1].name[1:]) > 1:
                spec["size_classes"][size]["assets"][name] = {
                    "asset": "parcel_" + variant + "@" + current[-1].name[1:]
                }
                continue
            folder = variant_root / "v1"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "asset.usd"
            # Rewrite only this generated wrapper; original Small Parcel stays untouched.
            layer = (
                Sdf.Layer.FindOrOpen(str(path)) if path.exists() else Sdf.Layer.CreateNew(str(path))
            )
            layer.Clear()
            stage = Usd.Stage.Open(layer)
            prim = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
            stage.SetDefaultPrim(prim)
            UsdGeom.SetStageMetersPerUnit(stage, 1)
            UsdGeom.SetStageUpAxis(stage, "Z")
            # Resolve the reference while authoring, then make it portable on export.
            prim.GetReferences().AddReference(str(source / "asset.usd"), "/Model")
            dims = definition["dimensions_m"]
            scale = Gf.Vec3d(*(dims[i] / bounds.GetSize()[i] for i in range(3)))
            center = bounds.GetMidpoint()
            body = UsdGeom.Xformable(stage.GetPrimAtPath("/Model/Body"))
            matrix = body.GetLocalTransformation() * Gf.Matrix4d().SetScale(scale)
            matrix *= Gf.Matrix4d().SetTranslate(
                Gf.Vec3d(*(-center[i] * scale[i] for i in range(3)))
            )
            body.ClearXformOpOrder()
            body.AddTransformOp(opSuffix="parcelSize").Set(matrix)
            UsdPhysics.MassAPI(prim).CreateMassAttr(definition["mass_kg"])
            prim.GetReferences().SetReferences([])
            prim.GetReferences().AddReference(
                os.path.relpath(source / "asset.usd", folder), "/Model"
            )
            stage.GetRootLayer().Save()
            recipe = yaml.safe_load((source / "parameters.yaml").read_text())
            p = recipe["parameters"]
            grasp_z = dims[2] / 2 - 0.012
            p.update(
                half_size=[v / 2 for v in dims],
                mass_kg=definition["mass_kg"],
                grasp_offset_m=grasp_z,
                grasp_local_offset_m=[0, 0, grasp_z],
                place_offset_m=dims[2] - 0.012 + 0.006,
                usd_path="asset.usd",
            )
            (folder / "parameters.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
            metadata = json.loads((source / "metadata.json").read_text())
            metadata["visual"].update(display_name=definition["display_name"], size_class=size)
            metadata["geometry"] = dict(
                units="m",
                dimensions_m=dims,
                closing_axis="Y",
                size_scale=list(scale),
                shared_design=os.path.relpath(source / "asset.usd", folder),
            )
            metadata["physics"].update(
                mass_kg=definition["mass_kg"],
                mass_basis="Estimated hollow package plus payload; not measured",
            )
            metadata["active"]["functional"] = {
                "grasp": {
                    "base_link": "/Model",
                    "frame": [[0, 0, grasp_z, 1, 0, 0, 0]],
                    "tags": ["top_side_pinch"],
                    "closing_axis": "Y",
                }
            }
            metadata["passive"]["task_compatibility"] = {
                "C-TR-03": {
                    "status": "geometric_candidate"
                    if size == "large"
                    else "does_not_fit_closed_drawer",
                    "requires": "Centered drawer placement; native robot video pending"
                    if size == "large"
                    else "Larger receiver or a different task",
                }
            }
            write_json(folder / "metadata.json", metadata)
            manifest = copy.deepcopy(small_meta)
            manifest.update(
                asset_id="parcel_" + variant,
                variant=variant,
                display_name=definition["display_name"],
                size_class=size,
            )
            manifest["provenance"]["size_author"] = "scripts/build_assets/author_parcel_sizes.py"
            manifest.pop("dependencies", None)
            write_json(folder / "asset.json", manifest)
            refresh_dependencies(folder / "asset.json")
            spec["size_classes"][size]["assets"][name] = {"asset": manifest["asset_id"] + "@1"}
    CATALOG.write_text(yaml.safe_dump(catalog, sort_keys=False))
    print("Preserved 125 Small Parcel variants; built 125 Large + 125 Extra Large variants")


if __name__ == "__main__":
    build()
