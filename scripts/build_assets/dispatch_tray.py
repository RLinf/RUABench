"""Reuse the blue carrier as a longer two-parcel tray, with consistent mass properties."""

import json
import os
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


def main():
    root = Path(__file__).resolve().parents[2]
    source = (
        root
        / "assets/selected_user_work/assembly/assets/models/containers/order_carrier/variants/aullwen_blue/v1"
    )
    output = root / "assets/models/containers/dispatch_tray/variants/blue_two_parcels/v1"
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((source / "parameters.yaml").read_text())
    params = config["parameters"]
    ix, iy, iz = params["inertia_diagonal_kg_m2"]
    sx, sy, sz = (iy + iz - ix) / 2, (ix + iz - iy) / 2, (ix + iy - iz) / 2
    # Double local Y at constant density: mass doubles; second Y moment scales by four.
    params["inertia_diagonal_kg_m2"] = [2 * (4 * sy + sz), 2 * (sx + sz), 2 * (sx + 4 * sy)]
    params["mass_kg"] *= 2
    params["half_size"][1] *= 2
    params["center_of_mass_m"][1] *= 2
    params["usd_path"] = "asset.usda"
    (output / "parameters.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    path = output / "asset.usda"
    layer = Sdf.Layer.FindOrOpen(str(path)) if path.exists() else Sdf.Layer.CreateNew(str(path))
    layer.Clear()
    stage = Usd.Stage.Open(layer)
    model = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(model.GetPrim())
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    model.GetPrim().GetReferences().AddReference(os.path.relpath(source / "asset.usda", output))
    model.AddScaleOp().Set(Gf.Vec3f(1, 2, 1))
    # The original carrier's under-belt slider mount is not part of a free tray.
    stage.OverridePrim("/Model/SliderMount").SetActive(False)
    mass = UsdPhysics.MassAPI.Apply(model.GetPrim())
    mass.CreateMassAttr(params["mass_kg"])
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*params["inertia_diagonal_kg_m2"]))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*params["center_of_mass_m"]))
    stage.GetRootLayer().Save()
    metadata = {
        "name": "Blue two-parcel dispatch tray",
        "source": str(source.relative_to(root)),
        "author_script": "scripts/build_assets/dispatch_tray.py",
        "adaptation": "Existing mesh, materials and collision scaled 2x along local Y; constant density. Source licensing and provenance remain at the referenced asset.",
        "scale_xyz": [1, 2, 1],
        "interior_half_size_m": [0.108, 0.138],
        "support_height_m": 0.0052,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
