"""Reuse the approved ArtVIP vessel/colliders; add nonphysical solution/crystal visuals."""

import json
import math
import os
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom, UsdShade


def main():
    root = Path(__file__).resolve().parents[2]
    source = (
        root
        / "assets/selected_user_work/lab/assets/models/tools/beaker/variants/artvip_water_centered/v1"
    )
    out = root / "assets/models/laboratory/copper_evaporation_beaker/variants/trial/v1"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "asset.usda"
    stage = Usd.Stage.CreateNew(str(path))
    model = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    model.GetReferences().AddReference(os.path.relpath(source / "asset.usd", out), "/Model")
    stage.SetDefaultPrim(model)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    for path_to_hide in [
        prim.GetPath()
        for prim in Usd.PrimRange(model)
        if prim.GetName().startswith(("liquid_side_", "liquid_surface_"))
    ]:
        stage.OverridePrim(path_to_hide).SetActive(False)
    parts = []
    for j in range(-1, 24):
        name = "solution" if j == -1 else f"crystal{j}"
        base = f"/Model/{name}"
        x = UsdGeom.Xform.Define(stage, base)
        if j == -1:
            shape = UsdGeom.Cylinder.Define(stage, base + "/geometry")
            shape.CreateRadiusAttr(0.025)
            shape.CreateHeightAttr(0.052)
            pos = (0, 0, -0.015)
            color = (0.08, 0.48, 0.80)
        else:
            shape = UsdGeom.Mesh.Define(stage, base + "/geometry")
            # Faceted crystal grains on the vessel floor and lower inner wall.
            shape.CreatePointsAttr(
                [
                    (-0.004, -0.003, -0.004),
                    (0.004, -0.003, -0.004),
                    (0.005, 0.003, -0.003),
                    (-0.003, 0.003, -0.003),
                    (-0.002, -0.002, 0.004),
                    (0.003, -0.002, 0.004),
                    (0.004, 0.002, 0.005),
                    (-0.001, 0.002, 0.005),
                ]
            )
            shape.CreateFaceVertexCountsAttr([4] * 6)
            shape.CreateFaceVertexIndicesAttr(
                [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
            )
            shape.CreateSubdivisionSchemeAttr("none")
            shape.AddRotateZOp().Set(j * 37)
            radius = 0.018 if j < 8 else 0.020
            pos = (
                radius * math.cos(j * 2.4),
                radius * math.sin(j * 2.4),
                -0.036 if j < 8 else -0.026 if j < 16 else -0.016,
            )
            color = (0.015, 0.20, 0.90)
        x.AddTranslateOp().Set(Gf.Vec3d(*pos))
        x.AddScaleOp().Set(Gf.Vec3f(1 if j == -1 else 0.001))
        mat = UsdShade.Material.Define(stage, base + "/Material")
        shader = UsdShade.Shader.Define(stage, base + "/Material/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        from pxr import Sdf

        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.25)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.20 if j == -1 else 1.0)
        # Translucent visual liquid; no claim of volumetric fluid optics.
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)
        parts.append(dict(name=name, collision=False))
    stage.GetRootLayer().Save()
    data = yaml.safe_load((source / "parameters.yaml").read_text())
    data["parameters"].update(usd_path="asset.usda", parts=parts)
    (out / "parameters.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    metadata = dict(
        source=str(source.relative_to(root)),
        author_script="scripts/build_assets/copper_evaporation_beaker.py",
        physics="Original vessel colliders and 0.15 kg rigid mass retained; liquid and crystals are visual only.",
        visual="Solution height and crystal size/color controlled by thermal process copper_evaporation trial.",
        limitations=[
            "No fluid slosh, spilling, changing mass or calibrated chemistry.",
            "Heat-resistant borosilicate is a scenario assumption, not a certification of the source mesh.",
        ],
        license="Source vessel attribution/license remains in referenced source asset; no relicensing.",
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
