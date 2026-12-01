"""Reuse existing paper parcels, adding a moisture display without changing shapes."""

import argparse
import json
import os
from copy import deepcopy

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from scripts.build_assets.mixing_assets import ROOT
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register

DESIGNS = ("sealed_carton", "tuck_carton", "strapped_carton", "padded_mailer", "wrapped_parcel")


PAPER_TEXTURES = {
    "kraft_fiber": ("kraft_fiber", 1.0),
    "corrugated_paper": ("corrugated_paper", 1.0),
    "coated_paper": ("coated_paper", 1.0),
    "fine_kraft": ("kraft_fiber", 2.5),
    "fine_corrugated": ("corrugated_paper", 2.5),
}
PAPER_COLORS = ("kraft", "ivory", "red", "blue", "olive")


def build_paper(design, texture, color):
    """Reuse a paper parcel by USD reference, including its original labels/physics."""
    base_texture, scale = PAPER_TEXTURES[texture]
    source = ROOT / f"assets/models/objects/parcel/variants/{design}_{base_texture}_{color}/v1"
    variant = f"{design}_{texture}_{color}"
    folder = ROOT / f"assets/models/objects/wet_parcel/variants/{variant}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    root.GetReferences().AddReference(os.path.relpath(source / "asset.usd", folder))
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    params = deepcopy(yaml.safe_load((source / "parameters.yaml").read_text()))
    p = params["parameters"]
    p.pop("source", None)
    p.update(
        usd_path="asset.usd",
        support_contacts=["dest0"],
        place_offset_m=p["grasp_offset_m"] + p["half_size"][2],
        wetness_part="WetPaper",
    )
    p["parts"] = [
        dict(
            name="WetPaper",
            position=[0, 0, 0],
            half_size=[0.001] * 3,
            collision=False,
            visible=False,
        )
    ]
    UsdGeom.Xform.Define(stage, "/Model/WetPaper")
    material = UsdShade.Material.Define(stage, "/Model/WetPaper/Material")
    shader = UsdShade.Shader.Define(stage, "/Model/WetPaper/Material/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(
        Sdf.AssetPath(os.path.relpath(ROOT / "assets/shared/materials/wet_paper.mdl", folder)),
        "mdl",
    )
    shader.SetSourceAssetSubIdentifier("wet_paper", "mdl")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0))
    shader.CreateInput("baseTint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*p["color"]))
    shader.CreateInput("textureScale", Sdf.ValueTypeNames.Float).Set(scale)
    shader.CreateInput("bodyHalfHeight", Sdf.ValueTypeNames.Float).Set(p["half_size"][2] / 1.6)
    shader.CreateInput("paperTexture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath(
            os.path.relpath(
                ROOT / f"assets/models/objects/parcel/surfaces/{base_texture}_color.png", folder
            )
        )
    )
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Gprim) and any(
            n in str(prim.GetPath()) for n in ("PackageBody", "LidFlap", "TuckTab", "CrimpSeam")
        ):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    stage.GetRootLayer().Save()
    (folder / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    meta = deepcopy(json.loads((source / "metadata.json").read_text()))
    meta["visual"]["attributes"] = dict(design=design, texture=texture, color=color)
    meta["geometry"]["shared_design"] = os.path.relpath(
        ROOT / f"assets/models/objects/parcel/designs/{design}/v1/geometry.usd", folder
    )
    meta["active"]["functions"] = ["direct grasp", "upright transport", "supported placement"]
    meta["process_display"] = dict(
        part="WetPaper", input="absorbed moisture fraction", consumer="LiquidTask"
    )
    meta["limitations"] = [
        "Rigid paper parcel; deformation and strength loss are not simulated.",
        "Moisture front is qualitative. Fine textures reuse existing paper maps at a finer UV frequency.",
    ]
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = dict(
        schema="rbench.asset.v2",
        asset_id="wet_parcel_" + variant,
        version=1,
        family="wet_parcel",
        variant=variant,
        category="object",
        units="m_kg_s",
        usd="asset.usd",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
        provenance=dict(source=str(source.relative_to(ROOT)), license="Apache-2.0"),
        author_script="scripts/build_assets/wet_parcel_assets.py",
        acceptance=dict(
            collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
        ),
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    bundles = [
        build_paper(d, t, c)
        for d in (DESIGNS if a.all else DESIGNS[:1])
        for t in (PAPER_TEXTURES if a.all else ("corrugated_paper",))
        for c in (PAPER_COLORS if a.all else PAPER_COLORS[:1])
    ]
    register(bundles)
    print("Adapted", len(bundles), "paper parcels")


if __name__ == "__main__":
    main()
