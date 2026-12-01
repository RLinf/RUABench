"""Reuse the existing numeric instrument housing; show simulated sample temperature."""

import json
from copy import deepcopy
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont
from pxr import Sdf, Usd, UsdGeom, UsdShade

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (
    ROOT
    / "assets/models/furniture/temperature_display/variants/distill_footed_molded_polymer_white/v1"
)
DEST = ROOT / "assets/models/furniture/temperature_display/variants/sample_sim_readout/v1"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    source = yaml.safe_load((SOURCE / "parameters.yaml").read_text())["parameters"]
    parts = [deepcopy(p) for p in source["parts"] if not p["name"].startswith(("probe", "lead_"))]
    params = {"parts": parts, "half_size": [0.05, 0.125, 0.244]}
    author(
        DEST / "asset.usd",
        EntitySpec("sample_temperature", "static", "template/compound", (0, 0, 0), params),
        "compound",
    )
    stage = Usd.Stage.Open(str(DEST / "asset.usd"))
    image = Image.new("RGB", (800, 130), (8, 13, 14))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48)
    draw.text((400, 35), "SAMPLE  /  SIM  °C", font=font, fill=(220, 235, 235), anchor="mm")
    draw.text(
        (400, 96),
        "REDUCED THERMAL MODEL",
        font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 28),
        fill=(150, 170, 170),
        anchor="mm",
    )
    image.save(DEST / "label.png")
    mesh = UsdGeom.Mesh.Define(stage, "/Model/ReadoutLabel")
    mesh.CreatePointsAttr(
        [(0.022, 0.11, 0.205), (0.022, -0.11, 0.205), (0.022, -0.11, 0.240), (0.022, 0.11, 0.240)]
    )
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        [(1, 0), (0, 0), (0, 1), (1, 1)]
    )
    mat = UsdShade.Material.Define(stage, "/Model/ReadoutMaterial")
    shader = UsdShade.Shader.Define(stage, "/Model/ReadoutMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    tex = UsdShade.Shader.Define(stage, "/Model/ReadoutMaterial/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("label.png"))
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    uv = UsdShade.Shader.Define(stage, "/Model/ReadoutMaterial/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (DEST / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/compound", "parameters": params}, sort_keys=False)
    )
    (DEST / "metadata.json").write_text(
        json.dumps(
            {
                "physics": {"role": "static instrument"},
                "visual": {"reused_source": str(SOURCE.relative_to(ROOT))},
                "geometry": {
                    "units": "m",
                    "reuse": "Original housing, foot, screen and digit parts; source probe/cable not instantiated.",
                },
                "active": {},
                "passive": {
                    "sample_temperature": {
                        "consumer": "thermal process Task.visual_commands",
                        "source": "model.items[0].temp",
                        "units": "C",
                        "resolution_c": 0.1,
                    }
                },
                "limitations": [
                    "Displays reduced simulated SAMPLE state, not hotplate temperature or physical probe measurement.",
                    "No probe/cable is drawn or claimed. True measurement action awaits user scenario selection.",
                ],
            },
            indent=2,
        )
        + "\n"
    )
    (DEST / "asset.json").write_text(
        json.dumps(
            {
                "schema": "rbench.asset.v2",
                "family": "temperature_display",
                "variant": "sample_sim_readout",
                "version": 1,
                "usd": "asset.usd",
                "provenance": {
                    "source": str(SOURCE.relative_to(ROOT)),
                    "author_script": "scripts/build_assets/sample_temperature_display.py",
                    "changes": "Reuses housing/numeric parts, removes original vapour probe and labels explicit simulated sample state.",
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
