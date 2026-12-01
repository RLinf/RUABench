"""Author an opaque, UV-driven sample-temperature display from the existing housing."""

import json
import shutil
from copy import deepcopy
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "assets/models/furniture/temperature_display/variants/sample_sim_readout/v1"
DEST = ROOT / "assets/models/furniture/temperature_display/variants/sample_sim_atlas/v1"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    # Rasterized glyphs are generated locally; no font file is a runtime dependency.
    atlas = Image.new("RGB", (1000, 140), (3, 7, 5))
    draw = ImageDraw.Draw(atlas)
    font = ImageFont.truetype("DejaVuSansMono.ttf", 120)
    for number in range(10):
        draw.text((number * 100 + 50, 65), str(number), font=font, fill=(50, 240, 125), anchor="mm")
    atlas.save(DEST / "digits_atlas.png")
    shutil.copyfile(SOURCE / "label.png", DEST / "label.png")
    source = Usd.Stage.Open(str(SOURCE / "asset.usd"))
    source.GetRootLayer().Export(str(DEST / "asset.usd"))
    stage = Usd.Stage.Open(str(DEST / "asset.usd"))
    parameters = deepcopy(yaml.safe_load((SOURCE / "parameters.yaml").read_text())["parameters"])
    old_digits = [p for p in parameters["parts"] if p["name"].startswith("digit")]
    for part in old_digits:
        stage.RemovePrim("/Model/" + part["name"])
    parameters["parts"] = [p for p in parameters["parts"] if p not in old_digits]

    material = UsdShade.Material.Define(stage, "/Model/DigitAtlasMaterial")
    shader = UsdShade.Shader.Define(stage, "/Model/DigitAtlasMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    texture = UsdShade.Shader.Define(stage, "/Model/DigitAtlasMaterial/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("digits_atlas.png"))
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    reader = UsdShade.Shader.Define(stage, "/Model/DigitAtlasMaterial/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    for name in ("diffuseColor", "emissiveColor"):
        shader.CreateInput(name, Sdf.ValueTypeNames.Color3f).ConnectToSource(
            texture.ConnectableAPI(), "rgb"
        )
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    for index in range(4):
        name = f"readout_digit{index}"
        position = [0.026, -0.05 + 0.032 * index, 0.151]
        part = UsdGeom.Xform.Define(stage, "/Model/" + name)
        part.AddTranslateOp().Set(Gf.Vec3d(*position))
        mesh = UsdGeom.Mesh.Define(stage, f"/Model/{name}/geometry")
        mesh.CreatePointsAttr(
            [(0, -0.015, -0.027), (0, 0.015, -0.027), (0, 0.015, 0.027), (0, -0.015, 0.027)]
        )
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
        ).Set([(0, 0), (0.1, 0), (0.1, 1), (0, 1)])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        # Bounds describe a noncolliding visual quad; the USD contains its exact geometry.
        parameters["parts"].append(
            {
                "name": name,
                "position": position,
                "half_size": [0.0006, 0.015, 0.027],
                "collision": False,
            }
        )
    stage.GetRootLayer().Save()
    (DEST / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/compound", "parameters": parameters}, sort_keys=False)
    )
    metadata = json.loads((SOURCE / "metadata.json").read_text())
    metadata["geometry"]["reuse"] = (
        "Original housing, foot, screen and decimal; four fixed noncolliding digit quads replace the moving segments."
    )
    metadata["visual"]["digit_atlas"] = {
        "file": "digits_atlas.png",
        "columns": 10,
        "order": "0123456789",
        "font": "DejaVu Sans Mono",
    }
    metadata["passive"]["sample_temperature"] = {
        "consumer": "Task.visual_commands / VisualCommand.mesh_uvs",
        "units": "C",
        "resolution_c": 0.1,
        "parts": [f"readout_digit{i}" for i in range(4)],
        "format": "zero-padded 000.0, clamp to [0, 999.9]; decimal is fixed geometry",
        "uv_order": "(n/10,0), ((n+1)/10,0), ((n+1)/10,1), (n/10,1)",
    }
    (DEST / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (DEST / "asset.json").write_text(
        json.dumps(
            {
                "schema": "rbench.asset.v2",
                "family": "temperature_display",
                "variant": "sample_sim_atlas",
                "version": 1,
                "usd": "asset.usd",
                "provenance": {
                    "source": str(SOURCE.relative_to(ROOT)),
                    "author_script": "scripts/build_assets/sample_temperature_atlas.py",
                    "changes": "Fixed opaque digit atlas with UV updates; original collision geometry retained.",
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
