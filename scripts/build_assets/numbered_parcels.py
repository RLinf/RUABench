"""Task 0: reference existing parcel geometry and add visual-only number labels."""

import json
import math
import os
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont
from pxr import Sdf, Usd, UsdGeom, UsdShade

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "assets/selected_user_work/transport/assets/models/objects"
OUTPUT = ROOT / "assets/models/objects/numbered_parcel"
SOURCES = {
    "carton": SOURCE / "shipping_carton/variants/polyprops_kraft_red_flat_large/v1",
    "tube": SOURCE / "mailing_tube/variants/kraft_blue_horizontal_long/v1",
}


def main():
    for shape, source in SOURCES.items():
        recipe = yaml.safe_load((source / "parameters.yaml").read_text())
        for number in range(1, 7):
            for face in ("front", "back"):
                directory = OUTPUT / f"variants/{shape}_{number}_{face}/v1"
                directory.mkdir(parents=True, exist_ok=True)
                im = Image.new("RGB", (512, 512), "white")
                draw = ImageDraw.Draw(im)
                draw.rounded_rectangle((8, 8, 504, 504), 30, outline="black", width=12)
                font = ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 400
                )
                draw.text((256, 220), str(number), font=font, fill="black", anchor="mm")
                # Underline disambiguates orientation (especially 6).
                draw.line((125, 445, 387, 445), fill="black", width=16)
                im.rotate(90).save(directory / "number.png")
                stage = Usd.Stage.CreateNew(str(directory / "asset.usda"))
                model = UsdGeom.Xform.Define(stage, "/Model")
                model.GetPrim().GetReferences().AddReference(
                    os.path.relpath(source / "asset.usd", directory)
                )
                stage.SetDefaultPrim(model.GetPrim())
                UsdGeom.SetStageMetersPerUnit(stage, 1)
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                # Label follows the body, has no mass or collision; source physics unchanged.
                mesh = UsdGeom.Mesh.Define(stage, "/Model/NumberLabel")
                sign = 1 if face == "front" else -1
                if shape == "carton":
                    a, b, z = 0.027, 0.027, sign * 0.0228
                    points = [(-a, -b, z), (a, -b, z), (a, b, z), (-a, b, z)]
                    counts, indices, uv = [4], [0, 1, 2, 3], [(0, 0), (1, 0), (1, 1), (0, 1)]
                else:
                    # Conformal patch around cylinder X axis; never intersects radius25.065mm.
                    points, uv, counts, indices = [], [], [], []
                    for j in range(17):
                        v = j / 16
                        angle = (v - 0.5) * 1.8
                        for x, u in ((-0.027, 0), (0.027, 1)):
                            points.append(
                                (x, 0.0254 * math.sin(angle), sign * 0.0254 * math.cos(angle))
                            )
                            uv.append((u, v))
                    for j in range(16):
                        indices.extend((2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2))
                        counts.append(4)
                if face == "back":
                    uv = [(1 - u, v) for u, v in uv]
                mesh.CreatePointsAttr(points)
                mesh.CreateFaceVertexCountsAttr(counts)
                mesh.CreateFaceVertexIndicesAttr(indices)
                mesh.CreateSubdivisionSchemeAttr("none")
                mesh.CreateDoubleSidedAttr(True)
                UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
                ).Set(uv)
                material = UsdShade.Material.Define(stage, "/Model/NumberMaterial")
                shader = UsdShade.Shader.Define(stage, "/Model/NumberMaterial/Surface")
                shader.CreateIdAttr("UsdPreviewSurface")
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.75)
                tex = UsdShade.Shader.Define(stage, "/Model/NumberMaterial/Texture")
                tex.CreateIdAttr("UsdUVTexture")
                tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("number.png"))
                tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                st = UsdShade.Shader.Define(stage, "/Model/NumberMaterial/UV")
                st.CreateIdAttr("UsdPrimvarReader_float2")
                st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                st.CreateOutput("result", Sdf.ValueTypeNames.Float2)
                tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                    st.ConnectableAPI(), "result"
                )
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                    tex.ConnectableAPI(), "rgb"
                )
                shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
                material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
                stage.GetRootLayer().Save()
                derived = {"asset_id": recipe["asset_id"], "parameters": dict(recipe["parameters"])}
                derived["parameters"].update(
                    usd_path="asset.usda", support_contacts=["conveyor"], robot_contact=True
                )
                (directory / "parameters.yaml").write_text(yaml.safe_dump(derived, sort_keys=False))
                source_manifest = json.loads((source / "asset.json").read_text())
                (directory / "asset.json").write_text(
                    json.dumps(
                        {
                            "schema": "rbench.asset.v2",
                            "family": "numbered_parcel",
                            "variant": f"{shape}_{number}_{face}",
                            "version": 1,
                            "usd": "asset.usda",
                            "parameters": "parameters.yaml",
                            "dependencies": [
                                os.path.relpath(source / "asset.usd", directory),
                                "number.png",
                            ],
                            "provenance": {
                                "inherited_source": source_manifest["provenance"],
                                "changes": "Visual number decal only; no physical geometry changes.",
                                "author_script": "scripts/build_assets/numbered_parcels.py",
                            },
                            "acceptance": {"robot_video": "not_verified_for_numbered_task"},
                        },
                        indent=2,
                    )
                    + "\n"
                )
                (directory / "metadata.json").write_text(
                    json.dumps(
                        {
                            "source": str(source.relative_to(ROOT)),
                            "license": "Inherited from source asset; original procedural number decal.",
                            "number": number,
                            "label_face": face,
                            "reference_frame": "Model local; front +Z, back -Z",
                            "geometry_change": "Non-colliding label mesh only. Source rigid body, collision, mass and inertia preserved.",
                            "author_script": "scripts/build_assets/numbered_parcels.py",
                            "function": "Visible printed number; no OCR, visibility oracle or automatic flip.",
                        },
                        indent=2,
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
