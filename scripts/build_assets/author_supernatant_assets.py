"""Build graduated optical vessels for task 54 (meters, kilograms, seconds).

Run: python -m scripts.build_assets.author_supernatant_assets
The rectangular openings and collision walls retain the original task geometry.
Graduations are fixed volume markings, not runtime state or decision labels.
"""

import json
from copy import deepcopy
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.package import refresh_dependencies

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT / "assets/models/containers/optical_cell/variants"


def scale_texture(path, *, width_m, height_m, half_m, step_ml, maximum_ml):
    """Draw a physical scale whose zero is at the vessel's inner floor."""
    width, height = 256, 1024
    image = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=38)
    area = 4 * half_m**2
    for volume in range(step_ml, maximum_ml + 1, step_ml):
        level = volume / (area * 1e6)
        y = round((1 - level / height_m) * (height - 1))
        major = volume % (2 * step_ml) == 0
        draw.line((5, y, 85 if major else 48, y), fill=(24, 38, 45, 255), width=5)
        if major:
            draw.text((98, y), str(volume), font=font, anchor="lm", fill=(24, 38, 45, 255))
    draw.text((8, 12), "mL", font=font, fill=(24, 38, 45, 255))
    image.save(path)
    return dict(width_m=width_m, height_m=height_m, step_ml=step_ml, maximum_ml=maximum_ml)


def textured_scale(stage, *, half, wall_y, width, height):
    """A printed strip on the outside front wall; it has no collision."""
    mesh = UsdGeom.Mesh.Define(stage, "/Model/graduations")
    left, right = half - width, half
    bottom, top = 0.003, 0.003 + height
    mesh.CreatePointsAttr(
        [
            Gf.Vec3f(left, wall_y, bottom),
            Gf.Vec3f(right, wall_y, bottom),
            Gf.Vec3f(right, wall_y, top),
            Gf.Vec3f(left, wall_y, top),
        ]
    )
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    ).Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    material = UsdShade.Material.Define(stage, "/Model/ScaleMaterial")
    shader = UsdShade.Shader.Define(stage, "/Model/ScaleMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    texture = UsdShade.Shader.Define(stage, "/Model/ScaleMaterial/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("graduations.png"))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    reader = UsdShade.Shader.Define(stage, "/Model/ScaleMaterial/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        texture.ConnectableAPI(), "rgb"
    )
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
        texture.ConnectableAPI(), "a"
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.65)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def build(root=ROOT):
    root = Path(root)
    for name, recipe_name, half, step, maximum in (
        ("settling", "source", 0.032, 20, 300),
        ("collection", "receiver", 0.015, 5, 70),
    ):
        folder = root / "assets/models/containers/optical_cell/variants" / name / "v1"
        folder.mkdir(parents=True, exist_ok=True)
        source = root / f"assets/models/furniture/compound/parameters/compound_{recipe_name}.yaml"
        params = deepcopy(yaml.safe_load(source.read_text())["parameters"])
        for part in params["parts"]:
            if part["name"] == "floor":
                part["color"] = [0.20, 0.28, 0.32]
            elif part["name"].startswith("wall"):
                part["color"] = [0.91, 0.97, 0.98]
                part["opacity"] = 0.12
        if name == "settling":
            params["parts"].append(
                dict(
                    name="sediment",
                    half_size=[half, half, 0.0005],
                    position=[0, 0, 0.0035],
                    color=[0.31, 0.18, 0.065],
                    collision=False,
                    opacity=0.0,
                )
            )
        # The narrow blue rims sit inside the existing wall collision envelopes.
        for wall in [p for p in params["parts"] if p["name"].startswith("wall")]:
            size = list(wall["half_size"])
            size[2] = 0.001
            params["parts"].append(
                dict(
                    name="rim_" + wall["name"],
                    half_size=size,
                    position=[*wall["position"][:2], 0.094],
                    color=[0.035, 0.23, 0.30],
                    collision=False,
                )
            )
        spec = EntitySpec(name, "static", "template/compound", (0, 0, 0), params)
        author(folder / "asset.usd", spec, "compound")
        width, height = min(0.019, half), 0.088
        scale = scale_texture(
            folder / "graduations.png",
            width_m=width,
            height_m=height,
            half_m=half,
            step_ml=step,
            maximum_ml=maximum,
        )
        stage = Usd.Stage.Open(str(folder / "asset.usd"))
        wall_y = -params["half_size"][1] - 0.00205
        textured_scale(stage, half=half, wall_y=wall_y, width=width, height=height)
        for prim in stage.Traverse():
            if prim.IsA(UsdShade.Shader) and prim.GetName() == "Shader":
                roughness = UsdShade.Shader(prim).GetInput("roughness")
                roughness.Set(0.18 if "/wall" in str(prim.GetPath()) else 0.48)
        stage.GetRootLayer().Save()
        (folder / "parameters.yaml").write_text(
            yaml.safe_dump(
                dict(asset_id="template/compound", parameters=dict(params, usd_path="asset.usd")),
                sort_keys=False,
            )
        )
        metadata = dict(
            physics={"role": "static open vessel", "collision": "original floor and four walls"},
            visual={"design": "graduated rectangular optical cell", "scale": scale},
            geometry={"units": "m", "liquid_half_width_m": half, "inner_floor_z_m": 0.003},
            active={},
            passive={
                "functions": ["open-tip access", "liquid reception", "volume scale"]
                + (["settling and sediment display"] if name == "settling" else [])
            },
            limitations=[
                "Effective liquid cross-section is inset from the collision walls.",
                "Liquid and sediment are process-driven noncolliding visual volumes.",
            ],
        )
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        manifest = dict(
            asset_id="optical_cell_" + name,
            version=1,
            category="containers",
            parameters="parameters.yaml",
            metadata="metadata.json",
            usd="asset.usd",
            files=["asset.usd", "parameters.yaml", "metadata.json", "graduations.png"],
            units="m_kg_s",
            author_script="scripts/build_assets/author_supernatant_assets.py",
            license="Apache-2.0",
            acceptance=dict.fromkeys(
                ("collision_overlay", "functions", "robot_video"), "not_checked"
            ),
        )
        (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
        refresh_dependencies(folder / "asset.json")


if __name__ == "__main__":
    build()
