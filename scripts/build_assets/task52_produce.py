"""Reuse RoboCasa apple/RoboDojo pepper and author the order display material variant."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import yaml
from PIL import Image, ImageChops, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[2]
GREEN = ROOT / "assets/models/objects/chilled_food/variants/robodojo_green_pepper/v1"
RED = ROOT / "assets/models/objects/chilled_food/variants/robodojo_pepper/v1"
SCREEN_SOURCE = (
    ROOT
    / "assets/selected_user_work/assembly/assets/models/electronics/order_laptop/variants/artvip_samples/v1"
)
SCREEN = ROOT / "assets/models/electronics/order_laptop/variants/produce/v4"


def produce_carton():
    """Reuse the existing articulated carton author for a shallow produce stock box."""
    from scripts.build_assets.task1_inspection_cartons import build

    results = []
    for name, flaps in (
        ("artvip_order_380_shallow_open", {}),
        ("artvip_order_380_shallow_north_110", {"north": 110}),
        ("artvip_order_380_shallow_south_110", {"south": 110}),
    ):
        result = build(
            name,
            140,
            scale=(0.38 / 0.14, 0.28 / 0.065, 1.2),
            rotate_z=0,
            mass_kg=0.3,
            kinematic=True,
            flap_angles=flaps,
        )
        manifest = ROOT / Path(result["path"]).parent / "asset.json"
        data = json.loads(manifest.read_text())
        data["provenance"]["author_script"] = "scripts/build_assets/task52_produce.py"
        data["provenance"]["shared_author"] = "scripts/build_assets/task1_inspection_cartons.py"
        manifest.write_text(json.dumps(data, indent=2) + "\n")
        results.append(result)
    return results


def green_pepper():
    GREEN.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(GREEN / "asset.usda"))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    root.GetReferences().AddReference(os.path.relpath(RED / "asset.usd", GREEN))
    shader = UsdShade.Shader(stage.GetPrimAtPath("/Model/source/_materials/mat0/PbrPreview"))
    shader.GetInput("diffuseColor").DisconnectSource()
    shader.GetInput("diffuseColor").Set(Gf.Vec3f(0.035, 0.30, 0.018))
    stage.GetRootLayer().Save()
    params = yaml.safe_load((RED / "parameters.yaml").read_text())
    params["parameters"]["usd_path"] = "asset.usda"
    (GREEN / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    meta = json.loads((RED / "metadata.json").read_text())
    meta["visual"]["source_uv_and_materials_preserved"] = False
    meta["visual"]["modification"] = (
        "Green diffuse material; source mesh, UV, normal, metallic and roughness preserved."
    )
    meta["native_task_evidence"] = []
    meta["acceptance"] = {"native_task": "pending_for_this_variant"}
    meta.setdefault("provenance", {})["author_script"] = "scripts/build_assets/task52_produce.py"
    (GREEN / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (GREEN / "asset.json").write_text(
        json.dumps(
            {
                "asset_id": "robodojo_green_pepper",
                "version": 1,
                "usd": "asset.usda",
                "parameters": "parameters.yaml",
                "metadata": "metadata.json",
                "source": os.path.relpath(RED, GREEN),
                "license": "Apache-2.0",
                "author_script": "scripts/build_assets/task52_produce.py",
            },
            indent=2,
        )
        + "\n"
    )


def support_geometry(directory, output=None):
    """Preserve actual collision extrema under rotation instead of rotating a box."""
    import numpy as np
    from scipy.spatial import ConvexHull

    params = yaml.safe_load((directory / "parameters.yaml").read_text())
    usd = directory / params["parameters"]["usd_path"]
    stage = Usd.Stage.Open(str(usd))
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(stage.GetDefaultPrim()).GetInverse()
    points = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
            if prim.GetAttribute("physics:collisionEnabled").Get() is False:
                continue
            vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            transform = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
            points.extend(vertices @ transform[:3, :3] + transform[3, :3])
    points = np.unique(np.asarray(points), axis=0)
    vertices = points[ConvexHull(points).vertices]
    data = {
        "frame": "asset_root",
        "units": "m",
        "vertices_m": vertices.tolist(),
        "purpose": "Exact support extrema of source collision mesh vertices under rigid rotation; not a solid collision replacement.",
        "author_script": "scripts/build_assets/task52_produce.py",
        "source_usd_sha256": hashlib.sha256(usd.read_bytes()).hexdigest(),
    }
    destination = directory if output is None else output
    destination.mkdir(parents=True, exist_ok=True)
    if output is not None:
        wrapper = Usd.Stage.CreateNew(str(destination / "asset.usda"))
        original_root = stage.GetDefaultPrim()
        root = wrapper.DefinePrim(original_root.GetPath(), original_root.GetTypeName())
        root.GetReferences().AddReference(os.path.relpath(usd, destination))
        wrapper.SetDefaultPrim(root)
        UsdGeom.SetStageMetersPerUnit(wrapper, UsdGeom.GetStageMetersPerUnit(stage))
        UsdGeom.SetStageUpAxis(wrapper, UsdGeom.GetStageUpAxis(stage))
        wrapper.GetRootLayer().Save()
        params["parameters"]["usd_path"] = "asset.usda"
        source_manifest = directory / "asset.json"
        source = json.loads(source_manifest.read_text()) if source_manifest.exists() else {}
        manifest = {
            "asset_id": str(source.get("asset_id", directory.parent.name)) + "_support",
            "version": 1,
            "usd": "asset.usda",
            "parameters": "parameters.yaml",
            "support_geometry": "support_geometry.json",
            "source": os.path.relpath(directory, destination),
            "license": source.get("license"),
            "author_script": "scripts/build_assets/task52_produce.py",
            "modification": "Reference original geometry and add exact support extrema only.",
        }
        (destination / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (destination / "support_geometry.json").write_text(json.dumps(data, indent=2) + "\n")
    params["parameters"]["support_geometry_file"] = "support_geometry.json"
    (destination / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))


def countdown_overlay(stage, parameters, font_path="DejaVuSansMono-Bold.ttf"):
    """Opaque UV-selected digits, sharing the laptop's existing screen plane."""
    atlas = Image.new("RGB", (1000, 140), "#102030")
    draw = ImageDraw.Draw(atlas)
    font = ImageFont.truetype(str(font_path), 115)
    for digit in range(10):
        draw.text((100 * digit + 50, 70), str(digit), font=font, fill="#ffd05d", anchor="mm")
    atlas.save(SCREEN / "countdown_digits.png")
    material = UsdShade.Material.Define(stage, "/Model/CountdownMaterial")
    shader = UsdShade.Shader.Define(stage, "/Model/CountdownMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    texture = UsdShade.Shader.Define(stage, "/Model/CountdownMaterial/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("countdown_digits.png"))
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    reader = UsdShade.Shader.Define(stage, "/Model/CountdownMaterial/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    for channel in ("diffuseColor", "emissiveColor"):
        shader.CreateInput(channel, Sdf.ValueTypeNames.Color3f).ConnectToSource(
            texture.ConnectableAPI(), "rgb"
        )
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for i, pixel_x in enumerate((600, 680, 800, 880)):
        name = f"countdown_digit{i}"
        x0, x1 = (-0.14 + 0.28 * x / 1024 for x in (pixel_x, pixel_x + 70))
        z0, z1 = (0.194 - 0.176 * y / 640 for y in (155, 55))
        part = UsdGeom.Xform.Define(stage, f"/Model/{name}")
        part.AddRotateZOp().Set(90)
        mesh = UsdGeom.Mesh.Define(stage, f"/Model/{name}/geometry")
        # The screen faces local -Y. Offset toward the viewer, not behind it.
        mesh.CreatePointsAttr(
            [(x0, 0.1005, z0), (x1, 0.1005, z0), (x1, 0.1005, z1), (x0, 0.1005, z1)]
        )
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
        ).Set([(0, 0), (0.1, 0), (0.1, 1), (0, 1)])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        parameters["parts"].append(
            {
                "name": name,
                "position": [0, 0, 0],
                "half_size": [0.14, 0.001, 0.088],
                "visible": False,
                "collision": False,
            }
        )
    parameters["countdown_max_seconds"] = 5999


def opaque_order_page(stage, parameters):
    """One opaque screen and one UV atlas; no transparent page compositing."""
    pages = ("initial", "revised", "initial_swapped", "revised_swapped")
    atlas = Image.new("RGB", (1024 * len(pages), 640))
    for index, name in enumerate(pages):
        atlas.paste(Image.open(SCREEN / f"{name}.png").convert("RGB"), (1024 * index, 0))
    for name in ("initial", "revised"):
        stage.GetPrimAtPath(f"/Model/{name}_page").SetActive(False)
    parameters["order_page_count"] = len(pages)
    atlas.save(SCREEN / "orders.png")
    parameters["parts"] = [
        part for part in parameters["parts"] if part["name"] not in {"initial_page", "revised_page"}
    ]
    page = UsdGeom.Xform.Define(stage, "/Model/order_page")
    page.AddRotateZOp().Set(90)
    mesh = UsdGeom.Mesh.Define(stage, "/Model/order_page/geometry")
    mesh.CreatePointsAttr(
        [
            (-0.14, 0.1008, 0.018),
            (0.14, 0.1008, 0.018),
            (0.14, 0.1008, 0.194),
            (-0.14, 0.1008, 0.194),
        ]
    )
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        [(0, 0), (1 / len(pages), 0), (1 / len(pages), 1), (0, 1)]
    )
    material = UsdShade.Material.Define(stage, "/Model/order_page/Material")
    shader = UsdShade.Shader.Define(stage, "/Model/order_page/Material/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    texture = UsdShade.Shader.Define(stage, "/Model/order_page/Material/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("orders.png"))
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    reader = UsdShade.Shader.Define(stage, "/Model/order_page/Material/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    for channel in ("diffuseColor", "emissiveColor"):
        shader.CreateInput(channel, Sdf.ValueTypeNames.Color3f).ConnectToSource(
            texture.ConnectableAPI(), "rgb"
        )
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    parameters["parts"].append(
        {
            "name": "order_page",
            "position": [0, 0, 0],
            "half_size": [0.14, 0.001, 0.088],
            "visible": False,
            "collision": False,
        }
    )


def product_preview(path, size):
    """Fit the rendered product itself, keeping a small margin around its silhouette."""
    with Image.open(path) as image:
        source = image.convert("RGB")
    background = Image.new("RGB", source.size, source.getpixel((0, 0)))
    foreground = ImageChops.difference(source, background).point(
        lambda value: 255 if value > 24 else 0
    )
    bounds = foreground.getbbox()
    if bounds is not None:
        left, top, right, bottom = bounds
        margin = round(max(right - left, bottom - top) * 0.06)
        source = source.crop(
            (
                max(0, left - margin),
                max(0, top - margin),
                min(source.width, right + margin),
                min(source.height, bottom + margin),
            )
        )
    source.thumbnail(size, Image.Resampling.LANCZOS)
    return source


def display(previews, font_path="DejaVuSans.ttf", countdown_font_path="DejaVuSansMono-Bold.ttf"):
    SCREEN.mkdir(parents=True, exist_ok=True)
    font = str(font_path)
    for swapped in (False, True):
        for revised in (False, True):
            image = Image.new("RGB", (1024, 640), "#102030")
            draw = ImageDraw.Draw(image)

            def text(x, y, value, size, color="white"):
                draw.text((x, y), value, font=ImageFont.truetype(font, size), fill=color)

            text(28, 15, "FRUIT & VEGETABLE ORDER", 28)
            text(
                28,
                65,
                "ORDER UPDATED" if revised else "INITIAL ORDER",
                38,
                "#ffd05d" if revised else "#6be0bb",
            )
            text(595, 18, "UPDATED" if revised else "ORDER CHANGES IN", 27, "#ffd05d")
            text(759, 56, ":", 90, "#ffd05d")
            items = [
                ("apple", "APPLE"),
                ("green_pepper", "GREEN PEPPER") if revised else ("red_pepper", "RED PEPPER"),
            ]
            if swapped:
                items.reverse()
            for x, (name, title) in zip((30, 540), items):
                source = product_preview(previews / (name + ".png"), (450, 365))
                image.paste(
                    source, (x + (450 - source.width) // 2, 155 + (365 - source.height) // 2)
                )
                text(x, 535, title, 36)
            text(490, 300, "+", 36)
            text(
                30,
                590,
                "KEEP APPLE / RETURN RED / ADD GREEN"
                if revised
                else "LOAD BOTH ITEMS BEFORE THE COUNTDOWN ENDS",
                22,
                "#ffd05d",
            )
            name = ("revised" if revised else "initial") + ("_swapped" if swapped else "")
            image.save(SCREEN / f"{name}.png")
    stage = Usd.Stage.CreateNew(str(SCREEN / "asset.usda"))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(root)
    root.GetReferences().AddReference(os.path.relpath(SCREEN_SOURCE / "asset.usda", SCREEN))
    params = yaml.safe_load((SCREEN_SOURCE / "parameters.yaml").read_text())
    params["parameters"]["usd_path"] = "asset.usda"
    opaque_order_page(stage, params["parameters"])
    countdown_overlay(stage, params["parameters"], countdown_font_path)
    stage.GetRootLayer().Save()
    (SCREEN / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    meta = {
        "visual": {
            "initial": "initial.png",
            "order_atlas": "orders.png",
            "order_part": "order_page",
            "revised": "revised.png",
            "order_pages": [
                "initial.png",
                "revised.png",
                "initial_swapped.png",
                "revised_swapped.png",
            ],
            "countdown": {
                "format": "MM:SS",
                "maximum_seconds": 5999,
                "atlas": "countdown_digits.png",
                "parts": [f"countdown_digit{i}" for i in range(4)],
                "consumer": "W-U14 order_update_s minus sim_time_s, rounded up; zero displays ORDER UPDATED",
            },
        },
        "provenance": {
            "source": os.path.relpath(SCREEN_SOURCE, SCREEN),
            "author_script": "scripts/build_assets/task52_produce.py",
            "changes": "Produce order labels and native selected-asset thumbnails; source laptop physical geometry retained; one opaque UV-selected order page replaces transparent page compositing.",
            "preview_sha256": {
                n: hashlib.sha256((previews / (n + ".png")).read_bytes()).hexdigest()
                for n in ["apple", "red_pepper", "green_pepper"]
            },
        },
    }
    (SCREEN / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (SCREEN / "asset.json").write_text(
        json.dumps(
            {
                "asset_id": "order_laptop_produce",
                "version": 4,
                "usd": "asset.usda",
                "parameters": "parameters.yaml",
                "metadata": "metadata.json",
                "provenance": meta["provenance"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previews", type=Path)
    parser.add_argument("--font", default="DejaVuSans.ttf")
    parser.add_argument("--countdown-font", default="DejaVuSansMono-Bold.ttf")
    args = parser.parse_args()
    produce_carton()
    green_pepper()
    for directory in [ROOT / "assets/models/objects/apple/variants/robocasa_1/v1", RED, GREEN]:
        output = directory.parent.parent / (directory.parent.name + "_support") / "v1"
        support_geometry(directory, output)
    if args.previews:
        display(args.previews, args.font, args.countdown_font)
