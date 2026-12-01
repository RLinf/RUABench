"""Reuse native reactor, enclosure and instrument parts for delayed process control."""

import argparse
import json
import math
import os
from copy import deepcopy

import yaml
from PIL import Image, ImageDraw, ImageFont
from pxr import Sdf, Usd, UsdGeom, UsdShade

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.dispensing_assets import tube
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import COLORS, ROOT, TEXTURES, finish, optical, part
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import outline_mesh, register
from scripts.build_assets.separation_assets import profile_mesh

DESIGNS = ("low_base", "twin_rod", "rear_frame", "round_base", "wide_base")
BOXES = ("low_box", "flanged", "ribbed", "rounded", "footed")
SEGMENTS = {
    "a": (0, 0.020, 0.007, 0.0014),
    "b": (0.008, 0.010, 0.0014, 0.007),
    "c": (0.008, -0.010, 0.0014, 0.007),
    "d": (0, -0.020, 0.007, 0.0014),
    "e": (-0.008, -0.010, 0.0014, 0.007),
    "f": (-0.008, 0.010, 0.0014, 0.007),
    "g": (0, 0, 0.007, 0.0014),
}


def text_label(stage, folder, name, label):
    surface = folder.parents[2] / "surfaces"
    surface.mkdir(exist_ok=True)
    image_path = surface / (label.replace(" ", "_") + ".png")
    if not image_path.exists():
        im = Image.new("RGB", (512, 128), (22, 27, 30))
        draw = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=76)
        draw.text((20, 15), label, font=font, fill=(235, 240, 240))
        im.save(image_path)
    base = "/Model/" + name
    geom = UsdGeom.Mesh.Define(stage, base + "/geometry")
    geom.CreatePointsAttr(
        [(0, -0.06, -0.012), (0, 0.06, -0.012), (0, 0.06, 0.012), (0, -0.06, 0.012)]
    )
    geom.CreateFaceVertexCountsAttr([4])
    geom.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    geom.CreateDoubleSidedAttr(True)
    geom.CreateSubdivisionSchemeAttr("none")
    UsdGeom.PrimvarsAPI(geom).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        [(0, 0), (1, 0), (1, 1), (0, 1)]
    )
    mat = UsdShade.Material.Define(stage, base + "/TextMaterial")
    sh = UsdShade.Shader.Define(stage, base + "/TextMaterial/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    uv = UsdShade.Shader.Define(stage, base + "/TextMaterial/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex = UsdShade.Shader.Define(stage, base + "/TextMaterial/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath(os.path.relpath(image_path, folder))
    )
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1)
    sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)


def build(family, design, texture, color):
    variant = f"{design}_{texture}_{color}"
    folder = ROOT / f"assets/models/furniture/{family}/variants/{variant}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    path.unlink(missing_ok=True)
    if family == "process_reactor":
        source = ROOT / "assets/models/furniture/compound/parameters/compound_reactor_2.yaml"
        params = deepcopy(yaml.safe_load(source.read_text())["parameters"])
        items = params["parts"]
        for p in items:
            if p["name"] in ("base", "lid"):
                p["color"] = list(COLORS[color])
        items[0]["half_size"] = [0.082, 0.078, 0.018]
        items[0]["position"][2] = 0.819
        for i, y in enumerate([0.06, 0.20]):
            items += [tube("support" + str(i), [0.02, y, 0.837], [0.02, y, 1.045], 0.005)]
        if design == "twin_rod":
            items += [tube("support2", [0.18, 0.20, 0.837], [0.18, 0.20, 1.045], 0.005)]
        if design == "rear_frame":
            items += [tube("bridge", [0.02, 0.06, 1.045], [0.02, 0.20, 1.045], 0.005)]
        if design == "round_base":
            items[0].update(shape="cylinder", half_size=[0.092, 0.092, 0.018])
        if design == "wide_base":
            items[0]["half_size"] = [0.095, 0.09, 0.018]
        items += [
            tube("jacket_in", [0.04, 0.13, 0.88], [0.00, 0.13, 0.88], 0.006),
            tube("jacket_out", [0.04, 0.13, 0.99], [0.00, 0.13, 0.99], 0.006),
            tube("feed", [0.08, 0.13, 1.036], [0.08, 0.13, 1.095], 0.005),
            tube("probe", [0.12, 0.13, 1.06], [0.12, 0.13, 0.90], 0.003),
            tube("feed_bend", [0.08, 0.13, 1.095], [0.08, 0.22, 1.095], 0.005),
        ]
        for i in range(16):
            angle = i * 2.399963
            r = 0.038 * math.sqrt((i + 0.5) / 16)
            items.append(
                part(
                    "crystal" + str(i),
                    [0.002, 0.002, 0.002],
                    [0.10 + r * math.cos(angle), 0.13 + r * math.sin(angle), 0.853],
                    (0.8, 0.9, 0.95),
                    collision=False,
                    opacity=0,
                )
            )
        items += [
            part(
                "outer_floor",
                [0.065, 0.065, 0.002],
                [0.1, 0.13, 0.839],
                (0.8, 0.9, 0.95),
                shape="cylinder",
            ),
            part(
                "inner_floor",
                [0.0587, 0.0587, 0.0015],
                [0.1, 0.13, 0.8505],
                (0.8, 0.9, 0.95),
                shape="cylinder",
            ),
            part(
                "inner_vessel",
                [0.0575, 0.0575, 0.0845],
                [0.1, 0.13, 0.9355],
                (0.8, 0.9, 0.95),
                shape="cylinder",
            ),
        ]
        params.update(parts=items, refined_visuals=True)
        finished = [p for p in items if p["name"] in ("base", "lid")]
        functions = [
            "fixed jacketed vessel arrangement",
            "model-driven liquid appearance",
            "optional model-driven crystal growth display",
        ]
    elif family == "process_console":
        source = (
            ROOT
            / "assets/models/furniture/control_box/variants/low_box_molded_polymer_white/v3/parameters.yaml"
        )
        items = [part("floor", [0.235, 0.047, 0.002], [0, 0, -0.022], COLORS[color])]
        items += [
            part("side" + str(i), [0.235, 0.003, 0.022], [0, y, 0], COLORS[color])
            for i, y in enumerate([-0.044, 0.044])
        ]
        items += [
            part("end" + str(i), [0.003, 0.041, 0.022], [x, 0, 0], COLORS[color])
            for i, x in enumerate([-0.232, 0.232])
        ]
        items += [
            part("top_side" + str(i), [0.235, 0.006, 0.002], [0, y, 0.022], COLORS[color])
            for i, y in enumerate([-0.041, 0.041])
        ]
        items += [
            part("bridge" + str(i), [0.0385, 0.035, 0.002], [x, 0, 0.022], COLORS[color])
            for i, x in enumerate([-0.0775, 0.0775])
        ]
        items += [
            part("top_end" + str(i), [0.0205, 0.035, 0.002], [x, 0, 0.022], COLORS[color])
            for i, x in enumerate([-0.2145, 0.2145])
        ]
        if design == "flanged":
            items += [
                part("flange" + str(i), [0.014, 0.045, 0.003], [x, 0, -0.021], COLORS[color])
                for i, x in enumerate([-0.246, 0.246])
            ]
        if design == "ribbed":
            items += [
                part("rib" + str(i), [0.003, 0.05, 0.005], [x, 0, -0.012], COLORS[color])
                for i, x in enumerate([-0.20, -0.10, 0, 0.10, 0.20])
            ]
        if design == "rounded":
            items += [
                part("trim" + str(i), [0.009, 0.047, 0.022], [x, 0, 0], COLORS[color])
                for i, x in enumerate([-0.235, 0.235])
            ]
        if design == "footed":
            items += [
                part("foot" + str(i), [0.02, 0.04, 0.004], [x, 0, -0.02], COLORS[color])
                for i, x in enumerate([-0.19, 0.19])
            ]
        params = dict(parts=items, half_size=[0.26, 0.05, 0.026])
        finished = items
        functions = [
            "fixed mounting for three native pushbuttons",
            "clear full downward cap and stem travel",
        ]
    else:
        source = ROOT / "assets/models/furniture/compound/parameters/compound_reactor_2.yaml"
        items = [
            part("housing", [0.018, 0.080, 0.055], [0, 0, 0.08], COLORS[color]),
            part("screen", [0.001, 0.072, 0.046], [0.019, 0, 0.08], (0.025, 0.03, 0.035)),
            part("foot", [0.045, 0.065, 0.006], [0, 0, 0.006], COLORS[color]),
            part("stem", [0.008, 0.012, 0.015], [0, 0, 0.027], COLORS[color]),
        ]
        if design == "flanged":
            items += [
                part("flange" + str(i), [0.022, 0.012, 0.045], [0, y, 0.08], COLORS[color])
                for i, y in enumerate([-0.08, 0.08])
            ]
        if design == "ribbed":
            items += [
                part("rib" + str(i), [0.021, 0.003, 0.04], [0, y, 0.08], COLORS[color])
                for i, y in enumerate([-0.06, -0.03, 0, 0.03, 0.06])
            ]
        if design == "rounded":
            items[0]["half_size"][1] = 0.072
            items += [
                part("trim" + str(i), [0.018, 0.008, 0.055], [0, y, 0.08], COLORS[color])
                for i, y in enumerate([-0.072, 0.072])
            ]
        if design == "footed":
            items[2]["half_size"] = [0.05, 0.078, 0.006]
        finished = [p for p in items if p["name"] != "screen"]
        if family == "temperature_display":
            for digit in range(3):
                for seg, (y, z, w, h) in SEGMENTS.items():
                    items.append(
                        part(
                            f"digit{digit}_{seg}",
                            [0.0006, w, h],
                            [0.021, -0.034 + digit * 0.030 + y, 0.075 + z],
                            (0.02, 0.04, 0.03),
                            collision=False,
                        )
                    )
            items += [
                part(
                    "decimal",
                    [0.0006, 0.0015, 0.0015],
                    [0.021, 0.013, 0.055],
                    (0.1, 0.9, 0.4),
                    collision=False,
                ),
                part("label", [0.001, 0.06, 0.008], [0.021, 0, 0.115], collision=False),
            ]
            functions = ["delayed reactor temperature indication in Celsius"]
            label = "TEMP C"
        elif family == "composition_display":
            for i in range(3):
                items += [
                    part(
                        "bar" + str(i),
                        [0.0006, 0.016, 0.028],
                        [0.021, -0.044 + i * 0.044, 0.071],
                        [(0.15, 0.45, 0.95), (0.1, 0.85, 0.45), (0.9, 0.28, 0.08)][i],
                        collision=False,
                    )
                ]
            items += [part("label", [0.001, 0.06, 0.008], [0.021, 0, 0.115], collision=False)]
            functions = ["delayed normalized composition channels A B C"]
            label = "A    B    C"
        else:
            items[0]["half_size"] = [0.010, 0.080, 0.055]
            items[1].update(
                name="light",
                position=[0.011, 0, 0.08],
                half_size=[0.001, 0.072, 0.046],
                color=[0.8, 0.8, 0.7],
            )
            finished = [p for p in items if p["name"] != "light"]
            functions = [
                "visible illumination-setting indication",
                "fixed rear lighting panel arrangement",
            ]
            label = None
        params = dict(parts=items, half_size=[0.05, 0.092, 0.14], display_kind=family)
    author(path, EntitySpec(family, "static", "template/compound", (0, 0, 0), params), "compound")
    stage = Usd.Stage.Open(str(path))
    finish(stage, finished, folder, texture, color, family, design)
    if family == "process_reactor":
        stage.RemovePrim("/Model/vessel/geometry")
        profile_mesh(stage, "/Model/vessel/geometry", [(-0.09, 0.064), (0.09, 0.064)], hollow=True)
        optical(stage, "/Model/vessel", folder, "marked_glass", (0.9, 0.95, 0.98), 0.08)
        stage.RemovePrim("/Model/inner_vessel/geometry")
        profile_mesh(
            stage,
            "/Model/inner_vessel/geometry",
            [(-0.0845, 0.0575), (0.0845, 0.0575)],
            hollow=True,
        )
        optical(stage, "/Model/inner_vessel", folder, "marked_glass", (0.9, 0.95, 0.98), 0.025)
        for name in ("outer_floor", "inner_floor"):
            optical(stage, "/Model/" + name, folder, "science_process", (0.8, 0.9, 0.95), 0.2)
        stage.RemovePrim("/Model/contents/geometry")
        profile_mesh(stage, "/Model/contents/geometry", [(-0.058, 0.056), (0.058, 0.056)])
        optical(stage, "/Model/contents", folder, "science_process", (0.7, 0.85, 0.86), 0.5)
        for i in range(16):
            name = "crystal" + str(i)
            stage.RemovePrim("/Model/" + name + "/geometry")
            m = UsdGeom.Mesh.Define(stage, "/Model/" + name + "/geometry")
            m.CreatePointsAttr(
                [
                    (0, 0, 0.0025),
                    (0, 0, -0.0025),
                    (0.002, 0, 0),
                    (0, 0.002, 0),
                    (-0.002, 0, 0),
                    (0, -0.002, 0),
                ]
            )
            m.CreateFaceVertexCountsAttr([3] * 8)
            m.CreateFaceVertexIndicesAttr(
                [0, 2, 3, 0, 3, 4, 0, 4, 5, 0, 5, 2, 1, 3, 2, 1, 4, 3, 1, 5, 4, 1, 2, 5]
            )
            m.CreateSubdivisionSchemeAttr("none")
            optical(stage, "/Model/" + name, folder, "science_process", (0.8, 0.9, 0.95), 0)
    elif family == "process_console" and design == "rounded":
        for i in range(2):
            outline_mesh(stage, f"/Model/trim{i}/geometry", [0.009, 0.047, 0.022], "oval")
    elif family in ["temperature_display", "composition_display"]:
        for p in items:
            if p["name"].startswith(("digit", "bar", "decimal")):
                optical(stage, "/Model/" + p["name"], folder, "science_process", p["color"], 1)
        stage.RemovePrim("/Model/label/geometry")
        text_label(stage, folder, "label", label)
    elif family == "culture_panel":
        optical(stage, "/Model/light", folder, "science_process", (0.8, 0.8, 0.7), 1)
    stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    (folder / "metadata.json").write_text(
        json.dumps(
            dict(
                physics=dict(role="static"),
                visual=dict(attributes=dict(design=design, texture=texture, color=color)),
                geometry=dict(reference_source=str(source.relative_to(ROOT)), units="m"),
                active={},
                passive=dict(functions=functions),
                limitations=[
                    "Instrument readouts preserve the task delayed observation channels; no new hidden-state sensor or calibrated analytical physics.",
                    "Crystal size and liquid appearance are qualitative displays of the reduced process model.",
                    "Panel brightness indicates illumination setting; optical irradiance transport is not simulated.",
                ],
            ),
            indent=2,
        )
        + "\n"
    )
    (folder / "asset.json").write_text(
        json.dumps(
            dict(
                asset_id=family + "_" + variant,
                version=1,
                family=family,
                variant=variant,
                category="furniture",
                units="m_kg_s",
                usd="asset.usd",
                parameters="parameters.yaml",
                metadata="metadata.json",
                files=["asset.usd", "parameters.yaml", "metadata.json"],
                license="Apache-2.0",
                author_script="scripts/build_assets/science_assets.py",
                acceptance=dict(
                    collision_overlay="not_checked",
                    functions="not_checked",
                    robot_video="not_checked",
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    bundles = [
        build(f, d, t, c)
        for f in [
            "process_reactor",
            "process_console",
            "temperature_display",
            "composition_display",
            "culture_panel",
        ]
        for d in (
            (DESIGNS if f == "process_reactor" else BOXES)
            if a.all
            else ("low_base",)
            if f == "process_reactor"
            else ("low_box",)
        )
        for t in (TEXTURES if a.all else TEXTURES[:1])
        for c in (COLORS if a.all else ("white",))
    ]
    register(bundles)
    print("Built", len(bundles))


if __name__ == "__main__":
    main()
