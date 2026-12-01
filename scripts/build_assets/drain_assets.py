"""Adapt the existing drainage apparatus with usable clearance and folded debris."""

import argparse
import json
import math
import os
from copy import deepcopy

import yaml
from pxr import Gf, Sdf, Usd, UsdPhysics, UsdShade

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.dispensing_assets import tube
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import COLORS, ROOT, TEXTURES, finish, optical, part
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register
from scripts.build_assets.wet_parcel_assets import PAPER_COLORS, PAPER_TEXTURES

PAPER_TINTS = {
    "kraft": (0.61, 0.41, 0.21),
    "ivory": (0.8, 0.77, 0.65),
    "red": (0.58, 0.035, 0.022),
    "blue": (0.04, 0.2, 0.38),
    "olive": (0.2, 0.29, 0.12),
}

PAN_DESIGNS = ("legged", "rimmed", "ribbed", "round_feet", "braced")
DEBRIS_DESIGNS = ("folded", "double_fold", "tented", "corner_flap", "split_flap")
PIPE_DESIGNS = ("straight", "elbow", "offset", "double_rail", "low_arch")


def build(family, design, texture, color):
    source_name = {
        "drain_tray": "drain_pan",
        "drain_debris": "drain_blocker",
        "drain_plumbing": "drain_pipes",
    }[family]
    source = ROOT / f"assets/models/containers/packing_station/variants/{source_name}/v1"
    params = deepcopy(yaml.safe_load((source / "parameters.yaml").read_text())["parameters"])
    category = (
        "objects"
        if family == "drain_debris"
        else "containers"
        if family == "drain_tray"
        else "furniture"
    )
    variant = f"{design}_{texture}_{color}"
    folder = ROOT / f"assets/models/{category}/{family}/variants/{variant}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    path.unlink(missing_ok=True)
    if family == "drain_tray":
        items = params["parts"]
        for i, (x, y) in enumerate(
            ((-0.145, -0.12), (-0.145, 0.12), (0.145, -0.12), (0.145, 0.12))
        ):
            items.append(
                part(
                    "leg" + str(i),
                    [0.012, 0.012, 0.0425],
                    [x, y, -0.0425],
                    COLORS[color],
                    **({"shape": "cylinder"} if design == "round_feet" else {}),
                )
            )
        if design == "rimmed":
            items += [
                part("rim" + str(i), [0.175, 0.009, 0.004], [0, y, 0.09], COLORS[color])
                for i, y in enumerate((-0.15, 0.15))
            ]
        if design == "ribbed":
            items += [
                part("rib" + str(i), [0.006, 0.006, 0.043], [x, -0.153, 0.045], COLORS[color])
                for i, x in enumerate((-0.12, -0.06, 0, 0.06, 0.12))
            ]
        if design == "braced":
            items += [
                tube("brace" + str(i), [-0.145, y, -0.07], [0.145, y, -0.015], 0.006)
                for i, y in enumerate((-0.12, 0.12))
            ]
        # Clear front is a viewing wall, not an imaginary surface-level display.
        finished = [p for p in items if p["name"] not in ("water", "safe_mark", "wall_x1")]
        role = "static"
        functions = [
            "open drainage aperture",
            "support of blocking debris",
            "visible finite water level",
            "raised routing clearance",
        ]
    elif family == "drain_debris":
        params["parts"] = [params["parts"][0]]
        items = params["parts"]
        tone = PAPER_TINTS[color]
        for i, x in enumerate((-0.010, 0.010)):
            items.append(part("fold" + str(i), [0.002, 0.015, 0.025], [x, 0, 0.031], tone))
        items.append(part("fold_top", [0.012, 0.015, 0.002], [0, 0, 0.054], tone))
        if design == "double_fold":
            items.append(part("flap", [0.023, 0.003, 0.018], [0, 0.023, 0.024], tone))
        if design == "tented":
            items.append(
                part(
                    "flap",
                    [0.028, 0.003, 0.018],
                    [0, -0.024, 0.024],
                    tone,
                    orientation_wxyz=[math.cos(math.pi / 12), math.sin(math.pi / 12), 0, 0],
                )
            )
        if design == "corner_flap":
            items.append(part("flap", [0.009, 0.012, 0.010], [0.028, 0.025, 0.016], tone))
        if design == "split_flap":
            items.append(part("flap", [0.025, 0.003, 0.010], [0, -0.028, 0.016], tone))
        params.update(support_contacts=["pan", "waste"], robot_contact=True)
        finished = items
        role = "movable"
        functions = [
            "cover the original 80 mm obstruction footprint",
            "grasp the folded paper faces",
            "supported disposal",
        ]
    else:
        items = [
            tube("inlet_vertical", [0.17, 0.1, -0.085], [0.17, 0.1, 0.28], 0.009),
            tube("inlet_horizontal", [0.17, 0.1, 0.28], [0.04, 0.1, 0.28], 0.009),
            part(
                "inflow",
                [0.003, 0.003, 0.12],
                [0.04, 0.1, 0.15],
                (0.1, 0.5, 0.9),
                shape="cylinder",
                collision=False,
                opacity=0.8,
            ),
            tube("outlet_drop", [0, 0, 0], [0, 0, -0.055], 0.008),
            tube("outlet_run", [0, 0, -0.055], [0.29, 0, -0.055], 0.008),
            tube("outlet_down", [0.29, 0, -0.055], [0.29, 0, -0.85], 0.008),
        ]
        if design == "elbow":
            items += [tube("supply", [0.17, 0.1, 0.28], [0.17, 0.2, 0.28], 0.009)]
        if design == "offset":
            items += [tube("supply", [0.17, 0.1, 0.28], [0.22, 0.17, 0.28], 0.009)]
        if design == "double_rail":
            items += [tube("support", [0.20, 0.1, -0.085], [0.20, 0.1, 0.28], 0.006)]
        if design == "low_arch":
            items += [tube("support", [0.17, 0.1, 0.1], [0.04, 0.1, 0.28], 0.006)]
        params["parts"] = items
        params["half_size"] = [0.31, 0.22, 0.85]
        finished = [p for p in items if p["name"] != "inflow"]
        role = "static"
        functions = ["fixed inlet routing", "unobstructed outlet routing beyond table edge"]
    author(path, EntitySpec(family, role, "template/compound", (0, 0, 0), params), "compound")
    stage = Usd.Stage.Open(str(path))
    finish(
        stage,
        finished,
        folder,
        "molded_polymer" if family == "drain_debris" else texture,
        "orange" if family == "drain_debris" else color,
        family,
        design,
    )
    if family == "drain_debris":
        # Reuse actual paper surface maps; geometry construction above is shared.
        shader = UsdShade.Shader(stage.GetPrimAtPath("/Model/Finish/Shader"))
        shader.GetInput("diffuseColor").Set(Gf.Vec3f(*PAPER_TINTS[color]))
        base_texture, uv_scale = PAPER_TEXTURES[texture]
        uv = UsdShade.Shader(stage.GetPrimAtPath("/Model/Finish/UV"))
        uv_transform = UsdShade.Shader.Define(stage, "/Model/Finish/PaperUV")
        uv_transform.CreateIdAttr("UsdTransform2d")
        uv_transform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(
            uv.ConnectableAPI(), "result"
        )
        uv_transform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(uv_scale))
        uv_transform.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        for channel in ("normal", "roughness", "color"):
            tex = UsdShade.Shader.Define(stage, "/Model/Finish/" + channel)
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(
                    os.path.relpath(
                        ROOT
                        / f"assets/models/objects/parcel/surfaces/{base_texture}_{channel}.png",
                        folder,
                    )
                )
            )
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                uv_transform.ConnectableAPI(), "result"
            )
            if channel == "color":
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(*PAPER_TINTS[color], 1)
                )
                tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
    if family == "drain_tray":
        optical(stage, "/Model/water", folder, "science_process", (0.1, 0.5, 0.8), 0.35)
        optical(stage, "/Model/wall_x1", folder, "marked_glass", (0.9, 0.94, 0.95), 0.025)
        # The original static tray is a real contact sensor target.
        UsdPhysics.RigidBodyAPI.Apply(stage.GetDefaultPrim()).CreateKinematicEnabledAttr(True)
    if family == "drain_plumbing":
        optical(stage, "/Model/inflow", folder, "science_process", (0.15, 0.55, 0.75), 0.65)
    stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    meta = dict(
        physics=dict(role=role),
        visual=dict(attributes=dict(design=design, texture=texture, color=color)),
        geometry=dict(reference_source=str(source.relative_to(ROOT)), pan_elevation_m=0.085),
        active={},
        passive=dict(functions=functions),
        limitations=[
            "Reduced finite-volume drainage; no CFD.",
            "Folded debris is rigid; deformation and paper failure are not simulated.",
            "Transparent inspection wall is a benchmark adaptation, not a copy of a commercial spill tray.",
        ],
    )
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = dict(
        asset_id=family + "_" + variant,
        version=1,
        category={"objects": "object", "containers": "container", "furniture": "furniture"}[
            category
        ],
        family=family,
        variant=variant,
        parameters="parameters.yaml",
        metadata="metadata.json",
        usd="asset.usd",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
        units="m_kg_s",
        license="Apache-2.0",
        author_script="scripts/build_assets/drain_assets.py",
        acceptance=dict(
            collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
        ),
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    families = [
        ("drain_tray", PAN_DESIGNS, TEXTURES, COLORS),
        ("drain_debris", DEBRIS_DESIGNS, PAPER_TEXTURES, PAPER_COLORS),
        ("drain_plumbing", PIPE_DESIGNS, TEXTURES, COLORS),
    ]
    if args.all:
        bundles = [
            build(f, d, t, c) for f, ds, ts, cs in families for d in ds for t in ts for c in cs
        ]
    else:
        bundles = [
            build("drain_tray", "legged", "molded_polymer", "white"),
            build("drain_debris", "folded", "kraft_fiber", "kraft"),
            build("drain_plumbing", "straight", "brushed_metal", "graphite"),
        ]
    register(bundles)
    print("Built", len(bundles), "drainage candidates")


if __name__ == "__main__":
    main()
