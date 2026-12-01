"""Reuse five existing instrument enclosures for a distillation-head thermometer."""

import argparse
import fcntl
import json
from copy import deepcopy
from pathlib import Path
from tempfile import gettempdir

import yaml
from PIL import Image, ImageDraw, ImageFont
from pxr import Usd, UsdGeom

from rbench.env.scene.scene_types import EntitySpec
from rbench.task.tasks.l_distill_01 import thermometer_colour as thermometer_colour
from scripts.build_assets.dispensing_assets import tube
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import COLORS, ROOT, TEXTURES, finish, optical, part
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register
from scripts.build_assets.science_assets import BOXES, SEGMENTS, text_label


def build(design, texture, color):
    source = (
        ROOT / f"assets/models/furniture/temperature_display/variants/{design}_{texture}_{color}/v1"
    )
    version = 3
    folder = source.parent.parent / f"distill_{design}_{texture}_{color}/v{version}"
    face_x = 0.023 if design == "ribbed" else 0.019
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "asset.json").exists():
        return folder
    params = deepcopy(yaml.safe_load((source / "parameters.yaml").read_text())["parameters"])
    items = [
        p
        for p in params["parts"]
        if not p["name"].startswith(("digit", "decimal", "label", "screen"))
    ]
    for p in items:
        if p["name"] == "housing":
            p.update(half_size=[0.018, 0.125, 0.105], position=[0, 0, 0.139])
        elif p["name"].startswith(("rib", "flange", "trim")):
            p["position"][1] *= 1.65
            p["position"][2] = 0.139
            p["half_size"][2] *= 1.8
        elif p["name"] == "foot":
            p["half_size"][1] *= 1.4
    items.append(
        part(
            "screen", [0.001, 0.118, 0.097], [face_x, 0, 0.139], [0.03, 0.04, 0.04], collision=False
        )
    )
    # A continuous temperature scale, not a hidden composition or quality lamp.
    for index in range(40):
        items.append(
            part(
                f"temperature_scale_{index}",
                [0.0006, 0.0026, 0.010],
                [face_x + 0.003, -0.102 + (index + 0.5) * 0.204 / 40, 0.094],
                thermometer_colour(65 + (index + 0.5) * 60 / 40),
                collision=False,
            )
        )
    for name, x, width, height, rgb in (
        ("temperature_marker_outline", face_x + 0.004, 0.0036, 0.016, [1, 1, 1]),
        ("temperature_marker", face_x + 0.005, 0.0017, 0.014, [0.01, 0.01, 0.01]),
    ):
        items.append(part(name, [0.0005, width, height], [x, -0.102, 0.094], rgb, collision=False))
    for digit in range(4):
        for seg, (y, z, w, h) in SEGMENTS.items():
            items.append(
                part(
                    f"digit{digit}_{seg}",
                    [0.0006, w, h],
                    [face_x + 0.003, -0.05 + digit * 0.032 + y, 0.151 + z],
                    [0.03, 0.04, 0.04],
                    collision=False,
                )
            )
    items.append(
        part(
            "decimal",
            [0.0006, 0.002, 0.002],
            [face_x + 0.003, 0.031, 0.129],
            [0.15, 0.95, 0.45],
            collision=False,
        )
    )
    # Fixed probe at the vapour take-off, with cable routed outside the cup corridor.
    items += [
        tube("probe", [-0.07, 0.67, 0.654], [-0.07, 0.67, 0.602], 0.0025),
        tube("probe_head", [-0.07, 0.67, 0.654], [-0.07, 0.67, 0.674], 0.006),
        tube("lead_top", [-0.07, 0.67, 0.67], [0.02, 0.67, 0.67], 0.002),
        tube("lead_post", [0.02, 0.67, 0.67], [0.02, 0.67, 0.018], 0.002),
        tube("lead_table", [0.02, 0.67, 0.018], [0.02, 0, 0.018], 0.002),
    ]
    author(
        folder / "asset.usd",
        EntitySpec("thermometer", "static", "template/compound", (0, 0, 0), dict(parts=items)),
        "compound",
    )
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    finish(
        stage,
        [
            p
            for p in items
            if p.get("collision", True) and not p["name"].startswith(("probe", "lead"))
        ],
        folder,
        texture,
        color,
        "temperature_display",
        "distill_" + design,
    )
    surface = folder.parents[2] / "surfaces"
    surface.mkdir(exist_ok=True)
    label = "DISTILL_HEAD_COLOUR_V3"
    im = Image.new("RGB", (944, 776), (15, 22, 25))
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 52)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 38)
    for xy, s, f in [
        ((40, 20), "HEAD TEMPERATURE / C", font),
        ((40, 680), "90: START SWAP   104: REMOVE", small),
    ]:
        draw.text(xy, s, font=f, fill=(235, 240, 240))
    for value in (70, 90, 104, 120):
        y = -0.102 + (value - 65) / 60 * 0.204
        x = int((y + 0.118) / 0.236 * 944)
        draw.text((x, 605), str(value), font=small, anchor="mt", fill=(235, 240, 240))
    if not (surface / (label + ".png")).exists():
        im.save(surface / (label + ".png"))
    stage.RemovePrim("/Model/screen/geometry")
    text_label(stage, folder, "screen", label)
    UsdGeom.Mesh(stage.GetPrimAtPath("/Model/screen/geometry")).GetPointsAttr().Set(
        [(0, -0.118, -0.097), (0, 0.118, -0.097), (0, 0.118, 0.097), (0, -0.118, 0.097)]
    )
    for p in items:
        if p["name"].startswith(("digit", "decimal", "temperature_")):
            optical(stage, "/Model/" + p["name"], folder, "science_process", p["color"], 1)
    stage.GetRootLayer().Save()
    params.update(
        parts=items,
        usd_path="asset.usd",
        half_size=[0.1, 0.7, 0.7],
        display_kind="distillation_head_temperature",
        probe_local_m=[-0.07, 0.67, 0.619],
        temperature_colour_scale=True,
        temperature_marker_face_m=face_x,
    )
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    meta = json.loads((source / "metadata.json").read_text())
    meta["visual"]["attributes"]["design"] = design
    meta["visual"]["instrument_profile"] = "distillation_head"
    meta["passive"]["functions"] = [
        "fixed instrument support",
        "head temperature readout with 1 s response and 0.1 C resolution",
        "vapour probe and routed cable",
        "printed collection protocol",
        "continuous measured-temperature colour scale with moving marker",
    ]
    meta["limitations"] = [
        "Idealized four-equilibrium-stage model; no reflux, column hold-up or energy-balance calibration.",
        "Printed swap temperatures describe this benchmark charge and robot exchange latency, not a universal laboratory procedure.",
        "Scale colour encodes measured temperature, not liquid colour, fraction identity or product purity.",
    ]
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = json.loads((source / "asset.json").read_text())
    manifest.update(
        asset_id="distillation_thermometer_" + f"{design}_{texture}_{color}",
        variant=f"distill_{design}_{texture}_{color}",
        version=version,
        author_script="scripts/build_assets/distillation_thermometer.py",
    )
    manifest.pop("dependencies", None)
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    bundles = [
        build(d, t, c)
        for d in (BOXES if a.all else BOXES[:1])
        for t in (TEXTURES if a.all else TEXTURES[:1])
        for c in (COLORS if a.all else ("white",))
    ]
    with open(Path(gettempdir()) / "rbench-science-catalog.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        register(bundles)
    print("Built", len(bundles), "distillation thermometers")


if __name__ == "__main__":
    main()
