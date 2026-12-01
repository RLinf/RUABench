"""Build legible process instruments from the existing five enclosure designs.

Only delayed observable channels and explicitly requested settings are displayed.
The enlarged, fixed readout has real collisions and never reports task success.
"""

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
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import COLORS, ROOT, TEXTURES, finish, optical, part
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register
from scripts.build_assets.science_assets import BOXES, SEGMENTS, text_label


def build(family, design, texture, color):
    variant = f"{design}_{texture}_{color}"
    source = ROOT / f"assets/models/furniture/{family}/variants/{variant}/v1"
    version = 3 if family == "temperature_display" and design == "ribbed" else 2
    folder = source.with_name(f"v{version}")
    folder.mkdir(parents=True, exist_ok=True)
    params = deepcopy(yaml.safe_load((source / "parameters.yaml").read_text())["parameters"])
    photo = family == "culture_panel"
    # Keep the original lamp at the reactor; its monitor is on the clear right side.
    offset = (0.33, 0.20, 0) if photo else (0, 0, 0)
    items = (
        params["parts"]
        if photo
        else [
            p
            for p in params["parts"]
            if not p["name"].startswith(("digit", "decimal", "label", "screen"))
        ]
    )
    if not photo:
        for p in items:
            if p["name"] == "housing":
                p.update(half_size=[0.018, 0.142, 0.128], position=[0, 0, 0.162])
            elif p["name"].startswith(("rib", "flange", "trim")):
                p["position"][1] *= 1.85
                p["position"][2] = 0.162
                p["half_size"][2] *= 2.2
            elif p["name"] == "foot":
                p["half_size"][1] *= 1.6

    def add(name, size, pos, color=(0.025, 0.03, 0.035), collision=False):
        items.append(
            part(name, size, [a + b for a, b in zip(pos, offset)], color, collision=collision)
        )

    if photo:
        add("monitor_housing", [0.018, 0.142, 0.128], [0, 0, 0.162], COLORS[color], True)
        add("monitor_stem", [0.008, 0.012, 0.015], [0, 0, 0.027], COLORS[color], True)
        add("monitor_foot", [0.045, 0.104, 0.006], [0, 0, 0.006], COLORS[color], True)
    front = 0.024 if version == 3 else 0.019
    add("readout_face", [0.001, 0.134, 0.119], [front, 0, 0.162])
    rows = [0.232, 0.187, 0.142, 0.097]
    for row, z0 in enumerate(rows):
        for digit in range(4):
            for seg, (y, z, w, h) in SEGMENTS.items():
                add(
                    f"readout{row}_{digit}_{seg}",
                    [0.0006, w * 0.60, h * 0.60],
                    [front + 0.003, 0.044 + digit * 0.020 + y * 0.60, z0 + z * 0.60],
                )
        add(
            f"readout{row}_decimal",
            [0.0006, 0.0012, 0.0012],
            [front + 0.003, 0.094, z0 - 0.012],
            (0.12, 0.95, 0.48),
        )
    author(
        folder / "asset.usd",
        EntitySpec(family, "static", "template/compound", (0, 0, 0), dict(parts=items)),
        "compound",
    )
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    finish(
        stage,
        [p for p in items if p.get("collision", True)],
        folder,
        texture,
        color,
        family,
        design,
    )
    # Full-face printed artwork. Dynamic numerals are separate native scene parts.
    surface = folder.parents[2] / "surfaces"
    label = "PHOTO_CONTROL_R2" if photo else "CSTR_CONTROL_R2"
    im = Image.new("RGB", (1072, 952), (14, 20, 24))
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 64)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 52)

    def line(x, y, s, c=(235, 240, 240), f=font):
        draw.text((x, y), s, fill=c, font=f)

    line(
        28, 12, "FEED+HIGH > 30s LOW > 60s END" if photo else "330 > 335 K AT 24s; END 48s", f=small
    )
    labels = (
        ["PROCESS s", "NITRATE mg/L", "LIGHT SET", "FEED SET"]
        if photo
        else ["MEASURED K", "TARGET K", "COOL SET K", "PROCESS s"]
    )
    for z, s in zip(rows, labels):
        line(28, int((0.281 - z) * 4000) - 40, s)
    legends = (
        [
            ("BLUE: FEED ON/OFF", (100, 190, 255)),
            ("WHITE: LIGHT 280", (235, 240, 240)),
            ("YELLOW: LIGHT 140", (255, 220, 80)),
        ]
        if photo
        else [
            ("BLUE: COOLANT 299 K", (100, 190, 255)),
            ("WHITE: COOLANT 302 K", (235, 240, 240)),
            ("YELLOW: COOLANT 305 K", (255, 220, 80)),
        ]
    )
    for i, (s, c) in enumerate(legends):
        line(28, 793 + i * 48, s, c, small)
    surface.mkdir(exist_ok=True)
    artwork = surface / (label + ".png")
    if not artwork.exists():
        im.save(artwork)
    stage.RemovePrim("/Model/readout_face/geometry")
    text_label(stage, folder, "readout_face", label)
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/readout_face/geometry"))
    mesh.GetPointsAttr().Set(
        [(0, -0.134, -0.119), (0, 0.134, -0.119), (0, 0.134, 0.119), (0, -0.134, 0.119)]
    )
    for p in items:
        if p["name"].startswith("readout") and p["name"] != "readout_face":
            optical(stage, "/Model/" + p["name"], folder, "science_process", p["color"], 1)
    if photo:
        optical(stage, "/Model/light", folder, "science_process", (0.8, 0.8, 0.7), 1)
    stage.GetRootLayer().Save()
    params.update(
        parts=items,
        control_readout=True,
        usd_path="asset.usd",
        half_size=[0.38, 0.35, 0.30] if photo else [0.05, 0.15, 0.30],
    )
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    meta = json.loads((source / "metadata.json").read_text())
    if not photo:
        meta["passive"]["functions"] = ["delayed reactor temperature indication in kelvin"]
    meta["passive"]["functions"] += [
        "readable button legend",
        "requested control settings distinguished from delayed physical observations",
        "fixed instrument support and collision clearance",
    ]
    meta["limitations"] += [
        "No hidden product, purity, actual-state or success indicator is displayed."
    ]
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = json.loads((source / "asset.json").read_text())
    manifest.update(
        version=version, author_script="scripts/build_assets/science_control_readouts.py"
    )
    manifest.pop("dependencies", None)
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    a = parser.parse_args()
    bundles = [
        build(f, d, t, c)
        for f in ("temperature_display", "culture_panel")
        for d in (BOXES if a.all else BOXES[:1])
        for t in (TEXTURES if a.all else TEXTURES[:1])
        for c in (COLORS if a.all else ("white",))
    ]
    with open(Path(gettempdir()) / "rbench-science-catalog.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        register(bundles)
    print("Built", len(bundles), "readout candidates")


if __name__ == "__main__":
    main()
