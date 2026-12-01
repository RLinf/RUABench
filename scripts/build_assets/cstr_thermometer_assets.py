"""Task38-only physical thermometer candidates; existing collisions are preserved."""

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


def artwork(path):
    if path.exists():
        return
    im = Image.new("RGB", (1072, 952), (17, 23, 27))
    draw = ImageDraw.Draw(im)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

    def line(y, z, text, size=42, fill=(235, 240, 240)):
        draw.text(
            (int((y + 0.134) * 4000), int((0.281 - z) * 4000)),
            text,
            font=ImageFont.truetype(font_path, size),
            fill=fill,
        )

    line(-0.125, 0.278, "REACTOR TEMPERATURE", 48)
    line(0.082, 0.251, "K", 55)
    line(-0.122, 0.228, "2.5s AGO", 30, (175, 185, 190))
    line(0.035, 0.228, "TARGET K", 34)
    for value in range(320, 346):
        z = 0.101 + 0.120 * (value - 320) / 25
        x = int((-0.032 + 0.134) * 4000)
        y = int((0.281 - z) * 4000)
        draw.line((x, y, x + (45 if value % 5 == 0 else 22), y), fill=(210, 215, 215), width=3)
        if value % 5 == 0:
            line(-0.016, z + 0.004, str(value), 30)
    line(0.042, 0.146, "PROCESS", 29)
    line(0.043, 0.116, "END 48s", 28)
    line(-0.125, 0.092, "COOLANT REQUEST", 35)
    for y, text, c in [
        (-0.124, "299", (95, 180, 255)),
        (-0.044, "302", (240, 245, 245)),
        (0.036, "305", (255, 215, 70)),
    ]:
        line(y, 0.078, text, 48, c)
    line(-0.124, 0.063, "STRONG", 25, (95, 180, 255))
    line(-0.044, 0.063, "MEDIUM", 25)
    line(0.036, 0.063, "WEAK", 25, (255, 215, 70))
    line(-0.124, 0.050, "START 300 K", 24)
    line(0.010, 0.050, "SET = REQUEST", 24)
    path.parent.mkdir(exist_ok=True)
    im.save(path)


def build(design, texture, color):
    family = "temperature_display"
    original = f"{design}_{texture}_{color}"
    source = (
        ROOT
        / f"assets/models/furniture/{family}/variants/{original}/v{3 if design == 'ribbed' else 2}"
    )
    folder = source.parents[1] / f"thermometer_{original}" / "v2"
    if folder.exists():
        raise RuntimeError(f"Refusing to overwrite candidate {folder}")
    folder.mkdir(parents=True)
    params = deepcopy(yaml.safe_load((source / "parameters.yaml").read_text())["parameters"])
    items = [p for p in params["parts"] if p.get("collision", True)]

    def add(name, size, pos, c=(0.04, 0.05, 0.06)):
        items.append(part(name, size, pos, c, collision=False))

    add("thermometer_face", [0.001, 0.134, 0.119], [0.030, 0, 0.162])
    for i in range(4):
        for seg, (y, z, w, h) in SEGMENTS.items():
            add(
                f"temperature{i}_{seg}",
                [0.0006, w * 0.85, h * 0.85],
                [0.033, -0.064 + i * 0.030 + y * 0.85, 0.246 + z * 0.85],
            )
    # The current public reactor setpoint is separate from measured temperature.
    for i in range(3):
        for seg, (y, z, width, height) in SEGMENTS.items():
            add(
                f"target_value{i}_{seg}",
                [0.0006, width * 0.57, height * 0.57],
                [0.033, 0.050 + i * 0.022 + y * 0.57, 0.200 + z * 0.57],
            )
    add("temperature_decimal", [0.0006, 0.0015, 0.0015], [0.033, 0.011, 0.229], (0.95, 0.23, 0.13))
    # One vertical thermometer, a separate target marker and a historical reading.
    add("thermometer_column", [0.0007, 0.006, 0.060], [0.033, -0.045, 0.161], (0.95, 0.23, 0.13))
    add("history_marker", [0.0007, 0.014, 0.0012], [0.033, -0.076, 0.15], (0.65, 0.70, 0.73))
    add("target_marker", [0.0007, 0.012, 0.002], [0.033, 0.021, 0.15], (0.95, 0.95, 0.95))
    for i, y in enumerate([-0.100, -0.020, 0.060]):
        add(f"selection{i}", [0.0007, 0.029, 0.0014], [0.033, y, 0.064])
    add("selection3", [0.0007, 0.035, 0.001], [0.033, -0.086, 0.043])
    for i in range(3):
        for seg, (y, z, w, h) in SEGMENTS.items():
            add(
                f"clock{i}_{seg}",
                [0.0006, w * 0.38, h * 0.38],
                [0.033, 0.053 + i * 0.014 + y * 0.38, 0.131 + z * 0.38],
            )
    add("clock_decimal", [0.0006, 0.0008, 0.0008], [0.033, 0.076, 0.123], (0.75, 0.8, 0.8))
    add("overrange", [0.0007, 0.022, 0.005], [0.034, 0.074, 0.158], (0.95, 0.22, 0.13))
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
    surface = folder.parents[2] / "surfaces"
    artwork(surface / "CSTR_THERMOMETER_V2.png")
    stage.RemovePrim("/Model/thermometer_face/geometry")
    text_label(stage, folder, "thermometer_face", "CSTR_THERMOMETER_V2")
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/thermometer_face/geometry"))
    mesh.GetPointsAttr().Set(
        [(0, -0.134, -0.119), (0, 0.134, -0.119), (0, 0.134, 0.119), (0, -0.134, 0.119)]
    )
    for p in items:
        if not p.get("collision", True) and p["name"] != "thermometer_face":
            optical(stage, "/Model/" + p["name"], folder, "science_process", p["color"], 1)
    # The explicit overrange label is a measurement-range warning, never a grade.
    text_label(stage, folder, "overrange", "RANGE")
    stage.GetRootLayer().Save()
    params.update(
        parts=items,
        control_readout=False,
        public_cstr_thermometer=True,
        public_target_number=True,
        usd_path="asset.usd",
    )
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    meta = json.loads((source / "metadata.json").read_text())
    meta["passive"]["functions"] = [
        "delayed temperature indication at0.5K resolution",
        "independent current target and2.5robot-second measurement history",
        "requested coolant setting acknowledgement",
        "public process clock",
        "unchanged fixed support and collision geometry",
    ]
    meta["limitations"] += [
        "No concentration, prediction truth, quality or recommended-action indicator. Defaultseed0 feedback candidate only."
    ]
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = json.loads((source / "asset.json").read_text())
    manifest.update(
        asset_id=f"temperature_display_thermometer_{original}",
        variant=f"thermometer_{original}",
        version=2,
        author_script="scripts/build_assets/cstr_thermometer_assets.py",
    )
    manifest.pop("dependencies", None)
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    folders = []
    for d in BOXES if args.all else BOXES[:1]:
        for t in TEXTURES if args.all else TEXTURES[:1]:
            for c in COLORS if args.all else ("white",):
                folder = (
                    ROOT
                    / f"assets/models/furniture/temperature_display/variants/thermometer_{d}_{t}_{c}/v2"
                )
                if args.skip_existing and folder.exists():
                    manifest = json.loads((folder / "asset.json").read_text())
                    assert manifest["variant"] == f"thermometer_{d}_{t}_{c}"
                    folders.append(folder)
                else:
                    folders.append(build(d, t, c))
    with open(Path(gettempdir()) / "rbench-science-catalog.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        register(folders)
    print(f"Built {len(folders)} immutable task38 thermometer candidates")


if __name__ == "__main__":
    main()
