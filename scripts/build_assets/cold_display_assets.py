"""Build the cabinet-mounted food thermometer."""

import argparse
import json
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont
from pxr import Usd, UsdGeom

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.asset_paths import authoring_library
from scripts.build_assets.geometry import author
from scripts.build_assets.science_assets import SEGMENTS, text_label


def build(root):
    folder = root / "assets/models/furniture/temperature_display/variants/cold_storage/v2"
    folder.mkdir(parents=True)
    parts = []

    def part(name, half, position, color, collision=False, **kwargs):
        parts.append(
            dict(
                name=name,
                half_size=half,
                position=position,
                color=color,
                collision=collision,
                **kwargs,
            )
        )

    part("housing", [0.016, 0.065, 0.06], [0, -0.03, 0.065], [0.18, 0.21, 0.23], True)
    part("foot", [0.03, 0.067, 0.003], [0, -0.03, 0.003], [0.12, 0.14, 0.16], True)
    part("screen", [0.001, 0.06, 0.053], [0.017, -0.03, 0.065], [0.015, 0.025, 0.03])
    for i in range(3):
        for seg, (y, z, w, h) in SEGMENTS.items():
            part(
                f"digit{i}_{seg}",
                [0.0006, w, h],
                [0.019, -0.065 + i * 0.03 + y, 0.064 + z],
                [0.03, 0.04, 0.04],
            )
    part("decimal", [0.0007, 0.0018, 0.0018], [0.019, -0.019, 0.045], [0.15, 0.95, 0.65])
    part("label", [0.0005, 0.04, 0.008], [0.019, -0.03, 0.108], [1, 1, 1])
    parameters = dict(usd_path="asset.usd", half_size=[0.03, 0.067, 0.125], parts=parts)
    author(
        folder / "asset.usd",
        EntitySpec("thermal_display", "static", "template/compound", (0, 0, 0), parameters),
        "compound",
    )
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    for name, label, half in [
        ("label", "FOOD MAX (C)", (0.058, 0.008)),
    ]:
        stage.RemovePrim("/Model/" + name + "/geometry")
        surface = folder.parents[2] / "surfaces"
        surface.mkdir(exist_ok=True)
        image = Image.new("RGB", (512, 128), (22, 27, 30))
        ImageDraw.Draw(image).text(
            (256, 64),
            label,
            font=ImageFont.load_default(size=48),
            fill=(235, 240, 240),
            anchor="mm",
        )
        image.save(surface / (label.replace(" ", "_") + ".png"))
        text_label(stage, folder, name, label)
        y, z = half
        UsdGeom.Mesh(stage.GetPrimAtPath("/Model/" + name + "/geometry")).GetPointsAttr().Set(
            [(0, -y, -z), (0, y, -z), (0, y, z), (0, -y, z)]
        )
    stage.GetRootLayer().Save()
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=parameters), sort_keys=False)
    )
    metadata = dict(
        physics={},
        visual={},
        geometry={},
        active={},
        passive={},
        units="m_kg_s",
        functions=[
            "display maximum current retained-food temperature to 0.1 C",
        ],
        limitations=[
            "This is food temperature, not measured cabinet air temperature.",
        ],
        reference_frame="local +X display front, +Z up",
        material="UsdPreviewSurface",
        acceptance=dict(render="not_checked", native="not_checked"),
    )
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = dict(
        asset_id="temperature_display_cold_storage",
        version=2,
        category="furniture",
        family="temperature_display",
        variant="cold_storage",
        units="m_kg_s",
        usd="asset.usd",
        parameters="parameters.yaml",
        files=["asset.json", "asset.usd", "parameters.yaml", "metadata.json"],
        provenance=dict(
            source="RBench thermometer geometry and seven-segment display helpers",
            adaptation="Cabinet-mounted retained-food temperature display",
        ),
        acceptance=dict(
            collision_overlay="not_checked", functions="software_pending", robot_video="not_checked"
        ),
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    from scripts.build_assets.package import refresh_dependencies

    refresh_dependencies(folder / "asset.json")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        required=True,
        help="Staging tree containing assets/; never the production checkout",
    )
    args = parser.parse_args()
    try:
        root = authoring_library(args.library, Path(__file__).resolve().parents[2])
    except ValueError as error:
        parser.error(str(error))
    print(build(root))
