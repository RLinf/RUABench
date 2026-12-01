"""Build order pages from actual native renders of the three reused sample assets."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont
from pxr import Sdf, Usd, UsdGeom


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previews", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source = (
        root
        / "assets/selected_user_work/assembly/assets/models/electronics/order_laptop/variants/artvip_s4/v1"
    )
    dest = source.parent.parent / "artvip_samples/v1"
    dest.mkdir(parents=True, exist_ok=True)
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    for revised in [False, True]:
        image = Image.new("RGB", (1024, 640), "#101e32")
        d = ImageDraw.Draw(image)

        def text(x, y, t, size, color="white"):
            d.text((x, y), t, font=ImageFont.truetype(font, size), fill=color)

        text(30, 18, "ORDER 52: PRODUCT SAMPLES", 34)
        text(
            30,
            72,
            "REVISED: KEEP A / RETURN B / ADD C" if revised else "INITIAL: LOAD A + B",
            30,
            "#ffcb56" if revised else "#77e5c5",
        )
        items = [
            ("carton_a", "A  CARTON"),
            ("bottle_c", "C  CAPPED BOTTLE") if revised else ("spray_b", "B  SPRAY CAN"),
        ]
        for x, (name, title) in zip([30, 540], items):
            src = (
                Image.open(args.previews / (name + ".png")).convert("RGB").crop((130, 55, 510, 430))
            )
            src.thumbnail((450, 280))
            image.paste(src, (x + (450 - src.width) // 2, 155))
            text(x, 450, title, 29)
            text(
                x,
                500,
                "KEEP IN TRAY 1" if name == "carton_a" else "LOAD INTO TRAY 2",
                23,
                "#bde5f6",
            )
        text(490, 265, "+", 36)
        text(
            30,
            565,
            "Return spray can B to its original box."
            if revised
            else "Match the real product shapes to these pictures.",
            25,
            "#ffcb56",
        )
        image.save(dest / ("revised.png" if revised else "initial.png"))
    stage = Usd.Stage.CreateNew(str(dest / "asset.usda"))
    prim = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(prim)
    prim.GetReferences().AddReference(os.path.relpath(source / "asset.usd", dest))
    for key in ["initial", "revised"]:
        stage.GetPrimAtPath(f"/Model/{key}_page/Material/Texture").GetAttribute("inputs:file").Set(
            Sdf.AssetPath(key + ".png")
        )
    stage.GetRootLayer().Save()
    p = yaml.safe_load((source / "parameters.yaml").read_text())
    p["parameters"]["usd_path"] = "asset.usda"
    (dest / "parameters.yaml").write_text(yaml.safe_dump(p, sort_keys=False))
    provenance = {
        "source": "../../artvip_s4/v1",
        "author_script": "scripts/build_assets/order_screen.py",
        "changes": "Native product thumbnails and English names only; original two visibility groups/order clock unchanged",
        "preview_sha256": {
            name: hashlib.sha256((args.previews / (name + ".png")).read_bytes()).hexdigest()
            for name in ["carton_a", "spray_b", "bottle_c"]
        },
    }
    (dest / "metadata.json").write_text(
        json.dumps(
            {
                "visual": {"initial": "initial.png", "revised": "revised.png"},
                "provenance": provenance,
            },
            indent=2,
        )
        + "\n"
    )
    (dest / "asset.json").write_text(
        json.dumps(
            {
                "asset_id": "order_laptop_samples",
                "runtime_dependencies": ["OmniPBR.mdl"],
                "version": 1,
                "usd": "asset.usda",
                "parameters": "parameters.yaml",
                "metadata": "metadata.json",
                "provenance": provenance,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
