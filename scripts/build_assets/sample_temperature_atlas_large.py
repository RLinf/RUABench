"""Fill the existing instrument screen with readable digits, retaining all colliders."""

import json
import shutil
from copy import deepcopy
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "assets/models/furniture/temperature_display/variants/sample_sim_atlas/v1"
DEST = ROOT / "assets/models/furniture/temperature_display/variants/sample_sim_atlas_large/v1"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name in ("digits_atlas.png", "label.png"):
        shutil.copyfile(SOURCE / name, DEST / name)
    source_stage = Usd.Stage.Open(str(SOURCE / "asset.usd"))
    source_stage.GetRootLayer().Export(str(DEST / "asset.usd"))
    stage = Usd.Stage.Open(str(DEST / "asset.usd"))
    definition = deepcopy(yaml.safe_load((SOURCE / "parameters.yaml").read_text()))
    for part in definition["parameters"]["parts"]:
        name = part["name"]
        if name.startswith("readout_digit"):
            position = part["position"]
            position[1] = (position[1] + 0.002) * 1.7 - 0.002
            scale = (1, 1.7, 2)
        elif name == "decimal":
            # In front of the opaque digit quads, centered in the inter-digit gap.
            part["position"] = [0.028, 0.0524, 0.103]
            scale = (1, 1.5, 1.5)
        else:
            continue
        assert part["collision"] is False
        prim = stage.GetPrimAtPath("/Model/" + name)
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*part["position"]))
        UsdGeom.Xformable(prim).AddScaleOp().Set(Gf.Vec3f(*scale))
        part["half_size"] = [extent * factor for extent, factor in zip(part["half_size"], scale)]
    stage.GetRootLayer().Save()
    (DEST / "parameters.yaml").write_text(yaml.safe_dump(definition, sort_keys=False))
    metadata = json.loads((SOURCE / "metadata.json").read_text())
    metadata["visual"]["readability"] = {
        "digit_width_scale": 1.7,
        "digit_height_scale": 2,
        "decimal_scale": 1.5,
        "purpose": "Readable dynamic temperatures at the task agentview; instrument dimensions unchanged.",
    }
    (DEST / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = json.loads((SOURCE / "asset.json").read_text())
    manifest["variant"] = "sample_sim_atlas_large"
    manifest["provenance"] = {
        "source": str(SOURCE.relative_to(ROOT)),
        "author_script": "scripts/build_assets/sample_temperature_atlas_large.py",
        "changes": "Enlarge only noncolliding digits and decimal within the original screen; retain housing and colliders.",
    }
    (DEST / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
