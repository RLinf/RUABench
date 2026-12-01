"""Version the existing source cups with a uniform suspension and visible bed."""

import argparse
import json
import shutil

import yaml
from pxr import Gf, Usd, UsdGeom

from scripts.build_assets.mixing_assets import COLORS, DESIGNS, ROOT, optical
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register


def build(design, color):
    source = (
        ROOT / f"assets/models/containers/sedimentation_beaker/variants/{design}_clear_{color}/v1"
    )
    folder = source.parent / "v2"
    if folder.exists():
        raise FileExistsError(f"Refusing to overwrite an existing version: {folder}")
    shutil.copytree(source, folder)
    params = yaml.safe_load((folder / "parameters.yaml").read_text())
    p = params["parameters"]
    p["liquid_vessel"]["visual_model"] = "settling_uniform"
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    liquid = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/liquid/geometry"))
    bed = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/sediment/geometry"))
    # Match the visible bed footprint to the full liquid footprint. The original
    # model entrains bed particles across the accessible bottom, not a tiny disk.
    bed.GetPointsAttr().Set(
        [Gf.Vec3f(v[0], v[1], v[2] * 0.5) for v in liquid.GetPointsAttr().Get()]
    )
    liquid_part = next(x for x in p["parts"] if x["name"] == "liquid")
    bed_part = next(x for x in p["parts"] if x["name"] == "sediment")
    bed_part["half_size"][:2] = liquid_part["half_size"][:2]
    optical(stage, "/Model/liquid", folder, "settling_suspension", (1, 0, 0), 0.79)
    stage.GetRootLayer().Save()
    meta = json.loads((folder / "metadata.json").read_text())
    meta["geometry"]["liquid_vessel"] = p["liquid_vessel"]
    meta["passive"]["functions"] = [
        "uniform suspension concentration and sediment display" if "settling front" in s else s
        for s in meta["passive"]["functions"]
    ]
    meta["limitations"] = [s for s in meta["limitations"] if not s.startswith("Spatial clearing")]
    meta["limitations"] += [
        "Above-bed suspension is spatially uniform, matching the reduced sampling model; no clearing front or calibrated turbidity measurement.",
        "Bed height is the original particle-amount proxy, not a physical packing-volume calculation. The outer fill level follows liquid volume divided by vessel area.",
    ]
    (folder / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = json.loads((folder / "asset.json").read_text())
    manifest.update(version=2, author_script="scripts/build_assets/settling_uniform_assets.py")
    manifest["dependencies"] = [
        s for s in manifest["dependencies"] if "settling_solution.mdl" not in s
    ]
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    bundles = [
        build(d, c)
        for d in (DESIGNS if args.all else DESIGNS[:1])
        for c in (COLORS if args.all else ("white",))
    ]
    if args.register:
        register(bundles)
    print(f"Built {len(bundles)} uniform-suspension source cups")


if __name__ == "__main__":
    main()
