"""Create v2 support-plate revisions for the wider foam-reactor designs.

Only the plate and its skids shift left 30 mm; vessel, probe, line and contact
frames remain fixed. Existing immutable bundles are left untouched.
"""

import copy
import json
import os
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom

from scripts.build_assets.package import refresh_dependencies

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT / "assets/models/furniture/foam_manual_reactor"
DESIGNS = {"round_plate", "chamfered_plate", "runner_base"}


def revise(old):
    new = old.with_name("v2")
    if new.exists():
        return new
    parameters = yaml.safe_load((old / "parameters.yaml").read_text())
    metadata = json.loads((old / "metadata.json").read_text())
    manifest = json.loads((old / "asset.json").read_text())
    source = json.loads((old / "source.json").read_text())
    design = metadata["visual"]["attributes"]["design"]
    moved = ["series_base"]
    if design == "runner_base":
        moved += ["series_runner0", "series_runner1"]
    new.mkdir()
    stage = Usd.Stage.CreateNew(str(new / "asset.usd"))
    model = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(model)
    model.GetReferences().AddReference("../v1/asset.usd", "/Model")
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    for name in moved:
        part = next(p for p in parameters["parameters"]["parts"] if p["name"] == name)
        part["position"][0] -= 0.03
        stage.GetPrimAtPath("/Model/" + name).GetAttribute("xformOp:translate").Set(
            Gf.Vec3d(*part["position"])
        )
    stage.GetRootLayer().Save()
    metadata["geometry"]["clearance_revision"] = dict(
        parent_version=1, translation_m=[-0.03, 0, 0], moved_parts=moved
    )
    source["clearance_parent"] = dict(bundle=os.path.relpath(old, ROOT / "assets"), version=1)
    source["clearance_translation_m"] = [-0.03, 0, 0]
    manifest = copy.deepcopy(manifest)
    manifest.update(version=2, author_script="scripts/build_assets/foam_reactor_clearance.py")
    for name, value in [
        ("metadata.json", metadata),
        ("source.json", source),
        ("asset.json", manifest),
    ]:
        (new / name).write_text(json.dumps(value, indent=2) + "\n")
    (new / "parameters.yaml").write_text(yaml.safe_dump(parameters, sort_keys=False))
    refresh_dependencies(new / "asset.json")
    return new


def main():
    for old in sorted((FAMILY / "variants").glob("*/v1")):
        metadata = json.loads((old / "metadata.json").read_text())
        if metadata["visual"]["attributes"]["design"] in DESIGNS:
            print(revise(old))


if __name__ == "__main__":
    main()
