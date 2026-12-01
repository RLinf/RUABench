"""Make a task-local dynamic instance of the existing alcohol lamp."""

import argparse
import copy
import json
from pathlib import Path

import yaml
from pxr import Usd, UsdGeom, UsdPhysics

from scripts.build_assets.package import refresh_dependencies, write_json


def build(root):
    root = Path(root)
    source = root / "models/containers/iron_oxygen_lamp/variants/baseline_plain_ivory/v2"
    target = source.parent.parent / "baseline_plain_ivory_transport/v1"
    if target.exists():
        raise FileExistsError(target)
    target.mkdir(parents=True)
    stage = Usd.Stage.CreateNew(str(target / "asset.usd"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    model = stage.DefinePrim("/Model", "Xform")
    stage.SetDefaultPrim(model)
    model.GetReferences().AddReference("../../baseline_plain_ivory/v2/asset.usd", "/Model")
    UsdPhysics.RigidBodyAPI.Apply(model).CreateKinematicEnabledAttr(False)
    stage.GetRootLayer().Save()
    recipe = yaml.safe_load((source / "parameters.yaml").read_text())
    recipe["parameters"].update(
        kinematic=False,
        grasp_local_offset_m=[0, 0, 0.120],
        grasp_offset_m=0.120,
        place_offset_m=0.120,
    )
    (target / "parameters.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    provenance = {
        "source_bundle": source.relative_to(root).as_posix(),
        "builder": "scripts.build_assets.build_composed_lamp",
        "adaptation": "Dynamic instance of the original 0.35 kg lamp; visual meshes, materials, reservoir/neck/pad colliders and flame reference unchanged. Grasp the 30 mm neck rather than the 82 mm reservoir. No heat or chemical model change.",
    }
    meta = copy.deepcopy(json.loads((source / "metadata.json").read_text()))
    meta["physics"]["kinematic"] = False
    meta["active"] = {"functions": ["grasp", "place"], "validation": "not_checked"}
    meta.setdefault("passive", {})["grasp_reference"] = {
        "base_link": "/Model",
        "frame": [[0, 0, 0.120, 1, 0, 0, 0]],
    }
    meta["provenance"] = provenance
    meta["limitations"] = [
        (
            "Native contact is demonstrated in CONVEYOR-OXYGEN-01; standalone collision "
            "overlays and human visual/function acceptance remain not checked."
            if item
            == "CPU candidate only; native robot contact and actual camera appearance not yet validated."
            else item
        )
        for item in meta.get("limitations", [])
    ]
    write_json(target / "metadata.json", meta)
    manifest = copy.deepcopy(json.loads((source / "asset.json").read_text()))
    manifest.update(
        asset_id="iron_oxygen_lamp_baseline_plain_ivory_transport",
        version=1,
        variant="baseline_plain_ivory_transport",
        provenance=provenance,
        files=["asset.usd", "parameters.yaml", "metadata.json", "asset.json"],
        provenance_dependencies=[
            "../../baseline_plain_ivory/v2/asset.json",
            "../../baseline_plain_ivory/v2/metadata.json",
            "../../baseline_plain_ivory/v2/LICENSE",
        ],
        author_script="scripts/build_assets/build_composed_lamp.py",
        acceptance=dict.fromkeys(["collision_overlay", "functions", "robot_video"], "not_checked"),
    )
    manifest.pop("dependencies", None)
    write_json(target / "asset.json", manifest)
    refresh_dependencies(target / "asset.json")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    print(build(parser.parse_args().asset_root))
