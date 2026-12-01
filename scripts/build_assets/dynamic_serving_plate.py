"""A dynamic serving-plate variant; retain shared source shape and collision."""

import json
from pathlib import Path

import yaml
from pxr import Usd, UsdGeom, UsdPhysics


def main():
    root = Path(__file__).resolve().parents[2]
    variants = root / "assets/models/containers/serving_plate/variants"
    source = variants / "round_smooth_contact/v2"
    target = variants / "round_dynamic_grasp/v1"
    target.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(target / "asset.usda"))
    model = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    model.GetReferences().AddReference("../../round_smooth_contact/v2/asset.usd")
    stage.SetDefaultPrim(model)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.RigidBodyAPI.Apply(model).CreateKinematicEnabledAttr(False)
    UsdPhysics.MassAPI.Apply(model).CreateMassAttr(0.22)
    stage.GetRootLayer().Save()
    params = yaml.safe_load((source / "parameters.yaml").read_text())
    params["parameters"].update(
        usd_path="asset.usda",
        mass_kg=0.22,
        grasp_local_offset_m=[0, -0.084, 0.004],
        carry_supported_objects=True,
    )
    (target / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    metadata = json.loads((source / "metadata.json").read_text())
    metadata["physics"]["kinematic"] = False
    metadata["physics"]["mass_kg"] = 0.22
    metadata["provenance"] = {
        "source": "../../round_smooth_contact/v2",
        "changes": "Dynamic body override only; original visual and convex collision unchanged.",
        "author_script": "scripts/build_assets/dynamic_serving_plate.py",
    }
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
