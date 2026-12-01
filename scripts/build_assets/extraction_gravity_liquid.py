"""Build a reference overlay changing only the transfer cup liquid display mesh.

Run in an environment with the repository USD dependencies installed.
The original cup is never modified; destination must not exist.
"""

import argparse
import json
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom


def build(asset_root):
    asset_root = Path(asset_root)
    base = asset_root / "models/containers/transfer_beaker/variants/low_spout_clear_white/v5"
    dst = (
        asset_root
        / "models/containers/transfer_beaker/variants/low_spout_clear_white_gravity_liquid/v1"
    )
    dst.mkdir(parents=True, exist_ok=False)
    slots = 2048
    stage = Usd.Stage.CreateNew(str(dst / "asset.usda"))
    source_stage = Usd.Stage.Open(str(base / "asset.usd"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source_stage))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source_stage))
    model = stage.DefinePrim("/Model", "Xform")
    model.GetReferences().AddReference("../../low_spout_clear_white/v5/asset.usd", "/Model")
    stage.SetDefaultPrim(model)
    mesh = UsdGeom.Mesh(stage.OverridePrim("/Model/liquid/geometry"))
    mesh.GetPointsAttr().Set([Gf.Vec3f(0, 0, 0)] * (slots * 3))
    mesh.GetFaceVertexCountsAttr().Set([3] * slots)
    mesh.GetFaceVertexIndicesAttr().Set(list(range(slots * 3)))
    mesh.GetNormalsAttr().Block()
    UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st").Set([Gf.Vec2f(0)] * (slots * 3))
    mesh.GetSubdivisionSchemeAttr().Set("none")
    mesh.GetExtentAttr().Set([Gf.Vec3f(0), Gf.Vec3f(0)])
    stage.GetRootLayer().Save()
    params = yaml.safe_load((base / "parameters.yaml").read_text())
    params["parameters"]["usd_path"] = "asset.usda"
    params["parameters"]["liquid_vessel"]["visual_model"] = "gravity_clipped_cylinder"
    params["parameters"]["liquid_vessel"]["liquid_mesh_triangle_slots"] = slots
    # Source v5 glass inner bevel, with 0.15 mm radial/bottom clearance.
    profile = [
        [-0.031271, 0.0217147],
        [-0.031026, 0.0239748],
        [-0.029946, 0.02581999],
        [-0.028345, 0.0270637],
        [-0.026384, 0.0275197],
        [0.0325, 0.0275197],
    ]
    params["parameters"]["liquid_vessel"]["visual_profile_m"] = profile
    (dst / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    meta = json.loads((base / "metadata.json").read_text())
    meta["liquid_visual_revision"] = {
        "source": "../../low_spout_clear_white/v5/asset.usd",
        "method": "volume-preserving gravity-plane cavity clipping",
        "physics_changes": False,
        "transient": "Closed cavity envelope represents finite-rate outflow, not inverted-cup equilibrium.",
    }
    meta["liquid_visual_revision"].update(
        visual_profile_m=profile,
        clearance_m=0.00015,
        profile_source="Measured inner bevel rings in original /Model/glass/geometry, translated by original glass xform; conservatively ignore upper spout flare.",
    )
    (dst / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = json.loads((base / "asset.json").read_text())
    manifest.update(
        asset_id="transfer_beaker_low_spout_clear_white_gravity_liquid",
        version=1,
        usd="asset.usda",
        variant="low_spout_clear_white_gravity_liquid",
        files=["asset.usda", "parameters.yaml", "metadata.json"],
        dependencies=[
            "../../low_spout_clear_white/v5/asset.usd",
            "../../low_spout_clear_white/v5/parameters.yaml",
            "../../low_spout_clear_white/v5/metadata.json",
        ],
        author_script="scripts/build_assets/extraction_gravity_liquid.py",
    )
    (dst / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dst


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.asset_root))
