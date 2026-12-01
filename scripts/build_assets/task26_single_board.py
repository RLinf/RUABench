"""Build one shared wooden rolling board on two solid support wedges."""

import json
from math import radians, tan
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom, Vt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets/models/furniture/drafting_board/variants/task26_single_supported/v3"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "asset.usda"
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    board = UsdGeom.Xform.Define(stage, "/Model/SupportedBoard")
    board.GetPrim().GetReferences().AddReference("../../raphael_sidefall/v1/asset.usd")
    board.AddScaleOp().Set((0.8, 0.8 / 0.4200000911951065, 0.8))
    # Preserve the imported wooden deck and its two real collision wedges.
    # Taller wedges make the support visible; their bottoms stay on the table.
    slope = 3.0
    shear = tan(radians(1.5)) - tan(radians(slope))
    for prim in Usd.PrimRange(board.GetPrim()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = [
            Gf.Vec3f(
                p[0],
                p[1],
                p[2] + shear * p[0] + 0.05
                if prim.GetName() == "OriginalWorktop" or p[2] > 0.001
                else p[2],
            )
            for p in mesh.GetPointsAttr().Get()
        ]
        mesh.GetPointsAttr().Set(Vt.Vec3fArray(points))
        mesh.GetExtentAttr().Set(
            Vt.Vec3fArray(
                [Gf.Vec3f(*(f(p[i] for p in points) for i in range(3))) for f in (min, max)]
            )
        )
        mesh.GetNormalsAttr().Block()
    stage.GetRootLayer().Save()
    (OUT / "parameters.yaml").write_text(
        yaml.safe_dump(
            dict(
                asset_id="template/cube",
                parameters=dict(
                    usd_path="asset.usda",
                    half_size=[0.362, 0.424, 0.13],
                    contact_target=True,
                    support_height_m=0.07345070974157739,
                ),
            ),
            sort_keys=False,
        )
    )
    (OUT / "metadata.json").write_text(
        json.dumps(
            dict(
                source="../../raphael_sidefall/v1/asset.usd",
                license="Inherits source record: Raphael Escamilla, CC BY 4.0",
                author_script="python -m scripts.build_assets.task26_single_board",
                slope_deg=slope,
                width_m=0.8,
                support="Two solid wooden wedges; table-contacting bottoms at z=0",
                notes="Three-degree gravity-driven incline. The task declares angular damping on the cans to tune their rolling timescale; this is not a measured material property. No scripted can velocities.",
                validation="Pending native expert validation",
            ),
            indent=2,
        )
        + "\n"
    )

    (OUT / "asset.json").write_text(
        json.dumps(
            dict(
                schema="rbench.asset.v2",
                asset_id="task26_single_supported_wood_board",
                version=3,
                usd="asset.usda",
                metadata="metadata.json",
                status="candidate_pending_human_review",
                files=["asset.usda", "parameters.yaml", "metadata.json"],
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
