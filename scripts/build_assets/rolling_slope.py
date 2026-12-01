"""Retain the approved wood meshes while calibrating the physical rolling slope.

The board thickness is preserved; support wedge bottoms remain on the table.
The same vertices drive rendering and collision. No scripted can velocities.
"""

import argparse
import json
from math import radians, tan
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Usd, UsdGeom, Vt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets/models/furniture/drafting_board/variants/task26_parallel_opposed/v2"
SLOPE_DEG = 0.15


def center_support_height(stage):
    """Measure each source worktop's upper face at its scaled local XY centre."""
    cache = UsdGeom.XformCache()
    heights = []
    for prim in stage.Traverse():
        if prim.GetName() != "OriginalWorktop" or not prim.IsA(UsdGeom.Mesh):
            continue
        transform = cache.GetLocalToWorldTransform(prim)
        vertices = np.array(
            [
                tuple(transform.Transform(Gf.Vec3d(*point)))
                for point in UsdGeom.Mesh(prim).GetPointsAttr().Get()
            ]
        )
        center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
        mesh = UsdGeom.Mesh(prim)
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        cursor, intersections = 0, []
        for count in mesh.GetFaceVertexCountsAttr().Get():
            for j in range(1, count - 1):
                a, b, c = vertices[[indices[cursor], indices[cursor + j], indices[cursor + j + 1]]]
                projected = np.column_stack([(b - a)[:2], (c - a)[:2]])
                if abs(np.linalg.det(projected)) < 1e-12:
                    continue
                u, v = np.linalg.solve(projected, center[:2] - a[:2])
                if u >= -1e-7 and v >= -1e-7 and u + v <= 1 + 1e-7:
                    intersections.append(a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]))
            cursor += count
        if not intersections:
            raise ValueError("No worktop triangle below the scaled XY centre")
        # The retained raised edge is not the working face. A convex hull would
        # incorrectly bridge that edge across the lower usable worktop.
        heights.append(max(intersections))
    if len(heights) != 2 or max(heights) - min(heights) > 1e-6:
        raise ValueError("Opposed worktops require two matching measured centre heights")
    return float(sum(heights) / len(heights))


def main():
    global OUT, SLOPE_DEG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slope-deg", type=float, default=SLOPE_DEG)
    parser.add_argument("--left-slope-deg", type=float)
    parser.add_argument("--version", type=int, default=2)
    args = parser.parse_args()
    if not 0 < args.slope_deg <= 1.5 or args.version < 2:
        parser.error("Use a positive slope <= 1.5 degrees and candidate version >= 2")
    left_slope = args.slope_deg if args.left_slope_deg is None else args.left_slope_deg
    if not 0 < left_slope <= 1.5:
        parser.error("Left slope must be positive and <= 1.5 degrees")
    SLOPE_DEG = args.slope_deg
    OUT = OUT.parent / f"v{args.version}"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "asset.usda"
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    for name, y, yaw in [("RollRight", -0.125, 0), ("RollLeft", 0.125, 180)]:
        slope = left_slope if name == "RollLeft" else SLOPE_DEG
        shear = tan(radians(1.5)) - tan(radians(slope))
        node = UsdGeom.Xform.Define(stage, "/Model/" + name)
        node.GetPrim().GetReferences().AddReference("../../raphael_sidefall/v1/asset.usd")
        node.AddTranslateOp().Set((0, y, 0))
        node.AddRotateZOp().Set(yaw)
        node.AddScaleOp().Set((0.8, 0.4, 0.8))
        for prim in Usd.PrimRange(node.GetPrim()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            points = [
                Gf.Vec3f(
                    v[0],
                    v[1],
                    v[2] + shear * v[0]
                    if prim.GetName() == "OriginalWorktop" or v[2] > 0.001
                    else v[2],
                )
                for v in mesh.GetPointsAttr().Get()
            ]
            mesh.GetPointsAttr().Set(Vt.Vec3fArray(points))
            mesh.GetExtentAttr().Set(
                Vt.Vec3fArray(
                    [
                        Gf.Vec3f(*(min(v[j] for v in points) for j in range(3))),
                        Gf.Vec3f(*(max(v[j] for v in points) for j in range(3))),
                    ]
                )
            )
            mesh.GetNormalsAttr().Block()
    stage.GetRootLayer().Save()
    support_height = center_support_height(stage)
    (OUT / "parameters.yaml").write_text(
        yaml.safe_dump(
            dict(
                asset_id="template/cube",
                parameters=dict(
                    usd_path="asset.usda",
                    half_size=[0.362, 0.215, 0.052],
                    contact_target=True,
                    support_height_m=support_height,
                ),
            ),
            sort_keys=False,
        )
    )
    metadata = dict(
        source="../../raphael_sidefall/v1/asset.usd",
        license="Inherits source record (Raphael Escamilla, CC BY 4.0)",
        author_script=f"python -m scripts.build_assets.rolling_slope --slope-deg {SLOPE_DEG} --left-slope-deg {left_slope} --version {args.version}",
        slope_deg=SLOPE_DEG,
        left_slope_deg=left_slope,
        original_slope_deg=1.5,
        length_m=0.72,
        width_m=0.168,
        support_height_m=support_height,
        reason="Runtime calibration: the original slope rolls the near can beyond arm reach while the robot opens the drawer. Keep gravity-driven opposing motion and all collision geometry; reduce physical support slope, not success criteria.",
        validation="Candidate, pending native rolling and complete robot verification.",
    )
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (OUT / "asset.json").write_text(
        json.dumps(
            dict(
                schema="rbench.asset.v2",
                asset_id="task26_parallel_wood_small_slope",
                version=args.version,
                usd="asset.usda",
                metadata="metadata.json",
                status="candidate_pending_physics",
                files=["asset.usda", "parameters.yaml", "metadata.json"],
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
