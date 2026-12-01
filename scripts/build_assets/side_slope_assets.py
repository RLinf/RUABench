"""Independent side-slope board and fine circular spray-can contact candidate."""

import json
import math
import shutil
from pathlib import Path

import numpy as np
import yaml
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[2]


def main():
    board = ROOT / "assets/models/furniture/drafting_board/variants/raphael_sidefall/v1"
    can = ROOT / "assets/models/objects/spray_can/variants/robodojo_00000_sidefall/v1"
    oldboard = board.parents[1] / "raphael_tabletop/v1"
    oldcan = can.parents[1] / "robodojo_00000_horizontal/v1"
    for out, old in [(board, oldboard), (can, oldcan)]:
        out.mkdir(parents=True, exist_ok=True)
    # Keep the exact original worktop and lip, change only rigid orientation and supports.
    source = Usd.Stage.Open(str(oldboard / "asset.usd"))
    source.Flatten().Export(str(board / "asset.usd"))
    s = Usd.Stage.Open(str(board / "asset.usd"))
    for prim in list(s.GetDefaultPrim().GetChildren()):
        if prim.GetName() not in ["Looks", "OriginalWorktop"]:
            s.RemovePrim(prim.GetPath())
    mesh = UsdGeom.Mesh(s.GetPrimAtPath("/Model/OriginalWorktop"))
    v = np.array(mesh.GetPointsAttr().Get())
    a = math.radians(-11.5)
    level = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    a = math.radians(1.5)
    side = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    v = v @ level.T @ side.T
    v[:, 2] += 0.018 - v[:, 2].min()
    mesh.GetPointsAttr().Set(v.tolist())
    shutil.copy2(oldboard / "baseColor.png", board / "baseColor.png")
    # Native solid wedge prisms support the tilted surface across the actual table.
    top_intercept = float(np.percentile(v[:, 2] + v[:, 0] * math.tan(a), 60))
    for i, y in enumerate([-0.14, 0.14]):
        x0, x1 = -0.39, 0.29
        z0 = max(0.006, top_intercept - x0 * math.tan(a) - 0.012)
        z1 = max(0.006, top_intercept - x1 * math.tan(a) - 0.012)
        pts = [
            (x, y + dy, z)
            for x, z in [(x0, 0), (x1, 0), (x1, z1), (x0, z0)]
            for dy in [-0.025, 0.025]
        ]
        m = UsdGeom.Mesh.Define(s, f"/Model/SideWedge{i}")
        m.CreatePointsAttr(pts)
        m.CreateFaceVertexCountsAttr([4] * 6)
        m.CreateFaceVertexIndicesAttr(
            [0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5]
        )
        m.CreateSubdivisionSchemeAttr("none")
        m.CreateDisplayColorAttr([(0.4, 0.25, 0.12)])
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("none")
    for prim in s.Traverse():
        for attr in prim.GetAttributes():
            value = attr.Get()
            if isinstance(value, Sdf.AssetPath) and value.path.endswith("baseColor.png"):
                attr.Set(Sdf.AssetPath("baseColor.png"))
    s.GetRootLayer().Save()
    params = yaml.safe_load((oldboard / "parameters.yaml").read_text())
    params["parameters"]["half_size"] = [
        float(max(abs(v[:, i].min()), abs(v[:, i].max()))) for i in range(3)
    ]
    (board / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    meta = json.loads((oldboard / "metadata.json").read_text())
    meta["geometry"].update(
        inclination_deg=1.5,
        downhill_axis="+X",
        bounds_m=[v.min(axis=0).tolist(), v.max(axis=0).tolist()],
        top_intercept_m=top_intercept,
    )
    meta["passive"]["regions"]["working_surface"]["inclination_deg"] = 1.5
    meta["geometry"].pop("surface_reference_m", None)
    meta["provenance"]["author_script"] = "scripts/build_assets/side_slope_assets.py"
    meta["provenance"]["changes"] = (
        "Original worktop and lip retained, plane levelled then 1.5 degree cross slope; two physical side wedges"
    )
    (board / "metadata.json").write_text(json.dumps(meta, indent=2))
    # Retain original appearance and provenance, disable only coarse hull and replace
    # it with four circular sectors (192 angular samples around the circumference).
    s = Usd.Stage.CreateNew(str(can / "asset.usd"))
    root = UsdGeom.Xform.Define(s, "/Model")
    s.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(s, 1)
    UsdGeom.SetStageUpAxis(s, "Z")
    visual = UsdGeom.Xform.Define(s, "/Model/Original")
    visual.GetPrim().GetReferences().AddReference("../../robodojo_00000_horizontal/v1/asset.usd")
    visual.AddRotateZOp().Set(90)
    for p in list(Usd.PrimRange(visual.GetPrim())):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
        for schema in ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]:
            if schema in p.GetAppliedSchemas():
                p.RemoveAppliedSchema(schema)
    radius = 0.024687664583325386
    length = 0.13798745424719528
    for j in range(4):
        angles = np.linspace(j * math.pi / 2, (j + 1) * math.pi / 2, 49)
        pts = [
            (radius * math.cos(t), y, radius * math.sin(t))
            for y in [-length / 2, length / 2]
            for t in angles
        ]
        pts = [
            p
            for y in [-length / 2, length / 2]
            for p in (
                [(0, y, 0)] + [(radius * math.cos(t), y, radius * math.sin(t)) for t in angles]
            )
        ]
        n = len(angles) + 1
        faces = (
            [list(reversed(range(n))), list(range(n, 2 * n))]
            + [[k, k + 1, n + k + 1, n + k] for k in range(n - 1)]
            + [[n - 1, 0, n, 2 * n - 1]]
        )
        m = UsdGeom.Mesh.Define(s, f"/Model/RollingHull{j}")
        m.CreatePointsAttr(pts)
        m.CreateFaceVertexCountsAttr([len(f) for f in faces])
        m.CreateFaceVertexIndicesAttr([x for f in faces for x in f])
        m.CreateSubdivisionSchemeAttr("none")
        m.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
        m.GetPrim().AddAppliedSchema("PhysxConvexHullCollisionAPI")
        m.GetPrim().CreateAttribute(
            "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int
        ).Set(255)
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(0.32)
    mass.CreateCenterOfMassAttr((0, 0, 0))
    mass.CreateDiagonalInertiaAttr((0.00055650616, 0.000097516924, 0.00055650616))
    s.GetRootLayer().Save()
    params = yaml.safe_load((oldcan / "parameters.yaml").read_text())
    params["parameters"]["half_size"] = [radius, length / 2, radius]
    (can / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    meta = {
        "source": "../../robodojo_00000_horizontal/v1 (appearance unchanged)",
        "provenance": json.loads((oldcan / "metadata.json").read_text())["provenance"],
        "active": {"functions": ["gravity_roll", "grasp", "place"]},
        "passive": {
            "functional": {
                "body_grasp": {
                    "frame": "world-relative to body center",
                    "offset_m": [0, 0, 0.042],
                    "consumer": "PickPlace._grasp_target",
                    "gripper_yaw_rad": math.pi / 2,
                }
            }
        },
        "physics": {
            "mass_kg": 0.32,
            "collision": "four 90-degree convex sectors; 49 arc samples each; validate cooked hull vertex count",
            "radius_m": radius,
            "length_m": length,
            "axis": "Y",
            "speed_script": False,
        },
        "acceptance": "See task25 sidefall evidence; physical rolling validated, expert pending",
    }
    meta["provenance"]["adaptation"] = (
        "Appearance at original size, horizontal Y axis; four solid convex quarter-cylinder colliders; no speed command or spray function"
    )
    meta["provenance"]["script"] = "scripts/build_assets/side_slope_assets.py"
    (can / "metadata.json").write_text(json.dumps(meta, indent=2))
    for out in [board, can]:
        old_variant = "raphael_tabletop" if out == board else "robodojo_00000_horizontal"
        (out / "SOURCE.md").write_text(
            f"# Task 25 sidefall adaptation\n\nSource provenance: `../../{old_variant}/v1/metadata.json`. Original appearance and attribution retained.\n\nAuthor: `python -m scripts.build_assets.side_slope_assets`. See task25 sidefall evidence for actual cooked collision and limitations. No velocity script.\n"
        )
        (out / "asset.json").write_text(
            json.dumps(
                {
                    "schema": "rbench.asset.v2",
                    "asset_id": out.parents[2].name + "_" + out.parent.name,
                    "version": 1,
                    "usd": "asset.usd",
                    "parameters": "parameters.yaml",
                    "metadata": "metadata.json",
                    "files": [p.name for p in out.iterdir() if p.is_file()],
                },
                indent=2,
            )
        )
    print("board bounds", v.min(axis=0), v.max(axis=0), "intercept", top_intercept)


if __name__ == "__main__":
    main()
