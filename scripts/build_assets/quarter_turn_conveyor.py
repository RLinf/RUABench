"""Original procedural refinement of the reviewed EmbodiedGen quarter-turn silhouette.

The generated mesh is a design reference, not secretly reused as accurate physics.
All modular belt, frame and fastener geometry below is authored procedurally.
"""

import argparse
import json
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def build(folder):
    folder.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(folder / "asset.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    root = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(root.GetPrim())
    mats = {}
    for name, color, metal, rough in [
        ("belt", (0.025, 0.25, 0.52), 0, 0.36),
        ("belt_light", (0.035, 0.34, 0.66), 0, 0.4),
        ("steel", (0.57, 0.62, 0.67), 0.85, 0.28),
        ("dark", (0.055, 0.065, 0.075), 0.6, 0.42),
        ("rubber", (0.015, 0.018, 0.021), 0, 0.8),
    ]:
        m = UsdShade.Material.Define(stage, "/Model/Looks/" + name)
        sh = UsdShade.Shader.Define(stage, m.GetPath().AppendChild("Surface"))
        sh.CreateIdAttr("UsdPreviewSurface")
        for key, typ, val in [
            ("diffuseColor", Sdf.ValueTypeNames.Color3f, color),
            ("metallic", Sdf.ValueTypeNames.Float, metal),
            ("roughness", Sdf.ValueTypeNames.Float, rough),
        ]:
            sh.CreateInput(key, typ).Set(val)
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        mats[name] = m

    def bind(obj, mat):
        UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mats[mat])

    def box(path, pos, size, mat="steel", collision=False):
        c = UsdGeom.Cube.Define(stage, "/Model/" + path)
        c.CreateSizeAttr(1)
        c.AddTranslateOp().Set(Gf.Vec3d(*pos))
        c.AddScaleOp().Set(Gf.Vec3f(*size))
        bind(c, mat)
        if collision:
            UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        return c

    def cyl(path, pos, r, h, mat="steel", axis="Z"):
        c = UsdGeom.Cylinder.Define(stage, "/Model/" + path)
        c.CreateRadiusAttr(r)
        c.CreateHeightAttr(h)
        c.CreateAxisAttr(axis)
        c.AddTranslateOp().Set(Gf.Vec3d(*pos))
        bind(c, mat)
        return c

    def arc(
        path, ri, ro, z0, z1, a0=0, a1=math.pi / 2, n=64, mat="steel", collision=False, guide=False
    ):
        pts = []
        faces = []
        for i in range(n + 1):
            a = a0 + (a1 - a0) * i / n
            pts.extend(
                [
                    (r * math.cos(a), r * math.sin(a), z)
                    for r, z in [(ri, z0), (ro, z0), (ro, z1), (ri, z1)]
                ]
            )
        for i in range(n):
            for j in range(4):
                faces.append(
                    [4 * i + j, 4 * i + (j + 1) % 4, 4 * (i + 1) + (j + 1) % 4, 4 * (i + 1) + j]
                )
        faces.extend([[3, 2, 1, 0], [4 * n, 4 * n + 1, 4 * n + 2, 4 * n + 3]])
        m = UsdGeom.Mesh.Define(stage, "/Model/" + path)
        m.CreatePointsAttr(pts)
        m.CreateFaceVertexCountsAttr([4] * len(faces))
        m.CreateFaceVertexIndicesAttr([x for f in faces for x in f])
        m.CreateSubdivisionSchemeAttr("none")
        bind(m, mat)
        if collision:
            UsdPhysics.CollisionAPI.Apply(m.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
        if guide:
            m.CreatePurposeAttr("guide")
        if path.startswith("Collision/Belt"):
            UsdPhysics.RigidBodyAPI.Apply(m.GetPrim()).CreateKinematicEnabledAttr(True)
        return m

    # Flat modular links have actual narrow slots, with a dark support deck below.
    arc("Visual/Deck", 0.415, 0.825, 0.745, 0.789, mat="dark")
    for i in range(72):
        a0 = i * math.pi / 144 + 0.0013
        a1 = (i + 1) * math.pi / 144 - 0.0013
        for j in range(10):
            ri = 0.425 + j * 0.039
            ro = ri + 0.036
            # Two slots per link: three cross-members and two thin edge ribs.
            mid = (ri + ro) / 2
            for k, (r0, r1) in enumerate(
                [(ri, ri + 0.005), (mid - 0.0025, mid + 0.0025), (ro - 0.005, ro)]
            ):
                arc(
                    f"Visual/Links/L{i}_{j}_{k}",
                    r0,
                    r1,
                    0.790,
                    0.800,
                    a0,
                    a1,
                    1,
                    "belt_light" if (i + j) % 2 else "belt",
                )
            for k, (b0, b1) in enumerate([(a0, a0 + 0.004), (a1 - 0.004, a1)]):
                arc(f"Visual/Links/E{i}_{j}_{k}", ri, ro, 0.790, 0.800, b0, b1, 1, "belt")
    # Thin side rails have visible return flanges; rubber guide strips protect cargo.
    for side, r in [("Inner", 0.412), ("Outer", 0.828)]:
        arc("Visual/" + side + "Frame", r - 0.006, r + 0.006, 0.705, 0.811, mat="steel")
        arc("Visual/" + side + "Lip", r - 0.014, r + 0.014, 0.706, 0.715, mat="steel")
        arc("Visual/" + side + "Guide", r - 0.006, r + 0.006, 0.811, 0.826, mat="rubber")
        for i in range(9):
            a = 0.06 + i * (math.pi / 2 - 0.12) / 8
            x, y = r * math.cos(a), r * math.sin(a)
            cyl(f"Visual/{side}Bolt{i}", (x, y, 0.829), 0.005, 0.004, "steel")
    # Three paired support legs and cross members.
    for k, a in enumerate([0.12, math.pi / 4, math.pi / 2 - 0.12]):
        for j, r in enumerate([0.46, 0.78]):
            x, y = r * math.cos(a), r * math.sin(a)
            box(f"Visual/Leg{k}{j}", (x, y, 0.38), (0.035, 0.035, 0.70), collision=True)
            cyl(f"Visual/Adjust{k}{j}", (x, y, 0.035), 0.009, 0.05)
            cyl(f"Visual/Foot{k}{j}", (x, y, 0.009), 0.032, 0.018, "rubber")
        beam = box(
            f"Visual/Beam{k}", (0.62 * math.cos(a), 0.62 * math.sin(a), 0.33), (0.35, 0.028, 0.03)
        )
        UsdGeom.Xformable(beam).AddRotateZOp().Set(a * 180 / math.pi)
    # Convex belt sectors use no hole collision: cups need continuous working support.
    for i in range(24):
        a0 = i * math.pi / 48
        a1 = (i + 1) * math.pi / 48
        arc(f"Collision/Belt{i:02}", 0.42, 0.82, 0.783, 0.800, a0, a1, 1, "dark", True, True)
        arc(f"Collision/Inner{i:02}", 0.402, 0.418, 0.79, 0.828, a0, a1, 1, "dark", True, True)
        arc(f"Collision/Outer{i:02}", 0.822, 0.838, 0.79, 0.828, a0, a1, 1, "dark", True, True)
    # Underslung motor and protective guard are original, not a vendor part copy.
    box("Visual/MotorMount", (0.61, 0.08, 0.66), (0.18, 0.12, 0.025))
    cyl("Visual/Motor", (0.61, 0.08, 0.605), 0.045, 0.16, "dark", "X")
    for i in range(8):
        cyl(f"Visual/MotorFin{i}", (0.54 + i * 0.018, 0.08, 0.605), 0.050, 0.004, "dark", "X")
    stage.GetRootLayer().Save()
    metadata = {
        "provenance": {
            "silhouette_reference": "EmbodiedGen SAM3D attempt02 seed4502; original generated guide",
            "refinement": "All working geometry procedurally rebuilt; not claimed as raw AI output",
            "commercial_assets_used": False,
        },
        "geometry": {
            "inner_radius_m": 0.42,
            "outer_radius_m": 0.82,
            "belt_z_m": 0.8,
            "turn_degrees": 90,
            "surface_sectors": 24,
        },
        "physics": {
            "surface": "24 kinematic convex sectors with per-sector tangent surface velocity",
            "cargo": "dynamic rigid body, never pose driven",
            "acceptance": "pending independent probe",
        },
        "expert": {
            "inlet": [0.617, 0.061, 0.80],
            "curve_center": [0, 0, 0.8],
            "outlet": [0.061, 0.617, 0.8],
            "pickup_arc_deg": [40, 80],
        },
        "license": "Original refinement code/geometry; repository license applies",
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    build(p.parse_args().output)
