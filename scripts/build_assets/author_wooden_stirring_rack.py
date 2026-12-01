"""Independent five-hole wooden rack, inspired by a conventional laboratory rack.

The author's preview is a visual reference only: no downloaded model or texture is used.
Run: .venv/bin/python -m scripts.build_assets.author_wooden_stirring_rack
"""

import argparse
import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from scripts.build_assets.geometry import physx
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.tool_asset import package, part, write_json

BROWN = [0.56, 0.31, 0.13]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/wooden-rack-review"))
    out = parser.parse_args().output
    params = dict(
        parts=[
            part("base", [0.13, 0.04, 0.013], [0, 0, 0.013], BROWN),
            *[
                part(f"side_{i}", [0.005, 0.04, 0.07], [x, 0, 0.07], BROWN)
                for i, x in enumerate([-0.125, 0.125])
            ],
        ],
        half_size=[0.13, 0.04, 0.14],
        support_height_m=0.026,
        contact_target=True,
        mass_kg=0.65,
    )
    metadata = dict(
        physics=dict(
            attachment="static",
            mass_kg=0.65,
            collision="Separate convex sectors per hole; solid side boards and bottom",
        ),
        visual=dict(
            attributes=dict(
                design="rectangular_five_hole", texture="procedural_wood", color="natural_oak"
            )
        ),
        geometry=dict(
            frame="base bottom reference; meters; +Z up",
            hole_centers_x_m=[-0.096, -0.048, 0, 0.048, 0.096],
            hole_diameter_m=0.016,
            guide_centers_z_m=[0.070, 0.120],
            guide_thickness_m=0.008,
            tip_support_z_m=0.026,
            footprint_m=[0.26, 0.08],
        ),
        active={},
        passive=dict(
            parking=dict(
                position_m=[0, 0, 0.211],
                axis=[0, 0, 1],
                frame="asset",
                consumer="Documented upright root pose; task layout and expert vertical return targets implement this calibration; parameters.support_height_m supplies runtime support level.",
            )
        ),
        source=dict(
            type="independent procedural model",
            visual_reference="https://keen101.wordpress.com/tag/diy-chemistry/",
            reference_image="rgb_2_preview_featured.jpg",
            original_files_used=False,
            note="Conventional wooden rack proportions re-authored; no source model or texture copied. Five holes retain a central parking axis. Preview image license was not established and image is not redistributed.",
        ),
    )
    folder = package(
        "stirring_stand",
        "wooden_five_hole",
        params,
        "static",
        metadata,
        "Apache-2.0",
        author_script="scripts/build_assets/author_wooden_stirring_rack.py",
    )
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    mat = UsdShade.Material(stage.GetPrimAtPath("/Model/base/Material"))
    # Square annular cells tile seamlessly into a rectangular perforated board.
    for layer, z in enumerate([0.070, 0.120]):
        for hole, cx in enumerate([-0.096, -0.048, 0, 0.048, 0.096]):
            # Include exact rectangular corner rays: a uniform angular grid alone
            # clips every cell corner and creates scallops along the board edge.
            rays = sorted(
                {
                    *[2 * math.pi * j / 32 for j in range(32)],
                    *[
                        math.atan2(y, x) % (2 * math.pi)
                        for x in (-0.024, 0.024)
                        for y in (-0.04, 0.04)
                    ],
                }
            )
            for k in range(len(rays)):
                angles = [rays[k], rays[(k + 1) % len(rays)]]
                xy = []
                for radius, a in [
                    (0.008, angles[0]),
                    (None, angles[0]),
                    (None, angles[1]),
                    (0.008, angles[1]),
                ]:
                    r = (
                        radius
                        if radius is not None
                        else 1.0 / max(abs(math.cos(a)) / 0.024, abs(math.sin(a)) / 0.04)
                    )
                    xy.append((cx + r * math.cos(a), r * math.sin(a)))
                mesh = UsdGeom.Mesh.Define(stage, f"/Model/guide_{layer}/hole_{hole}/sector_{k}")
                mesh.CreatePointsAttr(
                    [Gf.Vec3f(x, y, h) for h in [z - 0.004, z + 0.004] for x, y in xy]
                )
                mesh.CreateFaceVertexCountsAttr([4] * 6)
                mesh.CreateFaceVertexIndicesAttr(
                    [3, 2, 1, 0, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
                )
                mesh.CreateSubdivisionSchemeAttr("none")
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
                    "convexHull"
                )
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    # Use explicit mesh UVs on all wooden components.
    # Convert cubes to meshes so the same physically scaled grain covers every board.
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdGeom.Cube):
            xf = UsdGeom.Xformable(prim)
            scale = xf.GetOrderedXformOps()[0].Get()
            path = prim.GetPath()
            stage.RemovePrim(path)
            m = UsdGeom.Mesh.Define(stage, path)
            points = [
                Gf.Vec3f(x * scale[0], y * scale[1], z * scale[2])
                for x, y, z in [
                    (-1, -1, -1),
                    (1, -1, -1),
                    (1, 1, -1),
                    (-1, 1, -1),
                    (-1, -1, 1),
                    (1, -1, 1),
                    (1, 1, 1),
                    (-1, 1, 1),
                ]
            ]
            m.CreatePointsAttr(points)
            m.CreateFaceVertexCountsAttr([4] * 6)
            m.CreateFaceVertexIndicesAttr(
                [3, 2, 1, 0, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
            )
            m.CreateSubdivisionSchemeAttr("none")
            UsdPhysics.CollisionAPI.Apply(m.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    # A locally generated UV albedo; grain wavelength is in millimetres, never stretched per hole.
    import struct
    import zlib

    w, h = 1024, 256
    yy, xx = np.mgrid[:h, :w]
    x = xx / w * 0.2
    y = yy / h * 0.05
    grain = np.sin(y * 9500 + 2 * np.sin(x * 120) + 0.8 * np.sin(x * 470)) + 0.35 * np.sin(
        y * 22000 + np.sin(x * 180)
    )
    colors = np.clip(
        np.array([182, 128, 75])[None, None, :] + grain[:, :, None] * np.array([11, 10, 7]), 0, 255
    ).astype("uint8")

    def chunk(t, b):
        return struct.pack("!I", len(b)) + t + b + struct.pack("!I", zlib.crc32(t + b) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack("!2I5B", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + row.tobytes() for row in colors)))
        + chunk(b"IEND", b"")
    )
    (folder / "wood_albedo.png").write_bytes(png)
    shader = UsdShade.Shader(stage.GetPrimAtPath("/Model/base/Material/Shader"))
    reader = UsdShade.Shader.Define(stage, "/Model/base/Material/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex = UsdShade.Shader.Define(stage, "/Model/base/Material/Grain")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("wood_albedo.png"))
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    shader.GetInput("roughness").Set(0.52)
    cache = UsdGeom.XformCache()
    for p in stage.Traverse():
        if p.IsA(UsdGeom.Mesh):
            physx(
                p,
                "PhysxCollisionAPI",
                {
                    "physxCollision:contactOffset": (Sdf.ValueTypeNames.Float, 0.0005),
                    "physxCollision:restOffset": (Sdf.ValueTypeNames.Float, 0.0),
                },
            )
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, materialPurpose="physics")
            m = UsdGeom.Mesh(p)
            xf = cache.GetLocalToWorldTransform(p)
            uv = [
                Gf.Vec2f(
                    (xf.Transform(Gf.Vec3d(v))[0] + 0.1) / 0.2,
                    (xf.Transform(Gf.Vec3d(v))[1] + xf.Transform(Gf.Vec3d(v))[2] * 0.3 + 0.025)
                    / 0.05,
                )
                for v in m.GetPointsAttr().Get()
            ]
            UsdGeom.PrimvarsAPI(p).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
            ).Set(uv)
    stage.GetRootLayer().Save()
    refresh_dependencies(folder / "asset.json")
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "geometry-checks.json",
        dict(
            hole_count=5,
            guide_layers=2,
            central_axis=[0, 0],
            actual_polygon_inradius_m=0.008 * math.cos(math.pi / 32),
            shaft_radius_m=0.004,
            minimum_radial_clearance_m=0.008 * math.cos(math.pi / 32) - 0.004,
            guide_centers_z_m=[0.070, 0.120],
            tip_support_z_m=0.026,
            inspection="Authored geometry only; physical acceptance pending",
        ),
    )
    print(folder)


if __name__ == "__main__":
    main()
