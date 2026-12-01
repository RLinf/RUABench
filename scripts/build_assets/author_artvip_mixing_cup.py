"""Adapt a verified ArtVIP straight cup wall, retaining its source geometry.

ArtVIP's source is a hollow wall without a base. This script adds an explicit
4 mm base and segmented wall colliders; it does not claim the source was complete.
"""

import math

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from scripts.build_assets.geometry import physx
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.tool_asset import package, part

SCALE = 1.25
HEIGHT = 0.102 * SCALE
OUTER_RADIUS = 0.0335 * SCALE
INNER_RADIUS = 0.0404
FLOOR = 0.004
LIQUID_TOP = 0.085
LIQUID_RADIUS = 0.0398
LIQUID_SEGMENTS = 128
COLOR_REGIONS = 16
GRAIN_COUNT = 16
GRAIN_RADIUS = 0.0015


def liquid_mesh(stage, name, *, surface_region=None, side_region=None):
    """Explicit flat caps and smooth sides avoid the implicit cylinder's cap shading."""
    path = f"/Model/{name}/geometry"
    stage.RemovePrim(path)
    mesh = UsdGeom.Mesh.Define(stage, path)
    if surface_region is None:
        half_height = (LIQUID_TOP - FLOOR) / 2
        angles = [
            2 * math.pi / COLOR_REGIONS * (side_region + i / (LIQUID_SEGMENTS // COLOR_REGIONS))
            for i in range(LIQUID_SEGMENTS // COLOR_REGIONS + 1)
        ]
        count = len(angles)
        points = [
            Gf.Vec3f(LIQUID_RADIUS * math.cos(a), LIQUID_RADIUS * math.sin(a), z)
            for z in (-half_height, half_height)
            for a in angles
        ]
        faces = [
            [
                i,
                i + 1,
                i + 1 + count,
                i + count,
            ]
            for i in range(count - 1)
        ]
        normals = [Gf.Vec3f(math.cos(a), math.sin(a), 0) for _ in range(2) for a in angles]
    else:
        angles = [
            2 * math.pi / COLOR_REGIONS * (surface_region + i / (LIQUID_SEGMENTS // COLOR_REGIONS))
            for i in range(LIQUID_SEGMENTS // COLOR_REGIONS + 1)
        ]
        points = [Gf.Vec3f(0, 0, 0)] + [
            Gf.Vec3f(LIQUID_RADIUS * math.cos(a), LIQUID_RADIUS * math.sin(a), 0) for a in angles
        ]
        faces = [[0, i + 1, i + 2] for i in range(len(angles) - 1)]
        normals = [Gf.Vec3f(0, 0, 1)] * len(points)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation("vertex")
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(False)
    material = UsdShade.Material(stage.GetPrimAtPath(f"/Model/{name}/Material"))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    shader = UsdShade.Shader(stage.GetPrimAtPath(f"/Model/{name}/Material/Shader"))
    shader.GetInput("roughness").Set(0.12)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.333)


def main():
    initial_colors = []
    for i in range(COLOR_REGIONS):
        blend = (1 + math.sin(2 * math.pi * (i + 0.5) / COLOR_REGIONS)) / 2
        initial_colors.append(
            [a + blend * (b - a) for a, b in zip((0.002, 0.008, 0.045), (0.75, 0.88, 0.98))]
        )
    params = dict(
        parts=[
            part(
                "floor",
                [OUTER_RADIUS, OUTER_RADIUS, FLOOR / 2],
                [0, 0, FLOOR / 2],
                [0.8, 0.9, 0.96],
                shape="cylinder",
                opacity=1.0,
            ),
            *[
                part(
                    f"liquid_{kind}_{i:02d}",
                    [
                        LIQUID_RADIUS,
                        LIQUID_RADIUS,
                        (LIQUID_TOP - FLOOR) / 2 if kind == "side" else 0.0001,
                    ],
                    [0, 0, (LIQUID_TOP + FLOOR) / 2 if kind == "side" else LIQUID_TOP],
                    color,
                    opacity=1.0,
                    collision=False,
                )
                for i, color in enumerate(initial_colors)
                for kind in ("side", "surface")
            ],
            *[
                part(
                    f"grain_{i:02d}",
                    [GRAIN_RADIUS] * 3,
                    [
                        0.030 * math.sqrt((i + 0.5) / GRAIN_COUNT) * math.cos(i * 2.39996),
                        0.030 * math.sqrt((i + 0.5) / GRAIN_COUNT) * math.sin(i * 2.39996),
                        LIQUID_TOP + GRAIN_RADIUS / 4,
                    ],
                    [0.95, 0.78, 0.38],
                    shape="sphere",
                    collision=False,
                )
                for i in range(GRAIN_COUNT)
            ],
        ],
        half_size=[OUTER_RADIUS, OUTER_RADIUS, HEIGHT],
        support_height_m=FLOOR,
        mass_kg=0.12,
        contact_target=True,
        mix_visual_style="granular_gradient_liquid",
        mix_visual_initial_colors=initial_colors,
        mix_visual_final_color=[0.015, 0.28, 0.65],
        mix_visual_particle_count=GRAIN_COUNT,
        mix_visual_surface_z_m=LIQUID_TOP,
    )
    metadata = dict(
        physics=dict(
            attachment="static",
            collision="64 convex annular wall sectors plus solid bottom",
            floor_thickness_m=FLOOR,
        ),
        visual=dict(
            attributes=dict(design="artvip_straight_wall", texture="glass", color="clear"),
            liquid=dict(
                representation="Flat 128-segment surface and uncapped sides, 16 color regions and 16 visible surface grains",
                state="Smoothly graded dark/pale bands converge with process.uniformity; small surface grains shrink and disappear with process.dissolved",
                note="Schematic noncolliding surface grains, not physical sediment or fluid simulation; no large solid block",
                rendering="Opaque liquid surfaces and a separately opaque cup bottom avoid RTX alpha-depth artifacts; cup wall retains its original transparent material",
            ),
        ),
        geometry=dict(
            frame="centered XY, bottom Z=0, meters",
            height_m=HEIGHT,
            outer_radius_m=OUTER_RADIUS,
            conservative_inner_radius_m=0.040,
            floor_local_z_m=FLOOR,
            liquid_surface_local_z_m=LIQUID_TOP,
        ),
        active={},
        passive=dict(
            interior=dict(
                center_xy_local_m=[0, 0],
                inner_radius_m=0.040,
                floor_local_z_m=FLOOR,
                rim_local_z_m=HEIGHT,
                frame="asset",
                consumer="Documented geometry mirrored by task mixing_volume; LaboratoryTask.sample computes vessel-local rod immersion. Metadata is not automatically loaded as task configuration.",
            )
        ),
        source=dict(
            dataset="X-Humanoid/ArtVIP",
            revision="d22f2095bc9db29fdd4b60f4a3c4f8177e1f5e9e",
            url="https://huggingface.co/datasets/X-Humanoid/ArtVIP",
            source_prim="/root/E_body_3/E_part2_12/P_29f291cc24960cd9",
            source_file="Articulated_objects/lab_items/small_instrument/localized_titration/model_localized_titration.usd",
            local_source="source/cup-19.usda",
            license="Apache-2.0 per dataset card",
            modifications=[
                "Normalized source world transform and uniformly scaled by 1.25",
                "Original source has no base; added visible and collidable 4 mm bottom",
                "Retained original wall mesh; replaced collision with open annular sectors",
                "Glass appearance recalibrated; planar liquid surface added for task visualization",
            ],
            note="Straight open laboratory cup; no pouring spout present in source",
        ),
    )
    folder = package(
        "beaker",
        "artvip_straight",
        params,
        "static",
        metadata,
        "Apache-2.0",
        author_script="scripts/build_assets/author_artvip_mixing_cup.py",
    )
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    for i in range(COLOR_REGIONS):
        liquid_mesh(stage, f"liquid_side_{i:02d}", side_region=i)
        liquid_mesh(stage, f"liquid_surface_{i:02d}", surface_region=i)
    source = Usd.Stage.Open(str(folder / "source/cup-19.usda"))
    # Keep geometry, UVs and normals from ArtVIP; use explicit project glass material.
    Sdf.CopySpec(source.GetRootLayer(), "/Model/cup", stage.GetRootLayer(), "/Model/wall")
    wall = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/wall"))
    wall.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(["MaterialBindingAPI"]))
    for prop in list(wall.GetPrim().GetProperties()):
        if prop.GetName().startswith(("physics:", "physx")):
            wall.GetPrim().RemoveProperty(prop.GetName())
    UsdGeom.Xformable(wall).AddScaleOp().Set(Gf.Vec3f(SCALE))
    material = UsdShade.Material(stage.GetPrimAtPath("/Model/floor/Material"))
    shader = UsdShade.Shader(stage.GetPrimAtPath("/Model/floor/Material/Shader"))
    shader.GetInput("roughness").Set(0.08)
    shader.GetInput("opacity").Set(0.24)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.47)
    UsdShade.MaterialBindingAPI(wall.GetPrim()).Bind(material)
    # PreviewSurface alpha blending can draw the submerged bottom over the liquid
    # surface in RTX. Give only the bottom its own opaque material; the original
    # transparent wall material and all cup geometry remain unchanged.
    bottom_mat = UsdShade.Material.Define(stage, "/Model/floor/BottomMaterial")
    bottom_shader = UsdShade.Shader.Define(stage, "/Model/floor/BottomMaterial/Shader")
    bottom_shader.CreateIdAttr("UsdPreviewSurface")
    bottom_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.8, 0.9, 0.96)
    )
    bottom_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.08)
    bottom_shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    bottom_shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    bottom_mat.CreateSurfaceOutput().ConnectToSource(bottom_shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/Model/floor/geometry")).Bind(bottom_mat)
    # Each small wall wedge is convex; no convex hull is allowed over the opening.
    for i in range(64):
        a, b = [2 * math.pi * j / 64 for j in (i, i + 1)]
        xy = [
            (r * math.cos(t), r * math.sin(t))
            for r, t in [(INNER_RADIUS, a), (OUTER_RADIUS, a), (OUTER_RADIUS, b), (INNER_RADIUS, b)]
        ]
        mesh = UsdGeom.Mesh.Define(stage, f"/Model/wall_collision_{i}")
        mesh.CreatePointsAttr([Gf.Vec3f(x, y, z) for z in (FLOOR, HEIGHT) for x, y in xy])
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr(
            [3, 2, 1, 0, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
        )
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdGeom.Imageable(mesh).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        physx(
            mesh.GetPrim(),
            "PhysxCollisionAPI",
            {
                "physxCollision:contactOffset": (Sdf.ValueTypeNames.Float, 0.0005),
                "physxCollision:restOffset": (Sdf.ValueTypeNames.Float, 0.0),
            },
        )
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material, materialPurpose="physics")
    stage.GetRootLayer().Save()
    refresh_dependencies(folder / "asset.json")
    print(folder)


if __name__ == "__main__":
    main()
