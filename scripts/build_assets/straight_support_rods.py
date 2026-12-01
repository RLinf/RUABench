"""Author straight lid props with coaxial rubber end caps and matching convex contact meshes."""

import json
from math import cos, pi, sin
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.assets import AssetLibrary
from scripts.build_assets.geometry import transform
from scripts.build_assets.package import refresh_dependencies, register


def surface(stage, name, color, metal, roughness):
    material = UsdShade.Material.Define(stage, "/Model/Materials/" + name)
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    for key, typ, value in [
        ("diffuseColor", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*color)),
        ("metallic", Sdf.ValueTypeNames.Float, metal),
        ("roughness", Sdf.ValueTypeNames.Float, roughness),
    ]:
        shader.CreateInput(key, typ).Set(value)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    physical = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physical.CreateStaticFrictionAttr(1.1 if not metal else 0.65)
    physical.CreateDynamicFrictionAttr(0.9 if not metal else 0.5)
    physical.CreateRestitutionAttr(0)
    return material


def lathe(stage, name, profile, material):
    count = 64
    mesh = UsdGeom.Mesh.Define(stage, "/Model/" + name)
    points = [
        Gf.Vec3f(r * cos(2 * pi * i / count), r * sin(2 * pi * i / count), z)
        for z, r in profile
        for i in range(count)
    ]
    faces = [list(reversed(range(count)))]
    for row in range(len(profile) - 1):
        faces += [
            [
                row * count + i,
                row * count + (i + 1) % count,
                (row + 1) * count + (i + 1) % count,
                (row + 1) * count + i,
            ]
            for i in range(count)
        ]
    faces += [list(range((len(profile) - 1) * count, len(profile) * count))]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    mesh.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
    mesh.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(
        0.0005
    )
    mesh.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material, materialPurpose="physics")


def build(root, variant, length, mass):
    folder = root / "assets/models/objects/support_rod/variants" / variant / "v1"
    folder.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    model = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(model)
    transform(model)
    UsdPhysics.RigidBodyAPI.Apply(model)
    inertia = [mass * (3 * 0.012**2 + length**2) / 12] * 2 + [mass * 0.012**2 / 2]
    body = UsdPhysics.MassAPI.Apply(model)
    body.CreateMassAttr(mass)
    body.CreateCenterOfMassAttr(Gf.Vec3f(0))
    body.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    metal = surface(stage, "brushed_metal", (0.55, 0.59, 0.63), 0.85, 0.3)
    rubber = surface(stage, "rubber", (0.035, 0.04, 0.045), 0.0, 0.85)
    half = length / 2
    lathe(
        stage,
        "shaft",
        [
            (-half + 0.008, 0.011),
            (-half + 0.009, 0.012),
            (half - 0.009, 0.012),
            (half - 0.008, 0.011),
        ],
        metal,
    )
    for name, sign in [("cap_lower", -1), ("cap_upper", 1)]:
        profile = sorted(
            [
                (sign * z, r)
                for z, r in [
                    (half - 0.012, 0.013),
                    (half - 0.010, 0.014),
                    (half - 0.0015, 0.014),
                    (half, 0.0125),
                ]
            ]
        )
        lathe(stage, name, profile, rubber)
    stage.GetRootLayer().Save()
    parameters = dict(
        usd_path="asset.usd",
        half_size=[0.014, 0.014, half],
        mass_kg=mass,
        center_of_mass_m=[0, 0, 0],
        inertia_diagonal_kg_m2=inertia,
        principal_axes_wxyz=[1, 0, 0, 0],
        grasp_local_offset_m=[0, 0, 0],
        grasp_offset_m=0,
        thin_attachment_radius_m=0.012,
        robot_contact=True,
        collider_contacts=True,
    )
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(
            dict(asset_id="support_rod_" + variant, parameters=parameters), sort_keys=False
        )
    )
    metadata = dict(
        geometry=dict(
            units="m", up_axis="Z", length_m=length, shaft_diameter_m=0.024, cap_diameter_m=0.028
        ),
        physics=dict(
            rigid_bodies=["/Model"],
            joints=[],
            colliders=["/Model/" + n for n in ["shaft", "cap_lower", "cap_upper"]],
        ),
        visual=dict(
            usd="asset.usd",
            construction="Coaxial lathed metal shaft and chamfered rubber end caps; no pedestal or lateral handle",
        ),
        passive=dict(
            functional=dict(
                grasp_reference=dict(base_link="/Model", frame=[[0, 0, 0, 1, 0, 0, 0]]),
                support_endpoints_m=[[0, 0, -half], [0, 0, half]],
            )
        ),
    )
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = dict(
        asset_id="support_rod_" + variant,
        version=1,
        category="objects",
        family="support_rod",
        variant=variant,
        units="m_kg_s",
        usd="asset.usd",
        parameters="parameters.yaml",
        files=["asset.usd", "parameters.yaml", "metadata.json", "asset.json"],
        provenance=dict(
            source="Original dimensioned mechanical mesh",
            generator="scripts/build_assets/straight_support_rods.py",
            note="Not an AI-generated asset; preserves existing nominal length and mass, changes shape and grasp reference.",
        ),
        acceptance=dict(
            collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
        ),
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    register(AssetLibrary(root / "assets"), folder.relative_to(root / "assets"), manifest)
    return folder


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    for spec in [("straight_capped_long", 0.34, 0.2), ("straight_capped_short", 0.18, 0.1)]:
        print(build(root, *spec))
