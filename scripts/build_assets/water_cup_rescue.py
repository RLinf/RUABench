"""Derive a fixed source mug rack and shallow rising-water basin from existing assets."""

import json
import os
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[2]


def stage_at(out):
    out.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.FindOrOpen(str(out / "asset.usda")) or Sdf.Layer.CreateNew(
        str(out / "asset.usda")
    )
    layer.Clear()
    stage = Usd.Stage.Open(layer)
    model = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(model)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    return stage, model


def box(stage, name, position, half, color, collision=True, opacity=1, metallic=0, roughness=0.35):
    p = "/Model/" + name
    x = UsdGeom.Xform.Define(stage, p)
    x.AddTranslateOp().Set(Gf.Vec3d(*position))
    g = UsdGeom.Cube.Define(stage, p + "/geometry")
    g.CreateSizeAttr(2)
    g.AddScaleOp().Set(Gf.Vec3d(*half))
    if collision:
        UsdPhysics.CollisionAPI.Apply(g.GetPrim())
    mat = UsdShade.Material.Define(stage, p + "/Material")
    shader = UsdShade.Shader.Define(stage, p + "/Material/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
    return dict(name=name, position=position, half_size=half, color=color, collision=collision)


def main():
    source = ROOT / "assets/models/mechanisms/robodojo_cup_rack/variants/cup_holder_00001/v4"
    out = ROOT / "assets/models/mechanisms/robodojo_cup_rack/variants/fixed_two_hooks/v1"
    stage, model = stage_at(out)
    model.GetReferences().AddReference(os.path.relpath(source / "asset.usd", out), "/Model/moving")
    UsdPhysics.RigidBodyAPI.Apply(model).CreateRigidBodyEnabledAttr(False)
    for name in ["body_floor", *["body_wall" + str(i) for i in range(4)]]:
        stage.OverridePrim("/Model/" + name).SetActive(False)
    # Source convex decomposition differs from the visible surface by fractions
    # of a millimetre. A positive physical rest distance prevents visible sinking
    # while retaining real contact on the unmodified rack meshes.
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.AddAppliedSchema("PhysxCollisionAPI")
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0007)
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(
                0.002
            )
    source_config = yaml.safe_load((source / "parameters.yaml").read_text())["parameters"]
    parts = [p for p in source_config["moving_parts"] if p["name"].startswith("rack_")]
    data = dict(
        asset_id="template/compound",
        parameters=dict(
            parts=parts,
            half_size=[0.074, 0.074, 0.32],
            usd_path="asset.usda",
            collider_contacts=True,
            contact_target=True,
            planning_collision_groups={
                "peg_upper": ["rack_target_peg"],
                "peg_lower": ["rack_lower_neg_x"],
                "peg_side": ["rack_component_04"],
                "peg_opposite": ["rack_component_01"],
                "rack": [
                    p["name"]
                    for p in parts
                    if p["name"]
                    not in [
                        "rack_target_peg",
                        "rack_lower_neg_x",
                        "rack_component_04",
                        "rack_component_01",
                    ]
                ],
            },
        ),
    )
    (out / "parameters.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    meta = json.loads((source / "metadata.json").read_text())
    meta.update(
        source=str(source.relative_to(ROOT)),
        author_script="scripts/build_assets/water_cup_rescue.py",
        adaptation="Original rack geometry and colliders fixed to table; source carrier tray removed. No slider or rigid-body motion.",
        tray_colliders=["rack_component_00"],
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    stage.GetRootLayer().Save()

    source = (
        ROOT
        / "assets/models/containers/rust_pickling_tray/variants/tapered_stackable_fine_grain_blue/v1"
    )
    out = ROOT / "assets/models/containers/rescue_basin/variants/two_dry_plinths/v1"
    stage, model = stage_at(out)
    model.GetReferences().AddReference(os.path.relpath(source / "asset.usd", out))
    parts = yaml.safe_load((source / "parameters.yaml").read_text())["parameters"]["parts"]
    for i, (y, z) in enumerate([(-0.105, 0.014), (0.105, 0.026)]):
        parts.append(
            box(
                stage,
                f"dry_plinth_{i}",
                [-0.04, y, (0.008 + z) / 2],
                [0.065, 0.047, (z - 0.008) / 2],
                [0.88, 0.85, 0.77],
            )
        )
    # Extend the source tray into a real deep basin. All walls retain collision.
    for axis in range(2):
        for sign in [-1, 1]:
            pos = [0, 0, (0.043 + 0.13) / 2]
            half = [0.214, 0.214, (0.13 - 0.043) / 2]
            pos[axis], half[axis] = sign * 0.207, 0.007
            parts.append(
                box(
                    stage,
                    f"deep_wall_{axis}_{int(sign > 0)}",
                    pos,
                    half,
                    [0.72, 0.82, 0.85],
                    opacity=0.20,
                    roughness=0.13,
                )
            )
    # One opaque horizontal mesh avoids coincident alpha surfaces and tiled
    # transparency sorting. Opaque physical plinths occlude the plane until the
    # unchanged water level rises above them. No visual wave exceeds that level.
    water_root = UsdGeom.Xform.Define(stage, "/Model/water_surface")
    water_root.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.009))
    water_mesh = UsdGeom.Mesh.Define(stage, "/Model/water_surface/geometry")
    water_mesh.CreatePointsAttr(
        [(-0.20, -0.20, 0), (0.20, -0.20, 0), (0.20, 0.20, 0), (-0.20, 0.20, 0)]
    )
    water_mesh.CreateFaceVertexCountsAttr([4])
    water_mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    water_mesh.CreateSubdivisionSchemeAttr("none")
    water_mesh.CreateDoubleSidedAttr(True)
    material = UsdShade.Material.Define(stage, "/Model/water_surface/Material")
    shader = UsdShade.Shader.Define(stage, "/Model/water_surface/Material/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.025, 0.22, 0.34))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.28)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.333)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(water_mesh.GetPrim()).Bind(material)
    parts.append(dict(name="water_surface", collision=False))
    # Physical-height reference marks on the inner walls, every 10 mm.
    # The orange marks identify the two dry support top elevations.
    for index, height in enumerate([*np.arange(0.018, 0.129, 0.01), 0.014, 0.026]):
        color = [0.9, 0.37, 0.06] if index >= 12 else [0.08, 0.12, 0.16]
        for side in [-1, 1]:
            parts.append(
                box(
                    stage,
                    f"level_tick_{index}_{int(side > 0)}",
                    [0.1989 * side, -0.16, float(height)],
                    [0.0002, 0.013 if index >= 12 else 0.007, 0.0005],
                    color,
                    False,
                )
            )
    parts.append(
        box(stage, "flow", [0.15, 0, 0.22], [0.004, 0.004, 0.001], [0.10, 0.58, 0.90], False, 0.75)
    )
    stage.GetRootLayer().Save()
    (out / "parameters.yaml").write_text(
        yaml.safe_dump(
            dict(
                asset_id="template/compound",
                parameters=dict(
                    parts=parts,
                    half_size=[0.214, 0.214, 0.13],
                    support_height_m=0.008,
                    usd_path="asset.usda",
                    contact_target=True,
                    collider_contacts=True,
                ),
            ),
            sort_keys=False,
        )
    )
    (out / "metadata.json").write_text(
        json.dumps(
            dict(
                source=str(source.relative_to(ROOT)),
                author_script="scripts/build_assets/water_cup_rescue.py",
                adaptation="Source tray plus transparent collision-bearing deep walls and ivory dry plinths; failure water volumes exclude solid supports.",
                water_visual="Single opaque horizontal mesh with roughness 0.28 at the exact water height; solid supports occlude the surface. No overlapping transparent volume or tiled surface skins. This is a visual water level, not CFD.",
                water_region_local_m=[[-0.20, -0.20, 0.008], [0.20, 0.20, 0.12]],
                plinth_top_m=[0.014, 0.026],
            ),
            indent=2,
        )
    )
    # Source collision surface triangles for exact triangle/box water detection.
    cup = ROOT / "assets/models/containers/robodojo_hook_mug/variants/mug_00004/v2"
    stage = Usd.Stage.Open(str(cup / "asset.usd"))
    cache = UsdGeom.XformCache()
    triangles = []
    root_inv = cache.GetLocalToWorldTransform(stage.GetDefaultPrim()).GetInverse()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        mesh = UsdGeom.Mesh(prim)
        transform = cache.GetLocalToWorldTransform(prim) * root_inv
        points = [list(transform.Transform(Gf.Vec3d(*p))) for p in mesh.GetPointsAttr().Get()]
        indices = list(mesh.GetFaceVertexIndicesAttr().Get())
        offset = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            face = indices[offset : offset + count]
            offset += count
            for i in range(1, count - 1):
                triangles.append([points[face[0]], points[face[i]], points[face[i + 1]]])
    dest = (
        ROOT
        / "assets/models/containers/rescue_basin/variants/two_dry_plinths/v1/mug_collision_triangles.npy"
    )
    np.save(dest, np.asarray(triangles, dtype=np.float64))
    print("Authored fixed rack, basin and", len(triangles), "source collider triangles")


if __name__ == "__main__":
    main()
