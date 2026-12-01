"""Build cup, coaster, turntable and recovery-box candidates; preserve source assets."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

from rbench.env.scene.assets import AssetLibrary
from scripts.build_assets.package import register


def finish(stage, path, color):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def manifest(folder, value):
    designs = folder / "designs"
    designs.mkdir(exist_ok=True)
    # These helpers only author Apache-2.0 source derivatives or original meshes.
    shutil.copy2(Path(__file__).resolve().parents[2] / "LICENSE", designs / "LICENSE.txt")
    value.setdefault("provenance", {})["license"] = (
        "Apache-2.0; see designs/LICENSE.txt and source notices"
    )
    _, _, unresolved = UsdUtils.ComputeAllDependencies(str(folder / "asset.usd"))
    value["runtime_dependencies"] = sorted(
        path for path in unresolved if path in {"OmniPBR.mdl", "gltf/pbr.mdl"}
    )
    value["files"] = sorted(
        {
            "asset.json",
            *(
                str(p.relative_to(folder))
                for p in folder.rglob("*")
                if p.is_file() and not p.name.startswith("._")
            ),
        }
    )
    (folder / "asset.json").write_text(json.dumps(value, indent=2) + "\n")


def plain_cup(root, source_name, variant, color):
    family = root / "assets/models/containers/search_cup/variants"
    source, target = family / source_name / "v2", family / variant / "v1"
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("._*"))
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    surface = finish(stage, "/Model/PlainFinish", color)
    UsdShade.MaterialBindingAPI.Apply(stage.GetDefaultPrim()).Bind(
        surface, UsdShade.Tokens.strongerThanDescendants
    )
    stage.GetRootLayer().Save()
    meta = json.loads((target / "asset.json").read_text())
    meta.update(asset_id="search_cup_" + variant, version=1, variant=variant)
    meta["provenance"]["adaptation"] += (
        " Plain opaque finish replaces picture and normal-map appearance; source geometry, cavity, collision, mass and contact material are unchanged."
    )
    meta["acceptance"] = dict(
        collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
    )
    metadata = json.loads((target / "metadata.json").read_text())
    metadata["visual"]["attributes"]["variant"] = variant
    metadata["visual"]["upstream_materials"] = "overridden by opaque plain finish; source retained"
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest(target, meta)
    register_bundle(root, target)


def low_disc(root):
    folder = root / "assets/models/objects/low_disc/variants/bevelled_copper/v1"
    folder.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
    body = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(body)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.MassAPI.Apply(body).CreateMassAttr(0.03)
    # A single closed 36 mm disc, 8 mm tall, with a 1 mm edge bevel.
    profile = np.array(
        [[0, -0.004], [0.017, -0.004], [0.018, -0.003], [0.018, 0.003], [0.017, 0.004], [0, 0.004]]
    )
    shape = trimesh.creation.revolve(profile, sections=64)
    mesh = UsdGeom.Mesh.Define(stage, "/Model/Disc")
    mesh.CreatePointsAttr(shape.vertices.tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(shape.faces))
    mesh.CreateFaceVertexIndicesAttr(shape.faces.ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*shape.bounds[0]), Gf.Vec3f(*shape.bounds[1])])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        finish(stage, "/Model/Finish", [0.45, 0.22, 0.09])
    )
    stage.GetRootLayer().Save()
    params = dict(
        usd_path="asset.usd",
        half_size=[0.018, 0.018, 0.004],
        mass_kg=0.03,
        grasp_offset_m=0.015,
        contact_target=True,
        physics_material=dict(static_friction=0.6, dynamic_friction=0.5, restitution=0),
        parts=[
            dict(
                name="disc",
                half_size=[0.018, 0.018, 0.004],
                position=[0, 0, 0],
                color=[0.45, 0.22, 0.09],
                shape="cylinder",
            )
        ],
    )
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    manifest(
        folder,
        dict(
            asset_id="low_disc_bevelled_copper",
            version=1,
            category="objects",
            family="low_disc",
            variant="bevelled_copper",
            usd="asset.usd",
            parameters="parameters.yaml",
            units="m_kg_s",
            provenance=dict(
                source="Original functional mesh",
                license="Apache-2.0",
                authoring="scripts/build_assets/selective_search_assets.py",
            ),
            acceptance=dict(functions="not_checked", robot_video="not_checked"),
        ),
    )


def round_coaster(root):
    """Make a single continuous cup coaster, with the existing pad's support height and friction."""
    folder = root / "assets/models/containers/cup_coaster/variants/cork_round/v1"
    folder.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
    body = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(body)
    UsdPhysics.RigidBodyAPI.Apply(body).CreateKinematicEnabledAttr(True)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    profile = np.array(
        [[0, 0], [0.064, 0], [0.065, 0.001], [0.065, 0.003], [0.064, 0.004], [0, 0.004]]
    )
    shape = trimesh.creation.revolve(profile, sections=128)
    mesh = UsdGeom.Mesh.Define(stage, "/Model/Coaster")
    mesh.CreatePointsAttr(shape.vertices.tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(shape.faces))
    mesh.CreateFaceVertexIndicesAttr(shape.faces.ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*shape.bounds[0]), Gf.Vec3f(*shape.bounds[1])])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    material = finish(stage, "/Model/Cork", [0.43, 0.29, 0.15])
    UsdShade.Shader(stage.GetPrimAtPath("/Model/Cork/Surface")).GetInput("roughness").Set(0.85)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(1.0)
    physics.CreateDynamicFrictionAttr(1.0)
    physics.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material, materialPurpose="physics")
    stage.GetRootLayer().Save()
    params = dict(
        usd_path="asset.usd",
        half_size=[0.065, 0.065, 0.002],
        support_height_m=0.004,
        contact_target=True,
        parts=[
            dict(
                name="Coaster",
                position=[0, 0, 0.002],
                half_size=[0.065, 0.065, 0.002],
                color=[0.43, 0.29, 0.15],
                collision=True,
            )
        ],
        physics_material=dict(static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
    )
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    manifest(
        folder,
        dict(
            asset_id="cup_coaster_cork_round",
            version=1,
            category="containers",
            family="cup_coaster",
            variant="cork_round",
            usd="asset.usd",
            parameters="parameters.yaml",
            units="m_kg_s",
            provenance=dict(
                source="Original continuous functional mesh",
                authoring="scripts/build_assets/selective_search_assets.py",
                license="Apache-2.0",
                note="Single beveled mesh; plain cork-colored finish, no scanned texture or upstream source claim. Existing 4 mm support height and contact friction retained.",
            ),
            acceptance=dict(functions="not_checked", robot_video="not_checked"),
        ),
    )
    register_bundle(root, folder)


def register_bundle(root, folder):
    """Keep the library registry and manufactured selector consistent."""
    metadata = json.loads((folder / "asset.json").read_text())
    relative = folder.relative_to(root / "assets").as_posix()
    key = register(AssetLibrary(root / "assets"), relative, metadata)
    path = root / "assets/catalog/warehouse/manufactured_assets.yaml"
    value = yaml.safe_load(path.read_text())
    value["assets"][key] = dict(asset=key, bundle=relative)
    path.write_text(yaml.safe_dump(value, sort_keys=False))


def continuous_turntable(root):
    family = root / "assets/models/mechanisms/turntable/variants/continuous"
    target = family / "v3"
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(family / "v2", target, ignore=shutil.ignore_patterns("._*"))
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/Model/hinge"))
    joint.CreateLowerLimitAttr(float("-inf"))
    joint.CreateUpperLimitAttr(float("inf"))
    stage.GetRootLayer().Save()
    meta = json.loads((target / "asset.json").read_text())
    meta["version"] = 3
    meta["provenance"]["adaptation"] = (
        "Unbounded passive revolute joint; geometry, collision, contact material and drive unchanged."
    )
    meta["acceptance"] = dict(
        collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
    )
    metadata = json.loads((target / "metadata.json").read_text())
    metadata["physics"]["rotation"] = (
        "Continuous. USD joint limits are infinite; finite recipe bounds are retained for the existing position-command adapter, which this passive torque-driven task does not use."
    )
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest(target, meta)
    register_bundle(root, target)


def wide_storage_box(root):
    family = root / "assets/models/containers/storage_box/variants"
    source, target = family / "robodojo_white_large/v2", family / "wide_white/v1"
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("._*"))
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    shape = UsdGeom.Xformable(stage.GetPrimAtPath("/Model/Source"))
    transform = shape.GetLocalTransformation() * Gf.Matrix4d().SetScale(Gf.Vec3d(1.4, 1.4, 1))
    shape.MakeMatrixXform().Set(transform)
    stage.GetRootLayer().Save()

    def expand(vector):
        return [vector[0] * 1.4, vector[1] * 1.4, vector[2]]

    recipe = yaml.safe_load((target / "parameters.yaml").read_text())
    params = recipe["parameters"]
    for key in ("half_size", "interior_half_size"):
        params[key] = expand(params[key])
    for part in params["parts"]:
        part["half_size"] = expand(part["half_size"])
        part["position"] = expand(part["position"])
    (target / "parameters.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    meta = json.loads((target / "asset.json").read_text())
    meta.update(asset_id="storage_box_wide_white", version=1, variant="wide_white")
    meta["provenance"]["adaptation"] += (
        " Expand the complete visual and collision assembly by 1.4 in XY; height and contact material remain unchanged."
    )
    meta["acceptance"] = dict(functions="not_checked", robot_video="not_checked")
    metadata = json.loads((target / "metadata.json").read_text())
    metadata["visual"]["attributes"]["variant"] = "wide_white"
    metadata["geometry"]["bbox_m"] = [expand(v) for v in metadata["geometry"]["bbox_m"]]
    metadata["passive"]["functional"]["interior"]["half_size_m"] = expand(
        metadata["passive"]["functional"]["interior"]["half_size_m"]
    )
    metadata["native_probe"]["scope"] = (
        "Original source evidence only; not validation of the wider package."
    )
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest(target, meta)
    register_bundle(root, target)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--only-coaster", action="store_true")
    parser.add_argument(
        "--include-historical",
        action="store_true",
        help="Also recreate retired plain cups and the low disc",
    )
    args = parser.parse_args()
    if args.only_coaster:
        round_coaster(args.root)
        return
    if args.include_historical:
        plain_cup(args.root, "robodojo_00006", "plain_blue", [0.10, 0.32, 0.56])
        plain_cup(args.root, "robodojo_00007", "plain_cream", [0.78, 0.72, 0.57])
        low_disc(args.root)
    continuous_turntable(args.root)
    wide_storage_box(args.root)
    round_coaster(args.root)


if __name__ == "__main__":
    main()
