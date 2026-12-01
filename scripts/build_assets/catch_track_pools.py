"""Build intact cup, dish, bottle and pen packages for the two task asset pools.

Offline only. RoboDojo USDZ retains authored materials and collision meshes;
YCB GLB visuals use the existing Blender exporter and the supplied convex proxies.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

ROBO_REV = "269457a3b42d8d0ae69898a601f2c1487c2f826e"
YCB_REV = "29be64fdd95b4881f244152ad653058e0a48c28f"


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_bundle(root, folder, stage, family, variant, category, params, provenance, details):
    stage.GetRootLayer().Save()
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    (folder / "metadata.json").write_text(json.dumps(details, indent=2) + "\n")
    identifier = family + "_" + variant + "@1"
    manifest = dict(
        asset_id=identifier[:-2],
        version=1,
        category=category,
        family=family,
        variant=variant,
        units="m_kg_s",
        usd="asset.usd",
        parameters="parameters.yaml",
        provenance=provenance,
        acceptance=dict(functions="not_checked", robot_video="not_checked"),
    )
    _, _, unresolved = UsdUtils.ComputeAllDependencies(str(folder / "asset.usd"))
    manifest["runtime_dependencies"] = sorted(
        p for p in unresolved if p in {"OmniPBR.mdl", "gltf/pbr.mdl"}
    )
    manifest["dependencies"] = sorted(
        str(p.relative_to(folder))
        for p in (folder / "parts").rglob("*")
        if p.is_file() and not p.name.startswith("._")
    )
    manifest["files"] = sorted(
        [
            "asset.json",
            *(
                str(p.relative_to(folder))
                for p in folder.rglob("*")
                if p.is_file() and not p.name.startswith("._")
            ),
        ]
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return identifier, str(folder.relative_to(root / "assets")), category


def make_stage(folder, static):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "parts").mkdir()
    (folder / "designs").mkdir()
    stage = Usd.Stage.Open(Sdf.Layer.CreateNew(str(folder / "asset.usd"), args={"format": "usdc"}))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    body = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(body)
    api = UsdPhysics.RigidBodyAPI.Apply(body)
    if static:
        api.CreateKinematicEnabledAttr(True)
    return stage, body


def finish_physics(stage, body, mass, *, include_hidden=False):
    if mass is not None:
        UsdPhysics.MassAPI.Apply(body).CreateMassAttr(mass)
    material = UsdShade.Material.Define(stage, "/Model/ContactMaterial")
    physical = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physical.CreateStaticFrictionAttr(0.6)
    physical.CreateDynamicFrictionAttr(0.5)
    physical.CreateRestitutionAttr(0)
    colliders = []
    for prim in Usd.PrimRange(body):
        if prim != body:
            for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI):
                if prim.HasAPI(api):
                    prim.RemoveAPI(api)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders.append(str(prim.GetPath()))
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
            for child in prim.GetChildren():
                if child.IsA(UsdGeom.Subset):
                    child.SetActive(False)
    bbox = (
        UsdGeom.BBoxCache(0, ["default", "render"], False, include_hidden)
        .ComputeWorldBound(body)
        .ComputeAlignedRange()
    )
    half = [float(v) for v in bbox.GetSize() / 2]
    params = dict(
        usd_path="asset.usd",
        half_size=half,
        parts=[
            dict(
                name="Source",
                position=list((bbox.GetMin() + bbox.GetMax()) / 2),
                half_size=half,
                color=[0.5, 0.5, 0.5],
                collision=True,
            )
        ],
        physics_material=dict(static_friction=0.6, dynamic_friction=0.5, restitution=0),
    )
    if mass is not None:
        params["mass_kg"] = mass
    return params, colliders


def robodojo(
    root,
    sources,
    path,
    family,
    variant,
    scale,
    *,
    inverted=False,
    static=False,
    floor=None,
    interior=None,
    exact_static_mesh=False,
):
    category = (
        "containers"
        if family in ("tumbler", "bottle", "serving_bowl", "storage_box")
        else "objects"
    )
    folder = root / "assets/models" / category / family / "variants" / variant / "v1"
    stage, body = make_stage(folder, static)
    src = sources / path
    shutil.copy2(src / "object.usdz", folder / "parts/source.usdz")
    shutil.copy2(src / "metadata.json", folder / "designs/metadata.json")
    shutil.copy2(sources / "LICENSE-RoboDojo.txt", folder / "designs/LICENSE.txt")
    metadata = json.loads((src / "metadata.json").read_text())
    original = Usd.Stage.Open(str(src / "object.usdz"))
    box = (
        UsdGeom.BBoxCache(0, ["default", "render"])
        .ComputeWorldBound(original.GetDefaultPrim())
        .ComputeAlignedRange()
    )
    lo, hi = box.GetMin(), box.GetMax()
    center = (lo + hi) / 2
    s = np.full(3, scale) if np.isscalar(scale) else np.array(scale)
    signed = s * np.array([1, -1, -1] if inverted else [1, 1, 1])
    matrix = Gf.Matrix4d().SetScale(Gf.Vec3d(*map(float, signed)))
    shift = -np.array(center) * signed
    if inverted:
        shift[2] = hi[2] * s[2]
    elif static:
        shift[2] = -lo[2] * s[2]
    matrix.SetTranslateOnly(Gf.Vec3d(*map(float, shift)))
    source = UsdGeom.Xform.Define(stage, "/Model/Source").GetPrim()
    source.GetReferences().AddReference("parts/source.usdz")
    UsdGeom.Xformable(source).MakeMatrixXform().Set(matrix)
    raw_mass = metadata.get("physics", {}).get("mass", 0.03)
    mass = None if static else float(raw_mass * np.prod(s))
    params, colliders = finish_physics(stage, body, mass)
    if exact_static_mesh:
        if not static:
            raise ValueError("exact source triangle collision requires a static package")
        for prim in Usd.PrimRange(body):
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI(prim).CreateApproximationAttr("none")
    if inverted:
        params.update(
            grasp_local_offset_m=[0, 0, 2 * params["half_size"][2] + 0.014],
            thin_attachment_radius_m=0.008,
        )
    elif static:
        params.update(
            contact_target=True,
            support_height_m=float((floor - lo[2]) * s[2]),
            interior_half_size=list(interior),
        )
    else:
        params["grasp_offset_m"] = max(0.035, params["half_size"][2] + 0.016)
    url = f"https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/{ROBO_REV}/Assets/Object/RoboDojo/{path}"
    (folder / "designs/NOTICE.txt").write_text(
        f"# Source\n\nRoboDojo-Benchmark/RoboDojo, {url}\n\nThe dataset card declares Apache-2.0. The complete original model, textures and authored collision meshes are retained in parts/source.usdz.\n"
    )
    provenance = dict(
        sources=[
            dict(
                source="RoboDojo",
                path=path,
                url=url,
                dataset_revision=ROBO_REV,
                sha256=hash_file(src / "object.usdz"),
            )
        ],
        license="Apache-2.0; see designs/NOTICE.txt and upstream metadata",
        adaptation="Complete source geometry and native colliders transformed together; source mass scaled by volume; existing task contact material.",
    )
    details = dict(
        geometry=dict(
            source_bbox_m=[list(lo), list(hi)], scale_xyz=list(map(float, s)), inverted=inverted
        ),
        physics=dict(colliders=colliders),
        function=dict(inner_floor_source_z_m=floor, interior_half_size_m=interior),
    )
    return write_bundle(root, folder, stage, family, variant, category, params, provenance, details)


def ycb(root, sources, converted, label, family, variant, scale, *, inverted):
    import trimesh

    folder = root / "assets/models/containers" / family / "variants" / variant / "v1"
    stage, body = make_stage(folder, False)
    src = sources / "YCB" / label
    shutil.copy2(sources / "LICENSE-YCB.txt", folder / "designs/LICENSE.txt")
    shutil.copytree(
        converted / "YCB" / label,
        folder / "parts/visual",
        ignore=shutil.ignore_patterns("*.log", "*.json"),
    )
    raw_scene = trimesh.load(src / "textured.glb", force="scene")
    collisions = trimesh.load(src / "collision.glb", force="scene")
    lo = np.minimum(raw_scene.bounds[0], collisions.bounds[0])
    hi = np.maximum(raw_scene.bounds[1], collisions.bounds[1])
    center = (lo + hi) / 2
    signed = np.array([scale, -scale, -scale]) if inverted else np.full(3, scale)
    shift = -center * signed
    if inverted:
        shift[2] = hi[2] * scale
    matrix = Gf.Matrix4d().SetScale(Gf.Vec3d(*map(float, signed)))
    matrix.SetTranslateOnly(Gf.Vec3d(*map(float, shift)))
    UsdGeom.Xform.Define(stage, "/Model/Source")
    visual = UsdGeom.Xform.Define(stage, "/Model/Source/Visual").GetPrim()
    visual.GetReferences().AddReference("parts/visual/source.usdc")
    # Habitat YCB GLBs store Z-up mesh data. Blender applies the glTF Y-up
    # convention; undo that axis conversion before the package alignment.
    correction = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), -90))
    UsdGeom.Xformable(visual).MakeMatrixXform().Set(correction * matrix)
    for index, mesh in enumerate(collisions.dump()):
        prim = UsdGeom.Mesh.Define(stage, f"/Model/Source/Collision/Hull_{index + 1:02d}")
        prim.CreatePointsAttr((np.asarray(mesh.vertices) * signed + shift).tolist())
        prim.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
        prim.CreateFaceVertexIndicesAttr(mesh.faces.reshape(-1).tolist())
        prim.CreateSubdivisionSchemeAttr("none")
        prim.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(prim.GetPrim()).CreateApproximationAttr("convexHull")
    mass = float(0.04 * scale**3)
    params, colliders = finish_physics(stage, body, mass, include_hidden=True)
    if inverted:
        params.update(
            grasp_local_offset_m=[0, 0, 2 * params["half_size"][2] + 0.014],
            thin_attachment_radius_m=0.008,
        )
    else:
        params["grasp_offset_m"] = max(0.035, params["half_size"][2] + 0.016)
    url = f"https://huggingface.co/datasets/ai-habitat/ycb/tree/{YCB_REV}/meshes/{label}"
    collision_url = (
        f"https://huggingface.co/datasets/ai-habitat/ycb/tree/{YCB_REV}/collision_meshes"
    )
    (folder / "designs/NOTICE.txt").write_text(
        f"# Source\n\nYCB, distributed by the Habitat team: {url}\n\nSource visual GLB and original convex collision proxies ({collision_url}) come from ai-habitat/ycb at revision {YCB_REV}; the dataset card declares CC-BY-4.0. Attribution: YCB authors and the Habitat team. Source files are preserved in the external source archive.\n"
    )
    provenance = dict(
        sources=[
            dict(
                source="YCB / ai-habitat",
                url=url,
                dataset_revision=YCB_REV,
                visual_sha256=hash_file(src / "textured.glb"),
                collision_sha256=hash_file(src / "collision.glb"),
            )
        ],
        license="CC-BY-4.0; see designs/NOTICE.txt",
        adaptation="Original UV/materials exported with the existing Blender helper; supplied convex collision proxies retained; rigid axis correction and uniform scale. No synthetic grasp block or filled cavity.",
        mass_note="Estimated 40 g before volume scaling; no source mass measurement is supplied in this GLB distribution.",
    )
    return write_bundle(
        root,
        folder,
        stage,
        family,
        variant,
        "containers",
        params,
        provenance,
        dict(
            geometry=dict(
                source_bbox_m=[lo.tolist(), hi.tolist()], uniform_scale=scale, inverted=inverted
            ),
            physics=dict(colliders=colliders, supplied_convex_hulls=len(colliders)),
        ),
    )


def abc_tray(root, source_folder, license_file):
    family, variant, category = "storage_box", "plastic_recovery", "containers"
    folder = root / "assets/models" / category / family / "variants" / variant / "v1"
    stage, body = make_stage(folder, True)
    shutil.copy2(source_folder / "asset.usd", folder / "parts/source.usd")
    original = Usd.Stage.Open(str(source_folder / "asset.usd"))
    box = (
        UsdGeom.BBoxCache(0, ["default", "render"], False, True)
        .ComputeWorldBound(original.GetDefaultPrim())
        .ComputeAlignedRange()
    )
    lo, hi = box.GetMin(), box.GetMax()
    size = hi - lo
    scale = Gf.Vec3d(0.38 / size[0], 0.30 / size[1], 1)
    center = (lo + hi) / 2
    matrix = Gf.Matrix4d().SetScale(scale)
    matrix.SetTranslateOnly(Gf.Vec3d(-center[0] * scale[0], -center[1] * scale[1], -lo[2]))
    source = UsdGeom.Xform.Define(stage, "/Model/Source").GetPrim()
    source.GetReferences().AddReference("parts/source.usd")
    UsdGeom.Xformable(source).MakeMatrixXform().Set(matrix)
    params, colliders = finish_physics(stage, body, None, include_hidden=True)
    original_params = yaml.safe_load((source_folder / "parameters.yaml").read_text())["parameters"]
    params.update(
        contact_target=True,
        support_height_m=float(original_params["support_height_m"] - lo[2]),
        interior_half_size=[0.17, 0.12, 0.020],
    )
    original_manifest = json.loads((source_folder / "asset.json").read_text())
    attribution = original_manifest["provenance"]
    shutil.copy2(license_file, folder / "designs/LICENSE.txt")
    (folder / "designs/NOTICE.txt").write_text(
        "# Source\n\nABC plastic tray. Creator: Aullwen. CC BY 4.0. Source: "
        + attribution["source"]
        + "\n\nReuse of the existing packaged ABC model; complete source visual mesh and all 19 convex collision pieces retained. XY size adaptation only; original height and contact material retained.\n"
    )
    provenance = dict(
        sources=[
            dict(
                source="ABC",
                url=attribution["source"],
                creator="Aullwen",
                sha256=hash_file(source_folder / "asset.usd"),
            )
        ],
        license="CC-BY-4.0; see designs/LICENSE.txt and NOTICE.txt",
        adaptation="Complete source visual and original 19 convex pieces scaled together in XY, aligned to the table and made a static named contact target. No new collision decomposition.",
    )
    return write_bundle(
        root,
        folder,
        stage,
        family,
        variant,
        category,
        params,
        provenance,
        dict(
            geometry=dict(source_bbox_m=[list(lo), list(hi)], scale_xyz=list(scale)),
            physics=dict(colliders=colliders),
            original_provenance=attribution,
        ),
    )


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--sources", required=True, type=Path)
    p.add_argument("--converted", required=True, type=Path)
    p.add_argument("--abc-tray", required=True, type=Path)
    a = p.parse_args()
    entries = []

    def add(*args, **kw):
        entries.append(robodojo(a.root, a.sources, *args, **kw))

    add("Rigid/cup/00007", "tumbler", "ribbed_inverted", 0.85, inverted=True)
    add("Rigid/cup/00001", "tumbler", "faceted_compact", 0.65)
    for label, variant, scale in [
        ("065-a_cups", "tapered_small_inverted", 1.22),
        ("065-e_cups", "tapered_large_inverted", 0.85),
    ]:
        entries.append(
            ycb(a.root, a.sources, a.converted, label, "tumbler", variant, scale, inverted=True)
        )
    entries.append(
        ycb(
            a.root,
            a.sources,
            a.converted,
            "065-a_cups",
            "tumbler",
            "tapered_compact",
            0.80,
            inverted=False,
        )
    )
    add("Rigid/bottle/00000", "bottle", "tall_neck_compact", 0.4)
    for number, variant, height in [
        ("00000", "capped_low", 0.0197),
        ("00004", "clip_low", 0.0213),
        ("00011", "marker_low", 0.0164),
    ]:
        add("Rigid/pen/" + number, "pen", variant, 0.0085 / height)
    add(
        "Rigid/bowl/00001",
        "serving_bowl",
        "deep_round",
        1.0,
        static=True,
        floor=-0.023618951597350064,
        interior=[0.033, 0.033, 0.050],
    )
    add(
        "Rigid/bowl/00003",
        "serving_bowl",
        "plain_round",
        1.0,
        static=True,
        floor=-0.019581813610864376,
        interior=[0.043, 0.043, 0.045],
    )
    add(
        "Rigid/plate/00002",
        "serving_bowl",
        "shallow_round",
        1.1,
        static=True,
        floor=-0.010111188451407807,
        interior=[0.045, 0.045, 0.027],
    )
    add(
        "Rigid/box/00000",
        "storage_box",
        "open_rectangular",
        [0.38 / 0.17, 0.250 / 0.18596364, 0.055 / 0.1818178],
        static=True,
        floor=0.003110478864982724,
        interior=[0.165, 0.115, 0.050],
        exact_static_mesh=True,
    )
    entries.append(abc_tray(a.root, a.abc_tray, a.sources / "LICENSE-YCB.txt"))
    folder = a.root / "assets/catalog/warehouse"
    registry = json.loads((folder / "registry.json").read_text())
    manufactured = yaml.safe_load((folder / "manufactured_assets.yaml").read_text())
    for identifier, bundle, category in entries:
        registry["assets"][identifier] = dict(bundle=bundle, category=category, version=1)
        manufactured["assets"][identifier] = dict(asset=identifier, bundle=bundle)
    (folder / "registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    (folder / "manufactured_assets.yaml").write_text(yaml.safe_dump(manufactured, sort_keys=False))
    print(json.dumps(entries, indent=2))


if __name__ == "__main__":
    main()
