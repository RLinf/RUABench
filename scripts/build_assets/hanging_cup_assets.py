"""Author Task 49 source-derived mug and rack variants; preserve upstream packages."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import trimesh
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils
from scipy.spatial import ConvexHull, QhullError

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author as author_mechanism

ROOT = Path(__file__).resolve().parents[2]
INTAKE = ROOT / "outputs/task49-intake/source"
REVISION = "35efbc7dedfdbeeb6e95fb749bd885d73d483e41"
MODELS = {
    "M01": "mug_00004",
    "M02": "mug_00002",
    "M04": "mug_00010",
    "H01": "cup_holder_00000",
    "H02": "cup_holder_00001",
}
SHA256 = {
    "M01": "c3958e636da2af31932b1d8616ea3e7c9a2fcdc4acbfab007326dd9e72b1f050",
    "M02": "902852aeb65d6d99beb3273192a83fb97d59bb2190d5abed6c9f8af9fc3839ef",
    "M04": "ae6aecc64d552548bc93bebebfbe554dd08742169d14f31469d93c617f8e307c",
    "H01": "8a5aab5c880d741c34030104e3f52ebf0fd68e4680d286f973b5cb6654f1e77c",
    "H02": "fdb08a057fccefa627f8e896b94ac616c3b747236d1eebef94bf15e2901764b5",
}


def points_in_world(stage):
    cache = UsdGeom.XformCache()
    meshes = [
        UsdGeom.Mesh(p)
        for p in stage.Traverse()
        if p.IsA(UsdGeom.Mesh) and "/visual/" in str(p.GetPath())
    ]
    if not meshes:
        raise ValueError("source has no visual mesh")
    mesh = max(meshes, key=lambda m: len(m.GetPointsAttr().Get()))
    m = np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim()))
    p = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    return np.c_[p, np.ones(len(p))].dot(m)[:, :3]


def convex_parts(points, category):
    """Small spatial sectors keep cavities open; every source vertex is retained."""
    low, high = points.min(0), points.max(0)
    body_right = low[0] + (high[1] - low[1])
    center = np.array([low[0] + (high[1] - low[1]) / 2, (low[1] + high[1]) / 2])
    zbin = np.minimum((points[:, 2] / max(high[2], 1e-6) * 6).astype(int), 5)
    angle = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    abin = np.minimum(((angle + np.pi) / (2 * np.pi) * 24).astype(int), 23)
    groups = {}
    for i, point in enumerate(points):
        if category == "mug" and point[0] > body_right + 0.0005:
            key = ("handle", int((point[0] - body_right) / 0.006), int(point[2] / 0.006))
        else:
            key = ("body", int(abin[i]), int(zbin[i]))
        groups.setdefault(key, []).append(i)
    valid, pending = [], []
    for key, ids in groups.items():
        p = points[ids]
        try:
            h = ConvexHull(p)
            if h.volume < 1e-13:
                raise ValueError("negligible volume")
            valid.append([key, np.array(ids), h])
        except (QhullError, ValueError):
            pending.append((key, np.array(ids)))
    for key, ids in pending:
        choices = [v for v in valid if v[0][0] == key[0]]
        if not choices:
            raise ValueError(f"no 3D collider for region {key[0]}")
        nearest = min(
            choices, key=lambda v: np.linalg.norm(points[v[1]].mean(0) - points[ids].mean(0))
        )
        nearest[1] = np.r_[nearest[1], ids]
        nearest[2] = ConvexHull(points[nearest[1]])
    result = []
    counts = {"body": 0, "handle": 0}
    for key, ids, _ in valid:
        h = ConvexHull(points[ids])
        p = points[ids][h.vertices]
        h = ConvexHull(p)
        name = f"{key[0]}_{counts[key[0]]:03d}"
        counts[key[0]] += 1
        faces = h.simplices.copy()
        for j, face in enumerate(faces):
            a, b, c = p[face]
            if np.dot(np.cross(b - a, c - a), h.equations[j, :3]) < 0:
                faces[j] = face[[0, 2, 1]]
        result.append((name, p, faces))
    return result


def make_visual(source, output, archive):
    source_stage = Usd.Stage.Open(str(source))
    stage = Usd.Stage.Open(source_stage.Flatten())
    root = stage.GetDefaultPrim()
    root_path = str(root.GetPath())
    for p in list(stage.Traverse()):
        for attr in p.GetAttributes():
            if attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                original = source_stage.GetPrimAtPath(p.GetPath()).GetAttribute(attr.GetName())
                asset = original.Get() if original else attr.Get()
                if asset and asset.resolvedPath and "[" in asset.resolvedPath:
                    member = asset.resolvedPath.split("[", 1)[1]
                    attr.Set(Sdf.AssetPath(os.path.relpath(archive, output.parent) + "[" + member))
            if attr.GetName().startswith(("physics:", "physx", "physxRigidBody:")):
                p.RemoveProperty(attr.GetName())
        p.SetMetadata(
            "apiSchemas",
            Sdf.TokenListOp.CreateExplicit(
                [x for x in p.GetAppliedSchemas() if not x.startswith(("Physics", "Physx"))]
            ),
        )
    # A clean visual subtree prevents hidden source colliders/mass from contributing.
    for p in list(root.GetChildren()):
        if p.GetName() == "collision":
            stage.RemovePrim(p.GetPath())
    for p in list(stage.GetPseudoRoot().GetChildren()):
        if str(p.GetPath()) != root_path:
            stage.RemovePrim(p.GetPath())
    stage.GetRootLayer().Export(str(output))


def source_folder(code, family):
    name = MODELS[code]
    source = INTAKE / name
    if not source.exists():
        source = family / "designs" / name
    archive = source / "object.usdz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256[code]:
        raise ValueError(f"upstream archive hash mismatch: {code}")
    design = family / "designs" / name
    design.mkdir(parents=True, exist_ok=True)
    for p in source.iterdir():
        if p.is_file() and p.resolve() != (design / p.name).resolve():
            shutil.copy2(p, design / p.name)
    relative = ("Rigid/mug/" if code.startswith("M") else "Geometry/cup_holder/") + name.rsplit(
        "_", 1
    )[1]
    provenance = {
        "source_id": relative,
        "source_revision": REVISION,
        "source_url": f"https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/{REVISION}/Assets/Object/RoboDojo/{relative}",
        "source_archive_sha256": SHA256[code],
        "license_declared": "Apache-2.0",
        "scale_xyz": [1, 1, 1],
    }
    (design / "source.json").write_text(json.dumps(provenance, indent=2))
    return design, provenance


def add_hull(stage, parent, name, vertices, faces, material, *, direct=False):
    location = parent + "/" + name
    if not direct:
        UsdGeom.Xform.Define(stage, location)
    mesh = UsdGeom.Mesh.Define(stage, location if direct else location + "/geometry")
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in vertices])
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(np.asarray(faces).ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    mesh.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
    mesh.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(
        0.00025
    )
    mesh.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material, materialPurpose="physics")
    lo, hi = vertices.min(0), vertices.max(0)
    return dict(
        name=name,
        half_size=np.maximum((hi - lo) / 2, 1e-6).tolist(),
        position=((hi + lo) / 2).tolist(),
        color=[0.5, 0.5, 0.5],
        collision=True,
        visible=False,
    )


def hull_data(vertices):
    hull = ConvexHull(vertices)
    p = vertices[hull.vertices]
    hull = ConvexHull(p)
    faces = hull.simplices.copy()
    for j, face in enumerate(faces):
        a, b, c = p[face]
        if np.dot(np.cross(b - a, c - a), hull.equations[j, :3]) < 0:
            faces[j] = face[[0, 2, 1]]
    return p, faces


def physics_material(stage, parent, friction):
    mat = UsdShade.Material.Define(stage, parent + "/PhysicsMaterial")
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction)
    api.CreateRestitutionAttr(0.0)
    return mat


def mesh_source(archive):
    stage = Usd.Stage.Open(str(archive))
    meshes = [
        UsdGeom.Mesh(p)
        for p in stage.Traverse()
        if p.IsA(UsdGeom.Mesh) and "collision" not in str(p.GetPath())
    ]
    mesh = max(meshes, key=lambda m: len(m.GetPointsAttr().Get()))
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    pts = np.c_[pts, np.ones(len(pts))].dot(matrix)[:, :3]
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    return trimesh.Trimesh(pts, faces, process=True)


def clean_visual(archive, output):
    make_visual(archive, output, archive)
    stage = Usd.Stage.Open(str(output))
    # Use source base colour and UVs in a portable PreviewSurface for MDL assets.
    for p in list(stage.Traverse()):
        if not p or not p.IsA(UsdShade.Material):
            continue
        originals = [
            UsdShade.Shader(c)
            for c in p.GetChildren()
            if c.IsA(UsdShade.Shader) and c.GetAttribute("inputs:base_color_factor")
        ]
        if not originals:
            continue
        original = originals[0]
        surface = UsdShade.Shader.Define(stage, p.GetPath().AppendChild("SourcePreviewSurface"))
        surface.CreateIdAttr("UsdPreviewSurface")
        colour = original.GetInput("base_color_factor").Get() or Gf.Vec3f(1)
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(colour)
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
            float(original.GetInput("roughness_factor").Get() or 0.5)
        )
        connection = original.GetInput("base_color_texture").GetConnectedSource()
        if connection:
            tex = UsdShade.Shader(connection[0].GetPrim())
            asset = tex.GetInput("texture").Get()
            uv = UsdShade.Shader.Define(stage, p.GetPath().AppendChild("SourceUv"))
            uv.CreateIdAttr("UsdPrimvarReader_float2")
            uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            shader = UsdShade.Shader.Define(stage, p.GetPath().AppendChild("SourceTexture"))
            shader.CreateIdAttr("UsdUVTexture")
            shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(asset)
            shader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            shader.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                uv.ConnectableAPI(), "result"
            )
            shader.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*list(colour), 1))
            surface.GetInput("diffuseColor").ConnectToSource(shader.ConnectableAPI(), "rgb")
        material = UsdShade.Material(p)
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        for prop in list(p.GetProperties()):
            if prop.GetName().startswith("outputs:mdl:"):
                p.RemoveProperty(prop.GetName())
        for child in originals:
            stage.RemovePrim(child.GetPath())
    for prim in list(stage.Traverse()):
        if not prim or not prim.IsA(UsdShade.Shader):
            continue
        if any(
            a.GetTypeName() == Sdf.ValueTypeNames.Asset
            and a.Get()
            and str(a.Get().path).endswith(".mdl")
            for a in prim.GetAttributes()
        ):
            stage.RemovePrim(prim.GetPath())
    stage.GetRootLayer().Save()


def write_bundle(folder, parameters, role, kind, meta, provenance, dependencies):
    recipe = {"asset_id": "template/" + kind, "parameters": {**parameters, "usd_path": "asset.usd"}}
    (folder / "parameters.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
    (folder / "asset.json").write_text(
        json.dumps(
            {
                "schema": "rbench.asset.v2",
                "asset_id": "robodojo_" + MODELS[meta["review_id"]] + "_task49",
                "category": "containers" if kind == "compound" else "mechanisms",
                "version": 1,
                "units": "m_kg_s",
                "usd": "asset.usd",
                "parameters": "parameters.yaml",
                "files": ["asset.usd", "visual.usdc", "parameters.yaml", "metadata.json"],
                "recipe": {"kind": kind, "role": role, "parameters": recipe["parameters"]},
                "provenance": provenance,
                "dependencies": dependencies,
            },
            indent=2,
        )
    )
    _, _, missing = UsdUtils.ComputeAllDependencies(str(folder / "asset.usd"))
    meta["missing_dependencies"] = [str(p) for p in missing]
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
    if missing:
        raise ValueError(f"Missing source dependency: {missing}")
    print(meta["review_id"], "authored", meta["collider_count"], "colliders", flush=True)
    return {**meta, "parameters_path": str((folder / "parameters.yaml").relative_to(ROOT))}


def mug(code):
    name = MODELS[code]
    family = ROOT / "assets/models/containers/robodojo_hook_mug"
    design, provenance = source_folder(code, family)
    folder = family / "variants" / name / "v1"
    folder.mkdir(parents=True, exist_ok=True)
    archive = design / "object.usdz"
    meta = json.loads((design / "metadata.json").read_text())
    mesh = mesh_source(archive)
    low, high = mesh.bounds
    shift = np.array([0.0, 0.0, -low[2]])
    points = np.asarray(mesh.vertices) + shift
    polygons = convex_parts(points, "mug")
    cut = mesh.section(plane_origin=[0, 0, 0], plane_normal=[0, 1, 0])
    curves = sorted(cut.discrete, key=lambda a: np.ptp(a[:, 0]) * np.ptp(a[:, 2]), reverse=True)
    hole = curves[1] + shift
    stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    root = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass = float(meta["physics"]["mass"])
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(mass)
    root.GetPrim().AddAppliedSchema("PhysxRigidBodyAPI")
    root.GetPrim().CreateAttribute(
        "physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int
    ).Set(32)
    clean_visual(archive, folder / "visual.usdc")
    visual = UsdGeom.Xform.Define(stage, "/Model/visual")
    visual.GetPrim().GetReferences().AddReference("visual.usdc")
    visual.AddTranslateOp(opSuffix="source_floor").Set(Gf.Vec3d(*shift))
    material = physics_material(stage, "/Model", float(meta["physics"].get("friction", 0.5)))
    parts = [
        add_hull(stage, "/Model", name, vertices, faces, material)
        for name, vertices, faces in polygons
    ]
    body_x = float(low[0] + (high[1] - low[1]) / 2)
    grip = [body_x, 0.0, float((high[2] - low[2]) * 0.62)]
    params = {
        "parts": parts,
        "half_size": [
            float(max(abs(low[0]), abs(high[0]))),
            float(max(abs(low[1]), abs(high[1]))),
            float(high[2] - low[2]),
        ],
        "mass_kg": mass,
        "grasp_local_offset_m": grip,
        "grasp_offset_m": grip[2],
        "robot_contact": True,
        "collider_contacts": True,
        "solver_position_iteration_count": 32,
    }
    stage.GetRootLayer().Save()
    record = {
        "review_id": code,
        "source_model": name,
        "source_to_asset_translation_m": shift.tolist(),
        "bounds_min_m": (low + shift).tolist(),
        "bounds_max_m": (high + shift).tolist(),
        "body_grasp_local_m": grip,
        "handle_hole_outline_xz_m": hole[:, [0, 2]].tolist(),
        "handle_hole_bounds_m": [hole.min(0).tolist(), hole.max(0).tolist()],
        "handle_hole_center_m": ((hole.min(0) + hole.max(0)) / 2).tolist(),
        "collider_count": len(parts),
        "handle_half_thickness_m": float(
            max(
                abs(vertex[1])
                for name, vertices, faces in polygons
                if name.startswith("handle")
                for vertex in vertices
            )
        ),
        "handle_colliders": [p["name"] for p in parts if p["name"].startswith("handle")],
        "collision_method": "source point sectors; cavities retained; exact native cooking and passage probe required",
        "mass_kg": mass,
        "mass_origin": "source metadata nominal",
        "native_pass": False,
        "provenance": provenance,
    }
    return write_bundle(
        folder,
        params,
        "movable",
        "compound",
        record,
        provenance,
        [os.path.relpath(archive, folder)],
    )


def rack(code):
    name = MODELS[code]
    family = ROOT / "assets/models/mechanisms/robodojo_cup_rack"
    design, provenance = source_folder(code, family)
    folder = family / "variants" / name / "v1"
    folder.mkdir(parents=True, exist_ok=True)
    archive = design / "object.usdz"
    mesh = mesh_source(archive)
    components = sorted(
        mesh.split(only_watertight=False), key=lambda m: len(m.vertices), reverse=True
    )
    source_low, source_high = mesh.bounds
    target = [
        c
        for c in components
        if c.vertices.mean(0)[0] < -0.015 and c.vertices.mean(0)[2] < source_low[2] + 0.20
    ]
    components = [c for c in components if not any(c is t for t in target)] + [
        trimesh.util.concatenate(target)
    ]
    floor = 0.008
    shift = np.array([0.0, 0.0, -source_low[2] + floor])
    baseline = yaml.safe_load(
        (
            ROOT
            / "assets/models/mechanisms/slider/variants/carrier0_0163_engineered/v3/parameters.yaml"
        ).read_text()
    )["parameters"]
    base_parts = [
        p for p in baseline["moving_parts"] if not p["name"].startswith(("slot_hook", "hook_round"))
    ]
    params = {
        k: v
        for k, v in baseline.items()
        if k not in ["usd_path", "moving_parts", "inertia_diagonal_kg_m2"]
    }
    params.update(moving_parts=base_parts, mass_kg=0.7)
    author_mechanism(
        folder / "asset.usd",
        EntitySpec("carrier0", "mechanism", "template/slider", (0, 0, 0), params),
        "slider",
    )
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    clean_visual(archive, folder / "visual.usdc")
    visual = UsdGeom.Xform.Define(stage, "/Model/moving/rack_visual")
    visual.GetPrim().GetReferences().AddReference("visual.usdc")
    visual.AddTranslateOp(opSuffix="source_floor").Set(Gf.Vec3d(*shift))
    material = physics_material(stage, "/Model/moving", 0.5)
    records = []
    pegs = []
    for i, component in enumerate(components):
        vertices = np.asarray(component.vertices, dtype=float) + shift
        center = vertices.mean(0)
        _, _, basis = np.linalg.svd(vertices - center, full_matrices=False)
        axis = basis[0]
        if axis[2] < 0:
            axis = -axis
        projection = (vertices - center).dot(axis)
        radial = vertices - center - np.outer(projection, axis)
        radius = float(np.linalg.norm(radial, axis=1).max())
        is_peg = radius < 0.009 and abs(axis[2]) < 0.8
        target_lower_neg_x = (
            is_peg and center[0] < -0.02 and center[2] < (source_low[2] + shift[2] + 0.20)
        )
        collider = "rack_target_peg" if target_lower_neg_x else f"rack_component_{i:02d}"
        p, f = hull_data(vertices)
        records.append(add_hull(stage, "/Model/moving", collider, p, f, material, direct=True))
        if is_peg:
            pegs.append(
                {
                    "collider": collider,
                    "start_m": (center + axis * projection.min()).tolist(),
                    "tip_m": (center + axis * projection.max()).tolist(),
                    "axis": axis.tolist(),
                    "length_m": float(np.ptp(projection)),
                    "radius_m": radius,
                }
            )
    selected = next(p for p in pegs if p["collider"] == "rack_target_peg")
    params["moving_parts"] += records
    params["planning_collision_groups"] = {
        "peg": ["rack_target_peg"],
        "rack": [r["name"] for r in records if r["name"] != "rack_target_peg"],
    }
    stage.GetRootLayer().Save()
    record = {
        "review_id": code,
        "source_model": name,
        "source_to_asset_translation_m": shift.tolist(),
        "bounds_min_m": (source_low + shift).tolist(),
        "bounds_max_m": (source_high + shift).tolist(),
        "base_diameter_m": float(max(np.ptp(components[0].vertices, axis=0)[:2])),
        "target_peg": selected,
        "all_pegs": pegs,
        "collider_count": len(records) + len(base_parts),
        "rack_colliders": [r["name"] for r in records],
        "collision_method": "one convex mesh from each original connected component, no old hook colliders",
        "mass_kg": 0.7,
        "mass_origin": "nominal carrier plus wood rack; not measured source mass",
        "carrier_reused_from": "carrier0_0163_engineered/v3",
        "native_pass": False,
        "provenance": provenance,
    }
    return write_bundle(
        folder,
        params,
        "mechanism",
        "slider",
        record,
        provenance,
        [os.path.relpath(archive, folder)],
    )


def main():
    records = {}
    for code in ["M01", "M02", "M04"]:
        records[code] = mug(code)
    for code in ["H01", "H02"]:
        records[code] = rack(code)
    p = ROOT / "outputs/task49-intake/asset-manifest.json"
    p.write_text(json.dumps(records, indent=2))
    print("MANIFEST", p, flush=True)


if __name__ == "__main__":
    main()
