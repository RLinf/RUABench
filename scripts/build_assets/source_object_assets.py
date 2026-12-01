"""Build isolated source-derived task variants; never rewrite upstream models.

Source archives are hash checked. Visual meshes retain source topology/materials;
functional collision hulls and mating adapters are authored separately and recorded.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import re
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull, QhullError

from scripts.build_assets.geometry import author, parts


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def source_points(stage, prim):
    m = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    p = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
    return np.c_[p, np.ones(len(p))].dot(m)[:, :3]


def source_triangles(stage, meshes):
    result = []
    for prim in meshes:
        points = source_points(stage, prim)
        mesh = UsdGeom.Mesh(prim)
        ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
        offset = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            face = ids[offset : offset + count]
            result.extend(points[[face[0], face[i], face[i + 1]]] for i in range(1, count - 1))
            offset += count
    return np.asarray(result)


def clip_polygon(poly, normal, limit):
    """Clip original surface fragments, retaining edges crossing cell boundaries."""
    distances = poly @ normal - limit
    inside = distances <= 1e-10
    if inside.all():
        return poly
    if not inside.any():
        return np.empty((0, 3))
    output = []
    for i, a in enumerate(poly):
        j = (i + 1) % len(poly)
        if inside[i]:
            output.append(a)
        if inside[i] != inside[j]:
            output.append(a + (poly[j] - a) * distances[i] / (distances[i] - distances[j]))
    return np.asarray(output)


def cell_points(triangles, planes):
    active = np.ones(len(triangles), dtype=bool)
    full = active.copy()
    for normal, limit in planes:
        d = triangles @ normal - limit
        active &= (d <= 1e-10).any(axis=1)
        full &= (d <= 1e-10).all(axis=1)
    pieces = [triangles[full].reshape(-1, 3)]
    for tri in triangles[active & ~full]:
        poly = tri
        for normal, limit in planes:
            poly = clip_polygon(poly, normal, limit)
            if not len(poly):
                break
        if len(poly):
            pieces.append(poly)
    return np.concatenate(pieces)


def hulls(points, cavity=False, handle=False, triangles=None):
    if not cavity:
        groups = [points]
    else:
        if triangles is None:
            raise ValueError("Cavity collision requires original triangle surfaces")
        low, high = points.min(0), points.max(0)
        center = (low[:2] + high[:2]) / 2
        body_right = low[0] + high[1] - low[1] + 0.0005
        if handle:
            center[0] = low[0] + (high[1] - low[1]) / 2
        groups = []
        for a in range(32):
            t0, t1 = -np.pi + a * np.pi / 16, -np.pi + (a + 1) * np.pi / 16
            n0 = np.array([math.sin(t0), -math.cos(t0), 0])
            n1 = np.array([-math.sin(t1), math.cos(t1), 0])
            wedge = [(n0, n0[:2] @ center), (n1, n1[:2] @ center)]
            if handle:
                wedge.append((np.array([1.0, 0, 0]), body_right))
            for z0, z1 in zip(
                np.linspace(low[2], high[2], 9)[:-1], np.linspace(low[2], high[2], 9)[1:]
            ):
                planes = wedge + [(np.array([0.0, 0, -1]), -z0), (np.array([0.0, 0, 1]), z1)]
                groups.append(cell_points(triangles, planes))
        if handle:
            xs = np.linspace(
                body_right, high[0], max(2, math.ceil((high[0] - body_right) / 0.004) + 1)
            )
            zs = np.linspace(low[2], high[2], max(2, math.ceil((high[2] - low[2]) / 0.004) + 1))
            for x0, x1 in zip(xs[:-1], xs[1:]):
                for z0, z1 in zip(zs[:-1], zs[1:]):
                    planes = [
                        (np.array([-1.0, 0, 0]), -x0),
                        (np.array([1.0, 0, 0]), x1),
                        (np.array([0.0, 0, -1]), -z0),
                        (np.array([0.0, 0, 1]), z1),
                    ]
                    groups.append(cell_points(triangles, planes))
    result = []
    for p in groups:
        if not len(p):
            continue
        p = np.unique(p.round(10), axis=0)
        try:
            h = ConvexHull(p)
            if h.volume < 1e-14:
                raise ValueError("flat surface fragment")
        except (ValueError, QhullError):
            # Give planar source faces a 10-micron conservative thickness.
            p = np.concatenate(
                [p + delta for delta in np.eye(3) * 0.00001]
                + [p - delta for delta in np.eye(3) * 0.00001]
            )
            h = ConvexHull(p)
        p = p[h.vertices]
        h = ConvexHull(p)
        faces = h.simplices.copy()
        for i, f in enumerate(faces):
            x, y, z = p[f]
            if np.dot(np.cross(y - x, z - x), h.equations[i, :3]) < 0:
                faces[i] = f[[0, 2, 1]]
        result.append((p, faces))
    return result


def box(name, size, position=(0, 0, 0), color=(0.4, 0.5, 0.6), collision=True):
    return dict(
        name=name,
        half_size=(np.asarray(size) / 2).tolist(),
        position=[float(v) for v in position],
        color=[float(v) for v in color],
        collision=collision,
        contact_offset_m=0.00025,
    )


def fixture_label(text, center, prefix="fixture_label"):
    glyphs = {
        "A": ["010", "101", "111", "101", "101"],
        "B": ["110", "101", "110", "101", "110"],
        "1": ["010", "110", "010", "010", "111"],
        "2": ["110", "001", "010", "100", "111"],
    }
    result = []
    for row, line in enumerate(glyphs[text]):
        for col, value in enumerate(line):
            if value == "1":
                result.append(
                    box(
                        f"{prefix}_{row}_{col}",
                        [0.005, 0.005, 0.0007],
                        [
                            center[0] + (0.012 - row * 0.006),
                            center[1] + (0.006 - col * 0.006),
                            center[2],
                        ],
                        [0.98, 0.88, 0.3],
                        False,
                    )
                )
    return result


class Builder:
    def __init__(self, repo, intake):
        self.repo = repo
        self.intake = intake
        self.root = repo / "assets/models/mechanisms/catch_assembly"
        self.root.mkdir(parents=True, exist_ok=True)
        self.sources = {}
        self.records = {}
        self.triangles = {}
        self.collision_cache = {}

    def source(self, name, selected=None):
        key = name + ("metal" if selected else "")
        if key in self.sources:
            return self.sources[key]
        src = self.intake / name
        dest = self.root / "sources" / name
        manifest = json.loads((src / "intake_manifest.json").read_text())
        for filename, record in manifest["files"].items():
            if hashlib.sha256((src / filename).read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"Hash mismatch: {name}/{filename}")
        if not dest.exists():
            shutil.copytree(src, dest)
        entry = next(n for n in manifest["files"] if n.endswith((".usdz", ".usd")))
        original = Usd.Stage.Open(str(dest / entry))
        meshes = [
            p
            for p in original.Traverse()
            if p.IsA(UsdGeom.Mesh)
            and (
                str(p.GetPath()).startswith(selected)
                if selected
                else "/visual/" in str(p.GetPath())
            )
        ]
        if not meshes and not selected:
            meshes = [
                p
                for p in original.Traverse()
                if p.IsA(UsdGeom.Mesh) and "/collision/" not in str(p.GetPath())
            ]
        if not meshes:
            raise ValueError(f"No selected meshes: {name}")
        UsdGeom.XformCache()
        allpoints = np.concatenate([source_points(original, p) for p in meshes])
        self.triangles[key] = source_triangles(original, meshes)
        visual = dest / ("metal_visual.usdc" if selected else "clean_visual.usdc")
        if not visual.exists():
            # Flatten references, retain materials, strip source simulation schemas.
            stage = Usd.Stage.Open(original.Flatten())
            keep = {str(p.GetPath()) for p in meshes}
            for p in list(stage.Traverse()):
                for attr in p.GetAttributes():
                    if attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                        v = attr.Get()
                        if v and v.resolvedPath:
                            target = v.resolvedPath
                            attr.Set(Sdf.AssetPath(os.path.relpath(target, visual.parent)))
                    if attr.GetName().startswith(("physics:", "physx")):
                        p.RemoveProperty(attr.GetName())
                for rel in p.GetRelationships():
                    if rel.GetName().startswith(("physics:", "physx")):
                        p.RemoveProperty(rel.GetName())
                p.SetMetadata(
                    "apiSchemas",
                    Sdf.TokenListOp.CreateExplicit(
                        [a for a in p.GetAppliedSchemas() if not a.startswith(("Physics", "Physx"))]
                    ),
                )
                if p.IsA(UsdGeom.Mesh) and str(p.GetPath()) not in keep:
                    stage.RemovePrim(p.GetPath())
                elif p.IsA(UsdPhysics.Joint):
                    stage.RemovePrim(p.GetPath())
            # Selected ArtVIP stand uses only its three metal meshes and two PBR materials.
            if selected:
                used = set()
                for p in meshes:
                    mat, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
                    used.add(str(mat.GetPath()))
                for p in list(stage.GetPrimAtPath("/root/materials").GetChildren()):
                    if str(p.GetPath()) not in used:
                        stage.RemovePrim(p.GetPath())
            if name == "Clutter_ball_00001":
                for material in [
                    UsdShade.Material(p) for p in stage.Traverse() if p.IsA(UsdShade.Material)
                ]:
                    mp = str(material.GetPath())
                    old = stage.GetPrimAtPath(mp + "/baseColorTex")
                    texture = old.GetAttribute("inputs:texture").Get()
                    for child in list(material.GetPrim().GetChildren()):
                        stage.RemovePrim(child.GetPath())
                    for attr in material.GetPrim().GetAttributes():
                        if attr.GetName().startswith("outputs:mdl:"):
                            material.GetPrim().RemoveProperty(attr.GetName())
                    shader = UsdShade.Shader.Define(stage, mp + "/Preview")
                    shader.CreateIdAttr("UsdPreviewSurface")
                    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.65)
                    uv = UsdShade.Shader.Define(stage, mp + "/UV")
                    uv.CreateIdAttr("UsdPrimvarReader_float2")
                    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                    uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
                    tex = UsdShade.Shader.Define(stage, mp + "/Albedo")
                    tex.CreateIdAttr("UsdUVTexture")
                    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
                    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                        uv.ConnectableAPI(), "result"
                    )
                    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                        tex.ConnectableAPI(), "rgb"
                    )
                    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
                    material.CreateSurfaceOutput().ConnectToSource(
                        shader.ConnectableAPI(), "surface"
                    )
            stage.GetRootLayer().Export(str(visual))
        self.sources[key] = (visual, allpoints, manifest)
        return self.sources[key]

    def model(self, name, kind="compound", role="static", base=None):
        folder = self.root / "variants" / name / "v1"
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "asset.usd").exists():
            archive = self.repo / "outputs/task51-53-execution/generation-backups"
            archive.mkdir(parents=True, exist_ok=True)
            (folder / "asset.usd").replace(archive / (name + ".usd"))
        p = copy.deepcopy(base or {})
        for key in [
            "usd_path",
            "visual_usd_path",
            "parts",
            "moving_parts",
            "fixed_parts",
            "inertia_diagonal_kg_m2",
            "center_of_mass_m",
            "principal_axes_wxyz",
        ]:
            p.pop(key, None)
        # Placeholder is new authored skeleton only; removed before export.
        if kind == "slider":
            p.update(moving_parts=[box("temporary", [0.01] * 3)], fixed_parts=[])
        elif kind == "compound":
            p["parts"] = [box("temporary", [0.01] * 3)]
        p.setdefault("half_size", [0.1, 0.1] if kind == "slider" else [0.1] * 3)
        stage = author(folder / "asset.usd", SimpleNamespace(parameters=p, role=role), kind)
        parent = "/Model/moving" if kind == "slider" else "/Model"
        for group in [parent, "/Model/fixed"] if kind == "slider" else [parent]:
            prim = stage.GetPrimAtPath(group)
            for child in list(prim.GetChildren()):
                stage.RemovePrim(child.GetPath())
        return dict(
            name=name,
            folder=folder,
            kind=kind,
            role=role,
            p=p,
            stage=stage,
            parent=parent,
            parts=[],
            sources=[],
            operations=[],
        )

    def add(
        self,
        m,
        name,
        source,
        target_size=None,
        position=(0, 0, 0),
        shift=None,
        cavity=False,
        handle=False,
        yaw=0,
        semantic_floor=False,
        selected=None,
        collision=True,
    ):
        visual, points, manifest = self.source(source, selected)
        lo, hi = points.min(0), points.max(0)
        scale = np.ones(3) if target_size is None else np.array(target_size) / (hi - lo)
        translation = -(hi + lo) / 2 * scale if shift is None else np.array(shift)
        scaled = points * scale + translation
        angle = yaw
        rot = np.array(
            [
                [math.cos(angle), -math.sin(angle), 0],
                [math.sin(angle), math.cos(angle), 0],
                [0, 0, 1],
            ]
        )
        path = m["parent"] + "/" + name
        vis = UsdGeom.Xform.Define(m["stage"], path + "/visual")
        vis.GetPrim().GetReferences().AddReference(os.path.relpath(visual, m["folder"]))
        matrix = Gf.Matrix4d(1)
        matrix.SetScale(Gf.Vec3d(*scale))
        tr = Gf.Matrix4d(1)
        tr.SetTranslate(Gf.Vec3d(*translation))
        matrix = matrix * tr
        rr = Gf.Matrix4d(1)
        rr.SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(yaw)))
        pp = Gf.Matrix4d(1)
        pp.SetTranslate(Gf.Vec3d(*position))
        vis.AddTransformOp().Set(matrix * rr * pp)
        cache_key = (source, tuple(scale), tuple(translation), cavity, handle, selected)
        if collision and cache_key not in self.collision_cache:
            source_key = source + ("metal" if selected else "")
            self.collision_cache[cache_key] = hulls(
                scaled, cavity, handle, self.triangles[source_key] * scale + translation
            )
        cs = self.collision_cache[cache_key] if collision else []
        if selected and collision:
            source_stage = Usd.Stage.Open(str(next((visual.parent).glob("model*.usd"))))
            cs = []
            for prim in source_stage.Traverse():
                if prim.IsA(UsdGeom.Mesh) and str(prim.GetPath()).startswith(selected):
                    cs.extend(hulls(source_points(source_stage, prim) * scale + translation))
        for i, (v, f) in enumerate(cs):
            v = v.dot(rot.T) + np.array(position)
            label = f"{name}_{i:03d}"
            # All basal sectors share body_floor parent for contact filtering.
            floor = (
                semantic_floor
                and v[:, 2].max() < np.min((scaled.dot(rot.T) + position)[:, 2]) + 0.014
            )
            cpath = (
                m["parent"]
                + ("/body_floor" if floor else "/" + label)
                + ("/geometry_" + label if floor else "/geometry")
            )
            mesh = UsdGeom.Mesh.Define(m["stage"], cpath)
            mesh.CreatePointsAttr([Gf.Vec3f(*x) for x in v])
            mesh.CreateFaceVertexCountsAttr([3] * len(f))
            mesh.CreateFaceVertexIndicesAttr(f.ravel().tolist())
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
            mesh.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
            mesh.GetPrim().CreateAttribute(
                "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
            ).Set(0.00025)
            mesh.GetPrim().CreateAttribute(
                "physxCollision:restOffset", Sdf.ValueTypeNames.Float
            ).Set(0.0)
            material = UsdShade.Material.Define(m["stage"], "/Model/contact_material")
            api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            api.CreateStaticFrictionAttr(0.6)
            api.CreateDynamicFrictionAttr(0.5)
            api.CreateRestitutionAttr(0)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
                material, materialPurpose="physics"
            )
            low, high = v.min(0), v.max(0)
            m["parts"].append(box(label, np.maximum(high - low, 1e-6), (low + high) / 2))
        m["sources"].append(
            dict(
                id=source,
                revision=manifest["revision"],
                path=manifest["path"],
                repo=manifest["repo"],
            )
        )
        m["operations"].append(
            dict(
                component=name,
                source=source,
                scale_xyz=scale.tolist(),
                translation_m=translation.tolist(),
                position_m=list(position),
                yaw_rad=yaw,
                collision_hulls=len(cs),
                collision_method="clipped_triangle_cells" if cavity else "convex_hull",
                planar_fragment_thickness_m=0.00001 if cavity else 0,
                cavity=cavity,
                source_mesh_subset=selected,
            )
        )
        return scaled

    def custom(self, m, items):
        parts(m["stage"], m["parent"], items)
        m["parts"].extend(items)
        m["operations"].append(
            dict(
                custom_parts=[x["name"] for x in items],
                authorship="new functional adapter geometry, not source-library geometry",
            )
        )

    def finish(self, m):
        p = m["p"]
        p["usd_path"] = "asset.usd"
        if m["role"] == "movable" and m["name"].startswith(("mug_", "order_")):
            p["mesh_attachment_min_cells"] = 1
        p["moving_parts" if m["kind"] == "slider" else "parts"] = m["parts"]
        if m["kind"] == "slider":
            p["fixed_parts"] = []
        if m["kind"] == "cuboid":
            p.pop("parts", None)
        # Explicit conservative box inertia is an estimate, not measured source data.
        if m["role"] in ["movable", "mechanism"]:
            xyz = []
            for item in m["parts"]:
                if item.get("collision", True):
                    v = np.array(item["position"])
                    h = np.array(item["half_size"])
                    xyz.extend([v - h, v + h])
            xyz = np.array(xyz)
            size = xyz.max(0) - xyz.min(0)
            mass = p.setdefault("mass_kg", 0.07)
            inertia = (
                mass
                / 12
                * np.array(
                    [
                        size[1] ** 2 + size[2] ** 2,
                        size[0] ** 2 + size[2] ** 2,
                        size[0] ** 2 + size[1] ** 2,
                    ]
                )
            ).tolist()
            p["inertia_diagonal_kg_m2"] = inertia
            mass_api = UsdPhysics.MassAPI.Apply(m["stage"].GetPrimAtPath(m["parent"]))
            mass_api.CreateMassAttr(mass)
            mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
            if "center_of_mass_m" in p:
                mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*p["center_of_mass_m"]))
        m["stage"].GetRootLayer().Save()
        (m["folder"] / "parameters.yaml").write_text(
            yaml.safe_dump(dict(asset_id="template/" + m["kind"], parameters=p), sort_keys=False)
        )
        record = dict(
            asset_id=m["name"],
            version=1,
            units="m_kg_s",
            category="task_assets",
            kind=m["kind"],
            role=m["role"],
            parameters="parameters.yaml",
            shared_dependency_root="../../../sources",
            installation="Copy the complete open_task51_53 directory, including shared sources",
            usd="asset.usd",
            sources=m["sources"],
            adaptations=m["operations"],
            mass_and_inertia_status="nominal engineering estimates; native validation required",
            acceptance=dict(geometry="authored", native="pending"),
            files=["asset.usd", "parameters.yaml", "asset.json"],
        )
        write_json(m["folder"] / "asset.json", record)
        self.records[m["name"]] = record
        print("authored", m["name"], len(m["parts"]), flush=True)
        return m["folder"] / "parameters.yaml"


def add_cup_extension(builder, model, source_cup_mass, cup_scale=1.0):
    """Source-derived frame and flat stabilizer, retaining the source mug topology."""
    for name, size, center in [
        ("extension_upper", [0.080, 0.024, 0.008], [0.092, 0, 0.115]),
        ("extension_lower", [0.080, 0.024, 0.008], [0.092, 0, 0.075]),
        ("extension_root", [0.012, 0.024, 0.084], [0.052, 0, 0.070]),
        ("extension_grip", [0.024, 0.024, 0.034], [0.132, 0, 0.095]),
        ("stabilizer_foot", [0.074, 0.074, 0.004], [0, 0, -0.003]),
    ]:
        builder.add(model, name, "Rigid_block_00001", target_size=size, position=center)
    pads = []
    for side in [-1, 1]:
        pad = box(
            "grip_coating_" + ("left" if side < 0 else "right"),
            [0.026, 0.002, 0.030],
            [0.132, side * 0.013, 0.095],
            [0.055, 0.055, 0.06],
        )
        pad["physics_material"] = dict(static_friction=1.4, dynamic_friction=1.1, restitution=0.0)
        pads.append(pad)
    builder.custom(model, pads)
    for pad in pads:
        collider = model["stage"].GetPrimAtPath(model["parent"] + "/" + pad["name"] + "/geometry")
        collider.AddAppliedSchema("PhysxCollisionAPI")
        for field in ["torsionalPatchRadius", "minTorsionalPatchRadius"]:
            collider.CreateAttribute("physxCollision:" + field, Sdf.ValueTypeNames.Float).Set(0.008)
    bounds = []
    for part in model["parts"]:
        if part.get("collision", True):
            center, half = np.array(part["position"]), np.array(part["half_size"])
            bounds.extend([center - half, center + half])
    bounds = np.asarray(bounds)
    body_mass = source_cup_mass * cup_scale**3
    mass = body_mass + 0.04
    model["p"].update(
        grasp_local_offset_m=[0.132, 0, 0.095],
        grasp_offset_m=0.095,
        place_offset_m=0.075,
        mass_kg=mass,
        center_of_mass_m=[
            0.092 * 0.03 / mass,
            0,
            (body_mass * (0.035 * cup_scale - 0.005) + 0.03 * 0.095 - 0.01 * 0.003) / mass,
        ],
        initial_orientation_wxyz=[0, 0, 0, 1],
        half_size=np.abs(bounds).max(0).tolist(),
    )
    model["operations"].append(
        dict(
            authorship="new long grip adapter assembled from adapted source wood blocks",
            reason="Keep the robot forearm clear of the vertical falling-ball path",
            source_cup_mass_kg=source_cup_mass,
            cup_uniform_scale=cup_scale,
            adapted_cup_mass_kg=body_mass,
            estimated_adapter_mass_kg=0.04,
            grip_coating="new nominal rubber contact pads; friction is an engineering estimate",
            torsional_patch_radius_m=0.008,
            min_torsional_patch_radius_m=0.008,
            center_of_mass_status="nominal component estimate, not measured",
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    ap.add_argument("--intake", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    args = ap.parse_args()
    b = Builder(args.repo, args.intake)
    baseline = json.loads(args.baseline.read_text())
    lookup = {(e["task"], e["id"]): e for e in baseline}
    output = {51: {}, 52: {}, 53: {}}

    def model(task, eid, name):
        old = lookup[task, eid]
        return b.model(name, old["kind"], old["role"], old["parameters"])

    def bind(task, eid, m):
        output[task][eid] = b.finish(m)

    # Genuine three-model mug pool. Root is cavity center, 5 mm above outer bottom.
    cups = {}
    for n in ["00002", "00001", "00003"]:
        source = "Rigid_mug_" + n
        _, v, _ = b.source(source)
        lo, hi = v.min(0), v.max(0)
        center = np.array([lo[0] + (hi[1] - lo[1]) / 2, (lo[1] + hi[1]) / 2, lo[2] + 0.005])
        m = model(51, "part0", "mug_" + n)
        cup_scale = 0.84
        shift = -center * cup_scale
        shift[2] += 0.005 * cup_scale - 0.005
        b.add(
            m,
            "cup",
            source,
            target_size=(hi - lo) * cup_scale,
            shift=shift,
            cavity=True,
            handle=True,
        )
        meta = json.loads((args.intake / source / "metadata.json").read_text())
        add_cup_extension(b, m, float(meta["physics"]["mass"]), cup_scale)
        cups[n] = b.finish(m)
    output[51]["part0"] = cups["00002"]
    m = model(51, "part1", "baseball_28mm")
    _, v, _ = b.source("Clutter_ball_00001")
    size = v.max(0) - v.min(0)
    b.add(m, "ball", "Clutter_ball_00001", target_size=size * (0.028 / max(size)))
    bind(51, "part1", m)
    # L/mirror are new mating assemblies made from adapted source block meshes.
    lparts = [
        ("long", [0.100, 0.024, 0.036], [0, 0, 0]),
        ("leg", [0.024, 0.048, 0.036], [0.038, 0.024, 0]),
        ("shoulder", [0.016, 0.036, 0.008], [-0.040, 0, 0.022]),
    ]
    for mirror in [False, True]:
        m = model(53, "part1" if mirror else "part0", "l_mirror" if mirror else "l_correct")
        for name, size, pos in lparts:
            p = np.array(pos)
            p[1] *= -1 if mirror else 1
            b.add(m, name, "Rigid_block_00002", target_size=size, position=p.tolist())
        path = b.finish(m)
        output[53]["part1" if mirror else "part0"] = path
        if not mirror:
            output[51]["part2"] = path
    m = model(51, "part3", "wooden_rod_120")
    b.add(m, "rod", "Rigid_block_00001", target_size=[0.120, 0.028, 0.036])
    bind(51, "part3", m)
    # New basket-derived trays. Basal sector contact path is kept as body_floor.
    for task, eid, insert, yaw in [
        (51, "carrier0", None, 0),
        (51, "carrier1", "L", 0),
        (51, "carrier2", "rod", 0),
        (52, "carrier0", None, 0),
        (52, "carrier1", None, 0),
        (52, "carrier2", None, 0),
        (53, "carrier0", "L", math.pi / 2),
    ]:
        m = model(task, eid, f"task{task}_{eid}_basket")
        _, v, _ = b.source("Geometry_basket_00003")
        lo, hi = v.min(0), v.max(0)
        scale = np.array([0.220, 0.164, 0.056]) / (hi - lo)
        # Upper surface of the central basal mesh provides the support reference.
        center = (hi[:2] + lo[:2]) / 2
        mask = (
            (np.abs(v[:, 0] - center[0]) < 0.025)
            & (np.abs(v[:, 1] - center[1]) < 0.025)
            & (v[:, 2] < lo[2] + 0.015)
        )
        floor = float(v[mask, 2].max()) if mask.any() else float(lo[2] + 0.003)
        shift = np.r_[-center * scale[:2], 0.008 - floor * scale[2]]
        b.add(
            m,
            "basket",
            "Geometry_basket_00003",
            target_size=[0.220, 0.164, 0.056],
            shift=shift,
            cavity=True,
            yaw=yaw,
            semantic_floor=True,
        )
        if insert:
            custom = []
            # Difference grid: an asymmetric L void; rod channel uses straight void.
            xs = (
                [-0.094, -0.054, 0.022, 0.054, 0.094]
                if insert == "L"
                else [-0.094, -0.063, 0.063, 0.094]
            )
            ys = (
                [-0.064, -0.020, 0.020, 0.052, 0.064]
                if insert == "L"
                else [-0.064, -0.018, 0.018, 0.064]
            )
            for i, (x0, x1) in enumerate(zip(xs, xs[1:])):
                for j, (y0, y1) in enumerate(zip(ys, ys[1:])):
                    x, y = (x0 + x1) / 2, (y0 + y1) / 2
                    void = (-0.054 < x < 0.054 and -0.020 < y < 0.020) or (
                        insert == "L" and 0.022 < x < 0.054 and -0.020 < y < 0.052
                    )
                    if insert == "rod":
                        void = -0.063 < x < 0.063 and -0.018 < y < 0.018
                    if void:
                        continue
                    p = [
                        x * math.cos(yaw) - y * math.sin(yaw),
                        x * math.sin(yaw) + y * math.cos(yaw),
                        0.026,
                    ]
                    item = box(f"insert_{i}_{j}", [x1 - x0, y1 - y0, 0.036], p, [0.70, 0.58, 0.33])
                    item["orientation_wxyz"] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
                    custom.append(item)
            b.custom(m, custom)
        fixture_text = {
            (51, "carrier1"): "A",
            (51, "carrier2"): "B",
            (52, "carrier0"): "1",
            (52, "carrier1"): "2",
        }.get((task, eid))
        if fixture_text:
            b.custom(m, fixture_label(fixture_text, [0.096, 0, 0.052]))
        m["p"]["support_height_m"] = 0.008
        bind(task, eid, m)
    # Shared task-specific rail and hood panels: source plank geometry adapted to envelopes.
    for eid in ["window_rail", "outfeed_roof", "outfeed_left", "outfeed_right"]:
        m = model(52, eid, "shared_" + eid)
        size = np.array(lookup[52, eid]["parameters"]["half_size"]) * 2
        b.add(m, "panel", "Rigid_block_00001", target_size=size)
        path = b.finish(m)
        for task in [52]:
            output[task][eid] = path
    m = model(51, "release_gate", "ball_release_gate")
    b.add(m, "gate_plate", "Rigid_block_00002", target_size=[0.070, 0.070, 0.010])
    bind(51, "release_gate", m)
    m = model(51, "fixtures", "artvip_drop_stand")
    _, v, _ = b.source("ArtVIP_iron_stand003", "/root/E_Ironstand_1")
    lo, hi = v.min(0), v.max(0)
    shift = np.array([0.32, 0.10, 0.80]) - np.array(
        [(hi[0] + lo[0]) / 2, (hi[1] + lo[1]) / 2, lo[2]]
    )
    b.add(m, "metal_stand", "ArtVIP_iron_stand003", shift=shift, selected="/root/E_Ironstand_1")
    # Custom installation bridge, circular open guides and catch-miss plate.
    custom = [
        box("mount_bridge", [0.160, 0.022, 0.018], [0.245, 0.10, 1.563]),
        box("reject_floor", [0.170, 0.170, 0.014], [0.17, 0.10, 0.770]),
    ]
    for label, z, height in [("upper", 1.531, 0.078), ("lower", 1.400, 0.140)]:
        for i in range(24):
            a = i * 2 * math.pi / 24
            p = [0.17 + 0.024 * math.cos(a), 0.10 + 0.024 * math.sin(a), z]
            item = box(f"{label}_guide_{i}", [0.006, 0.007, height], p, [0.55, 0.58, 0.62])
            item["orientation_wxyz"] = [math.cos(a / 2), 0, 0, math.sin(a / 2)]
            custom.append(item)
    b.custom(m, custom)
    bind(51, "fixtures", m)
    # Board and cover: source plank panels with new explicit A/B/C glyph geometry.
    glyphs = {
        "A": ["010", "101", "111", "101", "101"],
        "B": ["110", "101", "110", "101", "110"],
        "C": ["111", "100", "100", "100", "111"],
        "+": ["000", "010", "111", "010", "000"],
    }

    def label(m, text, center, z):
        items = []
        for row, line in enumerate(glyphs[text]):
            for col, c in enumerate(line):
                if c == "1":
                    items.append(
                        box(
                            f"label_{text.replace('+', 'plus')}_{len(m['parts'])}_{row}_{col}",
                            [0.005, 0.005, 0.0007],
                            [
                                center[0] + (0.012 - row * 0.006),
                                center[1] + (0.006 - col * 0.006),
                                z,
                            ],
                            [0.02, 0.03, 0.04],
                            False,
                        )
                    )
        b.custom(m, items)

    m = model(52, "order_board", "order_board")
    b.add(m, "wood_panel", "Rigid_block_00001", target_size=[0.150, 0.300, 0.016], collision=False)
    # Compound validation still needs one planning part even when visual-only.
    m["parts"].append(box("panel_bounds", [0.150, 0.300, 0.016], collision=False))
    label(m, "A", [0, -0.09], 0.0085)
    label(m, "+", [0, 0], 0.0085)
    label(m, "C", [0, 0.09], 0.0085)
    bind(52, "order_board", m)
    m = model(52, "order_cover", "order_cover")
    b.add(m, "cover", "Rigid_block_00002", target_size=[0.080, 0.080, 0.006])
    label(m, "B", [0, 0], 0.0035)
    bind(52, "order_cover", m)
    sets = {}
    for shape, source in [
        ("square", "Rigid_stackingblocks_00001"),
        ("round", "Rigid_stackingblocks_00003"),
        ("rectangle", "Rigid_stackingblocks_00002"),
    ]:
        sets[shape] = {}
        for i, letter in enumerate("ABC"):
            m = model(52, f"part{i}", f"order_{shape}_{letter}")
            # Explicit derived thickness restores finger clearance, recorded in scale_xyz.
            _, v, _ = b.source(source)
            size = v.max(0) - v.min(0)
            size[2] = 0.036
            b.add(
                m,
                "block",
                source,
                target_size=size,
                cavity=True,
                yaw=math.pi / 2 if shape == "rectangle" else 0,
            )
            if shape == "rectangle":
                size = size[[1, 0, 2]]
            label(m, letter, [0, 0], 0.0185)
            m["p"].update(
                grasp_local_offset_m=[0, 0, 0.032],
                grasp_offset_m=0.032,
                place_offset_m=0.026,
                half_size=(size / 2).tolist(),
                mass_kg=0.070,
            )
            sets[shape][f"part{i}"] = b.finish(m)
    output[52].update(sets["square"])
    write_json(
        b.root / "coverage.json",
        {
            str(t): {eid: str(p.relative_to(args.repo)) for eid, p in v.items()}
            for t, v in output.items()
        },
    )
    write_json(
        b.root / "category_pool.json",
        dict(
            cups={n: str(p.relative_to(args.repo)) for n, p in cups.items()},
            order_sets={
                s: {e: str(p.relative_to(args.repo)) for e, p in v.items()} for s, v in sets.items()
            },
            selection="prebuilt asset paths; paired geometry kept together",
        ),
    )

    add_fallbacks(b.root)
    (b.root / "NOTICE.md").write_text(
        "# Task 51–53 source adaptations\n\nRoboDojo-Benchmark/RoboDojo and X-Humanoid/ArtVIP source models retain their source archives and per-file SHA-256 manifests under sources/. Dataset cards declare Apache-2.0; source-specific third-party material notices still apply. ArtVIP glass/liquid materials are excluded from the selected metal visual.\n\nL assemblies, mating inserts, release guides, mounting bridge, label pixels, collision hulls and motion joints are new adaptations, not original open-source assemblies. Wooden rail/hood panels and thickened order blocks use nonuniform source scaling, recorded per asset. Source material/UV topology is preserved where referenced; physical parameters are engineering estimates pending native acceptance.\n"
    )


def add_fallbacks(root):
    changed = []
    for folder in (Path(root) / "sources").iterdir():
        visual = folder / "clean_visual.usdc"
        archive = folder / "object.usdz"
        if not visual.exists() or not archive.exists():
            continue
        s = Usd.Stage.Open(str(visual))
        with zipfile.ZipFile(archive) as package:
            names = package.namelist()
            for prim in list(s.Traverse()):
                if not prim.IsA(UsdShade.Material):
                    continue
                mat = UsdShade.Material(prim)
                if mat.GetSurfaceOutput().HasConnectedSource():
                    continue
                shaders = [UsdShade.Shader(c) for c in prim.GetChildren() if c.IsA(UsdShade.Shader)]
                mdl = next(
                    (x for x in shaders if x.GetPrim().GetAttribute("info:mdl:sourceAsset").Get()),
                    None,
                )
                if not mdl:
                    continue
                rootpath = str(prim.GetPath())
                shader = UsdShade.Shader.Define(s, rootpath + "/PortablePreview")
                shader.CreateIdAttr("UsdPreviewSurface")
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
                albedo = next(
                    (n for n in names if n.lower().endswith(("diffuse.jpg", "basecolor.png"))), None
                )
                if albedo:
                    uv = UsdShade.Shader.Define(s, rootpath + "/PortableUV")
                    uv.CreateIdAttr("UsdPrimvarReader_float2")
                    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                    uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
                    tex = UsdShade.Shader.Define(s, rootpath + "/PortableAlbedo")
                    tex.CreateIdAttr("UsdUVTexture")
                    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                        Sdf.AssetPath("object.usdz[" + albedo + "]")
                    )
                    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                        uv.ConnectableAPI(), "result"
                    )
                    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
                    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                        tex.ConnectableAPI(), "rgb"
                    )
                else:
                    mdlname = mdl.GetPrim().GetAttribute("info:mdl:sourceAsset:subIdentifier").Get()
                    mdlfile = next(n for n in names if n.endswith(".mdl"))
                    text = package.read(mdlfile).decode()
                    body = text.split("export material " + mdlname, 1)[-1].split(");", 1)[0]
                    match = re.search(
                        r"color_2:\s*color\(\s*([\d.]+)f?,\s*([\d.]+)f?,\s*([\d.]+)f?", body
                    )
                    if not match:
                        raise ValueError("No confirmed source diffuse constant: " + str(folder))
                    color = [float(x) for x in match.groups()]
                    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                        Gf.Vec3f(*color)
                    )
                shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
                mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                changed.append(folder.name)
        s.GetRootLayer().Save()
    return changed


if __name__ == "__main__":
    main()
