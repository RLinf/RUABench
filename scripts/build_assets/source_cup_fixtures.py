"""Versioned Task 51 refinement: whole mugs, continuous fixtures and matched hulls."""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull

from scripts.build_assets.geometry import parts
from scripts.build_assets.l_shape_assets import mesh
from scripts.build_assets.source_object_assets import box, source_triangles, write_json


def bevel(size, center=(0, 0, 0), amount=0.0008):
    h = np.array(size) / 2
    pts = []
    for axis in range(3):
        for signs in np.ndindex(2, 2, 2):
            v = (h - amount) * (np.array(signs) * 2 - 1)
            v[axis] = h[axis] * (signs[axis] * 2 - 1)
            pts.append(v + center)
    pts = np.array(pts)
    hull = ConvexHull(pts)
    faces = hull.simplices.copy()
    for i, f in enumerate(faces):
        a, b, c = pts[f]
        if np.dot(np.cross(b - a, c - a), hull.equations[i, :3]) < 0:
            faces[i] = f[[0, 2, 1]]
    return pts, faces


def collider(stage, path, vertices, faces, visible=False, color=(0.5, 0.55, 0.6)):
    mesh(stage, path, vertices, [[int(i) for i in f] for f in faces], color)
    prim = stage.GetPrimAtPath(path)
    if not visible:
        UsdGeom.Imageable(prim).MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.00025)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    mat = UsdShade.Material(stage.GetPrimAtPath(path + "_material"))
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(0.6)
    api.CreateDynamicFrictionAttr(0.5)
    api.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")


def save(folder, stage, data, record, adaptation):
    stage.GetRootLayer().Save()
    (folder / "parameters.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    record["asset_id"] = folder.parent.name
    record["version"] = int(folder.name[1:])
    record["acceptance"] = {"geometry": "authored", "native": "pending"}
    record["adaptations"].append(adaptation)
    write_json(folder / "asset.json", record)


def clone(root, old, new, version=1, oldversion=1):
    src = root / old / f"v{oldversion}"
    dst = root / new / f"v{version}"
    if dst.exists():
        raise FileExistsError(dst)
    shutil.copytree(src, dst)
    return (
        dst,
        Usd.Stage.Open(str(dst / "asset.usd")),
        yaml.safe_load((dst / "parameters.yaml").read_text()),
        json.loads((dst / "asset.json").read_text()),
    )


def continuous_insert(stage, cells):
    vertices = []
    ids = {}
    faces = []
    boundary = {}

    def idx(p):
        key = tuple(round(float(x), 9) for x in p)
        if key not in ids:
            ids[key] = len(vertices)
            vertices.append(key)
        return ids[key]

    for c in cells:
        p = np.array(c["position"])
        h = np.array(c["half_size"])
        xy = [
            p[:2] + h[:2] * s
            for s in [np.array([-1, -1]), np.array([1, -1]), np.array([1, 1]), np.array([-1, 1])]
        ]
        top = [idx([*q, p[2] + h[2]]) for q in xy]
        bot = [idx([*q, p[2] - h[2]]) for q in xy]
        faces += [top, bot[::-1]]
        for k in range(4):
            j = (k + 1) % 4
            key = tuple(sorted([top[k], top[j]]))
            if key in boundary:
                del boundary[key]
            else:
                boundary[key] = [bot[k], bot[j], top[j], top[k]]
    faces += list(boundary.values())
    mesh(stage, "/Model/insert_visual", vertices, faces, [0.62, 0.67, 0.71])


def build(repo):
    root = repo / "assets/models/mechanisms/catch_assembly/variants"
    # Keep original source topology and the original physical hollow cup; no adapters.
    for n in ["00001", "00002", "00003"]:
        folder, stage, data, record = clone(root, "mug_" + n, "task51_plain_mug_" + n)
        p = data["parameters"]
        factor = 1.30 / 0.84
        removed = []
        for child in list(stage.GetDefaultPrim().GetChildren()):
            name = child.GetName()
            if name.startswith(("extension_", "stabilizer_", "grip_coating_")):
                removed.append(name)
                stage.RemovePrim(child.GetPath())
        p["parts"] = [
            v
            for v in p["parts"]
            if not v["name"].startswith(("extension_", "stabilizer_", "grip_coating_"))
        ]
        # Scale the cup about its natural bottom; retain a root 5 mm above that bottom.
        stage.DefinePrim("/Model/source_cup", "Xform")
        layer = stage.GetRootLayer()
        for child in list(stage.GetDefaultPrim().GetChildren()):
            name = child.GetName()
            if name in ["source_cup", "contact_material"]:
                continue
            Sdf.CopySpec(layer, child.GetPath(), layer, Sdf.Path("/Model/source_cup/" + name))
            stage.RemovePrim(child.GetPath())
        wrapper = UsdGeom.Xformable(stage.GetPrimAtPath("/Model/source_cup"))
        wrapper.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.005 * (factor - 1)))
        wrapper.AddScaleOp().Set(Gf.Vec3f(factor))
        for v in p["parts"]:
            v["half_size"] = (np.array(v["half_size"]) * factor).tolist()
            v["position"] = (
                np.array(v["position"]) * factor + [0, 0, 0.005 * (factor - 1)]
            ).tolist()
        bounds = (
            UsdGeom.BBoxCache(0, ["default", "render"])
            .ComputeWorldBound(stage.GetDefaultPrim())
            .ComputeAlignedRange()
        )
        lo = np.array(bounds.GetMin())
        hi = np.array(bounds.GetMax())
        mass = (p["mass_kg"] - 0.04) * factor**3
        size = hi - lo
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
        )
        # Reference is 35 mm above the original handle contact patch, for Panda pads.
        p.update(
            grasp_local_offset_m=[float(hi[0] - 0.004), 0, 0.078],
            grasp_offset_m=0.078,
            place_offset_m=0.083,
            mass_kg=mass,
            center_of_mass_m=[0, 0, 0.040],
            half_size=np.maximum(abs(lo), abs(hi)).tolist(),
            inertia_diagonal_kg_m2=inertia.tolist(),
        )
        api = UsdPhysics.MassAPI(stage.GetDefaultPrim())
        api.CreateMassAttr(mass)
        api.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0.040))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
        save(
            folder,
            stage,
            data,
            record,
            dict(
                authorship="remove all grip frames, rubber pads and bottom stabilizer; original whole source mug retained",
                removed=removed,
                uniform_source_scale=1.30,
                source_topology_unchanged=True,
                grasp="original mug handle; no attached contact surrogate",
                physics="nominal mass scaled by volume; estimated COM and AABB inertia",
            ),
        )

    folder, stage, data, record = clone(root, "task53_l_unequal", "task51_plain_L", oldversion=2)
    data["parameters"]["support_contacts"] = ["carrier1"]
    save(
        folder,
        stage,
        data,
        record,
        dict(
            authorship="reuse shoulder-free continuous L CAD and its exact split bevel hulls",
            task=51,
            shoulder=False,
            arm_extents_m=[0.1, 0.06],
        ),
    )
    folder, stage, data, record = clone(root, "wooden_rod_120", "task51_plain_I")
    for child in list(stage.GetDefaultPrim().GetChildren()):
        stage.RemovePrim(child.GetPath())
    vertices, faces = bevel([0.120, 0.028, 0.036])
    collider(stage, "/Model/body_visual", vertices, faces, visible=True, color=(0.92, 0.30, 0.06))
    data["parameters"]["parts"] = [dict(box("body_bounds", [0.120, 0.028, 0.036]), visible=False)]
    data["parameters"]["collision_geometry_status"] = (
        "USD single convex mesh; planning bounds in parts only"
    )
    save(
        folder,
        stage,
        data,
        record,
        dict(
            authorship="single continuous I beam mesh, with identical visible and convex collision geometry",
            edge_bevel_m=0.0008,
            source="functional CAD replacement; not an untouched library mesh",
        ),
    )

    # Fixed baskets had a 21.109 mm unsupported gap. Add one continuous molded base
    # with its own matching collider, preserving the semantic floor and task root.
    for j in range(3):
        folder, stage, data, record = clone(
            root, f"task51_carrier{j}_basket", f"task51_supported_tray{j}"
        )
        p = data["parameters"]
        inserts = [v for v in p["parts"] if v["name"].startswith("insert_")]
        for c in inserts:
            stage.RemovePrim("/Model/" + c["name"])
            c["visible"] = False
        if inserts:
            parts(stage, "/Model", inserts)
            continuous_insert(stage, inserts)
        vertices, faces = bevel([0.194, 0.138, 0.025], [0, 0, -0.0075], 0.001)
        collider(
            stage, "/Model/molded_base", vertices, faces, visible=True, color=(0.025, 0.045, 0.55)
        )
        p["parts"].append(
            dict(box("molded_base", [0.194, 0.138, 0.025], [0, 0, -0.0075]), visible=False)
        )
        p["half_size"] = [0.111, 0.082, 0.058]
        save(
            folder,
            stage,
            data,
            record,
            dict(
                authorship="one continuous molded plinth closes the original gap; continuous one-piece visible insert",
                tabletop_world_z_m=0.8,
                root_world_z_m=0.82,
                bottom_local_z_m=-0.020,
                bottom_world_z_m=0.800,
                semantic_floor_unchanged=True,
                old_gap_m=0.0211089041159183,
            ),
        )

    folder, stage, data, record = clone(root, "artvip_drop_stand", "task51_drop_apparatus")
    p = data["parameters"]

    def keep(name):
        return name.startswith("metal_stand")

    for child in list(stage.GetDefaultPrim().GetChildren()):
        if not keep(child.GetName()) and child.GetName() != "contact_material":
            stage.RemovePrim(child.GetPath())
    p["parts"] = [v for v in p["parts"] if keep(v["name"])]
    # One continuous annular guide, above the sliding release plate only.
    count = 48
    verts = []
    faces = []
    cx, cy = 0.17, 0.1
    for z, r in [(1.489, 0.022), (1.550, 0.022), (1.489, 0.018), (1.550, 0.018)]:
        verts += [
            [
                cx + r * math.cos(a * 2 * math.pi / count),
                cy + r * math.sin(a * 2 * math.pi / count),
                z,
            ]
            for a in range(count)
        ]
    for i in range(count):
        k = (i + 1) % count
        faces += [
            [i, k, count + k, count + i],
            [2 * count + k, 2 * count + i, 3 * count + i, 3 * count + k],
            [2 * count + i, 2 * count + k, k, i],
            [count + i, count + k, 3 * count + k, 3 * count + i],
        ]
        points = np.array(
            [
                verts[t]
                for t in [
                    i,
                    k,
                    count + k,
                    count + i,
                    2 * count + i,
                    2 * count + k,
                    3 * count + k,
                    3 * count + i,
                ]
            ]
        )
        hull = ConvexHull(points)
        collider(stage, f"/Model/guide_collision_{i}", points, hull.simplices)
        lo, hi = points.min(0), points.max(0)
        p["parts"].append(dict(box(f"guide_collision_{i}", hi - lo, (hi + lo) / 2), visible=False))
    mesh(stage, "/Model/continuous_guide", verts, faces, [0.5, 0.55, 0.60])
    # A machined cantilever bracket joins the source laboratory stand to the guide.
    vertices, facets = bevel([0.172, 0.024, 0.020], [0.245, 0.1, 1.560], 0.004)
    collider(
        stage, "/Model/release_bracket", vertices, facets, visible=True, color=(0.22, 0.25, 0.29)
    )
    p["parts"].append(
        dict(box("release_bracket", [0.172, 0.024, 0.020], [0.245, 0.1, 1.560]), visible=False)
    )
    save(
        folder,
        stage,
        data,
        record,
        dict(
            authorship="ArtVIP laboratory stand retained; new continuous machined guide and release bracket",
            real_world_analogue="laboratory free-fall apparatus with mechanical release",
            reference="https://www.pasco.com/products/item/free-fall-apparatus",
            not_vendor_CAD=True,
            release="existing motor-driven sliding plate at 27 s; no magnetic material assumption",
            lower_guide_removed=True,
        ),
    )


def grip_revision(repo):
    root = repo / "assets/models/mechanisms/catch_assembly/variants"
    for n in ["00001", "00002", "00003"]:
        folder, stage, data, record = clone(
            root, "task51_plain_mug_" + n, "task51_plain_mug_" + n, version=2
        )
        p = data["parameters"]
        p["grasp_local_offset_m"][2] = 0.105
        p["grasp_offset_m"] = 0.105
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                prim.AddAppliedSchema("PhysxCollisionAPI")
                for key in ["torsionalPatchRadius", "minTorsionalPatchRadius"]:
                    prim.CreateAttribute("physxCollision:" + key, Sdf.ValueTypeNames.Float).Set(
                        0.008
                    )
        mat = UsdPhysics.MaterialAPI(stage.GetPrimAtPath("/Model/contact_material"))
        mat.CreateStaticFrictionAttr(0.9)
        mat.CreateDynamicFrictionAttr(0.7)
        save(
            folder,
            stage,
            data,
            record,
            dict(
                authorship="move grasp to original upper handle; keep the source handle without adapters",
                grasp_reference_z_m=0.105,
                friction_nominal=[0.9, 0.7],
                torsional_patch_radius_m=0.008,
                physical_status="nominal contact approximation for rubber gripper on mug; not measured",
            ),
        )


def gate_revision(repo):
    root = repo / "assets/models/mechanisms/catch_assembly/variants"
    folder, stage, data, record = clone(root, "ball_release_gate", "task51_metal_shutter")
    for child in list(stage.GetPrimAtPath("/Model/moving").GetChildren()):
        stage.RemovePrim(child.GetPath())
    vertices, faces = bevel([0.070, 0.070, 0.010], amount=0.0007)
    collider(
        stage, "/Model/moving/metal_blade", vertices, faces, visible=True, color=(0.28, 0.32, 0.36)
    )
    data["parameters"]["moving_parts"] = [
        dict(box("blade_bounds", [0.070, 0.070, 0.010]), visible=False)
    ]
    save(
        folder,
        stage,
        data,
        record,
        dict(
            authorship="single machined metal-finish sliding release blade replacing the source wood-block plate",
            geometry="one closed beveled convex visual/collider mesh",
            joint="original X prismatic joint, 100 mm stroke, original drive and 27 s release timing retained",
        ),
    )


def build_whole_cups(repo, recipe):
    root = repo / "assets/models/mechanisms/catch_assembly"
    for number, scale in recipe["cup_source_scales"].items():
        folder, stage, data, record = clone(
            root / "variants", "mug_" + number, "task51_whole_mug_" + number
        )
        p = data["parameters"]
        unwanted = ("extension_", "stabilizer_", "grip_coating_")
        for child in list(stage.GetDefaultPrim().GetChildren()):
            if child.GetName().startswith(unwanted):
                stage.RemovePrim(child.GetPath())
        p["parts"] = [v for v in p["parts"] if not v["name"].startswith(unwanted)]
        stage.DefinePrim("/Model/source_cup", "Xform")
        layer = stage.GetRootLayer()
        for child in list(stage.GetDefaultPrim().GetChildren()):
            if child.GetName() in {"source_cup", "contact_material"}:
                continue
            Sdf.CopySpec(layer, child.GetPath(), layer, "/Model/source_cup/" + child.GetName())
            stage.RemovePrim(child.GetPath())
        factor = scale / 0.84
        normalization = UsdGeom.Xformable(stage.GetPrimAtPath("/Model/source_cup"))
        normalization.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.005 * (factor - 1)))
        normalization.AddScaleOp().Set(Gf.Vec3f(factor))
        normalization.AddRotateZOp().Set(180.0)
        for item in p["parts"]:
            item["half_size"] = (np.asarray(item["half_size"]) * factor).tolist()
            center = np.asarray(item["position"]) * factor + [0, 0, 0.005 * (factor - 1)]
            center[:2] *= -1
            item["position"] = center.tolist()
        visible = [
            v
            for v in stage.Traverse()
            if v.IsA(UsdGeom.Mesh) and str(v.GetPath()).startswith("/Model/source_cup/cup/")
        ]
        tri = source_triangles(stage, visible)
        vertices = tri.reshape(-1, 3)
        low, high = vertices.min(0), vertices.max(0)
        signed = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
        com = np.sum(tri.sum(1) * signed[:, None], axis=0) / (4 * signed.sum())
        if abs(signed.sum()) < 1e-9 or not np.all((com >= low) & (com <= high)):
            raise ValueError("Invalid source geometry volume or center of mass")
        source_metadata = json.loads(
            (root / "sources" / ("Rigid_mug_" + number) / "metadata.json").read_text()
        )
        mass = float(source_metadata["physics"]["mass"]) * scale**3
        size = high - low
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
        )
        p.update(
            mass_kg=mass,
            center_of_mass_m=com.tolist(),
            inertia_diagonal_kg_m2=inertia.tolist(),
            half_size=np.maximum(abs(low), abs(high)).tolist(),
            grasp_local_offset_m=recipe["grasp_reference_m"],
            grasp_offset_m=recipe["grasp_reference_m"][2],
            place_offset_m=0.06,
            initial_orientation_wxyz=[0, 0, 0, 1],
            mesh_attachment_min_cells=1,
            collision_geometry_status="source-derived USD convex hulls; parts are annotations",
        )
        api = UsdPhysics.MassAPI(stage.GetDefaultPrim())
        api.CreateMassAttr(mass)
        api.CreateCenterOfMassAttr(Gf.Vec3f(*com))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
        material = UsdPhysics.MaterialAPI(stage.GetPrimAtPath("/Model/contact_material"))
        material.CreateStaticFrictionAttr(0.9)
        material.CreateDynamicFrictionAttr(0.7)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                prim.AddAppliedSchema("PhysxCollisionAPI")
                for key in ("torsionalPatchRadius", "minTorsionalPatchRadius"):
                    prim.CreateAttribute("physxCollision:" + key, Sdf.ValueTypeNames.Float).Set(
                        0.008
                    )
        record["sources"] = [v for v in record["sources"] if v["id"] == "Rigid_mug_" + number]
        record["adaptations"] = [v for v in record["adaptations"] if v.get("component") == "cup"]
        save(
            folder,
            stage,
            data,
            record,
            dict(
                authorship="whole source cup without grip frame, pads or stabilizer foot",
                source_topology_preserved=True,
                uniform_source_scale=scale,
                normalization_yaw_degrees=180,
                root_initial_orientation_wxyz=[0, 0, 0, 1],
                grasp="existing robot fingers pinch upper cup body from a side-back direction",
                grasp_reference_m=recipe["grasp_reference_m"],
                no_added_grasp_geometry=True,
                nominal_source_scaled_mass_kg=mass,
                center_of_mass_status="uniform-density signed source-surface estimate, not measured",
                inertia_status="nominal bounding-box estimate, not measured",
                nominal_friction=[0.9, 0.7],
                nominal_torsional_patch_radius_m=0.008,
            ),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    ap.add_argument("--grip-revision", action="store_true")
    ap.add_argument("--gate-revision", action="store_true")
    ap.add_argument("--whole-cups", action="store_true")
    a = ap.parse_args()
    repo = a.repo.resolve()
    if a.whole_cups:
        recipe = yaml.safe_load(
            (
                repo / "assets/models/mechanisms/catch_assembly/designs/task51_whole_recipe.yaml"
            ).read_text()
        )
        build_whole_cups(repo, recipe)
    else:
        (gate_revision if a.gate_revision else grip_revision if a.grip_revision else build)(repo)
