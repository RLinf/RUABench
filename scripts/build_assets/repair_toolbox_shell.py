"""Repair a generated toolbox as an isolated fitted shell and matching pin hinges."""

import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import trimesh
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

VARIANT = "blue_steel_rolled_hinges"
ANCHOR = np.array([0.153, 0, 0.114])
SHIFT = np.array([-0.015, 0, 0.032])


def material(stage, name, color, metallic, roughness):
    m = UsdShade.Material.Define(stage, "/Model/Materials/" + name)
    s = UsdShade.Shader.Define(stage, m.GetPath().AppendChild("Shader"))
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    s.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def mesh(stage, path, vertices, faces, mat, collision=False):
    m = UsdGeom.Mesh.Define(stage, path)
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=int)
    m.CreatePointsAttr([Gf.Vec3f(*p) for p in v])
    m.CreateFaceVertexCountsAttr([3] * len(f))
    m.CreateFaceVertexIndicesAttr(f.ravel().tolist())
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(False)
    m.CreateExtentAttr([Gf.Vec3f(*v.min(0)), Gf.Vec3f(*v.max(0))])
    t = trimesh.Trimesh(v, f, process=False)
    normal = t.vertex_normals[f].copy()
    flat = np.ptp(v[f][:, :, 2], axis=1) < 1e-10
    normal[flat] = t.face_normals[flat, None, :]
    m.CreateNormalsAttr([Gf.Vec3f(*map(float, n)) for n in normal.reshape(-1, 3)])
    m.SetNormalsInterpolation("faceVarying")
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    if collision:
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
        contact(m.GetPrim())
    return m


def contact(prim):
    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.0002)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)


def rounded_ring(hx, hy, radius, z, center_x=-0.153):
    result = []
    for cx, cy, start in [
        (hx - radius, hy - radius, 0),
        (-hx + radius, hy - radius, 90),
        (-hx + radius, -hy + radius, 180),
        (hx - radius, -hy + radius, 270),
    ]:
        for a in np.linspace(start, start + 90, 24, endpoint=False):
            r = math.radians(a)
            result.append([center_x + cx + radius * math.cos(r), cy + radius * math.sin(r), z])
    return np.array(result)


def pressed_lid():
    profiles = [
        (0.1465, 0.1265, 0.012, 0.006),
        (0.1475, 0.1275, 0.013, 0.00575),
        (0.148, 0.128, 0.0135, 0.005),
        (0.148, 0.128, 0.0135, -0.0115),
        (0.14775, 0.12775, 0.01325, -0.01275),
        (0.147, 0.127, 0.0125, -0.0135),
        (0.1465, 0.1265, 0.012, -0.013),
        (0.1465, 0.1265, 0.012, -0.0115),
        (0.1465, 0.1265, 0.012, 0.0045),
    ]
    rings = [rounded_ring(*p) for p in profiles]
    v = np.concatenate(rings).tolist()
    f = []
    n = len(rings[0])
    for j in range(len(rings) - 1):
        for i in range(n):
            a = j * n + i
            b = j * n + (i + 1) % n
            c = (j + 1) * n + (i + 1) % n
            d = (j + 1) * n + i
            f.extend([[a, c, b], [a, d, c]])
    top = len(v)
    v.append([-0.153, 0, 0.006])
    bottom = len(v)
    v.append([-0.153, 0, 0.0045])
    for i in range(n):
        f.append([top, i, (i + 1) % n])
        f.append([bottom, (len(rings) - 1) * n + (i + 1) % n, (len(rings) - 1) * n + i])
    t = trimesh.Trimesh(v, f, process=False)
    trimesh.repair.fix_normals(t)
    assert t.is_watertight and t.is_winding_consistent
    t.apply_translation([0, 0, 0.014])
    return t.vertices, t.faces


def lathe_y(profile, x, z):
    n = 64
    v = []
    f = []
    for y, r in profile:
        for a in np.linspace(0, 2 * math.pi, n, endpoint=False):
            v.append([x + r * math.cos(a), y, z + r * math.sin(a)])
    for j in range(len(profile)):
        j2 = (j + 1) % len(profile)
        for i in range(n):
            a = j * n + i
            b = j * n + (i + 1) % n
            c = j2 * n + (i + 1) % n
            d = j2 * n + i
            f.extend([[a, b, c], [a, c, d]])
    t = trimesh.Trimesh(v, f, process=True)
    trimesh.repair.fix_normals(t)
    return t.vertices, t.faces


def ear_clip(poly):
    poly = np.asarray(poly)
    ids = list(range(len(poly)))
    faces = []
    area = sum(
        poly[(i + 1) % len(poly), 0] * poly[i, 1] - poly[(i + 1) % len(poly), 1] * poly[i, 0]
        for i in range(len(poly))
    )
    if area > 0:
        ids.reverse()

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    while len(ids) > 3:
        for j, b in enumerate(ids):
            a = ids[j - 1]
            c = ids[(j + 1) % len(ids)]
            if cross(poly[a], poly[b], poly[c]) <= 1e-14:
                continue
            if any(
                cross(poly[a], poly[b], poly[k]) >= -1e-14
                and cross(poly[b], poly[c], poly[k]) >= -1e-14
                and cross(poly[c], poly[a], poly[k]) >= -1e-14
                for k in ids
                if k not in (a, b, c)
            ):
                continue
            faces.append([a, b, c])
            ids.pop(j)
            break
        else:
            raise ValueError("Cannot triangulate hinge leaf")
    return np.array(faces + [ids])


def leaf(profile, y, width=0.032):
    p = np.asarray(profile)
    f = ear_clip(p)
    n = len(p)
    v = np.array([[x, y - width / 2, z] for x, z in p] + [[x, y + width / 2, z] for x, z in p])
    faces = []
    faces.extend(f.tolist())
    faces.extend((f[:, ::-1] + n).tolist())
    for i in range(n):
        j = (i + 1) % n
        faces.extend([[i, j, j + n], [i, j + n, i + n]])
    t = trimesh.Trimesh(v, faces, process=False)
    trimesh.repair.fix_normals(t)
    return t.vertices, t.faces


def clip_handle(stage, old):
    src = UsdGeom.Mesh(old.GetPrimAtPath("/Model/moving/visual/textured/textured"))
    pts = np.array(src.GetPointsAttr().Get())
    faces = np.array(src.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    normals = np.array(src.GetNormalsAttr().Get()).reshape(-1, 3, 3)
    uv = np.array(UsdGeom.PrimvarsAPI(src).GetPrimvar("st").Get()).reshape(-1, 3, 2)
    vs = []
    ns = []
    uvs = []
    for fi, face in enumerate(faces):
        if pts[face, 2].max() < 0.016:
            continue
        poly = [np.r_[pts[vi], normals[fi, j], uv[fi, j]] for j, vi in enumerate(face)]
        out = []
        for j, a in enumerate(poly):
            b = poly[(j + 1) % len(poly)]
            ia = a[2] >= 0.016
            ib = b[2] >= 0.016
            if ia:
                out.append(a)
            if ia != ib:
                out.append(a + (0.016 - a[2]) / (b[2] - a[2]) * (b - a))
        for j in range(1, len(out) - 1):
            tri = np.array([out[0], out[j], out[j + 1]])
            xyz = tri[:, :3].copy()
            xyz[:, 2] -= 0.028 * np.clip((0.024 - xyz[:, 2]) / 0.008, 0, 1)
            vs.extend(xyz + SHIFT)
            normal = tri[:, 3:6].copy()
            stretch = (tri[:, 2] > 0.016) & (tri[:, 2] < 0.024)
            normal[stretch, 2] /= 4.5
            normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-12)
            ns.extend(normal)
            uvs.extend(tri[:, 6:8])
    m = UsdGeom.Mesh.Define(stage, "/Model/moving/visual/textured/textured")
    v = np.array(vs)
    m.GetPointsAttr().Set([Gf.Vec3f(*p) for p in v])
    m.GetFaceVertexCountsAttr().Set([3] * (len(v) // 3))
    m.GetFaceVertexIndicesAttr().Set(list(range(len(v))))
    m.GetNormalsAttr().Set([Gf.Vec3f(*map(float, n)) for n in ns])
    m.SetNormalsInterpolation("faceVarying")
    UsdGeom.PrimvarsAPI(m).GetPrimvar("st").Set([Gf.Vec2f(*map(float, p)) for p in uvs])
    UsdGeom.PrimvarsAPI(m).RemovePrimvar("sharp_face")
    m.GetExtentAttr().Set([Gf.Vec3f(*v.min(0)), Gf.Vec3f(*v.max(0))])
    return len(v) // 3


def override_cube(stage, path, center, half):
    prim = stage.GetPrimAtPath(path)
    if prim.IsA(UsdGeom.Mesh):
        m = UsdGeom.Mesh(prim)
        v = np.asarray(m.GetPointsAttr().Get(), dtype=float)
        mat = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
        world = (np.c_[v, np.ones(len(v))] @ mat)[:, :3]
        if "handle_leg" in path:
            world[:, 2] = np.maximum(world[:, 2], 0.016)
            world[:, 2] -= 0.028 * np.clip((0.024 - world[:, 2]) / 0.008, 0, 1)
        world += SHIFT
        v = (np.c_[world, np.ones(len(world))] @ np.linalg.inv(mat))[:, :3]
        m.GetPointsAttr().Set([Gf.Vec3f(*x) for x in v])
        m.GetExtentAttr().Set([Gf.Vec3f(*v.min(0)), Gf.Vec3f(*v.max(0))])
        contact(prim)
        return
    cube = UsdGeom.Cube(prim)
    assert cube
    xf = UsdGeom.Xformable(cube)
    xf.ClearXformOpOrder()
    parent = UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())
    local_center = parent.GetInverse().Transform(Gf.Vec3d(*center))
    xf.AddTranslateOp().Set(local_center)
    xf.AddScaleOp().Set(Gf.Vec3f(*half))
    cube.GetSizeAttr().Set(2)
    contact(cube.GetPrim())


def thin_wall(stage, path, center, half):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(2)
    x = UsdGeom.Xformable(cube)
    x.AddTranslateOp().Set(Gf.Vec3d(*center))
    x.AddScaleOp().Set(Gf.Vec3f(*half))
    UsdGeom.Imageable(cube).CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    contact(cube.GetPrim())


def clean_rear_shell(stage):
    m = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/visual/textured/textured"))
    v = np.asarray(m.GetPointsAttr().Get(), dtype=float)
    f = np.asarray(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    mask = v[:, 0] > 0.130
    upper = mask & (v[:, 2] > 0.1175)
    v[mask, 0] = 0.1458 + 0.0002 * (v[mask, 0] - 0.130) / 0.016
    v[upper, 2] = 0.1175 + 0.02 * (v[upper, 2] - 0.1175)
    m.GetPointsAttr().Set([Gf.Vec3f(*p) for p in v])
    m.GetExtentAttr().Set([Gf.Vec3f(*v.min(0)), Gf.Vec3f(*v.max(0))])
    n = np.asarray(m.GetNormalsAttr().Get(), dtype=float).reshape(-1, 3, 3)
    n[mask[f], 0] /= 0.0125
    n[upper[f], 2] /= 0.02
    n /= np.maximum(np.linalg.norm(n, axis=2)[:, :, None], 1e-12)
    m.GetNormalsAttr().Set([Gf.Vec3f(*x) for x in n.reshape(-1, 3)])
    face_mask = (v[f][:, :, 0] > 0.100).any(axis=1)
    subset = UsdGeom.Subset.Define(stage, m.GetPath().AppendChild("RepairedRearPaint"))
    subset.CreateElementTypeAttr("face")
    subset.CreateIndicesAttr(np.flatnonzero(face_mask).tolist())
    subset.CreateFamilyNameAttr("materialBind")
    UsdGeom.Subset.SetFamilyType(UsdGeom.Imageable(m), "materialBind", "nonOverlapping")
    paint = material(stage, "RepairedRearBlue", (0.022, 0.085, 0.16), 0.72, 0.30)
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(paint)
    UsdShade.MaterialBindingAPI(subset.GetPrim()).GetDirectBindingRel().SetMetadata(
        "bindMaterialAs", "strongerThanDescendants"
    )
    return {
        "compressed_vertices": int(mask.sum()),
        "old_tabs_compressed": int(upper.sum()),
        "preserved_topology_and_uv": True,
    }


def build(root):
    sources = {
        "box": root / "assets/models/containers/toolbox/variants/blue_steel/v2",
        "lid": root / "assets/models/mechanisms/toolbox_lid/variants/blue_steel/v2",
    }
    targets = {k: p.parent.parent / VARIANT / "v5" for k, p in sources.items()}
    stages = {}
    parameters = {}
    record = {}
    for k, p in sources.items():
        out = targets[k]
        out.mkdir(parents=True, exist_ok=False)
        s = Usd.Stage.CreateNew(str(out / "asset.usd"))
        model = UsdGeom.Xform.Define(s, "/Model").GetPrim()
        model.GetReferences().AddReference(os.path.relpath(p / "asset.usd", out), "/Model")
        s.SetDefaultPrim(model)
        UsdGeom.SetStageMetersPerUnit(s, 1)
        UsdGeom.SetStageUpAxis(s, "Z")
        stages[k] = s
        parameters[k] = yaml.safe_load((p / "parameters.yaml").read_text())
    record["rear_shell_repair"] = clean_rear_shell(stages["box"])
    old = Usd.Stage.Open(str(sources["lid"] / "asset.usd"))
    record["retained_handle_triangles"] = clip_handle(stages["lid"], old)
    paint = material(stages["lid"], "PowderCoatedBlue", (0.022, 0.085, 0.16), 0.72, 0.30)
    v, f = pressed_lid()
    mesh(stages["lid"], "/Model/moving/visual/PressedLid", v, f, paint)
    for k, s in stages.items():
        metal = material(s, "BrushedStainless", (0.48, 0.51, 0.54), 0.95, 0.24)
        for i, y in enumerate([-0.080, 0.080]):
            base = "/Model/hinges" if k == "box" else "/Model/moving/visual/hinges"
            profile = (
                [
                    (0.1464, 0.101),
                    (0.1478, 0.101),
                    (0.1478, 0.112),
                    (0.153, 0.112),
                    (0.153, 0.114),
                    (0.1515, 0.114),
                    (0.1464, 0.113),
                ]
                if k == "box"
                else [
                    (0.133, 0.134),
                    (0.145, 0.134),
                    (0.153, 0.115),
                    (0.153, 0.1138),
                    (0.1515, 0.1138),
                    (0.1445, 0.1328),
                    (0.133, 0.1328),
                ]
            )
            v, f = leaf(profile, y)
            if k == "lid":
                v -= ANCHOR
            mesh(s, f"{base}/hinge{i}/leaf", v, f, metal)
            for j in range(5):
                if (j % 2 == 0) != (k == "box"):
                    continue
                yl = y - 0.016 + j * 0.0064 + 0.00015
                yh = yl + 0.0061
                v, f = lathe_y(
                    [
                        (yl, 0.0037),
                        (yl + 0.0003, 0.004),
                        (yh - 0.0003, 0.004),
                        (yh, 0.0037),
                        (yh, 0.00235),
                        (yl, 0.00235),
                    ],
                    0.153,
                    0.114,
                )
                if k == "lid":
                    v -= ANCHOR
                mesh(s, f"{base}/hinge{i}/knuckle{j}", v, f, metal)
            if k == "box":
                v, f = lathe_y(
                    [
                        (y - 0.0175, 0),
                        (y - 0.0175, 0.0026),
                        (y - 0.0168, 0.0022),
                        (y + 0.0168, 0.0022),
                        (y + 0.0175, 0.0026),
                        (y + 0.0175, 0),
                    ],
                    0.153,
                    0.114,
                )
                mesh(s, f"{base}/hinge{i}/pin", v, f, metal)
    s = stages["lid"]
    p = parameters["lid"]["parameters"]
    p["half_size"] = [0.31, 0.14]
    p["handle_offset_m"] = (np.array(p["handle_offset_m"]) + SHIFT).tolist()
    p["center_of_mass_m"] = [-0.153, 0, 0.017]
    for part in p["moving_parts"]:
        if part["name"] == "panel":
            part["position"] = [-0.153, 0, 0.01925]
            part["half_size"] = [0.148, 0.128, 0.00075]
        else:
            part["position"] = (np.array(part["position"]) + SHIFT).tolist()
        override_cube(
            s, "/Model/moving/" + part["name"] + "/geometry", part["position"], part["half_size"]
        )
        if part["name"].startswith("handle_leg"):
            prim = s.GetPrimAtPath("/Model/moving/" + part["name"] + "/geometry")
            b = (
                UsdGeom.BBoxCache(0, ["default", "render"])
                .ComputeWorldBound(prim)
                .ComputeAlignedRange()
            )
            low, high = np.array(b.GetMin()), np.array(b.GetMax())
            part["position"] = ((low + high) / 2).tolist()
            part["half_size"] = ((high - low) / 2).tolist()
    walls = [
        ("lip_front", [-0.30025, 0, 0.01025], [0.00075, 0.1265, 0.009]),
        ("lip_back", [-0.00575, 0, 0.01025], [0.00075, 0.1265, 0.009]),
        ("lip_left", [-0.153, -0.12725, 0.01025], [0.1465, 0.00075, 0.009]),
        ("lip_right", [-0.153, 0.12725, 0.01025], [0.1465, 0.00075, 0.009]),
    ]
    for name, c, h in walls:
        thin_wall(s, "/Model/moving/" + name + "/geometry", c, h)
        p["moving_parts"].append(
            {
                "name": name,
                "position": c,
                "half_size": h,
                "visible": False,
                "color": [0.022, 0.085, 0.16],
            }
        )
    mass = UsdPhysics.MassAPI(s.GetPrimAtPath("/Model/moving"))
    mass.GetCenterOfMassAttr().Set(Gf.Vec3f(*p["center_of_mass_m"]))
    for prim in stages["box"].Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            contact(prim)
    record.update(
        hinge_anchor_box_frame_m=ANCHOR.tolist(),
        old_hinge_anchor_box_frame_m=[0.138, 0, 0.126],
        handle_shift_lid_frame_m=SHIFT.tolist(),
        lid_skin_thickness_m=0.0015,
        closed_skirt_clearance_m=0.0005,
        hinge_pin_radius_m=0.0022,
        knuckle_inner_radius_m=0.00235,
        hinge_y_m=[-0.08, 0.08],
        hardware_internal_contact="Visual knuckles and pin follow the physical revolute axis; internal pin contact represented by joint constraint",
        shared_source_edited=False,
        task_default_changed=False,
    )
    for k, out in targets.items():
        stages[k].GetRootLayer().Save()
        parameters[k]["parameters"]["usd_path"] = "asset.usd"
        if k == "box":
            parameters[k]["asset_id"] = "toolbox_blue_steel"
        (out / "parameters.yaml").write_text(yaml.safe_dump(parameters[k], sort_keys=False))
        metadata = json.loads((sources[k] / "metadata.json").read_text())
        metadata["adaptation"] = record
        metadata["acceptance"] = {
            "appearance": "preview_pending",
            "collision": "not_checked",
            "robot_opening": "not_checked",
        }
        metadata["visual"]["attributes"]["variant"] = VARIANT
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
        asset = json.loads((sources[k] / "asset.json").read_text())
        asset.update(
            asset_id=("toolbox_" if k == "box" else "toolbox_lid_") + VARIANT,
            variant=VARIANT,
            version=5,
            files=["asset.usd", "parameters.yaml", "metadata.json", "asset.json"],
            acceptance={
                "collision_overlay": "not_checked",
                "functions": "not_checked",
                "robot_video": "not_checked",
            },
        )
        asset["provenance"]["adaptation"] = (
            "Existing generated body and textured handle retained; continuous pressed cap and paired barrel hinges authored as meshes. No visible cuboid assembly."
        )
        asset["provenance"]["generator"] = "scripts/build_assets/repair_toolbox_shell.py"
        asset["provenance"]["source_asset"] = os.path.relpath(sources[k], out)
        (out / "asset.json").write_text(json.dumps(asset, indent=2))
        from scripts.build_assets.package import refresh_dependencies

        refresh_dependencies(out / "asset.json")
    print(
        json.dumps({"targets": {k: str(v) for k, v in targets.items()}, "record": record}, indent=2)
    )


def finalize_package_records(root):
    for relative in ("containers/toolbox", "mechanisms/toolbox_lid"):
        family = root / "assets/models" / relative
        out = family / "variants" / VARIANT / "v5"
        source_records = sorted((family / "designs/blue_steel").glob("*.json"))
        record = family / "designs" / VARIANT / "repair-v5.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(
            json.dumps(
                {
                    "source_asset": "../../variants/blue_steel/v2/asset.usd",
                    "method": "Retain original generated shell and textured handle; author formed cap and coaxial annular hinge meshes; adapt local collider transforms.",
                    "script": "scripts/build_assets/repair_toolbox_shell.py",
                    "hinge_anchor_box_frame_m": ANCHOR.tolist(),
                    "handle_shift_lid_frame_m": SHIFT.tolist(),
                    "joint_scope": "World-anchored revolute for a fixed box; not a portable assembled toolbox.",
                    "pin_contact": "Represented by revolute constraint, not microscopic metal-on-metal collision.",
                    "source_edited": False,
                },
                indent=2,
            )
            + "\n"
        )
        shutil.copyfile(
            root / "assets/shared/provenance/candidate_HUNYUAN3D_LICENSE.txt", out / "LICENSE.txt"
        )
        metadata = json.loads((out / "metadata.json").read_text())
        metadata["visual"].update(
            usd="asset.usd",
            generator="Hunyuan3D-2.1 source shell and handle; formed mesh and hinge repair",
        )
        stage = Usd.Stage.Open(str(out / "asset.usd"))
        metadata["physics"]["colliders"] = [
            str(p.GetPath())
            for p in stage.Traverse()
            if p.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
        ]
        metadata["active"]["scope"] = (
            "Fixed-scene opening and closing only; whole prop-and-retrieve task requires separate acceptance."
        )
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        asset = json.loads((out / "asset.json").read_text())
        asset["files"] = [
            "asset.usd",
            "parameters.yaml",
            "metadata.json",
            "asset.json",
            "LICENSE.txt",
        ]
        asset["provenance"]["source_records"] = [
            os.path.relpath(p, out) for p in source_records + [record]
        ]
        asset["provenance"]["license_notices"] = ["LICENSE.txt"]
        (out / "asset.json").write_text(json.dumps(asset, indent=2) + "\n")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    build(root)
    finalize_package_records(root)
