"""Reuse laboratory meshes and author robot-compatible mixing asset families."""

import argparse
import json
import math
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.package import refresh_dependencies

ROOT = Path(__file__).resolve().parents[2]
DESIGNS = ("low_spout", "low_plain", "tall_spout", "tall_plain", "heavy_wall")
GRIPS = ("round", "oval", "hexagonal", "flat_sleeve", "stepped")
STANDS = ("four_post", "two_post", "rear_frame", "round_base", "wide_feet")
COLORS = {
    "white": (0.85, 0.87, 0.86),
    "graphite": (0.16, 0.19, 0.20),
    "blue": (0.04, 0.20, 0.38),
    "green": (0.17, 0.42, 0.30),
    "orange": (0.75, 0.31, 0.10),
}
TEXTURES = ("molded_polymer", "pebbled_polymer", "powder_coat", "satin_enamel", "brushed_metal")


def part(name, half, pos, color=(0.6, 0.65, 0.65), **kw):
    return dict(name=name, half_size=list(half), position=list(pos), color=list(color), **kw)


def mesh_copy(stage, path, source, transform):
    src = Usd.Stage.Open(str(source))
    m = UsdGeom.Mesh(src.GetDefaultPrim())
    out = UsdGeom.Mesh.Define(stage, path)
    points = transform(np.array(m.GetPointsAttr().Get(), dtype=float))
    out.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    out.CreateFaceVertexCountsAttr(m.GetFaceVertexCountsAttr().Get())
    out.CreateFaceVertexIndicesAttr(m.GetFaceVertexIndicesAttr().Get())
    out.CreateSubdivisionSchemeAttr("none")
    out.CreateDoubleSidedAttr(True)
    return out


def plain_beaker(stage, source, radius, height):
    """Revolve the source's unspouted cross-section, preserving both glass surfaces."""
    original = Usd.Stage.Open(str(source))
    mesh = UsdGeom.Mesh(original.GetDefaultPrim())
    a = np.asarray(mesh.GetPointsAttr().Get())
    selected = set(np.where((a[:, 0] > 0.01) & (abs(a[:, 1]) < 1e-5))[0])
    adjacency = {i: set() for i in selected}
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    offset = 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        face = indices[offset : offset + count]
        offset += count
        for x, y in zip(face, face[1:] + face[:1]):
            if x in selected and y in selected:
                adjacency[x].add(y)
                adjacency[y].add(x)
    chain = [min(selected, key=lambda i: a[i, 2])]
    while len(chain) < len(selected):
        following = adjacency[chain[-1]] - set(chain)
        if len(following) != 1:
            raise ValueError("Source beaker cross-section is not an unambiguous chain")
        chain.append(following.pop())
    profile = a[chain][:, [0, 2]] * [radius, height]
    n, count = 64, len(profile)
    points = [
        (r * math.cos(i * 2 * math.pi / n), r * math.sin(i * 2 * math.pi / n), z)
        for i in range(n)
        for r, z in profile
    ]
    faces = [
        [i * count + j, ((i + 1) % n) * count + j, ((i + 1) % n) * count + j + 1, i * count + j + 1]
        for i in range(n)
        for j in range(count - 1)
    ]
    faces += [
        list(reversed([i * count for i in range(n)])),
        [i * count + count - 1 for i in range(n)],
    ]
    out = UsdGeom.Mesh.Define(stage, "/Model/glass/geometry")
    out.CreatePointsAttr(points)
    out.CreateFaceVertexCountsAttr([len(f) for f in faces])
    out.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    out.CreateSubdivisionSchemeAttr("none")
    out.CreateDoubleSidedAttr(True)
    return out


def optical(stage, base, folder, name, color, opacity, material_name="Material"):
    mat = UsdShade.Material.Define(stage, base + "/" + material_name)
    shader = UsdShade.Shader.Define(stage, base + "/" + material_name + "/Transmission")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(
        Sdf.AssetPath(os.path.relpath(ROOT / "assets/shared/materials" / (name + ".mdl"), folder)),
        "mdl",
    )
    shader.SetSourceAssetSubIdentifier(name, "mdl")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(base + "/geometry")).Bind(mat)


def finish(stage, parts, folder, texture, color, family, design):
    """Reuse the existing receptacle PBR surfaces with explicit mesh UVs."""
    mat = UsdShade.Material.Define(stage, "/Model/Finish")
    shader = UsdShade.Shader.Define(stage, "/Model/Finish/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*COLORS[color]))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(
        0.65 if texture == "brushed_metal" else 0
    )
    uv = UsdShade.Shader.Define(stage, "/Model/Finish/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    for channel, kind, out in (
        ("normal", Sdf.ValueTypeNames.Normal3f, "rgb"),
        ("roughness", Sdf.ValueTypeNames.Float, "r"),
    ):
        tex = UsdShade.Shader.Define(stage, "/Model/Finish/" + channel)
        tex.CreateIdAttr("UsdUVTexture")
        src = ROOT / f"assets/models/containers/receptacle/surfaces/{texture}_{channel}.png"
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(os.path.relpath(src, folder))
        )
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            uv.ConnectableAPI(), "result"
        )
        if channel == "normal":
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        tex.CreateOutput(
            out, Sdf.ValueTypeNames.Float3 if out == "rgb" else Sdf.ValueTypeNames.Float
        )
        shader.CreateInput(channel, kind).ConnectToSource(tex.ConnectableAPI(), out)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for p in parts:
        if p["name"] == "rod":
            continue
        path = "/Model/" + p["name"] + "/geometry"
        oldmat = UsdShade.Material(stage.GetPrimAtPath("/Model/" + p["name"] + "/Material"))
        half = p["half_size"]
        rounded = p.get("shape") == "cylinder" or (p["name"] == "sleeve" and design == "oval")
        if rounded:
            n = 6 if p["name"] == "sleeve" and design == "hexagonal" else 48
            rx, ry = half[:2]
            pts = [
                (rx * math.cos(i * 2 * math.pi / n), ry * math.sin(i * 2 * math.pi / n), z)
                for z in (-half[2], half[2])
                for i in range(n)
            ]
            faces = [list(reversed(range(n))), list(range(n, 2 * n))]
            faces += [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
            coords = [(i / n, j) for j in (0, 1) for i in range(n)]
        else:
            pts = [
                (x * half[0], y * half[1], z * half[2])
                for x, y, z in (
                    (-1, -1, -1),
                    (1, -1, -1),
                    (1, 1, -1),
                    (-1, 1, -1),
                    (-1, -1, 1),
                    (1, -1, 1),
                    (1, 1, 1),
                    (-1, 1, 1),
                )
            ]
            faces = [
                [0, 3, 2, 1],
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [1, 2, 6, 5],
                [2, 3, 7, 6],
                [3, 0, 4, 7],
            ]
            coords = [(0, 0), (1, 0), (1, 1), (0, 1)] * 6
        stage.RemovePrim(path)
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(pts)
        mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
        mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st",
            Sdf.ValueTypeNames.TexCoord2fArray,
            "vertex" if rounded else "faceVarying",
        ).Set(coords)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        if p.get("collision", True):
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
                oldmat, materialPurpose="physics"
            )


def liquid_mesh(stage, radius):
    # One continuous surface avoids internal horizontal faces and depth fighting.
    stage.RemovePrim("/Model/liquid/geometry")
    mesh = UsdGeom.Mesh.Define(stage, "/Model/liquid/geometry")
    n, rings = 64, 16
    pts = []
    for j in range(rings):
        z = 0.092 * j / (rings - 1)
        r = radius * (0.77 + 0.23 * min(1, z / 0.012))
        pts += [
            (r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z - 0.046)
            for i in range(n)
        ]
    faces = [list(reversed(range(n))), list(range((rings - 1) * n, rings * n))]
    faces += [
        [j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i]
        for j in range(rings - 1)
        for i in range(n)
    ]
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    st.Set([(i / n, j / (rings - 1)) for j in range(rings) for i in range(n)])


def beaker(design, color):
    radius = 0.052 if not design.startswith("tall") else 0.049
    height = 0.120 if not design.startswith("tall") else 0.135
    thickness = 0.0035 if design == "heavy_wall" else 0.002
    inner = radius - thickness
    # Static concave triangle collision follows the reused open glass mesh.
    parts = [part("glass", (radius, radius, height / 2), (0, 0, 0), collision=True)]
    parts.append(
        part(
            "liquid",
            (inner - 0.001, inner - 0.001, 0.046),
            (0, 0, 0.049),
            color=(0, 0, 0),
            collision=False,
            shape="cylinder",
        )
    )
    # A visible bed of pale crystals, distinct from the blue solution.
    for i in range(24):
        a = i * 2.399963229728653
        r = (inner * 0.68) * math.sqrt((i + 0.5) / 24)
        size = 0.0030 + 0.0012 * (i % 4) / 3
        parts.append(
            part(
                f"crystal{i}",
                (size,) * 3,
                (r * math.cos(a), r * math.sin(a), 0.003 + size),
                (0.72, 0.88, 0.96),
                shape="sphere",
                collision=False,
            )
        )
    # Markings are printed in the glass shader, not floating decal geometry.
    params = dict(half_size=[radius, radius, height / 2], parts=parts)
    return params, dict(
        radius_m=radius,
        inner_radius_m=inner,
        height_m=height,
        floor_m=0.003,
        liquid_top_m=0.095,
        marking_color=color,
    )


def tool(design, color):
    params = deepcopy(
        yaml.safe_load(
            (ROOT / "assets/models/objects/compound/parameters/compound_work_2.yaml").read_text()
        )["parameters"]
    )
    params["parts"] = [
        part("sleeve", (0.012, 0.012, 0.019), (0, 0, 0.001), COLORS[color], shape="cylinder"),
        part("collar", (0.020, 0.020, 0.002), (0, 0, -0.018), COLORS[color], shape="cylinder"),
        part("rod", (0.004, 0.004, 0.042), (0, 0, -0.052), (0.88, 0.95, 0.98), shape="cylinder"),
    ]
    # Grasp the sleeve itself; the lower collar only supports the returned tool.
    if design == "oval":
        # The recipe stores its box extents; the explicit USD carries the ellipse.
        params["parts"][0].update(shape="box", half_size=[0.012, 0.015, 0.019])
    elif design == "hexagonal":
        params["parts"][0]["half_size"] = [0.011, 0.011, 0.019]
    elif design == "flat_sleeve":
        params["parts"][0].update(shape="box", half_size=[0.012, 0.009, 0.019])
    elif design == "stepped":
        params["parts"][0]["half_size"] = [0.010, 0.010, 0.019]
        params["parts"].append(
            part("shoulder", (0.014, 0.014, 0.004), (0, 0, -0.011), COLORS[color], shape="cylinder")
        )
    params["mass_kg"] = 0.045
    # Panda's finger-link midpoint is above its contact pads. Raise that target
    # so the pad ends clear the support collar and close on the sleeve instead.
    params["grasp_offset_m"] = 0.052
    params["place_offset_m"] = 0.072
    # Conservative diagonal approximation for the rod plus robot grip adapter.
    params["inertia_diagonal_kg_m2"] = [4.7e-5, 4.7e-5, 6.5e-6]
    return params, dict(
        grip_width_m=2 * params["parts"][0]["half_size"][1],
        tip_local_m=[0, 0, -0.094],
        description="Robot-adapted grip; not an unmodified handheld glass rod",
    )


def stand(design, color):
    params = deepcopy(
        yaml.safe_load(
            (ROOT / "assets/models/furniture/compound/parameters/compound_home_2.yaml").read_text()
        )["parameters"]
    )
    p = params["parts"]
    # Retain the useful split support surfaces, remove the unused tall corner guides.
    p[:] = [x for x in p if x["name"].startswith("support")]
    positions = [(-0.038, -0.038), (-0.038, 0.038), (0.038, -0.038), (0.038, 0.038)]
    if design == "two_post":
        positions = [(-0.038, 0), (0.038, 0)]
    if design == "rear_frame":
        positions = [(-0.038, 0.025), (0.038, 0.025)]
    for i, (x, y) in enumerate(positions):
        p.append(part(f"post{i}", (0.005, 0.005, 0.0475), (x, y, -0.0575), COLORS[color]))
    # Rails connect the support fork to the posts; no floating load-bearing parts.
    for x in (-0.03, 0.03):
        p.append(
            part(
                "rail_n" if x < 0 else "rail_p",
                (0.013, 0.038, 0.004),
                (x, 0, -0.010),
                COLORS[color],
            )
        )
    if design == "round_base":
        p.append(
            part("base", (0.059, 0.059, 0.003), (0, 0, -0.102), COLORS[color], shape="cylinder")
        )
    elif design == "wide_feet":
        for i, x in enumerate((-0.038, 0.038)):
            p.append(part(f"foot{i}", (0.012, 0.05, 0.003), (x, 0, -0.102), COLORS[color]))
    else:
        p.append(part("base", (0.047, 0.047, 0.003), (0, 0, -0.102), COLORS[color]))
    return params, dict(support_local_z_m=0, table_local_z_m=-0.105, clearance_x_m=0.022)


def build_bundle(family, design, texture, color):
    category = "containers" if family == "laboratory_beaker" else "tools"
    variant = f"{design}_{texture}_{color}"
    folder = ROOT / f"assets/models/{category}/{family}/variants/{variant}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    recipe = {"laboratory_beaker": beaker, "stirring_rod": tool, "stirring_stand": stand}[family]
    params, geometry = recipe(design, color)
    role = "movable" if family == "stirring_rod" else "static"
    path = folder / "asset.usd"
    if path.exists():
        path.unlink()
    author(path, EntitySpec(family, role, "template/compound", (0, 0, 0), params), "compound")
    stage = Usd.Stage.Open(str(path))
    if family == "laboratory_beaker":

        def transform(a):
            a[:, :2] *= geometry["radius_m"]
            a[:, 2] *= geometry["height_m"]
            if design == "heavy_wall":
                # Increase actual glass wall thickness, not only collision metadata.
                src = Usd.Stage.Open(
                    str(ROOT / "assets/models/containers/laboratory_beaker/designs/labutopia.usda")
                )
                m = UsdGeom.Mesh(src.GetDefaultPrim())
                ids = list(m.GetFaceVertexIndicesAttr().Get())
                normals = np.zeros_like(a)
                offset = 0
                for count in m.GetFaceVertexCountsAttr().Get():
                    face = ids[offset : offset + count]
                    normal = np.cross(a[face[1]] - a[face[0]], a[face[2]] - a[face[0]])
                    normals[face] += normal
                    offset += count
                inward = np.einsum("ij,ij->i", normals[:, :2], a[:, :2]) < -1e-10
                radii = np.linalg.norm(a[:, :2], axis=1)
                a[inward, :2] *= (1 - 0.0015 / np.maximum(radii[inward], 0.005))[:, None]
            return a

        stage.RemovePrim("/Model/glass/geometry")
        glass = mesh_copy(
            stage,
            "/Model/glass/geometry",
            ROOT / "assets/models/containers/laboratory_beaker/designs/labutopia.usda",
            transform,
        )
        if "plain" in design:
            stage.RemovePrim("/Model/glass/geometry")
            glass = plain_beaker(
                stage,
                ROOT / "assets/models/containers/laboratory_beaker/designs/labutopia.usda",
                geometry["radius_m"],
                geometry["height_m"],
            )
        UsdPhysics.CollisionAPI.Apply(glass.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(glass.GetPrim()).CreateApproximationAttr("none")
        points = np.asarray(glass.GetPointsAttr().Get())
        uv = [Gf.Vec2f(math.atan2(y, x) / (2 * math.pi) % 1, float(z)) for x, y, z in points]
        indices = list(glass.GetFaceVertexIndicesAttr().Get())
        face_uv, inner_faces, offset = [], [], 0
        for face_id, count in enumerate(glass.GetFaceVertexCountsAttr().Get()):
            ids = indices[offset : offset + count]
            offset += count
            values = [uv[i] for i in ids]
            if max(v[0] for v in values) - min(v[0] for v in values) > 0.5:
                values = [Gf.Vec2f(v[0] + (1 if v[0] < 0.5 else 0), v[1]) for v in values]
            face_uv.extend(values)
            face = points[ids]
            normal = np.cross(face[1] - face[0], face[2] - face[0])
            if np.dot(normal[:2], face.mean(axis=0)[:2]) < -1e-12:
                inner_faces.append(face_id)
        UsdGeom.PrimvarsAPI(glass).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
        ).Set(face_uv)
        optical(
            stage,
            "/Model/glass",
            folder,
            "science_process",
            (0.95, 0.98, 1),
            0.06,
            material_name="InnerMaterial",
        )
        optical(stage, "/Model/glass", folder, "marked_glass", COLORS[color], 0.06)
        inner = UsdGeom.Subset.CreateGeomSubset(
            glass, "inner_glass", "face", inner_faces, "materialBind"
        )
        UsdShade.MaterialBindingAPI.Apply(inner.GetPrim()).Bind(
            UsdShade.Material(stage.GetPrimAtPath("/Model/glass/InnerMaterial"))
        )
        UsdShade.Shader(stage.GetPrimAtPath("/Model/glass/Material/Transmission")).CreateInput(
            "tick_spacing_m", Sdf.ValueTypeNames.Float
        ).Set(100e-6 / (math.pi * geometry["inner_radius_m"] ** 2))
        liquid_mesh(stage, geometry["inner_radius_m"] - 0.001)
        optical(stage, "/Model/liquid", folder, "mixing_solution", (0, 0, 0), 0.36)
    else:
        finish(stage, params["parts"], folder, texture, color, family, design)
        if family == "stirring_rod":
            optical(stage, "/Model/rod", folder, "science_process", (0.90, 0.96, 1), 0.55)
    stage.GetRootLayer().Save()
    bounds = (
        UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
        .ComputeWorldBound(stage.GetDefaultPrim())
        .ComputeAlignedRange()
    )
    geometry["bounds_m"] = [list(bounds.GetMin()), list(bounds.GetMax())]
    geometry["dimensions_m"] = list(bounds.GetSize())
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    functions = {
        "laboratory_beaker": [
            "fixed support",
            "open stirring access",
            "reduced dissolution and concentration display",
        ],
        "stirring_rod": ["contact grasp", "immersed stirring", "supported return"],
        "stirring_stand": ["tool support", "pickup and return clearance"],
    }[family]
    meta = dict(
        physics=dict(role=role),
        visual=dict(attributes=dict(design=design, texture=texture, color=color)),
        geometry=dict(units="m", **geometry),
        active={},
        passive=dict(functions=functions),
        limitations=[
            "No CFD or calibrated chemistry; fixed beaker is not validated for pouring.",
            "Material-only variants share geometry, not human appearance approval.",
        ],
    )
    if family == "stirring_rod":
        meta["passive"]["functional"] = {
            "grasp": dict(
                base_link="/Model",
                frame=[[0, 0, params["grasp_offset_m"], 0, 1, 0, 0]],
                reference="Panda finger midpoint",
                consumer="parameters.grasp_offset_m",
                approach_axis=[0, 0, -1],
                closing_axis=[0, 1, 0],
            ),
            "rod_tip": dict(
                base_link="/Model",
                frame=[[0, 0, -0.094, 1, 0, 0, 0]],
                consumer="task.parameters.rod_tip_local_m",
            ),
        }
    elif family == "stirring_stand":
        meta["passive"]["functional"] = {
            "support": dict(
                base_link="/Model",
                frame=[[0, 0, 0, 1, 0, 0, 0]],
                reference="split support top",
                consumer="compound floor_z and place target",
            )
        }
    else:
        stir_height = 0.07 if design.startswith("tall") else 0.055
        meta["passive"]["functional"] = {
            "stirring_region": dict(
                base_link="/Model",
                frame=[[0, 0, stir_height, 1, 0, 0, 0]],
                reference="center of safe stirring orbit",
                consumer="task expert center_m and height_m; metadata is descriptive",
            )
        }
    meta["annotation_convention"] = dict(units="m", frame="owner-link local", quaternion="WXYZ")
    if family == "stirring_rod":
        meta["physics"]["inertia_assumption"] = (
            "Controlled 0.045 kg grip-and-rod approximation shared across designs; "
            "diagonal inertia is not a measured commercial product specification."
        )
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = dict(
        asset_id=family + "_" + variant,
        version=1,
        category="container" if family == "laboratory_beaker" else "tool",
        family=family,
        variant=variant,
        parameters="parameters.yaml",
        metadata="metadata.json",
        usd="asset.usd",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
        units="m_kg_s",
        license="CC-BY-NC-4.0 AND Apache-2.0" if family == "laboratory_beaker" else "Apache-2.0",
        author_script="scripts/build_assets/mixing_assets.py",
        acceptance=dict.fromkeys(("collision_overlay", "functions", "robot_video"), "not_checked"),
    )
    if family == "laboratory_beaker":
        manifest["source"] = "../../../designs/source.json"
        manifest["license_file"] = "../../../designs/DATA_LICENSE.txt"
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    if family == "laboratory_beaker":
        manifest = json.loads((folder / "asset.json").read_text())
        manifest["dependencies"] += [
            "../../../designs/" + f
            for f in ("DATA_LICENSE.txt", "ATTRIBUTION.txt", "source.json", "labutopia.usda")
        ]
        (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def register_families(bundles):
    from rbench.env.scene.assets import AssetLibrary
    from scripts.build_assets.build_asset_index import build
    from scripts.build_assets.package import register

    library = AssetLibrary(ROOT / "assets")
    path = ROOT / "assets/catalog/warehouse/manufactured_designs.yaml"
    catalog = yaml.safe_load(path.read_text())
    combinations_path = path.with_name("manufactured_assets.yaml")
    combinations = yaml.safe_load(combinations_path.read_text())
    for name, rgb in COLORS.items():
        if name in catalog["colors"] and catalog["colors"][name] != list(rgb):
            raise ValueError(f"Refusing to change shared palette {name}")
        catalog["colors"][name] = list(rgb)
    for family, designs, textures, category in (
        ("laboratory_beaker", DESIGNS, ("clear",), "containers"),
        ("stirring_rod", GRIPS, TEXTURES, "tools"),
        ("stirring_stand", STANDS, TEXTURES, "tools"),
    ):
        catalog["families"][family] = dict(
            root=f"models/{category}/{family}",
            designs=list(designs),
            textures=list(textures),
            colors=list(COLORS),
            assets={},
        )
        if family == "laboratory_beaker":
            catalog["families"][family]["texture_exception"] = (
                "Clear glass; color changes exterior identification marks only."
            )
    for folder in bundles:
        meta = json.loads((folder / "asset.json").read_text())
        rel = folder.relative_to(ROOT / "assets").as_posix()
        key = register(library, rel, meta)
        family = folder.parents[2].name
        variant = folder.parent.name
        combinations["assets"][key] = dict(asset=key, bundle=rel)
        catalog["families"][family]["assets"][variant] = dict(asset=key)
    path.write_text(yaml.safe_dump(catalog, sort_keys=False))
    combinations_path.write_text(yaml.safe_dump(combinations, sort_keys=False))
    build(ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Expand after the baseline is validated")
    args = parser.parse_args()
    bundles = []
    for family, designs, textures in (
        ("laboratory_beaker", DESIGNS, ("clear",)),
        ("stirring_rod", GRIPS, TEXTURES),
        ("stirring_stand", STANDS, TEXTURES),
    ):
        for design in designs if args.all else designs[:1]:
            for texture in textures if args.all else textures[:1]:
                for color in COLORS if args.all else ("white",):
                    folder = build_bundle(family, design, texture, color)
                    bundles.append(folder)
                    print(folder.relative_to(ROOT))
    if args.all:
        register_families(bundles)


if __name__ == "__main__":
    main()
