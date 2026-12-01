"""Build the reviewed compact stopcock and laboratory stand attribute series.

The rotary mechanism remains passive. Authored geometry, material contact,
native hinge angle and the ordinary HingeSkill determine its actual motion.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.foam_syringe_series import extrude
from scripts.build_assets.geometry import author, physx
from scripts.build_assets.geometry import finish_surface as plain_finish
from scripts.build_assets.mixing_assets import COLORS, ROOT, TEXTURES, part
from scripts.build_assets.package import refresh_dependencies, write_json
from scripts.build_assets.repair_science_collisions import hollow_outlet
from scripts.build_assets.separation_assets import PROFILES

VALVES = ("capsule", "oval_blade", "t_handle", "short_lever", "clipped_disk")
STANDS = ("rect_single", "round_single", "u_single", "twin_rear", "c_frame")
STEEL = (0.57, 0.61, 0.63)
IVORY = (0.88, 0.88, 0.83)
RUBBER = (0.055, 0.06, 0.06)
TABLE_Z = 0.8000000004
FINISH_COLORS = {
    key: tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb)
    for key, rgb in COLORS.items()
}
SOURCES = [
    {
        "url": "https://www.dwk.com/laboratory-products/funnels",
        "use": "Glass separating vessel and PTFE stopcock construction; custom robot-accessible key geometry.",
    },
    {
        "url": "https://www.buerkle.de/en/funnel-stand-for-two-funnels_p9622-0200",
        "use": "Weighted base, metal post, adjustable holder and support-ring construction; custom footprints.",
    },
]


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def rounded_rectangle(hx, hy, radius):
    points = []
    for cx, cy, start in [
        (hx - radius, hy - radius, 0),
        (-hx + radius, hy - radius, 90),
        (-hx + radius, -hy + radius, 180),
        (hx - radius, -hy + radius, 270),
    ]:
        for angle in np.linspace(start, start + 90, 25):
            a = math.radians(float(angle))
            points.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))
    return np.asarray(points)


def smooth_extrusion_sides(mesh):
    """Smooth round side walls while retaining flat caps and actual sharp corners."""
    vertices = np.asarray(mesh.GetPointsAttr().Get(), float)
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    count = len(vertices) // 2
    polygon = vertices[:count, :2]
    edge = np.roll(polygon, -1, axis=0) - polygon
    normals2 = np.c_[edge[:, 1], -edge[:, 0]]
    normals2 /= np.linalg.norm(normals2, axis=1)[:, None]
    normals = np.asarray(mesh.GetNormalsAttr().Get(), float).reshape(-1, 3, 3)
    for i, face in enumerate(faces):
        if np.ptp(vertices[face, 2]) < 1e-9:
            continue
        for j, index in enumerate(face):
            k = int(index % count)
            previous, following = normals2[k - 1], normals2[k]
            if np.dot(previous, following) > math.cos(math.radians(20)):
                n = previous + following
                normals[i, j] = (n[0] / np.linalg.norm(n), n[1] / np.linalg.norm(n), 0)
    mesh.GetNormalsAttr().Set(normals.reshape(-1, 3).tolist())


def cylinder(name, radius, length, center, color=STEEL, direction=(0, 0, 1), **kw):
    q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*direction)).GetQuat()
    return part(
        name,
        (radius, radius, length / 2),
        center,
        color,
        shape="cylinder",
        orientation_wxyz=[q.GetReal(), *q.GetImaginary()],
        **kw,
    )


def bar_between(name, a, b, radius=0.004, color=STEEL):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return cylinder(
        name,
        radius,
        float(np.linalg.norm(b - a)),
        ((a + b) / 2).tolist(),
        color,
        tuple((b - a) / np.linalg.norm(b - a)),
    )


def replace_extrusion(stage, base, polygon, half_depth, axes=(0, 1, 2), dynamic=False):
    """A watertight rounded outline with the same visible and collision boundary."""
    path = base + "/geometry"
    stage.RemovePrim(path)
    mesh = extrude(stage, path, polygon, half_depth)
    smooth_extrusion_sides(mesh)
    if axes != (0, 1, 2):
        points = np.asarray(mesh.GetPointsAttr().Get())[:, list(axes)]
        mesh.GetPointsAttr().Set(points.astype(float).tolist())
        normals = np.asarray(mesh.GetNormalsAttr().Get())[:, list(axes)]
        mesh.GetNormalsAttr().Set(normals.astype(float).tolist())
        if round(float(np.linalg.det(np.eye(3)[:, list(axes)]))) < 0:
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            mesh.GetFaceVertexIndicesAttr().Set(faces[:, ::-1].ravel().tolist())
            uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
            coordinates = np.asarray(uv.Get()).reshape(-1, 3, 2)
            uv.Set(coordinates[:, ::-1].reshape(-1, 2).astype(float).tolist())
            normals = np.asarray(mesh.GetNormalsAttr().Get()).reshape(-1, 3, 3)
            mesh.GetNormalsAttr().Set(normals[:, ::-1].reshape(-1, 3).astype(float).tolist())
    UsdPhysics.MeshCollisionAPI(mesh).CreateApproximationAttr("convexHull" if dynamic else "none")
    return mesh


def annulus(stage, path, inner, outer, half_depth, *, axis="z", elliptic=1.0):
    """Static annular shell, retaining its actual open axial bore."""
    count = 64
    points = []
    for radius in (outer, inner):
        for z in (-half_depth, half_depth):
            for i in range(count):
                a = 2 * math.pi * i / count
                p = (
                    radius * math.cos(a),
                    radius * math.sin(a) * (elliptic if radius == outer else 1),
                    z,
                )
                points.append((p[2], p[0], p[1]) if axis == "x" else p)
    faces = []
    for i in range(count):
        j = (i + 1) % count
        faces.extend(
            [
                [i, j, count + j, count + i],
                [2 * count + j, 2 * count + i, 3 * count + i, 3 * count + j],
                [i, 2 * count + i, 2 * count + j, j],
                [count + j, 3 * count + j, 3 * count + i, count + i],
            ]
        )
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        [(i % count / count, (i // count) % 2) for i in range(len(points))]
    )
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
    physx(
        mesh.GetPrim(),
        "PhysxCollisionAPI",
        {
            "physxCollision:contactOffset": (Sdf.ValueTypeNames.Float, 0.00015),
            "physxCollision:restOffset": (Sdf.ValueTypeNames.Float, 0.0),
        },
    )
    material = UsdShade.Material(
        stage.GetPrimAtPath(str(mesh.GetPath().GetParentPath()) + "/Material")
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material, materialPurpose="physics")
    return mesh


def surface(stage, folder, paths, texture, color):
    """Bind existing real normal/roughness maps without changing the geometry."""
    material = UsdShade.Material.Define(stage, "/Model/Coating")
    shader = UsdShade.Shader.Define(stage, "/Model/Coating/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*FINISH_COLORS[color])
    )
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(
        0.75 if texture == "brushed_metal" else 0
    )
    uv = UsdShade.Shader.Define(stage, "/Model/Coating/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    for channel, kind, output in [
        ("normal", Sdf.ValueTypeNames.Normal3f, "rgb"),
        ("roughness", Sdf.ValueTypeNames.Float, "r"),
    ]:
        node = UsdShade.Shader.Define(stage, "/Model/Coating/" + channel)
        node.CreateIdAttr("UsdUVTexture")
        source = ROOT / f"assets/models/containers/receptacle/surfaces/{texture}_{channel}.png"
        node.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(os.path.relpath(source, folder))
        )
        node.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        node.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        node.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        node.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            uv.ConnectableAPI(), "result"
        )
        if channel == "normal":
            node.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            node.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        node.CreateOutput(
            output, Sdf.ValueTypeNames.Float3 if output == "rgb" else Sdf.ValueTypeNames.Float
        )
        shader.CreateInput(channel, kind).ConnectToSource(node.ConnectableAPI(), output)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for path in paths:
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path + "/geometry")).Bind(material)


def recess_visible_spindle(stage):
    """Retain the exact physical cylinder while burying its visible end caps."""
    base = "/Model/moving/spindle"
    source = base + "/geometry"
    target = base + "/collider"
    layer = stage.GetRootLayer()
    Sdf.CopySpec(layer, source, layer, target)
    UsdGeom.Imageable(stage.GetPrimAtPath(target)).CreateVisibilityAttr().Set("invisible")
    visual = stage.GetPrimAtPath(source)
    visual.RemoveAPI(UsdPhysics.CollisionAPI)
    cylinder = UsdGeom.Cylinder(visual)
    cylinder.GetHeightAttr().Set(cylinder.GetHeightAttr().Get() - 0.002)


def valve_spec(design, shaft_length=0.060):
    if design == "t_handle":
        shaft_length += 0.020
    if design == "oval_blade":
        outline = [
            (0.012 * math.cos(a), 0.021 * math.sin(a))
            for a in np.linspace(0, 2 * math.pi, 64, endpoint=False)
        ]
    elif design == "clipped_disk":
        outline = [
            (-0.010, -0.016),
            (0.010, -0.016),
            (0.016, -0.010),
            (0.016, 0.010),
            (0.010, 0.016),
            (-0.010, 0.016),
            (-0.016, 0.010),
            (-0.016, -0.010),
        ]
    elif design == "t_handle":
        outline = rounded_rectangle(0.006, 0.022, 0.003)
    elif design == "short_lever":
        outline = rounded_rectangle(0.008, 0.020, 0.004)
    else:
        outline = rounded_rectangle(0.009, 0.020, 0.0085)
    offset_z = -0.013 if design == "short_lever" else 0
    limits = np.max(np.abs(outline), axis=0)
    grip = part(
        "handle",
        (0.004, float(limits[0]), float(limits[1])),
        (shaft_length, 0, offset_z),
        COLORS["graphite"],
        physics_material=dict(static_friction=0.85, dynamic_friction=0.7, restitution=0),
        contact_offset_m=0.00015,
    )
    moving = [
        cylinder(
            "spindle",
            0.0035,
            shaft_length + 0.012,
            ((shaft_length - 0.004) / 2, 0, 0),
            direction=(1, 0, 0),
            contact_offset_m=0.00015,
        ),
        grip,
    ]
    fixed = [
        part("body", (0.010, 0.010, 0.012), (0, 0, 0), IVORY),
        cylinder("outlet_tip", 0.003, 0.007, (0, 0, -0.0155), IVORY, collision=False),
    ]
    polygon = np.asarray(outline)
    area = abs(
        float(
            np.sum(
                polygon[:, 0] * np.roll(polygon[:, 1], -1)
                - polygon[:, 1] * np.roll(polygon[:, 0], -1)
            )
            / 2
        )
    )
    shaft_volume = math.pi * 0.0035**2 * (shaft_length + 0.012)
    polymer_volume = (area - math.pi * 0.0035**2) * 0.008
    moving_mass = 7800 * shaft_volume + 1200 * polymer_volume
    p = dict(
        axis=[1, 0, 0],
        angle_limits_rad=[-1.65, 0.03],
        initial_angle_rad=0,
        mass_kg=moving_mass,
        half_size=[shaft_length + 0.008, 0.035],
        joint_stiffness=0,
        joint_damping=0.08,
        effort_limit_nm=0.5,
        handle_offset_m=[shaft_length, 0, offset_z],
        moving_parts=moving,
        fixed_parts=fixed,
    )
    return p, outline


def mounting_geometry(profile, separator_z):
    """Choose a lower tapered support location, using actual glass outer radius."""
    if profile == PROFILES["cylindrical"]:
        z = 0.060
    else:
        maximum = max(r for _, r in profile)
        target = 0.89 * maximum
        z = next(
            z0 + (target - r0) * (z1 - z0) / (r1 - r0)
            for (z0, r0), (z1, r1) in zip(profile, profile[1:])
            if r0 <= target <= r1 and r1 > r0
        )
    radius = next(
        r0 + (z - z0) * (r1 - r0) / (z1 - z0)
        for (z0, r0), (z1, r1) in zip(profile, profile[1:])
        if z0 <= z <= z1
    )
    return separator_z + z - TABLE_Z, radius + 0.0012


def stand_spec(design, profile, separator_z):
    ring_top, inner = mounting_geometry(profile, separator_z)
    ring_mid = ring_top - 0.002
    base_half = (0.082, 0.067, 0.006)
    items = [part("base", base_half, (-0.012, 0, 0.006), COLORS["graphite"])]
    outlines = {}
    if design == "round_single":
        outlines["base"] = [
            (0.080 * math.cos(a), 0.080 * math.sin(a))
            for a in np.linspace(0, 2 * math.pi, 96, endpoint=False)
        ]
    elif design == "u_single":
        # One simple concave polygon; the open mouth remains open in collision.
        outlines["base"] = [
            (-0.082, -0.067),
            (0.082, -0.067),
            (0.082, -0.042),
            (-0.038, -0.042),
            (-0.038, 0.042),
            (0.082, 0.042),
            (0.082, 0.067),
            (-0.082, 0.067),
        ]
    else:
        outlines["base"] = rounded_rectangle(base_half[0], base_half[1], 0.009)
    rear = (-0.072, 0.037)
    if design == "c_frame":
        height = max(ring_mid + 0.022, separator_z + profile[-1][0] - TABLE_Z + 0.010)
        back_y = 0.044
        polygon = [(-0.086, 0.012), (-0.086, height - 0.020)]
        polygon += [
            (-0.066 + 0.020 * math.cos(a), height - 0.020 + 0.020 * math.sin(a))
            for a in np.linspace(math.pi, math.pi / 2, 25)[1:]
        ]
        polygon += [(-0.010, height), (-0.010, height - 0.013), (-0.060, height - 0.013)]
        polygon += [
            (-0.060 + 0.011 * math.cos(a), height - 0.024 + 0.011 * math.sin(a))
            for a in np.linspace(math.pi / 2, math.pi, 25)[1:]
        ]
        polygon += [(-0.071, 0.012)]
        # Extruded in XZ, thickness along Y, located behind the fluid view.
        items.append(part("spine", (0.044, 0.008, height / 2), (0, back_y, 0), COLORS["graphite"]))
        outlines["spine"] = polygon
        side_x = -inner - 0.005
        items.append(
            bar_between("rear_arm", (-0.010, back_y, ring_mid), (side_x, back_y, ring_mid))
        )
        items.append(bar_between("ring_arm", (side_x, back_y, ring_mid), (side_x, 0, ring_mid)))
        pin_top = height - 0.006
        items.append(
            cylinder(
                "upper_pin", 0.006, pin_top - ring_mid, (-0.010, back_y, (pin_top + ring_mid) / 2)
            )
        )
    else:
        posts = [rear] if design != "twin_rear" else [(-0.072, -0.040), (-0.072, 0.040)]
        for i, (x, y) in enumerate(posts):
            bottom = 0.012
            top = max(ring_mid + 0.026, separator_z + profile[-1][0] - TABLE_Z + 0.010)
            items.append(cylinder(f"post_{i}", 0.0055, top - bottom, (x, y, (top + bottom) / 2)))
            items.append(cylinder(f"collar_{i}", 0.010, 0.020, (x, y, ring_mid)))
        if design == "twin_rear":
            items.append(
                bar_between(
                    "crosshead", (-0.072, -0.040, ring_mid), (-0.072, 0.040, ring_mid), 0.006
                )
            )
            rear = (-0.072, 0.0)
        items.append(bar_between("ring_arm", (*rear, ring_mid), (-inner - 0.005, 0, ring_mid)))
        items.append(
            cylinder(
                "clamp_screw",
                0.007,
                0.009,
                (rear[0] - 0.013, rear[1], ring_mid),
                RUBBER,
                direction=(1, 0, 0),
            )
        )
    items += [
        part("support_ring", (inner + 0.006, inner + 0.006, 0.002), (0, 0, ring_mid), STEEL),
        part("ring_liner", (inner + 0.0016, inner + 0.0016, 0.002), (0, 0, ring_mid), RUBBER),
    ]
    full_height = max(ring_mid + 0.030, separator_z + profile[-1][0] - TABLE_Z + 0.010)
    p = dict(half_size=[0.10, 0.09, full_height / 2], parts=items)
    return (
        p,
        outlines,
        dict(
            ring_inner_radius_m=inner,
            ring_top_local_m=ring_top,
            receiver_support_height_m=0 if design == "u_single" else 0.012,
            fixed_mount=True,
        ),
    )


def build(
    family,
    design,
    texture,
    color,
    *,
    profile="pear",
    separator_z=0.92,
    shaft_length=0.060,
    version=1,
):
    category = "mechanisms" if family == "separation_stopcock" else "furniture"
    variant = f"{design}_{texture}_{color}"
    folder = ROOT / f"assets/models/{category}/{family}/variants/{variant}/v{version}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "asset.usd").exists():
        raise FileExistsError(f"Immutable candidate already exists: {folder}")
    rotary = family == "separation_stopcock"
    if rotary:
        p, outline = valve_spec(design, shaft_length)
        geometry = dict(
            axis=p["axis"],
            handle_offset_m=p["handle_offset_m"],
            shaft_radius_m=0.0035,
            bore_radius_m=0.0048,
            angle_limits_rad=p["angle_limits_rad"],
            outline_yz_m=np.asarray(outline).tolist(),
        )
        functions = [
            "bilateral grip on paddle side faces",
            "passive quarter-turn opening",
            "held collection",
            "passive quarter-turn closure and release",
        ]
    else:
        p, outlines, geometry = stand_spec(design, PROFILES[profile], separator_z)
        geometry.update(matching_funnel=profile, separator_root_height_m=separator_z)
        functions = [
            "fixed installed funnel mounting",
            "receiver access",
            "valve and wrist clearance",
        ]
    author(
        folder / "asset.usd",
        EntitySpec(
            family,
            "mechanism" if rotary else "static",
            "template/hinge" if rotary else "template/compound",
            (0, 0, 0),
            p,
        ),
        "hinge" if rotary else "compound",
    )
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    if rotary:
        replace_extrusion(
            stage, "/Model/moving/handle", outline, 0.004, axes=(2, 0, 1), dynamic=True
        )
        grip = stage.GetPrimAtPath("/Model/moving/handle/geometry")
        physx(
            grip,
            "PhysxCollisionAPI",
            {
                "physxCollision:contactOffset": (Sdf.ValueTypeNames.Float, 0.00015),
                "physxCollision:restOffset": (Sdf.ValueTypeNames.Float, 0.0),
            },
        )
        stage.RemovePrim("/Model/fixed/body/geometry")
        annulus(stage, "/Model/fixed/body/geometry", 0.0048, 0.010, 0.010, axis="x", elliptic=1.2)
        plain_finish(stage, "/Model/fixed/body", IVORY, 0.30)
        recess_visible_spindle(stage)
        plain_finish(stage, "/Model/moving/spindle", STEEL, 0.24, 0.85)
        plain_finish(stage, "/Model/fixed/outlet_tip", IVORY, 0.30)
        hollow_outlet(stage, "/Model/fixed/outlet_tip/collision_wall", 0.003, 0.0035)
        surface(stage, folder, ["/Model/moving/handle"], texture, color)
    else:
        for name, polygon in outlines.items():
            if name == "spine":
                replace_extrusion(stage, "/Model/spine", polygon, 0.008, axes=(0, 2, 1))
            else:
                replace_extrusion(stage, "/Model/" + name, polygon, 0.006)
        inner = geometry["ring_inner_radius_m"]
        for name, r0, r1 in [
            ("support_ring", inner + 0.0016, inner + 0.006),
            ("ring_liner", inner, inner + 0.0016),
        ]:
            stage.RemovePrim(f"/Model/{name}/geometry")
            annulus(stage, f"/Model/{name}/geometry", r0, r1, 0.002)
        coated = ["/Model/base"] + (["/Model/spine"] if design == "c_frame" else [])
        for item in p["parts"]:
            path = "/Model/" + item["name"]
            if path in coated:
                continue
            dark = item["name"] in {"ring_liner", "clamp_screw"}
            plain_finish(
                stage, path, RUBBER if dark else STEEL, 0.65 if dark else 0.25, 0 if dark else 0.85
            )
        surface(stage, folder, coated, texture, color)
    stage.GetRootLayer().Save()
    p["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(
            dict(asset_id="template/hinge" if rotary else "template/compound", parameters=p),
            sort_keys=False,
        )
    )
    meta = dict(
        physics=dict(role="mechanism" if rotary else "static"),
        visual=dict(attributes=dict(design=design, texture=texture, color=color)),
        geometry=dict(units="m", **geometry),
        active={},
        passive=dict(functions=functions),
        sources=SOURCES,
        limitations=[
            "Custom laboratory geometry, not an exact commercial product.",
            "Reference expert is privileged offline; full validation recorded separately.",
            "Fixed installed stand and funnel; no free-body funnel support claim."
            if not rotary
            else "Contact-operated passive hinge; no motorized valve or CFD flow path.",
        ],
    )
    if rotary:
        meta["physics"].update(
            mass_kg=p["mass_kg"],
            mass_assumption="Solid steel spindle at 7800 kg/m3 plus polymer key at 1200 kg/m3; shaft overlap subtracted from polymer.",
            inertia_assumption="PhysX compound-geometry auto inertia; uniform effective density approximation, not measured hardware inertia.",
        )
        meta["passive"]["functional"] = dict(
            handle=dict(
                base_link="/Model/moving",
                frame=[[*p["handle_offset_m"], 1, 0, 0, 0]],
                reference="geometric grip center; HingeSkill height offset calibrated to real finger pads",
                consumer="parameters.handle_offset_m and native HingeSkill",
            )
        )
    dump(folder / "metadata.json", meta)
    dump(
        folder / "asset.json",
        dict(
            asset_id=f"{family}_{variant}",
            version=version,
            category="mechanism" if rotary else "furniture",
            family=family,
            variant=variant,
            parameters="parameters.yaml",
            metadata="metadata.json",
            usd="asset.usd",
            files=["asset.usd", "parameters.yaml", "metadata.json"],
            units="m_kg_s",
            license="Apache-2.0",
            author_script="scripts/build_assets/extraction_apparatus.py",
            acceptance=dict.fromkeys(
                ["collision_overlay", "functions", "robot_video"], "not_checked"
            ),
        ),
    )
    refresh_dependencies(folder / "asset.json")
    manifest = json.loads((folder / "asset.json").read_text())
    license_path = ROOT / "assets/shared/licenses/Apache-2.0.txt"
    if not license_path.exists():
        license_path.parent.mkdir(parents=True, exist_ok=True)
        license_path.write_bytes((ROOT / "LICENSE").read_bytes())
    relative_license = os.path.relpath(license_path, folder)
    manifest["license_file"] = relative_license
    manifest["dependencies"] = sorted(set(manifest["dependencies"]) | {relative_license})
    dump(folder / "asset.json", manifest)
    return folder


def register(bundles):
    """Add new selections while retaining every historical registry identity."""
    from rbench.env.scene.assets import AssetLibrary
    from scripts.build_assets.build_asset_index import build as build_index

    library = AssetLibrary(ROOT / "assets")
    path = ROOT / "assets/catalog/warehouse/manufactured_designs.yaml"
    catalog = yaml.safe_load(path.read_text())
    combined_path = path.with_name("manufactured_assets.yaml")
    combined = yaml.safe_load(combined_path.read_text())
    registry = library.index()
    for folder in bundles:
        meta = json.loads((folder / "asset.json").read_text())
        family = meta["family"]
        current = catalog["families"][family]
        # Five current designs; old explicit asset selections still resolve.
        if family in {"separation_stopcock", "separation_stand"}:
            current["designs"] = list(VALVES if family == "separation_stopcock" else STANDS)
            current["textures"], current["colors"] = list(TEXTURES), list(COLORS)
        relative = folder.relative_to(ROOT / "assets").as_posix()
        key = f"{meta['asset_id']}@{meta['version']}"
        record = dict(bundle=relative, category=meta["category"], version=meta["version"])
        if key in registry["assets"] and registry["assets"][key]["bundle"] != relative:
            raise ValueError(f"Existing asset identity at a different path: {key}")
        registry["assets"][key] = record
        combined["assets"][key] = dict(asset=key, bundle=relative)
        current["assets"][meta["variant"]] = dict(asset=key)
    path.write_text(yaml.safe_dump(catalog, sort_keys=False))
    combined_path.write_text(yaml.safe_dump(combined, sort_keys=False))
    write_json(library.index_path, registry)
    documents, manifest = build_index(ROOT)
    for name, document in {**documents, "index": manifest}.items():
        (ROOT / f"assets/catalog/{name}.yaml").write_text(yaml.safe_dump(document, sort_keys=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--shaft-length", type=float, default=0.060)
    parser.add_argument("--version", type=int, default=6)
    parser.add_argument("--separator-height", type=float, default=0.935)
    args = parser.parse_args()
    bundles = []
    for family, designs in [("separation_stopcock", VALVES), ("separation_stand", STANDS)]:
        for i, design in enumerate(designs if args.all else designs[:1]):
            for texture in TEXTURES if args.all else TEXTURES[:1]:
                for color in COLORS if args.all else ["graphite"]:
                    bundles.append(
                        build(
                            family,
                            design,
                            texture,
                            color,
                            profile=list(PROFILES)[i],
                            separator_z=args.separator_height,
                            shaft_length=args.shaft_length,
                            version=args.version,
                        )
                    )
    register(bundles)
    print(json.dumps(dict(packages=len(bundles), root=str(ROOT)), indent=2))


if __name__ == "__main__":
    main()
