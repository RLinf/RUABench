"""Author the task36 passive wrist-lever faucet, without registry or task mutations.

All geometry is original parameterized construction. The existing RBench hinge
loader and USD author supply actual contact-driven rigid-body mechanics. The
reference product is an appearance/operation reference, not a redistributed CAD.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.mechanisms import HingeDefinition
from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.package import refresh_dependencies
from scripts.check_assets.inspect import check_usd

ROOT = Path(__file__).resolve().parents[2]
FAMILY = Path("assets/models/mechanisms/laboratory_water_faucet")
VARIANT = "wrist_blade_satin_coat_ivory"
SQ = math.sqrt(0.5)
WHITE = (0.79, 0.80, 0.76)
CHROME = (0.61, 0.65, 0.67)
BRASS = (0.58, 0.40, 0.17)
BLUE = (0.035, 0.20, 0.39)
DARK = (0.055, 0.065, 0.07)


def vec(v):
    return Gf.Vec3f(*(float(x) for x in v))


def quaternion_from_axis(a):
    q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*a)).GetQuat()
    return [q.GetReal(), *q.GetImaginary()]


def part(name, position, half_size, shape="box", orientation=None, collision=True):
    result = dict(
        name=name,
        shape=shape,
        position=[float(x) for x in position],
        half_size=[float(x) for x in half_size],
        color=list(CHROME),
        collision=collision,
        visible=False,
        contact_offset_m=0.0004,
        physics_material=dict(static_friction=1.0, dynamic_friction=0.8, restitution=0.0),
    )
    if orientation is not None:
        result["orientation_wxyz"] = [float(x) for x in orientation]
    return result


def cylinder_part(name, center, radius, length, axis=(0, 0, 1)):
    return part(name, center, [radius, radius, length / 2], "cylinder", quaternion_from_axis(axis))


def segment_part(name, a, b, radius):
    a, b = np.asarray(a), np.asarray(b)
    length = np.linalg.norm(b - a)
    return cylinder_part(name, (a + b) / 2, radius, length, (b - a) / length)


def material(stage, name, color, metallic=0, roughness=0.35):
    mat = UsdShade.Material.Define(stage, "/Model/Looks/" + name)
    shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    for n, value in [
        ("metallic", metallic),
        ("roughness", roughness),
        ("opacity", 1.0),
        ("ior", 1.46),
    ]:
        shader.CreateInput(n, Sdf.ValueTypeNames.Float).Set(float(value))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(vec(color))
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def mesh(stage, path, points, faces, mat, normals=None, uvs=None):
    out = UsdGeom.Mesh.Define(stage, path)
    out.CreatePointsAttr([vec(p) for p in points])
    out.CreateFaceVertexCountsAttr([len(f) for f in faces])
    out.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    out.CreateSubdivisionSchemeAttr("none")
    out.CreateDoubleSidedAttr(False)
    if normals is not None:
        out.CreateNormalsAttr([vec(n) for n in normals])
        out.SetNormalsInterpolation("vertex")
    if uvs is not None:
        UsdGeom.PrimvarsAPI(out).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
        ).Set(uvs)
    UsdShade.MaterialBindingAPI.Apply(out.GetPrim()).Bind(mat)
    return out


def rounded_outline(hx, hy, radius, count=8):
    result = []
    for cx, cy, start in [
        (hx - radius, hy - radius, 0),
        (-hx + radius, hy - radius, 90),
        (-hx + radius, -hy + radius, 180),
        (hx - radius, -hy + radius, 270),
    ]:
        for k in range(count + 1):
            t = math.radians(start + k * 90 / count)
            result.append((cx + radius * math.cos(t), cy + radius * math.sin(t)))
    return result


def rounded_box(stage, path, size, center, radius, bevel, mat, rotation=None):
    sx, sy, sz = size
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    points = []
    # A short three-strip bevel rounds the top and bottom edges, while the
    # rounded rectangular outline supplies smooth manufactured vertical corners.
    for inset, z in [(bevel, -hz), (0, -hz + bevel), (0, hz - bevel), (bevel, hz)]:
        outline = rounded_outline(hx - inset, hy - inset, max(0.0001, radius - inset))
        points.extend((x, y, z) for x, y in outline)
    n = len(outline)
    faces = [list(reversed(range(n))), list(range(3 * n, 4 * n))]
    for j in range(3):
        for i in range(n):
            ni = (i + 1) % n
            faces.append([j * n + i, j * n + ni, (j + 1) * n + ni, (j + 1) * n + i])
    points = np.asarray(points)
    if rotation is not None:
        points = points @ np.asarray(rotation).T
    points += np.asarray(center)
    return mesh(stage, path, points, faces, mat)


def cylinder(stage, path, center, radius, length, mat, axis=(0, 0, 1), sides=64, inner=0):
    a = np.asarray(axis, dtype=float)
    a /= np.linalg.norm(a)
    basis = np.asarray([1.0, 0, 0]) if abs(a[0]) < 0.8 else np.asarray([0.0, 1, 0])
    u = np.cross(a, basis)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    c = np.asarray(center)
    points = []
    normals = []
    radii = [radius, inner] if inner else [radius]
    for r in radii:
        for z in [-length / 2, length / 2]:
            for i in range(sides):
                normal = u * math.cos(2 * math.pi * i / sides) + v * math.sin(
                    2 * math.pi * i / sides
                )
                points.append(c + a * z + r * normal)
                normals.append(normal if r == radius else -normal)
    faces = []
    for ring, r in enumerate(radii):
        offset = ring * 2 * sides
        for i in range(sides):
            j = (i + 1) % sides
            f = [offset + i, offset + j, offset + sides + j, offset + sides + i]
            faces.append(f if not ring else list(reversed(f)))
    if inner:
        for i in range(sides):
            j = (i + 1) % sides
            faces += [
                [i, 2 * sides + i, 2 * sides + j, j],
                [sides + i, sides + j, 3 * sides + j, 3 * sides + i],
            ]
    else:
        faces += [list(reversed(range(sides))), list(range(sides, 2 * sides))]
    return mesh(stage, path, points, faces, mat, normals=normals)


def swept_tube(stage, path, centers, radius, mat, sides=32):
    points = []
    normals = []
    uvs = []
    centers = np.asarray(centers)
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
    for j, c in enumerate(centers):
        tangent = centers[min(j + 1, len(centers) - 1)] - centers[max(j - 1, 0)]
        tangent /= np.linalg.norm(tangent)
        ref = np.array([1.0, 0, 0]) if abs(tangent[0]) < 0.95 else np.array([0.0, 0, 1.0])
        u = np.cross(tangent, ref)
        u /= np.linalg.norm(u)
        v = np.cross(tangent, u)
        for k in range(sides):
            theta = 2 * math.pi * k / sides
            normal = u * math.cos(theta) + v * math.sin(theta)
            points.append(c + normal * radius)
            normals.append(normal)
            uvs.append((k / sides, distances[j] / 0.015))
    faces = []
    for j in range(len(centers) - 1):
        for i in range(sides):
            ni = (i + 1) % sides
            faces.append([j * sides + i, j * sides + ni, (j + 1) * sides + ni, (j + 1) * sides + i])
    faces += [
        list(reversed(range(sides))),
        list(range((len(centers) - 1) * sides, len(centers) * sides)),
    ]
    return mesh(stage, path, points, faces, mat, normals=normals, uvs=uvs)


def layout(version):
    return dict(
        root=[-0.08 if version >= 4 else 0.18, -0.28 if version >= 5 else -0.38, 1.06],
        nozzle=[
            0.26 if version >= 4 else 0.0,
            0.08 if version >= 5 else 0.18,
            0.14 if version >= 6 else 0.04,
        ],
        spout_rise_m=0.10 if version >= 6 else 0.0,
        clips=[-0.12, -0.25] if version >= 4 else [-0.15, -0.35],
        handle_x=-0.070 if version >= 5 else 0.040,
        slope_sign=-1 if version >= 5 else 1,
        axis=[-1, 0, 0] if version >= 5 else [1, 0, 0],
        handle=[-0.070, -0.080, 0.080] if version >= 5 else [0.040, -0.070, -0.070],
    )


def paths(version=4):
    nozzle = np.array(layout(version)["nozzle"][:2])
    direction = nozzle / np.linalg.norm(nozzle)
    bend = nozzle - 0.025 * direction
    spout = [(0, 0, 0.080), (*bend, 0.080)]
    for t in np.linspace(0, math.pi / 2, 13)[1:]:
        spout.append((*(bend + 0.025 * math.sin(t) * direction), 0.055 + 0.025 * math.cos(t)))
    hose = [
        (0, -0.055, -0.242),
        (0, -0.080, -0.242),
        (-0.035, -0.112, -0.246),
        (-0.10, -0.130, -0.252),
        (-0.30, -0.130, -0.252),
        (-0.56, -0.130, -0.252),
        (-0.59, -0.130, -0.252),
        (-0.62, -0.130, -0.275),
        (-0.63, -0.130, -0.450),
    ]
    if version >= 4:
        hose = hose[:5] + [
            (-0.33, -0.130, -0.252),
            (-0.36, -0.130, -0.275),
            (-0.37, -0.130, -0.450),
        ]
    rise = layout(version)["spout_rise_m"]
    spout = [(x, y, z + rise) for x, y, z in spout]
    return spout, hose


def mass_properties(version=4):
    """Lumped hollow blade/hub/stem model, explicitly distinct from solid steel."""
    settings = layout(version)
    hx = settings["handle_x"]
    sign = settings["slope_sign"]
    rotation = np.array([[1, 0, 0], [0, SQ, -sign * SQ], [0, sign * SQ, SQ]])
    pieces = [
        (
            0.038,
            np.array([hx, -0.065 * SQ, -sign * 0.065 * SQ]),
            np.array([0.010, 0.128, 0.024]),
            rotation,
        ),
        (
            0.011,
            np.array([hx if version >= 5 else 0.038, 0, 0]),
            np.array([0.012, 0.026, 0.026]),
            np.eye(3),
        ),
        (
            0.006,
            np.array([-0.035 if version >= 5 else 0.016, 0, 0]),
            np.array([0.070 if version >= 5 else 0.030, 0.009, 0.009]),
            np.eye(3),
        ),
    ]
    mass = sum(x[0] for x in pieces)
    com = sum(m * c for m, c, _, _ in pieces) / mass
    inertia = np.zeros((3, 3))
    for m, c, s, R in pieces:
        diagonal = (
            m / 12 * np.array([s[1] ** 2 + s[2] ** 2, s[0] ** 2 + s[2] ** 2, s[0] ** 2 + s[1] ** 2])
        )
        d = c - com
        inertia += R @ np.diag(diagonal) @ R.T + m * ((d @ d) * np.eye(3) - np.outer(d, d))
    values, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    # Gf uses row-vector rotation matrices; transpose the column eigenvectors.
    q = Gf.Matrix3d(*axes.T.flatten().tolist()).ExtractRotation().GetQuat()
    quat = [float(q.GetReal()), *[float(x) for x in q.GetImaginary()]]
    return mass, com.tolist(), values.tolist(), quat, inertia.tolist()


def parameters(version=4):
    settings = layout(version)
    nx, ny, nz = settings["nozzle"]
    rise = settings["spout_rise_m"]
    hx = settings["handle_x"]
    sign = settings["slope_sign"]
    mass, com, inertia, q, tensor = mass_properties(version)
    fixed = [
        part("mount_block", [0, 0, -0.244], [0.053, 0.045, 0.014]),
        cylinder_part("pillar", [0, 0, -0.085], 0.022, 0.286),
        cylinder_part("valve_body", [0, 0, 0.025], 0.027, 0.100),
        cylinder_part("collar", [0, 0, -0.225], 0.031, 0.009),
        cylinder_part(
            "spindle_sleeve",
            [-0.044 if version >= 5 else 0.026, 0, 0],
            0.014,
            0.032 if version >= 5 else 0.008,
            (1, 0, 0),
        ),
        cylinder_part("inlet_nut", [0, -0.054, -0.242], 0.012, 0.018, (0, 1, 0)),
    ]
    if rise:
        fixed.append(cylinder_part("upper_riser", [0, 0, 0.075 + rise / 2], 0.022, rise + 0.010))
    for i, (x, y) in enumerate(
        [(-0.040, -0.032), (0.040, -0.032), (-0.040, 0.032), (0.040, 0.032)]
    ):
        fixed.append(cylinder_part("rubber_foot_%d" % i, [x, y, -0.259], 0.008, 0.002))
    spout, hose = paths(version)
    for i, (a, b) in enumerate(zip(spout, spout[1:])):
        fixed.append(segment_part("spout_segment_%02d" % i, a, b, 0.013))
    # Nozzle has a real open bore; eight convex wall boxes preserve its opening.
    for i in range(8):
        t = 2 * math.pi * i / 8
        fixed.append(
            part(
                "nozzle_wall_%02d" % i,
                [nx + 0.011 * math.cos(t), ny + 0.011 * math.sin(t), nz + 0.0075],
                [0.0025, 0.0048, 0.0075],
                orientation=[math.cos(t / 2), 0, 0, math.sin(t / 2)],
            )
        )
    for i, (a, b) in enumerate(zip(hose, hose[1:])):
        fixed.append(segment_part("supply_hose_%02d" % i, a, b, 0.006))
    for i, x in enumerate(settings["clips"]):
        fixed.append(part("hose_clip_%d" % i, [x, -0.13, -0.248], [0.009, 0.010, 0.008]))
    q45 = [math.cos(math.pi / 8), sign * math.sin(math.pi / 8), 0, 0]
    moving = [
        part(
            "blade_contact",
            [hx, -0.064 * SQ, -sign * 0.064 * SQ],
            [0.005, 0.054, 0.012],
            orientation=q45,
        ),
        cylinder_part("blade_end", [hx, -0.118 * SQ, -sign * 0.118 * SQ], 0.010, 0.010, (1, 0, 0)),
        cylinder_part("pivot_hub", [hx, 0, 0], 0.014, 0.012, (1, 0, 0)),
    ]
    p = dict(
        axis=settings["axis"],
        angle_limits_rad=[-math.pi / 2, 0],
        initial_angle_rad=0,
        mass_kg=mass,
        inertia_diagonal_kg_m2=inertia,
        center_of_mass_m=com,
        principal_axes_wxyz=q,
        half_size=[0.39 if version >= 4 else 0.64, 0.22],
        joint_stiffness=0,
        joint_damping=2000 if version >= 6 else 0.02,
        effort_limit_nm=0.035 if version >= 6 else 0.5,
        handle_offset_m=settings["handle"],
        fixed_parts=fixed,
        moving_parts=moving,
        usd_path="asset.usd",
    )
    HingeDefinition(p)
    return p, tensor


def author_visual(stage, version=4):
    settings = layout(version)
    nx, ny, nz = settings["nozzle"]
    rise = settings["spout_rise_m"]
    hx = settings["handle_x"]
    sign = settings["slope_sign"]
    ivory = material(stage, "IvoryCoating", WHITE, roughness=0.30)
    steel = material(stage, "SatinSteel", CHROME, metallic=0.92, roughness=0.28)
    hosemat = material(stage, "BraidedSupply", (0.43, 0.46, 0.47), metallic=0.85, roughness=0.48)
    brass = material(stage, "BrassFitting", BRASS, metallic=0.78, roughness=0.32)
    dark = material(stage, "RubberAndBore", DARK, roughness=0.62)
    blue = material(stage, "ColdWaterIndex", BLUE, roughness=0.24)
    f = "/Model/fixed/Visual"
    m = "/Model/moving/Visual"
    UsdGeom.Xform.Define(stage, f)
    UsdGeom.Xform.Define(stage, m)
    rounded_box(
        stage, f + "/MountBlock", (0.110, 0.096, 0.030), (0, 0, -0.243), 0.008, 0.002, ivory
    )
    for i, (x, y) in enumerate(
        [(-0.040, -0.032), (0.040, -0.032), (-0.040, 0.032), (0.040, 0.032)]
    ):
        cylinder(stage, f + "/RubberFoot%d" % i, (x, y, -0.259), 0.008, 0.002, dark)
    cylinder(stage, f + "/Seal", (0, 0, -0.227), 0.032, 0.002, dark)
    cylinder(stage, f + "/Escutcheon", (0, 0, -0.223), 0.031, 0.006, steel)
    cylinder(stage, f + "/Column", (0, 0, -0.083), 0.023, 0.280, ivory)
    cylinder(stage, f + "/ValveHousing", (0, 0, 0.027), 0.028, 0.102, ivory)
    if rise:
        cylinder(stage, f + "/UpperRiser", (0, 0, 0.075 + rise / 2), 0.023, rise + 0.010, ivory)
    cylinder(stage, f + "/TopSeam", (0, 0, 0.079 + rise), 0.027, 0.0015, steel)
    cylinder(stage, f + "/TopCap", (0, 0, 0.081 + rise), 0.027, 0.004, ivory)
    cylinder(
        stage,
        f + "/SpindleSleeve",
        (-0.044 if version >= 5 else 0.0255, 0, 0),
        0.015,
        0.032 if version >= 5 else 0.009,
        steel,
        axis=(1, 0, 0),
    )
    spout, hose = paths(version)
    swept_tube(stage, f + "/Spout", spout, 0.014, ivory, 48)
    cylinder(stage, f + "/Nozzle", (nx, ny, nz + 0.0075), 0.0145, 0.015, steel, inner=0.008)
    for i, z in enumerate([0.043, 0.047, 0.051, 0.055]):
        cylinder(
            stage, f + "/NozzleRidge%d" % i, (nx, ny, z + rise), 0.0153, 0.0012, steel, inner=0.008
        )
    cylinder(stage, f + "/NozzleInterior", (nx, ny, nz + 0.013), 0.008, 0.001, dark)
    cylinder(
        stage, f + "/InletHex", (0, -0.054, -0.242), 0.013, 0.020, brass, axis=(0, 1, 0), sides=6
    )
    cylinder(stage, f + "/InletFerrule", (0, -0.069, -0.242), 0.0085, 0.012, steel, axis=(0, 1, 0))
    swept_tube(stage, f + "/SupplyHose", hose, 0.006, hosemat, 24)
    # Fine metal reinforcement rings give the supply line a visible braided-hose
    # scale cue without fake tube joints or loose cable ends in the work area.
    for i, t in enumerate(
        np.linspace(0.10, 0.29 if version >= 4 else 0.48, 28 if version >= 4 else 50)
    ):
        cylinder(
            stage,
            f + "/HoseWeave%02d" % i,
            (-t, -0.130, -0.252),
            0.0061,
            0.00065,
            steel,
            axis=(1, 0, 0),
            sides=16,
        )
    for i, x in enumerate(settings["clips"]):
        rounded_box(
            stage,
            f + "/HoseClip%d" % i,
            (0.018, 0.025, 0.004),
            (x, -0.13, -0.244),
            0.003,
            0.0007,
            steel,
        )
    for i, (x, y) in enumerate(
        [(-0.040, -0.032), (0.040, -0.032), (-0.040, 0.032), (0.040, 0.032)]
    ):
        cylinder(stage, f + "/Screw%d" % i, (x, y, -0.227), 0.0034, 0.0022, steel)
        rounded_box(
            stage,
            f + "/ScrewSlot%d" % i,
            (0.004, 0.0007, 0.00025),
            (x, y, -0.22585),
            0.0002,
            0.0001,
            dark,
        )
    # A rounded X-thickness paddle; its Y direction is rotated 45 degrees into
    # -Y/+Z in v5 (earlier -Y/-Z), retaining the dry left-side quarter-turn.
    R = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    A = np.array([[1, 0, 0], [0, SQ, -sign * SQ], [0, sign * SQ, SQ]])
    # rounded_box local XY footprint: long local X -> global Y, short local Y
    # -> global Z, extrusion local Z -> global X.
    rounded_box(
        stage,
        m + "/WristBlade",
        (0.128, 0.024, 0.010),
        (hx, -0.064 * SQ, -sign * 0.064 * SQ),
        0.010,
        0.0015,
        steel,
        rotation=A @ R,
    )
    cylinder(
        stage,
        m + "/Spindle",
        (-0.035 if version >= 5 else 0.016, 0, 0),
        0.0045,
        0.070 if version >= 5 else 0.030,
        steel,
        axis=(1, 0, 0),
    )
    cylinder(stage, m + "/HandleHub", (hx, 0, 0), 0.014, 0.012, steel, axis=(1, 0, 0))
    cylinder(
        stage,
        m + "/IndexBezel",
        (-0.077 if version >= 5 else 0.047, 0, 0),
        0.010,
        0.002,
        steel,
        axis=(1, 0, 0),
    )
    cylinder(
        stage,
        m + "/ColdWaterIndex",
        (-0.0782 if version >= 5 else 0.0482, 0, 0),
        0.008,
        0.001,
        blue,
        axis=(1, 0, 0),
    )


def build(output, joint_damping=None, effort_limit_nm=None):
    output.mkdir(parents=True, exist_ok=True)
    asset = output / "asset.usd"
    if asset.exists():
        raise FileExistsError(f"Use a new version/output rather than overwrite {asset}")
    version = int(output.name.removeprefix("v"))
    settings = layout(version)
    p, tensor = parameters(version)
    if joint_damping is not None:
        p["joint_damping"] = joint_damping
    if effort_limit_nm is not None:
        p["effort_limit_nm"] = effort_limit_nm
    HingeDefinition(p)
    stage = author(
        asset, EntitySpec("faucet", "mechanism", "template/hinge", (0, 0, 0), p), "hinge"
    )
    author_visual(stage, version)
    stage.GetRootLayer().Save()
    (output / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/hinge", parameters=p), sort_keys=False)
    )
    root_position = settings["root"]
    metadata = dict(
        geometry=dict(
            units="m",
            design="wrist_blade",
            body_height_above_table_m=0.355 + settings["spout_rise_m"],
            base_size_m=[0.110, 0.096, 0.030],
            handle_length_m=0.128,
            handle_width_m=0.024,
            handle_thickness_m=0.010,
            minimum_panda_opening_margin_m=0.056,
            nozzle_local_m=settings["nozzle"],
            nozzle_bore_radius_m=0.008,
            root_reference="Fixed valve axis, not base bottom",
            suggested_root_world_m=root_position,
        ),
        visual=dict(
            attributes=dict(design="wrist_blade", texture="satin_coat", color="ivory"),
            appearance_targets=["/Model/Looks/IvoryCoating"],
            invariant_materials="Chrome lever, inlet brass and blue cold-water index are functional hardware.",
        ),
        physics=dict(
            kind="hinge",
            role="mechanism",
            mass_kg=p["mass_kg"],
            center_of_mass_m=p["center_of_mass_m"],
            inertia_tensor_local_kg_m2=tensor,
            joint_stiffness=0,
            joint_damping=p["joint_damping"],
            effort_limit_nm=p["effort_limit_nm"],
            target_velocity_rad_s=0,
            approximation="Rigid plumbing and hollow cast wrist blade; fixed supply hose, no CFD or flexibility.",
            critical_runtime_requirement=(
                "Use PGS (solver_type=0), min_velocity_iteration_count=4 and "
                "min_position_iteration_count=16. Native capped zero-target-velocity damping "
                "supplies resistance; disable task-local external seal torque. "
                "Idle drift and physical robot turn still require native validation."
                if version >= 6
                else "Passive seal friction must resist gravity without positive-work motor assistance; task supplies and audits it."
            ),
        ),
        passive=dict(
            functions=[
                "physically turn wrist blade open",
                "physically turn wrist blade closed",
                "hold chosen aperture with passive seal friction",
                "fixed connected supply and downward nozzle",
            ],
            interfaces=dict(
                axis=settings["axis"],
                angle_limits_rad=[-math.pi / 2, 0],
                open_angle_rad=0,
                closed_angle_rad=-math.pi / 2,
                handle_offset_m=p["handle_offset_m"],
                supply_inlet_local_m=[0, -0.054, -0.242],
                nozzle_local_m=settings["nozzle"],
            ),
            annotations=dict(
                handle_frame=dict(
                    owner_link="/Model/moving",
                    position_m=p["handle_offset_m"],
                    approach_axis_local=[0, 0, 1],
                    finger_closing_axis_local=[1, 0, 0],
                    meaning="Point on distal blade; pose must be transformed by measured joint angle.",
                    consumer="Hinge.get_state(handle_position), turn_handle skill",
                )
            ),
        ),
        active={},
        sources=[
            dict(
                url="https://broen-lab.com/wp-content/uploads/2025/02/99B0048-BROEN-LAB-UniFlex-Fittings-for-Water-Premium.pdf",
                use="Manufacturer visual/operation reference: powder-coated laboratory water tap, wrist-action 90-degree valve and hose connections; no CAD copied.",
            )
        ],
        reuse=dict(
            native_loader="rbench.env.scene.mechanisms.Hinge",
            native_geometry_author="scripts.build_assets.geometry.author",
            native_contact_skill="rbench.experts.mechanisms.HingeSkill",
            author="scripts/build_assets/laboratory_faucet_assets.py",
        ),
        limitations=[
            "Single baseline geometry, not a completed attribute family.",
            "No native robot or contact validation is implied by the USD audit.",
            "Mount block encloses the supply routing as a test-fixture adaptation.",
        ],
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    source = dict(
        license="Apache-2.0",
        geometry="Original parameterized geometry",
        author="RBench contributors",
        reference_scope="Manufacturer literature used only as visual and functional reference.",
    )
    (output / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    manifest = dict(
        asset_id="laboratory_water_faucet_" + VARIANT,
        version=int(output.name.removeprefix("v")),
        family="laboratory_water_faucet",
        variant=VARIANT,
        category="mechanisms",
        units="m_kg_s",
        usd="asset.usd",
        parameters="parameters.yaml",
        metadata="metadata.json",
        source="source.json",
        files=["asset.usd", "parameters.yaml", "metadata.json", "source.json"],
        license="Apache-2.0",
        acceptance=dict(
            collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
        ),
        dependencies=[],
    )
    (output / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(output / "asset.json")
    check_usd(asset)
    joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/Model/hinge"))
    assert joint.GetLowerLimitAttr().Get() == -90 and joint.GetUpperLimitAttr().Get() == 0
    assert UsdPhysics.DriveAPI(joint.GetPrim(), "angular").GetStiffnessAttr().Get() == 0
    samples = []
    local = np.array(p["handle_offset_m"])
    for q in np.linspace(-math.pi / 2, 0, 19):
        physical_q = q * settings["axis"][0]
        R = np.array(
            [
                [1, 0, 0],
                [0, math.cos(physical_q), -math.sin(physical_q)],
                [0, math.sin(physical_q), math.cos(physical_q)],
            ]
        )
        pos = R @ local
        samples.append(
            dict(
                angle_rad=float(q),
                handle_world_m=(pos + root_position).tolist(),
                handle_to_stream_xy_m=float(np.linalg.norm(pos[:2] - settings["nozzle"][:2])),
            )
        )
    report = dict(
        status="static_package_audit_passed",
        package=str(output),
        native_hinge=True,
        zero_stiffness=True,
        collider_count=sum(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in stage.Traverse()),
        mesh_count=sum(prim.IsA(UsdGeom.Mesh) for prim in stage.Traverse()),
        mass_kg=p["mass_kg"],
        center_of_mass_m=p["center_of_mass_m"],
        inertia_tensor_local_kg_m2=tensor,
        max_gravity_torque_nm=p["mass_kg"] * 9.81 * math.hypot(*p["center_of_mass_m"][1:]),
        proposed_world_root_m=root_position,
        nozzle_world_m=(np.asarray(root_position) + settings["nozzle"]).tolist(),
        handle_center_samples=samples,
        min_handle_center_to_water_axis_xy_m=min(s["handle_to_stream_xy_m"] for s in samples),
        evidence_limit="Point clearance only; not gripper/arm or native motion clearance.",
        sha256={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in output.iterdir()
            if f.is_file()
        },
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--version", type=int, default=5)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--joint-damping", type=float)
    parser.add_argument("--effort-limit-nm", type=float)
    args = parser.parse_args()
    report = build(
        (args.output or ROOT / FAMILY / "variants" / VARIANT / f"v{args.version}").resolve(),
        joint_damping=args.joint_damping,
        effort_limit_nm=args.effort_limit_nm,
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in ["status", "package", "collider_count", "mass_kg", "max_gravity_torque_nm"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
