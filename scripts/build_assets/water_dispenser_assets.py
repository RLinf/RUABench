"""Author five robot-accessible countertop water-dispenser housings.

The native pushbuttons are separate mechanism instances.  This fixed housing
provides their unobstructed mounting seats and the cup-support surface; the task
owns the reduced flow model.  This module does not mutate the shared catalogues.
"""

import argparse
import json
import math
import os

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import COLORS, ROOT, TEXTURES, finish, part
from scripts.build_assets.package import refresh_dependencies

DESIGNS = ("d1_box", "d2_arch", "d3_tower", "d4_side", "d5_bridge")
SUPPORT_HEIGHT = 0.018
HEAD_RISE = 0.110
OUTLET = (0.0, 0.0, 0.304 + HEAD_RISE)
BUTTON_HEIGHT = 0.190
CONTROL_DELTA_Z = BUTTON_HEIGHT - 0.295
BUTTONS = ((-0.175, 0.080, BUTTON_HEIGHT), (-0.175, 0.190, BUTTON_HEIGHT))
FAMILY_ROOT = ROOT / "assets/models/furniture/water_dispenser"
REFERENCES = [
    {
        "url": "https://www.brita.co.uk/water-dispensers/countertop-water-coolers",
        "use": "Countertop enclosure, open filling bay and accessible controls.",
    },
    {
        "url": "https://support.borgandoverstrom.com/en/manual/e6/",
        "use": "Single dispensing outlet, drip tray and control-panel component layout.",
    },
]


def current_version(design):
    return 5 if design == "d1_box" else 4


def housing_parts(design, color, version=4):
    """All local coordinates refer to the tabletop, with cup centre at XY zero."""
    shell = COLORS[color]
    steel, dark = (0.57, 0.62, 0.65), (0.12, 0.15, 0.17)
    items = [
        part("shell_base", (0.146, 0.155, 0.009), (0, -0.055, 0.009), shell),
        part("cup_support", (0.075, 0.075, 0.009), (0, 0, 0.009), shell),
    ]
    # The front/robot-side control wing is physically connected to the cabinet.
    # Its two 86 x 82 mm open seats match the native 14 mm pushbutton stroke.
    items += [
        part("shell_control_floor", (0.062, 0.137, 0.004), (-0.085, 0.135, 0.220), shell),
        part("shell_control_leg", (0.014, 0.130, 0.101), (-0.132, 0.113, 0.119), shell),
        part("shell_control_bridge", (0.030, 0.055, 0.012), (-0.113, -0.025, 0.218), shell),
        part("shell_control_side0", (0.004, 0.137, 0.028), (-0.143, 0.135, 0.248), shell),
        part("shell_control_side1", (0.004, 0.137, 0.028), (-0.027, 0.135, 0.248), shell),
        part("shell_control_end0", (0.054, 0.010, 0.028), (-0.085, 0.008, 0.248), shell),
        part("shell_control_end1", (0.054, 0.010, 0.028), (-0.085, 0.262, 0.248), shell),
        part("shell_control_separator", (0.054, 0.010, 0.028), (-0.085, 0.135, 0.248), shell),
    ]
    # Keep the full control wing outside the cup/hand access corridor.  A low
    # connecting plate joins its supporting leg to the main appliance base.
    for item in items:
        if item["name"].startswith("shell_control_"):
            item["position"][0] -= 0.090
            item["position"][2] += CONTROL_DELTA_Z
            if item["name"] == "shell_control_leg":
                top = 0.220 + CONTROL_DELTA_Z
                item["half_size"][2] = (top - SUPPORT_HEIGHT) / 2
                item["position"][2] = (top + SUPPORT_HEIGHT) / 2
    items.append(
        part("shell_control_footplate", (0.085, 0.140, 0.009), (-0.180, 0.130, 0.009), shell)
    )
    # Native mechanism frames are world-fixed, but still need visible mounting
    # support.  These columns meet the four original bezel feet, outside the
    # moving cap/stem sweep, instead of leaving the assemblies suspended in air.
    for button, origin in enumerate(BUTTONS):
        for corner, (dx, dy) in enumerate(
            ((-0.043, -0.038), (-0.043, 0.038), (0.043, -0.038), (0.043, 0.038))
        ):
            items.append(
                part(
                    f"shell_mount_{button}_{corner}",
                    (0.006, 0.006, 0.0195),
                    (origin[0] + dx, origin[1] + dy, 0.2435 + CONTROL_DELTA_Z),
                    shell,
                )
            )
        items.append(
            part(
                f"control_{'start' if button == 0 else 'stop'}_label",
                (0.0001, 0.040, 0.012),
                (origin[0] + 0.0624, origin[1], 0.248 + CONTROL_DELTA_Z),
                (1, 1, 1),
                collision=False,
            )
        )
    if design == "d1_box":
        items += [
            part("shell_back", (0.128, 0.015, 0.1535), (0, -0.118, 0.1715), shell),
            part("shell_roof", (0.128, 0.109, 0.016), (0, -0.008, 0.341), shell),
        ]
        if version < 5:
            items += [
                part("shell_side0", (0.012, 0.095, 0.1535), (-0.116, -0.008, 0.1715), shell),
                part("shell_side1", (0.012, 0.095, 0.1535), (0.116, -0.008, 0.1715), shell),
            ]
        else:
            roof = 0.325 + HEAD_RISE
            # Real robot-side access slot: low plinth, rear upright and upper
            # rail remain.  It opens into the existing +Y filling entrance.
            items += [
                part(
                    "shell_side0_lower",
                    (0.012, 0.095, (0.120 - 0.018) / 2),
                    (-0.116, -0.008, (0.120 + 0.018) / 2),
                    shell,
                ),
                part(
                    "shell_side0_rear",
                    (0.012, (0.103 - 0.060) / 2, (roof - 0.018) / 2),
                    (-0.116, (-0.103 - 0.060) / 2, (roof + 0.018) / 2),
                    shell,
                ),
                part(
                    "shell_side0_upper",
                    (0.012, 0.095, (roof - 0.400) / 2),
                    (-0.116, -0.008, (roof + 0.400) / 2),
                    shell,
                ),
                # True observer-side window.  No transparent collider fills
                # either this viewing opening or the robot-side access slot.
                part(
                    "shell_side1_lower",
                    (0.012, 0.095, (0.060 - 0.018) / 2),
                    (0.116, -0.008, (0.060 + 0.018) / 2),
                    shell,
                ),
                part(
                    "shell_side1_upper",
                    (0.012, 0.095, (roof - 0.240) / 2),
                    (0.116, -0.008, (roof + 0.240) / 2),
                    shell,
                ),
                part(
                    "shell_side1_rear",
                    (0.012, (0.103 - 0.060) / 2, (0.240 - 0.060) / 2),
                    (0.116, (-0.103 - 0.060) / 2, (0.240 + 0.060) / 2),
                    shell,
                ),
                part(
                    "shell_side1_front",
                    (0.012, (0.087 - 0.065) / 2, (0.240 - 0.060) / 2),
                    (0.116, (0.087 + 0.065) / 2, (0.240 + 0.060) / 2),
                    shell,
                ),
            ]
    elif design == "d2_arch":
        # Convex panels form a true open arch rather than a sealed convex hull.
        radius, z0, depth, half_thick = 0.130, 0.245, 0.092, 0.014
        for side in (-1, 1):
            items.append(
                part(
                    f"shell_arch_leg_{side:+d}".replace("-", "m").replace("+", "p"),
                    (half_thick, depth, (z0 - SUPPORT_HEIGHT) / 2),
                    (side * radius, -0.060, (z0 + SUPPORT_HEIGHT) / 2),
                    shell,
                )
            )
        segments = 18
        for i in range(segments):
            theta = (i + 0.5) * math.pi / segments
            items.append(
                part(
                    f"shell_arch_{i:02d}",
                    (half_thick, depth, radius * math.tan(math.pi / (2 * segments)) + 0.001),
                    (radius * math.cos(theta), -0.060, z0 + radius * math.sin(theta)),
                    shell,
                    orientation_wxyz=(math.cos(theta / 2), 0, -math.sin(theta / 2), 0),
                )
            )
        items += [
            part("shell_arch_rear", (0.114, 0.014, 0.148), (0, -0.163, 0.166), shell),
            part("shell_arch_nozzle_mount", (0.018, 0.040, 0.024), (0, -0.009, 0.349), shell),
        ]
    elif design == "d3_tower":
        items += [
            part("shell_lower_tower", (0.058, 0.049, 0.120), (0.018, -0.137, 0.138), shell),
            part("shell_upper_tower", (0.083, 0.052, 0.060), (0.018, -0.137, 0.318), shell),
            part("shell_step_head", (0.078, 0.073, 0.022), (0.018, -0.035, 0.347), shell),
            part("shell_step_foot", (0.105, 0.137, 0.009), (0.012, -0.045, 0.009), shell),
        ]
    elif design == "d4_side":
        items += [
            # A real front opening exposes the reservoir from camera +X.  No
            # opaque solid is retained behind the transparent window plane.
            part("shell_tank_rear", (0.006, 0.046, 0.151), (-0.087, -0.157, 0.169), shell),
            part("shell_tank_side0", (0.099, 0.006, 0.151), (0.012, -0.197, 0.169), shell),
            part("shell_tank_side1", (0.099, 0.006, 0.151), (0.012, -0.117, 0.169), shell),
            part("shell_tank_front_low", (0.006, 0.040, 0.016), (0.111, -0.157, 0.034), shell),
            part("shell_tank_front_high", (0.006, 0.040, 0.018), (0.111, -0.157, 0.302), shell),
            part("shell_tank_cap", (0.111, 0.051, 0.010), (0.012, -0.157, 0.330), shell),
            part("shell_cantilever", (0.051, 0.100, 0.017), (0, -0.055, 0.342), shell),
            part("shell_cantilever_bevel", (0.051, 0.018, 0.014), (0, 0.035, 0.339), shell),
        ]
    elif design == "d5_bridge":
        items += [
            # Recess the wide bridge behind the adjacent operator caps.  The
            # broad pillars remain real colliders without trapping button 0.
            part("shell_bridge_pier0", (0.025, 0.095, 0.1535), (-0.131, -0.060, 0.1715), shell),
            part("shell_bridge_pier1", (0.025, 0.095, 0.1535), (0.131, -0.060, 0.1715), shell),
            part("shell_bridge_beam", (0.156, 0.097, 0.018), (0, -0.060, 0.343), shell),
            part("shell_bridge_rear", (0.106, 0.012, 0.142), (0, -0.147, 0.160), shell),
            part("shell_bridge_base", (0.156, 0.112, 0.009), (0, -0.060, 0.009), shell),
        ]
    else:
        raise ValueError(f"Unknown drinking-water dispenser design: {design}")

    # Reservoir window and the small water body are visual approximations.
    # They live outside the cup bay, not across its opening or button seats.
    if design == "d4_side":
        items += [
            part(
                "reservoir_window",
                (0.004, 0.040, 0.121),
                (0.113, -0.157, 0.165),
                (0.74, 0.86, 0.91),
                opacity=0.20,
                collision=True,
            ),
            part(
                "reservoir_water",
                (0.090, 0.033, 0.067),
                (0.011, -0.157, 0.116),
                (0.20, 0.46, 0.59),
                opacity=0.42,
                collision=False,
            ),
            part("reservoir_window_top", (0.003, 0.044, 0.004), (0.120, -0.157, 0.286), steel),
            part("reservoir_window_bottom", (0.003, 0.044, 0.004), (0.120, -0.157, 0.044), steel),
            part("reservoir_window_left", (0.003, 0.004, 0.121), (0.120, -0.201, 0.165), steel),
            part("reservoir_window_right", (0.003, 0.004, 0.121), (0.120, -0.113, 0.165), steel),
        ]
    else:
        reservoir_y = -0.150
        items += [
            part(
                "reservoir_window",
                (0.070, 0.003, 0.115),
                (0.010, reservoir_y, 0.165),
                (0.74, 0.86, 0.91),
                opacity=0.24,
                collision=False,
            ),
            part(
                "reservoir_water",
                (0.066, 0.002, 0.067),
                (0.010, reservoir_y + 0.001, 0.116),
                (0.30, 0.62, 0.78),
                opacity=0.42,
                collision=False,
            ),
            part("reservoir_window_top", (0.074, 0.005, 0.004), (0.010, reservoir_y, 0.284), steel),
            part(
                "reservoir_window_bottom", (0.074, 0.005, 0.004), (0.010, reservoir_y, 0.046), steel
            ),
            part(
                "reservoir_window_left", (0.004, 0.005, 0.115), (-0.064, reservoir_y, 0.165), steel
            ),
            part(
                "reservoir_window_right", (0.004, 0.005, 0.115), (0.084, reservoir_y, 0.165), steel
            ),
        ]
    items += [
        part("nozzle", (0.007, 0.007, 0.010), (0, 0, 0.315), steel, shape="cylinder"),
        part(
            "nozzle_outlet",
            (0.0048, 0.0048, 0.0003),
            (0, 0, 0.3047),
            dark,
            shape="cylinder",
            collision=False,
        ),
    ]
    # A thin visible drip grid sits on, rather than above, the physical cup floor.
    for i in range(9):
        items.append(
            part(
                f"drip_grid_{i}",
                (0.003, 0.062, 0.0003),
                (-0.056 + i * 0.014, 0.0, SUPPORT_HEIGHT + 0.0002),
                steel,
                collision=False,
            )
        )
    # Give the Panda wrist its demonstrated clearance while keeping every roof
    # and nozzle collider.  Columns/panels are extended from their fixed lower
    # faces; the head is never lifted into a physically unsupported position.
    extended = {
        "d1_box": {"shell_back", "shell_side0", "shell_side1"},
        "d2_arch": {"shell_arch_leg_m1", "shell_arch_leg_p1", "shell_arch_rear"},
        "d3_tower": {"shell_lower_tower"},
        "d4_side": {"shell_tank_rear", "shell_tank_side0", "shell_tank_side1"},
        "d5_bridge": {"shell_bridge_pier0", "shell_bridge_pier1", "shell_bridge_rear"},
    }[design]
    lifted = {
        "d1_box": {"shell_roof"},
        "d2_arch": {"shell_arch_nozzle_mount", *(f"shell_arch_{i:02d}" for i in range(18))},
        "d3_tower": {"shell_upper_tower", "shell_step_head"},
        "d4_side": {
            "shell_tank_cap",
            "shell_cantilever",
            "shell_cantilever_bevel",
            "shell_tank_front_high",
        },
        "d5_bridge": {"shell_bridge_beam"},
    }[design]
    for item in items:
        name = item["name"]
        if name in extended or name in {
            "reservoir_window",
            "reservoir_window_left",
            "reservoir_window_right",
            "reservoir_water",
        }:
            item["half_size"][2] += HEAD_RISE / 2
            item["position"][2] += HEAD_RISE / 2
        elif name in lifted or name in {"nozzle", "nozzle_outlet", "reservoir_window_top"}:
            item["position"][2] += HEAD_RISE
    return items


def visual_finishes(stage, items, folder):
    """Metal accents and actual printed labels; never encode hidden task state."""
    metal = UsdShade.Material.Define(stage, "/Model/MetalFinish")
    shader = UsdShade.Shader.Define(stage, "/Model/MetalFinish/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.23, 0.28, 0.31))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.85)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.24)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    metal.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for item in items:
        name = item["name"]
        if (
            name == "nozzle"
            or name.startswith("drip_grid_")
            or name.startswith("reservoir_window_")
        ):
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(f"/Model/{name}/geometry")).Bind(
                metal
            )
    window_shader = UsdShade.Shader(stage.GetPrimAtPath("/Model/reservoir_window/Material/Shader"))
    if window_shader:
        window_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.12)
        window_shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.47)
    label_dir = FAMILY_ROOT / "surfaces/labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 50)
    for role in ("start", "stop"):
        image_path = label_dir / f"{role}.png"
        if not image_path.exists():
            label = Image.new("RGB", (320, 100), "white")
            draw = ImageDraw.Draw(label)
            draw.text((160, 50), role.upper(), font=font, fill=(20, 30, 38), anchor="mm")
            label.save(image_path)
        base = f"/Model/control_{role}_label/geometry"
        stage.RemovePrim(base)
        mesh = UsdGeom.Mesh.Define(stage, base)
        mesh.CreatePointsAttr(
            [(0, -0.040, -0.012), (0, 0.040, -0.012), (0, 0.040, 0.012), (0, -0.040, 0.012)]
        )
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
        ).Set([(0, 0), (1, 0), (1, 1), (0, 1)])
        material = UsdShade.Material.Define(stage, f"/Model/Label_{role}")
        surface = UsdShade.Shader.Define(stage, f"/Model/Label_{role}/Shader")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.65)
        texture = UsdShade.Shader.Define(stage, f"/Model/Label_{role}/Texture")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(os.path.relpath(image_path, folder))
        )
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        uv = UsdShade.Shader.Define(stage, f"/Model/Label_{role}/UV")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            uv.ConnectableAPI(), "result"
        )
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            texture.ConnectableAPI(), "rgb"
        )
        surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def bevel_boxes(stage, items):
    """Small planar chamfers give exterior boxes physical, textured edges."""
    for item in items:
        if item.get("shape", "box") != "box" or item["name"].startswith("reservoir_"):
            continue
        base = "/Model/" + item["name"] + "/geometry"
        old = stage.GetPrimAtPath(base)
        visual, _ = UsdShade.MaterialBindingAPI(old).ComputeBoundMaterial()
        physics, _ = UsdShade.MaterialBindingAPI(old).ComputeBoundMaterial(
            materialPurpose="physics"
        )
        visual_path = visual.GetPath() if visual else None
        physics_path = physics.GetPath() if physics else None
        hx, hy, hz = item["half_size"]
        bevel = min(0.002, min(hx, hy, hz) * 0.20)
        if bevel < 0.00035:
            continue
        pts = []
        for kept_axis in range(3):
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        pts.append(
                            [
                                s * (h if a == kept_axis else h - bevel)
                                for a, (s, h) in enumerate(zip((sx, sy, sz), (hx, hy, hz)))
                            ]
                        )
        points = np.asarray(pts)
        faces = []
        for face in ConvexHull(points).simplices:
            tri = list(map(int, face))
            coords = points[tri]
            if (
                np.dot(np.cross(coords[1] - coords[0], coords[2] - coords[0]), coords.mean(axis=0))
                < 0
            ):
                tri.reverse()
            faces.append(tri)
        stage.RemovePrim(base)
        mesh = UsdGeom.Mesh.Define(stage, base)
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
        mesh.CreateSubdivisionSchemeAttr("none")
        uv = []
        for face in faces:
            coords = points[face]
            normal = np.cross(coords[1] - coords[0], coords[2] - coords[0])
            axes = [i for i in range(3) if i != np.argmax(np.abs(normal))]
            uv += [
                Gf.Vec2f(
                    float(p[axes[0]] / (2 * item["half_size"][axes[0]]) + 0.5),
                    float(p[axes[1]] / (2 * item["half_size"][axes[1]]) + 0.5),
                )
                for p in coords
            ]
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
        ).Set(uv)
        if visual_path:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
                UsdShade.Material(stage.GetPrimAtPath(visual_path))
            )
        if item.get("collision", True):
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
            if physics_path:
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
                    UsdShade.Material(stage.GetPrimAtPath(physics_path)), materialPurpose="physics"
                )


def interface(design, version=4):
    result = {
        "units": "m_kg_s",
        "design": design,
        "local_frame": "Z up; origin at tabletop below the cup; no root rotation assumed",
        "cup_center_xy_m": [0, 0],
        "cup_support_height_m": SUPPORT_HEIGHT,
        "cup_support_half_extent_m": [0.075, 0.075],
        "discharge_local_m": list(OUTLET),
        "outlet_local_m": list(OUTLET),
        "outlet_ray_clearance_below_nozzle_m": 0.001,
        "roof_under_local_m": 0.325 + HEAD_RISE,
        "head_rise_m": HEAD_RISE,
        "button_origins_local_m": [list(p) for p in BUTTONS],
        "button_roots_local_m": [list(p) for p in BUTTONS],
        "button_axis_local": [0, 0, -1],
        "button_stroke_m": 0.014,
        "button_stem_openings_half_size_m": [0.050, 0.043],
        "button_mount_floor_top_m": 0.224 + CONTROL_DELTA_Z,
        "button_pressed_stem_bottom_m": 0.250 + CONTROL_DELTA_Z,
        "suggested_instance_position_m": [0.08, -0.22, 0.8],
        "native_buttons_separate": True,
    }
    if design == "d1_box" and version >= 5:
        result["robot_side_access"] = dict(
            x_side_m=-0.116,
            y_min_m=-0.060,
            y_max_m=0.087,
            z_min_m=0.120,
            z_max_m=0.400,
            open_at_front=True,
        )
        result["camera_side_window"] = dict(
            x_side_m=0.116,
            y_min_m=-0.060,
            y_max_m=0.065,
            z_min_m=0.060,
            z_max_m=0.240,
            physically_open=True,
        )
    return result


def collision_vertices(stage, prefix="/Model"):
    """Read authored collider geometry, rather than trusting recipe names."""
    cache, result = UsdGeom.XformCache(), {}
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith(prefix) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        elif prim.IsA(UsdGeom.Cube):
            half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
            points = np.asarray(
                [(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)]
            )
        elif prim.IsA(UsdGeom.Cylinder):
            cylinder = UsdGeom.Cylinder(prim)
            r, h = cylinder.GetRadiusAttr().Get(), cylinder.GetHeightAttr().Get() / 2
            points = np.asarray(
                [
                    (r * math.cos(i * math.tau / 64), r * math.sin(i * math.tau / 64), z)
                    for i in range(64)
                    for z in (-h, h)
                ]
            )
        else:
            raise ValueError(f"Unsupported audit collider {prim.GetPath()}: {prim.GetTypeName()}")
        transform = cache.GetLocalToWorldTransform(prim)
        result[str(prim.GetPath())] = np.asarray(
            [transform.Transform(Gf.Vec3d(*p)) for p in points]
        )
    return result


def overlap_margin(a, b):
    """Positive shared-interior radius means convex meshes intersect volumetrically."""
    if np.any(
        np.minimum(a.max(axis=0), b.max(axis=0)) - np.maximum(a.min(axis=0), b.min(axis=0)) <= 1e-8
    ):
        return 0.0
    planes = np.vstack([ConvexHull(a).equations, ConvexHull(b).equations])
    solved = linprog(
        [0, 0, 0, -1],
        A_ub=np.column_stack([planes[:, :3], np.ones(len(planes))]),
        b_ub=-planes[:, 3],
        bounds=[(None, None)] * 3 + [(0, None)],
        method="highs",
    )
    return float(solved.x[3]) if solved.success else 0.0


def audit(folder):
    """Conservative CPU sweep; native PhysX contact evidence is still required."""
    from scripts.check_assets.inspect import check_usd

    path = folder / "asset.usd"
    check_usd(path)
    static = collision_vertices(Usd.Stage.Open(str(path)))
    points = json.loads((folder / "interface.json").read_text())
    button_origins = points["button_roots_local_m"]
    intersections, cases = [], 0
    for design in ("round_flat", "round_raised", "mushroom", "square", "rectangular"):
        button_path = (
            ROOT
            / f"assets/models/mechanisms/pushbutton/variants/{design}_molded_polymer_green/v1/asset.usd"
        )
        moving = collision_vertices(Usd.Stage.Open(str(button_path)), "/Model/moving/")
        for button, origin in enumerate(button_origins):
            for travel in (0.0, 0.007, 0.014):
                offset = np.asarray(origin) - np.asarray((0, 0, travel))
                for moving_name, points in moving.items():
                    cases += 1
                    for static_name, fixed in static.items():
                        margin = overlap_margin(points + offset, fixed)
                        if margin > 1e-5:
                            intersections.append(
                                dict(
                                    button_shape=design,
                                    button_index=button,
                                    travel_m=travel,
                                    moving=moving_name,
                                    shell=static_name,
                                    margin_m=margin,
                                )
                            )
    # A slender vertical cylinder represents the actual clear 25 mL cup envelope.
    probe = np.asarray(
        [
            (0.020 * math.cos(i * math.tau / 64), 0.020 * math.sin(i * math.tau / 64), z)
            for i in range(64)
            for z in (SUPPORT_HEIGHT + 0.0005, SUPPORT_HEIGHT + 0.060)
        ]
    )
    cup_intersections = [
        {"shell": name, "margin_m": overlap_margin(probe, points)}
        for name, points in static.items()
        if overlap_margin(probe, points) > 1e-5
    ]
    report = dict(
        usd_valid=True,
        collider_count=len(static),
        button_swept_cases=cases,
        button_shell_intersections=intersections,
        cup_envelope_intersections=cup_intersections,
        scope="CPU authored convex geometry; 64-sided cylinder approximation. Not native articulation or contact validation.",
    )
    if intersections or cup_intersections:
        raise ValueError(json.dumps(report, indent=2))
    return report


def build(design="d4_side", texture="molded_polymer", color="white", version=None):
    if design not in DESIGNS or texture not in TEXTURES or color not in COLORS:
        raise ValueError("Unsupported water dispenser attribute selection")
    version = current_version(design) if version is None else version
    if type(version) is not int or version < 1:
        raise ValueError("Water dispenser version must be a positive integer")
    variant = f"{design}_{texture}_{color}"
    folder = FAMILY_ROOT / "variants" / variant / f"v{version}"
    path = folder / "asset.usd"
    if path.exists():
        raise FileExistsError(f"Asset version already exists; use a new --version: {path}")
    folder.mkdir(parents=True, exist_ok=True)
    items = housing_parts(design, color, version)
    params = {
        "half_size": [0.265, 0.272, 0.195 + HEAD_RISE / 2],
        "parts": items,
        "support_height_m": SUPPORT_HEIGHT,
        "discharge_local_m": list(OUTLET),
        "button_origins_local_m": [list(p) for p in BUTTONS],
        "functional_interface": interface(design, version),
    }
    author(
        path, EntitySpec("station", "container", "template/compound", (0, 0, 0), params), "compound"
    )
    stage = Usd.Stage.Open(str(path))
    finish(
        stage,
        [p for p in items if p["name"].startswith("shell_") or p["name"] == "cup_support"],
        folder,
        texture,
        color,
        "water_dispenser",
        design,
    )
    bevel_boxes(stage, items)
    visual_finishes(stage, items, folder)
    stage.GetRootLayer().Save()
    bounds = (
        UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
        .ComputeWorldBound(stage.GetDefaultPrim())
        .ComputeAlignedRange()
    )
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/compound", "parameters": params}, sort_keys=False)
    )
    metadata = {
        "physics": {"role": "container", "static": True},
        "visual": {
            "attributes": {"design": design, "texture": texture, "color": color},
            "color_parts": "opaque cabinet and cup-support shell only",
        },
        "geometry": {
            "units": "m",
            "bounds_m": [list(bounds.GetMin()), list(bounds.GetMax())],
            "dimensions_m": list(bounds.GetSize()),
            **interface(design, version),
        },
        "active": {},
        "passive": {
            "functions": [
                "fixed countertop cup support",
                "single-outlet alignment",
                "open filling cavity",
                "two independent native-button mounting seats",
            ],
            "functional": {
                "cup_support": {
                    "base_link": "/Model",
                    "frame": [[0, 0, SUPPORT_HEIGHT, 1, 0, 0, 0]],
                    "consumer": "container support_height_m and native placement",
                },
                "outlet": {
                    "base_link": "/Model",
                    "frame": [[*OUTLET, 1, 0, 0, 0]],
                    "consumer": "task supply ray origin",
                },
            },
        },
        "limitations": [
            "Buttons are separate native mechanism entities; this housing does not simulate electronics.",
            "Task uses a reduced volume model, not CFD or resolved flow inside the reservoir/nozzle.",
            "Reservoir water is a visual-only fixed approximation; D4's transparent window has static collision.",
            "No heating, cooling, filtering, automatic shutoff or soft deformation is declared.",
        ],
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (folder / "interface.json").write_text(json.dumps(interface(design, version), indent=2) + "\n")
    (folder / "source.json").write_text(
        json.dumps(
            {
                "original_geometry": True,
                "license": "Apache-2.0",
                "references": REFERENCES,
                "reference_scope": "Structural references only; not manufacturer CAD or calibrated product dimensions.",
                "surface_source": "Existing RBench receptacle normal/roughness textures, preserved by relative dependency.",
                "concept": "Approved task31 AI concept v2; actual collision geometry authored separately.",
            },
            indent=2,
        )
        + "\n"
    )
    manifest = {
        "asset_id": "water_dispenser_" + variant,
        "version": version,
        "category": "furniture",
        "family": "water_dispenser",
        "variant": variant,
        "parameters": "parameters.yaml",
        "metadata": "metadata.json",
        "usd": "asset.usd",
        "files": ["asset.usd", "parameters.yaml", "metadata.json", "interface.json", "source.json"],
        "units": "m_kg_s",
        "license": "Apache-2.0",
        "author_script": "scripts/build_assets/water_dispenser_assets.py",
        "acceptance": {
            "collision_overlay": "not_checked",
            "functions": "not_checked",
            "robot_video": "not_checked",
        },
    }
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", choices=DESIGNS, default="d4_side")
    parser.add_argument("--texture", choices=TEXTURES, default="molded_polymer")
    parser.add_argument("--color", choices=tuple(COLORS), default="white")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--version", type=int, help="Default: D1 v5; other designs v4")
    parser.add_argument(
        "--audit",
        action="store_true",
        help="CPU-check the selected existing bundle without rebuilding",
    )
    args = parser.parse_args()
    if args.audit:
        version = args.version if args.version is not None else current_version(args.design)
        folder = (
            FAMILY_ROOT / "variants" / f"{args.design}_{args.texture}_{args.color}" / f"v{version}"
        )
        print(json.dumps(audit(folder), indent=2))
        return
    paths, skipped = [], []
    for d in DESIGNS if args.all else (args.design,):
        version = args.version if args.version is not None else current_version(d)
        for t in TEXTURES if args.all else (args.texture,):
            for c in COLORS if args.all else (args.color,):
                existing = FAMILY_ROOT / "variants" / f"{d}_{t}_{c}" / f"v{version}"
                if args.all and (existing / "asset.usd").exists():
                    from rbench.env.scene.assets import AssetLibrary

                    AssetLibrary.verify_bundle(existing)
                    skipped.append(existing)
                else:
                    paths.append(build(d, t, c, version))
    print(
        json.dumps(
            {
                "built": len(paths),
                "skipped_existing": len(skipped),
                "registered": False,
                "paths": [str(p.relative_to(ROOT)) for p in paths],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
