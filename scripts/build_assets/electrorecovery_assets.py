"""Author the first, unaccepted electrorecovery bench assets without starting Isaac.

Run from the intended checkout: PYTHONPATH=$PWD python -m
scripts.build_assets.electrorecovery_assets.  make_scene() returns resolved EntitySpec
objects; state_visuals() returns native VisualCommands.  The copper radius is a
deliberately amplified display variable, never deposited mass or collision size.
"""

import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.assets import AssetResolver
from rbench.env.scene.mechanisms import HingeDefinition
from rbench.env.scene.objects import SceneObject
from rbench.env.scene.scene_types import EntitySpec, SceneSpec, VisualCommand
from rbench.task.tasks.electrorecovery import ElectrorecoveryConfig as ElectrorecoveryConfig
from scripts.build_assets.electrorecovery_finish import beveled_box, smooth_tube
from scripts.build_assets.geometry import author, validate_parts
from scripts.build_assets.mixing_assets import optical, part
from scripts.build_assets.package import refresh_dependencies

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "assets/models/lab/electrorecovery_apparatus/variants/bench_v1/v1"
COPPER = (0.67, 0.11, 0.065)
SILVER = (0.72, 0.75, 0.77)
BLACK = (0.025, 0.032, 0.037)
BRASS = (0.64, 0.43, 0.14)
WHITE = (0.72, 0.75, 0.75)
Q_Y = (math.sqrt(0.5), math.sqrt(0.5), 0, 0)
STATES = {
    "gray_core": (0.0, 0.0),
    "full_copper": (1.0, 0.0),
    "first_silver": (1.0, 0.10),
    "late_silver": (1.0, 0.85),
}
PATCH_COUNT = 32


def cylinder(name, radius, length, position, color, **kwargs):
    return part(name, (radius, radius, length / 2), position, color, shape="cylinder", **kwargs)


BENCH_ORIGINS = {
    "cell": (0.12, 0.08, 0),
    "cathode": (0.204, 0.08, 0),
    "knife_switch": (-0.30, -0.16, 0.065),
    "dc_supply": (-0.22, 0.07, 0),
    "leads": (0, 0, 0),
}
PORT_DEFINITIONS = {
    "power_positive": ("dc_supply", (-0.070, -0.108, 0.038)),
    "power_negative": ("dc_supply", (-0.025, -0.108, 0.038)),
    "switch_input": ("knife_switch", (0, -0.045, -0.006)),
    "switch_output": ("knife_switch", (0.100, -0.045, -0.006)),
    "anode": ("cell", (-0.084, 0, 0.287)),
    "cathode": ("cathode", (0, 0, 0.347)),
}
MAIN_CAMERA = (0.95, -0.85, 1.45)
ANCHOR = (-0.05, 0.02)


def rotate_z(point, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * point[0] - s * point[1], s * point[0] + c * point[1], point[2])


def scene_poses(table_z=0.8, front_facing=True):
    group_yaw = (
        math.atan2(MAIN_CAMERA[0] - ANCHOR[0], -(MAIN_CAMERA[1] - ANCHOR[1])) if front_facing else 0
    )
    positions = {}
    for name, p in BENCH_ORIGINS.items():
        v = rotate_z((p[0] - ANCHOR[0], p[1] - ANCHOR[1], p[2]), group_yaw)
        positions[name] = (ANCHOR[0] + v[0], ANCHOR[1] + v[1], table_z + v[2])
    yaws = {name: group_yaw for name in positions}
    # One camera-aligned tabletop frame keeps all appliance edges parallel.
    # PSU and tank fronts share a row; the switch is centered before the PSU.
    return positions, yaws


def wiring_ports(front_facing=True):
    # Regenerate every endpoint from its actual device pose and metal pin.
    positions, yaws = scene_poses(0, front_facing)
    root = positions["leads"]
    root_yaw = yaws["leads"]
    ports = {}
    for key, (device, local) in PORT_DEFINITIONS.items():
        d = rotate_z(local, yaws[device])
        world = tuple(positions[device][i] + d[i] for i in range(3))
        ports[key] = rotate_z(tuple(world[i] - root[i] for i in range(3)), -root_yaw)
    return ports


def lead_routes():
    old = dict(
        power_positive=(-0.290, -0.038, 0.038),
        power_negative=(-0.245, -0.038, 0.038),
        switch_input=(-0.300, -0.205, 0.059),
        switch_output=(-0.200, -0.205, 0.059),
        anode=(0.036, 0.08, 0.287),
        cathode=(0.204, 0.08, 0.347),
    )
    p = old
    routes = {
        "positive_to_switch": [
            p["power_positive"],
            (-0.355, -0.065, 0.020),
            (-0.365, -0.20, 0.018),
            (-0.330, -0.270, 0.018),
            (-0.300, -0.245, 0.040),
            p["switch_input"],
        ],
        "switch_to_anode": [
            p["switch_output"],
            (-0.200, -0.245, 0.049),
            (-0.140, -0.255, 0.048),
            (-0.085, -0.255, 0.040),
            (-0.060, -0.10, 0.018),
            (-0.055, 0.185, 0.022),
            (-0.020, 0.225, 0.205),
            (0.036, 0.19, 0.300),
            p["anode"],
        ],
        "cathode_return": [
            p["cathode"],
            (0.160, 0.150, 0.370),
            (-0.045, 0.165, 0.350),
            (-0.095, 0.130, 0.260),
            (-0.095, 0.065, 0.130),
            (-0.120, -0.065, 0.050),
            (-0.200, -0.065, 0.022),
            p["power_negative"],
        ],
    }
    ports = wiring_ports()
    ends = {
        "positive_to_switch": ("power_positive", "switch_input"),
        "switch_to_anode": ("switch_output", "anode"),
        "cathode_return": ("cathode", "power_negative"),
    }
    for name, points in routes.items():
        start, end = ends[name]
        ds = tuple(ports[start][i] - old[start][i] for i in range(3))
        de = tuple(ports[end][i] - old[end][i] for i in range(3))
        distances = [0.0]
        for a, b in zip(points, points[1:]):
            distances.append(distances[-1] + math.dist(a, b))
        routes[name] = [
            tuple(
                v[i] + (1 - d / distances[-1]) * ds[i] + d / distances[-1] * de[i] for i in range(3)
            )
            for v, d in zip(points, distances)
        ]
        routes[name][0] = ports[start]
        routes[name][-1] = ports[end]
    return routes


def wire_parts(name, points, color, radius=0.0023):
    # A separate enclosed conductor runs inside the visible insulation.
    return [
        part(name, (radius, radius, radius), (0, 0, 0), color, collision=False),
        part(
            name + "_core",
            (0.0008, 0.0008, 0.0008),
            (0, 0, 0),
            BRASS,
            collision=False,
            visible=False,
        ),
    ]


def recipes():
    glass = (0.96, 0.985, 0.99)
    tank = [part("glass_floor", (0.15, 0.09, 0.0025), (0, 0, 0.0025), glass)]
    for sign, suffix in ((-1, "neg"), (1, "pos")):
        tank += [
            part("glass_x_" + suffix, (0.0025, 0.09, 0.1175), (sign * 0.1475, 0, 0.1225), glass),
            part("glass_y_" + suffix, (0.145, 0.0025, 0.1175), (0, sign * 0.0875, 0.1225), glass),
        ]
        tank += [
            part(
                "rim_x_" + suffix,
                (0.003, 0.091, 0.003),
                (sign * 0.148, 0, 0.240),
                (0.45, 0.58, 0.60),
                collision=False,
            )
        ]
    tank += [
        part(
            "liquid",
            (0.1445, 0.0845, 0.0825),
            (0, 0, 0.0875),
            (0.64, 0.86, 0.91),
            collision=False,
            opacity=0.055,
        ),
        part(
            "anode",
            (0.004, 0.036, 0.088),
            (-0.084, 0, 0.130),
            SILVER,
            orientation_wxyz=(math.sqrt(0.5), 0, 0, math.sqrt(0.5)),
        ),
        cylinder("anode_terminal", 0.004, 0.060, (-0.084, 0, 0.245), SILVER),
        cylinder("anode_plug_pin", 0.003, 0.018, (-0.084, 0, 0.279), BRASS, collision=False),
        cylinder(
            "anode_plug_boot",
            0.006,
            0.018,
            (-0.084, 0, 0.280),
            (0.48, 0.012, 0.008),
            collision=False,
        ),
        part("anode_clamp", (0.024, 0.036, 0.010), (-0.084, 0, 0.247), BLACK),
    ]
    # Thin meniscus edge makes the single clear liquid surface readable.
    for sign, suffix in ((-1, "front"), (1, "rear")):
        tank.append(
            part(
                "waterline_" + suffix,
                (0.1445, 0.00045, 0.00045),
                (0, sign * 0.0845, 0.170),
                (0.38, 0.72, 0.78),
                collision=False,
                opacity=0.5,
            )
        )
    for sign, suffix in ((-1, "left"), (1, "right")):
        tank.append(
            part(
                "waterline_" + suffix,
                (0.00045, 0.0845, 0.00045),
                (sign * 0.1445, 0, 0.170),
                (0.38, 0.72, 0.78),
                collision=False,
                opacity=0.5,
            )
        )
    # A single light rim frame carries both electrodes.
    for sign, suffix in ((-1, "front"), (1, "rear")):
        tank.append(
            part("support_" + suffix, (0.153, 0.006, 0.005), (0, sign * 0.026, 0.247), WHITE)
        )
    for sign, suffix in ((-1, "left"), (1, "right")):
        tank.append(
            part("bridge_" + suffix, (0.006, 0.026, 0.005), (sign * 0.147, 0, 0.247), WHITE)
        )
    cathode = [
        cylinder("core", 0.010, 0.130, (0, 0, 0.105), SILVER, collision=False),
        cylinder("copper_shell", 0.020, 0.130, (0, 0, 0.105), COPPER, collision=False, opacity=0),
        cylinder("maximum_envelope", 0.021, 0.130, (0, 0, 0.105), BLACK, visible=False),
        cylinder("insulator", 0.0105, 0.111, (0, 0, 0.2205), BLACK),
        part("carrier_shoulder", (0.026, 0.032, 0.006), (0, 0, 0.258), WHITE),
        cylinder("carrier_grip", 0.016, 0.050, (0, 0, 0.295), BLACK),
        cylinder("internal_conductor", 0.0045, 0.178, (0, 0, 0.244), SILVER, collision=False),
        cylinder("terminal_stud", 0.0045, 0.016, (0, 0, 0.326), SILVER),
        cylinder("terminal_nut", 0.008, 0.004, (0, 0, 0.322), SILVER),
        cylinder("cathode_plug_pin", 0.003, 0.024, (0, 0, 0.337), BRASS, collision=False),
        cylinder("cathode_plug_boot", 0.006, 0.020, (0, 0, 0.340), BLACK, collision=False),
    ]
    for i in range(PATCH_COUNT):
        cathode.append(
            part(
                f"nickel_{i:02d}",
                (0.021, 0.021, 0.065),
                (0, 0, 0.105),
                SILVER,
                collision=False,
                opacity=0,
            )
        )
    fixed = [
        part("base", (0.110, 0.075, 0.0125), (0.080, 0, -0.0525), BLACK),
        part("pivot_pedestal", (0.020, 0.025, 0.016), (0, 0, -0.024), BRASS),
        cylinder(
            "pivot_pin", 0.011, 0.055, (0, 0, 0), BRASS, orientation_wxyz=Q_Y, collision=False
        ),
        part("contact_stop", (0.018, 0.014, 0.004), (0.100, 0, -0.007), BRASS),
        cylinder("binding_input", 0.007, 0.024, (0, -0.045, -0.025), BRASS),
        cylinder("binding_output", 0.007, 0.024, (0.100, -0.045, -0.025), BRASS),
        cylinder("input_mount", 0.011, 0.006, (0, -0.045, -0.038), BRASS),
        cylinder("output_mount", 0.011, 0.006, (0.100, -0.045, -0.038), BRASS),
        part("input_busbar", (0.009, 0.026, 0.003), (0, -0.0225, -0.033), BRASS),
        part("output_busbar", (0.009, 0.026, 0.003), (0.100, -0.0225, -0.033), BRASS),
        part("output_riser", (0.009, 0.009, 0.011), (0.100, -0.003, -0.021), BRASS),
        cylinder("input_plug_pin", 0.003, 0.026, (0, -0.045, -0.017), BRASS, collision=False),
        cylinder("output_plug_pin", 0.003, 0.026, (0.100, -0.045, -0.017), BRASS, collision=False),
        cylinder(
            "input_plug_boot",
            0.006,
            0.014,
            (0, -0.045, -0.010),
            (0.48, 0.012, 0.008),
            collision=False,
        ),
        cylinder(
            "output_plug_boot",
            0.006,
            0.014,
            (0.100, -0.045, -0.010),
            (0.48, 0.012, 0.008),
            collision=False,
        ),
    ]
    for s, suffix in ((-1, "a"), (1, "b")):
        fixed.append(
            part("contact_jaw_" + suffix, (0.018, 0.002, 0.011), (0.100, s * 0.012, 0.002), BRASS)
        )
    moving = [
        part("blade", (0.068, 0.008, 0.003), (0.068, 0, 0), BRASS),
        cylinder("handle", 0.016, 0.050, (0.150, 0, 0), BLACK, orientation_wxyz=Q_Y),
    ]
    switch = {
        "half_size": [0.110, 0.075],
        "axis": [0, -1, 0],
        "angle_limits_rad": [0, math.pi / 2],
        "initial_angle_rad": 0,
        "mass_kg": 0.10,
        "center_of_mass_m": [0.100, 0, 0],
        "inertia_diagonal_kg_m2": [0.000025, 0.000100, 0.000120],
        "joint_stiffness": 0,
        "joint_damping": 0.20,
        "effort_limit_nm": 8,
        "handle_offset_m": [0.150, 0, 0],
        "fixed_parts": fixed,
        "moving_parts": moving,
        "excluded_collision_pairs": [["fixed/pivot_pedestal", "moving/blade"]],
    }
    supply = [
        part("housing", (0.105, 0.075, 0.065), (0, 0, 0.075), WHITE),
        part("front_panel", (0.101, 0.003, 0.060), (0, -0.077, 0.075), (0.16, 0.20, 0.23)),
        part(
            "display",
            (0.058, 0.001, 0.021),
            (-0.027, -0.081, 0.102),
            (0.004, 0.016, 0.018),
            collision=False,
        ),
        cylinder("current_knob", 0.018, 0.015, (0.067, -0.088, 0.098), BLACK, orientation_wxyz=Q_Y),
        cylinder("voltage_knob", 0.013, 0.015, (0.067, -0.088, 0.050), BLACK, orientation_wxyz=Q_Y),
    ]
    for i, (x, y) in enumerate(
        ((-0.080, -0.055), (-0.080, 0.055), (0.080, -0.055), (0.080, 0.055))
    ):
        supply.append(cylinder(f"foot_{i}", 0.012, 0.010, (x, y, 0.005), BLACK))
    for x, name, color in ((-0.070, "positive", (0.65, 0.015, 0.01)), (-0.025, "negative", BLACK)):
        supply.append(cylinder(name, 0.008, 0.013, (x, -0.087, 0.038), color, orientation_wxyz=Q_Y))
        supply.append(
            cylinder(
                name + "_plug_pin",
                0.003,
                0.028,
                (x, -0.097, 0.038),
                BRASS,
                orientation_wxyz=Q_Y,
                collision=False,
            )
        )
        supply.append(
            cylinder(
                name + "_plug_boot",
                0.006,
                0.020,
                (x, -0.102, 0.038),
                color,
                orientation_wxyz=Q_Y,
                collision=False,
            )
        )
        supply.append(
            part(
                name + "_polarity_horizontal",
                (0.006, 0.0006, 0.001),
                (x, -0.0815, 0.062),
                (0.92, 0.94, 0.94),
                collision=False,
            )
        )
        if name == "positive":
            supply.append(
                part(
                    name + "_polarity_vertical",
                    (0.001, 0.0006, 0.006),
                    (x, -0.0815, 0.062),
                    (0.92, 0.94, 0.94),
                    collision=False,
                )
            )
    # Display is a fixed illustrative reading; caller must connect it to the process.
    segments = {"0": "abcdef", "1": "bc", "8": "abcdefg"}
    locations = {
        "a": (0, 0.012, 0.006, 0.001),
        "g": (0, 0, 0.006, 0.001),
        "d": (0, -0.012, 0.006, 0.001),
        "b": (0.007, 0.006, 0.001, 0.005),
        "c": (0.007, -0.006, 0.001, 0.005),
        "e": (-0.007, -0.006, 0.001, 0.005),
        "f": (-0.007, 0.006, 0.001, 0.005),
    }
    for i, char in enumerate("010"):
        for key in "abcdefg":
            x, z, hx, hz = locations[key]
            supply.append(
                part(
                    f"digit_{i}_{key}",
                    (hx, 0.0006, hz),
                    (-0.060 + 0.023 * i + x, -0.0825, 0.102 + z),
                    (0.22, 0.78, 0.70),
                    collision=False,
                    opacity=float(key in segments[char]),
                )
            )
    supply.append(
        part(
            "decimal",
            (0.0013, 0.0006, 0.0013),
            (-0.047, -0.0825, 0.090),
            (0.22, 0.78, 0.70),
            collision=False,
        )
    )
    wires = []
    for name, points in lead_routes().items():
        color = (0.045, 0.055, 0.060) if name == "cathode_return" else (0.48, 0.012, 0.008)
        radius = 0.003 if name == "cathode_return" else 0.0023
        wires.extend(wire_parts(name, points, color, radius=radius))
    return {
        "cell": ("compound", {"half_size": [0.150, 0.100, 0.260], "parts": tank}),
        "cathode": ("compound", {"half_size": [0.030, 0.047, 0.320], "parts": cathode}),
        "knife_switch": ("hinge", switch),
        "dc_supply": ("compound", {"half_size": [0.105, 0.095, 0.140], "parts": supply}),
        "leads": ("compound", {"half_size": [0.40, 0.30, 0.325], "parts": wires}),
    }


def metal(stage, base, color, roughness=0.28, metallic=1.0):
    shader = UsdShade.Shader.Get(stage, base + "/Material/Shader")
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.GetInput("diffuseColor").Set(Gf.Vec3f(*color))
    shader.GetInput("roughness").Set(roughness)


def rounded_rod(stage, base, radius):
    """Closed rounded ends, narrow shoulder, no caps coplanar with the water."""
    path = base + "/geometry"
    stage.RemovePrim(path)
    mesh = UsdGeom.Mesh.Define(stage, path)
    profile = [
        (0.45 * radius, -0.064),
        (0.80 * radius, -0.061),
        (radius, -0.055),
        (radius, 0.053),
        (0.98 * radius, 0.057),
        (0.90 * radius, 0.060),
        (0.76 * radius, 0.062),
        (0.60 * radius, 0.063),
    ]
    n = 96
    points = [(0, 0, -0.065)]
    normals = [(0, 0, -1)]
    for row, (r, z) in enumerate(profile):
        before = (0, -0.065) if row == 0 else profile[row - 1]
        after = (0, 0.063) if row == len(profile) - 1 else profile[row + 1]
        dr, dz = after[0] - before[0], after[1] - before[1]
        for i in range(n):
            t = 2 * math.pi * i / n
            points.append((r * math.cos(t), r * math.sin(t), z))
            v = Gf.Vec3f(dz * math.cos(t), dz * math.sin(t), -dr)
            normals.append(tuple(v.GetNormalized()))
    top = len(points)
    points.append((0, 0, 0.063))
    normals.append((0, 0, 1))
    faces = [[0, 1 + (i + 1) % n, 1 + i] for i in range(n)]
    for row in range(len(profile) - 1):
        lo, hi = 1 + row * n, 1 + (row + 1) * n
        faces += [[lo + i, lo + (i + 1) % n, hi + (i + 1) % n, hi + i] for i in range(n)]
    lo = 1 + (len(profile) - 1) * n
    faces += [[lo + i, lo + (i + 1) % n, top] for i in range(n)]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        UsdShade.Material.Get(stage, base + "/Material")
    )


def nickel_patch(stage, base, index):
    path = base + "/geometry"
    stage.RemovePrim(path)
    mesh = UsdGeom.Mesh.Define(stage, path)
    # Approximately 8 mm wide by 12 mm high rounded islands, flush to the
    # cylindrical wall. Early islands are staggered on its camera-facing middle
    # and upper middle, never on the rounded bottom or along a horizontal ring.
    early = ((-0.90, 0.012), (-0.15, 0.035), (-1.55, -0.006))
    if index < len(early):
        center, z = early[index]
    else:
        center = index * 2.3999632297
        z = -0.037 + ((index * 0.61803398875) % 1) * 0.087
    radius = 0.02035
    count = 24
    points = [(radius * math.cos(center), radius * math.sin(center), z)]
    for k in range(count):
        phase = 2 * math.pi * k / count
        uneven = 1 + 0.055 * math.sin(3 * phase + index)
        theta = center + 0.1965 * math.cos(phase) * uneven
        points.append(
            (
                radius * math.cos(theta),
                radius * math.sin(theta),
                z + 0.006 * math.sin(phase) * uneven,
            )
        )
    faces = [[0, k + 1, (k + 1) % count + 1] for k in range(count)]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateNormalsAttr([Gf.Vec3f(x, y, 0).GetNormalized() for x, y, _ in points])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        UsdShade.Material.Get(stage, base + "/Material")
    )


def state_visuals(cu_progress=0.0, ni_fraction=0.0):
    """Display API only: 0..1 copper progress and normalized patch activation.

    ni_fraction is NOT a calibrated chemical mass fraction or exact area fraction.
    No geometry, collision envelope, electrical state or process mass is mutated.
    """
    if not 0 <= cu_progress <= 1 or not 0 <= ni_fraction <= 1:
        raise ValueError("display progress values must lie in [0, 1]")
    radius_scale = 0.5 + 0.5 * cu_progress
    display = ElectrorecoveryConfig()
    fraction = display.copper_color_fraction(cu_progress * display.visual_full_mass_g)
    surface_color = tuple(a + (b - a) * fraction for a, b in zip(SILVER, COPPER))
    commands = [
        VisualCommand("cathode", "core", opacity=float(cu_progress == 0)),
        VisualCommand(
            "cathode",
            "copper_shell",
            opacity=float(cu_progress > 0),
            color=surface_color,
            scale=(radius_scale, radius_scale, 1.0),
        ),
    ]
    for i in range(PATCH_COUNT):
        commands.append(
            VisualCommand(
                "cathode",
                f"nickel_{i:02d}",
                opacity=float(i < round(ni_fraction * PATCH_COUNT)),
                scale=(radius_scale, radius_scale, 1.0),
            )
        )
    return tuple(commands)


def state_commands(state="gray_core"):
    return state_visuals(*STATES[state])


stage_visuals = state_commands


def make_scene(state="gray_core", table_z=0.8, front_facing=True):
    if state not in STATES:
        raise ValueError(f"unknown state {state}")
    positions, yaws = scene_poses(table_z, front_facing)
    entities = []
    for name, (kind, parameters) in recipes().items():
        path = OUTPUT / name / "asset.usd"
        if not path.is_file():
            raise FileNotFoundError(f"Run build_assets() first: {path}")
        yaw = yaws[name]
        orientation = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        entities.append(
            EntitySpec(
                name,
                "mechanism" if kind == "hinge" else "static",
                "template/" + kind,
                positions[name],
                {**parameters, "usd_path": str(path), "initial_orientation_wxyz": orientation},
            )
        )
    return SceneSpec(
        tuple(entities),
        {
            "display_state": state,
            "table_z": table_z,
            "device_yaws_rad": yaws,
            "front_facing_fixed_main_camera": front_facing,
            "main_camera_position_m": MAIN_CAMERA,
        },
        label="electrorecovery_bench_first_static_preview",
    )


def bench_optical(stage, base, folder, name, color, opacity):
    if base.endswith("/glass_floor"):
        # Preserve the real floor geometry/collider; avoid a mirror-dark bottom
        # from two thin reflective faces in contact with the opaque tabletop.
        return optical(stage, base, folder, "science_process", (0.98, 0.995, 1.0), 0.006)
    mat = UsdShade.Material.Define(stage, base + "/Optical")
    sh = UsdShade.Shader.Define(stage, base + "/Optical/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath(os.path.relpath(OUTPUT / "optics.mdl", folder)), "mdl")
    sh.SetSourceAssetSubIdentifier(name, "mdl")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(base + "/geometry")).Bind(mat)


def build_assets():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing prototype assets: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "optics.mdl").write_text("""mdl 1.7;
import ::df::*;
export material bench_glass(uniform color diffuseColor=color(1), uniform float opacity=0.01)=material(thin_walled:true,surface:material_surface(scattering:df::fresnel_layer(ior:1.45,weight:0.55,layer:df::specular_bsdf(tint:color(0.99)),base:df::specular_bsdf(tint:color(0.995,0.999,1.0),mode:df::scatter_transmit))));
export material bench_water(uniform color diffuseColor=color(1), uniform float opacity=0.01)=material(thin_walled:true,surface:material_surface(scattering:df::fresnel_layer(ior:1.333,weight:0.65,layer:df::specular_bsdf(tint:color(0.99)),base:df::specular_bsdf(tint:color(0.84,0.965,0.985),mode:df::scatter_transmit))));
""")
    for name, (kind, parameters) in recipes().items():
        folder = OUTPUT / name
        folder.mkdir(exist_ok=True)
        if kind == "hinge":
            HingeDefinition(parameters)
        else:
            validate_parts(parameters["parts"])
        spec = EntitySpec(
            name,
            "mechanism" if kind == "hinge" else "static",
            "template/" + kind,
            (0, 0, 0),
            parameters,
        )
        stage = author(folder / "asset.usd", spec, kind)
        if name == "cell":
            stage.RemovePrim("/Model/liquid/geometry")
            water = UsdGeom.Mesh.Define(stage, "/Model/liquid/geometry")
            water.CreatePointsAttr(
                [
                    (-0.1445, -0.0845, 0.0825),
                    (0.1445, -0.0845, 0.0825),
                    (0.1445, 0.0845, 0.0825),
                    (-0.1445, 0.0845, 0.0825),
                ]
            )
            water.CreateFaceVertexCountsAttr([4])
            water.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            water.CreateDoubleSidedAttr(True)
            for p in parameters["parts"]:
                if p["name"].startswith("glass") or p["name"] == "liquid":
                    bench_optical(
                        stage,
                        "/Model/" + p["name"],
                        folder,
                        "bench_water" if p["name"] == "liquid" else "bench_glass",
                        p["color"],
                        0.035 if p["name"].startswith("glass") else 0.055,
                    )
                    # Existing separation assets use the same RTX approximation:
                    # transparent vessels do not cast opaque shadows on contents.
                    stage.GetPrimAtPath("/Model/" + p["name"] + "/geometry").CreateAttribute(
                        "primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool
                    ).Set(True)
            metal(stage, "/Model/anode", SILVER, 0.36)
            metal(stage, "/Model/anode_terminal", SILVER, 0.36)
        elif name == "cathode":
            rounded_rod(stage, "/Model/core", 0.010)
            rounded_rod(stage, "/Model/copper_shell", 0.020)
            metal(stage, "/Model/core", SILVER, 0.34, metallic=0.45)
            # A partly diffuse surface approximates a rough electrodeposit and
            # remains readable under the renderer's limited through-glass lighting.
            metal(stage, "/Model/copper_shell", COPPER, 0.24, metallic=0.58)
            for i in range(PATCH_COUNT):
                base = f"/Model/nickel_{i:02d}"
                nickel_patch(stage, base, i)
                metal(stage, base, SILVER, 0.42, metallic=0.45)
        elif name == "knife_switch":
            for group in ("fixed", "moving"):
                for p in parameters[group + "_parts"]:
                    if p["name"] not in {"base", "handle"}:
                        metal(stage, f"/Model/{group}/" + p["name"], BRASS)
        if name == "leads":
            for cable, points in lead_routes().items():
                smooth_tube(
                    stage, "/Model/" + cable, points, 0.003 if cable == "cathode_return" else 0.0023
                )
                smooth_tube(stage, "/Model/" + cable + "_core", points, 0.0008)
        groups = (
            [("", parameters.get("parts", []))]
            if kind != "hinge"
            else [("fixed/", parameters["fixed_parts"])]
        )
        for group, items in groups:
            for item in items:
                if item.get("shape", "box") != "box":
                    continue
                part_name = item["name"]
                if (
                    part_name.startswith(("glass", "liquid", "digit", "decimal", "nickel"))
                    or name == "leads"
                ):
                    continue
                if kind == "hinge" and part_name != "base":
                    continue
                half = item["half_size"]
                bevel = min(0.0025, min(half) * 0.4)
                beveled_box(stage, "/Model/" + group + part_name, half, bevel=bevel)
        stage.GetRootLayer().Save()
        (folder / "parameters.yaml").write_text(
            yaml.safe_dump(
                {
                    "asset_id": "template/" + kind,
                    "parameters": {**parameters, "usd_path": "asset.usd"},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        (folder / "metadata.json").write_text(
            json.dumps(
                {
                    "physics": {"native_kind": kind, "role": spec.role},
                    "visual": {
                        "attributes": {
                            "design": "bench_v1",
                            "texture": "native_materials",
                            "color": "laboratory",
                        }
                    },
                    "geometry": {"units": "m"},
                    "active": {},
                    "passive": {},
                    "acceptance": "unreviewed; CPU schema checked only; no GPU or contact validation",
                },
                indent=2,
            )
            + "\n"
        )
        manifest = folder / "asset.json"
        manifest.write_text(
            json.dumps(
                {
                    "asset_id": "electrorecovery/" + name,
                    "version": "v1",
                    "category": "lab",
                    "family": "electrorecovery_apparatus",
                    "variant": name,
                    "usd": "asset.usd",
                    "parameters": "parameters.yaml",
                    "metadata": "metadata.json",
                    "files": ["asset.usd", "parameters.yaml", "metadata.json"],
                    "units": "m",
                    "license": "Apache-2.0",
                    "license_file": os.path.relpath(ROOT / "LICENSE", folder),
                    "author_script": str(Path(__file__).relative_to(ROOT)),
                    "source": "Original parametric geometry; repository geometry and science_process material reused.",
                    "acceptance": {
                        "visual": "unreviewed",
                        "physics": "unreviewed",
                        "robot": "unreviewed",
                    },
                },
                indent=2,
            )
            + "\n"
        )
        refresh_dependencies(manifest)
    scene = make_scene()
    data = {
        "schema": "rbench.electrorecovery.preview.v1",
        "entities": [asdict(e) for e in scene.entities],
        "sampled": dict(scene.sampled),
        "label": scene.label,
        "states": {name: [asdict(c) for c in state_commands(name)] for name in STATES},
        "notes": [
            "Apply native VisualCommands from states after scene creation; make_scene does not apply display state itself.",
            "Static cathode carrier: retrieval and deformable return lead are not implemented.",
            "Knife hinge is a real passive rigid hinge; open-state detent and Panda manipulation remain unverified.",
            "Double transparency requires GPU verification; MDL is thin-walled transmission, not volume fluid refraction.",
            "D20 to D40 is display amplification; fixed invisible D42 collision envelope.",
            "0.10 A supply reading matches the process default; display updates are not yet wired to the process model.",
        ],
    }
    path = OUTPUT / "preview.json"
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path


def validate_assets():
    """CPU validation of the real loader and visual-command path, not a GPU claim."""
    scene = make_scene()
    AssetResolver().validate(scene.entities, files=True)
    result = {
        "scope": "CPU only; no render, dynamics or robot validation",
        "assets": {},
        "states": {},
    }
    for entity in scene.entities:
        stage = Usd.Stage.Open(entity.parameters["usd_path"])
        assert stage and stage.GetDefaultPrim()
        collisions = [
            str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
        ]
        result["assets"][entity.entity_id] = {"collision_count": len(collisions), "loaded": True}
    entity = next(e for e in scene.entities if e.entity_id == "cathode")
    # Author overrides in an in-memory layer so validation never changes the product USD.
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/Model", "Xform").GetReferences().AddReference(entity.parameters["usd_path"])
    obj = SceneObject(entity, SimpleNamespace(stage=stage), "/Model")
    for state in STATES:
        for command in state_commands(state):
            obj.apply_visual(command)
        shell = UsdGeom.Xformable(stage.GetPrimAtPath("/Model/copper_shell"))
        scale = next(
            op.Get()
            for op in shell.GetOrderedXformOps()
            if op.GetOpType() == UsdGeom.XformOp.TypeScale
        )
        count = sum(
            UsdGeom.Imageable(stage.GetPrimAtPath(f"/Model/nickel_{i:02d}")).ComputeVisibility()
            != UsdGeom.Tokens.invisible
            for i in range(PATCH_COUNT)
        )
        result["states"][state] = {
            "copper_diameter_m": round(0.040 * scale[0], 6),
            "silver_patches_visible": count,
        }
    result["dimensions_m"] = {
        "tank_outer": [0.300, 0.180, 0.240],
        "water_depth": 0.165,
        "wet_segment_length": 0.130,
        "core_diameter": 0.020,
        "max_display_diameter": 0.040,
        "collision_envelope_diameter": 0.042,
        "knife_base": [0.220, 0.150, 0.025],
        "pivot_to_handle_center": 0.150,
        "handle_diameter_length": [0.032, 0.050],
    }
    (OUTPUT / "cpu-validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print(build_assets())
    print(json.dumps(validate_assets(), indent=2))
