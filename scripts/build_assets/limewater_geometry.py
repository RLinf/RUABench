"""Blender-authored baseline gas hardware; physics is added by limewater_assets."""

import json
import math
import os
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
VERSION = os.environ.get("LIMEWATER_DESIGN_VERSION", "v1")
OUT = ROOT / "assets/models/laboratory/limewater_hardware/designs/baseline" / VERSION
OUT.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.unit_settings.system = "METRIC"
GROUPS = {}
COLLIDERS = {}
GROUP = ""
FRONT = Vector((0.68, -0.733, 0)).normalized()


def material(name, color, metal=0, rough=0.35, alpha=1):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*color, alpha)
    p.inputs["Metallic"].default_value = metal
    p.inputs["Roughness"].default_value = rough
    p.inputs["Alpha"].default_value = alpha
    return m


STEEL = material("Satin_stainless", (0.56, 0.59, 0.61), 0.94, 0.25)
POLISHED = material("Polished_stainless", (0.7, 0.73, 0.75), 0.98, 0.24)
BRASS = material("Brass", (0.56, 0.37, 0.13), 0.88, 0.30)
RED = material("Red_vinyl_handle", (0.65, 0.035, 0.022), 0, 0.36)
BLACK = material("Black_rubber", (0.018, 0.023, 0.026), 0, 0.68)
CHARCOAL = material("Charcoal_enamel", (0.10, 0.125, 0.14), 0.28, 0.34)
WHITE = material("White_label", (0.84, 0.86, 0.85), 0, 0.42)
CARD = material("Contrast_card", (0.10, 0.12, 0.13), 0, 0.85)
GLASS = material("Clear_glass_placeholder", (0.95, 0.98, 1), 0, 0.12, 0.12)


def add(obj, mat, collision=None):
    obj.name = GROUP + "_" + obj.name
    obj.data.materials.append(mat)
    GROUPS.setdefault(GROUP, []).append(obj)
    if collision:
        COLLIDERS.setdefault(GROUP, []).append(collision)
    return obj


def box(name, size, position, mat, bevel=0.001, collide=False):
    bpy.ops.mesh.primitive_cube_add(size=1, location=position)
    o = bpy.context.object
    o.name = name
    o.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        b = o.modifiers.new("Manufactured_edges", "BEVEL")
        b.width, b.segments = bevel, 3
        bpy.ops.object.modifier_apply(modifier=b.name)
        n = o.modifiers.new("Surface_normals", "WEIGHTED_NORMAL")
        bpy.ops.object.modifier_apply(modifier=n.name)
    col = (
        dict(name=name, shape="box", position=list(position), half_size=[x / 2 for x in size])
        if collide
        else None
    )
    return add(o, mat, col)


def cylinder(name, radius, length, position, mat, axis=(0, 0, 1), collide=False, sides=64):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=sides, radius=radius, depth=length, location=position
    )
    o = bpy.context.object
    o.name = name
    q = Vector(axis).normalized().to_track_quat("Z", "Y")
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = q
    for p in o.data.polygons:
        p.use_smooth = len(p.vertices) == 4
    b = o.modifiers.new("Edge_radius", "BEVEL")
    b.width, b.segments = min(0.0008, radius * 0.06, length * 0.08), 3
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.modifier_apply(modifier=b.name)
    col = (
        dict(
            name=name,
            shape="cylinder",
            position=list(position),
            half_size=[radius, radius, length / 2],
            orientation_wxyz=list(q),
        )
        if collide
        else None
    )
    return add(o, mat, col)


def sphere(name, radius, position, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24, ring_count=12, radius=radius, location=position
    )
    o = bpy.context.object
    o.name = name
    for p in o.data.polygons:
        p.use_smooth = True
    return add(o, mat)


def lathe(name, profile, position, mat, sides=96):
    vertices = [
        (r * math.cos(2 * math.pi * i / sides), r * math.sin(2 * math.pi * i / sides), z)
        for r, z in profile
        for i in range(sides)
    ]
    faces = [
        (
            j * sides + i,
            j * sides + (i + 1) % sides,
            (j + 1) * sides + (i + 1) % sides,
            (j + 1) * sides + i,
        )
        for j in range(len(profile) - 1)
        for i in range(sides)
    ]
    m = bpy.data.meshes.new(name)
    m.from_pydata(vertices, [], faces)
    m.update()
    o = bpy.data.objects.new(name, m)
    bpy.context.collection.objects.link(o)
    o.location = position
    for p in m.polygons:
        p.use_smooth = True
    return add(o, mat)


def label(name, text, position, height, mat, normal=FRONT):
    c = bpy.data.curves.new(name, "FONT")
    c.body = text
    c.size = height
    c.align_x = "CENTER"
    c.align_y = "CENTER"
    c.extrude = 0.000015
    c.resolution_u = 6
    o = bpy.data.objects.new(name, c)
    bpy.context.collection.objects.link(o)
    o.location = position
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector(normal).to_track_quat("Z", "Y")
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    bpy.ops.object.convert(target="MESH")
    o.select_set(False)
    return add(o, mat)


def hose(name, points, radius=0.003, mat=GLASS):
    c = bpy.data.curves.new(name, "CURVE")
    c.dimensions = "3D"
    c.resolution_u = 16
    c.bevel_depth = radius
    c.bevel_resolution = 4
    spline = c.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    for p, co in zip(spline.bezier_points, points):
        p.co = co
        p.handle_left_type = "AUTO"
        p.handle_right_type = "AUTO"
    o = bpy.data.objects.new(name, c)
    bpy.context.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    bpy.ops.object.convert(target="MESH")
    o.select_set(False)
    for p in o.data.polygons:
        p.use_smooth = True
    return add(o, mat)


def feet(cx, cy, hx, hy):
    for i, (x, y) in enumerate(
        ((cx - hx, cy - hy), (cx + hx, cy - hy), (cx - hx, cy + hy), (cx + hx, cy + hy))
    ):
        cylinder("rubber_foot_" + str(i), 0.007, 0.005, (x, y, 0.0025), BLACK, collide=True)


GROUP = "cylinder"
cx, cy = -0.34, -0.25
feet(cx, cy, 0.045, 0.045)
box("securing_base", (0.12, 0.12, 0.008), (cx, cy, 0.009), STEEL, collide=True)
lathe(
    "gas_bottle",
    [
        (0, 0),
        (0.030, 0),
        (0.040, 0.005),
        (0.043, 0.014),
        (0.043, 0.24),
        (0.042, 0.253),
        (0.038, 0.270),
        (0.031, 0.284),
        (0.020, 0.298),
        (0.013, 0.301),
        (0.013, 0.312),
        (0, 0.312),
    ],
    (cx, cy, 0.013),
    CHARCOAL,
)
COLLIDERS[GROUP].append(
    dict(
        name="bottle_body",
        shape="cylinder",
        position=[cx, cy, 0.167],
        half_size=[0.043, 0.043, 0.154],
    )
)
lathe(
    "retaining_band",
    [(0.0436, -0.013), (0.045, -0.013), (0.045, 0.013), (0.0436, 0.013), (0.0436, -0.013)],
    (cx, cy, 0.12),
    POLISHED,
)
box("rear_bracket", (0.018, 0.016, 0.13), (cx, cy + 0.048, 0.072), STEEL, collide=True)
label("gas_name", "CO2", Vector((cx, cy, 0.19)) + FRONT * 0.0438, 0.023, WHITE)
cylinder("neck", 0.012, 0.022, (cx, cy, 0.334), BRASS, collide=True)
cylinder(
    "regulator_body", 0.018, 0.050, (cx + 0.022, cy, 0.347), BRASS, axis=(1, 0, 0), collide=True
)
cylinder("adjustment_knob", 0.015, 0.028, (cx + 0.048, cy - 0.022, 0.347), BLACK, axis=(0, -1, 0))
g = Vector((cx + 0.012, cy, 0.388))
cylinder("gauge_stalk", 0.006, 0.028, (cx + 0.012, cy, 0.367), BRASS)
cylinder("gauge_rim", 0.028, 0.014, g, STEEL, axis=FRONT)
cylinder("gauge_face", 0.0245, 0.0008, g + FRONT * 0.0076, WHITE, axis=FRONT)
right = Vector((-FRONT.y, FRONT.x, 0))
up = Vector((0, 0, 1))
for i in range(17):
    a = math.radians(-220 + i * 260 / 16)
    p = g + FRONT * 0.0082 + right * (0.020 * math.cos(a)) + up * (0.020 * math.sin(a))
    mark = box("gauge_tick_" + str(i), (0.00045, 0.0005, 0.0026), p, BLACK, bevel=0)
    mark.rotation_mode = "QUATERNION"
    mark.rotation_quaternion = FRONT.to_track_quat("Y", "Z")
needle = box(
    "gauge_needle", (0.001, 0.0005, 0.016), g + FRONT * 0.0088 + up * 0.004, BLACK, bevel=0.0001
)
needle.rotation_euler[1] = -0.7
label("gauge_unit", "bar", g + FRONT * 0.009 + up * (-0.010), 0.005, BLACK)
cylinder("outlet_barb", 0.0045, 0.016, (cx + 0.045, cy, 0.324), STEEL)

GROUP = "flowmeter"
cx, cy = -0.22, -0.20
feet(cx, cy, 0.025, 0.025)
box("base", (0.075, 0.075, 0.008), (cx, cy, 0.009), STEEL, collide=True)
cylinder("support_rod", 0.005, 0.25, (cx, cy + 0.018, 0.138), STEEL, collide=True)
box("scale_back", (0.025, 0.004, 0.205), (cx, cy + 0.008, 0.173), WHITE, bevel=0.001)
cylinder("meter_tube", 0.008, 0.205, (cx, cy, 0.173), GLASS)
for h in [0.062, 0.281]:
    cylinder("gland_" + str(h), 0.011, 0.020, (cx, cy, h), STEEL)
cylinder("float", 0.0032, 0.006, (cx, cy, 0.080), BLACK)
cylinder("bottom_inlet", 0.0045, 0.022, (cx - 0.013, cy, 0.062), STEEL, axis=(1, 0, 0))
cylinder("top_outlet", 0.0045, 0.022, (cx + 0.013, cy, 0.281), STEEL, axis=(1, 0, 0))
cylinder("preset_knob", 0.010, 0.020, (cx, cy - 0.014, 0.062), BLACK, axis=(0, -1, 0))
for i in range(11):
    z = 0.080 + i * 0.017
    box(
        "tick_" + str(i),
        (0.008 if i % 2 == 0 else 0.004, 0.0003, 0.0006),
        (cx - 0.001, cy - 0.0085, z),
        BLACK,
        bevel=0,
    )
    if i % 2 == 0:
        label(
            "flow_" + str(i),
            str(i * 10),
            Vector((cx + 0.011, cy - 0.002, z)) + FRONT * 0.008,
            0.005,
            BLACK,
        )
label("flow_unit", "mL/min", Vector((cx, cy, 0.302)) + FRONT * 0.010, 0.008, BLACK)

GROUP = "stand"
cx, cy = 0.23, 0.23
feet(cx, cy, 0.045, 0.045)
box("base", (0.12, 0.12, 0.009), (cx, cy, 0.0095), STEEL, collide=True)
cylinder("rod", 0.005, 0.28, (cx, cy, 0.154), POLISHED, collide=True)
box("clamp_block", (0.021, 0.022, 0.022), (cx, cy, 0.195), BLACK, bevel=0.003, collide=True)
cylinder(
    "clamp_arm",
    0.004,
    math.hypot(0.09, 0.11),
    (0.185, 0.175, 0.195),
    STEEL,
    axis=(0.09, 0.11, 0),
    collide=True,
)
box("tube_clamp", (0.016, 0.018, 0.018), (0.14, 0.12, 0.195), BLACK, bevel=0.002, collide=True)
card_center = Vector((0.075, 0.188, 0.060))
card = box("contrast_card", (0.075, 0.003, 0.110), card_center, CARD, bevel=0.001)
card.rotation_euler[2] = math.pi / 4
for i, z in enumerate([0.025, 0.055, 0.085]):
    line = box(
        "contrast_stripe_" + str(i),
        (0.055, 0.0004, 0.009),
        card_center + FRONT * 0.002 + Vector((0, 0, z - 0.055)),
        WHITE,
        bevel=0.0002,
    )
    line.rotation_euler[2] = math.pi / 4

GROUP = "tubing"
# Endpoint layout moves the rotameter forward to clear the closed-lever approach.
meter_shift_y = -0.08 if VERSION == "v3" else 0.0
hose(
    "regulator_to_meter",
    [
        (-0.295, -0.25, 0.316),
        (-0.30, -0.25, 0.19),
        (-0.29, -0.24 + meter_shift_y / 2, 0.075),
        (-0.244, -0.20 + meter_shift_y, 0.062),
    ],
)
hose(
    "meter_to_valve",
    [
        (-0.196, -0.20 + meter_shift_y, 0.281),
        (-0.166, -0.20 + meter_shift_y, 0.265),
        (-0.165, -0.16 + meter_shift_y / 2, 0.135),
        (-0.146, -0.10, 0.050),
    ],
)
hose("valve_to_check", [(-0.054, -0.10, 0.050), (-0.034, -0.10, 0.050)])
cylinder("check_valve", 0.007, 0.028, (-0.020, -0.10, 0.050), STEEL, axis=(1, 0, 0))
label("flow_arrow", ">", Vector((-0.020, -0.10, 0.050)) + FRONT * 0.0075, 0.011, BLACK)
hose(
    "check_to_dip",
    [
        (-0.006, -0.10, 0.050),
        (0.055, -0.075, 0.060),
        (0.075, -0.02, 0.155),
        (0.105, 0.08, 0.205),
        (0.140, 0.12, 0.195),
    ],
)
hose("glass_dip", [(0.140, 0.12, 0.195), (0.140, 0.12, 0.155), (0.140, 0.12, 0.012)], 0.003, GLASS)

GROUP = "valve_fixed"
cx, cy = -0.10, -0.10
feet(cx, cy, 0.042, 0.032)
box("base", (0.11, 0.09, 0.009), (cx, cy, 0.0095), STEEL, collide=True)
box("mount", (0.024, 0.028, 0.030), (cx, cy, 0.030), STEEL, collide=True)
cylinder("gas_body", 0.016, 0.047, (cx, cy, 0.050), BRASS, axis=(1, 0, 0), collide=True, sides=8)
for x in [-0.033, 0.033]:
    cylinder(
        "compression_nut_" + str(x),
        0.011,
        0.016,
        (cx + x, cy, 0.050),
        STEEL,
        axis=(1, 0, 0),
        collide=True,
        sides=6,
    )
    cylinder(
        "barb_" + str(x),
        0.0045,
        0.012,
        (cx + x + (0.007 if x > 0 else -0.007), cy, 0.050),
        STEEL,
        axis=(1, 0, 0),
    )
cylinder("stem_sleeve", 0.009, 0.027, (cx, cy, 0.077), STEEL, collide=True)

GROUP = "valve_moving"
cx, cy = -0.10, -0.10
cylinder("stem", 0.005, 0.035, (cx, cy, 0.0875), STEEL)
box(
    "steel_lever", (0.092, 0.012, 0.003), (cx + 0.039, cy, 0.103), STEEL, bevel=0.0012, collide=True
)
box("red_grip", (0.066, 0.016, 0.007), (cx + 0.055, cy, 0.106), RED, bevel=0.0025, collide=True)
cylinder("stem_nut", 0.0075, 0.005, (cx, cy, 0.106), STEEL, sides=6, collide=True)

GROUP = "markings"
cx, cy = 0.14, 0.12
inner = 0.043
floor = 0.0035
for volume in [100, 200, 300, 400, 500]:
    z = floor + volume * 1e-6 / (math.pi * inner**2)
    p = Vector((cx, cy, z)) + FRONT * 0.04525
    label(
        "volume_" + str(volume),
        str(volume),
        p + Vector((-FRONT.y * 0.010, FRONT.x * 0.010, 0)),
        0.0062,
        WHITE,
    )
    tangent = Vector((-FRONT.y, FRONT.x, 0))
    mark = box(
        "volume_tick_" + str(volume), (0.010, 0.00025, 0.00065), p - tangent * 0.012, WHITE, bevel=0
    )
    mark.rotation_euler[2] = math.atan2(tangent.y, tangent.x)
label("volume_unit", "mL", Vector((cx, cy, 0.103)) + FRONT * 0.04525, 0.006, WHITE)

# The optional process-preview revision preserves baseline v1 outputs.
if VERSION in {"v2", "v3"}:
    GROUP = "cylinder"
    for obj in list(GROUPS[GROUP]):
        if obj.name.startswith("cylinder_gauge_"):
            GROUPS[GROUP].remove(obj)
            bpy.data.objects.remove(obj, do_unlink=True)
    cx, cy = -0.34, -0.25
    g = Vector((cx + 0.012, cy, 0.394))
    right = Vector((-FRONT.y, FRONT.x, 0))
    up = Vector((0, 0, 1))
    cylinder("gauge_stalk", 0.006, 0.034, (cx + 0.012, cy, 0.370), BRASS)
    cylinder("gauge_rim", 0.050, 0.016, g, STEEL, axis=FRONT, collide=True)
    cylinder("gauge_face", 0.046, 0.0008, g + FRONT * 0.0086, WHITE, axis=FRONT)
    for j in range(25):
        a = math.radians(-135 - j * 270 / 24)
        radial = right * math.cos(a) + up * math.sin(a)
        tick = box(
            "gauge_tick_" + str(j),
            (0.0010, 0.0007, 0.0045),
            g + FRONT * 0.0092 + radial * 0.039,
            BLACK,
            bevel=0,
        )
        tick.rotation_mode = "QUATERNION"
        tick.rotation_quaternion = radial.to_track_quat("Z", "Y")
        if j % 8 == 0:
            value = j / 40
            label(
                "gauge_number_" + str(j),
                "0" if j == 0 else f"{value:.1f}",
                g + FRONT * 0.0095 + radial * 0.029,
                0.0085,
                BLACK,
            )
    a = math.radians(-135 - 0.2 / 0.6 * 270)
    radial = right * math.cos(a) + up * math.sin(a)
    tick = box(
        "gauge_needle",
        (0.0015, 0.0008, 0.025),
        g + FRONT * 0.010 + radial * 0.010,
        BLACK,
        bevel=0.0002,
    )
    tick.rotation_mode = "QUATERNION"
    tick.rotation_quaternion = radial.to_track_quat("Z", "Y")
    cylinder("gauge_hub", 0.003, 0.0015, g + FRONT * 0.010, BLACK, axis=FRONT)
    label("gauge_unit", "bar", g + FRONT * 0.010 + up * (-0.019), 0.008, BLACK)
    GROUP = "flowmeter"
    cx, cy = -0.22, -0.20
    for obj in list(GROUPS[GROUP]):
        if any(
            obj.name.startswith("flowmeter_" + prefix)
            for prefix in ["scale_back", "tick_", "flow_", "gland_", "support_rod"]
        ):
            GROUPS[GROUP].remove(obj)
            bpy.data.objects.remove(obj, do_unlink=True)
    # A rectangular framed rotameter, not a syringe barrel/plunger.
    tangent = Vector((-FRONT.y, FRONT.x, 0))
    COLLIDERS[GROUP] = [c for c in COLLIDERS[GROUP] if c["name"] != "support_rod"]
    back = Vector((cx, cy, 0.194)) - FRONT * 0.014
    panel = box("scale_back", (0.066, 0.007, 0.275), back, WHITE, bevel=0.002, collide=True)
    panel.rotation_euler[2] = math.atan2(tangent.y, tangent.x)
    # Match the orientation on the authored collider as well.
    COLLIDERS[GROUP][-1]["orientation_wxyz"] = list(panel.rotation_euler.to_quaternion())
    for z in [0.062, 0.281]:
        cap = box(
            "end_block_" + str(z),
            (0.066, 0.031, 0.018),
            (cx, cy, z),
            CHARCOAL,
            bevel=0.002,
            collide=True,
        )
        cap.rotation_euler[2] = math.atan2(tangent.y, tangent.x)
        COLLIDERS[GROUP][-1]["orientation_wxyz"] = list(cap.rotation_euler.to_quaternion())
    for name, size, center in [
        ("pedestal", (0.032, 0.025, 0.040), (cx, cy, 0.033)),
        ("header", (0.066, 0.030, 0.043), (cx, cy, 0.310)),
    ]:
        block = box(
            name, size, center, WHITE if name == "header" else CHARCOAL, bevel=0.002, collide=True
        )
        block.rotation_euler[2] = math.atan2(tangent.y, tangent.x)
        COLLIDERS[GROUP][-1]["orientation_wxyz"] = list(block.rotation_euler.to_quaternion())
    for j in range(11):
        z = 0.080 + j * 0.017
        pos = Vector((cx, cy, z)) + FRONT * 0.010 + tangent * 0.010
        tick = box(
            "scale_tick_" + str(j),
            (0.008 if j % 2 == 0 else 0.004, 0.0005, 0.0008),
            pos,
            BLACK,
            bevel=0,
        )
        tick.rotation_euler[2] = math.atan2(tangent.y, tangent.x)
        if j % 2 == 0:
            label("scale_value_" + str(j), str(j * 10), pos + tangent * 0.014, 0.0078, BLACK)
    label("flow_name", "FLOW", Vector((cx, cy, 0.316)) + FRONT * 0.0152, 0.011, BLACK)
    label("flow_unit", "mL/min", Vector((cx, cy, 0.300)) + FRONT * 0.0152, 0.0075, BLACK)

origins = {
    "cylinder": (-0.34, -0.25, 0),
    "flowmeter": (-0.22, -0.20, 0),
    "stand": (0.23, 0.23, 0),
    "tubing": (0, 0, 0),
    "valve_fixed": (-0.10, -0.10, 0.10),
    "valve_moving": (-0.10, -0.10, 0.10),
    "markings": (0.14, 0.12, 0),
}
manifest = {}
for name, objects in GROUPS.items():
    bpy.ops.object.select_all(action="DESELECT")
    origin = Vector(origins[name])
    for obj in objects:
        obj.location -= origin
        obj.select_set(True)
    path = OUT / (name + ".usdc")
    bpy.ops.wm.usd_export(
        filepath=str(path),
        selected_objects_only=True,
        root_prim_path="/Model",
        export_materials=True,
        generate_preview_surface=True,
        export_textures=True,
        relative_paths=True,
    )
    cols = []
    for c in COLLIDERS.get(name, []):
        c = {
            **c,
            "position": list(Vector(c["position"]) - origin),
            "collision": True,
            "visible": False,
            "contact_offset_m": 0.0004,
            "physics_material": {"static_friction": 1.1, "dynamic_friction": 0.9},
        }
        cols.append(c)
    manifest[name] = {
        "visual": str(path.relative_to(ROOT)),
        "origin_m": list(origin),
        "collision_parts": cols,
        "objects": len(objects),
    }
    for obj in objects:
        obj.location += origin
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "baseline.blend"))
print("BLENDER_GEOMETRY_COMPLETE", len(GROUPS), "groups", flush=True)
