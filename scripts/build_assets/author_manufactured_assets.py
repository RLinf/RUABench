"""Build reusable C-TR-03 asset designs and independent texture/color USD variants.

Run with Blender Python (bpy, pxr, Pillow, numpy, yaml). Physics qualification is
separate. Geometry is shared across 25 surface variants, never duplicated per color.
"""

import argparse
import copy
import itertools
import json
import math
import os
import re
import sys
from pathlib import Path

import bpy
import numpy as np
import yaml
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from scripts.build_assets.blender_parts import box, cylinder, empty, material

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.build_assets.package import refresh_dependencies, write_json  # noqa: E402

ASSETS = ROOT / "assets"
CATALOG = ASSETS / "catalog/warehouse/manufactured_designs.yaml"
FAMILIES = {
    "parcel": (
        "objects",
        ["sealed_carton", "tuck_carton", "strapped_carton", "padded_mailer", "wrapped_parcel"],
        ["kraft_fiber", "corrugated_paper", "coated_paper", "woven_wrap", "polymer_wrap"],
    ),
    "receptacle": (
        "containers",
        ["wire_basket", "perforated_bin", "rounded_tub", "ribbed_tote", "oval_basin"],
        ["brushed_metal", "powder_coat", "molded_polymer", "pebbled_polymer", "satin_enamel"],
    ),
    "support_mat": (
        "furniture",
        ["ribbed_pad", "grid_pad", "diamond_pad", "quilted_pad", "bordered_pad"],
        ["fine_rubber", "grain_rubber", "woven_fabric", "cork_composite", "closed_cell_foam"],
    ),
    "drawer": (
        "containers",
        ["slab_bar", "shaker_bow", "raised_knob", "beadboard_tbar", "fluted_bar"],
        ["wood_grain", "laminate", "brushed_metal", "powder_coat", "satin_enamel"],
    ),
    "conveyor": (
        "conveyors",
        ["low_rail", "twin_rail", "mesh_guard", "panel_guard", "segmented_guard"],
        ["brushed_metal", "powder_coat", "hammered_metal", "satin_enamel", "textured_coat"],
    ),
}
FAMILY_SCALES = {"parcel": 1.6, "receptacle": 1.6}

COLORS = {
    "kraft": [0.52, 0.30, 0.12],
    "ivory": [0.8, 0.77, 0.65],
    "red": [0.58, 0.035, 0.022],
    "blue": [0.04, 0.20, 0.38],
    "olive": [0.20, 0.29, 0.12],
}
DRAWERS = [
    "slab_round_bar_oak",
    "shaker_bow_bar_cream",
    "raised_knob_walnut",
    "beadboard_t_bar_sage",
    "fluted_square_bar_charcoal",
]
DEFAULTS = {
    "industrial": {
        "parcel": ["sealed_carton", "kraft_fiber", "kraft"],
        "receptacle": ["wire_basket", "brushed_metal", "ivory"],
        "support_mat": ["ribbed_pad", "fine_rubber", "blue"],
        "drawer": ["slab_bar", "powder_coat", "blue"],
        "conveyor": ["low_rail", "brushed_metal", "ivory"],
    },
    "scandinavian": {
        "parcel": ["tuck_carton", "coated_paper", "ivory"],
        "receptacle": ["rounded_tub", "molded_polymer", "blue"],
        "support_mat": ["bordered_pad", "cork_composite", "kraft"],
        "drawer": ["shaker_bow", "wood_grain", "ivory"],
        "conveyor": ["twin_rail", "satin_enamel", "ivory"],
    },
    "traditional": {
        "parcel": ["strapped_carton", "corrugated_paper", "kraft"],
        "receptacle": ["perforated_bin", "satin_enamel", "olive"],
        "support_mat": ["quilted_pad", "woven_fabric", "red"],
        "drawer": ["raised_knob", "wood_grain", "kraft"],
        "conveyor": ["mesh_guard", "powder_coat", "olive"],
    },
    "farmhouse": {
        "parcel": ["wrapped_parcel", "woven_wrap", "olive"],
        "receptacle": ["oval_basin", "pebbled_polymer", "ivory"],
        "support_mat": ["grid_pad", "closed_cell_foam", "olive"],
        "drawer": ["beadboard_tbar", "satin_enamel", "ivory"],
        "conveyor": ["panel_guard", "satin_enamel", "blue"],
    },
    "workshop": {
        "parcel": ["padded_mailer", "polymer_wrap", "red"],
        "receptacle": ["ribbed_tote", "powder_coat", "red"],
        "support_mat": ["diamond_pad", "grain_rubber", "blue"],
        "drawer": ["fluted_bar", "brushed_metal", "olive"],
        "conveyor": ["segmented_guard", "textured_coat", "red"],
    },
}


def family_root(family):
    return ASSETS / "models" / FAMILIES[family][0] / family


def relative(path, owner):
    return os.path.relpath(path, owner).replace("\\", "/")


def new_stage(path):
    if path.exists():
        layer = Sdf.Layer.FindOrOpen(str(path))
        layer.Clear()
        layer.Save()
    else:
        Sdf.Layer.CreateNew(str(path), args={"format": "usdc"})
    s = Usd.Stage.Open(str(path))
    UsdGeom.SetStageMetersPerUnit(s, 1)
    UsdGeom.SetStageUpAxis(s, "Z")
    s.SetDefaultPrim(UsdGeom.Xform.Define(s, "/Model").GetPrim())
    return s


def texture_maps(family, texture, index):
    folder = family_root(family) / "surfaces"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(71 + index)
    y, x = np.mgrid[:256, :256] / 256
    noise = rng.normal(0, 0.045, (256, 256))
    if "woven" in texture:
        h = 0.5 + 0.18 * np.sin(x * 160 * math.pi) * np.sin(y * 160 * math.pi) + noise
    elif "wood" in texture:
        h = 0.52 + 0.12 * np.sin((x + 0.035 * np.sin(y * 14)) * 95) + noise * 0.5
    elif "brushed" in texture:
        h = 0.55 + np.repeat(rng.normal(0, 0.045, (256, 1)), 256, 1) + noise * 0.35
    elif "corrugated" in texture:
        h = 0.55 + 0.045 * np.sin(x * 96 * math.pi) + noise
    elif "cork" in texture or "hammered" in texture or "grain" in texture:
        h = 0.5 + 0.10 * np.sin(x * 93 + np.sin(y * 150)) * np.cos(y * 87) + noise
    else:
        h = 0.55 + noise * (0.6 + index * 0.25)
    h = np.clip(h, 0, 1)
    shade = np.clip(0.72 + 0.28 * h, 0, 1)
    Image.fromarray(np.uint8(np.repeat(shade[:, :, None], 3, 2) * 255)).save(
        folder / f"{texture}_color.png"
    )
    dy, dx = np.gradient(h)
    n = np.stack([-dx * 1.5, -dy * 1.5, np.ones_like(h)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Image.fromarray(np.uint8((n * 0.5 + 0.5) * 255)).save(folder / f"{texture}_normal.png")
    rough = 0.32 if "metal" in texture else (0.42 if "enamel" in texture else 0.64)
    Image.fromarray(np.uint8(np.clip(rough + (h - 0.5) * 0.12, 0, 1) * 255)).save(
        folder / f"{texture}_roughness.png"
    )
    return folder


def bind_surface(stage, family, texture, color, folder):
    mat = UsdShade.Material.Define(stage, "/Model/Surface")
    shader = UsdShade.Shader.Define(stage, "/Model/Surface/PBR")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(
        0.82 if "metal" in texture else 0.0
    )
    uv = UsdShade.Shader.Define(stage, "/Model/Surface/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    for suffix, input_name, value_type, output in [
        ("color", "diffuseColor", Sdf.ValueTypeNames.Color3f, "rgb"),
        ("normal", "normal", Sdf.ValueTypeNames.Normal3f, "rgb"),
        ("roughness", "roughness", Sdf.ValueTypeNames.Float, "r"),
    ]:
        tex = UsdShade.Shader.Define(stage, "/Model/Surface/" + suffix)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(
                relative(family_root(family) / "surfaces" / f"{texture}_{suffix}.png", folder)
            )
        )
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            uv.ConnectableAPI(), "result"
        )
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        if suffix == "color":
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*COLORS[color], 1))
        if suffix == "normal":
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        tex.CreateOutput(
            output, Sdf.ValueTypeNames.Float3 if output == "rgb" else Sdf.ValueTypeNames.Float
        )
        shader.CreateInput(input_name, value_type).ConnectToSource(tex.ConnectableAPI(), output)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for prim in stage.Traverse():
        if (
            not prim.IsA(UsdGeom.Gprim)
            or UsdGeom.Imageable(prim).ComputeVisibility() == "invisible"
        ):
            continue
        name = prim.GetName().lower()
        old, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        oldname = old.GetPath().name.lower() if old else ""
        apply = oldname.startswith("surface")
        if family == "drawer":
            apply = oldname == "finish"
        if family == "conveyor":
            apply = (
                any(t in name for t in ["rail", "channel", "guard", "bed_visual"])
                and "collision" not in name
            )
        if apply:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def author_geometry(family, design):
    folder = family_root(family) / "designs" / design / "v1"
    folder.mkdir(parents=True, exist_ok=True)
    if family in ["drawer", "conveyor"]:
        return referenced_geometry(family, design, folder)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    parent = empty("Body")
    surf = material("Surface", (0.5, 0.5, 0.5))
    dark = material("EdgeRubber", (0.02, 0.025, 0.03), roughness=0.8)
    tape = material("PackingTape", (0.38, 0.23, 0.1), roughness=0.26)
    labelmat = material("ShippingLabel", (0.92, 0.9, 0.83), roughness=0.8)
    collisions = []

    def part(name, size, pos, mat=surf, bevel=0.001, collide=True):
        ob = box(name, size, pos, mat, parent, bevel)
        if collide:
            collisions.append(ob.name)
        return ob

    def rod(name, radius, length, pos, axis="Z", mat=surf):
        ob = cylinder(name, radius, length, pos, mat, parent, axis)
        collisions.append(ob.name)
        return ob

    if family == "parcel":
        sx, sy, sz = (0.054, 0.04, 0.034)
        if design == "padded_mailer":
            sx, sy, sz = 0.059, 0.045, 0.022
        if design == "wrapped_parcel":
            sx, sy, sz = 0.05, 0.043, 0.032
        part(
            "PackageBody",
            (sx, sy, sz),
            (0, 0, 0),
            bevel=0.004 if design == "padded_mailer" else 0.0012,
        )
        if design in ["sealed_carton", "strapped_carton", "wrapped_parcel"]:
            part(
                "TopSealingTape",
                (0.009, sy + 0.0004, 0.0003),
                (0, 0, sz / 2 + 0.00015),
                tape,
                0.0001,
                False,
            )
            for sign in [-1, 1]:
                part(
                    f"TapeFold{sign}",
                    (0.009, 0.0003, sz * 0.8),
                    (0, sign * (sy / 2 + 0.00015), 0.002),
                    tape,
                    0.0001,
                    False,
                )
        if design == "tuck_carton":
            part("LidFlap", (sx + 0.0006, sy + 0.0006, 0.001), (0, 0, sz / 2), bevel=0.0004)
            part(
                "TuckTab",
                (0.016, 0.001, 0.009),
                (0, -sy / 2 - 0.0004, sz / 2 - 0.004),
                bevel=0.0006,
            )
        if design in ["strapped_carton", "wrapped_parcel"]:
            for x in [-0.017, 0.017]:
                part(
                    f"StrapTop{x}",
                    (0.002, sy + 0.0008, 0.0006),
                    (x, 0, sz / 2 + 0.0003),
                    dark,
                    0.0001,
                    False,
                )
                for sign in [-1, 1]:
                    part(
                        f"StrapSide{x}{sign}",
                        (0.002, 0.0005, sz),
                        (x, sign * (sy / 2 + 0.0003), 0),
                        dark,
                        0.0001,
                        False,
                    )
        if design == "padded_mailer":
            for sign in [-1, 1]:
                part(
                    f"CrimpSeam{sign}",
                    (sx - 0.002, 0.003, 0.001),
                    (0, sign * (sy / 2 - 0.002), 0),
                    bevel=0.0004,
                )
        # Original shipping label with bar code, address rules and handling symbol.
        label_file = family_root(family) / "surfaces/shipping_label.png"
        label_file.parent.mkdir(parents=True, exist_ok=True)
        im = Image.new("RGB", (512, 320), (238, 234, 215))
        draw = ImageDraw.Draw(im)
        draw.text((20, 15), "RBENCH / LOGISTICS", fill=(25, 25, 25), stroke_width=1)
        draw.text((20, 48), "PARCEL 03    TRACKED", fill=(25, 25, 25))
        for y in [90, 112, 134]:
            draw.line((20, y, 310, y), fill=(65, 65, 65), width=3)
        for i in range(95):
            if (i * 17 % 11) < 6:
                draw.rectangle((20 + i * 4, 175, 22 + i * 4, 270), fill=(20, 20, 20))
        draw.text((340, 90), "UP ^", fill=(20, 20, 20))
        im.save(label_file)
        labelmat = material("ShippingLabelPrinted", (1, 1, 1), texture=label_file)
        part(
            "ShippingLabel",
            (0.021, 0.019, 0.00025),
            (0.013, 0, sz / 2 + 0.00065),
            labelmat,
            0.0002,
            False,
        )
        params = yaml.safe_load(
            (
                ASSETS / "models/containers/task_props/variants/red_industrial/v1/parameters.yaml"
            ).read_text()
        )["parameters"]
        params.update(half_size=[sx / 2, sy / 2, sz / 2], grasp_offset_m=0.028, place_offset_m=0.06)
        info = dict(
            kind="cuboid",
            asset_id="template/cube",
            parameters=params,
            functions=["transport", "grasp", "place"],
            half_size=[sx / 2, sy / 2, sz / 2],
        )
    elif family == "support_mat":
        part("Backing", (0.15, 0.13, 0.006), (0, 0, -0.002), dark, 0.003)
        part("Cushion", (0.146, 0.126, 0.005), (0, 0, 0.001), bevel=0.002)
        if design in ["ribbed_pad", "grid_pad", "diamond_pad"]:
            for i in range(-6, 7):
                ob = part(f"Rib{i}", (0.003, 0.11, 0.0015), (i * 0.01, 0, 0.004), bevel=0.0006)
                if design == "diamond_pad":
                    ob.rotation_euler.z = 0.32 if i % 2 else -0.32
            if design == "grid_pad":
                for i in range(-5, 6):
                    part(f"CrossRib{i}", (0.136, 0.002, 0.001), (0, i * 0.01, 0.004), bevel=0.0004)
        elif design == "quilted_pad":
            for i, j in itertools.product(range(-3, 4), range(-3, 4)):
                part(
                    f"Quilt{i}_{j}",
                    (0.018, 0.015, 0.002),
                    (i * 0.02, j * 0.017, 0.004),
                    bevel=0.001,
                )
        else:
            for sign in [-1, 1]:
                part(
                    f"LongBorder{sign}",
                    (0.006, 0.12, 0.002),
                    (sign * 0.067, 0, 0.004),
                    bevel=0.0008,
                )
                part(
                    f"ShortBorder{sign}",
                    (0.134, 0.006, 0.002),
                    (0, sign * 0.057, 0.004),
                    bevel=0.0008,
                )
        info = dict(
            kind="cuboid",
            asset_id="template/cuboid",
            parameters=dict(half_size=[0.075, 0.065, 0.005], support_height_m=0.005),
            functions=["support", "placement"],
        )
    else:
        # All variants keep a genuinely open cavity; walls never use a hull over the vessel.
        if design == "oval_basin":
            n = 48
            verts = [(0, 0, 0.004)]
            verts += [
                (
                    0.0555 * math.cos(i * 2 * math.pi / n),
                    0.0495 * math.sin(i * 2 * math.pi / n),
                    0.004,
                )
                for i in range(n)
            ]
            faces = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
            mesh = bpy.data.meshes.new("BasinFloor")
            mesh.from_pydata(verts, [], faces)
            ob = bpy.data.objects.new("BasinFloor", mesh)
            bpy.context.collection.objects.link(ob)
            ob.parent = parent
            ob.data.materials.append(surf)
            mod = ob.modifiers.new("Floor thickness", "SOLIDIFY")
            mod.thickness = 0.004
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.modifier_apply(modifier=mod.name)
            collisions.append(ob.name)
            for i in range(n):
                a = (i + 0.5) * 2 * math.pi / n
                ob = part(
                    f"Wall{i}",
                    (0.009, 0.003, 0.06),
                    (0.054 * math.cos(a), 0.048 * math.sin(a), 0.033),
                    bevel=0.001,
                )
                ob.rotation_euler.z = a + math.pi / 2
                rod(
                    f"Rim{i}", 0.0025, 0.008, (0.054 * math.cos(a), 0.048 * math.sin(a), 0.063), "Y"
                ).rotation_euler.z = a
        else:
            part("Floor", (0.13, 0.13, 0.005), (0, 0, 0.0025), bevel=0.002)
            if design == "wire_basket":
                for axis in [0, 1]:
                    for sign in [-1, 1]:
                        for i in range(-6, 7):
                            p = [i * 0.0095, sign * 0.063, 0.034]
                            if axis:
                                p[0], p[1] = p[1], p[0]
                            rod(f"Wire{axis}_{sign}_{i}", 0.0011, 0.06, p)
                        for z in [0.017, 0.038, 0.063]:
                            p = [0, sign * 0.063, z]
                            if axis:
                                p[0], p[1] = p[1], p[0]
                            rod(f"Ring{axis}_{sign}_{z}", 0.0016, 0.126, p, "Y" if axis else "X")
            elif design == "perforated_bin":
                for axis, sign in itertools.product([0, 1], [-1, 1]):
                    for i in range(-6, 7):
                        size, pos = [0.005, 0.003, 0.06], [i * 0.01, sign * 0.063, 0.034]
                        if axis:
                            size[0], size[1], pos[0], pos[1] = size[1], size[0], pos[1], pos[0]
                        part(f"Slat{axis}_{sign}_{i}", size, pos, bevel=0.0008)
                    for z in [0.008, 0.033, 0.062]:
                        size, pos = [0.13, 0.003, 0.006], [0, sign * 0.063, z]
                        if axis:
                            size[0], size[1], pos[0], pos[1] = size[1], size[0], pos[1], pos[0]
                        part(f"Band{axis}_{sign}_{z}", size, pos)
            else:
                for axis, sign in itertools.product([0, 1], [-1, 1]):
                    size, pos = [0.13, 0.004, 0.058], [0, sign * 0.063, 0.033]
                    if axis:
                        size[0], size[1], pos[0], pos[1] = size[1], size[0], pos[1], pos[0]
                    part(f"Wall{axis}_{sign}", size, pos, bevel=0.0018)
                    if design == "ribbed_tote":
                        for i in range(-5, 6):
                            size, pos = [0.003, 0.003, 0.046], [i * 0.011, sign * 0.066, 0.032]
                            if axis:
                                size[0], size[1], pos[0], pos[1] = size[1], size[0], pos[1], pos[0]
                            part(f"Reinforcement{axis}_{sign}_{i}", size, pos)
            # Rolled rim and side handles retain open finger clearance.
            for axis, sign in itertools.product([0, 1], [-1, 1]):
                size, pos = [0.134, 0.007, 0.005], [0, sign * 0.063, 0.064]
                if axis:
                    size[0], size[1], pos[0], pos[1] = size[1], size[0], pos[1], pos[0]
                part(f"Rim{axis}_{sign}", size, pos, bevel=0.002)
            for sign in [-1, 1]:
                for x in [-0.025, 0.025]:
                    part(
                        f"HandleMount{sign}_{x}",
                        (0.005, 0.014, 0.005),
                        (x, sign * 0.071, 0.057),
                        bevel=0.0015,
                    )
                rod(f"Handle{sign}", 0.003, 0.055, (0, sign * 0.078, 0.057), "X")
        info = dict(
            kind="container",
            asset_id="template/open_box",
            parameters=dict(half_size=[0.067, 0.067]),
            functions=["receive", "contain", "support"],
            interior_half=[0.035, 0.030, 0.024]
            if design == "oval_basin"
            else [0.055, 0.055, 0.024],
        )
    # Explicit UVs for all generated meshes, including shells.
    for ob in list(bpy.context.scene.objects):
        if ob.type == "MESH":
            bpy.ops.object.select_all(action="DESELECT")
            ob.select_set(True)
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project()
            bpy.ops.object.mode_set(mode="OBJECT")
            if ob.name == "ShippingLabel":
                # Put the entire shipping label on the top face, not a cube-atlas tile.
                uv = ob.data.uv_layers.active.data
                for poly in ob.data.polygons:
                    for loop in poly.loop_indices:
                        co = ob.data.vertices[ob.data.loops[loop].vertex_index].co
                        uv[loop].uv = (co.x / 0.021 + 0.5, co.y / 0.019 + 0.5)
    # Scale visible meshes and their collision meshes together. Recipe lengths,
    # semantic regions and constant-density mass use the same authoring scale.
    scale = FAMILY_SCALES.get(family, 1.0)
    parent.scale = (scale, scale, scale)
    for key in ("half_size", "grasp_offset_m", "place_offset_m", "support_height_m"):
        if key in info["parameters"]:
            value = info["parameters"][key]
            info["parameters"][key] = (
                [round(v * scale, 9) for v in value]
                if isinstance(value, list)
                else round(value * scale, 9)
            )
    if "mass_kg" in info["parameters"]:
        info["parameters"]["mass_kg"] = round(info["parameters"]["mass_kg"] * scale**3, 9)
    if "half_size" in info:
        info["half_size"] = [round(v * scale, 9) for v in info["half_size"]]
    if "interior_half" in info:
        info["interior_half"] = [round(v * scale, 9) for v in info["interior_half"]]
        info["interior_center"] = [0, 0, round(0.033 * scale, 9)]
    info["uniform_scale"] = scale
    bpy.context.view_layer.update()
    bpy.ops.wm.usd_export(
        filepath=str(folder / "geometry.usd"),
        root_prim_path="/Model",
        export_materials=True,
        export_textures=False,
        relative_paths=True,
    )
    stage = Usd.Stage.Open(str(folder / "geometry.usd"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    collision_names = {re.sub(r"[^a-zA-Z0-9_]", "_", name) for name in collisions}
    for p in stage.Traverse():
        if p.IsA(UsdGeom.Mesh) and p.GetParent().GetName() in collision_names:
            UsdPhysics.CollisionAPI.Apply(p)
            # Each convex component is separate: holes and cavities remain open.
            UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
    if family == "parcel":
        UsdPhysics.RigidBodyAPI.Apply(stage.GetDefaultPrim())
        UsdPhysics.MassAPI.Apply(stage.GetDefaultPrim()).CreateMassAttr(
            info["parameters"]["mass_kg"]
        )
    stage.GetRootLayer().Save()
    write_json(folder / "design.json", info)
    return folder, info


def referenced_geometry(family, design, folder):
    if family == "drawer":
        original = (
            ASSETS
            / "models/containers/task_drawer/variants"
            / DRAWERS[FAMILIES[family][1].index(design)]
            / "v1"
        )
        recipe = yaml.safe_load((original / "parameters.yaml").read_text())
        info = dict(
            kind="slider",
            asset_id=recipe["asset_id"],
            parameters=recipe["parameters"],
            functions=["open", "receive", "support", "close"],
            source_metadata=str(original / "metadata.json"),
        )
    else:
        original = ASSETS / "models/conveyors/wc_modular_conveyor_low_graphite/v5"
        info = dict(
            kind="conveyor",
            functions=["start", "stop", "transport", "inlet_transfer", "outlet_transfer"],
            source_manifest=str(original / "asset.json"),
        )
    stage = new_stage(folder / "geometry.usd")
    stage.GetDefaultPrim().GetReferences().AddReference(
        relative(original / "asset.usd", folder), "/Model"
    )
    if family == "conveyor" and design != "low_rail":
        for sign in [-1, 1]:
            components = []
            if design == "twin_rail":
                components = [((0.008, 4.02, 0.009), (sign * 0.153, 0, 0.09))]
            elif design == "panel_guard":
                components = [((0.006, 3.98, 0.07), (sign * 0.153, 0, 0.078))]
            elif design == "segmented_guard":
                components = [
                    ((0.007, 0.35, 0.055), (sign * 0.153, -1.8 + i * 0.4, 0.072)) for i in range(10)
                ]
            else:
                components = [
                    ((0.004, 3.98, 0.004), (sign * 0.153, 0, z)) for z in [0.065, 0.085, 0.105]
                ]
                components += [
                    ((0.004, 0.004, 0.06), (sign * 0.153, -1.95 + i * 0.065, 0.08))
                    for i in range(61)
                ]
            for i, (size, pos) in enumerate(components):
                cube = UsdGeom.Cube.Define(stage, f"/Model/root/guard_{sign}_{i}".replace("-", "m"))
                cube.CreateSizeAttr(1)
                cube.AddTranslateOp().Set(Gf.Vec3d(*pos))
                cube.AddScaleOp().Set(Gf.Vec3d(*size))
                UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
                UsdGeom.PrimvarsAPI(cube).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
                ).Set([(0, 0), (1, 0), (1, 1), (0, 1)] * 6)
    stage.GetRootLayer().Save()
    # Persist portable authoring references.
    persisted = {
        k: relative(Path(v), folder) if k.startswith("source_") else v for k, v in info.items()
    }
    write_json(folder / "design.json", persisted)
    return folder, info


def build_variant(family, design, texture, color, source, info):
    variant_root = family_root(family) / "variants" / f"{design}_{texture}_{color}"
    current = sorted(variant_root.glob("v[0-9]*"), key=lambda p: int(p.name[1:]))
    if current and int(current[-1].name[1:]) > 1:
        return current[-1]
    folder = variant_root / "v1"
    folder.mkdir(parents=True, exist_ok=True)
    stage = new_stage(folder / "asset.usd")
    stage.GetDefaultPrim().GetReferences().AddReference(
        relative(source / "geometry.usd", folder), "/Model"
    )
    bind_surface(stage, family, texture, color, folder)
    stage.GetRootLayer().Save()
    metadata = dict(
        physics={"kind": info["kind"], "verification": "not_run"},
        visual={
            "usd": "asset.usd",
            "attributes": dict(design=design, texture=texture, color=color),
        },
        geometry={
            "units": "m",
            "shared_design": relative(source / "geometry.usd", folder),
            "uniform_scale": info.get("uniform_scale", 1.0),
        },
        active={},
        passive={},
    )
    if family == "drawer":
        original = json.loads(Path(info["source_metadata"]).read_text())
        for key in ["physics", "active", "passive"]:
            metadata[key] = original[key]
    if family == "receptacle":
        metadata["passive"] = {
            "regions": {
                "interior": {
                    "base_link": "/Model",
                    "shape": "box",
                    "center": info["interior_center"],
                    "half_size": info["interior_half"],
                    "note": "Conservative box inside cavity; not whole-object containment",
                }
            }
        }
    if family == "support_mat":
        metadata["passive"] = {
            "functional": {"support": {"base_link": "/Model", "frame": [[0, 0, 0.005, 1, 0, 0, 0]]}}
        }
    metadata["active"]["functions"] = info["functions"]
    files = ["asset.usd", "metadata.json"]
    if family != "conveyor":
        p = copy.deepcopy(info["parameters"])
        p["usd_path"] = "asset.usd"
        if family == "receptacle" and design == "wire_basket":
            p.update(
                half_size=info["interior_half"][:2], support_height_m=0.005 * info["uniform_scale"]
            )
        if family != "drawer":
            p["color"] = COLORS[color]
        (folder / "parameters.yaml").write_text(
            yaml.safe_dump(
                dict(asset_id=info["asset_id"], parameters=p),
                sort_keys=False,
            )
        )
        files.append("parameters.yaml")
    if family == "conveyor":
        manifest = json.loads(Path(info["source_manifest"]).read_text())
        manifest["usd_bindings"]["colliders"] += [
            str(p.GetPath())
            for p in stage.Traverse()
            if "guard_" in p.GetName() and p.HasAPI(UsdPhysics.CollisionAPI)
        ]
    else:
        manifest = {}
    manifest.update(
        schema="rbench.asset.v2",
        asset_id=f"{family}_{design}_{texture}_{color}",
        version=1,
        family=family,
        variant=f"{design}_{texture}_{color}",
        category={
            "parcel": "object",
            "receptacle": "container",
            "support_mat": "furniture",
            "drawer": "cabinet",
            "conveyor": "conveyor",
        }[family],
        units="m_kg_s",
        usd="asset.usd",
        files=files,
        provenance={
            "author": "scripts/build_assets/author_manufactured_assets.py",
            "textures": "Original deterministic procedural maps; appearance only, not measured material physics",
            "license": "Apache-2.0",
        },
        acceptance={
            "collision_overlay": "not_checked",
            "functions": "not_checked",
            "robot_video": "not_checked",
        },
    )
    manifest.pop("dependencies", None)
    if family == "conveyor":
        manifest["usd_bindings"]["asset"] = manifest["asset_id"] + "@1"
        manifest["usd_bindings"]["asset_version"] = 1
    write_json(folder / "metadata.json", metadata)
    write_json(folder / "asset.json", manifest)
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=list(FAMILIES))
    args = parser.parse_args()
    catalog = {
        "schema": "rbench.manufactured_designs.v1",
        "axes": ["design", "texture", "color"],
        "colors": COLORS,
        "styles": DEFAULTS,
        "families": {},
    }
    for family, (category, designs, textures) in FAMILIES.items():
        catalog["families"][family] = dict(
            root=f"models/{category}/{family}",
            designs=designs,
            textures=textures,
            colors=list(COLORS),
            uniform_scale=FAMILY_SCALES.get(family, 1.0),
            assets={
                "_".join(triple): {
                    "asset": family
                    + "_"
                    + "_".join(triple)
                    + "@"
                    + str(
                        max(
                            [
                                1,
                                *[
                                    int(p.name[1:])
                                    for p in (
                                        family_root(family) / "variants" / "_".join(triple)
                                    ).glob("v[0-9]*")
                                ],
                            ]
                        )
                    )
                }
                for triple in itertools.product(designs, textures, COLORS)
            },
        )
    if CATALOG.exists() and args.family not in (None, "parcel"):
        previous = yaml.safe_load(CATALOG.read_text())["families"]["parcel"]
        for key in ("display_name", "size_classes"):
            if key in previous:
                catalog["families"]["parcel"][key] = previous[key]
    CATALOG.write_text(yaml.safe_dump(catalog, sort_keys=False))
    for family in [args.family] if args.family else FAMILIES:
        _, designs, textures = FAMILIES[family]
        for i, texture in enumerate(textures):
            texture_maps(family, texture, i)
        for design in designs:
            source, info = author_geometry(family, design)
            for texture, color in itertools.product(textures, COLORS):
                build_variant(family, design, texture, color, source, info)
            print("DESIGN", family, design, "25 variants", flush=True)

    if args.family in (None, "parcel"):
        from author_parcel_sizes import build

        build()


if __name__ == "__main__":
    main()
