"""Author fitted tabletop apparatus offline; export visuals before assembling physics."""

import argparse
import copy
import json
import math
import sys
from pathlib import Path


def tube(name, points, radius, mat):
    import bpy

    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = radius
    data.bevel_resolution = 3
    data.use_fill_caps = True
    spline = data.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for dst, point in zip(spline.points, points):
        dst.co = (*point, 1)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target="MESH")
    return bpy.context.object


def visuals(repo, library):
    import bpy
    from mathutils import Vector

    sys.path.insert(0, str(repo))
    from scripts.build_assets.household import box, export, lathe, material, mesh, rounded_ring

    blue = material("Blue enamel", (0.08, 0.27, 0.39), roughness=0.33)
    cream = material("Warm molded polymer", (0.76, 0.72, 0.62), roughness=0.43)
    steel = material("Satin stainless steel", (0.48, 0.51, 0.54), metallic=0.9, roughness=0.27)
    rubber = material("Rubber", (0.035, 0.045, 0.05), roughness=0.76)
    orange = material("Safety orange", (0.87, 0.22, 0.055), roughness=0.4)
    white = material("Vinyl eraser", (0.86, 0.86, 0.79), roughness=0.82)
    ink = material("Printed ink", (0.045, 0.07, 0.09), roughness=0.7)

    def clear():
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)

    def text(name, value, position, rotation, size, mat):
        data = bpy.data.curves.new(name, "FONT")
        data.body, data.size, data.extrude = value, size, 0.00008
        data.align_x = "CENTER"
        obj = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(obj)
        obj.location, obj.rotation_euler = position, rotation
        obj.data.materials.append(mat)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.convert(target="MESH")
        return bpy.context.object

    def ring(name, radius, z, wire, mat, axis="Z", center=(0, 0, 0)):
        points = []
        for i in range(129):
            a = 2 * math.pi * i / 128
            p = (radius * math.cos(a), radius * math.sin(a), z)
            if axis == "X":
                p = (z, p[0], p[1])
            points.append(tuple(p[j] + center[j] for j in range(3)))
        return tube(name, points, wire, mat)

    def save(name, objects, filename="visual.usdc"):
        export(objects, library / name, filename)

    clear()
    head = []
    center = (0, 0, 0.135)
    for x in (-0.027, 0.029):
        for radius in (0.028, 0.050, 0.072, 0.09):
            head.append(ring("GuardRing", radius, x, 0.00115, steel, "X", center))
        for i in range(16):
            a = 2 * math.pi * i / 16
            points = [
                (
                    x + (0.009 * (1 - (r / 0.09) ** 2) if x > 0 else 0),
                    r * math.cos(a),
                    0.135 + r * math.sin(a),
                )
                for r in (0.012, 0.035, 0.065, 0.09)
            ]
            head.append(tube("GuardSpoke", points, 0.0011, steel))
    hub = lathe(
        "MotorCover",
        [
            (0.0, -0.025),
            (0.018, -0.025),
            (0.024, -0.018),
            (0.025, 0.01),
            (0.02, 0.022),
            (0.0, 0.024),
        ],
        blue,
        64,
    )
    hub.rotation_euler[1] = math.pi / 2
    hub.location.z = 0.135
    head.append(hub)
    for i in range(3):
        outline = [(0.020, -0.008), (0.065, -0.02), (0.082, -0.005), (0.073, 0.023), (0.025, 0.017)]
        angle = i * 2 * math.pi / 3
        points = [
            (
                x,
                u * math.cos(angle) - v * math.sin(angle),
                0.135 + u * math.sin(angle) + v * math.cos(angle),
            )
            for x in (-0.003, 0.003)
            for u, v in outline
        ]
        head.append(
            mesh(
                "CurvedBlade",
                points,
                [(0, 4, 3, 2, 1), (5, 6, 7, 8, 9)]
                + [(j, (j + 1) % 5, (j + 1) % 5 + 5, j + 5) for j in range(5)],
                cream,
            )
        )
    for obj in head:
        matrix = obj.matrix_world.copy()
        pivot = Vector(center)
        from mathutils import Matrix

        obj.matrix_world = (
            Matrix.Translation(pivot)
            @ Matrix.Rotation(0.24, 4, "Y")
            @ Matrix.Translation(-pivot)
            @ matrix
        )
    base = lathe(
        "OvalBase",
        [(0.0, 0), (0.055, 0), (0.066, 0.004), (0.066, 0.009), (0.054, 0.014), (0.0, 0.014)],
        blue,
    )
    base.scale.x = 0.78
    stem = tube(
        "CurvedPedestal",
        [(-0.012, 0, 0.012), (-0.025, 0, 0.045), (-0.024, 0, 0.09), (-0.018, 0, 0.128)],
        0.009,
        steel,
    )
    save("wind_fan_mesh", [base, stem, *head])

    for name, width, panel_center, panel_half_height, handle_z, color in [
        ("wind_shield_mesh", 0.145, 0.1, 0.09, 0.213, blue),
        ("rebound_board_mesh", 0.085, 0.065, 0.055, 0.15, blue),
    ]:
        clear()
        is_wind = name.startswith("wind")
        objects = [
            box(
                "Foot",
                (0.05 if is_wind else 0.04, width + 0.005, 0.006 if is_wind else 0.005),
                (0, 0, 0.006 if is_wind else 0.005),
                rubber,
                0.004,
            ),
            box(
                "Panel",
                (0.008 if is_wind else 0.006, width, panel_half_height),
                (0, 0, panel_center),
                color,
                0.003,
            ),
        ]
        points = [
            (0, -0.022, handle_z - 0.025),
            (0, -0.022, handle_z),
            (0, 0.022, handle_z),
            (0, 0.022, handle_z - 0.025),
        ]
        objects.append(tube("HandleLoop", points, 0.0055, steel))
        if not is_wind:
            for y in (-0.075, 0.075):
                for z in (0.025, 0.105):
                    screw = lathe(
                        "RecessedScrew",
                        [(0, 0), (0.0024, 0), (0.0024, 0.001), (0, 0.001)],
                        steel,
                        24,
                    )
                    screw.rotation_euler[1] = math.pi / 2
                    screw.location = (0.006, y, z)
                    objects.append(screw)
        save(name, objects)

    for name, width in [("wind_shield_mat_mesh", 0.16), ("rebound_board_mat_mesh", 0.065)]:
        clear()
        save(name, [box("Mat", (0.065, width, 0.002), (0, 0, 0.002), rubber, 0.0015)])

    clear()
    plate = box("RollingSurface", (0.25, 0.04, 0.008), (0, 0, 0), steel, 0.002)
    plate.rotation_euler[1] = 0.24
    objects = [plate]
    for y in (-0.044, 0.044):
        rail = box("SideGuide", (0.25, 0.004, 0.012), (0, y, 0.012), blue, 0.003)
        rail.rotation_euler[1] = 0.24
        rail.location.x = math.sin(0.24) * 0.012
        rail.location.z = math.cos(0.24) * 0.012
        objects.append(rail)
    for x in (-0.19, 0.17):
        top = -math.tan(0.24) * x - 0.008
        for y in (-0.033, 0.033):
            objects.append(tube("SupportLeg", [(x, y, -0.113), (x, y, top)], 0.006, blue))
        objects.append(box("RubberFoot", (0.018, 0.052, 0.003), (x, 0, -0.110), rubber, 0.002))
    save("rebound_ramp_mesh", objects)

    clear()
    objects = [
        box("ActuatorCase", (0.012, 0.014, 0.074), (0, 0.065, 0.065), blue, 0.006),
        tube("GuideRod", [(0, 0.065, -0.01), (0, 0.065, 0.15)], 0.004, steel),
    ]
    save("rebound_gate_mesh", objects, "fixed_visual.usdc")
    clear()
    objects = [
        box("StopBar", (0.005, 0.032, 0.025), (0, 0, 0.028), orange, 0.003),
        tube("GateArm", [(0, 0, 0.058), (0, 0.065, 0.058)], 0.004, steel),
    ]
    save("rebound_gate_mesh", objects, "moving_visual.usdc")

    clear()
    profiles = [
        (0.105, 0.105, 0.012, 0),
        (0.105, 0.105, 0.012, 0.06),
        (0.095, 0.095, 0.01, 0.058),
        (0.095, 0.095, 0.01, 0.004),
    ]
    points = []
    for j, profile in enumerate(profiles):
        for x, y, z in rounded_ring(*profile):
            if j in (1, 2):
                blend = min(1, max(0, (y + profile[1]) / 0.025))
                z = 0.006 + (z - 0.006) * blend
            points.append((x, y, z))
    count = 48
    faces = [
        (
            j * count + i,
            j * count + (i + 1) % count,
            (j + 1) * count + (i + 1) % count,
            (j + 1) * count + i,
        )
        for j in range(3)
        for i in range(count)
    ]
    faces += [tuple(reversed(range(count))), tuple(range(3 * count, 4 * count))]
    save("rebound_collector_mesh", [mesh("OpenFrontTray", points, faces, blue)])

    clear()
    save(
        "rebound_barrier_mesh",
        [
            box("Barrier", (0.1, 0.008, 0.04), (0, 0, 0.04), blue, 0.004),
            box("BaseRail", (0.108, 0.022, 0.004), (0, 0, 0.004), rubber, 0.003),
        ],
    )

    clear()
    floor = lathe(
        "Floor",
        [(0, 0), (0.285, 0), (0.29, 0.004), (0.29, 0.016), (0.285, 0.02), (0, 0.02)],
        rubber,
        192,
    )
    objects = [floor]
    for label, radius in [("InnerRail", 0.125), ("OuterRail", 0.275)]:
        profile = [
            (radius - 0.006, 0.02),
            (radius + 0.006, 0.02),
            (radius + 0.006, 0.048),
            (radius + 0.004, 0.05),
            (radius - 0.004, 0.05),
            (radius - 0.006, 0.048),
        ]
        objects.append(lathe(label, profile, steel, 192))
    for i in range(20):
        points = [
            (0.2 * math.cos(a), 0.2 * math.sin(a), 0.02015)
            for a in [2 * math.pi * i / 20 + t * 0.12 / 8 for t in range(9)]
        ]
        objects.append(tube("LaneMark", points, 0.001, orange))
    save("patrol_track_mesh", objects)

    clear()
    objects = [
        box("Chassis", (0.06, 0.04, 0.012), (0, 0, 0), blue, 0.008),
        box("UpperShell", (0.052, 0.035, 0.012), (-0.004, 0, 0.02), cream, 0.01),
        box("FrontBumper", (0.006, 0.041, 0.008), (0.06, 0, -0.012), rubber, 0.005),
    ]
    for x in (-0.04, 0.04):
        for y in (-0.045, 0.045):
            cap = lathe(
                "BallCasterSocket",
                [(0.015, -0.009), (0.022, -0.009), (0.023, -0.004), (0.021, 0.008), (0.015, 0.010)],
                steel,
                48,
            )
            cap.location = (x, y, -0.015)
            objects.append(cap)
    for y in (-0.024, 0.024):
        objects.append(box("StatusLamp", (0.008, 0.004, 0.002), (0.046, y, 0.033), orange, 0.001))
    objects.append(
        text("CartMark", "INSPECT", (-0.005, 0, 0.0322), (0, 0, -math.pi / 2), 0.011, ink)
    )
    save("patrol_cart_mesh", objects, "body_visual.usdc")
    clear()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.018)
    wheel = bpy.context.object
    wheel.name = "RollingBall"
    wheel.data.materials.append(rubber)
    for polygon in wheel.data.polygons:
        polygon.use_smooth = True
    save("patrol_cart_mesh", [wheel], "wheel_visual.usdc")

    clear()
    objects = [
        box("RubberBody", (0.025, 0.015, 0.015), (0, 0, 0), white, 0.004),
        box("PaperSleeve", (0.014, 0.01515, 0.01515), (0, 0, 0), blue, 0.0015),
        text("EraserMark", "ERASER", (0, -0.004, 0.0154), (0, 0, 0), 0.0062, cream),
    ]
    save("patrol_obstacle_mesh", objects)


def assemble(repo, library):
    import yaml
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    sys.path.insert(0, str(repo))
    from rbench.env.scene.scene_types import EntitySpec
    from scripts.build_assets.geometry import author

    def original(name):
        return copy.deepcopy(
            yaml.safe_load((library / name / "parameters.yaml").read_text())["parameters"]
        )

    def start(name, old=None, parameters=None, role="static"):
        folder = library / name
        folder.mkdir(exist_ok=True)
        if old:
            source_stage = Usd.Stage.Open(str(library / old / "asset.usd"))
            source_stage.GetRootLayer().Export(str(folder / "asset.usd"))
            stage = Usd.Stage.Open(str(folder / "asset.usd"))
        else:
            stage = author(
                folder / "asset.usd",
                EntitySpec(name, role, "template/compound", (0, 0, 0), parameters),
                "compound",
            )
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Boundable):
                UsdGeom.Imageable(prim).MakeInvisible()
        return stage

    def reference(stage, path, file="visual.usdc"):
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        prim.GetReferences().AddReference(file)
        return prim

    def disable_collisions(stage):
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)

    def collide(prim, approximation, material=None):
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        if prim.IsA(UsdGeom.Mesh):
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.001)
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0)
        if material:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                UsdShade.Material(prim.GetStage().GetPrimAtPath(material)),
                materialPurpose="physics",
            )

    def finish(name, parameters, stage):
        parameters["usd_path"] = "asset.usd"
        folder = library / name
        (folder / "parameters.yaml").write_text(
            yaml.safe_dump(
                {
                    "asset_id": "template/slider"
                    if "travel_m" in parameters
                    else "template/compound",
                    "parameters": parameters,
                },
                sort_keys=False,
            )
        )
        (folder / "SOURCE.json").write_text(
            json.dumps(
                {
                    "authoring": "scripts/build_assets/dynamic_props.py",
                    "source": "Original fitted apparatus meshes; reused task-owned physical layouts and joints",
                    "units": "m_kg_s",
                    "license": "Project source license",
                },
                indent=2,
            )
            + "\n"
        )
        stage.GetRootLayer().Save()

    def mesh_collision_asset(name, old, prefixes):
        parameters = original(old)
        stage = start(name, old)
        disable_collisions(stage)
        visual = reference(stage, "/Model/Visual")
        for prim in Usd.PrimRange(visual):
            if prim.IsA(UsdGeom.Mesh) and any(
                prim.GetParent().GetName().startswith(x) for x in prefixes
            ):
                collide(
                    prim,
                    "none",
                    "/Model/slope/Material"
                    if old == "rebound_ramp"
                    and prim.GetParent().GetName().startswith(("RollingSurface", "SideGuide"))
                    else None,
                )
        finish(name, parameters, stage)

    mesh_collision_asset(
        "wind_fan_mesh", "wind_fan", ("Guard", "Motor", "CurvedBlade", "OvalBase", "CurvedPedestal")
    )
    mesh_collision_asset("patrol_track_mesh", "patrol_track", ("Floor", "InnerRail", "OuterRail"))
    mesh_collision_asset(
        "rebound_ramp_mesh",
        "rebound_ramp",
        ("RollingSurface", "SideGuide", "SupportLeg", "RubberFoot"),
    )
    mesh_collision_asset("rebound_barrier_mesh", "rebound_wall", ("Barrier", "BaseRail"))
    mesh_collision_asset("wind_shield_mat_mesh", "wind_shield_pad", ("Mat",))
    mesh_collision_asset("rebound_board_mat_mesh", "search_pad", ("Mat",))

    for name, old, offset in [
        ("wind_shield_mesh", "wind_shield", 0.213),
        ("rebound_board_mesh", "rebound_board", 0.15),
    ]:
        parameters = original(old)
        if old == "wind_shield":
            parameters["wind_blocking_boxes_m"] = [
                [
                    [part["position"][i] + sign * part["half_size"][i] for i in range(3)]
                    for sign in (-1, 1)
                ]
                for part in parameters["parts"]
                if part["name"] in {"foot", "panel"}
            ]
        parameters["grasp_local_offset_m"] = [0, 0, offset + 0.035]
        parameters["parts"][-1]["position"] = [0, 0, offset]
        parameters["parts"][-1]["half_size"] = [0.006, 0.028, 0.018]
        stage = start(name, old)
        handle = stage.GetPrimAtPath("/Model/handle")
        translate = next(
            op
            for op in UsdGeom.Xformable(handle).GetOrderedXformOps()
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
        )
        translate.Set(Gf.Vec3d(0, 0, offset))
        disable_collisions(stage)
        visual = reference(stage, "/Model/Visual")
        for prim in Usd.PrimRange(visual):
            if prim.IsA(UsdGeom.Mesh) and prim.GetParent().GetName() in {"Foot", "Panel"}:
                collide(
                    prim,
                    "convexHull",
                    "/Model/"
                    + (
                        "foot"
                        if prim.GetParent().GetName() == "Foot"
                        else "panel"
                        if old == "wind_shield"
                        else "face"
                    )
                    + "/Material",
                )
        for label, y, z, axis, radius, height in [
            ("Bar", 0, offset, "Y", 0.0055, 0.044),
            ("LeftPost", -0.022, offset - 0.0125, "Z", 0.0055, 0.025),
            ("RightPost", 0.022, offset - 0.0125, "Z", 0.0055, 0.025),
        ]:
            geom = UsdGeom.Cylinder.Define(stage, "/Model/HandleCollision/" + label)
            geom.CreateAxisAttr(axis)
            geom.CreateRadiusAttr(radius)
            geom.CreateHeightAttr(height)
            UsdGeom.Xformable(geom).AddTranslateOp().Set(Gf.Vec3d(0, y, z))
            UsdGeom.Imageable(geom).MakeInvisible()
            collide(geom.GetPrim(), "none", "/Model/handle/Material")
        finish(name, parameters, stage)

    parameters = original("wind_light0")
    parameters["mass_kg"] = 0.035
    parameters["parts"][0]["shape"] = "sphere"
    parameters["parts"][0]["color"] = [0.8, 0.3, 0.08]
    parameters["parts"][0]["physics_material"] = {
        "static_friction": 0.25,
        "dynamic_friction": 0.18,
        "restitution": 0.15,
    }
    folder = library / "wind_ball_plastic"
    folder.mkdir(exist_ok=True)
    stage = author(
        folder / "asset.usd",
        EntitySpec("wind_ball_plastic", "movable", "template/compound", (0, 0, 0), parameters),
        "compound",
    )
    finish("wind_ball_plastic", parameters, stage)

    parameters = original("rebound_collector")
    parameters["half_size"] = [0.105, 0.105, 0.03]
    parameters["interior_half_size"] = [0.095, 0.095, 0.056]
    parameters["parts"] = [
        {
            "name": "shell",
            "half_size": [0.105, 0.105, 0.03],
            "position": [0, 0, 0.03],
            "collision": False,
            "color": [0.08, 0.27, 0.39],
        }
    ]
    stage = start("rebound_collector_mesh", parameters=parameters)
    visual = reference(stage, "/Model/Visual")
    for prim in Usd.PrimRange(visual):
        if prim.IsA(UsdGeom.Mesh):
            collide(prim, "none")
    finish("rebound_collector_mesh", parameters, stage)

    parameters = original("release_gate0")
    stage = start("rebound_gate_mesh", "release_gate0")
    disable_collisions(stage)
    # The moving linkage runs inside the actuator housing.
    UsdPhysics.FilteredPairsAPI.Apply(
        stage.GetPrimAtPath("/Model/fixed")
    ).CreateFilteredPairsRel().AddTarget("/Model/moving")
    fixed = reference(stage, "/Model/fixed/Visual", "fixed_visual.usdc")
    moving = reference(stage, "/Model/moving/Visual", "moving_visual.usdc")
    for root, approximation in [(fixed, "none"), (moving, "convexHull")]:
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh):
                collide(prim, approximation)
    finish("rebound_gate_mesh", parameters, stage)

    parameters = original("patrol_obstacle")
    parameters["half_size"] = [0.025, 0.015, 0.015]
    parameters["mass_kg"] = 0.08
    parameters["parts"][0]["half_size"] = [0.025, 0.015, 0.015]
    parameters["grasp_offset_m"] = 0.045
    stage = start("patrol_obstacle_mesh", parameters=parameters, role="movable")
    disable_collisions(stage)
    visual = reference(stage, "/Model/Visual")
    for prim in Usd.PrimRange(visual):
        if prim.IsA(UsdGeom.Mesh) and prim.GetParent().GetName() == "RubberBody":
            collide(prim, "convexHull", "/Model/body/Material")
    finish("patrol_obstacle_mesh", parameters, stage)

    folder = library / "patrol_cart_mesh"
    stage = start("patrol_cart_mesh", "patrol_cart")
    disable_collisions(stage)
    body = reference(stage, "/Model/cart/Visual", "body_visual.usdc")
    for prim in Usd.PrimRange(body):
        if prim.IsA(UsdGeom.Mesh) and prim.GetParent().GetName().startswith(
            ("Chassis", "UpperShell", "FrontBumper")
        ):
            collide(prim, "convexHull", "/Model/cart/body/Material")
    for i in range(4):
        reference(stage, f"/Model/wheel{i}/Visual", "wheel_visual.usdc")
        prim = stage.GetPrimAtPath(f"/Model/wheel{i}/tire/geometry")
        collide(prim, "none")
    for name in ["cart.yaml", *[f"wheel{i}.yaml" for i in range(4)]]:
        data = yaml.safe_load((library / "patrol_cart" / name).read_text())
        if name == "cart.yaml":
            data["parameters"]["half_size"] = [0.066, 0.045, 0.025]
            data["parameters"]["parts"][0]["half_size"] = [0.066, 0.045, 0.025]
        (folder / name).write_text(yaml.safe_dump(data, sort_keys=False))
    stage.GetRootLayer().Save()
    (folder / "SOURCE.json").write_text(
        json.dumps(
            {
                "authoring": "scripts/build_assets/dynamic_props.py",
                "source": "Original inspection-cart shell over unchanged four spherical wheel joints",
                "units": "m_kg_s",
            },
            indent=2,
        )
        + "\n"
    )


def screen_train_visuals(repo, library):
    sys.path.insert(0, str(repo))
    import bpy
    import numpy as np

    from scripts.build_assets.household import box, export, lathe, material, rounded_ring

    bpy.context.scene.world = None
    steel = material("Brushed steel", (0.5, 0.52, 0.55), metallic=0.85, roughness=0.32)
    ivory = material("Ivory powder coat", (0.78, 0.76, 0.68), roughness=0.4)
    blue = material("Locomotive enamel", (0.045, 0.19, 0.29), metallic=0.18, roughness=0.3)
    red = material("Buffer beam enamel", (0.48, 0.055, 0.04), roughness=0.4)
    dark = material("Dark glass and recesses", (0.018, 0.033, 0.042), metallic=0.25, roughness=0.17)
    warm = material("Headlamp lens", (0.92, 0.82, 0.55), roughness=0.22)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    folder = library / "wind_screen_refined"
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(74)
    y, x = np.mgrid[:512, :512]
    weave = 0.94 + 0.045 * np.sin(x * np.pi / 4) + 0.035 * np.cos(y * np.pi / 4)
    pixels = np.ones((512, 512, 4), dtype=np.float32)
    for i, color in enumerate((0.68, 0.58, 0.43)):
        pixels[:, :, i] = np.clip(color * weave + rng.normal(0, 0.008, (512, 512)), 0, 1)
    image = bpy.data.images.new("Woven canvas", 512, 512)
    image.pixels.foreach_set(pixels.ravel())
    image.filepath_raw = str(folder / "canvas.png")
    image.file_format = "PNG"
    image.save()
    cloth = material(
        "Woven canvas", (0.68, 0.58, 0.43), roughness=0.93, texture=folder / "canvas.png"
    )
    panel = box("Canvas", (0.0015, 0.135, 0.089), (0, 0, 0.094), cloth, 0.001)
    outline = [(0, a, b + 0.095) for a, b, _ in rounded_ring(0.14, 0.09, 0.014, 0)]
    outline.append(outline[0])
    objects = [panel, tube("ScreenFrame", outline, 0.0045, ivory)]
    for sign in (-1, 1):
        yy = sign * 0.11
        points = [
            (-0.045, yy, 0.0045),
            (-0.035, yy, 0.0045),
            (-0.014, yy, 0.017),
            (0, yy, 0.04),
            (0.014, yy, 0.017),
            (0.035, yy, 0.0045),
            (0.045, yy, 0.0045),
        ]
        objects.append(tube("ScreenFoot", points, 0.0045, steel))
    objects.append(
        tube(
            "HandleLoop",
            [(0, -0.022, 0.188), (0, -0.022, 0.213), (0, 0.022, 0.213), (0, 0.022, 0.188)],
            0.0055,
            steel,
        )
    )
    export(objects, folder, "visual.usdc")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    objects = [
        box("Chassis", (0.067, 0.055, 0.018), (0, 0, 0.002), red, 0.007),
        box("Bonnet", (0.045, 0.050, 0.033), (0.026, 0, 0.035), blue, 0.012),
        box("Cab", (0.030, 0.052, 0.043), (-0.035, 0, 0.060), blue, 0.011),
        box("Roof", (0.036, 0.057, 0.005), (-0.035, 0, 0.109), ivory, 0.0045),
        box("BufferBeam", (0.010, 0.045, 0.014), (0.074, 0, -0.033), red, 0.007),
        box("FrontWindow", (0.001, 0.038, 0.018), (-0.004, 0, 0.075), dark, 0.001),
        box("RearWindow", (0.001, 0.034, 0.017), (-0.066, 0, 0.075), dark, 0.001),
    ]
    for yy in (-0.0525, 0.0525):
        objects.append(
            box("CabSideWindow", (0.020, 0.0007, 0.017), (-0.035, yy, 0.076), dark, 0.0006)
        )
        for i in range(5):
            objects.append(
                box("Vent", (0.0012, 0.0008, 0.013), (0.010 + i * 0.008, yy, 0.037), dark, 0.0005)
            )
    for yy in (-0.028, 0.028):
        lamp = lathe(
            "Headlamp", [(0, 0), (0.009, 0), (0.010, 0.002), (0.008, 0.004), (0, 0.004)], warm, 32
        )
        lamp.rotation_euler[1] = math.pi / 2
        lamp.location = (0.071, yy, 0.049)
        objects.append(lamp)
    for xx in (-0.035, 0.035):
        objects.append(tube("Axle", [(xx, -0.075, -0.015), (xx, 0.075, -0.015)], 0.0035, steel))
    export(objects, library / "patrol_train_refined", "body_visual.usdc")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    wheel = lathe(
        "WheelDisc",
        [
            (0, -0.009),
            (0.006, -0.009),
            (0.006, -0.007),
            (0.0165, -0.007),
            (0.018, -0.0055),
            (0.018, 0.0055),
            (0.0165, 0.007),
            (0.006, 0.007),
            (0.006, 0.009),
            (0, 0.009),
        ],
        steel,
        64,
    )
    wheel.rotation_euler[0] = math.pi / 2
    objects = [wheel]
    for sign in (-1, 1):
        for i in range(8):
            a = i * math.pi / 4
            objects.append(
                tube(
                    "WheelGroove",
                    [
                        (0.009 * math.cos(a), sign * 0.0071, 0.009 * math.sin(a)),
                        (0.015 * math.cos(a), sign * 0.0071, 0.015 * math.sin(a)),
                    ],
                    0.00035,
                    dark,
                )
            )
    export(objects, library / "patrol_train_refined", "wheel_visual.usdc")


def screen_train_assemble(repo, library):
    import copy
    import shutil

    import yaml
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    def collision(prim, material=None, mesh=False):
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        if mesh:
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.001)
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0)
        if material:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                UsdShade.Material(prim.GetStage().GetPrimAtPath(material)),
                materialPurpose="physics",
            )

    def capsule(stage, path, start, end, radius, material):
        delta = Gf.Vec3d(*(end[i] - start[i] for i in range(3)))
        geom = UsdGeom.Capsule.Define(stage, path)
        geom.CreateRadiusAttr(radius)
        geom.CreateHeightAttr(delta.GetLength())
        x = UsdGeom.Xformable(geom)
        x.AddTranslateOp().Set(Gf.Vec3d(*[(start[i] + end[i]) / 2 for i in range(3)]))
        x.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Rotation(Gf.Vec3d(0, 0, 1), delta).GetQuat()
        )
        UsdGeom.Imageable(geom).MakeInvisible()
        collision(geom.GetPrim(), material)

    def lights_off(stage):
        for prim in list(stage.Traverse()):
            if prim.GetTypeName() == "DomeLight":
                prim.SetActive(False)

    folder = library / "wind_screen_refined"
    source = Usd.Stage.Open(str(library / "wind_shield_mesh/asset.usd"))
    source.GetRootLayer().Export(str(folder / "asset.usd"))
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if prim.IsA(UsdGeom.Boundable):
            UsdGeom.Imageable(prim).MakeInvisible()
    stage.RemovePrim("/Model/Visual")
    visual = UsdGeom.Xform.Define(stage, "/Model/Visual").GetPrim()
    visual.GetReferences().AddReference("visual.usdc")
    for prim in Usd.PrimRange(visual):
        if prim.IsA(UsdGeom.Mesh) and prim.GetParent().GetName() == "Canvas":
            collision(prim, "/Model/panel/Material", mesh=True)
    from scripts.build_assets.household import rounded_ring

    frame = [(0, a, b + 0.095) for a, b, _ in rounded_ring(0.14, 0.09, 0.014, 0)]
    frame.append(frame[0])
    for i, (start, end) in enumerate(zip(frame, frame[1:])):
        capsule(
            stage, f"/Model/FrameCollision/Segment{i}", start, end, 0.0045, "/Model/panel/Material"
        )
    for foot, yy in enumerate((-0.11, 0.11)):
        points = [
            (-0.045, yy, 0.0045),
            (-0.035, yy, 0.0045),
            (-0.014, yy, 0.017),
            (0, yy, 0.04),
            (0.014, yy, 0.017),
            (0.035, yy, 0.0045),
            (0.045, yy, 0.0045),
        ]
        for i in range(len(points) - 1):
            capsule(
                stage,
                f"/Model/FootCollision/Foot{foot}_{i}",
                points[i],
                points[i + 1],
                0.0045,
                "/Model/foot/Material",
            )
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith("/Model/HandleCollision/") and prim.IsA(UsdGeom.Cylinder):
            collision(prim, "/Model/handle/Material")
    data = copy.deepcopy(yaml.safe_load((library / "wind_shield_mesh/parameters.yaml").read_text()))
    data["parameters"]["wind_blocking_boxes_m"] = [
        [[-0.0015, -0.135, 0.005], [0.0015, 0.135, 0.183]]
    ]
    data["parameters"]["half_size"] = [0.05, 0.145, 0.22]
    lights_off(stage)
    stage.GetRootLayer().Save()
    (folder / "parameters.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    (folder / "SOURCE.json").write_text(
        json.dumps(
            {
                "authoring": "scripts/build_assets/dynamic_props.py screen-train-visuals/assemble",
                "source": "Original woven desk screen mesh and contact geometry",
                "units": "m_kg_s",
            },
            indent=2,
        )
        + "\n"
    )

    folder = library / "wind_fan_crosswind"
    shutil.copytree(library / "wind_fan_mesh", folder, dirs_exist_ok=True)
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    yaw = math.atan2(0.52, 0.32)
    UsdGeom.Xformable(stage.GetPrimAtPath("/Model/Visual")).AddOrientOp().Set(
        Gf.Quatf(math.cos(yaw / 2), Gf.Vec3f(0, 0, math.sin(yaw / 2)))
    )
    lights_off(stage)
    stage.GetRootLayer().Save()
    (folder / "SOURCE.json").write_text(
        json.dumps(
            {
                "authoring": "scripts/build_assets/dynamic_props.py screen-train-assemble",
                "source": "Task-local rotated fan; original asset unchanged",
                "yaw_rad": yaw,
                "units": "m_kg_s",
            },
            indent=2,
        )
        + "\n"
    )

    folder = library / "patrol_train_refined"
    source = Usd.Stage.Open(str(library / "patrol_cart_mesh/asset.usd"))
    source.GetRootLayer().Export(str(folder / "asset.usd"))
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if prim.IsA(UsdGeom.Boundable):
            UsdGeom.Imageable(prim).MakeInvisible()
    stage.RemovePrim("/Model/cart/Visual")
    body = UsdGeom.Xform.Define(stage, "/Model/cart/Visual").GetPrim()
    body.GetReferences().AddReference("body_visual.usdc")
    for prim in Usd.PrimRange(body):
        if prim.IsA(UsdGeom.Mesh):
            collision(prim, "/Model/cart/body/Material", mesh=True)
    UsdGeom.Xformable(stage.GetPrimAtPath("/Model/cart")).GetTranslateOp().Set(
        Gf.Vec3d(0.2, 0, 0.883)
    )
    data = yaml.safe_load((library / "patrol_cart_mesh/cart.yaml").read_text())
    data["parameters"]["half_size"] = [0.084, 0.057, 0.115]
    data["parameters"]["parts"][0]["half_size"] = [0.084, 0.057, 0.115]
    (folder / "cart.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    for i, (xx, yy) in enumerate(
        [(-0.035, -0.075), (-0.035, 0.075), (0.035, -0.075), (0.035, 0.075)]
    ):
        root = f"/Model/wheel{i}"
        UsdGeom.Xformable(stage.GetPrimAtPath(root)).GetTranslateOp().Set(
            Gf.Vec3d(0.2 - yy, xx, 0.868)
        )
        stage.RemovePrim(root + "/Visual")
        UsdGeom.Xform.Define(stage, root + "/Visual").GetPrim().GetReferences().AddReference(
            "wheel_visual.usdc"
        )
        geom = UsdGeom.Cylinder.Define(stage, root + "/Tread")
        geom.CreateAxisAttr("Y")
        geom.CreateRadiusAttr(0.018)
        geom.CreateHeightAttr(0.014)
        UsdGeom.Imageable(geom).MakeInvisible()
        collision(geom.GetPrim(), root + "/tire/Material")
        friction = UsdPhysics.MaterialAPI(stage.GetPrimAtPath(root + "/tire/Material"))
        friction.CreateStaticFrictionAttr(0.05)
        friction.CreateDynamicFrictionAttr(0.04)
        friction.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
        friction.GetPrim().CreateAttribute(
            "physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token
        ).Set("min")
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/Model/axle{i}")
        joint.CreateAxisAttr("Y")
        joint.CreateLocalPos0Attr(Gf.Vec3f(xx, yy, -0.015))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        joint.CreateCollisionEnabledAttr(False)
        data = yaml.safe_load((library / "patrol_cart_mesh" / f"wheel{i}.yaml").read_text())
        p = data["parameters"]
        p["half_size"] = [0.018, 0.007, 0.018]
        p["parts"][0]["physics_material"] = dict(static_friction=0.05, dynamic_friction=0.04)
        p["parts"][0].update(
            shape="cylinder",
            half_size=[0.018, 0.018, 0.007],
            orientation_wxyz=[math.sqrt(0.5), math.sqrt(0.5), 0, 0],
        )
        (folder / f"wheel{i}.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    lights_off(stage)
    stage.GetRootLayer().Save()
    (folder / "SOURCE.json").write_text(
        json.dumps(
            {
                "authoring": "scripts/build_assets/dynamic_props.py screen-train-visuals/assemble",
                "source": "Original miniature locomotive; four cylindrical wheels with revolute joints",
                "wheel_radius_m": 0.018,
                "wheel_half_gauge_m": 0.075,
                "units": "m_kg_s",
            },
            indent=2,
        )
        + "\n"
    )


def fan_visuals(repo, library):
    import bpy
    from mathutils import Matrix, Vector

    sys.path.insert(0, str(repo))
    from scripts.build_assets.household import export, lathe, material, mesh

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.context.scene.world = None
    folder = library / "wind_fan_rotating"
    folder.mkdir(exist_ok=True)
    steel = material("Guard steel", (0.45, 0.48, 0.5), metallic=0.8, roughness=0.34)
    blue = material("Fan enamel", (0.06, 0.23, 0.33), metallic=0.2, roughness=0.36)
    ivory = material("Ivory blades", (0.8, 0.77, 0.67), roughness=0.42)
    orange = material("Rotor index blade", (0.83, 0.22, 0.045), roughness=0.42)
    yaw, pitch = math.atan2(0.52, 0.32), 0.24
    rotation = Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(pitch, 4, "Y")
    center = Vector((0, 0, 0.135))

    def face_x(front, radius):
        return 0.025 + 0.009 * (1 - (radius / 0.09) ** 2) if front else -0.027

    cage = []
    radii = (0.012, 0.028, 0.05, 0.072, 0.09)
    for front in (False, True):
        for radius in radii:
            points = [
                (
                    face_x(front, radius),
                    radius * math.cos(i * math.tau / 128),
                    radius * math.sin(i * math.tau / 128),
                )
                for i in range(129)
            ]
            cage.append(tube("GuardWire", points, 0.0014, steel))
        for i in range(20):
            angle = i * math.tau / 20
            points = [
                (face_x(front, radius), radius * math.cos(angle), radius * math.sin(angle))
                for radius in radii
            ]
            cage.append(tube("GuardWire", points, 0.0014, steel))
    rim = lathe(
        "GuardRim",
        [(0.087, -0.029), (0.093, -0.029), (0.093, 0.027), (0.087, 0.027), (0.087, -0.029)],
        steel,
        128,
    )
    rim.rotation_euler[1] = math.pi / 2
    cage.append(rim)
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    for obj in cage:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = cage[0]
    bpy.ops.object.join()
    guard = bpy.context.object
    guard.name = "GuardCage"
    guard.data.remesh_voxel_size = 0.00065
    bpy.ops.object.voxel_remesh()
    smooth = guard.modifiers.new("Wire smoothing", "SMOOTH")
    smooth.factor, smooth.iterations = 0.3, 2
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    decimate = guard.modifiers.new("Guard mesh budget", "DECIMATE")
    decimate.ratio = min(1, 22000 / max(1, len(guard.data.polygons)))
    bpy.ops.object.modifier_apply(modifier=decimate.name)
    for polygon in guard.data.polygons:
        polygon.use_smooth = True

    motor = lathe(
        "MotorCover",
        [
            (0, -0.069),
            (0.015, -0.069),
            (0.026, -0.06),
            (0.028, -0.02),
            (0.023, -0.012),
            (0, -0.012),
        ],
        blue,
        64,
    )
    motor.rotation_euler[1] = math.pi / 2
    bpy.context.view_layer.update()
    for obj in (guard, motor):
        obj.matrix_world = Matrix.Translation(center) @ rotation @ obj.matrix_world.copy()
    mount = rotation @ Vector((-0.048, 0, 0)) + center
    direction = (math.cos(yaw), math.sin(yaw))
    stem = tube(
        "CurvedPedestal",
        [
            (-0.015 * direction[0], -0.015 * direction[1], 0.01),
            (-0.028 * direction[0], -0.028 * direction[1], 0.055),
            (-0.04 * direction[0], -0.04 * direction[1], 0.102),
            tuple(mount),
        ],
        0.0095,
        steel,
    )
    base = lathe(
        "OvalBase",
        [(0, 0), (0.055, 0), (0.066, 0.004), (0.066, 0.009), (0.054, 0.014), (0, 0.014)],
        blue,
        96,
    )
    base.scale.x = 0.78
    base.rotation_euler[2] = yaw
    bpy.context.view_layer.update()
    export([guard, motor, stem, base], folder, "fixed_visual.usdc")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    blades = []
    outline = [
        (0.012, -0.01),
        (0.046, -0.025),
        (0.075, -0.019),
        (0.079, 0.002),
        (0.067, 0.022),
        (0.028, 0.018),
    ]
    for i in range(3):
        angle = i * math.tau / 3
        points = [
            (
                x,
                u * math.cos(angle) - v * math.sin(angle),
                u * math.sin(angle) + v * math.cos(angle),
            )
            for x in (-0.003, 0.003)
            for u, v in outline
        ]
        n = len(outline)
        faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
        faces += [(j, (j + 1) % n, (j + 1) % n + n, j + n) for j in range(n)]
        blades.append(mesh("RotorBlade", points, faces, orange if i == 0 else ivory))
    hub = lathe(
        "RotorHub",
        [(0, -0.008), (0.016, -0.008), (0.019, 0.003), (0.015, 0.015), (0, 0.015)],
        blue,
        64,
    )
    hub.rotation_euler[1] = math.pi / 2
    blades.append(hub)
    bpy.context.view_layer.update()
    for obj in blades:
        obj.matrix_world = rotation @ obj.matrix_world.copy()
    export(blades, folder, "rotor_visual.usdc")


def fan_assemble(repo, library):
    import yaml
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    folder = library / "wind_fan_rotating"
    stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(root)
    fixed = UsdGeom.Xform.Define(stage, "/Model/Fixed").GetPrim()
    fixed.GetReferences().AddReference("fixed_visual.usdc")
    physics = UsdShade.Material.Define(stage, "/Model/PhysicsMaterial")
    UsdPhysics.MaterialAPI.Apply(physics.GetPrim()).CreateStaticFrictionAttr(0.5)
    for prim in Usd.PrimRange(fixed):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
            "none" if prim.GetParent().GetName() == "GuardCage" else "convexHull"
        )
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.001)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(physics, materialPurpose="physics")
    rotor = UsdGeom.Xform.Define(stage, "/Model/rotor")
    rotor.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.135))
    rotor.AddOrientOp().Set(Gf.Quatf(1, Gf.Vec3f(0, 0, 0)))
    UsdGeom.Xform.Define(stage, "/Model/rotor/Visual").GetPrim().GetReferences().AddReference(
        "rotor_visual.usdc"
    )
    yaw, pitch = math.atan2(0.52, 0.32), 0.24
    axis = [math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), -math.sin(pitch)]
    data = dict(
        asset_id="candidate/wind_fan_rotating",
        parameters=dict(
            usd_path="asset.usd",
            half_size=[0.1, 0.115, 0.235],
            contact_target=True,
            parts=[
                dict(
                    name="rotor",
                    collision=False,
                    position=[0, 0, 0.135],
                    half_size=[0.09, 0.09, 0.09],
                )
            ],
            fan_rotor=dict(part_id="rotor", axis=axis, speed_rad_s=18.0),
        ),
    )
    (folder / "parameters.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    (folder / "SOURCE.json").write_text(
        json.dumps(
            dict(
                authoring="scripts/build_assets/dynamic_props.py fan-visuals / fan-assemble",
                source="Original desk fan with welded guard, connected motor mount and visual rotor",
                guard_mesh="Voxel welded and decimated",
                units="m_kg_s",
            ),
            indent=2,
        )
        + "\n"
    )
    stage.GetRootLayer().Save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "visuals",
            "assemble",
            "screen-train-visuals",
            "screen-train-assemble",
            "fan-visuals",
            "fan-assemble",
        ],
    )
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--library",
        type=Path,
        required=True,
        help="Offline workspace for candidate geometry and inputs",
    )
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else None)
    repo = args.repo.resolve()
    if args.library.resolve().is_relative_to(args.repo.resolve() / "assets"):
        parser.error("--library must be an offline workspace outside production assets")
    {
        "visuals": visuals,
        "assemble": assemble,
        "screen-train-visuals": screen_train_visuals,
        "screen-train-assemble": screen_train_assemble,
        "fan-visuals": fan_visuals,
        "fan-assemble": fan_assemble,
    }[args.stage](repo, args.library.resolve())


if __name__ == "__main__":
    main()
