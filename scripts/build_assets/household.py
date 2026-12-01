"""Build fitted household meshes offline with Blender; assemble physics with USD."""

import argparse
import json
import math
from pathlib import Path


def export_geometry(args):
    from itertools import product

    import yaml
    from pxr import Gf, Usd, UsdGeom

    library = args.library
    stage = Usd.Stage.Open((library / "pancake_spatula/asset.usd").as_posix())
    cache, data = UsdGeom.XformCache(), {}
    for key, part in (("spatula_blade", "blade"), ("spatula_lip", "side_lip")):
        prim = stage.GetPrimAtPath(f"/Model/{part}/geometry")
        if prim.IsA(UsdGeom.Mesh):
            surface = UsdGeom.Mesh(prim)
            points = surface.GetPointsAttr().Get()
            indices, counts = (
                surface.GetFaceVertexIndicesAttr().Get(),
                surface.GetFaceVertexCountsAttr().Get(),
            )
            faces, start = [], 0
            for count in counts:
                faces.append(list(indices[start : start + count]))
                start += count
        else:
            half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
            points = list(product((-half, half), repeat=3))
            faces = [
                [0, 4, 6, 2],
                [1, 3, 7, 5],
                [0, 1, 5, 4],
                [2, 6, 7, 3],
                [0, 2, 3, 1],
                [4, 5, 7, 6],
            ]
        transform = cache.GetLocalToWorldTransform(prim)
        data[key] = {
            "points": [list(transform.Transform(Gf.Vec3d(*p))) for p in points],
            "faces": faces,
        }
    data["maze"] = yaml.safe_load(
        (library / "magnet_maze/parameters.yaml").read_text(encoding="utf-8")
    )["parameters"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data), encoding="utf-8")


def material(name, color, *, roughness=0.45, metallic=0, texture=None, alpha=1):
    import bpy

    result = bpy.data.materials.new(name)
    result.use_nodes = True
    shader = result.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Alpha"].default_value = alpha
    if texture:
        image = result.node_tree.nodes.new("ShaderNodeTexImage")
        image.image = bpy.data.images.load(str(texture), check_existing=True)
        result.node_tree.links.new(image.outputs["Color"], shader.inputs["Base Color"])
    return result


def mesh(name, points, faces, finish):
    import bmesh
    import bpy

    data = bpy.data.meshes.new(name)
    data.from_pydata(points, [], faces)
    data.update()
    bm = bmesh.new()
    bm.from_mesh(data)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(data)
    bm.free()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(finish)
    uv = data.uv_layers.new(name="UVMap")
    for loop in data.loops:
        p = data.vertices[loop.vertex_index].co
        uv.data[loop.index].uv = (p.x * 5 + 0.5, p.y * 5 + 0.5)
    for polygon in data.polygons:
        polygon.use_smooth = True
    return obj


def lathe(name, profile, finish, count=96):
    points = [
        (r * math.cos(2 * math.pi * i / count), r * math.sin(2 * math.pi * i / count), z)
        for r, z in profile
        for i in range(count)
    ]
    faces = [
        (
            j * count + i,
            j * count + (i + 1) % count,
            ((j + 1) % len(profile)) * count + (i + 1) % count,
            ((j + 1) % len(profile)) * count + i,
        )
        for j in range(len(profile))
        for i in range(count)
    ]
    result = mesh(name, points, faces, finish)
    for polygon in result.data.polygons:
        levels = [result.data.vertices[i].co.z for i in polygon.vertices]
        polygon.use_smooth = max(levels) - min(levels) > 1e-7
    return result


def bevel(obj, width, segments=3):
    import bpy

    bpy.context.view_layer.objects.active = obj
    modifier = obj.modifiers.new("Manufactured edge", "BEVEL")
    modifier.width, modifier.segments = width, segments
    bpy.ops.object.modifier_apply(modifier=modifier.name)


def box(name, half, position, finish, radius=0):
    import bpy

    bpy.ops.mesh.primitive_cube_add(size=2, location=position)
    obj = bpy.context.object
    obj.name = name
    obj.scale = half
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(finish)
    if radius:
        bevel(obj, radius)
    return obj


def export(objects, folder, filename="visual.usdc"):
    import bpy

    folder.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.ops.wm.usd_export(
        filepath=str(folder / filename),
        selected_objects_only=True,
        export_textures=True,
        export_lights=False,
        export_cameras=False,
        export_animation=False,
        root_prim_path="/Model",
        relative_paths=True,
    )


def rounded_ring(hx, hy, radius, z, segments=12):
    return [
        (cx + radius * math.cos(a), cy + radius * math.sin(a), z)
        for cx, cy, start in (
            (hx - radius, hy - radius, 0),
            (-hx + radius, hy - radius, math.pi / 2),
            (-hx + radius, -hy + radius, math.pi),
            (hx - radius, -hy + radius, 3 * math.pi / 2),
        )
        for a in (start + i * math.pi / (2 * segments) for i in range(segments))
    ]


def bowl(name, finish):
    profiles = [
        (0.0001, 0.0001, 0.00005, 0.008),
        (0.100, 0.080, 0.008, 0.008),
        (0.104, 0.084, 0.010, 0.039),
        (0.109, 0.089, 0.012, 0.044),
        (0.113, 0.093, 0.014, 0.041),
        (0.108, 0.088, 0.012, 0.001),
        (0.0001, 0.0001, 0.00005, 0.001),
    ]
    points = [point for profile in profiles for point in rounded_ring(*profile)]
    n = 48
    faces = [
        (
            j * n + i,
            j * n + (i + 1) % n,
            ((j + 1) % len(profiles)) * n + (i + 1) % n,
            ((j + 1) % len(profiles)) * n + i,
        )
        for j in range(len(profiles))
        for i in range(n)
    ]
    return mesh(name, points, faces, finish)


def fit_generated(args):
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    def load(name):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.usd_import(filepath=str(args.generated / f"{name}_paint/visual.usdc"))
        objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        bpy.ops.object.select_all(action="DESELECT")
        for obj in objects:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = objects[0]
        bpy.ops.object.join()
        obj = bpy.context.object
        for vertex in obj.data.vertices:
            vertex.co = obj.matrix_world @ vertex.co
        obj.matrix_world = Matrix.Identity(4)
        return obj

    def fit(obj, low, high):
        minimum = Vector([min(v.co[i] for v in obj.data.vertices) for i in range(3)])
        maximum = Vector([max(v.co[i] for v in obj.data.vertices) for i in range(3)])
        for vertex in obj.data.vertices:
            vertex.co = Vector(
                [
                    low[i]
                    + (vertex.co[i] - minimum[i]) * (high[i] - low[i]) / (maximum[i] - minimum[i])
                    for i in range(3)
                ]
            )

    figure = load("nodding_figure_mesh")
    for finish in figure.data.materials:
        shader = finish.node_tree.nodes.get("Principled BSDF")
        for key, value in (("Metallic", 0), ("Roughness", 0.5)):
            for link in list(shader.inputs[key].links):
                finish.node_tree.links.remove(link)
            shader.inputs[key].default_value = value
    fit(figure, (-0.045, -0.05, 0), (0.045, 0.05, 0.195))
    pieces = []
    for name, upper in (("Body", False), ("Head", True)):
        part = figure.copy()
        part.data = figure.data.copy()
        bpy.context.collection.objects.link(part)
        bm = bmesh.new()
        bm.from_mesh(part.data)
        bmesh.ops.bisect_plane(
            bm,
            geom=[*bm.verts, *bm.edges, *bm.faces],
            plane_co=(0, 0, 0.10),
            plane_no=(0, 0, 1),
            clear_inner=upper,
            clear_outer=not upper,
        )
        bmesh.ops.holes_fill(bm, edges=[edge for edge in bm.edges if edge.is_boundary])
        bm.to_mesh(part.data)
        bm.free()
        part.name = name
        if upper:
            fit(part, (-0.045, -0.045, 0.035), (0.045, 0.045, 0.125))
            center = Vector((0, 0, 0.08))
            for vertex in part.data.vertices:
                if vertex.co.z > 0.08:
                    fraction = min(1, (vertex.co.z - 0.08) / 0.01)
                    fraction = fraction * fraction * (3 - 2 * fraction)
                    surface = center + (vertex.co - center).normalized() * 0.045
                    vertex.co = vertex.co.lerp(surface, fraction)
        else:
            fit(part, (-0.045, -0.05, -0.07), (0.045, 0.05, 0.035))
        for vertex in part.data.vertices:
            vertex.co = Matrix.Rotation(math.pi / 2, 4, "Z") @ vertex.co
        pieces.append(part)
    for part in pieces:
        export([part], args.output / "nodding_figure_mesh" / part.name.lower())

    pancake = load("pancake_mesh")
    for finish in pancake.data.materials:
        shader = finish.node_tree.nodes.get("Principled BSDF")
        for key, value in (("Metallic", 0), ("Roughness", 0.7)):
            for link in list(shader.inputs[key].links):
                finish.node_tree.links.remove(link)
            shader.inputs[key].default_value = value
    fit(pancake, (-0.045, -0.045, -0.012), (0.045, 0.045, 0.012))
    for vertex in pancake.data.vertices:
        p = vertex.co
        radius = math.hypot(p.x, p.y)
        if radius > 0.045:
            p.x *= 0.045 / radius
            p.y *= 0.045 / radius
            radius = 0.045
        if abs(p.z) > 0.004:
            height = 0.012 - 0.004 * max(0, radius - 0.012) / 0.033
            p.z = math.copysign(height, p.z)
        elif radius > 0.03:
            p.x *= 0.045 / radius
            p.y *= 0.045 / radius
    pancake.data.update()
    groups = {"face0": [], "face1": [], "edge": []}
    for polygon in pancake.data.polygons:
        points = [pancake.data.vertices[i].co for i in polygon.vertices]
        average = sum(p.z for p in points) / len(points)
        name = "face1" if average > 0.006 else "face0" if average < -0.006 else "edge"
        groups[name].append(polygon.index)
    for name, chosen in groups.items():
        part = pancake.copy()
        part.data = pancake.data.copy()
        bpy.context.collection.objects.link(part)
        bm = bmesh.new()
        bm.from_mesh(part.data)
        bm.faces.ensure_lookup_table()
        chosen = set(chosen)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.index not in chosen], context="FACES")
        bm.to_mesh(part.data)
        bm.free()
        part.name = name
        export([part], args.output / "pancake_mesh" / name)


def build_visuals(args):
    import bpy

    data = json.loads(args.spec.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    blue = material("Blue ceramic glaze", (0.12, 0.33, 0.55), roughness=0.25)
    cream = material("Ivory ceramic glaze", (0.85, 0.78, 0.60), roughness=0.28)
    steel = material("Brushed stainless steel", (0.48, 0.51, 0.55), metallic=0.85, roughness=0.32)
    rubber = material("Molded elastomer", (0.035, 0.045, 0.055), roughness=0.72)
    wood = material(
        "Walnut",
        (0.55, 0.43, 0.28),
        roughness=0.65,
        texture=args.repo / "assets/shared/textures/endgrain.png",
    )
    for name, finish in (("search_cup_blue", blue), ("search_cup_ivory", cream)):
        profile = [
            (0.051, 0),
            (0.0515, 0.002),
            (0.050, 0.014),
            (0.029, 0.091),
            (0.028, 0.098),
            (0.025, 0.101),
            (0.0001, 0.101),
            (0.0001, 0.095),
            (0.023, 0.095),
            (0.024, 0.090),
            (0.0455, 0.014),
            (0.0465, 0.002),
            (0.047, 0),
        ]
        obj = lathe("Inverted ceramic tumbler", profile, finish)
        export([obj], args.output / name)
    receiver = bowl("Enamel receiving tray", cream)
    export([receiver], args.output / "search_receiver_mesh")
    turnbase = lathe(
        "Motor housing",
        [
            (0.0001, -0.035),
            (0.14, -0.035),
            (0.157, -0.030),
            (0.164, -0.022),
            (0.164, -0.009),
            (0.160, -0.006),
            (0.0001, -0.006),
        ],
        rubber,
    )
    turntop = lathe(
        "Turntable",
        [
            (0.0001, -0.012),
            (0.164, -0.012),
            (0.170, -0.008),
            (0.170, 0.009),
            (0.168, 0.012),
            (0.0001, 0.012),
        ],
        steel,
    )
    turnbase.name, turntop.name = "Base", "Platform"
    export([turnbase], args.output / "search_turntable_mesh" / "base")
    export([turntop], args.output / "search_turntable_mesh" / "platform")
    rest = box("Silicone utensil mat", (0.065, 0.065, 0.002), (0, 0, 0.002), rubber, 0.001)
    export([rest], args.output / "utensil_rest_mesh")
    plate = lathe(
        "Serving plate",
        [
            (0.0001, 0.004),
            (0.060, 0.004),
            (0.077, 0.006),
            (0.090, 0.014),
            (0.094, 0.013),
            (0.093, 0.009),
            (0.070, 0.001),
            (0.040, 0.001),
            (0.0001, 0.002),
        ],
        cream,
    )
    export([plate], args.output / "serving_plate_mesh")
    griddle = lathe(
        "Nonstick hotplate",
        [(0.0001, 0), (0.094, 0), (0.1, 0.003), (0.1, 0.013), (0.098, 0.016), (0.0001, 0.016)],
        rubber,
    )
    guard = box("Rounded back guard", (0.006, 0.07, 0.014), (0.1, 0, 0.014), rubber, 0.001)
    export([griddle, guard], args.output / "pancake_griddle_mesh")
    blade = mesh(
        "Continuous folded steel blade",
        data["spatula_blade"]["points"],
        data["spatula_blade"]["faces"],
        steel,
    )
    bevel(blade, 0.0001, 2)
    lip = mesh("Folded edge", data["spatula_lip"]["points"], data["spatula_lip"]["faces"], steel)
    bevel(lip, 0.0003, 2)
    grip = lathe(
        "Ergonomic grip",
        [
            (0.0001, -0.075),
            (0.011, -0.075),
            (0.017, -0.061),
            (0.018, -0.032),
            (0.016, 0.02),
            (0.011, 0.045),
            (0.0001, 0.045),
        ],
        rubber,
    )
    grip.rotation_euler[1] = math.pi / 2
    grip.location = (-0.065, 0, 0.065)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = grip
    grip.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for vertex in grip.data.vertices:
        vertex.co.z = 0.065 + (vertex.co.z - 0.065) * 0.6
        vertex.co.y = max(-0.013, min(0.013, vertex.co.y))
    grip.data.update()
    neck_points = []
    for x, z in ((-0.035, 0.065), (-0.020, 0.055), (-0.008, 0.035), (0.006, 0.010), (0.018, 0.005)):
        neck_points.extend(
            [
                (x, -0.008, z - 0.002),
                (x, 0.008, z - 0.002),
                (x, 0.008, z + 0.002),
                (x, -0.008, z + 0.002),
            ]
        )
    neck_faces = [
        (4 * i + j, 4 * i + (j + 1) % 4, 4 * (i + 1) + (j + 1) % 4, 4 * (i + 1) + j)
        for i in range(4)
        for j in range(4)
    ] + [(3, 2, 1, 0), (16, 17, 18, 19)]
    neck = mesh("Bent steel neck", neck_points, neck_faces, steel)
    bevel(neck, 0.0005, 2)
    export([blade, lip, grip, neck], args.output / "pancake_spatula_mesh")
    magnet = lathe(
        "Magnetic pole and hand grip",
        [
            (0.0001, -0.025),
            (0.016, -0.025),
            (0.018, -0.022),
            (0.018, -0.004),
            (0.014, 0),
            (0.012, 0.004),
            (0.012, 0.067),
            (0.010, 0.075),
            (0.0001, 0.075),
        ],
        rubber,
    )
    collar = lathe(
        "Steel pole cap",
        [
            (0.0001, -0.0251),
            (0.016, -0.0251),
            (0.018, -0.022),
            (0.018, -0.011),
            (0.0175, -0.011),
            (0.0175, -0.022),
            (0.0001, -0.0246),
        ],
        steel,
    )
    export([magnet, collar], args.output / "magnet_wand_mesh")
    parts = []
    for p in data["maze"]["parts"]:
        if p["name"] == "cover" or p["name"].startswith("lid_"):
            continue
        parts.append(box(p["name"], p["half_size"], p["position"], wood))
    board = parts[0]
    for part in parts[1:]:
        bpy.context.view_layer.objects.active = board
        modifier = board.modifiers.new("Routed continuous board", "BOOLEAN")
        modifier.operation = "UNION"
        modifier.solver = "EXACT"
        modifier.object = part
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        part.hide_set(True)
    bevel(board, 0.0004, 2)
    cover = box(
        "Acrylic cover",
        (0.22, 0.2, 0.002),
        (0.02, 0, 0.102),
        material("Clear acrylic", (0.9, 0.95, 1), roughness=0.10, alpha=0.12),
        0.0005,
    )
    goal = lathe(
        "Green exit marker",
        [(0.0001, 0.0401), (0.026, 0.0401), (0.026, 0.0403), (0.0001, 0.0403)],
        material("Exit green", (0.08, 0.40, 0.16), roughness=0.65),
    )
    goal.location = (0.17, -0.12, 0)
    export([board, cover, goal], args.output / "magnet_maze_mesh")
    red = material("Molded red helmet", (0.65, 0.065, 0.035), roughness=0.34)
    profile = []
    for i in range(25):
        angle = math.radians(80) * i / 24
        profile.append((max(0.0001, 0.055 * math.sin(angle)), 0.03 + 0.055 * math.cos(angle)))
    for i in reversed(range(25)):
        angle = math.radians(80) * i / 24
        profile.append((max(0.0001, 0.049 * math.sin(angle)), 0.03 + 0.049 * math.cos(angle)))
    shell = lathe("Hollow hard-hat shell", profile, red)
    points = []
    for i in range(25):
        x = -0.035 + 0.07 * i / 24
        z = 0.03 + math.sqrt(0.055**2 - x * x)
        points.extend(
            [
                (x, -0.006, z - 0.001),
                (x, 0.006, z - 0.001),
                (x, 0.006, z + 0.012),
                (x, -0.006, z + 0.012),
            ]
        )
    faces = [
        (4 * i + j, 4 * i + (j + 1) % 4, 4 * (i + 1) + (j + 1) % 4, 4 * (i + 1) + j)
        for i in range(24)
        for j in range(4)
    ]
    faces += [(3, 2, 1, 0), (96, 97, 98, 99)]
    ridge = mesh("Molded crown reinforcement", points, faces, red)
    bevel(ridge, 0.001, 3)
    export([shell, ridge], args.output / "nodding_helmet_mesh")
    fit_generated(args)


def assemble(args):
    import copy
    import shutil

    import numpy as np
    import yaml
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    from scipy.spatial import ConvexHull, HalfspaceIntersection

    from rbench.env.scene.scene_types import EntitySpec
    from scripts.build_assets.geometry import author

    library = args.library

    def original(name):
        return yaml.safe_load((library / name / "parameters.yaml").read_text())["parameters"]

    def finish(name, parameters, stage, source):
        parameters = {**parameters, "usd_path": "asset.usd"}
        (library / name / "parameters.yaml").write_text(
            yaml.safe_dump(
                {
                    "asset_id": "template/hinge" if "axis" in parameters else "template/compound",
                    "parameters": parameters,
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        provenance = {
            "source": source,
            "authoring": "scripts/build_assets/household.py",
            "units": "m_kg_s",
            "visual": "fitted mesh with separate physical collision geometry",
        }
        if args.generated:
            for label, file in (
                ("shape", args.generated / f"{name}_shape/shape.json"),
                ("paint", args.generated / f"{name}_paint/generation.json"),
            ):
                if file.exists():
                    data = json.loads(file.read_text(encoding="utf-8"))
                    data["reference"] = "reference.png"
                    data.pop("input_mesh", None)
                    provenance[label] = data
            if "shape" in provenance:
                provenance["upstream"] = "Tencent-Hunyuan/Hunyuan3D-2.1@82920d6"
                provenance["license_file"] = "../HUNYUAN3D_LICENSE.txt"
                provenance["shape_bounds"] = "Generator coordinates before fitting to metres"
        (library / name / "SOURCE.json").write_text(
            json.dumps(provenance, indent=2),
            encoding="utf-8",
        )
        stage.GetRootLayer().Save()

    def start(name, parameters, *, old=None, role="static"):
        target = library / name
        target.mkdir(exist_ok=True)
        shutil.copytree(args.visuals / name, target, dirs_exist_ok=True)
        if old:
            layer = Sdf.Layer.FindOrOpen((library / old / "asset.usd").as_posix())
            layer.Export((target / "asset.usd").as_posix())
            stage = Usd.Stage.Open((target / "asset.usd").as_posix())
            for prim in stage.Traverse():
                if prim.IsA(UsdGeom.Boundable):
                    UsdGeom.Imageable(prim).MakeInvisible()
        else:
            stage = author(
                target / "asset.usd",
                EntitySpec(name, role, "template/compound", (0, 0, 0), parameters),
                "compound",
            )
            for prim in stage.Traverse():
                if prim.IsA(UsdGeom.Boundable):
                    UsdGeom.Imageable(prim).MakeInvisible()
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        return stage

    def reference(stage, path, file):
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        prim.GetReferences().AddReference(file)
        return prim

    def disable(stage, path):
        prim = stage.GetPrimAtPath(path)
        if prim and prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)

    def collider(stage, path, points, *, material_path=None):
        points = np.asarray(points)
        hull = ConvexHull(points)
        faces = []
        for face, equation in zip(hull.simplices, hull.equations):
            face = list(face)
            if (
                np.dot(
                    np.cross(points[face[1]] - points[face[0]], points[face[2]] - points[face[0]]),
                    equation[:3],
                )
                < 0
            ):
                face.reverse()
            faces.extend(int(index) for index in face)
        shape = UsdGeom.Mesh.Define(stage, path)
        shape.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        shape.CreateFaceVertexCountsAttr([3] * len(hull.simplices))
        shape.CreateFaceVertexIndicesAttr(faces)
        shape.CreateSubdivisionSchemeAttr("none")
        UsdGeom.Imageable(shape).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("convexHull")
        shape.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        for key, value in (("contactOffset", 0.001), ("restOffset", 0)):
            shape.GetPrim().CreateAttribute(
                "physxCollision:" + key, Sdf.ValueTypeNames.Float, custom=False
            ).Set(value)
        if material_path:
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(
                UsdShade.Material(stage.GetPrimAtPath(material_path)), materialPurpose="physics"
            )

    def part(name, half, position=(0, 0, 0), **kwargs):
        return dict(
            name=name,
            half_size=list(half),
            position=list(position),
            color=[0.5, 0.5, 0.5],
            **kwargs,
        )

    for name in ("search_cup_blue", "search_cup_ivory"):
        p = dict(
            half_size=[0.052, 0.052, 0.0505],
            mass_kg=0.1,
            grasp_local_offset_m=[0, 0, 0.115],
            thin_attachment_radius_m=0.008,
            parts=[part("shell", (0.052, 0.052, 0.101))],
        )
        stage = start(name, p, role="movable")
        levels = [
            (0, 0.051, 0.047),
            (0.002, 0.0515, 0.0465),
            (0.014, 0.050, 0.0455),
            (0.09, 0.0291, 0.024),
            (0.095, 0.0285, 0.023),
        ]
        stops, levels = levels, []
        for low, high in zip(stops, stops[1:]):
            count = math.ceil((high[0] - low[0]) / 0.009)
            levels.extend(
                tuple(a + (b - a) * i / count for a, b in zip(low, high)) for i in range(count)
            )
        levels.append(stops[-1])
        sectors = 16
        for band, (low, high) in enumerate(zip(levels, levels[1:])):
            for i in range(sectors):
                points = [
                    (r * math.cos(a), r * math.sin(a), z)
                    for z, outer, inner in (low, high)
                    for r in (outer, inner)
                    for a in (2 * math.pi * i / sectors, 2 * math.pi * (i + 1) / sectors)
                ]
                collider(
                    stage,
                    f"/Model/shell/wall_{band}_{i}",
                    points,
                    material_path="/Model/shell/Material",
                )
        points = [
            (0.0285 * math.cos(a), 0.0285 * math.sin(a), z)
            for z in (0.095, 0.101)
            for a in (2 * math.pi * i / 48 for i in range(48))
        ]
        collider(stage, "/Model/shell/base", points, material_path="/Model/shell/Material")
        reference(stage, "/Model/Visual", "visual.usdc")
        finish(
            name,
            p,
            stage,
            "Original lathed ceramic tumbler, inverted, open mouth and closed base; Apache-2.0",
        )

    for name, old in (
        ("search_receiver_mesh", "patrol_recovery"),
        ("serving_plate_mesh", "search_pad"),
    ):
        p = copy.deepcopy(original(old))
        p["half_size"] = (
            [0.113, 0.093, 0.022] if name.startswith("search_receiver") else [0.094, 0.094, 0.007]
        )
        if name.startswith("search_receiver"):
            p["interior_half_size"] = [0.1, 0.08, 0.036]
        p["parts"] = [part("shell", p["half_size"], collision=False)]
        p["contact_target"] = True
        stage = start(name, p)
        visual = reference(stage, "/Model/Visual", "visual.usdc")
        physics = UsdShade.Material.Define(stage, "/Model/PhysicsMaterial")
        contact = UsdPhysics.MaterialAPI.Apply(physics.GetPrim())
        contact.CreateStaticFrictionAttr(1.0)
        contact.CreateDynamicFrictionAttr(1.0)
        contact.CreateRestitutionAttr(0)
        for prim in Usd.PrimRange(visual):
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(physics, materialPurpose="physics")
        finish(name, p, stage, "Original continuous hollow serving ware mesh; Apache-2.0")

    for name, old in (
        ("utensil_rest_mesh", "search_pad"),
        ("pancake_griddle_mesh", "pancake_hotplate"),
        ("magnet_maze_mesh", "magnet_maze"),
    ):
        p = copy.deepcopy(original(old))
        stage = start(name, p, old=old)
        reference(stage, "/Model/Visual", "visual.usdc")
        if name == "magnet_maze_mesh":
            (library / name / "rbench_clear_acrylic.mdl").write_text(
                "mdl 1.4;\nimport ::df::*;\n"
                "export material rbench_clear_acrylic() = material(\n"
                "    thin_walled: true,\n"
                "    ior: color(1.49),\n"
                "    surface: material_surface(scattering: df::specular_bsdf(\n"
                "        tint: color(0.995), mode: df::scatter_reflect_transmit)));\n",
                encoding="utf-8",
            )
            material_path = "/Model/Visual/_materials/Clear_acrylic"
            glass = UsdShade.Material(stage.GetPrimAtPath(material_path))
            shader = UsdShade.Shader.Define(stage, material_path + "/Transmission")
            shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
            shader.SetSourceAsset(Sdf.AssetPath("rbench_clear_acrylic.mdl"), "mdl")
            shader.SetSourceAssetSubIdentifier("rbench_clear_acrylic", "mdl")
            for output in (
                glass.CreateSurfaceOutput("mdl"),
                glass.CreateVolumeOutput("mdl"),
                glass.CreateDisplacementOutput("mdl"),
            ):
                output.ConnectToSource(shader.ConnectableAPI(), "out")
            for prim in stage.Traverse():
                if prim.IsA(UsdGeom.Mesh) and "Acrylic_cover" in str(prim.GetPath()):
                    # Clear sheets must not cast the legacy RTX opaque shadow.
                    prim.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(
                        True
                    )
        finish(
            name,
            p,
            stage,
            f"Task-owned finish and manufactured mesh over {old}; existing collision topology retained",
        )

    name = "search_turntable_mesh"
    p = copy.deepcopy(original("search_turntable"))
    stage = start(name, p, old="search_turntable")
    disable(stage, "/Model/moving/platform/geometry")
    points = [
        (0.17 * math.cos(a), 0.17 * math.sin(a), z)
        for z in (-0.012, 0.012)
        for a in (2 * math.pi * i / 64 for i in range(64))
    ]
    collider(
        stage,
        "/Model/moving/platform/round_collision",
        points,
        material_path="/Model/moving/platform/Material",
    )
    reference(stage, "/Model/fixed/Visual", "base/visual.usdc")
    reference(stage, "/Model/moving/Visual", "platform/visual.usdc")
    finish(
        name,
        p,
        stage,
        "Original motorized round turntable mesh; existing hinge and torque control retained",
    )

    name = "nodding_figure_mesh"
    p = copy.deepcopy(original("nodding_head"))
    stage = start(name, p, old="nodding_head")
    body = reference(stage, "/Model/fixed/Visual", "body/visual.usdc")
    cache = UsdGeom.XformCache()
    points = [
        cache.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(q))
        for prim in Usd.PrimRange(body)
        if prim.IsA(UsdGeom.Mesh)
        for q in UsdGeom.Mesh(prim).GetPointsAttr().Get()
    ]
    vertices = np.asarray(points)
    original_hull = ConvexHull(vertices)
    normals = np.array([sign * np.eye(3)[axis] for axis in range(3) for sign in (-1, 1)])
    planes = np.c_[normals, -(vertices @ normals.T).max(axis=0)]
    # A bounded outer hull covers the body without passing thousands of vertices
    # to PhysX and the planner. Refinement adds the most violated support plane.
    for iteration in range(122):
        points = HalfspaceIntersection(planes, vertices.mean(axis=0)).intersections
        gaps = points @ original_hull.equations[:, :3].T + original_hull.equations[:, 3]
        corner, face = np.unravel_index(np.argmax(gaps), gaps.shape)
        if gaps[corner, face] < 0.0005 or iteration == 121:
            break
        planes = np.vstack((planes, original_hull.equations[face]))
    collider(stage, "/Model/fixed/body_collision", points)
    p["fixed_parts"][0].update(
        half_size=[0.05, 0.045, 0.0525], position=[0, 0, -0.0175], collision=True
    )
    reference(stage, "/Model/moving/Visual", "head/visual.usdc")
    finish(
        name,
        p,
        stage,
        "Hunyuan3D-2.1 Shape and Paint, fitted articulated body and head; upper skull fitted to the 45 mm bearing sphere",
    )

    name = "nodding_helmet_mesh"
    p = dict(
        half_size=[0.060, 0.060, 0.1],
        mass_kg=0.055,
        inner_radius_m=0.049,
        crown_center_offset_m=0.03,
        grasp_local_offset_m=[0, 0, 0.128],
        thin_attachment_radius_m=0.008,
        parts=[part("shell", (0.06, 0.06, 0.1))],
    )
    stage = start(name, p, role="movable")
    for j in range(8):
        for i in range(32):
            points = []
            for radius in (0.049, 0.055):
                for theta in (math.radians(80) * j / 8, math.radians(80) * (j + 1) / 8):
                    for phi in (2 * math.pi * i / 32, 2 * math.pi * (i + 1) / 32):
                        points.append(
                            (
                                max(1e-6, radius * math.sin(theta)) * math.cos(phi),
                                max(1e-6, radius * math.sin(theta)) * math.sin(phi),
                                0.03 + radius * math.cos(theta),
                            )
                        )
            collider(
                stage, f"/Model/shell/hull_{j}_{i}", points, material_path="/Model/shell/Material"
            )
    for i in range(24):
        points = []
        for x in (-0.035 + 0.07 * i / 24, -0.035 + 0.07 * (i + 1) / 24):
            z = 0.03 + math.sqrt(0.055**2 - x * x)
            points.extend((x, y, z + dz) for y in (-0.006, 0.006) for dz in (-0.001, 0.012))
        collider(stage, f"/Model/shell/ridge_{i}", points, material_path="/Model/shell/Material")
    reference(stage, "/Model/Visual", "visual.usdc")
    finish(
        name,
        p,
        stage,
        "Original open molded shell with integral crown rib; 49 mm cavity around a 45 mm head, no hidden handle or enlarged support",
    )

    for name, old in (
        ("magnet_wand_mesh", "magnet_wand"),
        ("pancake_spatula_mesh", "pancake_spatula"),
    ):
        p = copy.deepcopy(original(old))
        stage = start(name, p, old=old)
        reference(stage, "/Model/Visual", "visual.usdc")
        for key in ("handle", "grip"):
            disable(stage, f"/Model/{key}/geometry")
        cache = UsdGeom.XformCache()
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/Model/Visual")):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            identity = prim.GetName().lower()
            if name == "magnet_wand_mesh" and "magnetic" in identity:
                points = [
                    cache.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(q))
                    for q in UsdGeom.Mesh(prim).GetPointsAttr().Get()
                ]
                points = [list(q) for q in points if q[2] >= -0.00001]
                collider(
                    stage,
                    "/Model/HandleCollisions/handle",
                    points,
                    material_path="/Model/handle/Material",
                )
            elif name == "pancake_spatula_mesh" and ("ergonomic" in identity or "bent" in identity):
                points = [
                    list(cache.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(q)))
                    for q in UsdGeom.Mesh(prim).GetPointsAttr().Get()
                ]
                collider(
                    stage,
                    "/Model/HandleCollisions/" + identity,
                    points,
                    material_path="/Model/grip/Material",
                )
        if name == "pancake_spatula_mesh":
            p["grasp_local_offset_m"] = [-0.08, 0, 0.09]
            p["half_size"][2] = 0.08
            material_mass = 0.0
            first_moment = np.zeros(3)
            for prim in stage.Traverse():
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                    continue
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                vertices = np.asarray(
                    [
                        cache.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(q))
                        for q in UsdGeom.Mesh(prim).GetPointsAttr().Get()
                    ]
                )
                origin = vertices.mean(axis=0)
                density = 1100 if "ergonomic_grip" in str(prim.GetPath()).lower() else 7800
                for face in ConvexHull(vertices).simplices:
                    mass = abs(np.linalg.det(vertices[face] - origin)) / 6 * density
                    material_mass += mass
                    first_moment += mass * (vertices[face].sum(axis=0) + origin) / 4
            center = first_moment / material_mass
            UsdPhysics.MassAPI(stage.GetPrimAtPath("/Model")).CreateCenterOfMassAttr(
                Gf.Vec3f(*center)
            )
        finish(
            name,
            p,
            stage,
            f"Original manufactured tool mesh over {old}; working end and mass retained; grasp annotation follows the manufactured grip",
        )
        if name == "pancake_spatula_mesh":
            source = library / name / "SOURCE.json"
            provenance = json.loads(source.read_text(encoding="utf-8"))
            provenance["mass_distribution"] = {
                "steel_density_kg_m3": 7800,
                "polymer_density_kg_m3": 1100,
                "total_mass_kg": p["mass_kg"],
                "center_of_mass_m": center.tolist(),
                "method": "Convex collider volumes, material-weighted centroid; total mass retained",
            }
            source.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    name = "pancake_mesh"
    p = copy.deepcopy(original("pancake"))
    p["parts"] = [
        p["parts"][0],
        part("face0", (0.045, 0.045, 0.012), collision=False),
        part("face1", (0.045, 0.045, 0.012), collision=False),
    ]
    stage = start(name, p, old="pancake")
    for face in ("face0", "face1"):
        UsdGeom.Xformable(stage.GetPrimAtPath("/Model/" + face)).ClearXformOpOrder()
        visual = reference(stage, "/Model/" + face + "/Visual", face + "/visual.usdc")
        for prim in Usd.PrimRange(visual):
            if not prim.IsA(UsdShade.Shader):
                continue
            shader = UsdShade.Shader(prim)
            color = shader.GetInput("diffuseColor")
            if color and color.HasConnectedSource():
                source = UsdShade.Shader(color.GetConnectedSource()[0].GetPrim())
                if source.GetIdAttr().Get() == "UsdUVTexture":
                    source.GetPrim().CreateAttribute(
                        "rbench:colorReference", Sdf.ValueTypeNames.Color3f
                    ).Set(Gf.Vec3f(0.9, 0.73, 0.38))
                    source.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1))
    reference(stage, "/Model/EdgeVisual", "edge/visual.usdc")
    finish(
        name,
        p,
        stage,
        "Hunyuan3D-2.1 Shape and Paint, fitted to existing double-bevel collision envelope; separate temperature-tinted faces",
    )

    for name, old, color, metallic, roughness in (
        ("search_ball_rubber", "search_ball", (0.95, 0.75, 0.12), 0, 0.72),
        ("magnet_ball_steel", "magnet_ball", (0.55, 0.57, 0.60), 1, 0.22),
    ):
        target = library / name
        target.mkdir(exist_ok=True)
        Sdf.Layer.FindOrOpen((library / old / "asset.usd").as_posix()).Export(
            (target / "asset.usd").as_posix()
        )
        stage = Usd.Stage.Open((target / "asset.usd").as_posix())
        for prim in stage.Traverse():
            if (
                prim.IsA(UsdShade.Shader)
                and UsdShade.Shader(prim).GetIdAttr().Get() == "UsdPreviewSurface"
            ):
                shader = UsdShade.Shader(prim)
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
                shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        finish(
            name,
            original(old),
            stage,
            f"Task-owned surface finish of {old}; analytic sphere, radius, mass and contact properties unchanged",
        )


def main():
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("geometry", "visuals", "assemble"))
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--library",
        type=Path,
        required=True,
        help="Offline workspace for candidate geometry and inputs",
    )
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--visuals", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else None)
    args.repo = args.repo.resolve()
    args.library = args.library.resolve()
    if args.library.is_relative_to(args.repo / "assets"):
        parser.error("--library must be an offline workspace outside production assets")
    if args.stage == "geometry":
        export_geometry(args)
    elif args.stage == "visuals":
        build_visuals(args)
    else:
        assemble(args)


if __name__ == "__main__":
    main()
