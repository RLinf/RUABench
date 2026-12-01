"""Export selected RoboCasa visual meshes and their original convex colliders.

Run with Blender's Python; then run task45_cutting_assets to add physics/metadata.
No network download or new visual style is introduced by this author script.
"""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy  # Initializes Blender-only modules before importing bmesh.

# isort: off
import bmesh

# isort: on
import numpy as np
from mathutils import Matrix, Quaternion, Vector


def mesh(path, declaration):
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=str(path / declaration.get("file")))
    obj = next(o for o in set(bpy.data.objects) - before if o.type == "MESH")
    quat = Quaternion(tuple(map(float, declaration.get("refquat", "1 0 0 0").split()))).inverted()
    scale = tuple(map(float, declaration.get("scale", "1 1 1").split()))
    transform = quat.to_matrix().to_4x4() @ Matrix.Diagonal((*scale, 1))
    obj.data.transform(transform)
    obj.matrix_world = Matrix.Identity(4)
    return obj


def split(obj, side, material=None):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-7)
    bmesh.ops.bisect_plane(
        bm,
        geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
        dist=1e-7,
        plane_co=Vector((0, 0, 0)),
        plane_no=Vector((1, 0, 0)),
        clear_inner=side == 1,
        clear_outer=side == 0,
    )
    if not bm.verts:
        bm.free()
        bpy.data.objects.remove(obj, do_unlink=True)
        return None
    edges = [e for e in bm.edges if e.is_boundary and all(abs(v.co.x) < 1e-6 for v in e.verts)]
    if edges:
        faces = bmesh.ops.holes_fill(bm, edges=edges, sides=0).get("faces", [])
        if material:
            obj.data.materials.append(material)
            for face in faces:
                face.material_index = len(obj.data.materials) - 1
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(obj.data)
    bm.free()
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else None)
    records = []
    for key, source, size in [
        ("banana", "banana/banana_1", 0.155),
        ("knife", "knife/knife_22", 0.22),
        ("board", "cutting_board/cutting_board_0", 0.285),
        ("apple", "apple/apple_1", 0.075),
    ]:
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)
        path = args.source / source
        xml = ET.parse(path / "model.xml")
        declarations = {e.get("name"): e for e in xml.findall("./asset/mesh")}
        geoms = xml.findall(".//body/geom")
        visual_geom = next(e for e in geoms if e.get("group") == "1" and e.get("mesh"))
        visual = mesh(path, declarations[visual_geom.get("mesh")])
        visual.name = "Visual"
        collisions = []
        for geom in geoms:
            if geom.get("class") == "collision" and geom.get("mesh"):
                ob = mesh(path, declarations[geom.get("mesh")])
                ob.name = f"Collision_{len(collisions)}"
                ob.data.materials.clear()
                collisions.append(ob)
            elif geom.get("group") == "0" and geom.get("type") == "box":
                half = tuple(map(float, geom.get("size").split()))
                position = tuple(map(float, geom.get("pos", "0 0 0").split()))
                bpy.ops.mesh.primitive_cube_add(size=2)
                ob = bpy.context.object
                ob.data.transform(
                    Matrix.Translation(Vector(position)) @ Matrix.Diagonal((*half, 1))
                )
                ob.name = f"Collision_{len(collisions)}"
                collisions.append(ob)
        points = np.array([tuple(v.co) for v in visual.data.vertices])
        center = (points.min(0) + points.max(0)) / 2
        if key == "knife":
            # MJCF long axis Y, thickness Z. Canonical blade lies in X/Z.
            rotation = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
        elif key == "banana":
            values, vectors = np.linalg.eigh(np.cov(points[:, :2].T))
            x = vectors[:, -1]
            if x[0] < 0:
                x = -x
            rotation = np.array([[x[0], x[1], 0], [-x[1], x[0], 0], [0, 0, 1]])
        else:
            rotation = np.eye(3)
        rotated = (points - center) @ rotation.T
        factor = size / max(np.ptp(rotated, axis=0))
        transform = Matrix(rotation.tolist()).to_4x4() @ Matrix.Translation(Vector(-center))
        transform = Matrix.Scale(factor, 4) @ transform
        for ob in [visual, *collisions]:
            ob.data.transform(transform)
        original = [visual, *collisions]
        for side in [0, 1] if key == "banana" else [None]:
            objs = []
            for ob in original:
                copy = ob.copy()
                copy.data = ob.data.copy()
                bpy.context.collection.objects.link(copy)
                copy.name = "Visual" if ob == visual else ob.name
                if side is not None:
                    material = None
                    if ob == visual:
                        material = bpy.data.materials.new("Cut face")
                        material.diffuse_color = (0.82, 0.74, 0.44, 1)
                    copy = split(copy, side, material)
                if copy:
                    objs.append(copy)
            vis = objs[0]
            pts = np.array([tuple(v.co) for v in vis.data.vertices])
            middle = (pts.min(0) + pts.max(0)) / 2
            half = (pts.max(0) - pts.min(0)) / 2
            for ob in objs:
                ob.data.transform(Matrix.Translation(Vector(-middle)))
            name = key + ("_left" if side == 0 else "_right") if side is not None else key
            dest = args.output / name
            dest.mkdir(parents=True, exist_ok=True)
            bpy.ops.object.select_all(action="DESELECT")
            for ob in objs:
                ob.select_set(True)
            bpy.context.view_layer.objects.active = vis
            bpy.ops.wm.usd_export(
                filepath=str(dest / "geometry.usda"),
                selected_objects_only=True,
                export_materials=True,
                export_textures=True,
                relative_paths=True,
                root_prim_path="/Model",
                export_animation=False,
            )
            row = {
                "name": name,
                "source_category": source,
                "half_size": half.tolist(),
                "whole_center_offset_m": middle.tolist(),
                "colliders": len(objs) - 1,
                "scope": "source visual and original convex pieces, banana cut and capped at x=0",
            }
            (dest / "geometry.json").write_text(json.dumps(row, indent=2))
            records.append(row)
            for ob in objs:
                bpy.data.objects.remove(ob, do_unlink=True)
    (args.output / "geometry-index.json").write_text(json.dumps(records, indent=2))
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
