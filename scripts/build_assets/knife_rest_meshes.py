"""Make a physical two-rest wooden knife cradle using the existing CC0 wood material."""

import json
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def main():
    root = Path(__file__).resolve().parents[2]
    source = root / "assets/models/containers/utensil_rest/variants/wooden_open_rack/v2/asset.usd"
    dest = root / "assets/models/containers/utensil_rest/variants/knife_flat_cradle/v1"
    dest.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.wm.usd_import(filepath=str(source))
    material = next(
        o.data.materials[0] for o in bpy.data.objects if o.type == "MESH" and o.data.materials
    )
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    blocks = [("base", (0, 0, 0.006), (0.22, 0.08, 0.012))]
    for i, x in enumerate([-0.095, 0.065]):
        blocks.append((f"rest_{i}", (x, 0, 0.0435), (0.012, 0.06, 0.063)))
        for j, y in enumerate([-0.025, 0.025]):
            blocks.append((f"lip_{i}_{j}", (x, y, 0.079), (0.012, 0.008, 0.008)))
    for name, position, size in blocks:
        bpy.ops.mesh.primitive_cube_add(size=2)
        ob = bpy.context.object
        ob.name = "Visual_" + name
        ob.data.transform(
            Matrix.Translation(Vector(position)) @ Matrix.Diagonal((*[v / 2 for v in size], 1))
        )
        ob.data.materials.append(material)
        bpy.context.view_layer.objects.active = ob
        ob.select_set(True)
        bevel = ob.modifiers.new("rounded wood edges", "BEVEL")
        bevel.width = 0.001
        bevel.segments = 3
        bpy.ops.object.modifier_apply(modifier=bevel.name)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project()
        bpy.ops.object.mode_set(mode="OBJECT")
        collision = ob.copy()
        collision.data = ob.data.copy()
        collision.name = "Collision_" + name
        collision.data.materials.clear()
        bpy.context.collection.objects.link(collision)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.wm.usd_export(
        filepath=str(dest / "geometry.usda"),
        selected_objects_only=True,
        export_materials=True,
        export_textures=True,
        relative_paths=True,
        root_prim_path="/Model",
        export_animation=False,
    )
    (dest / "design.json").write_text(
        json.dumps(
            {
                "units": "m",
                "wood_source": "https://polyhaven.com/a/katana_stand_01",
                "wood_author": "Rico Cilliers",
                "wood_license": "CC0-1.0",
                "supports_x_m": [-0.095, 0.065],
                "support_z_m": 0.075,
                "free_handle_grasp_x_m": -0.065,
                "blocks": [{"name": n, "position": p, "size": s} for n, p, s in blocks],
                "changes": "New physical two-rest geometry with original wood texture; flat knife support and lips. No source geometry replaced globally.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
