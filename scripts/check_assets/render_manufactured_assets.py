"""Render five appearance examples per family from the actual authored USDs."""

import argparse
import json
from pathlib import Path

import bpy
import yaml
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True)
    args = parser.parse_args()
    catalog = yaml.safe_load(
        (ROOT / "assets/catalog/warehouse/manufactured_designs.yaml").read_text()
    )
    family = args.family
    output = ROOT / "outputs/manufactured_assets" / family
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for style, selections in catalog["styles"].items():
        triple = selections[family]
        name = "_".join(triple)
        path = (
            ROOT
            / "assets"
            / catalog["families"][family]["root"]
            / "variants"
            / name
            / "v1/asset.usd"
        )
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.usd_import(filepath=str(path))
        scene = bpy.context.scene
        points = [
            ob.matrix_world @ Vector(c)
            for ob in scene.objects
            if ob.type == "MESH" and not ob.hide_render
            for c in ob.bound_box
        ]
        lo = Vector([min(p[i] for p in points) for i in range(3)])
        hi = Vector([max(p[i] for p in points) for i in range(3)])
        center = (lo + hi) / 2
        size = max(hi - lo)
        scene.world = bpy.data.worlds.new("Studio")
        scene.world.use_nodes = True
        scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.22, 0.25, 0.3, 1)
        scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.5
        for label, offset, power in [("Key", (-1, -1.5, 2.2), 100), ("Fill", (1.5, 0.6, 1.5), 60)]:
            data = bpy.data.lights.new(label, "AREA")
            data.energy = power * size * size
            data.size = size * 1.6
            ob = bpy.data.objects.new(label, data)
            scene.collection.objects.link(ob)
            ob.location = center + Vector(offset) * size
            ob.rotation_euler = (center - ob.location).to_track_quat("-Z", "Y").to_euler()
        cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        scene.collection.objects.link(cam)
        scene.camera = cam
        cam.data.clip_start = max(size * 0.002, 0.0001)
        cam.data.clip_end = max(size * 20, 100)
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = size * 1.38
        cam.location = center + Vector((-1.5, -1.4, 1.35)) * size
        cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 24
        scene.cycles.use_denoising = True
        scene.render.resolution_x, scene.render.resolution_y = 800, 650
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(output / (style + ".png"))
        bpy.ops.render.render(write_still=True)
        rows.append(
            dict(
                style=style,
                design=triple[0],
                texture=triple[1],
                color=triple[2],
                image=f"{family}/{style}.png",
                asset=str(path.relative_to(ROOT)),
            )
        )
        print("RENDERED", family, style, flush=True)
    (output / "examples.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
