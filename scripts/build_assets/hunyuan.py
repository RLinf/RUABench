"""Generate or paint meshes, convert them to USD, and package visual assets."""

import argparse
import json
import os
import sys
from pathlib import Path


def shape(args):
    root, image_path, output = (p.resolve() for p in (args.hunyuan_root, args.image, args.output))
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root / "hy3dshape"))
    import torch
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dshape.postprocessors import DegenerateFaceRemover, FaceReducer, FloaterRemover
    from hy3dshape.rembg import BackgroundRemover
    from PIL import Image

    image = Image.open(image_path).convert("RGBA")
    if args.remove_background or image.getextrema()[3][0] == 255:
        image = BackgroundRemover()(image)
    image.save(output / "reference_cutout.png")
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(str(args.model.resolve()))
    torch.cuda.reset_peak_memory_stats()
    mesh = pipeline(
        image=image,
        num_inference_steps=args.steps,
        octree_resolution=args.resolution,
        generator=torch.Generator(device="cuda").manual_seed(args.seed),
    )[0]
    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    triangles_before = len(mesh.faces)
    mesh = FaceReducer()(mesh, max_facenum=args.max_faces)
    mesh.export(output / "shape.obj")
    mesh.export(output / "shape.glb")
    (output / "shape.json").write_text(
        json.dumps(
            dict(
                generator="Hunyuan3D-2.1 Shape",
                reference=str(image_path),
                seed=args.seed,
                steps=args.steps,
                octree_resolution=args.resolution,
                triangles_before_reduction=triangles_before,
                triangles=len(mesh.faces),
                bounds=mesh.bounds.tolist(),
                watertight=mesh.is_watertight,
                peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


def paint(args):
    root, mesh, image, output = (
        p.resolve() for p in (args.hunyuan_root, args.mesh, args.image, args.output)
    )
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(root)
    sys.path[:0] = [str(root / "hy3dpaint"), str(root)]
    from torchvision_fix import apply_fix

    apply_fix()
    import numpy as np
    import torch
    import trimesh
    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()
    np.random.seed(args.seed)
    config = Hunyuan3DPaintConfig(6, 512)
    config.realesrgan_ckpt_path = str(root / "hy3dpaint/ckpt/RealESRGAN_x4plus.pth")
    config.multiview_cfg_path = str(root / "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml")
    config.custom_pipeline = str(root / "hy3dpaint/hunyuanpaintpbr")
    config.texture_size = args.texture_size
    pipeline = Hunyuan3DPaintPipeline(config)
    pipeline(
        mesh_path=str(mesh),
        image_path=str(image),
        output_mesh_path=str(output / "textured.obj"),
        use_remesh=False,
        save_glb=False,
    )
    before, after = (trimesh.load(p, force="mesh") for p in (mesh, output / "textured.obj"))
    if not np.allclose(before.bounds, after.bounds, atol=1e-5):
        raise ValueError("Paint changed mesh bounds; do not integrate this output")
    (output / "generation.json").write_text(
        json.dumps(
            dict(
                input_mesh=str(mesh),
                reference=str(image),
                seed=args.seed,
                use_remesh=False,
                texture_size=args.texture_size,
                bounds_m=after.bounds.tolist(),
                triangles=len(after.faces),
                peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(),
                blender_loaded="bpy" in sys.modules,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


def usd(args):
    import bpy

    source, target = args.input.resolve(), args.output.resolve()
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if source.suffix.lower() == ".obj":
        bpy.ops.wm.obj_import(filepath=str(source), forward_axis="NEGATIVE_Z", up_axis="Y")
    else:
        bpy.ops.import_scene.gltf(filepath=str(source))
    points = [
        o.matrix_world @ v.co
        for o in bpy.context.scene.objects
        if o.type == "MESH"
        for v in o.data.vertices
    ]
    bounds = [
        [min(p[i] for p in points) for i in range(3)],
        [max(p[i] for p in points) for i in range(3)],
    ]
    bpy.ops.wm.usd_export(
        filepath=str(target),
        export_textures=True,
        export_lights=False,
        export_cameras=False,
        export_animation=False,
        root_prim_path="/Model",
        relative_paths=True,
    )
    target.with_suffix(".json").write_text(
        json.dumps(dict(blender=bpy.app.version_string, bounds_m=bounds), indent=2),
        encoding="utf-8",
    )


def fit(args):
    """Fit generated visual meshes to measured task dimensions, without physics."""
    import math

    import bmesh
    import bpy
    import numpy as np
    from mathutils import Euler, Matrix, Vector

    source, output = args.input.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=str(source))
    bpy.context.view_layer.update()
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    rotation = Euler([math.radians(v) for v in args.rotate_degrees]).to_matrix()
    for obj in meshes:
        matrix = obj.matrix_world.copy()
        for vertex in obj.data.vertices:
            vertex.co = matrix @ vertex.co
        obj.parent = None
        obj.matrix_world = Matrix.Identity(4)
        for plane in args.clip_plane:
            mesh = bmesh.new()
            mesh.from_mesh(obj.data)
            result = bmesh.ops.bisect_plane(
                mesh,
                geom=list(mesh.verts) + list(mesh.edges) + list(mesh.faces),
                plane_no=Vector(plane[:3]),
                plane_co=Vector(plane[3:]),
                dist=1e-6,
                clear_inner=True,
                clear_outer=False,
            )
            edges = [
                edge
                for edge in result["geom_cut"]
                if isinstance(edge, bmesh.types.BMEdge) and edge.is_boundary
            ]
            if edges:
                bmesh.ops.holes_fill(mesh, edges=edges, sides=0)
            mesh.normal_update()
            mesh.to_mesh(obj.data)
            mesh.free()
    for obj in meshes:
        for vertex in obj.data.vertices:
            vertex.co = rotation @ vertex.co
    points = [v.co for obj in meshes for v in obj.data.vertices]
    low = Vector([min(p[i] for p in points) for i in range(3)])
    high = Vector([max(p[i] for p in points) for i in range(3)])
    center = (low + high) / 2
    if args.origin == "bottom":
        center.z = low.z
    for obj in meshes:
        for vertex in obj.data.vertices:
            source_x = vertex.co.x
            vertex.co = Vector(
                [(vertex.co[i] - center[i]) * args.size_m[i] / (high[i] - low[i]) for i in range(3)]
            )
            if args.x_map:
                control = sorted(args.x_map)
                vertex.co.x = float(
                    np.interp(
                        source_x,
                        [point[0] for point in control],
                        [point[1] for point in control],
                    )
                )
            vertex.co += Vector(args.offset)
            if args.floor_rounding and vertex.co.z < args.floor_rounding[0]:
                _, half_x, half_y, radius = args.floor_rounding
                base_x, base_y = half_x - radius, half_y - radius
                x, y = abs(vertex.co.x), abs(vertex.co.y)
                dx, dy = max(x - base_x, 0), max(y - base_y, 0)
                length = math.hypot(dx, dy)
                if length > radius:
                    vertex.co.x = math.copysign(min(x, base_x) + dx * radius / length, vertex.co.x)
                    vertex.co.y = math.copysign(min(y, base_y) + dy * radius / length, vertex.co.y)
        if args.color:
            mat = bpy.data.materials.new("Surface")
            mat.use_nodes = True
            shader = mat.node_tree.nodes.get("Principled BSDF")
            shader.inputs["Base Color"].default_value = (*args.color, 1)
            shader.inputs["Metallic"].default_value = args.metallic
            shader.inputs["Roughness"].default_value = args.roughness
            obj.data.materials.clear()
            obj.data.materials.append(mat)
            for polygon in obj.data.polygons:
                polygon.material_index = 0
        obj.data.update()
        obj.select_set(True)
    bpy.context.view_layer.update()
    bpy.ops.wm.usd_export(
        filepath=str(output / "visual.usdc"),
        selected_objects_only=True,
        root_prim_path="/Model",
        export_textures=True,
        relative_paths=True,
        export_lights=False,
        export_cameras=False,
        export_animation=False,
    )
    (output / "fit.json").write_text(
        json.dumps(
            dict(
                source=str(source),
                size_m=args.size_m,
                origin=args.origin,
                rotate_degrees=args.rotate_degrees,
                clip_planes=args.clip_plane,
                x_control_points=args.x_map,
                offset=args.offset,
                floor_rounding=args.floor_rounding,
                source_bounds=[list(low), list(high)],
                triangles=sum(len(obj.data.polygons) for obj in meshes),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


def package(args):
    import yaml
    from pxr import Usd, UsdGeom, UsdUtils

    source, visual, folder = (p.resolve() for p in (args.parameters, args.visual, args.output))
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if data["asset_id"] != "template/compound":
        raise ValueError(
            "This command supports rigid compound assets; articulated visuals belong to their links"
        )
    parameters = data["parameters"]
    parts = {p["name"]: p for p in parameters["parts"]}
    for name in args.replace_part:
        parts[name]["visible"] = False
    original = source.parent / parameters["usd_path"]
    usd_path, yaml_path = folder / "asset.usd", folder / "parameters.yaml"
    if usd_path.exists() or yaml_path.exists():
        raise FileExistsError("Choose a new asset directory; existing assets are not overwritten")
    folder.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(usd_path.as_posix())
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().GetReferences().AddReference(
        os.path.relpath(original, folder).replace("\\", "/")
    )
    for name in args.replace_part:
        UsdGeom.Imageable(stage.OverridePrim(f"/Model/{name}")).MakeInvisible()
    UsdGeom.Xform.Define(stage, "/Model/refined_visual").GetPrim().GetReferences().AddReference(
        os.path.relpath(visual, folder).replace("\\", "/")
    )
    stage.GetRootLayer().Save()
    _, _, missing = UsdUtils.ComputeAllDependencies(usd_path.as_posix())
    if missing:
        raise FileNotFoundError(missing)
    parameters["usd_path"] = "asset.usd"
    parameters["visual_usd_path"] = os.path.relpath(visual, folder).replace("\\", "/")
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    (folder / "VISUAL.json").write_text(
        json.dumps(
            dict(
                source_parameters=os.path.relpath(source, folder).replace("\\", "/"),
                source_usd=os.path.relpath(original, folder).replace("\\", "/"),
                replaced_parts=args.replace_part,
                physics="Inherited without rebuilding the source USD",
                texture_generator="Hunyuan3D-2.1 Paint",
                license="See Hunyuan3D-2.1 license and source asset terms",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    p = commands.add_parser("shape", help="Generate an actual mesh using Hunyuan3D-2.1 Shape")
    for name in ("hunyuan-root", "model", "image", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--resolution", type=int, default=384)
    p.add_argument("--max-faces", type=int, default=50000)
    p.add_argument("--remove-background", action="store_true")
    p.set_defaults(run=shape)
    p = commands.add_parser("paint", help="Run in the isolated Hunyuan environment")
    for name in ("hunyuan-root", "mesh", "image", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--texture-size", type=int, default=1024)
    p.set_defaults(run=paint)
    p = commands.add_parser(
        "usd", help="Run with Blender --background --python this_file -- usd ..."
    )
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(run=usd)
    p = commands.add_parser("fit", help="Fit generated visual geometry with Blender")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size-m", type=float, nargs=3, required=True)
    p.add_argument("--rotate-degrees", type=float, nargs=3, default=(0, 0, 0))
    p.add_argument("--origin", choices=("center", "bottom"), default="center")
    p.add_argument(
        "--clip-plane",
        type=float,
        nargs=6,
        action="append",
        default=[],
        metavar=("NX", "NY", "NZ", "PX", "PY", "PZ"),
    )
    p.add_argument(
        "--x-map",
        type=float,
        nargs=2,
        action="append",
        default=[],
        metavar=("SOURCE_X", "TARGET_X"),
    )
    p.add_argument("--offset", type=float, nargs=3, default=(0, 0, 0))
    p.add_argument(
        "--floor-rounding", type=float, nargs=4, metavar=("MAX_Z", "HALF_X", "HALF_Y", "RADIUS")
    )
    p.add_argument("--color", type=float, nargs=3)
    p.add_argument("--metallic", type=float, default=0)
    p.add_argument("--roughness", type=float, default=0.45)
    p.set_defaults(run=fit)
    p = commands.add_parser(
        "package", help="Reference source physics and a new visual in a new asset directory"
    )
    p.add_argument("--parameters", type=Path, required=True)
    p.add_argument("--visual", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--replace-part", action="append", required=True)
    p.set_defaults(run=package)
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
