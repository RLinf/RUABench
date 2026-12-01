"""Bake bounded grip refinements; no simulator, task mutation or implicit selection.

Only explicitly listed grip shapes change. Other collision geometry, body/link
paths, joint settings and runtime heuristics remain inherited from the source.
Every generated bundle remains unaccepted. Existing outputs are never replaced.
"""

import argparse
import copy
import html
import itertools
import json
import math
import os
from pathlib import Path

import yaml
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

from scripts.build_assets.package import refresh_dependencies, write_json

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "assets/catalog/parts_mechanisms_refinement_candidates.json"


def beveled_box(half, bevel):
    """Closed convex 24-vertex box; preserve extents and main flat grip faces."""
    if len(half) != 3 or not 0 < bevel < min(half):
        raise ValueError("bevel must be positive and smaller than every half extent")
    points = []
    for axis in range(3):
        for signs in itertools.product((-1, 1), repeat=3):
            points.append(tuple(signs[i] * (half[i] - (i != axis) * bevel) for i in range(3)))
    planes = []
    for count in (1, 2, 3):
        for axes in itertools.combinations(range(3), count):
            for signs in itertools.product((-1, 1), repeat=count):
                normal = Gf.Vec3d(0)
                for axis, sign in zip(axes, signs, strict=True):
                    normal[axis] = sign
                planes.append((normal, sum(half[i] for i in axes) - (count - 1) * bevel))
    counts, indices, uvs = [], [], []
    for normal, offset in planes:
        face = [
            i for i, p in enumerate(points) if abs(Gf.Dot(normal, Gf.Vec3d(*p)) - offset) < 1e-9
        ]
        center = sum((Gf.Vec3d(*points[i]) for i in face), Gf.Vec3d(0)) / len(face)
        unit = normal.GetNormalized()
        reference = Gf.Vec3d(1, 0, 0) if abs(unit[0]) < 0.9 else Gf.Vec3d(0, 1, 0)
        u = Gf.Cross(reference, unit).GetNormalized()
        v = Gf.Cross(unit, u)
        face.sort(
            key=lambda i: math.atan2(
                Gf.Dot(Gf.Vec3d(*points[i]) - center, v), Gf.Dot(Gf.Vec3d(*points[i]) - center, u)
            )
        )
        counts.append(len(face))
        indices.extend(face)
        # Physical 5 mm repeat, face-varying UVs: no zero-width or shared seam UVs.
        uvs.extend(
            (Gf.Dot(Gf.Vec3d(*points[i]), u) / 0.005, Gf.Dot(Gf.Vec3d(*points[i]), v) / 0.005)
            for i in face
        )
    return points, counts, indices, uvs


def roughness(path):
    """Original deterministic satin microfinish; appearance, never friction."""
    image = Image.new("L", (64, 64))
    image.putdata(
        [
            int(145 + 7 * math.sin(2 * math.pi * x / 8) * math.cos(2 * math.pi * y / 16))
            for y in range(64)
            for x in range(64)
        ]
    )
    image.save(path)


def replace_grip(stage, path, half, bevel, texture):
    prim = stage.GetPrimAtPath(path)
    if not prim.IsA(UsdGeom.Cube) or not prim.HasAPI(UsdPhysics.CollisionAPI):
        raise ValueError(f"expected a colliding box grip: {path}")
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        if op.GetOpType() != UsdGeom.XformOp.TypeScale:
            raise ValueError(f"unexpected geometry-local transform: {path}")
    points, counts, indices, uvs = beveled_box(half, bevel)
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.ClearXformOpOrder()
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*[-h for h in half]), Gf.Vec3f(*half)])
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set([Gf.Vec2f(*p) for p in uvs])
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    shader = UsdShade.Shader.Get(stage, material.GetPath().AppendChild("Shader"))
    if not shader:
        raise ValueError(f"expected existing material shader: {material.GetPath()}")
    uv = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("GripUV"))
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("GripRoughness"))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
        tex.ConnectableAPI(), "r"
    )


def build_one(entry, root=ROOT):
    root = Path(root)
    source, output = root / entry["source"], root / entry["output"]
    if output.exists():
        raise FileExistsError(f"refusing to overwrite candidate: {output}")
    manifest = json.loads((source / "asset.json").read_text())
    if (source / "parameters.yaml").exists():
        params = yaml.safe_load((source / "parameters.yaml").read_text())
    else:
        params = {
            "asset_id": manifest["source_asset_id"],
            "parameters": copy.deepcopy(manifest["recipe"]["parameters"]),
        }
    p = params["parameters"]
    part = next(
        x
        for group in ("parts", "moving_parts")
        for x in p.get(group, [])
        if x["name"] == entry["part"]
    )
    owner = "/Model/moving" if "moving_parts" in p else "/Model"
    path = owner + "/" + entry["part"] + "/geometry"
    stage = Usd.Stage.Open(str(source / manifest["usd"]))
    layer = stage.Flatten()
    UsdUtils.ModifyAssetPaths(
        layer, lambda name: os.path.relpath(name, output) if Path(name).is_absolute() else name
    )
    output.mkdir(parents=True)
    layer.Export(str(output / "asset.usd"))
    surface = output.parents[2] / "surfaces/refinement_satin_roughness_v1.png"
    surface.parent.mkdir(exist_ok=True)
    if not surface.exists():
        roughness(surface)
    stage = Usd.Stage.Open(str(output / "asset.usd"))
    replace_grip(stage, path, part["half_size"], entry["bevel_m"], os.path.relpath(surface, output))
    stage.GetRootLayer().Save()
    p["usd_path"] = "asset.usd"
    (output / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    write_json(
        output / "metadata.json",
        {
            "geometry": {
                "frame": "owner local; metres; WXYZ",
                "changed_grip": path,
                "bevel_m": entry["bevel_m"],
                "preserved": "all other shapes, joint paths/settings, full envelope and runtime heuristics",
            },
            "physics": {
                "status": "not_checked",
                "collision": "same beveled convex grip mesh as visual",
                "mass_kg": p.get("mass_kg"),
                "inertia": "source values retained when explicit; otherwise runtime derived; revalidation required",
            },
            "visual": {
                "attributes": {
                    "design": "bounded_chamfer_grip",
                    "texture": "analytic_satin",
                    "color": "inherited",
                },
                "roughness_source": "original analytic 64x64 grayscale tile; 5mm repeat",
                "scope": "grip only; other surfaces not claimed refined",
            },
            "active": {
                "grasp": {
                    "owner": owner,
                    "part": path,
                    "frame": "owner local",
                    "position_m": None,
                    "orientation_wxyz": None,
                    "tolerance_m": None,
                    "consumer": None,
                    "configured_heuristics": {k: v for k, v in p.items() if k.startswith("grasp_")},
                }
            },
            "passive": {
                "limits": "Original task model, e.g. rigid gasket / contact-based bonding; no new physical mechanism is invented"
            },
            "source": entry["source"],
            "license": "Apache-2.0",
            "author_script": "scripts/build_assets/grip_assets.py",
            "acceptance": dict.fromkeys(
                ("collision_overlay", "functions", "robot_video"), "not_checked"
            ),
        },
    )
    write_json(
        output / "asset.json",
        {
            "schema": "rbench.asset.v2",
            "asset_id": "grip_refinement_" + source.parents[2].name + "_" + source.parent.name,
            "category": Path(entry["source"]).parts[2],
            "version": 2,
            "units": "m_kg_s",
            "usd": "asset.usd",
            "parameters": "parameters.yaml",
            "metadata": "metadata.json",
            "files": ["asset.usd", "parameters.yaml", "metadata.json"],
            "provenance": {
                "source": entry["source"],
                "license": "Apache-2.0",
                "author": "scripts/build_assets/grip_assets.py",
            },
            "acceptance": dict.fromkeys(
                ("collision_overlay", "functions", "robot_video"), "not_checked"
            ),
        },
    )
    refresh_dependencies(output / "asset.json")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument(
        "--drawings", type=Path, help="new output folder for CPU-only grip wireframes"
    )
    args = parser.parse_args()
    entries = json.loads(args.plan.read_text())["candidates"]
    if args.drawings:
        drawings(entries, args.drawings)
        return
    # Refuse the entire batch before touching any source/output when rerun.
    if any((ROOT / e["output"]).exists() for e in entries):
        parser.error("candidate output exists; use an explicit new version plan")
    for entry in entries:
        print(build_one(entry))


def drawings(entries, output):
    """Technical SVGs from baked mesh points, not runtime collision evidence."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    links = []
    for entry in entries:
        folder = ROOT / entry["output"]
        meta = json.loads((folder / "metadata.json").read_text())
        stage = Usd.Stage.Open(str(folder / "asset.usd"))
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(meta["geometry"]["changed_grip"]))
        points = mesh.GetPointsAttr().Get()
        counts, indices = (
            mesh.GetFaceVertexCountsAttr().Get(),
            mesh.GetFaceVertexIndicesAttr().Get(),
        )
        edges, offset = set(), 0
        for count in counts:
            face = list(indices[offset : offset + count])
            offset += count
            edges.update(
                tuple(sorted((a, b))) for a, b in zip(face, face[1:] + face[:1], strict=True)
            )
        label = html.escape(entry["task"] + " / " + entry["entity"] + " / " + entry["part"])
        svg = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="320" viewBox="0 0 900 320">',
            '<rect width="900" height="320" fill="white"/>',
            f'<text x="12" y="22" font-size="16">{label}: 1 mm actual grip bevel</text>',
            '<text x="12" y="45" font-size="12">CPU baked-mesh wireframe only; NOT full asset, RTX appearance or runtime collision approval.</text>',
        ]
        max_extent = max(max(abs(p[i]) for p in points) for i in range(3))
        scale = 90 / max_extent
        for view, axes in enumerate(((0, 1), (0, 2), (1, 2))):
            cx, cy = 150 + view * 300, 175
            for a, b in sorted(edges):
                pa, pb = points[a], points[b]
                svg.append(
                    f'<line x1="{cx + pa[axes[0]] * scale:.3f}" y1="{cy - pa[axes[1]] * scale:.3f}" x2="{cx + pb[axes[0]] * scale:.3f}" y2="{cy - pb[axes[1]] * scale:.3f}" stroke="#196884" stroke-width="1"/>'
                )
            dims = [1000 * (max(p[i] for p in points) - min(p[i] for p in points)) for i in axes]
            svg.append(
                f'<text x="{cx - 90}" y="295" font-size="13">{"XYZ"[axes[0]]}{"XYZ"[axes[1]]}: {dims[0]:.1f} x {dims[1]:.1f} mm</text>'
            )
        svg.append("</svg>")
        name = entry["task"] + "-" + entry["entity"] + ".svg"
        (output / name).write_text("\n".join(svg) + "\n")
        links.append(f'<li><a href="{name}">{label}</a></li>')
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Candidate grip drawings</title><h1>Unaccepted grip candidates</h1><p>Geometry only, not full asset acceptance or physics evidence.</p><ul>'
        + "\n".join(links)
        + "</ul>"
    )


if __name__ == "__main__":
    main()
