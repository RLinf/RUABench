"""CPU geometry previews from actual composed USD; not RTX/physics acceptance.

Uses original polygon topology and transforms, with material base color and flat
lighting. Roughness/normal/image textures are NOT shaded. Collision panels show
authored USD shapes, not PhysX cooked geometry. No native simulator imports.
"""

import argparse
import html
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[2]


def topology(prim):
    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        counts, indices = (
            mesh.GetFaceVertexCountsAttr().Get(),
            mesh.GetFaceVertexIndicesAttr().Get(),
        )
        faces, offset = [], 0
        for count in counts:
            faces.append(list(indices[offset : offset + count]))
            offset += count
        return points, faces
    if prim.IsA(UsdGeom.Cube):
        r = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
        return np.array(
            [
                [-r, -r, -r],
                [r, -r, -r],
                [r, r, -r],
                [-r, r, -r],
                [-r, -r, r],
                [r, -r, r],
                [r, r, r],
                [-r, r, r],
            ]
        ), [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    if prim.IsA(UsdGeom.Cylinder):
        shape = UsdGeom.Cylinder(prim)
        radius, height, axis = (
            shape.GetRadiusAttr().Get(),
            shape.GetHeightAttr().Get(),
            shape.GetAxisAttr().Get(),
        )
        points = np.array(
            [
                (radius * math.cos(i * math.tau / 32), radius * math.sin(i * math.tau / 32), z)
                for z in (-height / 2, height / 2)
                for i in range(32)
            ]
        )
        if axis == "X":
            points = points[:, [2, 0, 1]]
        elif axis == "Y":
            points = points[:, [0, 2, 1]]
        return points, [list(reversed(range(32))), list(range(32, 64))] + [
            [i, (i + 1) % 32, (i + 1) % 32 + 32, i + 32] for i in range(32)
        ]
    if prim.IsA(UsdGeom.Sphere):
        radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        points = np.array(
            [
                (
                    radius * math.sin(j * math.pi / 12) * math.cos(i * math.tau / 24),
                    radius * math.sin(j * math.pi / 12) * math.sin(i * math.tau / 24),
                    radius * math.cos(j * math.pi / 12),
                )
                for j in range(13)
                for i in range(24)
            ]
        )
        return points, [
            [j * 24 + i, j * 24 + (i + 1) % 24, (j + 1) * 24 + (i + 1) % 24, (j + 1) * 24 + i]
            for j in range(12)
            for i in range(24)
        ]
    return None


def geometry(path):
    stage = Usd.Stage.Open(str(path))
    cache, records = UsdGeom.XformCache(), []
    for prim in stage.Traverse():
        data = topology(prim)
        if data is None:
            continue
        points, faces = data
        transform = cache.GetLocalToWorldTransform(prim)
        points = np.array([list(transform.Transform(Gf.Vec3d(*p))) for p in points])
        visible = UsdGeom.Imageable(prim).ComputeVisibility() != "invisible"
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        color = (0.55, 0.60, 0.65)
        if material:
            shader = material.ComputeSurfaceSource()[0]
            if shader and shader.GetInput("diffuseColor"):
                value = shader.GetInput("diffuseColor").Get()
                if value is not None:
                    color = tuple(value)
        records.append((points, faces, color, visible, prim.HasAPI(UsdPhysics.CollisionAPI)))
    if not records:
        raise ValueError(f"no supported geometry: {path}")
    return records


def panel(records, camera, bounds, *, collision=False, size=(460, 350)):
    eye = np.array(camera, dtype=float)
    eye /= np.linalg.norm(eye)
    up = np.array([0, 0, 1.0]) if abs(eye[2]) < 0.99 else np.array([0, 1.0, 0])
    right = np.cross(up, eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    basis = np.stack([right, up, eye], axis=1)
    center = (bounds[0] + bounds[1]) / 2
    corners = np.array(
        [
            [x, y, z]
            for x in (bounds[0][0], bounds[1][0])
            for y in (bounds[0][1], bounds[1][1])
            for z in (bounds[0][2], bounds[1][2])
        ]
    )
    ext = (corners - center) @ basis
    span = np.maximum(ext.max(0) - ext.min(0), 1e-6)
    scale = min((size[0] - 48) / span[0], (size[1] - 60) / span[1])
    image = Image.new("RGB", size, (242, 245, 247))
    draw = ImageDraw.Draw(image)
    polys = []
    for points, faces, color, visible, collider in records:
        if not (collider if collision else visible):
            continue
        projected = (points - center) @ basis
        for face in faces:
            p = projected[face]
            normal = np.cross(p[1] - p[0], p[2] - p[0])
            norm = np.linalg.norm(normal)
            if norm < 1e-15:
                continue
            shade = 0.45 + 0.55 * abs(normal[2]) / norm
            rgb = tuple(int(np.clip(c * shade, 0, 1) * 255) for c in color)
            xy = [(size[0] / 2 + q[0] * scale, size[1] / 2 - q[1] * scale) for q in p]
            polys.append((p[:, 2].mean(), xy, rgb))
    for _, xy, rgb in sorted(polys, key=lambda p: p[0]):
        draw.polygon(
            xy,
            fill=(220, 198, 210) if collision else rgb,
            outline=(153, 41, 96) if collision else (65, 72, 78),
        )
    draw.text(
        (12, 12),
        "AUTHORED COLLIDERS (CPU)" if collision else "CPU GEOMETRY / BASE COLOR",
        fill=(20, 25, 30),
    )
    draw.text(
        (12, size[1] - 22),
        "VIEWPORT span mm: " + " / ".join(f"{x * 1000:.1f}" for x in bounds[1] - bounds[0]),
        fill=(20, 25, 30),
    )
    return image


def compare(before, after, output, title):
    a, b = geometry(before), geometry(after)
    all_points = np.concatenate([r[0] for r in a + b])
    bounds = (all_points.min(0), all_points.max(0))
    image = Image.new("RGB", (1840, 760), "white")
    draw = ImageDraw.Draw(image)
    draw.text((12, 8), title + " | BEFORE (top), CANDIDATE (bottom); same scale", fill="black")
    draw.text(
        (12, 25),
        "CPU only: no RTX textures, dynamics, cooked collision or acceptance. Asset-local configuration, not robot execution.",
        fill="black",
    )
    for row, records in enumerate((a, b)):
        for col, camera in enumerate(((1.4, -1.8, 1.3), (0, 0, 1), (1, 0, 0), (1.4, -1.8, 1.3))):
            image.paste(
                panel(records, camera, bounds, collision=col == 3), (460 * col, 50 + 350 * row)
            )
    image.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    links = []
    for entry in json.loads(args.plan.read_text())["previews"]:
        filename = entry["id"] + ".png"
        compare(ROOT / entry["before"], ROOT / entry["after"], args.output / filename, entry["id"])
        links.append(f'<h2>{html.escape(entry["id"])}</h2><img width="1200" src="{filename}">')
    (args.output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Mechanical candidate review</title><h1>Unaccepted CPU before/after previews</h1>'
        + "\n".join(links)
    )


if __name__ == "__main__":
    main()
