"""Task 53 equal/unequal L revision, retaining all previous assets and Task 51 recipes."""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from scripts.build_assets.source_object_assets import Builder, box, write_json


def mesh(stage, path, vertices, faces, color):
    shape = UsdGeom.Mesh.Define(stage, path)
    shape.CreatePointsAttr([Gf.Vec3f(*v) for v in vertices])
    shape.CreateFaceVertexCountsAttr([len(f) for f in faces])
    shape.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    shape.CreateSubdivisionSchemeAttr("none")
    mat = UsdShade.Material.Define(stage, path + "_material")
    shader = UsdShade.Shader.Define(stage, path + "_material/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.38)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.12)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)


def inset(poly, d):
    result = []
    for i, p in enumerate(poly):
        prev = poly[i - 1]
        nxt = poly[(i + 1) % len(poly)]
        a = (p - prev) / np.linalg.norm(p - prev)
        b = (nxt - p) / np.linalg.norm(nxt - p)
        na, nb = np.array([-a[1], a[0]]), np.array([-b[1], b[0]])
        t = np.linalg.solve(np.column_stack((a, -b)), d * (nb - na))[0]
        result.append(p + d * na + t * a)
    return np.asarray(result)


def cap_triangles(poly):
    # Ear clipping keeps the cap concave, with no convex fill across the L opening.
    remaining = list(range(len(poly)))
    out = []

    def cross(a, b):
        return float(a[0] * b[1] - a[1] * b[0])

    while len(remaining) > 3:
        for j in range(len(remaining)):
            a, b, c = remaining[j - 1], remaining[j], remaining[(j + 1) % len(remaining)]
            if cross(poly[b] - poly[a], poly[c] - poly[b]) <= 1e-12:
                continue

            def inside(p):
                return all(
                    cross(poly[y] - poly[x], p - poly[x]) >= -1e-12
                    for x, y in [(a, b), (b, c), (c, a)]
                )

            if any(inside(poly[k]) for k in remaining if k not in [a, b, c]):
                continue
            out.append([a, b, c])
            remaining.pop(j)
            break
        else:
            raise ValueError("Cannot triangulate L cap")
    return out + [remaining]


def l_visual(stage, height, color):
    # Both legs have width 24 mm. Outer extents measure 100 x height mm.
    poly = np.array(
        [
            [-0.05, -0.012],
            [0.05, -0.012],
            [0.05, height - 0.012],
            [0.026, height - 0.012],
            [0.026, 0.012],
            [-0.05, 0.012],
        ]
    )
    inner = inset(poly, 0.0008)
    vertices = [
        list(v) + [z]
        for ring, z in [(inner, -0.018), (poly, -0.0172), (poly, 0.0172), (inner, 0.018)]
        for v in ring
    ]
    n = len(poly)
    faces = [[i + 3 * n for i in f] for f in cap_triangles(inner)]
    faces += [f[::-1] for f in cap_triangles(inner)]
    for layer in range(3):
        for i in range(n):
            j = (i + 1) % n
            faces.append([layer * n + i, layer * n + j, (layer + 1) * n + j, (layer + 1) * n + i])
    mesh(stage, "/Model/body_visual", vertices, faces, color)


def build(repo):
    b = Builder(repo, repo / "outputs/task51-53-execution/intake")
    root = b.root
    oldpart = yaml.safe_load((root / "variants/l_correct/v1/parameters.yaml").read_text())[
        "parameters"
    ]
    paths = {}
    for eid, name, length, color in [
        ("part0", "task53_l_unequal", 0.060, [0.025, 0.25, 0.78]),
        ("part1", "task53_l_equal", 0.100, [1.0, 0.27, 0.025]),
    ]:
        folder = root / "variants" / name / "v1"
        if folder.exists():
            raise FileExistsError(f"Preserve previous revisions: {folder}")
        m = b.model(name, role="movable", base=oldpart)
        m["p"].update(
            half_size=[0.05, length - 0.012, 0.018],
            color=color,
            grasp_local_offset_m=[0.008, 0, 0.035],
        )
        collision = [
            box("long", [0.100, 0.024, 0.036], [0, 0, 0], color),
            box("leg", [0.024, length - 0.024, 0.036], [0.038, length / 2, 0], color),
        ]
        for item in collision:
            item.update(
                visible=False,
                physics_material={
                    "static_friction": 0.6,
                    "dynamic_friction": 0.5,
                    "restitution": 0.0,
                },
            )
        b.custom(m, collision)
        l_visual(m["stage"], length, color)
        m["operations"].append(
            {
                "authorship": "new functional CAD L outline, not a source-library mesh",
                "outer_arm_lengths_m": [0.100, length],
                "arm_width_m": 0.024,
                "thickness_m": 0.036,
                "visual_edge_bevel_m": 0.0008,
                "collision": "two non-overlapping convex boxes; maximum visual bevel difference 0.8 mm",
                "shoulder_tab": False,
                "color_rgb": color,
            }
        )
        paths[eid] = b.finish(m)

    # Retain the original open basket shell, floor contacts and prismatic joint.
    src = root / "variants/task53_carrier0_basket/v1"
    dst = root / "variants/task53_l_fixture/v1"
    if dst.exists():
        raise FileExistsError(dst)
    shutil.copytree(src, dst)
    p = yaml.safe_load((dst / "parameters.yaml").read_text())["parameters"]
    stage = Usd.Stage.Open(str(dst / "asset.usd"))
    parent = "/Model/moving"
    for child in list(stage.GetPrimAtPath(parent).GetChildren()):
        if child.GetName().startswith("insert_"):
            stage.RemovePrim(child.GetPath())
    # Remove internal cell faces; one continuous visible plate with a real L opening.
    xs = [-0.094, -0.054, 0.022, 0.054, 0.094]
    ys = [-0.064, -0.020, 0.020, 0.052, 0.064]
    cells = []
    points = []
    faces = []
    indices = {}
    boundaries = {}

    def vertex(v):
        key = tuple(round(float(x), 8) for x in v)
        if key not in indices:
            indices[key] = len(points)
            points.append(key)
        return indices[key]

    for i, (x0, x1) in enumerate(zip(xs, xs[1:])):
        for j, (y0, y1) in enumerate(zip(ys, ys[1:])):
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            if (-0.054 < x < 0.054 and -0.020 < y < 0.020) or (
                0.022 < x < 0.054 and -0.020 < y < 0.052
            ):
                continue
            item = box(
                f"insert_{i}_{j}", [x1 - x0, y1 - y0, 0.036], [-y, x, 0.026], [0.62, 0.67, 0.71]
            )
            item.update(orientation_wxyz=[math.sqrt(0.5), 0, 0, math.sqrt(0.5)], visible=False)
            cells.append(item)
            xy = [(-y0, x0), (-y0, x1), (-y1, x1), (-y1, x0)]
            top = [vertex([a, c, 0.044]) for a, c in xy]
            bottom = [vertex([a, c, 0.008]) for a, c in xy]
            faces += [top, bottom[::-1]]
            for k in range(4):
                n = (k + 1) % 4
                edge = tuple(sorted([top[k], top[n]]))
                if edge in boundaries:
                    del boundaries[edge]
                else:
                    boundaries[edge] = [bottom[k], bottom[n], top[n], top[k]]
    faces += list(boundaries.values())
    from scripts.build_assets.geometry import parts

    parts(stage, parent, cells)
    mesh(stage, parent + "/insert_visual", points, faces, [0.62, 0.67, 0.71])
    p["moving_parts"] = [
        x for x in p["moving_parts"] if not x["name"].startswith("insert_")
    ] + cells
    stage.GetRootLayer().Save()
    (dst / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/slider", "parameters": p}, sort_keys=False)
    )
    record = json.loads((dst / "asset.json").read_text())
    record.update(
        asset_id="task53_l_fixture", acceptance={"geometry": "authored", "native": "pending"}
    )
    record["adaptations"].append(
        {
            "authorship": "continuous authored insert surface; original basket shell and slider retained",
            "target": "task53_l_unequal",
            "slot_outer_extents_m": [0.108, 0.072],
            "source_shape_outer_extents_m": [0.100, 0.060],
            "nominal_clearance_m": [0.004, 0.008],
            "distractor": "task53_l_equal",
            "shoulder_key": False,
        }
    )
    write_json(dst / "asset.json", record)
    paths["carrier0"] = dst / "parameters.yaml"
    record_asset_paths(repo, paths)
    return paths


def record_asset_paths(repo, paths=None):
    paths = paths or {
        eid: repo / "assets/models/mechanisms/catch_assembly/variants" / name / "v1/parameters.yaml"
        for eid, name in [
            ("part0", "task53_l_unequal"),
            ("part1", "task53_l_equal"),
            ("carrier0", "task53_l_fixture"),
        ]
    }
    if not all(path.exists() for path in paths.values()):
        return build(repo)
    root = repo / "assets/models/mechanisms/catch_assembly"
    coverage_path = root / "coverage.json"
    if coverage_path.exists():
        cov = json.loads(coverage_path.read_text())
        print("coverage schema", type(cov).__name__)
        # Existing coverage keys are task numbers, values recipe paths.
        for eid, path in paths.items():
            cov["53"][eid] = str(path.relative_to(repo))
        write_json(coverage_path, cov)
    from scripts.build_assets.l_shape_colliders import (
        record_asset_paths as record_bevel_paths,
    )

    record_bevel_paths(repo)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    args = ap.parse_args()
    build(args.repo.resolve())
