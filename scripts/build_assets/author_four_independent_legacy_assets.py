"""Offline-only independent candidates; no catalogue, task or runner mutation."""

import argparse
import copy
import html
import json
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from scripts.build_assets.grip_assets import beveled_box
from scripts.build_assets.package import refresh_dependencies, write_json

ROOT = Path(__file__).resolve().parents[2]
ENTRIES = [
    (
        "W-U01",
        "carrier1",
        "furniture/compound/variants/carrier1_0123/v1",
        "sectioned_receiver",
        "receiver",
    ),
    *[
        (
            "W-U02",
            f"part{i}",
            f"objects/compound/variants/part{i}_013{4 + i}/v1",
            f"lipped_bowl_{i}",
            "bowl",
        )
        for i in range(3)
    ],
    ("W-U13", "part2", "objects/compound/variants/part2_0173/v1", "blind_web_L", "bracket"),
    *[
        (
            "W-U14",
            f"part{i}",
            f"objects/compound/variants/part{i}_017{7 + i}/v1",
            f"case_{letter}",
            "token",
        )
        for i, letter in enumerate("ABC")
    ],
]


VERSION = 2


def destination(entry, version=VERSION):
    return (
        "assets/models/"
        + entry[2].rsplit("/variants/", 1)[0]
        + "/variants/"
        + entry[3]
        + f"/v{version}"
    )


def mesh(stage, name, source_part, points, counts, indices, material):
    """Visual only; contained within the convex source primitive, not a new collider."""
    value = UsdGeom.Mesh.Define(stage, "/Model/independent_visual/" + name)
    cache = UsdGeom.XformCache()
    transform = (
        cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/Model/" + source_part))
        * cache.GetLocalToWorldTransform(stage.GetDefaultPrim()).GetInverse()
    )
    value.AddTransformOp().Set(transform)
    value.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    value.CreateFaceVertexCountsAttr(counts)
    value.CreateFaceVertexIndicesAttr(indices)
    value.CreateSubdivisionSchemeAttr("none")
    value.CreateExtentAttr(UsdGeom.PointBased(value).ComputeExtent(value.GetPointsAttr().Get()))
    value.GetPrim().CreateAttribute("rbench:source_part", Sdf.ValueTypeNames.String).Set(
        source_part
    )
    UsdShade.MaterialBindingAPI.Apply(value.GetPrim()).Bind(material)
    # Planar face UVs available for future surfaces; no image textures claimed.
    uvs, offset = [], 0
    for n in counts:
        face = [Gf.Vec3d(*points[i]) for i in indices[offset : offset + n]]
        offset += n
        normal = Gf.Cross(face[1] - face[0], face[2] - face[0])
        drop = max(range(3), key=lambda k: abs(normal[k]))
        axes = [k for k in range(3) if k != drop]
        uvs.extend(Gf.Vec2f(p[axes[0]] / 0.005, p[axes[1]] / 0.005) for p in face)
    UsdGeom.PrimvarsAPI(value).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set(uvs)


def block(stage, name, part, half, center=(0, 0, 0), bevel=0.0002):
    if bevel:
        points, counts, indices, _ = beveled_box(half, min(bevel, min(half) / 3))
    else:
        from scripts.check_assets.preview_mechanical_candidates import topology

        # A temporary in-memory primitive supplies the six exact planar faces.
        temp = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(temp, "/cube")
        cube.CreateSizeAttr(2)
        points, faces = topology(cube.GetPrim())
        points = [tuple(p[k] * half[k] for k in range(3)) for p in points]
        counts, indices = [len(f) for f in faces], [i for f in faces for i in f]
    points = [tuple(p[k] + center[k] for k in range(3)) for p in points]
    mat, _ = UsdShade.MaterialBindingAPI(
        stage.GetPrimAtPath("/Model/" + part + "/geometry")
    ).ComputeBoundMaterial()
    mesh(stage, name, part, points, counts, indices, mat)


def hide(stage, part):
    UsdGeom.Imageable(stage.GetPrimAtPath("/Model/" + part + "/geometry")).MakeInvisible()


def receiver(stage, parts):
    for part in parts:
        name = part["name"]
        if not name.startswith("body_wall"):
            continue
        hide(stage, name)
        h = part["half_size"]
        axis = 0 if name in {"body_wall0", "body_wall1"} else 1
        along = 1 - axis
        sign = 1 if name in {"body_wall0", "body_wall2"} else -1
        half = list(h)
        # Reuse v1's plate/flanges/ribs; reduce its 8 mm recess to 0.6 mm.
        # The entire inward face remains an exact plane at the original position.
        half[axis] = h[axis] - 0.0003
        center = [0, 0, 0]
        center[axis] = sign * 0.0003
        # Flat inner plate untouched; exterior channel recess is not a task cavity.
        block(stage, name + "_inner_plate", name, half, center, bevel=0)
        for s in (-1, 1):
            half = list(h)
            half[2] = 0.002
            center = [0, 0, s * (h[2] - 0.002)]
            block(stage, name + "_flange_" + str(s).replace("-", "neg"), name, half, center)
        for i, fraction in enumerate((-0.8, 0, 0.8)):
            half = list(h)
            half[along] = 0.002
            center = [0, 0, 0]
            center[along] = fraction * h[along]
            block(stage, name + "_rib_" + str(i), name, half, center)


def bowl(stage, parts):
    for part in parts:
        name = part["name"]
        if not name.startswith("body_wall"):
            continue
        hide(stage, name)
        x, y, z = part["half_size"]
        # Retain v1's lip concept only on the top tier. Lower two seating
        # steps are visually exact again. Top lip has a backed 0.15 mm reveal
        # and a 0.4 mm outer chamfer; no new undercut or inward projection.
        profile = [(-z, x), (z, x)]
        if name.startswith("body_wall_2_"):
            profile = [
                (-z, x),
                (z - 0.002, x),
                (z - 0.0016, x - 0.00015),
                (z - 0.0012, x - 0.00015),
                (z - 0.0008, x),
                (z - 0.0004, x),
                (z, x - 0.0004),
            ]
        # Keep full inner face x=-x, bottom and all radial stacking steps.
        points = [
            (a, b, c) for c, maxx in profile for a, b in ((-x, -y), (maxx, -y), (maxx, y), (-x, y))
        ]
        last = 4 * (len(profile) - 1)
        faces = [[3, 2, 1, 0], list(range(last, last + 4))] + [
            [base + j, base + (j + 1) % 4, base + (j + 1) % 4 + 4, base + j + 4]
            for base in range(0, last, 4)
            for j in range(4)
        ]
        mat, _ = UsdShade.MaterialBindingAPI(
            stage.GetPrimAtPath("/Model/" + name + "/geometry")
        ).ComputeBoundMaterial()
        mesh(
            stage,
            "lip_" + name,
            name,
            points,
            [len(f) for f in faces],
            [i for f in faces for i in f],
            mat,
        )


def bracket(stage):
    name = "body_leg"
    hide(stage, name)
    # Reuse v1's blind web and crossbars, reduce relief from 4 to 0.8 mm.
    # No relief on the beam grasped at [8, 0, 35] mm or on the seating underside.
    block(stage, "L_lower_web", name, [0.012, 0.024, 0.0176], [0, 0, -0.0004], bevel=0)
    for sign in (-1, 1):
        block(
            stage,
            "L_side_" + str(sign).replace("-", "neg"),
            name,
            [0.002, 0.024, 0.0004],
            [sign * 0.010, 0, 0.0176],
            bevel=0,
        )
    for i, y in enumerate((-0.022, 0.010, 0.018, 0.022)):
        block(stage, "L_crossbar_" + str(i), name, [0.012, 0.002, 0.0004], [0, y, 0.0176], bevel=0)


def token(stage):
    hide(stage, "body")
    # Reuse v1's two-piece ID housing; move the seam below the upper grip band.
    # A recessed tongue fills the seam: no unsupported lid or open-through slot.
    block(stage, "token_lower_case", "body", [0.025, 0.025, 0.0029625], [0, 0, -0.0170375])
    block(stage, "token_label_lid", "body", [0.025, 0.025, 0.0169625], [0, 0, 0.0030375])
    block(stage, "token_seam_tongue", "body", [0.02485, 0.02485, 0.000275], [0, 0, -0.014], bevel=0)


def design_dimensions(mode):
    """Authored dimensions, not measured contact tolerances; all values in mm."""
    return {
        "receiver": {
            "units": "mm",
            "outer_xyz": [220, 164, 56],
            "inner_xy": [200, 144],
            "floor_z": 8,
            "wall_top_z": 48,
            "external_recess_depth": 0.6,
            "flange_height": 4,
            "rib_width": 4,
        },
        "bowl": {
            "units": "mm",
            "wall_radial_thickness": 5,
            "base_thickness": 6,
            "wall_top_z": 31,
            "base_bottom_z": -3,
            "top_outer_chamfer": 0.4,
            "backed_lip_reveal_depth": 0.15,
            "backed_lip_reveal_height": 0.4,
            "nominal_expert_relative_root_steps": [16, 16],
        },
        "bracket": {
            "units": "mm",
            "outer_xyz": [100, 66, 44],
            "leg_xy": [24, 48],
            "underside_z": -18,
            "leg_top_z": 18,
            "blind_relief_depth": 0.8,
            "web_remaining_thickness": 35.2,
            "crossbar_width": 4,
            "shoulder_z_range": [18, 26],
        },
        "token": {
            "units": "mm",
            "body_xyz": [50, 50, 40],
            "symbol_top_z": 21.3,
            "seam_center_z": -14,
            "seam_height": 0.15,
            "backed_seam_recess_depth": 0.15,
            "edge_bevel": 0.2,
        },
    }[mode]


def build(entry, root=ROOT):
    task, entity, relative, name, mode = entry
    source = root / "assets/models" / relative
    candidate = root / destination(entry, version=1)
    target = root / destination(entry)
    if target.exists():
        raise FileExistsError(target)
    old = json.loads((source / "asset.json").read_text())
    # Start with the supplied candidate, preserving every original physics prim,
    # material and label. Only its independent visual group is reauthored.
    stage = Usd.Stage.Open(str(candidate / "asset.usd"))
    target.mkdir(parents=True)
    stage.Export(str(target / "asset.usd"))
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    stage.RemovePrim("/Model/independent_visual")
    original = copy.deepcopy(old["recipe"]["parameters"])
    if mode == "receiver":
        receiver(stage, original["parts"])
    elif mode == "bowl":
        bowl(stage, original["parts"])
    elif mode == "bracket":
        bracket(stage)
    elif mode == "token":
        token(stage)
    stage.GetRootLayer().Save()
    parameters = copy.deepcopy(original)
    parameters["usd_path"] = "asset.usd"
    (target / "parameters.yaml").write_text(
        yaml.safe_dump(
            {"asset_id": old["source_asset_id"], "parameters": parameters}, sort_keys=False
        )
    )
    manifest = copy.deepcopy(old)
    manifest.update(
        asset_id=name,
        version=VERSION,
        variant=name,
        parameters="parameters.yaml",
        category="furniture" if mode == "receiver" else "objects",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
    )
    manifest["recipe"]["parameters"] = parameters
    manifest["provenance"] = {
        "source": str(source.relative_to(root)),
        "reused_candidate": str(candidate.relative_to(root)),
        "license": old["provenance"]["license"],
        "authoring": "python -m scripts.build_assets.author_four_independent_legacy_assets",
        "status": "offline authored; native validation pending",
    }
    write_json(target / "asset.json", manifest)
    write_json(
        target / "metadata.json",
        {
            "task": task,
            "entity": entity,
            "source": str(source.relative_to(root)),
            "status": "baked_pending_native_validation",
            "design": mode,
            "version": VERSION,
            "geometry": {
                "interfaces": "original collider geometry, materials, owners and recipe parameters retained; new visual pieces wholly within individual old convex primitives",
                "simplification": "legacy colliders fill exterior channel/blind relief/seams; these are NOT functional holes or newly supported actions",
                "dimensions": design_dimensions(mode),
            },
            "physics": {
                "mass_kg": original.get("mass_kg"),
                "inertia_diagonal_kg_m2": original.get("inertia_diagonal_kg_m2"),
                "initial_orientation_wxyz": original.get("initial_orientation_wxyz"),
                "status": "preserved, not measured anew",
            },
            "visual": {
                "attributes": {
                    "design": name,
                    "texture": "inherited_solid_PBR_with_new_UVs",
                    "color": "inherited",
                }
            },
            "passive": {
                "functional": "existing support, nesting, L seating or order identification only",
                "new_actions": [],
            },
            "active": {
                "contact_records": [
                    {
                        "owner": "/Model",
                        "parts": [
                            "/Model/" + p["name"] + "/geometry"
                            for p in original["parts"]
                            if p.get("collision")
                        ],
                        "frame": "asset local; metres; WXYZ",
                        "action": "existing task support/grasp/place only",
                        "stage": "current legacy sequence",
                        "position_m": None,
                        "orientation_wxyz": None,
                        "approach_axis": None,
                        "tolerance": {"position_m": None, "angle_rad": None},
                        "consumer": None,
                    }
                ]
            },
            "acceptance": {
                "static": "pending tests",
                "native_collision": "not_run",
                "functions": "not_run",
                "robot_video": "not_run",
                "human_review": "pending",
            },
        },
    )
    refresh_dependencies(target / "asset.json")
    return target


def raster_panel(records, camera, bounds, mode="visual", size=(520, 380)):
    """Orthographic triangle depth buffer; actual composed USD, CPU only.

    The shared painter preview can incorrectly hide raised ABC strokes behind
    a large lid face. Depth interpolation avoids that occlusion artifact.
    Overlay edges deliberately use X-ray visibility, including hidden edges.
    """
    import numpy as np
    from PIL import Image, ImageDraw

    eye = np.asarray(camera, dtype=float)
    eye /= np.linalg.norm(eye)
    up = np.array([0, 1.0, 0]) if abs(eye[2]) > 0.99 else np.array([0, 0, 1.0])
    right = np.cross(up, eye)
    right /= np.linalg.norm(right)
    basis = np.stack([right, np.cross(eye, right), eye], axis=1)
    center = (bounds[0] + bounds[1]) / 2
    import itertools

    corners = np.array(list(itertools.product(*zip(*bounds, strict=True))))
    extent = (corners - center) @ basis
    span = np.maximum(np.ptp(extent, axis=0), 1e-8)
    scale = min((size[0] - 48) / span[0], (size[1] - 70) / span[1])
    depth = np.full((size[1], size[0]), -np.inf)
    pixels = np.full((size[1], size[0], 3), [242, 245, 247], dtype=np.uint8)
    outlines = []
    for points, faces, color, visible, collider in records:
        projected = (points - center) @ basis
        projected[:, 0] = size[0] / 2 + projected[:, 0] * scale
        projected[:, 1] = size[1] / 2 - projected[:, 1] * scale
        if mode == "overlay" and collider:
            outlines.extend([projected[f, :2].tolist() for f in faces])
        if not (collider if mode == "colliders" else visible):
            continue
        for face in faces:
            p = points[face]
            normal = np.cross(p[1] - p[0], p[2] - p[0])
            length = np.linalg.norm(normal)
            if length < 1e-15:
                continue
            shade = 0.48 + 0.52 * abs(np.dot(normal / length, eye))
            rgb = np.asarray([0.80, 0.48, 0.63] if mode == "colliders" else color)
            rgb = np.clip(rgb * shade * 255, 0, 255).astype(np.uint8)
            poly = projected[face]
            for i in range(1, len(poly) - 1):
                a, b, c = poly[[0, i, i + 1]]
                low = np.maximum(np.floor(np.min([a[:2], b[:2], c[:2]], axis=0)), [0, 0]).astype(
                    int
                )
                high = np.minimum(
                    np.ceil(np.max([a[:2], b[:2], c[:2]], axis=0)), np.array(size) - 1
                ).astype(int)
                if np.any(high < low):
                    continue
                yy, xx = np.mgrid[low[1] : high[1] + 1, low[0] : high[0] + 1]
                xx, yy = xx + 0.5, yy + 0.5
                denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
                if abs(denom) < 1e-12:
                    continue
                u = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / denom
                v = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / denom
                w = 1 - u - v
                z = u * a[2] + v * b[2] + w * c[2]
                old = depth[low[1] : high[1] + 1, low[0] : high[0] + 1]
                mask = (u >= -1e-9) & (v >= -1e-9) & (w >= -1e-9) & (z > old)
                old[mask] = z[mask]
                pixels[low[1] : high[1] + 1, low[0] : high[0] + 1][mask] = rgb
    result = Image.fromarray(pixels)
    draw = ImageDraw.Draw(result)
    for poly in outlines:
        draw.line([tuple(p) for p in poly + poly[:1]], fill=(173, 38, 103), width=1)
    draw.text(
        (12, 12), "CPU / " + mode.upper() + (" X-RAY" if mode == "overlay" else ""), fill="black"
    )
    draw.text(
        (12, size[1] - 22),
        "USD extent mm: " + " / ".join(f"{n * 1000:.2f}" for n in bounds[1] - bounds[0]),
        fill="black",
    )
    return result


def preview(entry, output):
    import numpy as np
    from PIL import Image, ImageDraw

    from scripts.check_assets.preview_mechanical_candidates import geometry

    before = geometry(ROOT / "assets/models" / entry[2] / "asset.usd")
    after = geometry(ROOT / destination(entry) / "asset.usd")
    points = np.concatenate([r[0] for r in before + after])
    bounds = (points.min(0), points.max(0))
    cameras = [(1.4, -1.8, 1.3), (-1.4, 1.8, 1.3), (0, 0, 1), (1, 0, 0)]
    sheet = Image.new("RGB", (2080, 1210), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (12, 8),
        f"{entry[0]} / {entry[1]} / v2 | SOURCE, V2, V2 + AUTHORED COLLIDERS; common scale",
        fill="black",
    )
    draw.text(
        (12, 27),
        "CPU base color only. X-ray overlay includes hidden edges. No PhysX cooking, dynamics, RTX or robot acceptance.",
        fill="black",
    )
    for row, (records, mode) in enumerate(
        [(before, "visual"), (after, "visual"), (after, "overlay")]
    ):
        for col, camera in enumerate(cameras):
            img = raster_panel(records, camera, bounds, mode)
            img.save(output / f"{entry[3]}-{row}-{col}.png")
            sheet.paste(img, (520 * col, 60 + 380 * row))
    sheet.save(output / (entry[3] + ".png"))
    for col, camera in enumerate(cameras):
        raster_panel(after, camera, bounds, "colliders").save(output / f"{entry[3]}-3-{col}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-output", type=Path, required=True)
    parser.add_argument(
        "--preview-only", action="store_true", help="Read existing v2; write only new previews"
    )
    args = parser.parse_args()
    # Never overwrite any asset or preview output from a previous attempt.
    args.preview_output = args.preview_output.resolve()
    if not args.preview_output.is_relative_to(ROOT / "outputs"):
        raise ValueError("previews must use a new private directory in this worktree's outputs")
    if args.preview_output.exists() or (
        not args.preview_only and any((ROOT / destination(e)).exists() for e in ENTRIES)
    ):
        raise FileExistsError("candidate/preview already exists")
    args.preview_output.mkdir(parents=True)

    records, sections = [], []
    for entry in ENTRIES:
        if not args.preview_only:
            build(entry)
        picture = args.preview_output / (entry[3] + ".png")
        preview(entry, args.preview_output)
        records.append(
            {
                "task": entry[0],
                "entity": entry[1],
                "source": "assets/models/" + entry[2],
                "output": destination(entry),
                "parameters_path": destination(entry) + "/parameters.yaml",
                "instance_overrides": {},
                "preserve": "entity pose, all existing parameters, expert settings, scorer and time limit",
                "preview": str(picture),
                "status": "baked_pending_native_validation",
            }
        )
        name = html.escape(entry[3])
        sections.append(
            f'<section data-name="{name}"><h2>{entry[0]} / {entry[1]}</h2>'
            '<label>View <select class="angle"><option value="0">Front isometric</option>'
            '<option value="1">Rear isometric</option><option value="2">Top</option>'
            '<option value="3">Side</option></select></label> '
            '<label>Layer <select class="layer"><option value="1">v2 appearance</option>'
            '<option value="2">v2 + collider X-ray</option><option value="3">Authored colliders</option>'
            '<option value="0">Original source</option></select></label>'
            f'<p><img width="780" src="{name}-1-0.png" alt="CPU asset preview"></p>'
            f'<a href="{name}.png">Four views / before and after / collision overlay</a>'
            f"<p><code>{destination(entry)}/parameters.yaml</code>; additional instance overrides: none.</p></section>"
        )
    write_json(args.preview_output / "candidates.json", records)
    (args.preview_output / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Session B asset review</title>'
        "<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;color:#263342;background:#f8fafb}"
        "section{background:white;border:1px solid #ccd4dc;padding:24px;margin:24px 0}img{max-width:100%}"
        "select{font:inherit;margin:0 20px 0 6px}code{overflow-wrap:anywhere}</style>"
        "<h1>Session B / four tasks / eight independent v2 assets</h1>"
        "<p>CPU geometry and base color. Collider X-ray includes occluded edges; authored USD colliders, "
        "not cooked runtime shapes. No physics, function, robot or human acceptance claimed.</p>"
        + "\n".join(sections)
        + '<script>for(const s of document.querySelectorAll("section")){'
        'for(const x of s.querySelectorAll("select"))x.onchange=()=>{'
        's.querySelector("img").src=s.dataset.name+"-"+s.querySelector(".layer").value+"-"+'
        's.querySelector(".angle").value+".png"}}</script></html>'
    )
    print(f"{len(records)} independent baked candidates; no catalogue/config/runner edited")


if __name__ == "__main__":
    main()
