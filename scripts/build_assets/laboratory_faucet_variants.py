"""Author B-type wrist-lever shell/finish variants from the immutable v6 mechanics.

Default: five geometry representatives only. --all-combinations is an explicit
opt-in after baseline validation; it is never inferred from an existing index.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from pxr import Sdf, UsdGeom, UsdShade
from scipy.ndimage import gaussian_filter

from rbench.env.scene.mechanisms import HingeDefinition
from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.laboratory_faucet_assets import (
    FAMILY,
    ROOT,
    VARIANT,
    author_visual,
    cylinder_part,
    mesh,
    part,
    vec,
)
from scripts.build_assets.package import refresh_dependencies
from scripts.check_assets.inspect import check_usd

DESIGNS = ("round_column", "stepped_column", "tapered_column", "faceted_column", "oval_column")
TEXTURES = ("satin_coat", "orange_peel", "micrograin_matte", "fine_wrinkle", "speckled_coat")
COLORS = {
    "ivory": (0.79, 0.80, 0.76),
    "neutral_white": (0.88, 0.88, 0.86),
    "light_gray": (0.57, 0.60, 0.61),
    "slate_blue": (0.24, 0.35, 0.44),
    "sage_gray": (0.40, 0.48, 0.41),
}
BASELINE = ROOT / FAMILY / "variants" / VARIANT / "v6"


def rings(design):
    if design == "stepped_column":
        return [
            (-0.223, 0.023),
            (-0.190, 0.023),
            (-0.190, 0.020),
            (-0.060, 0.020),
            (-0.060, 0.023),
            (0.057, 0.023),
        ]
    if design == "tapered_column":
        return [(-0.223, 0.023), (-0.025, 0.019), (0.057, 0.019)]
    return [(-0.223, 0.023), (0.057, 0.023)]


def shell_geometry(stage, design, mat):
    sides = 8 if design == "faceted_column" else 64
    ellipse = 0.019 / 0.023 if design == "oval_column" else 1
    phase = math.pi / 8 if design == "faceted_column" else 0
    points, uvs, faces = [], [], []
    # Duplicated seam gives stable UVs without a wrap interpolation artefact.
    for z, r in rings(design):
        for i in range(sides + 1):
            a = 2 * math.pi * i / sides + phase
            points.append([r * math.cos(a), r * math.sin(a) * ellipse, z])
            uvs.append((i / sides * 3, (z + 0.223) / 0.040))
    n = sides + 1
    for j in range(len(rings(design)) - 1):
        for i in range(sides):
            faces.append([j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i])
    faces.extend(
        [
            list(reversed(range(sides))),
            list(range((len(rings(design)) - 1) * n, (len(rings(design)) - 1) * n + sides)),
        ]
    )
    mesh(stage, "/Model/fixed/Visual/Column", points, faces, mat, uvs=uvs)
    return np.asarray(points)


def shell_colliders(design):
    if design == "round_column":
        return [cylinder_part("pillar", [0, 0, -0.085], 0.022, 0.286)]
    if design == "stepped_column":
        return [
            cylinder_part("column_step_%d" % i, [0, 0, (a + b) / 2], r - 0.001, b - a)
            for i, (a, b, r) in enumerate(
                [(-0.223, -0.190, 0.023), (-0.190, -0.060, 0.020), (-0.060, 0.057, 0.023)]
            )
        ]
    if design == "tapered_column":
        zs = np.r_[np.linspace(-0.223, -0.025, 17), 0.057]

        def radius(z):
            return 0.023 + min(z + 0.223, 0.198) / 0.198 * (-0.004)

        return [
            cylinder_part(
                "column_taper_%02d" % i,
                [0, 0, (a + b) / 2],
                min(radius(a), radius(b)) - 0.001,
                b - a,
            )
            for i, (a, b) in enumerate(zip(zs, zs[1:]))
        ]
    # A union of inscribed thin boxes follows the static oval/octagonal shell.
    # Its envelope remains inside the original 22 mm collider radius.
    ry = 0.018 if design == "oval_column" else 0.022 * math.cos(math.pi / 8)

    def half_x(y):
        if design == "oval_column":
            return 0.022 * math.sqrt(max(0, 1 - (y / 0.018) ** 2))
        apothem = 0.022 * math.cos(math.pi / 8)
        return min(
            (apothem - math.sin(a) * y) / math.cos(a) for a in [0, math.pi / 4, -math.pi / 4]
        )

    result = []
    ys = np.linspace(-ry, ry, 65)
    for i, (a, b) in enumerate(zip(ys, ys[1:])):
        hx = min(half_x(a), half_x(b))
        if hx > 1e-8:
            result.append(
                part("column_slice_%02d" % i, [0, (a + b) / 2, -0.083], [hx, (b - a) / 2, 0.140])
            )
    return result


def make_surfaces(family):
    license_path = family / "LICENSE"
    if not license_path.exists():
        license_path.write_text((ROOT / "LICENSE").read_text())
    folder = family / "surfaces"
    folder.mkdir(exist_ok=True)
    for k, name in enumerate(TEXTURES):
        rough = folder / (name + "_roughness.png")
        normal = folder / (name + "_normal.png")
        if rough.exists() and normal.exists():
            continue
        rng = np.random.default_rng(3640 + k)
        noise = rng.normal(size=(512, 512))
        if name == "satin_coat":
            h = gaussian_filter(noise, 0.7) * 0.12
            mean = 0.30
            spread = 0.045
        elif name == "orange_peel":
            h = gaussian_filter(noise, 3) * 1.7
            mean = 0.38
            spread = 0.12
        elif name == "micrograin_matte":
            h = gaussian_filter(noise, 0.4) * 0.20
            mean = 0.60
            spread = 0.10
        elif name == "fine_wrinkle":
            h = np.sin(gaussian_filter(noise, 4) * 18) * 0.35
            mean = 0.46
            spread = 0.14
        else:
            h = gaussian_filter((rng.random((512, 512)) > 0.97).astype(float), 1) * 2
            mean = 0.42
            spread = 0.19
        h = (h - h.mean()) / (h.std() + 1e-9)
        roughness = np.clip(mean + spread * h, 0.12, 0.85)
        dy, dx = np.gradient(h)
        strength = 0.025 if name == "satin_coat" else 0.10
        normals = np.stack([-strength * dx, -strength * dy, np.ones_like(h)], -1)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        Image.fromarray((roughness * 255).astype("uint8")).save(rough)
        Image.fromarray(((normals * 0.5 + 0.5) * 255).astype("uint8")).save(normal)
    (folder / "source.json").write_text(
        json.dumps(
            dict(
                license="Apache-2.0",
                method="Original deterministic procedural coating roughness and tangent normal maps",
                author="RBench contributors",
                textures=list(TEXTURES),
            ),
            indent=2,
        )
        + "\n"
    )


def finish(stage, texture, color):
    mat = UsdShade.Material(stage.GetPrimAtPath("/Model/Looks/IvoryCoating"))
    shader = UsdShade.Shader(stage.GetPrimAtPath("/Model/Looks/IvoryCoating/Shader"))
    shader.GetInput("diffuseColor").Set(vec(COLORS[color]))
    reader = UsdShade.Shader.Define(stage, "/Model/Looks/IvoryCoating/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    for name, channel in [("roughness", "r"), ("normal", "rgb")]:
        tex = UsdShade.Shader.Define(stage, "/Model/Looks/IvoryCoating/" + name.title())
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath("../../../surfaces/" + texture + "_" + name + ".png")
        )
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        typ = Sdf.ValueTypeNames.Float if channel == "r" else Sdf.ValueTypeNames.Float3
        tex.CreateOutput(channel, typ)
        if name == "normal":
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((2, 2, 2, 1))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((-1, -1, -1, 0))
        shader.CreateInput(name, typ).ConnectToSource(tex.ConnectableAPI(), channel)
    # Existing authored coating meshes lacking UVs receive a repeatable projection.
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if not binding or binding.GetPath() != mat.GetPath():
            continue
        api = UsdGeom.PrimvarsAPI(prim)
        if api.GetPrimvar("st"):
            continue
        pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        uv = [(float(math.atan2(y, x) / (2 * math.pi) * 3), float(z / 0.040)) for x, y, z in pts]
        api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(uv)
    return mat


def build(design, texture, color):
    variant = "wrist_blade_" + design + "_" + texture + "_" + color
    output = ROOT / FAMILY / "variants" / variant / "v1"
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    p = yaml.safe_load((BASELINE / "parameters.yaml").read_text())["parameters"]
    original = copy.deepcopy(p)
    p["fixed_parts"] = [v for v in p["fixed_parts"] if v["name"] != "pillar"] + shell_colliders(
        design
    )
    HingeDefinition(p)
    stage = author(
        output / "asset.usd",
        EntitySpec("faucet", "mechanism", "template/hinge", (0, 0, 0), p),
        "hinge",
    )
    author_visual(stage, 6)
    stage.RemovePrim("/Model/fixed/Visual/Column")
    mat = UsdShade.Material(stage.GetPrimAtPath("/Model/Looks/IvoryCoating"))
    points = shell_geometry(stage, design, mat)
    finish(stage, texture, color)
    stage.GetRootLayer().Save()
    (output / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/hinge", parameters=p), sort_keys=False)
    )
    meta = json.loads((BASELINE / "metadata.json").read_text())
    meta["geometry"].update(
        design="wrist_blade_" + design, column_bounds_m=(points.max(0) - points.min(0)).tolist()
    )
    meta["visual"]["attributes"] = dict(
        design="wrist_blade_" + design, texture=texture, color=color
    )
    meta["physics"]["equivalence_scope"] = (
        "Moving assembly and all interfaces identical to baseline v6; fixed column collision changes by design. Only finish/color combinations within one design are physically equivalent."
    )
    meta["sources"].append(
        dict(
            use="Original engineered B-type shell alternatives, not distinct manufacturer models. Cylindrical, stepped, tapered, polygonal and elliptical extrusion construction."
        )
    )
    meta["limitations"] = [
        "Geometry representative; all declared functions need independent native evidence for this design.",
        "Column uses inscribed primitive collision approximation; measured deviation is reported separately.",
        "No changes to valve aperture law, moving mass, handle, nozzle or hose.",
    ]
    (output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    source = json.loads((BASELINE / "source.json").read_text())
    source["author"] = "RBench contributors"
    source["texture"] = "Original deterministic procedural maps; no external textures"
    (output / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    manifest = json.loads((BASELINE / "asset.json").read_text())
    manifest.update(
        asset_id="laboratory_water_faucet_" + variant, variant=variant, version=1, dependencies=[]
    )
    manifest["acceptance"] = {k: "not_checked" for k in manifest["acceptance"]}
    (output / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(output / "asset.json")
    check_usd(output / "asset.usd")
    invariants = [k for k in p if k != "fixed_parts"]
    assert all(p[k] == original[k] for k in invariants)
    return dict(
        design=design,
        texture=texture,
        color=color,
        parameters=str((output / "parameters.yaml").relative_to(ROOT)),
        column_bounds_m=meta["geometry"]["column_bounds_m"],
        collider_count=len(p["fixed_parts"]) + len(p["moving_parts"]),
        moving_and_interfaces_equal_v6=True,
        asset_sha256=hashlib.sha256((output / "asset.usd").read_bytes()).hexdigest(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all-combinations", action="store_true")
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Retain and validate existing immutable combinations when expanding a family",
    )
    ap.add_argument("--design", choices=DESIGNS)
    ap.add_argument("--texture", choices=TEXTURES, default="satin_coat")
    ap.add_argument("--color", choices=COLORS, default="ivory")
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    family = ROOT / FAMILY
    make_surfaces(family)
    designs = [args.design] if args.design else DESIGNS
    combos = [
        (d, t, c)
        for d in designs
        for t in (TEXTURES if args.all_combinations else [args.texture])
        for c in (COLORS if args.all_combinations else [args.color])
    ]
    rows = []
    for combo in combos:
        target = family / "variants" / ("wrist_blade_" + "_".join(combo)) / "v1"
        if target.exists() and not args.skip_existing:
            raise FileExistsError(
                f"Refusing to overwrite {target}; choose an explicit future version before regeneration"
            )
    for combo in combos:
        target = family / "variants" / ("wrist_blade_" + "_".join(combo)) / "v1"
        if target.exists():
            check_usd(target / "asset.usd")
            meta = json.loads((target / "metadata.json").read_text())
            assert meta["visual"]["attributes"] == dict(
                design="wrist_blade_" + combo[0], texture=combo[1], color=combo[2]
            )
            rows.append(
                dict(
                    design=combo[0],
                    texture=combo[1],
                    color=combo[2],
                    parameters=str((target / "parameters.yaml").relative_to(ROOT)),
                    retained_existing=True,
                )
            )
        else:
            rows.append(build(*combo))
    available = []
    for path in sorted((family / "variants").glob("wrist_blade_*_column_*/v1/metadata.json")):
        metadata = json.loads(path.read_text())
        available.append(
            dict(
                **metadata["visual"]["attributes"],
                parameters=str((path.parent / "parameters.yaml").relative_to(ROOT)),
            )
        )
    index = dict(
        implemented_combinations=len(available),
        available_combinations=available,
        family="laboratory_water_faucet",
        baseline=str(BASELINE.relative_to(ROOT)),
        designs=list(DESIGNS),
        textures=list(TEXTURES),
        colors=COLORS,
        planned_combinations=125,
        generated_this_run=rows,
        scope="Explicit parameter paths are loadable; shared catalog/registry integration is handled separately. Native functions and visual acceptance remain pending.",
    )
    (family / "family-index.json").write_text(json.dumps(index, indent=2) + "\n")
    if args.report:
        args.report.write_text(json.dumps(index, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
