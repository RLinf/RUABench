"""Immutable visual-only faucet revision: smooth shells and readable coatings.

Copies each v1 USD, then changes only normals, texture coordinates and coating
material nodes. Physics properties and collider shapes must match the source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade
from scipy.ndimage import gaussian_filter

from scripts.build_assets.laboratory_faucet_assets import FAMILY, ROOT
from scripts.build_assets.laboratory_faucet_variants import COLORS, DESIGNS, TEXTURES, rings
from scripts.build_assets.package import refresh_dependencies
from scripts.check_assets.inspect import check_usd

TILE_M = 0.10


def surfaces(folder):
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True)
    specs = {}
    for k, name in enumerate(TEXTURES):
        rng = np.random.default_rng(36360 + k)
        noise = rng.normal(size=(512, 512))
        pigment = np.ones_like(noise)
        if name == "satin_coat":
            h = gaussian_filter(noise, 0.6)
            mean, spread, strength = 0.20, 0.018, 0.025
        elif name == "orange_peel":
            h = gaussian_filter(noise, 4.2)
            mean, spread, strength = 0.43, 0.11, 1.5
        elif name == "micrograin_matte":
            h = gaussian_filter(noise, 1.0)
            mean, spread, strength = 0.78, 0.07, 0.38
            pigment = np.clip(0.975 + 0.024 * h / (h.std() + 1e-9), 0.92, 1)
        elif name == "fine_wrinkle":
            # Irregular shallow ridges, not broad marble veins or fabricated damage.
            field = gaussian_filter(noise, 5)
            field /= field.std()
            h = np.sin(field * 2.8)
            mean, spread, strength = 0.52, 0.12, 0.95
            pigment = np.clip(0.96 + 0.055 * h, 0.88, 1)
        else:
            seeds = (rng.random((512, 512)) > 0.997).astype(float)
            spots = gaussian_filter(seeds, 2.2)
            spots = np.clip(spots / (spots.max() * 0.48 + 1e-9), 0, 1)
            h = spots
            mean, spread, strength = 0.40, 0.09, 0.75
            pigment = 1 - 0.35 * spots
        h = (h - h.mean()) / (h.std() + 1e-9)
        rough = np.clip(mean + spread * h, 0.10, 0.90)
        dy, dx = np.gradient(h)
        normal = np.stack([-strength * dx, -strength * dy, np.ones_like(h)], -1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        Image.fromarray((rough * 255).astype("uint8")).save(folder / (name + "_roughness.png"))
        Image.fromarray(((normal * 0.5 + 0.5) * 255).astype("uint8")).save(
            folder / (name + "_normal.png")
        )
        Image.fromarray(np.repeat((pigment * 255).astype("uint8")[..., None], 3, axis=2)).save(
            folder / (name + "_pigment.png")
        )
        specs[name] = dict(
            roughness_mean=mean,
            roughness_spread=spread,
            normal_gradient_strength=strength,
            pigment_min=float(pigment.min()),
            physical_tile_m=TILE_M,
        )
    (folder / "source.json").write_text(
        json.dumps(
            dict(
                license="Apache-2.0",
                author="RBench contributors",
                method="Original deterministic powder-coating microrelief, roughness and restrained pigment modulation. Engineered visual variants, not measured manufacturer BRDFs.",
                textures=specs,
            ),
            indent=2,
        )
        + "\n"
    )


def smooth_shell(stage, design):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/fixed/Visual/Column"))
    if design == "faceted_column":
        return
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    n = 65
    sides = 64
    profile = rings(design)
    ellipse = 0.019 / 0.023 if design == "oval_column" else 1
    normals = []
    offset = 0
    for face_idx, count in enumerate(counts):
        corners = indices[offset : offset + count]
        offset += count
        if face_idx >= (len(profile) - 1) * sides:
            normals.extend(
                [(0.0, 0.0, -1.0 if face_idx == (len(profile) - 1) * sides else 1.0)] * count
            )
            continue
        band = face_idx // sides
        z0, r0 = profile[band]
        z1, r1 = profile[band + 1]
        if abs(z1 - z0) < 1e-10:
            normals.extend([(0.0, 0.0, float(-np.sign(r1 - r0)))] * count)
            continue
        slope = (r1 - r0) / (z1 - z0)
        for index in corners:
            a = 2 * math.pi * (index % n) / sides
            normal = np.array([ellipse * math.cos(a), math.sin(a), -ellipse * slope])
            normal /= np.linalg.norm(normal)
            normals.append(tuple(float(v) for v in normal))
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation("faceVarying")
    assert len(normals) == sum(counts)


def remap_uvs(stage):
    coating = UsdShade.Material(stage.GetPrimAtPath("/Model/Looks/IvoryCoating"))
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if not bound or bound.GetPath() != coating.GetPath():
            continue
        mesh = UsdGeom.Mesh(prim)
        api = UsdGeom.PrimvarsAPI(prim)
        uv = api.GetPrimvar("st")
        name = prim.GetName()
        if name == "MountBlock":
            pts = np.array(mesh.GetPointsAttr().Get())
            indices = list(mesh.GetFaceVertexIndicesAttr().Get())
            out = []
            offset = 0
            for count in mesh.GetFaceVertexCountsAttr().Get():
                face = pts[indices[offset : offset + count]]
                offset += count
                normal = np.cross(face[1] - face[0], face[2] - face[0])
                drop = int(np.argmax(abs(normal)))
                axes = [i for i in range(3) if i != drop]
                out.extend(
                    [
                        (float(point[axes[0]] / TILE_M), float(point[axes[1]] / TILE_M))
                        for point in face
                    ]
                )
            uv.SetInterpolation("faceVarying")
            uv.Set(out)
        else:
            coords = np.array(uv.Get())
            if name == "Spout":
                coords *= np.array([2 * math.pi * 0.014 / TILE_M, 0.015 / TILE_M])
            else:
                coords *= np.array([(2 * math.pi * 0.023 / TILE_M) / 3, 0.040 / TILE_M])
            uv.Set([(float(x), float(y)) for x, y in coords])


def finish(stage, texture, color, version):
    shader = UsdShade.Shader(stage.GetPrimAtPath("/Model/Looks/IvoryCoating/Shader"))
    for component in ["roughness", "normal"]:
        tex = UsdShade.Shader(stage.GetPrimAtPath("/Model/Looks/IvoryCoating/" + component.title()))
        tex.GetInput("file").Set(
            Sdf.AssetPath(f"../../../surfaces/v{version}/{texture}_{component}.png")
        )
    pigment = UsdShade.Shader.Define(stage, "/Model/Looks/IvoryCoating/Pigment")
    pigment.CreateIdAttr("UsdUVTexture")
    pigment.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath(f"../../../surfaces/v{version}/{texture}_pigment.png")
    )
    pigment.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    pigment.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    pigment.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    pigment.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((*COLORS[color], 1))
    reader = UsdShade.Shader(stage.GetPrimAtPath("/Model/Looks/IvoryCoating/UV"))
    pigment.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    pigment.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.GetInput("diffuseColor").ConnectToSource(pigment.ConnectableAPI(), "rgb")


def physical_signature(stage):
    """Hash authored USD physics/topology/transforms; ignore rendering attributes."""
    rows = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if "/Looks" in path or "/Visual" in path:
            continue
        attrs = []
        for attr in prim.GetAttributes():
            name = attr.GetName()
            if name.startswith(
                ("physics:", "physx", "drive:", "xformOp", "xformOpOrder")
            ) or name in {
                "size",
                "radius",
                "height",
                "axis",
                "points",
                "faceVertexCounts",
                "faceVertexIndices",
                "extent",
                "purpose",
                "visibility",
            }:
                attrs.append((name, str(attr.Get())))
        rels = [
            (rel.GetName(), [str(x) for x in rel.GetTargets()])
            for rel in prim.GetRelationships()
            if "physics" in rel.GetName()
        ]
        rows.append((path, prim.GetTypeName(), list(prim.GetAppliedSchemas()), attrs, rels))
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def build(design, texture, color, version):
    variant = f"wrist_blade_{design}_{texture}_{color}"
    parent = ROOT / FAMILY / "variants" / variant
    source = parent / "v1"
    target = parent / f"v{version}"
    if target.exists():
        raise FileExistsError(target)
    target.mkdir()
    old = Usd.Stage.Open(str(source / "asset.usd"))
    before = physical_signature(old)
    old.GetRootLayer().Export(str(target / "asset.usd"))
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    smooth_shell(stage, design)
    remap_uvs(stage)
    finish(stage, texture, color, version)
    stage.GetRootLayer().Save()
    after = physical_signature(stage)
    assert before == after
    for name in ["parameters.yaml", "metadata.json", "source.json", "asset.json"]:
        shutil.copy2(source / name, target / name)
    meta = json.loads((target / "metadata.json").read_text())
    meta["visual"]["revision"] = dict(
        version=version,
        changes="Smooth curved shell normals with sharp horizontal steps; larger coating microstructure, distinct roughness and restrained pigment maps.",
        physical_tile_m=TILE_M,
        prior_version="v1",
    )
    meta["physics"]["equivalent_visual_revision_of"] = str(
        (source / "parameters.yaml").relative_to(ROOT)
    )
    meta["physics"]["usd_physical_signature_sha256"] = after
    (target / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = json.loads((target / "asset.json").read_text())
    manifest["version"] = version
    manifest["acceptance"] = {k: "not_checked" for k in manifest["acceptance"]}
    (target / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(target / "asset.json")
    check_usd(target / "asset.usd")
    assert (source / "parameters.yaml").read_bytes() == (target / "parameters.yaml").read_bytes()
    return dict(
        design="wrist_blade_" + design,
        texture=texture,
        color=color,
        parameters=str((target / "parameters.yaml").relative_to(ROOT)),
        source_version1_parameters=str((source / "parameters.yaml").relative_to(ROOT)),
        usd_physical_signature=after,
        physical_equivalence_v1=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", type=int, default=2)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    if args.version < 2:
        raise ValueError("Visual revision must use a new version >=2")
    family = ROOT / FAMILY
    surfaces(family / "surfaces" / f"v{args.version}")
    rows = []
    for design in DESIGNS:
        for texture in TEXTURES:
            for color in COLORS:
                rows.append(build(design, texture, color, args.version))
        print("BUILT", design, flush=True)
    index = json.loads((family / "family-index.json").read_text())
    index.setdefault("archived_available_combinations", {})[str(args.version - 1)] = index[
        "available_combinations"
    ]
    index.update(
        available_combinations=rows,
        implemented_combinations=len(rows),
        latest_visual_version=args.version,
        generated_this_run=rows,
    )
    (family / "family-index.json").write_text(json.dumps(index, indent=2) + "\n")
    if args.report:
        args.report.write_text(
            json.dumps(
                dict(
                    status="passed",
                    version=args.version,
                    combinations=rows,
                    physical_equivalence="Every v2 parameter file byte-identical to v1, plus authored USD physics signature equal. This is not a new native physical run.",
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
