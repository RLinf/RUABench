"""Shared opaque coatings and package records for laboratory gas hardware."""

import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from scripts.build_assets.package import refresh_dependencies

ROOT = Path(__file__).resolve().parents[2]
COLORS = {
    "white": [0.91, 0.93, 0.92],
    "graphite": [0.16, 0.19, 0.20],
    "blue": [0.04, 0.20, 0.38],
    "green": [0.17, 0.42, 0.30],
    "orange": [0.75, 0.31, 0.10],
    "red": [0.68, 0.055, 0.035],
}
# Existing project finish maps are reused as a coating, not a change to the
# substrate, contact friction, mass or inertia of any pressure-bearing part.
FINISHES = {
    "smooth_enamel": ("satin", 0.24, 0.10),
    "satin_enamel": ("crosshatch", 0.38, 0.15),
    "fine_powder": ("beadblast", 0.55, 0.25),
    "textured_coat": ("cast", 0.48, 0.35),
    "directional_coat": ("brushed", 0.34, 0.25),
}
MAPS = ROOT / "assets/models/laboratory/bond_cover/surfaces"


def ensure_uv(prim):
    """Supply metric face UVs only when a reused render mesh has none."""
    if not prim.IsA(UsdGeom.Mesh):
        return
    api = UsdGeom.PrimvarsAPI(prim)
    if api.GetPrimvar("st").HasValue():
        return
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    offset, uv = 0, []
    for count in mesh.GetFaceVertexCountsAttr().Get():
        face = points[indices[offset : offset + count]]
        normal = np.cross(face[1] - face[0], face[2] - face[0])
        axes = [i for i in range(3) if i != int(np.argmax(np.abs(normal)))]
        uv.extend((face[:, axes] / 0.04).tolist())
        offset += count
    api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying").Set(uv)


def apply_surface(stage, prim_paths, texture, color, material_path="/Model/Appearance", metallic=0):
    """Bind one actual textured coating to explicit, opaque render targets."""
    finish, bias, strength = FINISHES[texture]
    tint = COLORS[color] if isinstance(color, str) else list(color)
    if len(tint) != 3 or any(not 0 <= v <= 1 for v in tint):
        raise ValueError("Expected three linear RGB coating values in [0, 1]")
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(bias)
    reader = UsdShade.Shader.Define(stage, material_path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    folder = Path(stage.GetRootLayer().realPath).parent
    dependencies = []
    for channel, filename, kind, output, scale, shift in (
        (
            "diffuseColor",
            MAPS / f"{finish}_gray.png",
            Sdf.ValueTypeNames.Color3f,
            "rgb",
            (*tint, 1),
            (0, 0, 0, 0),
        ),
        (
            "roughness",
            MAPS / f"{finish}_roughness.png",
            Sdf.ValueTypeNames.Float,
            "r",
            (0.24,) * 4,
            (bias,) * 4,
        ),
        (
            "normal",
            ROOT / "assets/shared/textures/Metal012_2K-JPG_NormalGL.jpg",
            Sdf.ValueTypeNames.Normal3f,
            "rgb",
            (2 * strength, 2 * strength, 2, 1),
            (-strength, -strength, -1, 0),
        ),
    ):
        if not filename.is_file():
            raise FileNotFoundError(filename)
        node = UsdShade.Shader.Define(stage, material_path + "/" + channel)
        node.CreateIdAttr("UsdUVTexture")
        node.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(os.path.relpath(filename, folder))
        )
        node.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        node.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        node.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        node.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
        node.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*shift))
        node.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        node.CreateOutput(output, kind)
        shader.CreateInput(channel, kind).ConnectToSource(node.ConnectableAPI(), output)
        dependencies.append(str(filename.relative_to(ROOT)))
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for path in prim_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError(f"Missing appearance target: {path}")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
        )
        for descendant in Usd.PrimRange(prim):
            ensure_uv(descendant)
    return dependencies


def write_variant(
    folder,
    parameters,
    metadata,
    *,
    family,
    category,
    attributes,
    kind="compound",
    sources=(),
    functions=(),
    license_id="Apache-2.0",
):
    """Record a concrete loadable combination; human acceptance starts unchecked."""
    folder = Path(folder)
    parameters, metadata = deepcopy(parameters), deepcopy(metadata)
    for field in ("physics", "visual", "geometry", "active", "passive"):
        metadata.setdefault(field, {})
    parameters["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/" + kind, "parameters": parameters}, sort_keys=False)
    )
    metadata.setdefault("visual", {})["attributes"] = attributes
    metadata["sources"] = list(sources)
    metadata.setdefault("physics", {})["role"] = "mechanism" if kind == "hinge" else "static"
    metadata.setdefault("passive", {})["functions"] = list(functions)
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    source = {
        "references": list(sources),
        "scope": "Engineered asset variations with fixed task interfaces; not branded product replicas.",
    }
    (folder / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    variant = "_".join(attributes[k] for k in ("design", "texture", "color"))
    manifest = {
        "asset_id": family + "_" + variant,
        "version": 1,
        "family": family,
        "variant": variant,
        "category": category,
        "units": "m_kg_s",
        "usd": "asset.usd",
        "parameters": "parameters.yaml",
        "metadata": "metadata.json",
        "source": "source.json",
        "files": ["asset.usd", "parameters.yaml", "metadata.json", "source.json"],
        "license": license_id,
        "acceptance": {
            "collision_overlay": "not_checked",
            "functions": "not_checked",
            "robot_video": "not_checked",
        },
    }
    if license_id == "CC-BY-NC-4.0":
        attribution = ROOT / "assets/models/containers/laboratory_beaker/designs"
        manifest["provenance_dependencies"] = [
            os.path.relpath(attribution / name, folder).replace("\\", "/")
            for name in ("DATA_LICENSE.txt", "LICENSE", "ATTRIBUTION.txt", "source.json")
        ]
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    return {
        "path": str(folder),
        "attributes": attributes,
        "asset_id": manifest["asset_id"],
        "version": 1,
    }
