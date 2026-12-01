"""Offline representative intake: one 3MF, one static MJCF and one glass USD.
Runtime loaders are unchanged. Unsupported source features fail explicitly.
"""

import hashlib
import json
import os
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from pxr import Ar, Gf, Sdf, UsdGeom, UsdUtils

from rbench.env.scene.assets import AssetLibrary
from scripts.build_assets.asset_paths import unique_path
from scripts.build_assets.package import refresh_dependencies

USD_LAYERS = {".usd", ".usda", ".usdc"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _layer_assets(layer):
    """Enumerate all authored asset paths, including inactive variant specs."""
    result = set()
    probe = Sdf.Layer.CreateAnonymous()
    probe.TransferContent(layer)

    def collect(path):
        if path:
            result.add(path)
        return path

    UsdUtils.ModifyAssetPaths(probe, collect, keepEmptyPathsInArrays=True)
    return sorted(result)


def _resolve(layer, authored):
    # Each reference is anchored to the layer that authored it, not the root USD.
    anchored = Sdf.ComputeAssetPathRelativeToLayer(layer, authored)
    resolved = str(Ar.GetResolver().Resolve(anchored))
    if not resolved:
        raise FileNotFoundError(f"{layer.identifier}: {authored}")
    if Ar.IsPackageRelativePath(resolved):
        raise ValueError(f"Packaged USD needs a separate intake trial: {resolved}")
    path = Path(resolved).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _rewrite_layer_paths(layer, rewrite):
    """Rewrite composition paths while preserving empty asset-array entries."""
    arrays = []

    def remember(path):
        spec = layer.GetObjectAtPath(path)
        if isinstance(spec, Sdf.AttributeSpec) and spec.typeName == Sdf.ValueTypeNames.AssetArray:
            if spec.HasInfo("default"):
                arrays.append((path, None, spec.default))
            for time in layer.ListTimeSamplesForPath(path):
                arrays.append((path, time, layer.QueryTimeSample(path, time)))

    layer.Traverse(Sdf.Path.absoluteRootPath, remember)
    UsdUtils.ModifyAssetPaths(layer, rewrite, keepEmptyPathsInArrays=True)
    # Some deployed OpenUSD builds drop empty entries even with the flag above.
    for path, time, original in arrays:
        if not isinstance(original, Sdf.AssetPathArray):
            continue
        values = Sdf.AssetPathArray(
            [Sdf.AssetPath(rewrite(v.path) if v.path else "") for v in original]
        )
        if time is None:
            layer.GetAttributeAtPath(path).default = values
        else:
            layer.SetTimeSample(path, time, values)


def copy_layer_graph(source, target, *, replacements=None):
    """Copy authored layers and assets without flattening composition arcs.

    Replacements map a source USD layer to an independently verified export.
    The return value is evidence for an external report, never an asset sidecar.
    """
    source, target = Path(source).resolve(), Path(target).resolve()
    replacements = {
        Path(old).resolve(): Path(new).resolve() for old, new in (replacements or {}).items()
    }
    entry = source / "asset.usd"
    files, edges, layers = {}, {}, {}

    def visit(logical):
        if logical in files:
            return
        actual = replacements.get(logical, logical)
        if not actual.is_file():
            raise FileNotFoundError(actual)
        files[logical] = actual
        if actual.suffix.lower() in USD_LAYERS:
            layer = Sdf.Layer.FindOrOpen(str(actual))
            if not layer:
                raise ValueError(f"Cannot open USD layer: {actual}")
            layers[logical] = layer
            edges[logical] = {
                authored: _resolve(layer, authored) for authored in _layer_assets(layer)
            }
            for dependency in edges[logical].values():
                visit(dependency)
        elif actual.suffix.lower() == ".usdz":
            raise ValueError(f"Packaged USD needs a separate intake trial: {actual}")

    visit(entry)

    def identity(path):
        return path.relative_to(source).as_posix() if path.is_relative_to(source) else str(path)

    destinations, used = {}, {}
    # Reserve existing local paths first, so local files never lose their names.
    for logical in sorted(files, key=lambda p: (not p.is_relative_to(source), identity(p))):
        if logical.is_relative_to(source):
            relative = logical.relative_to(source)
        else:
            folder = (
                "parts"
                if logical in layers
                else ("materials" if logical.suffix.lower() == ".mdl" else "textures")
            )
            relative = Path(folder) / logical.name
        relative = unique_path(relative, used)
        used[relative], destinations[logical] = logical, target / relative

    if target.exists():
        raise FileExistsError(target)
    target.mkdir(parents=True)
    changed_paths, records = [], []
    for logical in sorted(files, key=identity):
        actual, destination = files[logical], destinations[logical]
        destination.parent.mkdir(parents=True, exist_ok=True)
        rewrites = {}
        if logical in layers:
            rewrites = {
                authored: os.path.relpath(destinations[dependency], destination.parent).replace(
                    os.sep, "/"
                )
                for authored, dependency in edges[logical].items()
            }
        if any(old != new for old, new in rewrites.items()):
            layer = Sdf.Layer.CreateAnonymous()
            layer.TransferContent(layers[logical])
            _rewrite_layer_paths(layer, lambda path: rewrites.get(path, path))
            encoding = "usda" if actual.read_bytes().startswith(b"#usda") else "usdc"
            if not layer.Export(str(destination), args={"format": encoding}):
                raise RuntimeError(f"USD export failed: {destination}")
            changed_paths.extend(
                {"layer": str(logical), "from": old, "to": new}
                for old, new in rewrites.items()
                if old != new
            )
        else:
            shutil.copy2(actual, destination)
        records.append(
            {
                "source": str(logical),
                "actual_source": str(actual),
                "target": str(destination),
                "relative": destination.relative_to(target).as_posix(),
                "source_sha256": sha256(logical),
                "actual_sha256": sha256(actual),
                "target_sha256": sha256(destination),
                "layer": logical in layers,
            }
        )
    return {"files": records, "path_rewrites": changed_paths}, destinations


def _rebase_records(value, source, target, destinations):
    """Retain existing records and repair only fields that already name files."""
    if isinstance(value, dict):
        return {k: _rebase_records(v, source, target, destinations) for k, v in value.items()}
    if isinstance(value, list):
        return [_rebase_records(v, source, target, destinations) for v in value]
    if isinstance(value, str) and value and not Path(value).is_absolute():
        path = (source / value).resolve()
        if path.is_file():
            path = destinations.get(path, path)
            return os.path.relpath(path, target).replace(os.sep, "/")
    return value


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def import_single_mesh_3mf(path):
    """Read the actual build item; reject assemblies and material extensions."""
    with zipfile.ZipFile(path) as package:
        names = [n for n in package.namelist() if n.lower().endswith(".model")]
        if len(names) != 1:
            raise ValueError("This MVP only covers one 3MF model document")
        model = ET.fromstring(package.read(names[0]))
    ns = {"m": model.tag.split("}")[0][1:]}
    if model.get("requiredextensions"):
        raise ValueError("3MF required extensions are outside this MVP")
    resources = model.find("m:resources", ns)
    objects = {v.get("id"): v for v in resources.findall("m:object", ns)}
    items = model.findall("m:build/m:item", ns)
    if len(items) != 1:
        raise ValueError("This MVP covers a single 3MF build item")
    item = items[0]
    obj = objects[item.get("objectid")]
    if item.get("transform") or obj.find("m:components", ns) is not None:
        raise ValueError("3MF assembly transforms require separate validation")
    if any("pid" in v.attrib or "p1" in v.attrib for v in obj.iter() if v is not obj):
        raise ValueError("Per-face 3MF colors are outside this MVP")
    source_color = None
    if obj.get("pid"):
        colors = next((g for g in resources if g.get("id") == obj.get("pid")), None)
        if colors is None or not colors.tag.endswith("colorgroup"):
            raise ValueError("Unsupported 3MF material resource")
        source_color = list(colors)[int(obj.get("pindex", "0"))].get("color")
    mesh = obj.find("m:mesh", ns)
    if mesh is None:
        raise ValueError("Expected 3MF mesh")
    units = {
        "meter": 1.0,
        "millimeter": 0.001,
        "centimeter": 0.01,
        "micron": 1e-6,
        "inch": 0.0254,
        "foot": 0.3048,
    }
    scale = units[model.get("unit", "millimeter")]
    vertices = (
        np.array(
            [
                [float(v.get(k)) for k in ("x", "y", "z")]
                for v in mesh.findall("m:vertices/m:vertex", ns)
            ]
        )
        * scale
    )
    faces = np.array(
        [
            [int(v.get(k)) for k in ("v1", "v2", "v3")]
            for v in mesh.findall("m:triangles/m:triangle", ns)
        ]
    )
    return (
        vertices,
        faces,
        {
            "unit": model.get("unit", "millimeter"),
            "unit_scale_m": scale,
            "vertices": len(vertices),
            "triangles": len(faces),
            "source_sha256": sha256(path),
            "source_default_color_srgb": source_color,
            "appearance_policy": "Keep the existing S1 CAD grey material override; original source color remains in the archived 3MF",
        },
    )


def replace_identical_mesh(stage, path, vertices, faces):
    """Reimport geometry while preserving the already authored material/physics."""
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    if not mesh:
        raise ValueError("Missing counterpart mesh: " + path)
    old_v = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
    old_f = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    new_v = np.array(vertices, dtype=np.float32)
    new_f = np.array(faces, dtype=np.int32)
    if not np.array_equal(old_v, new_v) or not np.array_equal(old_f, new_f):
        raise ValueError("Source geometry differs from existing USD: " + path)
    mesh.GetPointsAttr().Set([Gf.Vec3f(*map(float, v)) for v in new_v])
    mesh.GetFaceVertexCountsAttr().Set([3] * len(new_f))
    mesh.GetFaceVertexIndicesAttr().Set(new_f.reshape(-1).tolist())
    return {
        "prim": path,
        "vertices": len(new_v),
        "triangles": len(new_f),
        "exact_float32_vertices_and_indices": True,
    }


def rebuild_static_mjcf(xml_path, stage, scale):
    """Only the real static mesh sample is covered, not MJCF dynamics conversion."""
    model = ET.parse(xml_path).getroot()
    forbidden = (
        "include",
        "joint",
        "freejoint",
        "inertial",
        "actuator",
        "equality",
        "contact",
        "texture",
    )
    if any(model.findall(".//" + tag) for tag in forbidden):
        raise ValueError("MJCF dynamic or material feature outside this MVP")
    body = model.findall("worldbody/body")
    if len(body) != 1 or body[0].find("body") is not None or set(body[0].attrib) - {"name"}:
        raise ValueError("MJCF body transforms outside this MVP")
    defaults = {d.get("class"): d.find("geom").attrib for d in model.findall("default/default")}
    assert defaults["visual"]["contype"] == "0" and defaults["visual"]["conaffinity"] == "0"
    meshes = {
        m.get("name", Path(m.get("file")).stem): (xml_path.parent / m.get("file"))
        for m in model.findall("asset/mesh")
    }
    geoms = body[0].findall("geom")
    visual = [g for g in geoms if g.get("class") == "visual"]
    collisions = [g for g in geoms if g.get("class") == "collision"]
    if len(visual) != 1 or len(collisions) != 19 or len(geoms) != 20:
        raise ValueError("Unexpected sample MJCF structure")
    result = []
    g = visual[0]
    material = model.find("asset/material[@name='" + g.get("material") + "']")
    rgba = list(map(float, material.get("rgba").split()))
    actual = (
        stage.GetPrimAtPath("/Model/TrayVisual_Material/Surface")
        .GetAttribute("inputs:diffuseColor")
        .Get()
    )
    if not np.allclose(actual, rgba[:3], atol=1e-7, rtol=0):
        raise ValueError("Existing USD visual differs from MJCF material")
    mesh = trimesh.load(meshes[g.get("mesh")], force="mesh", process=False)
    result.append(
        replace_identical_mesh(
            stage, "/Model/TrayVisual", mesh.vertices * np.array(scale), mesh.faces
        )
    )
    groups = {}
    for g in sorted(collisions, key=lambda g: str(meshes[g.get("mesh")])):
        file = meshes[g.get("mesh")]
        mesh = trimesh.load(file, force="mesh", process=False).convex_hull
        group = (
            "body_floor"
            if mesh.bounds[1, 2] < 0.012
            else "body_wall_" + file.stem.rsplit("_", 1)[-1]
        )
        index = groups.get(group, 0)
        groups[group] = index + 1
        result.append(
            replace_identical_mesh(
                stage,
                f"/Model/{group}/collision_{index}",
                mesh.vertices * np.array(scale),
                mesh.faces,
            )
        )
    return {
        "scope": "static mesh MJCF; no joint, actuator, contact-rule or dynamic-equivalence coverage",
        "visual_rgba": rgba,
        "collision_count": len(collisions),
        "scale_from_existing_asset_manifest": scale,
        "meshes": result,
        "source_sha256": sha256(xml_path),
    }


def copy_records(source, target, asset_id, category, family, variant, version, destinations):
    for name in ("parameters.yaml", "metadata.json"):
        if (source / name).is_file():
            shutil.copy2(source / name, target / name)
    manifest = json.loads((source / "asset.json").read_text())
    manifest = _rebase_records(manifest, source, target, destinations)
    manifest.update(
        asset_id=asset_id,
        category=category,
        family=family,
        variant=variant,
        version=version,
        usd="asset.usd",
        parameters="parameters.yaml",
    )
    manifest["acceptance"] = dict.fromkeys(
        ("collision_overlay", "functions", "robot_video"), "not_checked"
    )
    manifest["files"] = sorted(
        ["asset.json"] + [str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()]
    )
    write_json(target / "asset.json", manifest)
    refresh_dependencies(target / "asset.json")
    AssetLibrary.verify_bundle(target)
