"""Reuse five calibrated transparent laboratory beaker profiles.

Only the new carbonation_beaker family is authored.
Old task assets, chemistry, controller and source files are left unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from scripts.build_assets.limewater_asset_surfaces import COLORS, write_variant

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/limewater-assets"
OLD = ROOT / "assets/models/laboratory/limewater_hardware/variants"
BEAKER = ROOT / "assets/models/containers/carbonation_beaker"
BEAKER_DESIGNS = ("low_spout", "low_plain", "tall_spout", "tall_plain", "heavy_wall")
COLOR_NAMES = ("white", "graphite", "blue", "green", "orange")
N = 96
THETA = np.arange(N) * 2 * math.pi / N
DIRECTIONS = np.c_[np.cos(THETA), np.sin(THETA)]
GAP = 0.00025
BEAKER_SOURCES = [
    {
        "url": "https://www.dwk.com/duran-beaker-low-form-with-spout-600-ml-211064806",
        "use": "Manufacturer: 600mL low form,90mm OD,125mm height; transparent borosilicate glass, approximate printed graduations and spout. Adapted profiles are not exact branded replicas.",
    },
    {
        "url": "https://www.dwk.com/duran-beaker-high-form-with-spout-600-ml-211164804",
        "use": "Manufacturer: 600mL tall form,80mm OD,150mm height. Reference for taller/narrower geometry.",
    },
    {
        "url": "https://www.dwk.com/duran-beaker-high-form-without-spout-600-ml-211174805",
        "use": "Manufacturer: tall circular-mouth beaker without pouring lip; validates a real plain-mouth design.",
    },
    {
        "url": "https://github.com/Rui-li023/LabUtopia",
        "use": "Existing RBench laboratory_beaker profiles derive from the already-local LabUtopia mesh; preserve its CC-BY-NC-4.0 attribution and source commit.",
    },
]


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path, folder):
    return os.path.relpath(path, folder).replace("\\", "/")


def reference_stage(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    root.GetReferences().AddReference(relative(source, path.parent), "/Model")
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    return stage


def set_translation(prim, xyz):
    """Author absolute visual motion in the order consumed by apply_visual.

    These process parts contain centered geometry. A matrix with the initial
    height would remain in the stack when apply_visual adds a translate op,
    adding that height twice. Translation must also precede scale so surface
    flattening changes the bubble shape, not its position.
    """
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, xyz)))
    xf.AddOrientOp().Set(Gf.Quatf(1.0))
    xf.AddScaleOp().Set(Gf.Vec3f(1.0))


def faces_and_triangles(mesh):
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    faces, triangles, offset = [], [], 0
    for count in counts:
        face = indices[offset : offset + count]
        offset += count
        faces.append(face)
        triangles.extend([face[0], face[j], face[j + 1]] for j in range(1, count - 1))
    return faces, np.asarray(triangles)


def section_radii(points, triangles, z, *, outer=False):
    """First positive glass intersection on 96 horizontal rays: cavity boundary."""
    t = points[triangles]
    a, b = t[:, [0, 1, 2]], t[:, [1, 2, 0]]
    crossing = (a[:, :, 2] > z) != (b[:, :, 2] > z)
    valid = crossing.sum(axis=1) == 2
    a, b, crossing = a[valid], b[valid], crossing[valid]
    if len(a) == 0:
        raise ValueError(f"No closed source cross-section at {z}")
    ix = np.where(crossing)
    start, end = a[ix], b[ix]
    p = start + (end - start) * ((z - start[:, 2]) / (end[:, 2] - start[:, 2]))[:, None]
    segments = p.reshape(-1, 2, 3)[:, :, :2]
    a, vector = segments[:, 0], segments[:, 1] - segments[:, 0]
    denominator = (
        DIRECTIONS[:, 0, None] * vector[None, :, 1] - DIRECTIONS[:, 1, None] * vector[None, :, 0]
    )
    numerator = a[:, 0] * vector[:, 1] - a[:, 1] * vector[:, 0]
    radial = np.divide(
        numerator[None, :],
        denominator,
        out=np.full_like(denominator, np.inf),
        where=np.abs(denominator) > 1e-12,
    )
    numerator = a[None, :, 0] * DIRECTIONS[:, None, 1] - a[None, :, 1] * DIRECTIONS[:, None, 0]
    along = np.divide(
        numerator,
        denominator,
        out=np.full_like(denominator, np.inf),
        where=np.abs(denominator) > 1e-12,
    )
    radial[(radial <= 0) | (along < -1e-8) | (along > 1 + 1e-8)] = np.inf
    result = (
        np.where(np.isfinite(radial), radial, -np.inf).max(axis=1) if outer else radial.min(axis=1)
    )
    if not np.isfinite(result).all():
        raise ValueError(f"Open source section at z={z}")
    return result


def areas(rings):
    return 0.5 * math.sin(2 * math.pi / N) * np.sum(rings * np.roll(rings, -1, axis=-1), axis=-1)


def cumulative_volume(z, rings):
    # Simpson's rule is exact for linearly interpolated radial polygon rings.
    segments = (
        np.diff(z)
        * (areas(rings[:-1]) + 4 * areas((rings[:-1] + rings[1:]) / 2) + areas(rings[1:]))
        / 6
    )
    return np.r_[0.0, np.cumsum(segments)]


def at_height(zs, rings, z):
    index = min(len(zs) - 2, max(0, int(np.searchsorted(zs, z) - 1)))
    fraction = (z - zs[index]) / (zs[index + 1] - zs[index])
    return rings[index] + fraction * (rings[index + 1] - rings[index])


def height_at_volume(zs, rings, volume):
    volumes = cumulative_volume(zs, rings)
    index = int(np.searchsorted(volumes, volume) - 1)
    if index < 0 or index >= len(zs) - 1:
        raise ValueError("Requested liquid volume exceeds the calibrated cavity")
    low, high = float(zs[index]), float(zs[index + 1])
    for _ in range(45):
        mid = (low + high) / 2
        ring = at_height(zs, rings, mid)
        part = (
            (mid - zs[index])
            * (areas(rings[index]) + 4 * areas((rings[index] + ring) / 2) + areas(ring))
            / 6
        )
        if volumes[index] + part < volume:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def volume_at_height(zs, rings, height):
    volumes = cumulative_volume(zs, rings)
    index = min(len(zs) - 2, max(0, int(np.searchsorted(zs, height) - 1)))
    ring = at_height(zs, rings, height)
    partial = (
        (height - zs[index])
        * (areas(rings[index]) + 4 * areas((rings[index] + ring) / 2) + areas(ring))
        / 6
    )
    return float(volumes[index] + partial)


def write_mesh(mesh, points, faces):
    points = np.asarray(points, float)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    normals, uv = [], []
    for face in faces:
        p = points[face]
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        normal /= max(float(np.linalg.norm(normal)), 1e-12)
        normals.extend([tuple(normal)] * len(face))
        uv.extend((float(math.atan2(v[1], v[0]) / (2 * math.pi) % 1), float(v[2])) for v in p)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation("faceVarying")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set(uv)
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0)), Gf.Vec3f(*points.max(axis=0))])


def recess_external_bottom(points, faces):
    """Retain the glass contact ring, including plain profiles with no center vertex."""
    points = np.asarray(points, float).copy()
    radii = np.linalg.norm(points[:, :2], axis=1)
    points[(points[:, 2] < 1e-6) & (radii < 0.001), 2] = 0.0006
    vertices, output = points.tolist(), []
    for face in faces:
        if len(face) < 32 or not np.all(points[face, 2] < 1e-6):
            output.append(face)
            continue
        # The source plain profile closes its outside bottom with a disk. Keep
        # one millimetre of flat annular support and lift the central underside.
        rings = [face]
        for inward, z in ((0.001, 0.0), (0.0015, 0.0006)):
            ring = []
            for index in face:
                p = points[index].copy()
                r = float(np.linalg.norm(p[:2]))
                p[:2] *= (r - inward) / r
                p[2] = z
                ring.append(len(vertices))
                vertices.append(p.tolist())
            rings.append(ring)
        for outer, inner in zip(rings, rings[1:]):
            output.extend(
                [
                    [outer[i], outer[(i + 1) % len(face)], inner[(i + 1) % len(face)], inner[i]]
                    for i in range(len(face))
                ]
            )
        center = len(vertices)
        vertices.append([0, 0, 0.0006])
        output.extend(
            [[rings[-1][i], rings[-1][(i + 1) % len(face)], center] for i in range(len(face))]
        )
    return np.asarray(vertices), output


def liquid_geometry(zs, rings, top):
    selected = zs < top - 1e-9
    z = np.r_[zs[selected], top]
    r = np.vstack([rings[selected], at_height(zs, rings, top)])
    vertices = np.c_[
        (r[:, :, None] * DIRECTIONS[None, :, :]).reshape(-1, 2),
        np.repeat(z, N),
    ]
    faces = [list(reversed(range(N))), list(range((len(z) - 1) * N, len(z) * N))]
    faces += [
        [j * N + i, j * N + (i + 1) % N, (j + 1) * N + (i + 1) % N, (j + 1) * N + i]
        for j in range(len(z) - 1)
        for i in range(N)
    ]
    volume = 0.0
    for face in faces:
        a = vertices[face[0]]
        for j in range(1, len(face) - 1):
            volume += float(np.dot(a, np.cross(vertices[face[j]], vertices[face[j + 1]]))) / 6
    return vertices, faces, abs(volume)


def build_beaker_design(design):
    source = ROOT / f"assets/models/containers/laboratory_beaker/variants/{design}_clear_white/v1"
    source_stage = Usd.Stage.Open(str(source / "asset.usd"))
    source_mesh = UsdGeom.Mesh(source_stage.GetPrimAtPath("/Model/glass/geometry"))
    points = np.asarray(source_mesh.GetPointsAttr().Get(), float).copy()
    faces, triangles = faces_and_triangles(source_mesh)
    height = 0.150 if design.startswith("tall") else 0.125
    points[:, 2] *= height / points[:, 2].max()
    floor = 0.016592882573604584 * height
    bottom, brim = floor + 0.00020, height - 0.001
    critical = np.unique(points[:, 2])
    critical = critical[(critical > bottom + 1e-7) & (critical < brim - 1e-7)]
    zs = np.unique(np.r_[bottom, np.linspace(bottom, brim, 115), critical + 2e-8, brim])
    raw = np.array([section_radii(points, triangles, float(z)) for z in zs])
    # Preserve the legacy18-slot bubble/ripple lifetime budget. Different tall
    # and low vessels retain their real heights, but all hold400mL at75mm.
    # Brim capacities are measured results rather than a forced common value.
    target_top = 0.0750
    low, high = 0.25, 2.0
    for _ in range(50):
        scale = (low + high) / 2
        if volume_at_height(zs, raw * scale - GAP, target_top) < 400e-6:
            low = scale
        else:
            high = scale
    scale = (low + high) / 2
    rings = raw * scale - GAP
    points[:, :2] *= scale
    # Recess only the outside central bottom. The interior floor is unchanged.
    points, faces = recess_external_bottom(points, faces)
    tops = {str(v): height_at_volume(zs, rings, v * 1e-6) for v in (100, 200, 300, 400, 500)}
    top = tops["400"]
    assert abs(top - target_top) < 1e-8
    vertices, liquid_faces, actual_liquid_volume = liquid_geometry(zs, rings, top)
    if abs(actual_liquid_volume - 400e-6) > 0.08e-6:
        raise RuntimeError(f"{design} liquid-volume discrepancy {actual_liquid_volume}")
    folder = BEAKER / "designs" / design / "v1"
    stage = reference_stage(folder / "asset.usd", OLD / "beaker/v3/asset.usd")
    glass = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/glass/geometry"))
    write_mesh(glass, points, faces)
    UsdPhysics.CollisionAPI.Apply(glass.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(glass.GetPrim()).CreateApproximationAttr("none")
    glass.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
    glass.GetPrim().CreateAttribute(
        "physxCollision:contactOffset", Sdf.ValueTypeNames.Float, custom=False
    ).Set(0.0005)
    glass.GetPrim().CreateAttribute(
        "physxCollision:restOffset", Sdf.ValueTypeNames.Float, custom=False
    ).Set(0.0)
    write_mesh(UsdGeom.Mesh(stage.GetPrimAtPath("/Model/liquid/geometry")), vertices, liquid_faces)
    # Keep both the render geometry and runtime-validated part transforms aligned.
    for i in range(18):
        set_translation(
            stage.GetPrimAtPath(f"/Model/bubble_{i}"),
            [0, 0, 0.012 + (top - 0.014) * (i + 0.5) / 18],
        )
    for i in range(4):
        set_translation(
            stage.GetPrimAtPath(f"/Model/ripple_{i}"), [0, 0, top + 0.00035 + i * 0.00004]
        )
    # Independent, existing glyph/tick geometry survives Task's OmniGlass rebind.
    # The long straight side has no mesh vertices at intermediate heights;
    # intersect triangles rather than averaging a potentially empty vertex band.
    mid_radius = float(np.median(section_radii(points, triangles, 0.5 * height, outer=True)))
    old_stage = Usd.Stage.Open(str(OLD / "beaker/v3/asset.usd"))
    old_mesh = UsdGeom.Mesh(old_stage.GetPrimAtPath("/Model/glass/geometry"))
    old_points = np.asarray(old_mesh.GetPointsAttr().Get(), float)
    _, old_triangles = faces_and_triangles(old_mesh)
    old_radius = float(np.median(section_radii(old_points, old_triangles, 0.062, outer=True)))
    ratio = mid_radius / old_radius
    assert math.isfinite(ratio) and 0.5 < ratio < 1.5
    for prim in stage.GetPrimAtPath("/Model/markings").GetChildren():
        if prim.GetName() == "_materials":
            continue
        match = re.search(r"_(100|200|300|400|500)$", prim.GetName())
        z = tops[match.group(1)] if match else min(brim - 0.006, tops["500"] + 0.012)
        xf = UsdGeom.Xformable(prim)
        matrix = Gf.Matrix4d(xf.GetLocalTransformation())
        pos = matrix.ExtractTranslation()
        # Scale the face placement/glyph width radially, not the printed volume.
        matrix[0] = matrix[0] * ratio
        matrix[1] = matrix[1] * ratio
        matrix.SetTranslateOnly(Gf.Vec3d(float(pos[0]) * ratio, float(pos[1]) * ratio, z))
        xf.MakeMatrixXform().Set(matrix)
    stage.GetRootLayer().Save()
    parameters = deepcopy(
        yaml.safe_load((OLD / "beaker/v3/parameters.yaml").read_text())["parameters"]
    )
    bounds = [points.min(axis=0).tolist(), points.max(axis=0).tolist()]
    parameters["half_size"] = np.maximum(
        np.abs(points.min(axis=0)), np.abs(points.max(axis=0))
    ).tolist()
    for p in parameters["parts"]:
        if p["name"] == "glass":
            p["half_size"] = parameters["half_size"]
        elif p["name"] == "liquid":
            p["half_size"] = [float(rings.max()), float(rings.max()), top / 2]
        elif p["name"].startswith("bubble_"):
            i = int(p["name"].split("_")[-1])
            p["position"] = [0, 0, 0.012 + (top - 0.014) * (i + 0.5) / 18]
        elif p["name"].startswith("ripple_"):
            i = int(p["name"].split("_")[-1])
            p["position"] = [0, 0, top + 0.00035 + i * 0.00004]
    geometry = {
        "units": "m",
        "source_design": design,
        "dimensions_m": (points.max(axis=0) - points.min(axis=0)).tolist(),
        "bounds_m": bounds,
        "height_m": height,
        "initial_volume_ml": 400,
        "calibrated_brim_capacity_ml": float(cumulative_volume(zs, rings)[-1] * 1e6),
        "brim_height_m": brim,
        "liquid_top_m": top,
        "liquid_mesh_volume_ml": actual_liquid_volume * 1e6,
        "inner_floor_center_m": floor,
        "optical_wall_gap_m": GAP,
        "external_base_recess_m": 0.0006,
        "source_xy_scale": scale,
        "dip_outlet_local_m": [0, 0, 0.012],
        "dip_clamp_local_m": [0, 0, 0.195],
        "outlet_to_inner_floor_clearance_m": 0.012 - floor,
        "freeboard_m": height - top,
        "graduation_volume_height_m": tops,
        "graduation_note": "Approximate volume labels placed using the same integrated liquid envelope; not a precision volumetric instrument.",
        "volume_profile": {
            "height_m": zs.tolist(),
            "cross_section_area_m2": areas(rings).tolist(),
            "cumulative_volume_ml": (cumulative_volume(zs, rings) * 1e6).tolist(),
        },
        "liquid_center_local_m": [0, 0],
        "inner_radius_at_surface_m": float(at_height(zs, rings, top).min()),
        "bubble_visual_capacity": {
            "slots": 18,
            "full_flow_ml_min": 60,
            "full_flow_births_per_s": 10,
            "rise_plus_ripple_residence_s": 0.12 + (top - 0.0095) / 0.055 + 0.45,
            "required_slots": math.ceil(10 * (0.12 + (top - 0.0095) / 0.055 + 0.45)),
            "legacy_slots_cover_full_residence": math.ceil(
                10 * (0.12 + (top - 0.0095) / 0.055 + 0.45)
            )
            <= 18,
        },
    }
    assert geometry["outlet_to_inner_floor_clearance_m"] > 0.006
    assert height < 0.195 - 0.020 and geometry["freeboard_m"] > 0.015
    assert top <= 0.0765 and geometry["inner_radius_at_surface_m"] >= 0.042
    assert geometry["bubble_visual_capacity"]["legacy_slots_cover_full_residence"]
    metadata = {
        "geometry": geometry,
        "active": {},
        "passive": {
            "functional": {
                "liquid_surface": {
                    "base_link": "/Model",
                    "frame": [[0, 0, top, 1, 0, 0, 0]],
                    "reference": "400mL working liquid surface",
                    "consumer": "Generated task configuration selects task.parameters.liquid_top_m",
                },
                "gas_access": {
                    "base_link": "/Model",
                    "frame": [[0, 0, 0.012, 1, 0, 0, 0]],
                    "reference": "Fixed gas outlet in open cavity",
                    "consumer": "Geometry alignment and clearance audit; not a grasp target",
                },
            }
        },
        "source_reuse": {
            "path": str(source.relative_to(ROOT)),
            "sha256": sha(source / "asset.usd"),
            "scope": "Existing source mesh points/topology fitted to capacity; R10 independent marks and gas visuals reused. No old mixing liquid/crystals imported.",
        },
        "visual": {
            "texture_exception": "One transparent glass material; five colors affect printed markings only."
        },
    }
    dump(folder / "geometry.json", geometry)
    return folder, parameters, metadata


def ink_material(stage, color):
    material = UsdShade.Material.Define(stage, "/Model/MarkingInk")
    shader = UsdShade.Shader.Define(stage, "/Model/MarkingInk/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*COLORS[color]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.43)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/Model/markings")).Bind(
        material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
    )


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    provenance = ROOT / "assets/models/containers/laboratory_beaker/designs"
    (BEAKER / "designs").mkdir(parents=True, exist_ok=True)
    for name in ("DATA_LICENSE.txt", "ATTRIBUTION.txt"):
        (BEAKER / "designs" / name).write_bytes((provenance / name).read_bytes())
    original_source = json.loads((provenance / "source.json").read_text())
    original_source["reuse"] = (
        "Five existing RBench laboratory_beaker profiles, resized and capacity-calibrated; original topology retained, outside central base recessed. Separate R10 glyph geometry and process visuals retained."
    )
    dump(BEAKER / "designs/source.json", original_source)
    rows, representatives, geometry = [], [], {}
    for design in BEAKER_DESIGNS:
        folder, parameters, metadata = build_beaker_design(design)
        geometry[design] = metadata["geometry"]
        for color in COLOR_NAMES:
            target = BEAKER / "variants" / f"{design}_clear_glass_{color}" / "v1"
            stage = reference_stage(target / "asset.usd", folder / "asset.usd")
            ink_material(stage, color)
            stage.GetRootLayer().Save()
            rows.append(
                write_variant(
                    target,
                    parameters,
                    metadata,
                    family="carbonation_beaker",
                    category="containers",
                    attributes={"design": design, "texture": "clear_glass", "color": color},
                    sources=[
                        *BEAKER_SOURCES,
                        {
                            "path": relative(BEAKER / "designs/source.json", target),
                            "use": "Pinned original mesh source, attribution and data license.",
                        },
                    ],
                    functions=[
                        "fixed400mL process vessel",
                        "open cavity and fixed gas-outlet clearance",
                        "volume-calibrated graduations and continuous process liquid",
                    ],
                    license_id="CC-BY-NC-4.0",
                )
            )
            if color == "white":
                representatives.append(str(target))
        print("BEAKER_DESIGN_READY", design, metadata["geometry"]["liquid_top_m"], flush=True)
    result = {
        "carbonation_beaker": {
            "bundles": rows,
            "representatives": representatives,
            "designs": list(BEAKER_DESIGNS),
            "textures": ["clear_glass"],
            "colors": list(COLOR_NAMES),
            "geometry": geometry,
            "count": len(rows),
        },
        "scope": "CPU-authored selectable beaker assets; native appearance/collision/robot and human acceptance remain separate.",
        "generator": "scripts/build_assets/limewater_beaker_series.py",
    }
    dump(OUTPUT / "beaker-series-build.json", result)
    print("BEAKER_SERIES_READY", len(rows), flush=True)


if __name__ == "__main__":
    main()
