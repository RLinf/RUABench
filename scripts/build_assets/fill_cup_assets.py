"""Calibrate immutable 25 mL fill-cup candidates to a 30 mL open cavity.

The source 25 mL beakers have larger geometric brim volumes and approximate
graduations.  Scale each complete source shape isotropically, including its
repaired lip colliders, then replace the old markings with volume-derived marks.
The five profiles and clear-glass/five-marking-colour exception are retained.
This module authors USD offline; it does not start Isaac or register catalogues.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

ROOT = Path(__file__).resolve().parents[2]
DESIGNS = ("low_spout", "low_plain", "tall_spout", "tall_plain", "heavy_wall")
COLORS = {
    "white": (0.85, 0.87, 0.86),
    "graphite": (0.16, 0.19, 0.20),
    "blue": (0.04, 0.20, 0.38),
    "green": (0.17, 0.42, 0.30),
    "orange": (0.75, 0.31, 0.10),
}
BRIM_ML = 30.0
FILL_ML = 25.0
VERSION = 3
GLASS_MDL = """mdl 1.7;
import ::df::*;
// Clear glass only. Calibrated markings are separate noncolliding USD meshes.
export material fill_cup_glass(
    uniform color diffuseColor = color(0.95, 0.98, 1.0),
    uniform float opacity = 0.06
) = material(
    thin_walled: true,
    surface: material_surface(
        scattering: df::weighted_layer(
            weight: opacity,
            layer: df::diffuse_reflection_bsdf(tint: diffuseColor),
            base: df::specular_bsdf(tint: color(0.98), mode: df::scatter_transmit)
        )
    )
);
"""

# The structure follows the already-used bench_glass material in
# assets/shared/materials/electrorecovery_optics.mdl. Keep this revision local
# to its candidate bundle, rather than changing any shared glass material.
FRESNEL_GLASS_MDL = """mdl 1.7;
import ::df::*;
export material fill_cup_glass(
    uniform color diffuseColor = color(1),
    uniform float opacity = 0.01
) = material(
    thin_walled: true,
    surface: material_surface(
        scattering: df::fresnel_layer(
            ior: 1.45,
            weight: 0.55,
            layer: df::specular_bsdf(tint: color(0.99)),
            base: df::specular_bsdf(
                tint: color(0.995, 0.999, 1.0),
                mode: df::scatter_transmit
            )
        )
    )
);
"""


def refresh_dependencies(manifest_path):
    """Keep offline authoring independent of the Isaac runtime environment."""
    manifest = json.loads(manifest_path.read_text())
    source = manifest_path.parent / manifest["usd"]
    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(source))
    if missing:
        raise FileNotFoundError(f"Missing dependencies: {sorted(missing)}")
    paths = {
        Path(path).resolve() for path in [*(layer.realPath for layer in layers), *assets] if path
    }
    paths.discard(source.resolve())
    manifest["dependencies"] = sorted(os.path.relpath(path, manifest_path.parent) for path in paths)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def scaled_vector(value, factor):
    return type(value)(*(float(v) * factor for v in value))


def bake_scale(stage, scale):
    """Bake length into every geometric leaf; do not scale the movable owner."""
    for prim in stage.Traverse():
        if prim == stage.GetDefaultPrim():
            continue
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            mesh.GetPointsAttr().Set(
                [
                    Gf.Vec3f(*(float(v) * scale for v in point))
                    for point in mesh.GetPointsAttr().Get()
                ]
            )
        elif prim.IsA(UsdGeom.Cylinder):
            geom = UsdGeom.Cylinder(prim)
            geom.GetRadiusAttr().Set(float(geom.GetRadiusAttr().Get()) * scale)
            geom.GetHeightAttr().Set(float(geom.GetHeightAttr().Get()) * scale)
        elif prim.IsA(UsdGeom.Sphere):
            geom = UsdGeom.Sphere(prim)
            geom.GetRadiusAttr().Set(float(geom.GetRadiusAttr().Get()) * scale)
        elif prim.IsA(UsdGeom.Cube):
            # Existing cube half-extents live in a local scale operation.
            geom = UsdGeom.Cube(prim)
            geom.GetSizeAttr().Set(float(geom.GetSizeAttr().Get()) * scale)
        for attr in prim.GetAttributes():
            if attr.GetName().startswith("xformOp:translate") and attr.Get() is not None:
                attr.Set(scaled_vector(attr.Get(), scale))
        extent = prim.GetAttribute("extent")
        if extent and extent.HasAuthoredValueOpinion():
            extent.Set([Gf.Vec3f(*(float(v) * scale for v in point)) for point in extent.Get()])


def mark_material(stage, color):
    material = UsdShade.Material.Define(stage, "/Model/CalibratedMarkMaterial")
    shader = UsdShade.Shader.Define(stage, "/Model/CalibratedMarkMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def marking_mesh(stage, name, quads, material):
    mesh = UsdGeom.Mesh.Define(stage, "/Model/" + name)
    points = [Gf.Vec3f(*point) for quad in quads for point in quad]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * len(quads))
    mesh.CreateFaceVertexIndicesAttr(list(range(len(points))))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    # These printed marks intentionally have no collision or rigid-body API.
    return mesh


def band_quads(radius, z, width, start, end, count):
    points = [start + (end - start) * i / count for i in range(count + 1)]
    return [
        [
            (radius * math.cos(a), radius * math.sin(a), zz)
            for a, zz in (
                (left, z - width / 2),
                (right, z - width / 2),
                (right, z + width / 2),
                (left, z + width / 2),
            )
        ]
        for left, right in zip(points[:-1], points[1:])
    ]


SEGMENTS = {
    "a": (-0.5, 0.5, 0.5, 0.5),
    "b": (0.5, 0.5, 0.5, 0.0),
    "c": (0.5, 0.0, 0.5, -0.5),
    "d": (-0.5, -0.5, 0.5, -0.5),
    "e": (-0.5, 0.0, -0.5, -0.5),
    "f": (-0.5, 0.5, -0.5, 0.0),
    "g": (-0.5, 0.0, 0.5, 0.0),
}
DIGITS = {"2": "abged", "5": "afgcd"}


def number_quads(radius, z):
    """Two small 7-segment digits conform to the front cylindrical wall."""
    quads = []
    digit_width, digit_height, stroke = 0.0022, 0.0038, 0.00025
    for character, center_y in zip("25", (-0.0015, 0.0015)):
        for key in DIGITS[character]:
            x1, y1, x2, y2 = SEGMENTS[key]
            # Here the 2-D glyph's horizontal coordinate maps to cup-local Y.
            ys = [center_y + min(x1, x2) * digit_width, center_y + max(x1, x2) * digit_width]
            zs = [z + min(y1, y2) * digit_height, z + max(y1, y2) * digit_height]
            if x1 == x2:
                ys = [ys[0] - stroke / 2, ys[1] + stroke / 2]
            if y1 == y2:
                zs = [zs[0] - stroke / 2, zs[1] + stroke / 2]
            quad = []
            for y, zz in ((ys[0], zs[0]), (ys[1], zs[0]), (ys[1], zs[1]), (ys[0], zs[1])):
                quad.append((math.sqrt(max(0.0, radius**2 - y**2)), y, zz))
            quads.append(quad)
    return quads


def calibrate_marks(stage, params, color):
    vessel = params["liquid_vessel"]
    # A 0.1 mm exterior print offset prevents glass/print z-fighting.
    radius = params["half_size"][0] - 0.004 * params["fill_scale"] + 0.0001
    material = mark_material(stage, COLORS[color])
    marks = []
    for volume in (5, 10, 15, 20, 25):
        height = vessel["floor_m"] + volume * 1e-6 / vessel["section_area_m2"]
        is_fill = volume == 25
        name = "safe_fill_line_25ml" if is_fill else f"graduation_{volume}ml"
        marking_mesh(
            stage,
            name,
            band_quads(
                radius,
                height,
                0.0006 if is_fill else 0.0003,
                0 if is_fill else -0.28,
                math.tau if is_fill else 0.28,
                96 if is_fill else 16,
            ),
            material,
        )
        marks.append({"part": name, "volume_ml": volume, "local_z_m": height})
    label_z = vessel["fill_line_m"] - 0.0035
    marking_mesh(stage, "safe_fill_label_25", number_quads(radius + 0.00005, label_z), material)
    transmission = UsdShade.Shader(stage.GetPrimAtPath("/Model/glass/Material/Transmission"))
    transmission.SetSourceAsset(Sdf.AssetPath("fill_cup_glass.mdl"), "mdl")
    transmission.SetSourceAssetSubIdentifier("fill_cup_glass", "mdl")
    transmission.GetInput("diffuseColor").Set(Gf.Vec3f(0.95, 0.98, 1.0))
    if transmission.GetInput("tick_spacing_m"):
        transmission.GetPrim().RemoveProperty("inputs:tick_spacing_m")
    return marks


def build_calibrated(design, color):
    variant = f"25ml_{design}_clear_{color}"
    family = ROOT / "assets/models/containers/transfer_beaker/variants" / variant
    source = family / ("v2" if design in ("low_spout", "tall_spout", "heavy_wall") else "v1")
    target = family / f"v{VERSION}"
    if target.exists():
        manifest = json.loads((target / "asset.json").read_text())
        if manifest.get("author_script") != "scripts/build_assets/fill_cup_assets.py":
            raise FileExistsError(target)
        return target
    params_doc = yaml.safe_load((source / "parameters.yaml").read_text())
    params = params_doc["parameters"]
    original = copy.deepcopy(params)
    vessel = params["liquid_vessel"]
    original_volume = (
        math.pi * vessel["inner_radius_m"] ** 2 * (vessel["rim_m"] - vessel["floor_m"]) * 1e6
    )
    scale = (BRIM_ML / original_volume) ** (1 / 3)
    shutil.copytree(source, target)
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    bake_scale(stage, scale)
    for part in params["parts"]:
        for key in ("half_size", "position"):
            part[key] = [float(v) * scale for v in part[key]]
        if "contact_offset_m" in part:
            part["contact_offset_m"] *= scale
    for key in ("half_size", "center_of_mass_m"):
        if key in params:
            params[key] = [float(v) * scale for v in params[key]]
    for key in ("grasp_offset_m", "place_offset_m"):
        params[key] *= scale
    params["mass_kg"] *= scale**3
    params["inertia_diagonal_kg_m2"] = [
        float(v) * scale**5 for v in params["inertia_diagonal_kg_m2"]
    ]
    vessel = params["liquid_vessel"]
    for key in ("floor_m", "rim_m", "access_radius_m", "inner_radius_m"):
        vessel[key] *= scale
    vessel["pour_lips_m"] = [[float(v) * scale for v in point] for point in vessel["pour_lips_m"]]
    vessel["section_area_m2"] = math.pi * vessel["inner_radius_m"] ** 2
    vessel["brim_capacity_ml"] = BRIM_ML
    vessel["nominal_fill_ml"] = FILL_ML
    vessel["fill_line_m"] = vessel["floor_m"] + FILL_ML * 1e-6 / vessel["section_area_m2"]
    liquid = next(part for part in params["parts"] if part["name"] == "liquid")
    liquid_radius = vessel["inner_radius_m"] - 0.00012
    liquid["half_size"][:2] = [liquid_radius] * 2
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/liquid/geometry"))
    points = mesh.GetPointsAttr().Get()
    previous_radius = max(math.hypot(float(p[0]), float(p[1])) for p in points)
    radial_scale = liquid_radius / previous_radius
    mesh.GetPointsAttr().Set(
        [Gf.Vec3f(p[0] * radial_scale, p[1] * radial_scale, p[2]) for p in points]
    )
    liquid["position"][2] = vessel["floor_m"] + liquid["half_size"][2]
    stage.GetPrimAtPath("/Model/liquid").GetAttribute("xformOp:translate").Set(
        Gf.Vec3d(*liquid["position"])
    )
    # No scale survives at the rigid owner. Runtime mass data and USD agree.
    mass = UsdPhysics.MassAPI(stage.GetDefaultPrim())
    mass.CreateMassAttr(params["mass_kg"])
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*params.get("center_of_mass_m", (0, 0, 0))))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*params["inertia_diagonal_kg_m2"]))
    for prim in stage.Traverse():
        for key in ("contactOffset", "restOffset"):
            attr = prim.GetAttribute("physxCollision:" + key)
            if attr and attr.HasAuthoredValueOpinion():
                attr.Set(float(attr.Get()) * scale)
    params["fill_scale"] = scale
    marks = calibrate_marks(stage, params, color)
    del params["fill_scale"]
    (target / "fill_cup_glass.mdl").write_text(GLASS_MDL)
    stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (target / "parameters.yaml").write_text(yaml.safe_dump(params_doc, sort_keys=False))
    metadata = json.loads((target / "metadata.json").read_text())
    geometry = metadata["geometry"]
    for key in ("radius_m", "inner_radius_m", "height_m", "floor_m"):
        geometry[key] *= scale
    geometry.update(
        liquid_vessel=copy.deepcopy(vessel),
        brim_capacity_ml=BRIM_ML,
        calibrated_markings=marks,
        fill_fraction=FILL_ML / BRIM_ML,
    )
    for functional in metadata["passive"].get("functional", {}).values():
        for frame in functional.get("frame", ()):
            frame[:3] = [float(v) * scale for v in frame[:3]]
    metadata["passive"]["functional"]["safe_fill"] = dict(
        base_link="/Model",
        frame=[[0, 0, vessel["fill_line_m"], 1, 0, 0, 0]],
        consumer="25 mL exterior visual mark; height agrees with liquid_vessel section area",
    )
    metadata["calibration_revision"] = dict(
        version=VERSION,
        source_version=int(source.name[1:]),
        source_geometric_brim_ml=original_volume,
        isotropic_length_scale=scale,
        mass_scale=scale**3,
        inertia_scale=scale**5,
        source_mass_kg=original["mass_kg"],
        source_inertia_diagonal_kg_m2=original["inertia_diagonal_kg_m2"],
        source_section_area_m2=original["liquid_vessel"]["section_area_m2"],
        description="Bake all source geometry and lip colliders to 30 mL circular cavity; recompute area and marks from the same radius.",
    )
    metadata["limitations"] = [
        "Reduced cylindrical volume/retention model, not computational fluid dynamics.",
        "Visible glass source profile and 24 wall segments approximate the effective circular cavity.",
        "25 mL is the calibrated safe fill line; geometric brim/overflow capacity is 30 mL.",
        "Seven-segment 25 label and volume marks are pure visual prints without contact geometry.",
        "Asset collision, function and robot operation await candidate-specific verification.",
    ]
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    source_record = {
        "source_bundle": str(source.relative_to(ROOT)),
        "source_version": int(source.name[1:]),
        "source_sha256": {
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in ("asset.usd", "parameters.yaml", "metadata.json", "asset.json")
        },
        "source_parameters": original,
        "transformation": metadata["calibration_revision"],
    }
    (target / "calibration_source.json").write_text(json.dumps(source_record, indent=2) + "\n")
    manifest = json.loads((target / "asset.json").read_text())
    manifest.update(
        version=VERSION,
        author_script="scripts/build_assets/fill_cup_assets.py",
        acceptance=dict.fromkeys(("collision_overlay", "functions", "robot_video"), "not_checked"),
    )
    manifest["files"] = [
        "asset.usd",
        "parameters.yaml",
        "metadata.json",
        "fill_cup_glass.mdl",
        "calibration_source.json",
    ]
    (target / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(target / "asset.json")
    manifest = json.loads((target / "asset.json").read_text())
    manifest["dependencies"] = sorted(
        set(manifest["dependencies"])
        | {
            manifest["source"],
            manifest["license_file"],
            "../../../../laboratory_beaker/designs/ATTRIBUTION.txt",
        }
    )
    (target / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return target


def physical_fingerprint(folder):
    """Hash enabled collider attributes/ancestors and root physical data.

    Pure visual mesh/material additions are intentionally excluded. The entire
    parameter document is checked separately by the visual revision builder.
    """
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    keep = set()
    materials = set()
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        cursor = prim
        while cursor and cursor.GetPath() != Sdf.Path.absoluteRootPath:
            keep.add(str(cursor.GetPath()))
            cursor = cursor.GetParent()
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        if material:
            materials.add(str(material.GetPath()))
    records = []
    for path in sorted(keep | materials):
        prim = stage.GetPrimAtPath(path)
        attrs = {}
        for attr in prim.GetAttributes():
            name = attr.GetName()
            if (path in materials and name.startswith("physics:")) or (
                path in keep
                and (
                    prim.HasAPI(UsdPhysics.CollisionAPI)
                    or name.startswith(("xformOp", "physics:", "physx"))
                )
            ):
                attrs[name] = str(attr.Get())
        records.append(
            {
                "path": path,
                "type": str(prim.GetTypeName()),
                "schemas": list(prim.GetAppliedSchemas()),
                "attributes": attrs,
            }
        )
    encoded = json.dumps(records, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def contrast_underlay_material(stage):
    material = UsdShade.Material.Define(stage, "/Model/FillMarkUnderlayMaterial")
    shader = UsdShade.Shader.Define(stage, "/Model/FillMarkUnderlayMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.025, 0.03, 0.035))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.75)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def add_fill_mark_contrast(stage, vessel):
    material = contrast_underlay_material(stage)
    ring = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/safe_fill_line_25ml"))
    values = [tuple(map(float, point)) for point in ring.GetPointsAttr().Get()]
    quads = []
    for offset in range(0, len(values), 4):
        quad = []
        for x, y, z in values[offset : offset + 4]:
            old_radius = math.hypot(x, y)
            radius = old_radius - 0.00004
            quad.append(
                (
                    x * radius / old_radius,
                    y * radius / old_radius,
                    vessel["fill_line_m"] + (z - vessel["fill_line_m"]) * 1.8,
                )
            )
        quads.append(quad)
    marking_mesh(stage, "safe_fill_line_25ml_underlay", quads, material)

    label = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/safe_fill_label_25"))
    values = [tuple(map(float, point)) for point in label.GetPointsAttr().Get()]
    center_z = (min(p[2] for p in values) + max(p[2] for p in values)) / 2
    enlarged = []
    for x, y, z in values:
        radius = math.hypot(x, y)
        y *= 1.3
        enlarged.append((math.sqrt(radius**2 - y**2), y, center_z + (z - center_z) * 1.3))
    label.GetPointsAttr().Set([Gf.Vec3f(*point) for point in enlarged])
    quads = []
    for offset in range(0, len(enlarged), 4):
        points = enlarged[offset : offset + 4]
        radius = max(math.hypot(x, y) for x, y, _ in points) - 0.00004
        lo_y, hi_y = min(p[1] for p in points) - 0.00011, max(p[1] for p in points) + 0.00011
        lo_z, hi_z = min(p[2] for p in points) - 0.00011, max(p[2] for p in points) + 0.00011
        quads.append(
            [
                (math.sqrt(radius**2 - y**2), y, z)
                for y, z in ((lo_y, lo_z), (hi_y, lo_z), (hi_y, hi_z), (lo_y, hi_z))
            ]
        )
    marking_mesh(stage, "safe_fill_label_25_underlay", quads, material)


def build_visual_revision(design, color):
    family = (
        ROOT / "assets/models/containers/transfer_beaker/variants" / f"25ml_{design}_clear_{color}"
    )
    target = family / "v4"
    if target.exists():
        manifest = json.loads((target / "asset.json").read_text())
        if (
            manifest.get("author_script") != "scripts/build_assets/fill_cup_assets.py"
            or manifest.get("visual_revision") != 4
        ):
            raise FileExistsError(target)
        return target
    source_existed = (family / "v3").exists()
    source = build_calibrated(design, color)
    parameters = yaml.safe_load((source / "parameters.yaml").read_text())
    before = physical_fingerprint(source)
    source_hashes = {
        name: hashlib.sha256((source / name).read_bytes()).hexdigest()
        for name in ("asset.usd", "parameters.yaml", "metadata.json", "asset.json")
    }
    shutil.copytree(source, target)
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    (target / "fill_cup_optics.mdl").write_text(FRESNEL_GLASS_MDL)
    for path in ("/Model/glass/Material/Transmission", "/Model/glass/InnerMaterial/Transmission"):
        shader = UsdShade.Shader(stage.GetPrimAtPath(path))
        if not shader:
            raise ValueError(f"Expected source clear-glass shader: {path}")
        shader.SetSourceAsset(Sdf.AssetPath("fill_cup_optics.mdl"), "mdl")
        shader.SetSourceAssetSubIdentifier("fill_cup_glass", "mdl")
        shader.GetInput("diffuseColor").Set(Gf.Vec3f(1, 1, 1))
        shader.GetInput("opacity").Set(0.01)
    add_fill_mark_contrast(stage, parameters["parameters"]["liquid_vessel"])
    stage.GetRootLayer().Save()
    after = physical_fingerprint(target)
    if (
        before != after
        or (source / "parameters.yaml").read_bytes() != (target / "parameters.yaml").read_bytes()
    ):
        raise AssertionError("Visual-only candidate changed physical state or parameter document")
    for name, digest in source_hashes.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise AssertionError(f"Frozen v3 source changed during visual revision: {name}")
    record = dict(
        version=4,
        source_bundle=str(source.relative_to(ROOT)),
        source_version=3,
        source_sha256=source_hashes,
        parameters_byte_identical=True,
        source_physical_sha256=before,
        candidate_physical_sha256=after,
        physical_scope="Enabled authored collider attributes, ancestor transforms, rigid properties and bound physics materials.",
        changes=[
            "Local dielectric Fresnel glass on inner and outer surfaces (IOR 1.45).",
            "Dark narrow underlay around unchanged-height 25mL line and selected-colour print.",
            "Noncolliding 25 digits enlarged 1.3 times; line centre and fluid geometry unchanged.",
        ],
        optical_source="assets/shared/materials/electrorecovery_optics.mdl::bench_glass; shared file unchanged",
        validation="CPU physics equivalence only; native empty/filling/full state readability requires review.",
    )
    (target / "visual_revision_source.json").write_text(json.dumps(record, indent=2) + "\n")
    metadata = json.loads((target / "metadata.json").read_text())
    metadata["visual_revision"] = record
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = json.loads((target / "asset.json").read_text())
    manifest.update(
        version=4,
        visual_revision=4,
        acceptance=dict.fromkeys(("collision_overlay", "functions", "robot_video"), "not_checked"),
    )
    manifest["files"] += ["fill_cup_optics.mdl", "visual_revision_source.json"]
    (target / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(target / "asset.json")
    manifest = json.loads((target / "asset.json").read_text())
    manifest["dependencies"] = sorted(
        set(manifest["dependencies"])
        | {
            manifest["source"],
            manifest["license_file"],
            "../../../../laboratory_beaker/designs/ATTRIBUTION.txt",
        }
    )
    (target / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # v3 is an internal geometric calibration when authoring v4 from scratch.
    # Existing candidates are retained; newly generated intermediate files are
    # removed only after the final bundle's dependency validation succeeded.
    if not source_existed:
        shutil.rmtree(source)
    return target


def build(design, color, version=4):
    if version == 3:
        return build_calibrated(design, color)
    if version == 4:
        return build_visual_revision(design, color)
    raise ValueError("Fill cup revision must be 3 (calibration) or 4 (visual-only)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--design", choices=DESIGNS, default="low_plain")
    parser.add_argument("--color", choices=tuple(COLORS), default="white")
    parser.add_argument("--version", type=int, choices=(3, 4), default=4)
    args = parser.parse_args()
    bundles = [
        build(design, color, args.version)
        for design in (DESIGNS if args.all else (args.design,))
        for color in (COLORS if args.all else (args.color,))
    ]
    print(json.dumps([str(path.relative_to(ROOT)) for path in bundles], indent=2))


if __name__ == "__main__":
    main()
