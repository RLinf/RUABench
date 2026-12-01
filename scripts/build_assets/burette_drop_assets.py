"""Version fixture geometry for conserved, visible discrete titrant parcels.

Copies portable fixturev3 to newv4; never overwrites an old version or resource.
The passive stopcock and receiving-beaker bundles are not modified.
"""

import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.assets import AssetLibrary
from scripts.build_assets.burette_assets import LIBRARY, lathe
from scripts.build_assets.burette_package import immutable_write
from scripts.build_assets.electrorecovery_finish import beveled_box
from scripts.build_assets.geometry import parts as author_parts
from scripts.build_assets.mixing_assets import part
from scripts.build_assets.package import refresh_dependencies, write_json

MATERIALS = LIBRARY / "shared/burette_materials/v2"
INNER, OUTER, BOTTOM, HEIGHT, STOCK, UNIT = 0.005, 0.008, 0.245, 0.26, 10.0, 0.001
MDL = """mdl 1.7;
import ::df::*; import ::math::*;
// Neutral process surfaces. Finite diffuse weights are a declared contrast
// approximation; they never encode endpoint, timing readiness or extra mass.
export material column_water(uniform color diffuseColor=color(0.92), uniform float opacity=1.0)
=material(thin_walled:true,surface:material_surface(scattering:df::weighted_layer(
 weight:math::clamp(opacity*0.015,0.0,0.015),layer:df::diffuse_reflection_bsdf(tint:diffuseColor),
 base:df::fresnel_layer(ior:1.333,weight:1.0,layer:df::specular_bsdf(tint:color(.995)),
 base:df::specular_bsdf(tint:color(.997),mode:df::scatter_transmit)))));
export material falling_water(uniform color diffuseColor=color(0.45), uniform float opacity=0.95)
=material(thin_walled:true,surface:material_surface(scattering:df::weighted_layer(
 weight:math::clamp(opacity*0.06,0.0,0.06),layer:df::diffuse_reflection_bsdf(tint:diffuseColor),
 base:df::fresnel_layer(ior:1.333,weight:1.0,layer:df::specular_bsdf(tint:color(.995)),
 base:df::specular_bsdf(tint:color(.994),mode:df::scatter_transmit)))));
export material meniscus_water(uniform color diffuseColor=color(0.18), uniform float opacity=0.9)
=material(thin_walled:true,surface:material_surface(scattering:df::weighted_layer(
 weight:math::clamp(opacity*0.22,0.0,0.22),layer:df::diffuse_reflection_bsdf(tint:diffuseColor),
 base:df::fresnel_layer(ior:1.333,weight:1.0,layer:df::specular_bsdf(tint:color(.99)),
 base:df::specular_bsdf(tint:color(.997),mode:df::scatter_transmit)))));
"""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resources():
    immutable_write(MATERIALS / "optics.mdl", MDL.encode())
    source = dict(
        license="Apache-2.0",
        source="Original apparatus-local derivatives of repository water optical models.",
        author_script="scripts/build_assets/burette_drop_assets.py",
        scope="Colorless specular parcel surfaces and neutral meniscus contrast. Small diffuse terms are an engineering visibility approximation, not calibrated absorption or a goal signal.",
        hydraulic=dict(
            inner_radius_m=INNER, column_height_m=HEIGHT, bottom_m=BOTTOM, initial_ml=STOCK
        ),
        source_fixture="portable burette_fixture v3; source/license/attribution dependencies retained",
    )
    immutable_write(MATERIALS / "source.json", (json.dumps(source, indent=2) + "\n").encode())


def set_translation(stage, path, position):
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    op = next(o for o in xf.GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeTranslate)
    op.Set(
        Gf.Vec3d(*position)
        if op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
        else Gf.Vec3f(*position)
    )


def set_box_scale(stage, path, half):
    op = next(
        o
        for o in UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()
        if o.GetOpType() == UsdGeom.XformOp.TypeScale
    )
    op.Set(Gf.Vec3f(*half))


def optical(stage, base, folder, identifier, color, opacity):
    material = UsdShade.Material.Define(stage, base + "/Optical")
    shader = UsdShade.Shader.Define(stage, base + "/Optical/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath(os.path.relpath(MATERIALS / "optics.mdl", folder)), "mdl")
    shader.SetSourceAssetSubIdentifier(identifier, "mdl")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(base + "/geometry")).Bind(material)


def curved_tick(stage, name, index, data):
    angle = 0.60 if index % 5 == 0 else 0.35 if index % 2 == 0 else 0.20
    radius = OUTER + 0.000045
    xmin, xmax = radius * math.cos(angle), radius
    center = (xmin + xmax) / 2
    data["position"] = [center, 0, BOTTOM + HEIGHT - index * 0.000001 / (math.pi * INNER**2)]
    data["half_size"] = [(xmax - xmin) / 2, radius * math.sin(angle), 0.00030]
    base = "/Model/" + name
    set_translation(stage, base, data["position"])
    old = stage.GetPrimAtPath(base + "/geometry")
    material = UsdShade.MaterialBindingAPI(old).ComputeBoundMaterial()[0]
    stage.RemovePrim(base + "/geometry")
    mesh = UsdGeom.Mesh.Define(stage, base + "/geometry")
    points = []
    for z in (-0.00030, 0.00030):
        for i in range(25):
            theta = -angle + 2 * angle * i / 24
            points.append(Gf.Vec3f(radius * math.cos(theta) - center, radius * math.sin(theta), z))
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * 24)
    mesh.CreateFaceVertexIndicesAttr([v for i in range(24) for v in (i, i + 1, i + 26, i + 25)])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def build(design="slab_foot", texture="smooth_satin", color="ivory", *, target_path=None):
    parent = LIBRARY / f"models/containers/burette_fixture/variants/{design}_{texture}_{color}"
    source = parent / "v3"
    target = parent / "v4" if target_path is None else Path(target_path).resolve()
    if target_path is not None and target.parent != parent.resolve():
        raise ValueError("Private build target must be a sibling of the immutable source version")
    if target.exists():
        raise FileExistsError(target)
    original = AssetLibrary.verify_bundle(source)
    before = {p.name: sha(p) for p in source.iterdir() if p.is_file()}
    staging = Path(tempfile.mkdtemp(prefix=".discrete-", dir=parent))
    try:
        shutil.copytree(source, staging, dirs_exist_ok=True)
        payload = yaml.safe_load((staging / "parameters.yaml").read_text())
        params = payload["parameters"]
        indexed = {p["name"]: p for p in params["parts"]}
        stage = Usd.Stage.Open(str(staging / "asset.usd"))
        indexed["glass"]["half_size"][:2] = [OUTER, OUTER]
        material = UsdShade.MaterialBindingAPI(
            stage.GetPrimAtPath("/Model/glass/geometry")
        ).ComputeBoundMaterial()[0]
        lathe(
            stage,
            "/Model/glass",
            [
                (0.004, -0.158),
                (0.006, -0.148),
                (OUTER, -0.130),
                (OUTER, 0.130),
                (0.0095, 0.132),
                (0.008, 0.134),
                (INNER, 0.130),
                (INNER, -0.130),
                (0.0035, -0.149),
                (0.0025, -0.158),
            ],
        )
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/Model/glass/geometry")).Bind(
            material
        )
        indexed["liquid"]["half_size"][:2] = [INNER, INNER]
        UsdGeom.Cylinder(stage.GetPrimAtPath("/Model/liquid/geometry")).GetRadiusAttr().Set(INNER)
        optical(stage, "/Model/liquid", staging, "column_water", (0.92, 0.92, 0.92), 1.0)
        for i in range(32):
            p = indexed[f"wall_{i:02d}"]
            theta = i * 2 * math.pi / 32
            p["half_size"] = [0.0015, 0.00080, HEIGHT / 2]
            p["position"] = [0.0065 * math.cos(theta), 0.0065 * math.sin(theta), 0.375]
            set_translation(stage, "/Model/" + p["name"], p["position"])
            set_box_scale(stage, "/Model/" + p["name"] + "/geometry", p["half_size"])
        for name, p in indexed.items():
            if name.startswith("pad_"):
                p["half_size"] = [0.011, 0.0025, 0.011]
                p["position"][1] = -0.0105 if "front" in name else 0.0105
                set_translation(stage, "/Model/" + name, p["position"])
                set_box_scale(stage, "/Model/" + name + "/collision_geometry", p["half_size"])
                beveled_box(stage, "/Model/" + name, p["half_size"], bevel=0.001)
            if name.startswith("tick_"):
                curved_tick(stage, name, int(name.split("_")[1]), p)
        for name in ("droplet", "stream"):
            indexed[name]["visible"] = False
            indexed[name]["opacity"] = 0.0
            UsdGeom.Imageable(stage.GetPrimAtPath("/Model/" + name)).MakeInvisible()
        visuals = [
            part(
                name,
                (UNIT, UNIT, UNIT),
                (0, 0, 0.12),
                (0.45, 0.45, 0.45),
                shape="sphere",
                collision=False,
                visible=False,
                opacity=0.0,
            )
            for name in ["nozzle_bead", *[f"droplet_{i}" for i in range(8)]]
        ]
        visuals.append(
            part(
                "meniscus",
                (INNER, INNER, 0.00015),
                (0, 0, BOTTOM),
                (0.18, 0.18, 0.18),
                shape="cylinder",
                collision=False,
                visible=False,
                opacity=0.0,
            )
        )
        author_parts(stage, "/Model", visuals)
        for p in visuals:
            optical(
                stage,
                "/Model/" + p["name"],
                staging,
                "meniscus_water" if p["name"] == "meniscus" else "falling_water",
                p["color"],
                0.0,
            )
        # A thin curved annulus sits slightly above the bulk cap; no coincident
        # full disks and no Z parenting to the stretched bulk liquid cylinder.
        lathe(
            stage,
            "/Model/meniscus",
            [
                (INNER - 0.00028, 0.000025),
                (INNER - 0.00016, 0.000065),
                (INNER - 0.000035, 0.00014),
                (INNER, 0.00010),
                (INNER - 0.000035, 0.000025),
            ],
        )
        optical(stage, "/Model/meniscus", staging, "meniscus_water", (0.18, 0.18, 0.18), 0.0)
        params["parts"].extend(visuals)
        column = dict(
            inner_radius_m=INNER,
            column_height_m=HEIGHT,
            bottom_m=BOTTOM,
            initial_ml=STOCK,
            visual_unit_radius_m=UNIT,
        )
        params["burette_column"] = column
        stage.GetRootLayer().Save()
        (staging / "parameters.yaml").write_text(yaml.safe_dump(payload, sort_keys=False))
        meta = json.loads((staging / "metadata.json").read_text())
        meta["source_portability_revision"] = meta.pop("portability_revision", {})
        meta["payload_revision"] = dict(
            source_asset=f"{original['asset_id']}@3",
            scope="New narrow true bore, matching native wall/pad geometry and conserved-particle display interface; not byte-equivalent to v3.",
        )
        meta["geometry"]["hydraulic"].update(
            column_inner_radius_m=INNER,
            column_capacity_ml=math.pi * INNER**2 * HEIGHT * 1e6,
            initial_titrant_ml=STOCK,
            column_bottom_m=BOTTOM,
            column_height_m=HEIGHT,
        )
        meta["geometry"]["burette_column"] = column
        meta["visual"]["parcel_interface"] = dict(
            parts=[p["name"] for p in visuals if p["name"] != "meniscus"],
            unit_sphere_radius_m=UNIT,
            unit_sphere_volume_ml=4 / 3 * math.pi * UNIT**3 * 1e6,
            scale="uniform=(parcel_ml/unit_sphere_volume_ml)**(1/3)",
            zero_volume="opacity0; no zero scale",
            mass="render-only; no independent dose source",
            legacy_hidden=["droplet", "stream"],
        )
        meta["visual"]["meniscus_interface"] = dict(
            part="meniscus",
            translation="column_bottom_m + actual reservoir_ml/section_area",
            geometry="thin neutral annular surface edge,25to140micrometres above bulk cap",
            separate_sibling=True,
            ready_signal=False,
        )
        meta["visual"]["graduations"] = dict(
            spacing_ml=1.0,
            spacing_m=0.000001 / (math.pi * INNER**2),
            style="unlabelled downward burette scale, major every5mL",
            zero_local_z_m=BOTTOM + HEIGHT,
            twenty_ml_local_z_m=BOTTOM + HEIGHT - 20e-6 / (math.pi * INNER**2),
            surface_radius_m=OUTER + 0.000045,
        )
        meta["visual"]["optical_revision"] = (
            "v4 new local water/parcel/meniscus materials inshared v2; receiver materials unchanged."
        )
        meta["acceptance"] = {k: "not_checked" for k in ("geometry", "functions", "robot")}
        write_json(staging / "metadata.json", meta)
        manifest = json.loads((staging / "asset.json").read_text())
        extra = os.path.relpath(MATERIALS / "source.json", staging)
        manifest.update(
            version=4,
            author_script="scripts/build_assets/burette_drop_assets.py",
            revision_source=extra,
            modification="New ID10mm/10mL column, matching32wall and4clamp geometries, calibrated curvedgraduations, unitradius1mm noncolliding sphere slots and height-driven meniscus. Old portable source/license chain retained; no new native acceptance.",
            acceptance={
                k: "not_checked" for k in ("collision_overlay", "functions", "robot_video")
            },
        )
        manifest["provenance_dependencies"] = sorted(
            set(manifest.get("provenance_dependencies", [])) | {extra}
        )
        write_json(staging / "asset.json", manifest)
        refresh_dependencies(staging / "asset.json")
        AssetLibrary.verify_bundle(staging)
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    assert all(sha(source / name) == h for name, h in before.items())
    return dict(
        design=design,
        source=str(source.relative_to(LIBRARY)),
        bundle=str(target.relative_to(LIBRARY)),
        parameters=str((target / "parameters.yaml").relative_to(LIBRARY)),
        source_files_unchanged=True,
        usd_sha256=sha(target / "asset.usd"),
        column=column,
    )


SOLID_MATERIALS = LIBRARY / "shared/burette_materials/v3"
PARTS = ["nozzle_bead", *[f"droplet_{i}" for i in range(8)]]
SOLID_MDL = """mdl 1.7;
import ::df::*;
// Closed sphere water: refraction uses the actual material IOR. Opacity is
// binary cutout for render visibility, not a pigment or a dose multiplier.
export material solid_water(
    uniform color diffuseColor=color(1.0),
    uniform float opacity=1.0
) = material(
    thin_walled:false,
    ior:color(1.333),
    surface:material_surface(scattering:df::specular_bsdf(
        tint:diffuseColor,
        mode:df::scatter_reflect_transmit)),
    geometry:material_geometry(cutout_opacity:opacity>0.0 ? 1.0 : 0.0)
);
"""


def write_water_material():
    immutable_write(SOLID_MATERIALS / "optics.mdl", SOLID_MDL.encode())
    source = dict(
        license="Apache-2.0",
        source="Original pure-water MDL using the standard specular reflect/transmit BSDF.",
        author_script="scripts/build_assets/burette_drop_optics.py",
        reference="https://raytracing-docs.nvidia.com/mdl/handbook/mdl_handbook/mdl_handbook.260601.LTR.pdf",
        scope="Closed spheres have materialIOR1.333, neutral unittransmission, binary visibilitycutout. No extra diffuse/rim/emission, no geometric enlargement, no flow/score change.",
    )
    immutable_write(SOLID_MATERIALS / "source.json", (json.dumps(source, indent=2) + "\n").encode())


CONTRAST_MATERIALS = LIBRARY / "shared/burette_materials/v4"
CONTRAST_MDL = """mdl 1.7;
import ::df::*;
// Engineering visibility enhancement for small, otherwise clear water parcels.
// The neutral diffuse lobe is not a physical claim of cloudy titrant.
export material solid_water(
    uniform color diffuseColor=color(1.0),
    uniform float opacity=1.0
) = material(
    thin_walled:false,
    ior:color(1.333),
    surface:material_surface(scattering:df::weighted_layer(
        weight:0.35,
        layer:df::diffuse_reflection_bsdf(tint:color(0.85)),
        base:df::specular_bsdf(tint:diffuseColor,
            mode:df::scatter_reflect_transmit))),
    geometry:material_geometry(cutout_opacity:opacity>0.0 ? 1.0 : 0.0)
);
"""


def write_contrast_material():
    immutable_write(CONTRAST_MATERIALS / "optics.mdl", CONTRAST_MDL.encode())
    provenance = dict(
        license="Apache-2.0",
        source="Original neutral parcel-contrast MDL using standard MDL BSDFs.",
        author_script="scripts/build_assets/burette_drop_contrast.py",
        approximation="35 percent neutral light-gray diffuse reflection plus solid IOR1.333 specular reflect/transmit. Engineered visibility, not real titrant turbidity.",
        scope="Only nozzle_bead and droplet_0..7. No geometry, scale, liquid column, meniscus, receiver, valve, transport, mass or score change.",
    )
    immutable_write(
        CONTRAST_MATERIALS / "source.json", (json.dumps(provenance, indent=2) + "\n").encode()
    )
    return provenance


def optical_delta(before, after, names):
    a, b = [Usd.Stage.Open(str(folder / "asset.usd")) for folder in (before, after)]
    assert [str(p.GetPath()) for p in a.TraverseAll()] == [
        str(p.GetPath()) for p in b.TraverseAll()
    ]
    changes = []
    for p in a.TraverseAll():
        q = b.GetPrimAtPath(p.GetPath())
        assert p.GetTypeName() == q.GetTypeName()
        assert p.GetMetadata("apiSchemas") == q.GetMetadata("apiSchemas")
        assert [x.GetName() for x in p.GetProperties()] == [x.GetName() for x in q.GetProperties()]
        for value in p.GetAttributes():
            other = q.GetAttribute(value.GetName())
            assert value.GetTimeSamples() == other.GetTimeSamples()
            if value.Get() != other.Get():
                changes.append((str(p.GetPath()), value.GetName()))
        for value in p.GetRelationships():
            assert value.GetTargets() == q.GetRelationship(value.GetName()).GetTargets()
    allowed_paths = {f"/Model/{name}/Optical/Shader" for name in names}
    allowed_fields = {
        "info:mdl:sourceAsset",
        "info:mdl:sourceAsset:subIdentifier",
        "inputs:diffuseColor",
    }
    assert all(path in allowed_paths and field in allowed_fields for path, field in changes), (
        changes
    )
    assert (before / "parameters.yaml").read_bytes() == (after / "parameters.yaml").read_bytes()
    return changes


def validate_target(folder, version):
    manifest = AssetLibrary.verify_bundle(folder)
    assert manifest["version"] == version
    assert manifest["license"] == "Apache-2.0"
    p = yaml.safe_load((folder / "parameters.yaml").read_text())["parameters"]
    assert p["burette_column"] == dict(
        inner_radius_m=0.005,
        column_height_m=0.26,
        bottom_m=0.245,
        initial_ml=10.0,
        visual_unit_radius_m=0.001,
    )
    indexed = {part["name"]: part for part in p["parts"]}
    for name in [*PARTS, "meniscus"]:
        assert indexed[name]["collision"] is False
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    assert (
        UsdGeom.Cylinder(stage.GetPrimAtPath("/Model/liquid/geometry")).GetRadiusAttr().Get()
        == 0.005
    )
    for name in [*PARTS, *(["liquid"] if version >= 6 else [])]:
        shader = UsdShade.Shader(stage.GetPrimAtPath(f"/Model/{name}/Optical/Shader"))
        assert shader.GetSourceAssetSubIdentifier("mdl") == "solid_water"
        assert tuple(shader.GetInput("diffuseColor").Get()) == (1.0, 1.0, 1.0)
        asset = shader.GetSourceAsset("mdl")
        expected_materials = (
            CONTRAST_MATERIALS if version == 7 and name in PARTS else SOLID_MATERIALS
        )
        assert (folder / asset.path).resolve() == (expected_materials / "optics.mdl").resolve()
    if version == 5:
        shader = UsdShade.Shader(stage.GetPrimAtPath("/Model/liquid/Optical/Shader"))
        assert shader.GetSourceAssetSubIdentifier("mdl") == "column_water"
    assert (
        UsdShade.Shader(
            stage.GetPrimAtPath("/Model/meniscus/Optical/Shader")
        ).GetSourceAssetSubIdentifier("mdl")
        == "meniscus_water"
    )
    for name in PARTS:
        assert indexed[name]["shape"] == "sphere" and indexed[name]["half_size"] == [0.001] * 3
        assert (
            UsdGeom.Sphere(stage.GetPrimAtPath(f"/Model/{name}/geometry")).GetRadiusAttr().Get()
            == 0.001
        )
        assert not any(
            q.HasAPI(UsdPhysics.CollisionAPI) or q.HasAPI(UsdPhysics.MassAPI)
            for q in Usd.PrimRange(stage.GetPrimAtPath("/Model/" + name))
        )
    return manifest


def author_final(record, version, *, reuse_existing=False, target_path=None):
    source = LIBRARY / record["bundle"]
    parent = source.parent
    target = Path(target_path) if target_path is not None else source.with_name(f"v{version}")
    if target.parent.resolve() != parent.resolve():
        raise ValueError("Private target must stay beside its source variant")
    if target.exists():
        if not reuse_existing:
            raise FileExistsError("Refuse unexpectedly existing final target " + str(target))
        validate_target(target, version)
        return target, "reused_existing", []
    work = Path(tempfile.mkdtemp(prefix=".refinement-final-", dir=parent))
    # The v4 author accepts a nonexistent same-level destination. Keep this
    # parent as a journal and publish only the final selectedversion directory.
    geometry = work.with_name(work.name + "-geometry")
    candidate = work.with_name(work.name + "-candidate")
    work.rmdir()
    try:
        source4 = source.with_name("v4")
        if source4.exists():
            AssetLibrary.verify_bundle(source4)
            shutil.copytree(source4, geometry)
            geometry_source = f"{json.loads((source4 / 'asset.json').read_text())['asset_id']}@4"
        else:
            build(record["design"], record["texture"], record["color"], target_path=geometry)
            geometry_source = record["asset"]
        shutil.copytree(geometry, candidate)
        stage = Usd.Stage.Open(str(candidate / "asset.usd"))
        names = [*PARTS, *(["liquid"] if version >= 6 else [])]
        # Preserve the accepted baseline's USDC save history as well as its
        # scene semantics. These are private writes, never intermediate assets.
        passes = (
            [
                (PARTS, SOLID_MATERIALS, True),
                (["liquid"], SOLID_MATERIALS, True),
                (PARTS, CONTRAST_MATERIALS, False),
            ]
            if version == 7
            else [(names, SOLID_MATERIALS, True)]
        )
        for pass_names, materials, initialize in passes:
            for name in pass_names:
                shader = UsdShade.Shader(stage.GetPrimAtPath(f"/Model/{name}/Optical/Shader"))
                shader.SetSourceAsset(
                    Sdf.AssetPath(os.path.relpath(materials / "optics.mdl", candidate)), "mdl"
                )
                if initialize:
                    shader.SetSourceAssetSubIdentifier("solid_water", "mdl")
                    shader.GetInput("diffuseColor").Set(Gf.Vec3f(1, 1, 1))
            stage.GetRootLayer().Save()
        changes = optical_delta(geometry, candidate, names)
        manifest = json.loads((candidate / "asset.json").read_text())
        revision_materials = CONTRAST_MATERIALS if version == 7 else SOLID_MATERIALS
        extra = os.path.relpath(revision_materials / "source.json", candidate)
        manifest.update(
            version=version,
            author_script="scripts/build_assets/burette_fixture_series.py",
            revision_source=extra,
            modification=f"Finalselectedv{version} refinement from retainedv3: approvedv4 ID10mm/10mLgeometry andunitparcels,then solidwater spheres"
            + (" andclosedbulk." if version >= 6 else ".")
            + (
                " Nineparcel spheres additionally use neutral35percentdiffuse engineeringcontrast,notphysicalturbidity."
                if version == 7
                else ""
            )
            + " Intermediate geometry/optical stages remainprivate,notextraattributecombinations. No individualvariant native/humanacceptance implied.",
            acceptance={
                k: "not_checked" for k in ("collision_overlay", "functions", "robot_video")
            },
        )
        manifest["provenance_dependencies"] = sorted(
            set(manifest.get("provenance_dependencies", []))
            | {extra, os.path.relpath(SOLID_MATERIALS / "source.json", candidate)}
        )
        write_json(candidate / "asset.json", manifest)
        metadata = json.loads((candidate / "metadata.json").read_text())
        metadata["refinement_series_revision"] = dict(
            source_asset=record["asset"],
            geometry_source_asset=geometry_source,
            geometry_recipe="scripts.build_assets.burette_drop_assets.build",
            selected_version=version,
            private_intermediate_stages=True,
        )
        metadata["optical_payload_revision"] = dict(
            changed_parts=names,
            pure_water_IOR=1.333,
            thin_walled=False,
            extra_contrast=version == 7,
            neutral_diffuse_weight=0.35 if version == 7 else 0.0,
            engineering_approximation="Neutral parcel visibility; not real titrant turbidity"
            if version == 7
            else None,
        )
        metadata["visual"]["optical_revision"] = (
            f"Finalv{version}: solidwater spheres"
            + ("+closedbulk" if version >= 6 else ";bulk staysv2")
            + (
                ";onlynineparcels neutral35percentdiffuse engineeringcontrast"
                if version == 7
                else ""
            )
            + ";meniscus staysv2. Allfluidvolume-derivedgeometry andscoring unchangedbyoptics."
        )
        metadata["acceptance"] = {k: "not_checked" for k in ("geometry", "functions", "robot")}
        write_json(candidate / "metadata.json", metadata)
        refresh_dependencies(candidate / "asset.json")
        validate_target(candidate, version)
        if target.exists():
            raise FileExistsError("Refuse to overwrite concurrently created target " + str(target))
        candidate.rename(target)
        return target, "authored_final_only", changes
    finally:
        for folder in (geometry, candidate, work):
            if folder.exists():
                shutil.rmtree(folder)
