"""Version only this apparatus' optical resources and rim descriptors.

Older versions, shared shaders, geometry, collisions and actuation remain intact.
The indicator still consumes the same engineered progress/plume channels.
"""

import json
import math
import os
import shutil
from pathlib import Path

import yaml
from pxr import Sdf, Usd, UsdGeom, UsdShade

from rbench.env.scene.assets import AssetLibrary
from scripts.build_assets.package import refresh_dependencies

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "assets"
MATERIALS = LIBRARY / "shared/burette_materials/v1"
MDL = """mdl 1.7;
import ::df::*;
import ::state::*;
import ::math::*;

// Same UV graduation convention as the source glass; opaque label omitted.
export material receiver_glass(
    uniform color diffuseColor = color(0.85),
    uniform float opacity = 0.06,
    uniform float tick_spacing_m = 0.01273
) = let {
    float3 uv = state::texture_coordinate(0);
    float u = math::frac(uv.x);
    float side = math::min(u, 1.0-u);
    float phase = math::frac((uv.y-0.003)/tick_spacing_m);
    bool printed = side < 0.016 && uv.y > 0.012 && uv.y < 0.105 && phase < 0.045;
} in material(
    thin_walled:true,
    surface:material_surface(scattering:df::weighted_layer(
        weight:printed ? 1.0 : 0.0,
        layer:df::diffuse_reflection_bsdf(tint:diffuseColor),
        base:df::fresnel_layer(ior:1.45,weight:0.5,
            layer:df::specular_bsdf(tint:color(0.995)),
            base:df::specular_bsdf(tint:color(0.997,0.999,1.0),mode:df::scatter_transmit))
    ))
);

export material receiver_inner_glass(
    uniform color diffuseColor=color(0.95,0.98,1.0),
    uniform float opacity=0.06
) = material(thin_walled:true,surface:material_surface(scattering:
    df::fresnel_layer(ior:1.45,weight:0.35,
        layer:df::specular_bsdf(tint:color(0.995)),
        base:df::specular_bsdf(tint:color(0.997,0.999,1.0),mode:df::scatter_transmit))
));

// diffuseColor.r=engineering indicator fraction, g=unmixed plume fraction.
// Opacity retains runtime visibility semantics; lower diffuse scattering makes
// the existing liquid volume transmissive instead of a painted solid cylinder.
export material indicator_solution(
    uniform color diffuseColor=color(0.0),
    uniform float opacity=0.65
) = let {
    float2 uv=float2(state::texture_coordinate(0).x,state::texture_coordinate(0).y);
    float bulk=math::clamp(float3(diffuseColor).x,0.0,1.0);
    float pending=math::clamp(float3(diffuseColor).y,0.0,1.0);
    float stripe=math::pow(0.5+0.5*math::cos(6.2831853*uv.x),5.0);
    float plume=pending*stripe*math::smoothstep(0.15,0.85,uv.y);
    color yellow=color(0.95,0.68,0.025);
    color green=color(0.075,0.53,0.10);
    color blue=color(0.025,0.17,0.80);
    color mixed=bulk<0.5 ? math::lerp(yellow,green,bulk*2.0)
        : math::lerp(green,blue,(bulk-0.5)*2.0);
    color tint=math::lerp(mixed,blue,plume);
} in material(thin_walled:true,surface:material_surface(scattering:
    df::weighted_layer(weight:math::clamp(opacity*0.30,0.0,0.30),
        layer:df::diffuse_reflection_bsdf(tint:tint),
        base:df::specular_bsdf(tint:color(0.65)+0.35*tint,mode:df::scatter_transmit))
));

export material clear_water(
    uniform color diffuseColor=color(1),
    uniform float opacity=0.025
) = material(thin_walled:true,surface:material_surface(scattering:
    df::fresnel_layer(ior:1.333,weight:0.65,
        layer:df::specular_bsdf(tint:color(0.995)),
        base:df::specular_bsdf(tint:color(0.997,0.999,1.0),mode:df::scatter_transmit))
));
"""


def write_materials():
    MATERIALS.mkdir(parents=True, exist_ok=True)
    p = MATERIALS / "optics.mdl"
    if p.exists() and p.read_text() != MDL:
        raise FileExistsError("Refusing to mutate existing optical resource version")
    p.write_text(MDL)
    (MATERIALS / "source.json").write_text(
        json.dumps(
            {
                "license": "Apache-2.0",
                "source": "Original apparatus-local derivatives of repository marked_glass, titration_solution and electrorecovery_optics MDLs.",
                "changes": [
                    "Remove source opaque identification rectangle while retaining graduations.",
                    "Use neutral specular glass/water transmission and reduce indicator diffuse weight.",
                    "Preserve exact engineered indicator colors and unmixed-plume mapping.",
                ],
                "limits": [
                    "Reduced visual material, no measured absorption/optical assay.",
                    "Native initial/endpoint/overdose and mixing readability must be checked.",
                ],
            },
            indent=2,
        )
        + "\n"
    )


def set_shader(stage, path, folder, name):
    shader = UsdShade.Shader(stage.GetPrimAtPath(path))
    if not shader:
        raise ValueError(f"Missing expected source shader: {path}")
    shader.SetSourceAsset(Sdf.AssetPath(os.path.relpath(MATERIALS / "optics.mdl", folder)), "mdl")
    shader.SetSourceAssetSubIdentifier(name, "mdl")


def rim_descriptor(stage):
    """Use a conservative azimuthal upper-envelope rather than max bbox alone."""
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/glass/geometry"))
    points = [tuple(float(v) for v in p) for p in mesh.GetPointsAttr().Get()]
    zmin, zmax = min(p[2] for p in points), max(p[2] for p in points)
    radius = sorted(math.hypot(x, y) for x, y, z in points)[int(0.80 * len(points))]
    # Source revolved wall has about 60 angular samples. Thirty sectors keep
    # full coverage without assigning a source vertex to an empty narrow bin.
    sector_count = 30
    sectors = [[] for _ in range(sector_count)]
    for x, y, z in points:
        if math.hypot(x, y) < radius * 0.90 or z < zmin + 0.50 * (zmax - zmin):
            continue
        a = math.atan2(y, x) % (2 * math.pi)
        sectors[min(sector_count - 1, int(a / (2 * math.pi) * sector_count))].append(z)
    if any(not values for values in sectors):
        raise ValueError("Source rim lacks full angular coverage; requires explicit authoring")
    envelope = [max(values) for values in sectors]
    return dict(
        rim_m=min(envelope),
        outer_height_m=zmax - zmin,
        source_geometry=dict(
            path="/Model/glass/geometry",
            method="minimum of 30 angular-sector upper envelopes, outer-wall vertices above half height; source revolved wall has approximately 60 angular samples; conservative containment descriptor for these source shapes",
            angular_sectors=sector_count,
            rim_envelope_min_m=min(envelope),
            rim_envelope_max_m=max(envelope),
            bbox_z_min_m=zmin,
            bbox_z_max_m=zmax,
        ),
    )


def receiver_candidate(design="low_spout", color="white"):
    base = LIBRARY / "models/containers/pipetting_beaker/variants" / f"200ml_{design}_clear_{color}"
    source, target = base / "v2", base / "v3"
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target)
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    descriptor = rim_descriptor(stage)
    set_shader(stage, "/Model/glass/Material/Transmission", target, "receiver_glass")
    set_shader(stage, "/Model/glass/InnerMaterial/Transmission", target, "receiver_inner_glass")
    set_shader(stage, "/Model/liquid/Material/Transmission", target, "indicator_solution")
    stage.GetRootLayer().Save()
    payload = yaml.safe_load((target / "parameters.yaml").read_text())
    payload["parameters"]["liquid_vessel"].update(descriptor)
    (target / "parameters.yaml").write_text(yaml.safe_dump(payload, sort_keys=False))
    metadata = json.loads((target / "metadata.json").read_text())
    metadata["geometry"]["liquid_vessel"].update(descriptor)
    metadata["visual"]["optical_revision"] = (
        "Version3: no opaque identification patch; graduations retained, neutral glass and lower diffuse liquid. Native acceptance pending."
    )
    metadata["passive"]["functions"] = [
        "fixed receiving vessel",
        "open burette access",
        "volume-linked liquid level and engineered indicator display",
    ]
    metadata["passive"]["functional"]["opening"]["consumer"] = (
        "BuretteTitrationTask receiver_vessel capacity, outlet alignment, level and indicator rendering; no pipette-tip ray."
    )
    metadata["acceptance"] = {k: "not_checked" for k in ["geometry", "functions", "robot"]}
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = json.loads((target / "asset.json").read_text())
    manifest.update(
        version=3,
        author_script="scripts/build_assets/burette_optics.py",
        modification="Apparatus-local glass/indicator shader revision and geometry-derived rim descriptors; original geometry, collision and source attribution preserved.",
    )
    (target / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(target / "asset.json")
    AssetLibrary.verify_bundle(target)
    return source, target


def fixture_candidate(design="slab_foot", texture="smooth_satin", color="ivory"):
    base = LIBRARY / "models/containers/burette_fixture/variants" / f"{design}_{texture}_{color}"
    source, target = base / "v1", base / "v2"
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target)
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    for name in ["liquid", "droplet", "stream"]:
        set_shader(stage, f"/Model/{name}/Optical/Shader", target, "clear_water")
    stage.GetRootLayer().Save()
    metadata = json.loads((target / "metadata.json").read_text())
    metadata["visual"]["optical_revision"] = (
        "Version2: neutral colorless titrant, droplet and stream; original glass and graduations retained."
    )
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = json.loads((target / "asset.json").read_text())
    manifest.update(
        version=2,
        author_script="scripts/build_assets/burette_optics.py",
        modification="Apparatus-local neutral water shader; all geometry and physics unchanged.",
    )
    (target / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(target / "asset.json")
    AssetLibrary.verify_bundle(target)
    return source, target
