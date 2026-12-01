"""Build the current noncolliding leak-water display from the source mesh.

Source preparation and the final optical finish share one offline command.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "assets/shared/effects/liquid_flow/leak/v4"
PATCH_COLOR = (0.22, 0.40, 0.52)
FLOW_COLOR = (0.38, 0.60, 0.72)
SURFACE_OPACITY = 0.58
_BASE_MATERIAL = """mdl 1.7;
import ::df::*;
import ::math::*;
import ::state::*;

// Qualitative grey-blue visibility aid, not a claim that pure water is blue.
// Opacity is the continuous scattering weight consumed by SceneObject.apply_visual.
// No cutout, extra transparent sheet, animated normal, or hidden wet perimeter.
export material visible_water(
    uniform color diffuseColor = color(0.22, 0.40, 0.52),
    uniform float opacity = 0.0,
    uniform float edge_strength = 0.0,
    uniform float reflection_weight = 0.08
) = let {
    float3 uv = state::texture_coordinate(0);
    float2 xy = float2(uv.x - 0.5, uv.y - 0.5);
    float edge = math::smoothstep(0.43, 0.5, math::length(xy));
    color tint = diffuseColor * (1.0 - edge_strength * edge);
} in material(
    thin_walled: true,
    surface: material_surface(
        scattering: df::weighted_layer(
            weight: reflection_weight,
            layer: df::microfacet_ggx_smith_bsdf(
                roughness_u: 0.24, roughness_v: 0.24,
                tint: color(0.9), mode: df::scatter_reflect
            ),
            base: df::weighted_layer(
                weight: opacity,
                layer: df::diffuse_reflection_bsdf(tint: tint),
                base: df::specular_bsdf(
                    tint: color(0.94), mode: df::scatter_transmit
                )
            )
        )
    )
);
"""


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _author_geometry(target):
    target = Path(target).resolve()
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(SOURCE, target)
    (target / "visible_water.mdl").write_text(_BASE_MATERIAL)
    shutil.copyfile(ROOT / "LICENSE", target / "LICENSE")
    data = yaml.safe_load((target / "parameters.yaml").read_text())
    params = data["parameters"]
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    for part in params["parts"]:
        name = part["name"]
        color = PATCH_COLOR if name == "patch" else FLOW_COLOR
        part["color"] = list(color)
        part["collision"] = False
        prim = stage.GetPrimAtPath(f"/Model/{name}")
        assert not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim))
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/Model/{name}/geometry"))
        # Keep stream length exactly 0.18m for LiquidTask's dynamic length scaling.
        # Smaller drops read as local highlights rather than a necklace of beads.
        factor = (2 / 3, 2 / 3, 1) if name == "stream" else (0.45, 0.45, 0.45)
        if name != "patch":
            points = [
                Gf.Vec3f(*(p[i] * factor[i] for i in range(3))) for p in mesh.GetPointsAttr().Get()
            ]
            mesh.GetPointsAttr().Set(points)
            mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
            part["half_size"] = [v * factor[i] for i, v in enumerate(part["half_size"])]
        for suffix in ("Shader", "Transmission"):
            shader = UsdShade.Shader(stage.GetPrimAtPath(f"/Model/{name}/Material/{suffix}"))
            shader.GetInput("diffuseColor").Set(Gf.Vec3f(*color))
            shader.GetInput("opacity").Set(0.0)
            if suffix == "Shader":
                shader.GetInput("roughness").Set(0.24)
            else:
                shader.SetSourceAsset(Sdf.AssetPath("visible_water.mdl"), "mdl")
                shader.SetSourceAssetSubIdentifier("visible_water", "mdl")
                shader.CreateInput("edge_strength", Sdf.ValueTypeNames.Float).Set(
                    0.14 if name == "patch" else 0.0
                )
                shader.CreateInput("reflection_weight", Sdf.ValueTypeNames.Float).Set(0.08)
        # Prevent initial zero-opacity highlights before the first visual update.
        UsdGeom.Imageable(prim).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    params["color"] = list(FLOW_COLOR)
    params["liquid_patch"]["surface_opacity"] = SURFACE_OPACITY
    stage.GetRootLayer().Save()
    (target / "parameters.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    metadata = json.loads((target / "metadata.json").read_text())
    metadata["source"] = "assets/shared/effects/liquid_flow/leak/v4"
    metadata["visual"] = {
        "attributes": {
            "design": "flat_radial_surface",
            "texture": "soft_wet_sheen",
            "color": "grey_blue",
        },
        "patch_color_rgb": PATCH_COLOR,
        "stream_color_rgb": FLOW_COLOR,
        "surface_opacity": SURFACE_OPACITY,
        "material": "visible_water.mdl; continuous transmission plus subdued rough reflection",
        "motion_consumer": "LiquidTask.visual_commands -> SceneObject.apply_visual",
        "parts": [p["name"] for p in params["parts"]],
    }
    metadata["surface_display"] = {
        "geometry": "Exactly the v4 single coplanar circular top; no extra rim, bottom, overlay or irregular wet area",
        "placement": "Existing volume-linked thickness and 0.1mm floor clearance; unchanged",
        "readability": "Grey-blue scattering with 0.58 optical weight and a subtle darkening inside the boundary",
        "physics": "All eight parts noncolliding, no mass/joint/score changes",
        "validation": "CPU authoring and runtime material-consumer checks only; native rendering pending",
    }
    write_json(target / "metadata.json", metadata)
    manifest = {
        "asset_id": "leak_water_readable_grey_blue",
        "version": 5,
        "category": "fixture",
        "parameters": "parameters.yaml",
        "metadata": "metadata.json",
        "usd": "asset.usd",
        "files": ["asset.usd", "parameters.yaml", "metadata.json", "visible_water.mdl", "LICENSE"],
        "units": "m_kg_s",
        "license": "Apache-2.0",
        "license_file": "LICENSE",
        "source": "../v4",
        "author_script": "scripts/build_assets/leak_water.py",
        "dependencies": ["visible_water.mdl"],
        "acceptance": {
            "collision_overlay": "no_colliders_cpu_verified",
            "functions": "native_not_checked",
            "robot_video": "not_checked",
        },
    }
    write_json(target / "asset.json", manifest)
    return target


DESTINATION = ROOT / "assets/shared/effects/liquid_flow/leak/v6"
COLOR = (0.10, 0.26, 0.34)
OPACITY = 0.30
MATERIAL = """mdl 1.7;
import ::df::*;
import ::math::*;
import ::state::*;

// Deliberately visible grey-blue water with continuous optical transmission.
// Ripples are subtle static surface detail, not CFD or an animated splash.
export material visible_water(
    uniform color diffuseColor = color(0.10, 0.26, 0.34),
    uniform float opacity = 0.0,
    uniform float edge_strength = 0.0,
    uniform float reflection_weight = 0.045,
    uniform float ripple_strength = 0.0
) = let {
    float3 uv = state::texture_coordinate(0);
    float2 xy = float2(uv.x - 0.5, uv.y - 0.5);
    float radius = math::length(xy);
    float edge = math::smoothstep(0.43, 0.5, radius);
    color tint = diffuseColor * (1.0 - edge_strength * edge);
    float fade = math::smoothstep(0.015, 0.045, radius)
        * (1.0 - math::smoothstep(0.22, 0.38, radius));
    float wave = math::sin(radius * 70.0);
    float slope = ripple_strength * wave * fade;
    float2 direction = xy / math::max(radius, 0.001);
    float3 bumped_normal = math::normalize(state::normal()
        + slope * direction.x * state::texture_tangent_u(0)
        + slope * direction.y * state::texture_tangent_v(0));
    float roughness = 0.22 + 0.03 * wave * fade;
} in material(
    thin_walled: true,
    surface: material_surface(
        scattering: df::weighted_layer(
            weight: reflection_weight,
            layer: df::microfacet_ggx_smith_bsdf(
                roughness_u: roughness, roughness_v: roughness,
                tint: color(0.9), mode: df::scatter_reflect
            ),
            base: df::weighted_layer(
                weight: opacity,
                layer: df::diffuse_reflection_bsdf(tint: tint),
                base: df::specular_bsdf(
                    tint: color(0.90), mode: df::scatter_transmit
                )
            )
        )
    ),
    geometry: material_geometry(normal: bumped_normal)
);
"""


def author(target):
    target = _author_geometry(target)
    (target / "visible_water.mdl").write_text(MATERIAL)
    params_path = target / "parameters.yaml"
    params = yaml.safe_load(params_path.read_text())
    params["parameters"]["liquid_patch"]["surface_opacity"] = OPACITY
    for part in params["parameters"]["parts"]:
        if part["name"] == "patch":
            part["color"] = list(COLOR)
    params_path.write_text(yaml.safe_dump(params, sort_keys=False))
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    for name in ("stream", *(f"drop{i}" for i in range(6)), "patch"):
        optical = UsdShade.Shader(stage.GetPrimAtPath(f"/Model/{name}/Material/Transmission"))
        optical.GetInput("reflection_weight").Set(0.045)
        optical.CreateInput("ripple_strength", Sdf.ValueTypeNames.Float).Set(
            0.035 if name == "patch" else 0.0
        )
        if name == "patch":
            optical.GetInput("edge_strength").Set(0.18)
            for suffix in ("Transmission", "Shader"):
                shader = UsdShade.Shader(stage.GetPrimAtPath(f"/Model/{name}/Material/{suffix}"))
                shader.GetInput("diffuseColor").Set(Gf.Vec3f(*COLOR))
    stage.GetRootLayer().Save()
    metadata_path = target / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["visual"].update(patch_color_rgb=COLOR, surface_opacity=OPACITY)
    metadata["visual"]["attributes"]["texture"] = "subtle_radial_wet_sheen"
    metadata["surface_display"]["readability"] = (
        "Darker grey-blue scattering with 0.30 weight; table texture transmits; restrained radial normal detail"
    )
    metadata["surface_display"]["ripple_scope"] = (
        "Static shading only: no mesh displacement, animation, extra plane, fluid or damage-model change"
    )
    metadata["native_feedback"] = (
        "v5 preview-r3 was too pale and diffuse despite translucency enabled; v6 pending native inspection"
    )
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    manifest_path = target / "asset.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(version=6, author_script="scripts/build_assets/leak_water.py")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return target


def audit(target):
    before = Usd.Stage.Open(str(SOURCE / "asset.usd"))
    after = Usd.Stage.Open(str(target / "asset.usd"))
    a, b = (s.GetPrimAtPath("/Model/patch/geometry") for s in (before, after))
    for name in ("points", "faceVertexCounts", "faceVertexIndices", "normals", "extent"):
        assert a.GetAttribute(name).Get() == b.GetAttribute(name).Get()
    assert not any(
        p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI)
        for p in after.Traverse()
    )
    _, _, missing = UsdUtils.ComputeAllDependencies(str(target / "asset.usd"))
    assert not missing
    return {
        "patch_topology_and_normals_unchanged": True,
        "colliders_and_rigidbodies": 0,
        "missing_dependencies": [],
        "color": COLOR,
        "opacity": OPACITY,
        "static_normal_ripple_max_slope": 0.035,
        "translucency_enabled_in_reference_run": True,
        "native_status": "pending; source and geometry audit is not rendered appearance validation",
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(target.iterdir())
            if p.is_file()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = audit(author(args.output))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
