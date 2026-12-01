"""Parametric missing separation fixtures, reusing native geometry and joints."""

import argparse
import json
import math

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import (
    COLORS,
    DESIGNS,
    ROOT,
    TEXTURES,
    finish,
    optical,
    part,
)
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import outline_mesh, register, vessel

PROFILES = {
    "pear": [
        (0, 0.004),
        (0.012, 0.010),
        (0.030, 0.024),
        (0.060, 0.028),
        (0.085, 0.024),
        (0.110, 0.016),
        (0.125, 0.016),
    ],
    "long_pear": [
        (0, 0.004),
        (0.015, 0.010),
        (0.040, 0.023),
        (0.075, 0.026),
        (0.105, 0.020),
        (0.135, 0.016),
    ],
    "conical": [(0, 0.004), (0.020, 0.013), (0.080, 0.029), (0.115, 0.029)],
    "cylindrical": [(0, 0.004), (0.015, 0.024), (0.115, 0.024)],
    "wide_pear": [
        (0, 0.004),
        (0.012, 0.012),
        (0.035, 0.031),
        (0.060, 0.031),
        (0.080, 0.022),
        (0.105, 0.018),
    ],
}
VALVES = ("bar", "oval", "wing", "round", "faceted")
STANDS = ("two_post", "rear_frame", "round_base", "wide_feet", "four_post")


def profile_mesh(stage, path, profile, *, hollow=False):
    n = 64
    pts = []
    faces = []
    uv = []
    paths = [[(z, r + 0.0012) for z, r in profile], profile] if hollow else [profile]
    for shell, rings in enumerate(paths):
        start = len(pts)
        for z, r in rings:
            pts.extend(
                (r * math.cos(i * 2 * math.pi / n), r * math.sin(i * 2 * math.pi / n), z)
                for i in range(n)
            )
            uv.extend((i / n, z if hollow else z / profile[-1][0]) for i in range(n))
        for j in range(len(rings) - 1):
            for i in range(n):
                face = [
                    start + j * n + i,
                    start + j * n + (i + 1) % n,
                    start + (j + 1) * n + (i + 1) % n,
                    start + (j + 1) * n + i,
                ]
                faces.append(list(reversed(face)) if hollow and shell else face)
    m = len(profile)
    if hollow:
        for j in (0, m - 1):
            for i in range(n):
                face = [
                    j * n + i,
                    j * n + (i + 1) % n,
                    m * n + j * n + (i + 1) % n,
                    m * n + j * n + i,
                ]
                faces.append(face if j == 0 else list(reversed(face)))
    else:
        faces += [list(reversed(range(n))), list(range((m - 1) * n, m * n))]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        uv
    )
    mesh.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    if hollow:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
    return mesh


def funnel(design, color, folder):
    profile = PROFILES[design]
    height = profile[-1][0]
    radius = max(r for z, r in profile)
    params = dict(
        half_size=[radius + 0.002, radius + 0.002, height / 2],
        parts=[
            part("glass", [radius, radius, height / 2], [0, 0, height / 2], collision=False),
            part("closed_tap_seat", [0.004, 0.004, 0.0005], [0, 0, -0.0005], shape="cylinder"),
            part("liquid", [radius, radius, height / 2], [0, 0, 0], collision=False),
            part(
                "liquid_surface",
                [radius, radius, 0.0001],
                [0, 0, 0.02],
                shape="cylinder",
                collision=False,
            ),
            part(
                "phase_surface",
                [radius, radius, 0.0001],
                [0, 0, 0.01],
                shape="cylinder",
                collision=False,
            ),
            part(
                "outlet", [0.004, 0.004, 0.0125], [0, 0, -0.0125], shape="cylinder", collision=False
            ),
        ],
        liquid_vessel=dict(
            visual_model="separation_column",
            profile_m=profile,
            radius_m=radius,
            height_m=height,
            floor_m=0,
        ),
    )
    author(
        folder / "asset.usd",
        EntitySpec("separator", "static", "template/compound", (0, 0, 0), params),
        "compound",
    )
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    stage.RemovePrim("/Model/glass/geometry")
    profile_mesh(stage, "/Model/glass/geometry", profile, hollow=True)
    stage.GetPrimAtPath("/Model/glass").GetAttribute("xformOp:translate").Set(Gf.Vec3d(0))
    optical(stage, "/Model/glass", folder, "marked_glass", COLORS[color], 0.10)
    stage.RemovePrim("/Model/liquid/geometry")
    profile_mesh(stage, "/Model/liquid/geometry", [(z, max(0.001, r - 0.0003)) for z, r in profile])
    optical(stage, "/Model/liquid", folder, "separation_solution", (0.2, 0.5, 0), 0.7)
    for name in ("liquid_surface", "phase_surface"):
        stage.RemovePrim("/Model/" + name + "/geometry")
        profile_mesh(stage, "/Model/" + name + "/geometry", [(-0.0001, radius), (0.0001, radius)])
        optical(
            stage,
            "/Model/" + name,
            folder,
            "science_process",
            (0.10, 0.60, 0.68) if name == "liquid_surface" else (0.44, 0.12, 0.62),
            0.65,
        )
    optical(stage, "/Model/outlet", folder, "science_process", (0.85, 0.90, 0.94), 0.12)
    stage.GetRootLayer().Save()
    return (
        params,
        dict(profile_m=profile, height_m=height, body_radius_m=radius),
        [
            "open receiving mouth",
            "visible phase boundary",
            "gravity drainage through separately actuated stopcock",
        ],
    )


def valve(design, color):
    grip = part("handle", [0.013, 0.015, 0.020], [0.15, -0.05, 0], COLORS[color])
    if design == "oval":
        grip.update(half_size=[0.013, 0.018, 0.020])
    elif design == "wing":
        grip["half_size"] = [0.020, 0.012, 0.018]
    elif design == "round":
        grip.update(shape="cylinder", half_size=[0.019, 0.019, 0.016])
    elif design == "faceted":
        grip["half_size"] = [0.016, 0.016, 0.019]
    params = dict(
        axis=[1, 0, 0],
        angle_limits_rad=[-1.65, 0.03],
        initial_angle_rad=0,
        mass_kg=0.035,
        half_size=[0.17, 0.075],
        joint_stiffness=0,
        joint_damping=0.08,
        effort_limit_nm=0.5,
        handle_offset_m=[0.15, -0.05, 0],
        moving_parts=[
            part(
                "spindle",
                [0.004, 0.004, 0.080],
                [0.075, 0, 0],
                (0.6, 0.62, 0.65),
                shape="cylinder",
                orientation_wxyz=[2**-0.5, 0, 2**-0.5, 0],
                contact_offset_m=0.0005,
            ),
            part("lever", [0.004, 0.025, 0.004], [0.15, -0.025, 0], (0.6, 0.62, 0.65)),
            grip,
        ],
        fixed_parts=[
            part(
                "body_top",
                [0.010, 0.010, 0.003],
                [0, 0, 0.009],
                (0.87, 0.88, 0.86),
                contact_offset_m=0.0005,
            ),
            part(
                "body_bottom",
                [0.010, 0.010, 0.003],
                [0, 0, -0.009],
                (0.87, 0.88, 0.86),
                contact_offset_m=0.0005,
            ),
            part(
                "body_left",
                [0.010, 0.002, 0.006],
                [0, -0.008, 0],
                (0.87, 0.88, 0.86),
                contact_offset_m=0.0005,
            ),
            part(
                "body_right",
                [0.010, 0.002, 0.006],
                [0, 0.008, 0],
                (0.87, 0.88, 0.86),
                contact_offset_m=0.0005,
            ),
            part(
                "outlet_tip",
                [0.003, 0.003, 0.002],
                [0, 0, -0.014],
                (0.8, 0.84, 0.86),
                shape="cylinder",
                collision=False,
            ),
        ],
    )
    return (
        params,
        dict(axis=[1, 0, 0], angle_limits_rad=[-1.65, 0.03], handle_radius_m=0.05),
        [
            "bilateral handle grasp",
            "quarter-turn opening",
            "held flow control",
            "quarter-turn closure",
        ],
    )


def stand(design, color):
    items = [part("base", [0.075, 0.065, 0.006], [0, 0, 0.006], COLORS[color])]
    posts = [(-0.075, -0.035), (-0.075, 0.035)]
    if design == "rear_frame":
        posts = [(-0.075, -0.045), (-0.075, 0.045)]
    if design == "four_post":
        posts = [(x, y) for x in (-0.075, -0.10) for y in (-0.035, 0.035)]
    if design == "round_base":
        items[0].update(shape="cylinder", half_size=[0.09, 0.09, 0.006])
        posts = [(-0.075, 0.035)]
    if design == "wide_feet":
        items[0]["half_size"] = [0.09, 0.065, 0.006]
    for i, (x, y) in enumerate(posts):
        items.append(part("post_" + str(i), [0.005, 0.005, 0.105], [x, y, 0.111], COLORS[color]))
    items += [
        part("mount_arm", [0.008, 0.040, 0.004], [-0.075, 0, 0.207], COLORS[color]),
        part("rear_arm", [0.038, 0.005, 0.004], [-0.037, 0.035, 0.207], COLORS[color]),
    ]
    # A compact ring supports the funnel without a projecting jaw in the
    # robot wrist's quarter-turn sweep.
    ring_radius = {
        "two_post": 0.029,
        "rear_frame": 0.029,
        "round_base": 0.035,
        "wide_feet": 0.030,
        "four_post": 0.027,
    }[design]
    for i in range(20):
        a = i * 2 * math.pi / 20
        items.append(
            part(
                f"clamp_{i}",
                [0.003, 0.0049, 0.004],
                [ring_radius * math.cos(a), ring_radius * math.sin(a), 0.207],
                COLORS[color],
                orientation_wxyz=[math.cos(a / 2), 0, 0, math.sin(a / 2)],
            )
        )
    return (
        dict(half_size=[0.09, 0.065, 0.112], parts=items),
        dict(height_m=0.22, matching_funnel=dict(zip(STANDS, PROFILES, strict=True))[design]),
        ["fixed fixture mounting", "receiver and valve access"],
    )


def build(family, design, texture, color):
    category = {
        "separatory_funnel": "containers",
        "separation_stand": "furniture",
        "separation_stopcock": "mechanisms",
        "collection_beaker": "containers",
    }[family]
    variant = f"{design}_{texture}_{color}"
    folder = ROOT / f"assets/models/{category}/{family}/variants/{variant}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "asset.usd").unlink(missing_ok=True)
    kind = "hinge" if family == "separation_stopcock" else "compound"
    if family == "separatory_funnel":
        params, geometry, functions = funnel(design, color, folder)
    elif family == "collection_beaker":
        params, geometry, functions = vessel(folder, design, color, "50ml")
        params["liquid_vessel"].pop("indicator")
        geometry["liquid_vessel"] = params["liquid_vessel"]
        stage = Usd.Stage.Open(str(folder / "asset.usd"))
        optical(stage, "/Model/liquid", folder, "science_process", (0.44, 0.12, 0.62), 0.65)
        stage.GetRootLayer().Save()
    else:
        params, geometry, functions = (valve if kind == "hinge" else stand)(design, color)
        author(
            folder / "asset.usd",
            EntitySpec(
                family,
                "mechanism" if kind == "hinge" else "static",
                "template/" + kind,
                (0, 0, 0),
                params,
            ),
            kind,
        )
        stage = Usd.Stage.Open(str(folder / "asset.usd"))
        visible = (
            [
                dict(p, name="moving/" + p["name"])
                for p in params["moving_parts"]
                if p["name"] == "handle"
            ]
            if kind == "hinge"
            else params["parts"]
        )
        finish(stage, visible, folder, texture, color, family, design)
        if kind == "hinge" and design in ("oval", "faceted"):
            grip = next(p for p in params["moving_parts"] if p["name"] == "handle")
            outline_mesh(stage, "/Model/moving/handle/geometry", grip["half_size"], design)
        stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/" + kind, parameters=params), sort_keys=False)
    )
    metadata = dict(
        physics=dict(role="mechanism" if kind == "hinge" else "static"),
        geometry=geometry,
        visual=dict(attributes=dict(design=design, texture=texture, color=color)),
        active={},
        passive=dict(functions=functions),
        limitations=[
            "Reduced volume/phase model, not CFD.",
            "Stopcock has a robot-accessible extended lever; it is not an exact commercial replica.",
        ],
    )
    if kind == "hinge":
        metadata["passive"]["functional"] = dict(
            handle=dict(
                base_link="/Model/moving",
                frame=[[*params["handle_offset_m"], 1, 0, 0, 0]],
                consumer="native HingeSkill and measured angle_rad",
            )
        )
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = dict(
        asset_id=family + "_" + variant,
        version=1,
        category={"containers": "container", "furniture": "furniture", "mechanisms": "mechanism"}[
            category
        ],
        family=family,
        variant=variant,
        parameters="parameters.yaml",
        metadata="metadata.json",
        usd="asset.usd",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
        units="m_kg_s",
        license="Apache-2.0",
        author_script="scripts/build_assets/separation_assets.py",
        acceptance=dict(
            collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
        ),
    )
    if family == "collection_beaker":
        manifest.update(
            license="CC-BY-NC-4.0 AND Apache-2.0",
            source="../../../../laboratory_beaker/designs/source.json",
            license_file="../../../../laboratory_beaker/designs/DATA_LICENSE.txt",
        )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    if family == "collection_beaker":
        manifest = json.loads((folder / "asset.json").read_text())
        manifest["dependencies"] += [
            manifest["source"],
            manifest["license_file"],
            "../../../../laboratory_beaker/designs/ATTRIBUTION.txt",
        ]
        (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    bundles = []
    for family, designs, textures in [
        ("separatory_funnel", tuple(PROFILES), ("clear",)),
        ("separation_stopcock", VALVES, TEXTURES),
        ("separation_stand", STANDS, TEXTURES),
        ("collection_beaker", DESIGNS, ("clear",)),
    ]:
        for d in designs if a.all else designs[:1]:
            for t in textures if a.all else textures[:1]:
                for c in COLORS if a.all else ("white",):
                    bundles.append(build(family, d, t, c))
    register(bundles)
    print("Built", len(bundles), "separation fixtures")


if __name__ == "__main__":
    main()
