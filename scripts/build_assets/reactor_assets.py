"""Connected benchtop jacketed vessels, reusing native laboratory components."""

import argparse
import json

import yaml
from pxr import Sdf, Usd, UsdShade

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.dispensing_assets import tube
from scripts.build_assets.geometry import author, parts
from scripts.build_assets.mixing_assets import COLORS, ROOT, TEXTURES, finish, optical, part
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register
from scripts.build_assets.science_assets import DESIGNS
from scripts.build_assets.separation_assets import profile_mesh

REFERENCE = "https://www.radleys.com/range/reactor-ready-flex-lab-reactor/"


def build(design, texture, color, version=5):
    variant = f"{design}_{texture}_{color}"
    folder = ROOT / f"assets/models/furniture/process_reactor/variants/{variant}/v{version}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    if path.exists():
        raise FileExistsError(path)
    steel = (0.46, 0.49, 0.51)
    dark = (0.055, 0.065, 0.07)
    items = [
        part("base", [0.125, 0.105, 0.009], [0.075, 0.13, 0.809], COLORS[color]),
        part("vessel", [0.064, 0.064, 0.085], [0.1, 0.13, 0.935], collision=False),
        part("inner_vessel", [0.057, 0.057, 0.081], [0.1, 0.13, 0.936], collision=False),
        part("contents", [0.055, 0.055, 0.056], [0.1, 0.13, 0.912], collision=False),
        part("lid", [0.065, 0.065, 0.006], [0.1, 0.13, 1.026], COLORS[color], shape="cylinder"),
        part("flange", [0.067, 0.067, 0.004], [0.1, 0.13, 1.017], steel, collision=False),
        part("lower_rim", [0.064, 0.064, 0.002], [0.1, 0.13, 0.86], steel, collision=False),
        part("saddle", [0.047, 0.047, 0.016], [0.1, 0.13, 0.834], dark, shape="cylinder"),
        part("motor", [0.023, 0.022, 0.032], [0.1, 0.13, 1.105], COLORS[color]),
        part("motor_cap", [0.024, 0.023, 0.004], [0.1, 0.13, 1.14], dark),
        part("coupling", [0.009, 0.009, 0.014], [0.1, 0.13, 1.059], dark, shape="cylinder"),
        tube("shaft", [0.1, 0.13, 0.876], [0.1, 0.13, 1.075], 0.0025),
        part("impeller", [0.029, 0.004, 0.006], [0.1, 0.13, 0.887], steel),
        tube("probe", [0.126, 0.145, 0.884], [0.126, 0.145, 1.055], 0.002),
        part("probe_gland", [0.006, 0.006, 0.010], [0.126, 0.145, 1.040], dark, shape="cylinder"),
    ]
    if design == "low_base":
        posts = [(-0.02, 0.13)]
    elif design == "twin_rod":
        posts = [(-0.015, 0.065), (-0.015, 0.195)]
    elif design == "rear_frame":
        posts = [(-0.025, 0.045), (-0.025, 0.215)]
    elif design == "round_base":
        posts = [(-0.018, 0.13), (0.04, 0.225)]
        items[0].update(shape="cylinder", half_size=[0.125, 0.125, 0.009])
    else:
        posts = [(-0.035, 0.035), (-0.035, 0.225)]
        items[0]["half_size"] = [0.13, 0.115, 0.009]
    for i, (x, y) in enumerate(posts):
        items += [
            tube(f"post{i}", [x, y, 0.818], [x, y, 1.142], 0.0055),
            part(f"post_foot{i}", [0.011, 0.011, 0.004], [x, y, 0.822], steel, shape="cylinder"),
            tube(f"vessel_arm{i}", [x, y, 1.017], [0.036, 0.13, 1.017], 0.006),
            tube(f"motor_arm{i}", [x, y, 1.105], [0.077, 0.13, 1.105], 0.005),
            part(f"clamp{i}", [0.01, 0.01, 0.009], [x, y, 1.017], dark),
        ]
    if design in ("rear_frame", "wide_base"):
        items.append(tube("crossbar", [*posts[0], 1.142], [*posts[-1], 1.142], 0.0055))
    # Ports terminate in connected, restrained hoses; no disconnected floating pipework.
    for i, z in enumerate((0.882, 0.988)):
        items += [
            tube(f"jacket_port{i}", [0.10, 0.069, z], [0.10, 0.043, z], 0.005),
            part(
                f"hose_coupling{i}", [0.008, 0.008, 0.008], [0.10, 0.044, z], dark, shape="sphere"
            ),
        ]
        points = [
            [0.10, 0.043, z],
            [0.09, 0.015, z],
            [0.045, 0.005, z - 0.015],
            [0.015, 0.055, 0.854 + i * 0.025],
        ]
        for j, (a, b) in enumerate(zip(points, points[1:])):
            hose = tube(f"hose{i}_{j}", a, b, 0.0045)
            hose["color"] = list(dark)
            items.append(hose)
        items.append(
            part(
                f"hose_seat{i}",
                [0.009, 0.009, 0.009],
                [0.015, 0.055, 0.854 + i * 0.025],
                dark,
                shape="sphere",
            )
        )
    items.append(
        part("circulation_block", [0.018, 0.018, 0.033], [0.015, 0.055, 0.851], COLORS[color])
    )
    # Two lid glands preserve a recognizable feed/sample connection without adding tasks.
    for i, (x, y) in enumerate(((0.074, 0.108), (0.125, 0.105))):
        items += [
            tube(f"lid_port{i}", [x, y, 1.026], [x, y, 1.056], 0.004),
            part(f"port_cap{i}", [0.006, 0.006, 0.004], [x, y, 1.057], dark, shape="cylinder"),
        ]
    params = dict(parts=items, half_size=[0.18, 0.25, 0.35], refined_visuals=True)
    author(
        path, EntitySpec("reactor", "static", "template/compound", (0, 0, 0), params), "compound"
    )
    stage = Usd.Stage.Open(str(path))
    finish(
        stage,
        [p for p in items if p["name"] in ("base", "lid", "motor", "circulation_block")],
        folder,
        texture,
        color,
        "process_reactor",
        design,
    )
    profiles = {
        "vessel": [
            (-0.085, 0.043),
            (-0.081, 0.055),
            (-0.071, 0.064),
            (0.078, 0.064),
            (0.085, 0.063),
        ],
        "inner_vessel": [
            (-0.081, 0.037),
            (-0.078, 0.049),
            (-0.067, 0.057),
            (0.079, 0.057),
            (0.084, 0.058),
        ],
        "flange": [(-0.004, 0.064), (0.004, 0.064)],
        "lower_rim": [(-0.002, 0.060), (0.002, 0.060)],
    }
    if design == "twin_rod":
        profiles["vessel"][1] = (-0.076, 0.059)
    if design == "rear_frame":
        profiles["vessel"][-2] = (0.065, 0.064)
        profiles["vessel"][-1] = (0.085, 0.060)
    if design == "wide_base":
        profiles["vessel"][2] = (-0.068, 0.066)
        profiles["vessel"][-2] = (0.078, 0.066)
    for name, profile in profiles.items():
        stage.RemovePrim(f"/Model/{name}/geometry")
        profile_mesh(stage, f"/Model/{name}/geometry", profile, hollow=True)
        if name in ("vessel", "inner_vessel"):
            optical(
                stage,
                f"/Model/{name}",
                folder,
                "science_process",
                (0.9, 0.95, 0.97),
                0.12 if name == "vessel" else 0.045,
            )
        else:
            optical(stage, f"/Model/{name}", folder, "science_process", steel, 1)
    for item in items:
        name = item["name"]
        if name.startswith(("post", "vessel_arm", "motor_arm", "lid_port")) or name in (
            "shaft",
            "probe",
            "impeller",
            "crossbar",
        ):
            shader = UsdShade.Shader(stage.GetPrimAtPath(f"/Model/{name}/Material/Shader"))
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.8)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.25)
    # Closed dished bottoms are part of the vessel, separated from the liquid surface.
    for name, z, radius in (("outer_bottom", 0.85, 0.043), ("inner_bottom", 0.8545, 0.037)):
        p = part(name, [radius, radius, 0.001], [0.1, 0.13, z], shape="cylinder")
        parts(stage, "/Model", [p])
        items.append(p)
        optical(stage, f"/Model/{name}", folder, "science_process", (0.9, 0.95, 0.97), 0.12)
    stage.RemovePrim("/Model/contents/geometry")
    profile_mesh(
        stage,
        "/Model/contents/geometry",
        [(-0.056, 0.037), (-0.050, 0.051), (-0.043, 0.055), (0.056, 0.055)],
    )
    optical(stage, "/Model/contents", folder, "science_process", (0.68, 0.82, 0.86), 0.35)
    # Explicit reflective edges make the wall readable without painting glass opaque.
    for name in ("vessel", "inner_vessel"):
        stage.GetPrimAtPath(f"/Model/{name}/geometry").CreateAttribute(
            "primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool
        ).Set(True)
    stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    meta = dict(
        physics=dict(role="static"),
        visual=dict(attributes=dict(design=design, texture=texture, color=color)),
        geometry=dict(
            units="m",
            footprint_m=[0.26, 0.25],
            height_m=0.348,
            reference=REFERENCE,
            reused_source="assets/models/furniture/compound/parameters/compound_reactor_2.yaml",
        ),
        active={},
        passive=dict(
            functions=[
                "fixed jacketed vessel and connected support",
                "delayed-model liquid appearance",
            ]
        ),
        limitations=[
            "Fixed assembly: no robot lid removal, valve operation, stirring drive or CFD is declared.",
            "Hoses and stirrer represent the installed apparatus; thermofluid and agitation are lumped model assumptions.",
            "Adapted benchtop proportions, not a manufacturer digital twin.",
            "Task41 retains the earlier crystallization-display asset; this revision targets tasks38–40.",
        ],
    )
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = dict(
        asset_id="process_reactor_" + variant,
        version=version,
        family="process_reactor",
        variant=variant,
        category="furniture",
        units="m_kg_s",
        usd="asset.usd",
        parameters="parameters.yaml",
        metadata="metadata.json",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
        license="Apache-2.0",
        author_script="scripts/build_assets/reactor_assets.py",
        acceptance=dict.fromkeys(("collision_overlay", "functions", "robot_video"), "not_checked"),
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--version", type=int, default=5)
    args = parser.parse_args()
    bundles = []
    for d in DESIGNS if args.all else DESIGNS[:1]:
        for t in TEXTURES if args.all else TEXTURES[:1]:
            for c in COLORS if args.all else ("white",):
                folder = (
                    ROOT
                    / f"assets/models/furniture/process_reactor/variants/{d}_{t}_{c}/v{args.version}"
                )
                bundles.append(
                    folder if (folder / "asset.json").exists() else build(d, t, c, args.version)
                )
    register(bundles)
    print("Built/registered", len(bundles), "reactor assets")


if __name__ == "__main__":
    main()
