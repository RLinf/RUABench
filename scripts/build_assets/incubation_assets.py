"""Adapt the existing bottle/hotplate parts for timed incubation and cooling."""

import argparse
import json
from copy import deepcopy

import yaml
from pxr import Usd, UsdPhysics

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import COLORS, ROOT, TEXTURES, finish, optical, part
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import outline_mesh, register

VIALS = ("round", "shouldered", "faceted", "square", "wide")
STATIONS = ("low_box", "rounded", "ribbed", "footed", "flanged")
THRESHOLDS = (20, 40, 60, 75)


def build(family, design, texture, color):
    vial = family == "incubation_vial"
    source = ROOT / (
        "assets/models/candidate_tasks/drink_bottle/parameters.yaml"
        if vial
        else "assets/models/candidate_tasks/pancake_hotplate/parameters.yaml"
    )
    old = deepcopy(yaml.safe_load(source.read_text())["parameters"])
    category = "containers" if vial else "furniture"
    variant = f"{design}_{texture}_{color}"
    folder = ROOT / f"assets/models/{category}/{family}/variants/{variant}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    path.unlink(missing_ok=True)
    if vial:
        radius = 0.019 if design != "wide" else 0.022
        # Source body/shoulder/neck layout scaled to a 60 mm sample container.
        items = [
            part(
                "body", [radius, radius, 0.021], [0, 0, -0.009], (0.9, 0.94, 0.95), shape="cylinder"
            ),
            part(
                "shoulder",
                [radius, radius, 0.004],
                [0, 0, 0.016],
                (0.9, 0.94, 0.95),
                shape="cylinder",
            ),
            part("neck", [0.013, 0.013, 0.006], [0, 0, 0.024], (0.9, 0.94, 0.95), shape="cylinder"),
            part("cap", [0.016, 0.016, 0.006], [0, 0, 0.030], COLORS[color], shape="cylinder"),
            part(
                "liquid",
                [radius - 0.002, radius - 0.002, 0.014],
                [0, 0, -0.013],
                (0.55, 0.8, 0.82),
                shape="cylinder",
                collision=False,
            ),
        ]
        items[:3] = [{**old["parts"][i], **items[i]} for i in range(3)]
        if design == "shouldered":
            items[1]["half_size"][:2] = [0.016, 0.016]
        if design in ("square", "faceted"):
            items[0].pop("shape")
        # A physical label makes temperature observable; product fraction stays hidden.
        for j, threshold in enumerate(THRESHOLDS):
            items.append(
                part(
                    f"temperature{j}",
                    [0.0005, 0.009, 0.003],
                    [radius + 0.0006, 0, -0.019 + j * 0.008],
                    (0.03, 0.03, 0.03),
                    collision=False,
                )
            )
        params = dict(
            half_size=[radius + 0.0012, radius, 0.036],
            mass_kg=0.07,
            parts=items,
            grasp_local_offset_m=[0, 0, 0.049],
            grasp_offset_m=0.049,
            place_offset_m=0.079,
            support_contacts=["hotpad", "dest0"],
            temperature_indicator_parts=[
                dict(part=f"temperature{j}", threshold_c=v) for j, v in enumerate(THRESHOLDS)
            ],
            physics_material=dict(static_friction=1.0, dynamic_friction=1.0),
        )
        finished = [p for p in items if p["name"] == "cap"]
        role = "movable"
        functions = [
            "direct closed-vessel grasp",
            "upright transport",
            "thermal support contact",
            "reversible temperature indication",
        ]
    else:
        items = [
            part("housing", [0.080, 0.060, 0.025], [0, 0, 0.025], COLORS[color]),
            part(
                "plate", [0.045, 0.045, 0.005], [0, 0, 0.055], (0.65, 0.68, 0.70), shape="cylinder"
            ),
            part(
                "panel",
                [0.002, 0.038, 0.010],
                [0.082, 0, 0.025],
                (0.04, 0.05, 0.06),
                collision=False,
            ),
        ]
        items[1] = {**old["parts"][0], **items[1]}
        if design == "rounded":
            items[0]["half_size"][0] = 0.070
            items += [
                part(f"end{j}", [0.012, 0.060, 0.025], [x, 0, 0.025], COLORS[color])
                for j, x in enumerate((-0.07, 0.07))
            ]
        if design == "ribbed":
            items += [
                part(f"rib{j}", [0.004, 0.063, 0.015], [x, 0, 0.025], COLORS[color])
                for j, x in enumerate((-0.06, -0.03, 0, 0.03, 0.06))
            ]
        if design == "footed":
            items += [
                part(f"foot{j}", [0.015, 0.015, 0.004], [x, y, 0.004], (0.15, 0.15, 0.15))
                for j, (x, y) in enumerate(
                    ((-0.075, -0.055), (-0.075, 0.055), (0.075, -0.055), (0.075, 0.055))
                )
            ]
        if design == "flanged":
            items += [
                part(f"flange{j}", [0.012, 0.058, 0.004], [x, 0, 0.004], COLORS[color])
                for j, x in enumerate((-0.085, 0.085))
            ]
        params = dict(
            half_size=[0.097, 0.065, 0.060],
            support_height_m=0.060,
            contact_target=True,
            parts=items,
        )
        finished = [p for p in items if p["name"] not in ("plate", "panel")]
        role = "static"
        functions = ["sample support", "thermal contact surface"]
    author(path, EntitySpec(family, role, "template/compound", (0, 0, 0), params), "compound")
    stage = Usd.Stage.Open(str(path))
    finish(stage, finished, folder, texture, color, family, design)
    if vial:
        if design == "faceted":
            outline_mesh(stage, "/Model/body/geometry", items[0]["half_size"], "faceted")
        for name in ("body", "shoulder", "neck"):
            optical(stage, "/Model/" + name, folder, "marked_glass", (0.9, 0.94, 0.95), 0.035)
        optical(stage, "/Model/liquid", folder, "science_process", (0.55, 0.8, 0.82), 0.4)
        for j in range(len(THRESHOLDS)):
            optical(
                stage, f"/Model/temperature{j}", folder, "science_process", (0.03, 0.03, 0.03), 1.0
            )
    else:
        UsdPhysics.RigidBodyAPI.Apply(stage.GetDefaultPrim()).CreateKinematicEnabledAttr(True)
    stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    meta = dict(
        physics=dict(role=role),
        visual=dict(attributes=dict(design=design, texture=texture, color=color)),
        geometry=dict(reference_source=str(source.relative_to(ROOT)), units="m"),
        active={},
        passive=dict(functions=functions),
        limitations=[
            "Sealed vial is one rigid body; cap opening and internal fluid dynamics are not supported.",
            "Temperature labels approximate reversible threshold indicators; they do not show reaction product or success state.",
            "Thermal station is a compact benchmark contact-plate adaptation, not a dimensional replica of a commercial instrument.",
        ],
    )
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = dict(
        asset_id=family + "_" + variant,
        version=1,
        family=family,
        variant=variant,
        category="container" if vial else "furniture",
        units="m_kg_s",
        usd="asset.usd",
        parameters="parameters.yaml",
        metadata="metadata.json",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
        license="Apache-2.0",
        author_script="scripts/build_assets/incubation_assets.py",
        acceptance=dict(
            collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
        ),
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    bundles = [
        build(f, d, t, c)
        for f, ds in (("incubation_vial", VIALS), ("thermal_station", STATIONS))
        for d in (ds if args.all else ds[:1])
        for t in (TEXTURES if args.all else TEXTURES[:1])
        for c in (COLORS if args.all else ("white",))
    ]
    register(bundles)
    print("Built", len(bundles), "incubation candidates")


if __name__ == "__main__":
    main()
