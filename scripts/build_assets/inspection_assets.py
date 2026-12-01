"""Reuse packing-station contact geometry for delayed inspection and lid rework."""

import argparse
import json
from copy import deepcopy

import yaml
from pxr import Usd

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.dispensing_assets import tube
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import COLORS, ROOT, TEXTURES, finish, optical, part
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import outline_mesh, register

DESIGNS = {
    "inspection_container": ("plain", "ribbed", "reinforced", "rimmed", "footed"),
    "inspection_cover": ("round", "oval", "faceted", "flat", "stepped"),
    "inspection_station": ("single_post", "twin_post", "braced", "round_base", "wide_base"),
    "status_beacon": ("round", "oval", "faceted", "square", "stepped"),
}


def build(family, design, texture, color):
    movable = family in ["inspection_container", "inspection_cover"]
    category = "containers" if movable else "furniture"
    variant = f"{design}_{texture}_{color}"
    folder = ROOT / f"assets/models/{category}/{family}/variants/{variant}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    path.unlink(missing_ok=True)
    if movable:
        src = "box_0" if family == "inspection_container" else "inspection_lid"
        source = (
            ROOT / f"assets/models/containers/packing_station/variants/{src}/v1/parameters.yaml"
        )
        params = deepcopy(yaml.safe_load(source.read_text())["parameters"])
        items = params["parts"]
        for p in items:
            p["color"] = list(COLORS[color])
        if family == "inspection_container":
            if design == "ribbed":
                items += [
                    part("rib" + str(i), [0.003, 0.004, 0.032], [x, y, 0.048], COLORS[color])
                    for i, (x, y) in enumerate(
                        ((x, y) for x in [-0.071, 0.071] for y in [-0.055, 0, 0.055])
                    )
                ]
            if design == "reinforced":
                items += [
                    part("corner" + str(i), [0.006, 0.006, 0.034], [x, y, 0.048], COLORS[color])
                    for i, (x, y) in enumerate(
                        ((x, y) for x in [-0.067, 0.067] for y in [-0.082, 0.082])
                    )
                ]
            if design == "footed":
                items += [
                    part("foot" + str(i), [0.012, 0.012, 0.002], [x, y, 0.002], COLORS[color])
                    for i, (x, y) in enumerate(
                        ((x, y) for x in [-0.071, 0.071] for y in [-0.076, 0.076])
                    )
                ]
            if design == "rimmed":
                # External reinforcement lip: retain the original opening and lid seat.
                items += [
                    part("rim_side" + str(i), [0.003, 0.085, 0.004], [x, 0, 0.080], COLORS[color])
                    for i, x in enumerate([-0.073, 0.073])
                ]
                items += [
                    part("rim_end" + str(i), [0.070, 0.003, 0.004], [0, y, 0.080], COLORS[color])
                    for i, y in enumerate([-0.088, 0.088])
                ]
            functions = [
                "side-handle grasp",
                "upright transport with a physically supported loose cover",
                "open cavity and rim support",
                "placement at inspection and output stations",
            ]
        else:
            grip = next(p for p in items if p["name"] == "grip")
            if design == "round":
                grip["shape"] = "cylinder"
            if design == "oval":
                grip["half_size"][:2] = [0.016, 0.020]
            if design == "flat":
                grip["half_size"][:2] = [0.021, 0.014]
            if design == "stepped":
                items += [part("top", [0.020, 0.020, 0.004], [0, 0, 0.056], COLORS[color])]
            functions = [
                "top-handle grasp",
                "physical cover removal/replacement",
                "supported loose-cover alignment",
            ]
        params["parts"] = items
        finished = items
    elif family == "inspection_station":
        source = (
            ROOT
            / "assets/models/containers/packing_station/variants/seal_parking/v1/parameters.yaml"
        )
        params = deepcopy(yaml.safe_load(source.read_text())["parameters"])
        items = params["parts"]
        items[0]["color"] = list(COLORS[color])
        items += [
            part("camera_foot", [0.035, 0.035, 0.005], [0.17, 0.12, 0.005], COLORS[color]),
            tube("post", [0.17, 0.12, 0.01], [0.17, 0.12, 0.29], 0.006),
            part("camera", [0.022, 0.022, 0.022], [0.17, 0.12, 0.29], COLORS[color]),
            tube("lens", [0.155, 0.105, 0.275], [0.14, 0.09, 0.26], 0.013),
        ]
        if design == "twin_post":
            items += [tube("post2", [0.19, 0.12, 0.01], [0.19, 0.12, 0.27], 0.005)]
        if design == "braced":
            items += [tube("brace", [0.14, 0.12, 0.01], [0.17, 0.12, 0.16], 0.005)]
        if design == "round_base":
            items[1].update(shape="cylinder", half_size=[0.045, 0.045, 0.005])
        if design == "wide_base":
            items[1]["half_size"] = [0.045, 0.04, 0.005]
        # Remote single-operator mounting is part of this fixed station assembly.
        bx, by = -0.35, -0.49
        items += [part("button_floor", [0.05, 0.047, 0.002], [bx, by, 0.002], COLORS[color])]
        items += [
            part("button_side" + str(i), [0.05, 0.003, 0.022], [bx, by + y, 0.024], COLORS[color])
            for i, y in enumerate([-0.044, 0.044])
        ]
        items += [
            part("button_end" + str(i), [0.003, 0.041, 0.022], [bx + x, by, 0.024], COLORS[color])
            for i, x in enumerate([-0.047, 0.047])
        ]
        items += [
            part("button_top" + str(i), [0.05, 0.006, 0.002], [bx, by + y, 0.046], COLORS[color])
            for i, y in enumerate([-0.041, 0.041])
        ]
        items += [
            part("button_edge" + str(i), [0.0055, 0.035, 0.002], [bx + x, by, 0.046], COLORS[color])
            for i, x in enumerate([-0.0445, 0.0445])
        ]
        params.update(parts=items, remote_button_local_m=[bx, by, 0.065])
        finished = [p for p in items if p["name"] != "lens"]
        functions = [
            "container support",
            "fixed inspection-head geometry",
            "remote pushbutton mounting with full stroke clearance",
        ]
    else:
        source = (
            ROOT
            / "assets/models/furniture/dispenser_status_lamp/variants/standard/v1/parameters.yaml"
        )
        items = [
            part("foot", [0.03, 0.03, 0.005], [0, 0, 0.005], COLORS[color]),
            part("body", [0.018, 0.018, 0.025], [0, 0, 0.035], COLORS[color], shape="cylinder"),
            part(
                "light",
                [0.020, 0.020, 0.023],
                [0, 0, 0.083],
                (0.3, 0.3, 0.3),
                shape="cylinder",
                collision=False,
            ),
        ]
        if design in ["oval", "faceted", "square"]:
            items[1].pop("shape")
            items[2].pop("shape")
            if design == "oval":
                items[1]["half_size"][:2] = [0.015, 0.022]
                items[2]["half_size"][:2] = [0.017, 0.024]
        if design == "stepped":
            items += [
                part(
                    "collar", [0.023, 0.023, 0.004], [0, 0, 0.058], COLORS[color], shape="cylinder"
                )
            ]
        params = dict(half_size=[0.03, 0.03, 0.106], parts=items, indicator_part="light")
        finished = [p for p in items if p["name"] != "light"]
        functions = ["visible delayed scanning/pass/rework/reject indication"]
    author(
        path,
        EntitySpec(
            family, "movable" if movable else "static", "template/compound", (0, 0, 0), params
        ),
        "compound",
    )
    stage = Usd.Stage.Open(str(path))
    finish(stage, finished, folder, texture, color, family, design)
    if family == "inspection_cover" and design in ["oval", "faceted"]:
        outline_mesh(
            stage,
            "/Model/grip/geometry",
            next(p["half_size"] for p in items if p["name"] == "grip"),
            design,
        )
    if family == "status_beacon":
        if design in ["oval", "faceted"]:
            for p in items[1:3]:
                outline_mesh(stage, "/Model/" + p["name"] + "/geometry", p["half_size"], design)
            from pxr import UsdPhysics

            UsdPhysics.CollisionAPI(
                stage.GetPrimAtPath("/Model/light/geometry")
            ).CreateCollisionEnabledAttr(False)
        optical(stage, "/Model/light", folder, "science_process", (0.3, 0.3, 0.3), 1)
    stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    (folder / "metadata.json").write_text(
        json.dumps(
            dict(
                physics=dict(role="movable" if movable else "static"),
                visual=dict(attributes=dict(design=design, texture=texture, color=color)),
                geometry=dict(reference_source=str(source.relative_to(ROOT)), units="m"),
                active={},
                passive=dict(functions=functions),
                limitations=[
                    "Inspection remains the existing identity-bound delayed geometry model, not a computer-vision sensor implementation.",
                    "Container and cover are a loose-fitting robot-scale transport carrier; alignment does not certify sealing or sterility.",
                    "The 140 mm container body exceeds the Panda opening; its original 24 mm side grip is retained for actual handling.",
                    "Camera head is fixed visual/obstacle geometry; the model consumes measured lid poses.",
                ],
            ),
            indent=2,
        )
        + "\n"
    )
    (folder / "asset.json").write_text(
        json.dumps(
            dict(
                asset_id=family + "_" + variant,
                version=1,
                family=family,
                variant=variant,
                category="container" if movable else "furniture",
                units="m_kg_s",
                usd="asset.usd",
                parameters="parameters.yaml",
                metadata="metadata.json",
                files=["asset.usd", "parameters.yaml", "metadata.json"],
                license="Apache-2.0",
                author_script="scripts/build_assets/inspection_assets.py",
                acceptance=dict(
                    collision_overlay="not_checked",
                    functions="not_checked",
                    robot_video="not_checked",
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    bundles = [
        build(f, d, t, c)
        for f, ds in DESIGNS.items()
        for d in (ds if a.all else ds[:1])
        for t in (TEXTURES if a.all else TEXTURES[:1])
        for c in (COLORS if a.all else ("white",))
    ]
    register(bundles)
    print("Built", len(bundles))


if __name__ == "__main__":
    main()
