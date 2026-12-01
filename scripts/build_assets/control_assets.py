"""Adapt native pushbuttons and control boxes using industrial operator forms."""

import argparse
import json
import math

import yaml
from pxr import Usd

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import COLORS, ROOT, TEXTURES, finish, part
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register

BUTTONS = ("round_flat", "round_raised", "mushroom", "square", "rectangular")
BOXES = ("low_box", "flanged", "ribbed", "rounded", "footed")
BUTTON_COLORS = {
    "green": (0.12, 0.7, 0.25),
    "red": (0.8, 0.08, 0.06),
    "blue": (0.05, 0.25, 0.65),
    "white": (0.85, 0.87, 0.86),
    "yellow": (0.9, 0.7, 0.06),
}


def build(family, design, texture, color):
    button = family == "pushbutton"
    category = "mechanisms" if button else "furniture"
    variant = f"{design}_{texture}_{color}"
    version = 1 if button else 3
    folder = ROOT / f"assets/models/{category}/{family}/variants/{variant}/v{version}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    path.unlink(missing_ok=True)
    if button:
        cap = part("cap", [0.030, 0.030, 0.008], [0, 0, 0], BUTTON_COLORS[color], shape="cylinder")
        if design == "round_raised":
            cap["half_size"][2] = 0.011
        if design == "mushroom":
            cap["half_size"] = [0.034, 0.034, 0.006]
            cap["position"][2] = 0.002
        if design in ("square", "rectangular"):
            cap.pop("shape")
            cap["half_size"][:2] = [0.028, 0.028] if design == "square" else [0.036, 0.024]
        # Corner mounts leave the entire original 14 mm return stroke open.
        fixed = [
            part(f"bezel{i}", [0.006, 0.006, 0.012], [x, y, -0.020], (0.2, 0.22, 0.24))
            for i, (x, y) in enumerate(
                ((-0.043, -0.038), (-0.043, 0.038), (0.043, -0.038), (0.043, 0.038))
            )
        ]
        moving = [
            cap,
            part(
                "stem", [0.008, 0.008, 0.013], [0, 0, -0.018], (0.22, 0.24, 0.26), shape="cylinder"
            ),
        ]
        # Distinct start/stop symbols are visual markings, independent of color.
        top = cap["position"][2] + cap["half_size"][2] + 0.00025
        if color == "green":
            moving.append(
                part(
                    "start_mark",
                    [0.0018, 0.010, 0.0002],
                    [0, 0, top],
                    (0.95, 0.95, 0.95),
                    collision=False,
                )
            )
        if color == "red":
            for i in range(16):
                a = i * math.tau / 16
                moving.append(
                    part(
                        f"stop_mark{i}",
                        [0.0012, 0.0025, 0.0002],
                        [0.009 * math.cos(a), 0.009 * math.sin(a), top],
                        (0.95, 0.95, 0.95),
                        orientation_wxyz=[math.cos(a / 2), 0, 0, math.sin(a / 2)],
                        collision=False,
                    )
                )
        params = dict(
            half_size=[0.039, 0.034],
            axis=[0, 0, -1],
            travel_m=0.014,
            mass_kg=0.015,
            joint_stiffness=120,
            joint_damping=2,
            effort_limit_n=25,
            moving_parts=moving,
            fixed_parts=fixed,
        )
        kind, role = "slider", "mechanism"
        finished = [dict(p, name="fixed/" + p["name"]) for p in fixed]
        functions = [
            "physical downward actuation",
            "spring return",
            "start/stop identification where marked",
        ]
    else:
        # Hollow enclosure: the native stems need a real downward stroke path.
        items = [part("floor", [0.115, 0.047, 0.002], [0, 0, -0.022], COLORS[color])]
        items += [
            part(f"side{j}", [0.115, 0.003, 0.022], [0, y, 0], COLORS[color])
            for j, y in enumerate((-0.044, 0.044))
        ]
        items += [
            part(f"end{j}", [0.003, 0.041, 0.022], [x, 0, 0], COLORS[color])
            for j, x in enumerate((-0.112, 0.112))
        ]
        items += [
            part(f"top_side{j}", [0.115, 0.006, 0.002], [0, y, 0.022], COLORS[color])
            for j, y in enumerate((-0.041, 0.041))
        ]
        items += [part("top_center", [0.026, 0.035, 0.002], [0, 0, 0.022], COLORS[color])]
        items += [
            part(f"top_end{j}", [0.0055, 0.035, 0.002], [x, 0, 0.022], COLORS[color])
            for j, x in enumerate((-0.1095, 0.1095))
        ]
        if design == "flanged":
            items += [
                part(f"flange{j}", [0.012, 0.043, 0.003], [x, 0, -0.021], COLORS[color])
                for j, x in enumerate((-0.124, 0.124))
            ]
        elif design == "ribbed":
            items += [
                part(f"rib{j}", [0.003, 0.050, 0.006], [x, 0, -0.012], COLORS[color])
                for j, x in enumerate((-0.08, -0.04, 0, 0.04, 0.08))
            ]
        elif design == "rounded":
            items += [
                part(f"end_trim{j}", [0.006, 0.047, 0.022], [x, 0, 0], COLORS[color])
                for j, x in enumerate((-0.115, 0.115))
            ]
        elif design == "footed":
            items += [
                part(f"foot{j}", [0.018, 0.040, 0.004], [x, 0, -0.020], (0.15, 0.16, 0.16))
                for j, x in enumerate((-0.085, 0.085))
            ]
        params = dict(half_size=[0.14, 0.05, 0.026], parts=items)
        kind, role = "compound", "static"
        finished = items
        functions = [
            "fixed mounting of two independent native pushbuttons",
            "collision-aware workcell fixture",
        ]
    author(path, EntitySpec(family, role, "template/" + kind, (0, 0, 0), params), kind)
    stage = Usd.Stage.Open(str(path))
    finish(stage, finished, folder, texture, "graphite" if button else color, family, design)
    if not button and design == "rounded":
        from scripts.build_assets.pipetting_assets import outline_mesh

        for p in items:
            if p["name"].startswith("end_trim"):
                outline_mesh(stage, "/Model/" + p["name"] + "/geometry", p["half_size"], "oval")
    stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/" + kind, parameters=params), sort_keys=False)
    )
    metadata = dict(
        physics=dict(role=role),
        visual=dict(attributes=dict(design=design, texture=texture, color=color)),
        geometry=dict(stroke_m=0.014 if button else None),
        active={},
        passive=dict(functions=functions),
        limitations=[
            "Robot-scale operators retain the original native 14 mm spring stroke; not a dimensional copy of a commercial switch."
        ]
        if button
        else ["Enclosure is a fixed rigid approximation; no electronics or lid-opening function."],
    )
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = dict(
        asset_id=family + "_" + variant,
        version=version,
        category="mechanism" if button else category,
        family=family,
        variant=variant,
        parameters="parameters.yaml",
        metadata="metadata.json",
        usd="asset.usd",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
        units="m_kg_s",
        license="Apache-2.0",
        author_script="scripts/build_assets/control_assets.py",
        acceptance=dict(
            collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
        ),
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    bundles = []
    for family, designs, colors in [
        ("pushbutton", BUTTONS, BUTTON_COLORS),
        ("control_box", BOXES, COLORS),
    ]:
        for d in designs if a.all else designs[:1]:
            for t in TEXTURES if a.all else TEXTURES[:1]:
                for c in (
                    colors
                    if a.all
                    else (("green", "red") if family == "pushbutton" else ("graphite",))
                ):
                    bundles.append(build(family, d, t, c))
    register(bundles)
    print("Built", len(bundles), "control assets")


if __name__ == "__main__":
    main()
