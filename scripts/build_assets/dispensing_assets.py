"""Adapt the existing stand/nozzle primitives into open dispensing fixtures."""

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

DESIGNS = ("round_column", "square_column", "twin_rod", "gantry", "cantilever")


def tube(name, start, end, radius=0.007):
    delta = [b - a for a, b in zip(start, end)]
    length = math.sqrt(sum(v * v for v in delta))
    axis = [v / length for v in delta]
    # Rotation from local cylinder +Z onto the line between mounting points.
    quat = [1 + axis[2], -axis[1], axis[0], 0]
    norm = math.sqrt(sum(v * v for v in quat))
    quat = [v / norm for v in quat] if norm > 1e-8 else [0, 1, 0, 0]
    return part(
        name,
        [radius, radius, length / 2],
        [(a + b) / 2 for a, b in zip(start, end)],
        (0.65, 0.68, 0.70),
        shape="cylinder",
        orientation_wxyz=quat,
    )


def build(design, texture, color):
    variant = f"{design}_{texture}_{color}"
    folder = ROOT / f"assets/models/furniture/liquid_dispenser/variants/{variant}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    path.unlink(missing_ok=True)
    items = [part("base", [0.055, 0.055, 0.009], [0, 0, 0.009], COLORS[color])]
    if design == "twin_rod":
        items += [
            tube(f"column{i}", [x, 0, 0.018], [x, 0, 0.54], 0.006)
            for i, x in enumerate((-0.018, 0.018))
        ]
    elif design == "gantry":
        items += [
            tube(f"column{i}", [0, y, 0.018], [0, y, 0.54], 0.007)
            for i, y in enumerate((-0.025, 0.025))
        ]
        items += [tube("crossbar", [0, -0.025, 0.54], [0, 0.025, 0.54])]
    else:
        items += [tube("column", [0, 0, 0.018], [0, 0, 0.54], 0.009)]
        if design == "square_column":
            items[-1].pop("shape")
        if design == "cantilever":
            items += [tube("brace", [0, 0, 0.22], [-0.07, 0.07, 0.54], 0.006)]
    items += [
        tube("arm", [0, 0, 0.54], [-0.14, 0.14, 0.54], 0.007),
        part("clamp", [0.017, 0.017, 0.014], [0, 0, 0.51], COLORS[color]),
        tube("discharge_tube", [-0.14, 0.14, 0.54], [-0.14, 0.14, 0.502], 0.004),
        part(
            "outlet",
            [0.0025, 0.0025, 0.0003],
            [-0.14, 0.14, 0.5017],
            (0.09, 0.10, 0.11),
            shape="cylinder",
        ),
        part("pump_housing", [0.035, 0.028, 0.022], [0, 0, 0.055], COLORS[color]),
        tube("supply_line", [0.016, 0, 0.077], [0.016, 0, 0.54], 0.003),
    ]
    params = dict(
        half_size=[0.10, 0.10, 0.275], parts=items, discharge_local_m=[-0.14, 0.14, 0.501]
    )
    author(
        path, EntitySpec("dispenser", "static", "template/compound", (0, 0, 0), params), "compound"
    )
    stage = Usd.Stage.Open(str(path))
    finish(
        stage,
        [p for p in items if p["name"] in ("base", "clamp", "pump_housing")],
        folder,
        texture,
        color,
        "liquid_dispenser",
        design,
    )
    stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    meta = dict(
        physics=dict(role="static"),
        visual=dict(attributes=dict(design=design, texture=texture, color=color)),
        geometry=dict(height_m=0.547, discharge_local_m=params["discharge_local_m"]),
        active={},
        passive=dict(
            functions=["fixed discharge alignment", "open receiving-cup access"],
            functional=dict(
                outlet=dict(
                    base_link="/Model",
                    frame=[[-0.14, 0.14, 0.501, 1, 0, 0, 0]],
                    consumer="task flow_origin_m transformed by fixture placement",
                )
            ),
        ),
        limitations=[
            "Pump and tubing are visual routing; task reduced flow model drives liquid delivery.",
            "Rigid external surfaces represent fixtures; tube lumen is not a simulated fluid channel.",
        ],
    )
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = dict(
        asset_id="liquid_dispenser_" + variant,
        version=1,
        category="furniture",
        family="liquid_dispenser",
        variant=variant,
        parameters="parameters.yaml",
        metadata="metadata.json",
        usd="asset.usd",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
        units="m_kg_s",
        license="Apache-2.0",
        author_script="scripts/build_assets/dispensing_assets.py",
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
    bundles = [
        build(d, t, c)
        for d in (DESIGNS if a.all else DESIGNS[:1])
        for t in (TEXTURES if a.all else TEXTURES[:1])
        for c in (COLORS if a.all else ("white",))
    ]
    register(bundles)
    print("Built", len(bundles), "dispensing fixtures")


if __name__ == "__main__":
    main()
