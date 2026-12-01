"""Reuse the calibrated sample/cap interface with clear walls and shaped handles."""

import argparse
import json
from copy import deepcopy

import yaml
from pxr import Usd

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import COLORS, ROOT, TEXTURES, finish, optical
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import outline_mesh, register

DESIGNS = ("rounded", "oval", "faceted", "flat", "stepped")


def build(family, design, texture, color):
    source_name = "sample_cup" if family == "capped_sample_vessel" else "sample_cap"
    source = ROOT / f"assets/models/containers/packing_station/variants/{source_name}/v1"
    params = deepcopy(yaml.safe_load((source / "parameters.yaml").read_text())["parameters"])
    variant = f"{design}_{texture}_{color}"
    folder = ROOT / f"assets/models/containers/{family}/variants/{variant}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    path.unlink(missing_ok=True)
    handle = next(p for p in params["parts"] if p["name"] == "handle")
    if design == "oval":
        handle["half_size"][0] *= 0.85
    if design == "flat":
        handle["half_size"][0] *= 0.8
    if design == "stepped":
        from scripts.build_assets.mixing_assets import part

        params["parts"].append(
            part(
                "handle_shoulder",
                [handle["half_size"][0] + 0.004, handle["half_size"][1] + 0.003, 0.003],
                [handle["position"][0], 0, handle["position"][2] - 0.014],
                COLORS[color],
            )
        )
    author(path, EntitySpec(family, "movable", "template/compound", (0, 0, 0), params), "compound")
    stage = Usd.Stage.Open(str(path))
    finished = [
        p
        for p in params["parts"]
        if not p["name"].startswith(("wall", "mark")) and p["name"] != "liquid"
    ]
    finish(stage, finished, folder, texture, color, family, design)
    if design in ("rounded", "oval"):
        outline_mesh(stage, "/Model/handle/geometry", handle["half_size"], "oval")
    if design == "faceted":
        outline_mesh(stage, "/Model/handle/geometry", handle["half_size"], "faceted")
    for p in params["parts"]:
        if p["name"].startswith("wall"):
            optical(stage, "/Model/" + p["name"], folder, "marked_glass", (0.9, 0.94, 0.95), 0.035)
    if family == "capped_sample_vessel":
        optical(stage, "/Model/liquid", folder, "science_process", (0.15, 0.65, 0.7), 0.65)
    stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    functions = (
        [
            "handle grasp",
            "open metered collection",
            "lid support at original seating plane",
            "upright capped transport",
        ]
        if family == "capped_sample_vessel"
        else [
            "handle grasp",
            "placement over matching vessel",
            "passive retention during upright transport",
        ]
    )
    meta = dict(
        physics=dict(role="movable"),
        visual=dict(attributes=dict(design=design, texture=texture, color=color)),
        geometry=dict(interface="packing_station sample_cup/sample_cap v1", rim_height_m=0.028),
        active={},
        passive=dict(functions=functions),
        limitations=[
            "Rectangular laboratory vessel with a robot carrier; not a copy of a named product.",
            "Cap is seated and retained geometrically, not screw-tightened or sealed against pressure.",
            "Clear wall material remains invariant; texture and color apply to holder/cap.",
        ],
    )
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = dict(
        asset_id=family + "_" + variant,
        version=1,
        category="container",
        family=family,
        variant=variant,
        parameters="parameters.yaml",
        metadata="metadata.json",
        usd="asset.usd",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
        units="m_kg_s",
        license="Apache-2.0",
        author_script="scripts/build_assets/capped_sample_assets.py",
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
        build(f, d, t, c)
        for f in ("capped_sample_vessel", "sample_lid")
        for d in (DESIGNS if a.all else DESIGNS[:1])
        for t in (TEXTURES if a.all else TEXTURES[:1])
        for c in (COLORS if a.all else ("white",))
    ]
    register(bundles)
    print("Built", len(bundles), "sample vessels/lids")


if __name__ == "__main__":
    main()
