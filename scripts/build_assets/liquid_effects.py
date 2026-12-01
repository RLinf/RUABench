"""Smooth noncolliding liquid visualizations; task models still own volume and flow."""

import json
import math
from copy import deepcopy

import yaml
from pxr import Usd

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import ROOT, optical
from scripts.build_assets.separation_assets import profile_mesh


def build(mode):
    source = (
        ROOT
        / f"assets/models/furniture/compound/parameters/compound_flow_display_{dict(leak=3, dose=2, distill=4)[mode]}.yaml"
    )
    params = deepcopy(yaml.safe_load(source.read_text())["parameters"])
    folder = ROOT / f"assets/shared/effects/liquid_flow/{mode}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    path.unlink(missing_ok=True)
    author(
        path,
        EntitySpec("flow_display", "static", "template/compound", (0, 0, 0), params),
        "compound",
    )
    stage = Usd.Stage.Open(str(path))
    for p in params["parts"]:
        name = p["name"]
        radius, _, h = p["half_size"]
        if name.startswith("drop"):
            profile = [
                (h * math.cos(math.pi * j / 16), max(0.00001, radius * math.sin(math.pi * j / 16)))
                for j in range(16, -1, -1)
            ]
        else:
            profile = [(-h, radius), (h, radius)]
        stage.RemovePrim("/Model/" + name + "/geometry")
        profile_mesh(stage, "/Model/" + name + "/geometry", profile)
        optical(stage, "/Model/" + name, folder, "science_process", (0.12, 0.55, 0.69), 0)
    stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    (folder / "metadata.json").write_text(
        json.dumps(
            dict(
                kind="noncolliding process visualization",
                source=str(source.relative_to(ROOT)),
                license="Apache-2.0",
                limitations=[
                    "No independent physical object or fluid dynamics. The task model controls volume, visibility and placement.",
                    "Blue-cyan tint improves visibility of clear liquid; it does not encode chemical identity.",
                ],
            ),
            indent=2,
        )
        + "\n"
    )
    return folder


if __name__ == "__main__":
    for mode in ("leak", "dose"):
        print(build(mode))
