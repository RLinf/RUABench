"""Compile the shared warehouse authoring template into a portable workcell profile."""

import argparse
import json
from pathlib import Path

import yaml

from rbench.utils.config import read_yaml
from scripts.build_assets.package import pin_assets

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "assets/scenes/warehouse/configs/warehouse_workcell.yaml"


def build():
    template = ROOT / "assets/scenes/warehouse/configs/warehouse.yaml"
    source = read_yaml(template)["instance"]
    roles = (
        "workroom",
        "table_frame",
        "table_slab",
        "robot_pedestal",
        "conveyor",
        "infeed",
        "chute",
        "feed_wall",
    )
    shared = {
        **source,
        "fixtures": {role: source["fixtures"][role] for role in (*roles, "robot")},
        "objects": {},
    }
    instance, pins, sources = pin_assets(shared, template.parent / source["asset_library"])
    sources["scene_template_path"] = str(template.relative_to(ROOT))
    fixtures = {
        role: {
            **instance["fixtures"][role],
        }
        for role in roles
    }
    return {
        "schema": "rbench.workcell.v1",
        "asset_library": "../../..",
        "fixtures": fixtures,
        "robot_preview": {
            **instance["fixtures"]["robot"],
        },
        "robot_position_m": instance["fixtures"]["robot"]["position_m"],
        "agent_camera": instance["observation"]["agent_camera"],
        "overview_camera": {
            "position_m": instance["observation"]["camera_position_m"],
            "target_m": instance["observation"]["camera_target_m"],
            "fov_deg": instance["observation"]["camera_fov_deg"],
        },
        "sources": sources,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = build()
    camera = {
        "enabled": True,
        "view": "agent",
        "width": 1280,
        "height": 960,
        "frequency_hz": 25,
        **{key: value for key, value in result["agent_camera"].items() if key != "fov_deg"},
        "vertical_fov_degrees": result["agent_camera"]["fov_deg"],
        "up_vector": [0, 0, 1],
    }
    for path, document in (
        (OUTPUT, result),
        (OUTPUT.parent / "cameras/agent_warehouse.yaml", camera),
        (
            OUTPUT.parent / "cameras/overview_warehouse.yaml",
            {
                **camera,
                **{
                    key: value
                    for key, value in result["overview_camera"].items()
                    if key != "fov_deg"
                },
                "vertical_fov_degrees": result["overview_camera"]["fov_deg"],
            },
        ),
    ):
        if args.check:
            if yaml.safe_load(path.read_text()) != json.loads(json.dumps(document)):
                raise SystemExit(f"Generated workcell data is stale: {path}")
        else:
            path.write_text(yaml.safe_dump(document, sort_keys=False))


if __name__ == "__main__":
    main()
