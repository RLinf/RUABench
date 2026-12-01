"""Package standalone compound tool assets with relative runtime dependencies.

Rebuilding clears automated acceptance: changed geometry must be reviewed again.
"""

import json
from pathlib import Path

import yaml

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author

TOOLS = Path(__file__).resolve().parents[2] / "assets/models/tools"
WHITE = [0.83, 0.87, 0.9]


def part(name, half, position, color=WHITE, **kw):
    return dict(
        name=name, half_size=half, position=position, color=color, contact_offset_m=0.0005, **kw
    )


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def package(name, variant, params, role, metadata, license_name, *, author_script):
    folder = TOOLS / name / "variants" / variant / "v1"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    if path.exists():
        path.unlink()
    author(path, EntitySpec(name, role, "template/compound", (0, 0, 0), params), "compound")
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(
            dict(asset_id="template/compound", parameters=dict(params, usd_path="asset.usd")),
            sort_keys=False,
        )
    )
    metadata["author_script"] = author_script
    metadata["acceptance"] = {
        "collision_overlay": "pending",
        "functional_motion": "pending",
        "robot_execution": "pending",
    }
    write_json(folder / "metadata.json", metadata)
    write_json(
        folder / "asset.json",
        dict(
            asset_id=name,
            version=1,
            metadata="metadata.json",
            parameters="parameters.yaml",
            usd="asset.usd",
            license=license_name,
            author_script=author_script,
        ),
    )
    return folder
