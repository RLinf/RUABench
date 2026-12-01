"""Bake the dispenser's declared shared recipes without starting Isaac."""

import json
from pathlib import Path

import yaml

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author

ROOT = Path(__file__).resolve().parents[2]


def build():
    source = ROOT / "assets/models/furniture/part_dispenser/parameters/standard.yaml"
    document = yaml.safe_load(source.read_text())
    document["parameters"].pop("usd_path", None)
    lamp = dict(half_size=[0.025, 0.012, 0.025], color=[0.3, 0.3, 0.3], collision=False)
    for name, kind, parameters in [
        ("part_dispenser", "compound", document["parameters"]),
        ("dispenser_status_lamp", "cuboid", lamp),
    ]:
        folder = ROOT / "assets/models/furniture" / name / "variants/standard/v1"
        folder.mkdir(parents=True, exist_ok=True)
        author(
            folder / "asset.usd",
            EntitySpec(name, "static", "template/" + kind, (0, 0, 0), parameters),
            kind,
        )
        (folder / "parameters.yaml").write_text(
            yaml.safe_dump(
                dict(
                    asset_id="template/" + kind, parameters={**parameters, "usd_path": "asset.usd"}
                ),
                sort_keys=False,
            )
        )
        metadata = dict(
            physics={"collision": name == "part_dispenser"},
            visual={"design": name},
            geometry={"frame": "asset root, meters, Z up"},
            active={},
            passive={},
            author_script="scripts/build_assets/author_dispenser_assets.py",
        )
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        manifest = dict(
            schema="rbench.asset.v2",
            asset_id=name,
            category="furniture",
            units="m_kg_s",
            files=["asset.usd", "metadata.json", "parameters.yaml"],
            version=1,
            parameters="parameters.yaml",
            metadata="metadata.json",
            usd="asset.usd",
            author_script="scripts/build_assets/author_dispenser_assets.py",
            license="Apache-2.0",
        )
        (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    build()
