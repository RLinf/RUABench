"""Bake the shared non-colliding dose stream and spherical drop display."""

import json

import yaml

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import ROOT
from scripts.build_assets.package import refresh_dependencies


def build():
    family = ROOT / "assets/models/furniture/compound"
    source = family / "parameters/compound_flow_display.yaml"
    data = yaml.safe_load(source.read_text())
    for part in data["parameters"]["parts"]:
        if part["name"] == "stream":
            part["shape"] = "cylinder"
        elif part["name"].startswith("drop"):
            part.update(shape="sphere", half_size=[0.004] * 3)
    folder = family / "variants/dose_flow_display/v1"
    folder.mkdir(parents=True, exist_ok=True)
    usd = folder / "asset.usd"
    if usd.exists():
        raise FileExistsError(usd)
    author(
        usd,
        EntitySpec("flow_display", "static", "template/compound", (0, 0, 0), data["parameters"]),
        "compound",
    )
    data["parameters"]["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    (folder / "metadata.json").write_text(
        json.dumps(
            dict(
                physics={"role": "visual", "collision": False},
                visual={
                    "purpose": "Flow-rate-linked column and intermittent droplets; no fluid contact simulation."
                },
            ),
            indent=2,
        )
        + "\n"
    )
    manifest = dict(
        asset_id="dose_flow_display",
        version=1,
        category="furniture",
        family="compound",
        variant="dose_flow_display",
        parameters="parameters.yaml",
        metadata="metadata.json",
        usd="asset.usd",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
        units="m_kg_s",
        license="Apache-2.0",
        author_script="scripts/build_assets/dose_flow_display.py",
        acceptance=dict.fromkeys(["collision_overlay", "functions", "robot_video"], "not_checked"),
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    return folder


def register(folder):
    from rbench.env.scene.assets import AssetLibrary
    from scripts.build_assets.build_asset_index import build as build_index
    from scripts.build_assets.package import register as register_one

    meta = json.loads((folder / "asset.json").read_text())
    relative = folder.relative_to(ROOT / "assets").as_posix()
    key = register_one(AssetLibrary(ROOT / "assets"), relative, meta)
    path = ROOT / "assets/catalog/warehouse/manufactured_assets.yaml"
    catalog = yaml.safe_load(path.read_text())
    catalog["assets"][key] = dict(asset=key, bundle=relative)
    path.write_text(yaml.safe_dump(catalog, sort_keys=False))
    documents, manifest = build_index(ROOT)
    for name, document in {**documents, "index": manifest}.items():
        (ROOT / f"assets/catalog/{name}.yaml").write_text(yaml.safe_dump(document, sort_keys=False))


if __name__ == "__main__":
    folder = build()
    register(folder)
    print(folder)
