"""Reuse the existing support mats with explicit contact-reporting fixture bodies."""

import json
import os
import shutil

import yaml
from pxr import Sdf, Usd, UsdPhysics, UsdUtils

from scripts.build_assets.mixing_assets import ROOT
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register


def main():
    catalog_path = ROOT / "assets/catalog/warehouse/manufactured_designs.yaml"
    catalog = yaml.safe_load(catalog_path.read_text())
    definition = json.loads(json.dumps(catalog["families"]["support_mat"]))
    definition.update(root="models/furniture/contact_support_mat", assets={})
    catalog["families"]["contact_support_mat"] = definition
    catalog_path.write_text(yaml.safe_dump(catalog, sort_keys=False))
    bundles = []
    for source in sorted((ROOT / "assets/models/furniture/support_mat/variants").glob("*/v1")):
        folder = (
            ROOT
            / "assets/models/furniture/contact_support_mat/variants"
            / source.parent.name
            / "v1"
        )
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("asset.usd", "parameters.yaml", "metadata.json", "asset.json"):
            shutil.copyfile(source / name, folder / name)
        layer = Sdf.Layer.FindOrOpen(str(folder / "asset.usd"))
        UsdUtils.ModifyAssetPaths(
            layer,
            lambda path: os.path.relpath((source / path).resolve(), folder) if path else path,
        )
        layer.Save()
        stage = Usd.Stage.Open(layer)
        UsdPhysics.RigidBodyAPI.Apply(stage.GetDefaultPrim()).CreateKinematicEnabledAttr(True)
        stage.GetRootLayer().Save()
        params = yaml.safe_load((folder / "parameters.yaml").read_text())
        params["parameters"]["contact_target"] = True
        (folder / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
        meta = json.loads((folder / "metadata.json").read_text())
        shared = meta.get("geometry", {}).get("shared_design")
        if shared:
            meta["geometry"]["shared_design"] = os.path.relpath((source / shared).resolve(), folder)
        meta.setdefault("physics", {})["contact_target"] = True
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        manifest = json.loads((folder / "asset.json").read_text())
        manifest.update(
            asset_id="contact_" + manifest["asset_id"],
            family="contact_support_mat",
            version=1,
            author_script="scripts/build_assets/support_assets.py",
        )
        manifest["provenance"]["source_bundle"] = source.relative_to(ROOT / "assets").as_posix()
        manifest["acceptance"] = dict(
            collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
        )
        (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
        refresh_dependencies(folder / "asset.json")
        bundles.append(folder)
    register(bundles)
    print("Adapted", len(bundles), "existing mats; appearance and collision geometry retained")


if __name__ == "__main__":
    main()
