"""Create an editable candidate from the selected current asset.

Example: python -m scripts.build_assets.asset_candidate --source PATH/v2 --output PATH/v3
The output must not exist. Review and register the edited candidate explicitly.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

from pxr import Usd, UsdUtils

from scripts.build_assets.package import refresh_dependencies, write_json


def create(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    version = output.name
    if not version.startswith("v") or not version[1:].isdigit():
        raise ValueError("Output must be a version folder such as v3")
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((source / "asset.json").read_text())
    stage = Usd.Stage.Open(str(source / manifest["usd"]))
    if stage is None:
        raise ValueError("Source USD could not be opened")
    layer = stage.Flatten()
    UsdUtils.ModifyAssetPaths(
        layer, lambda path: os.path.relpath(path, output) if Path(path).is_absolute() else path
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, output)
    layer.Export(str(output / manifest["usd"]))
    manifest["version"] = int(version[1:])
    manifest["acceptance"] = dict.fromkeys(
        ("collision_overlay", "functions", "robot_video"), "not_checked"
    )
    manifest["provenance"]["author"] = "scripts/build_assets/asset_candidate.py"
    write_json(output / "asset.json", manifest)
    metadata = json.loads((output / "metadata.json").read_text())
    metadata.pop("calibration", None)
    for key in ("validation", "verification"):
        if key in metadata.get("physics", {}):
            metadata["physics"][key] = "not_checked"
    for entry in metadata.get("passive", {}).get("task_compatibility", {}).values():
        entry["status"] = "not_checked"
    write_json(output / "metadata.json", metadata)
    refresh_dependencies(output / "asset.json")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(create(args.source, args.output))
