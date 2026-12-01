"""Check or prepare every TRACK obstacle containment derivative.

Run from a source checkout with ``python -m scripts.build_assets.prepare_track_packing``.
The source assets must already be installed; this command never downloads assets.
"""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import yaml

REPOSITORY = Path(__file__).resolve().parents[2]
TASK_CONFIG = REPOSITORY / "rbench/task/config/TRACK-CLEAR-01/task.yaml"
FILES = ("asset.usd", "containment.npz", "parameters.yaml", "metadata.json", "asset.json")


def required_recipes(config=TASK_CONFIG):
    """Include mandatory high cargo and optionally boxed low obstacles."""
    definition = yaml.safe_load(Path(config).read_text())
    obstacle_ids = definition["parameters"]["obstacle_placement"]["obstacle_ids"]
    entities = {entity["entity_id"]: entity for entity in definition["entities"]}
    found = set()
    for name in obstacle_ids:
        entity = entities[name]
        for recipe in [entity["asset"], *entity.get("asset_choices", [])]:
            parts = Path(recipe).parts
            if "assets" not in parts:
                raise ValueError(f"Expected an external asset recipe for {name}: {recipe}")
            relative = Path(*parts[parts.index("assets") + 1 :])
            if ".." in relative.parts or relative.name != "parameters.yaml":
                raise ValueError(f"Invalid source recipe: {recipe}")
            found.add(relative)
    return sorted(found)


def derivative(recipe):
    source = Path(recipe).parent
    return source.parent.parent / (source.parent.name + "_packing") / "v1"


def _json(path):
    return json.loads(path.read_text())


def _source_dependencies(source):
    from pxr import Ar, UsdUtils

    recipe = yaml.safe_load((source / "parameters.yaml").read_text())
    manifest = _json(source / "asset.json")
    _json(source / "metadata.json")
    usd = source / recipe["parameters"]["usd_path"]
    if not usd.is_file():
        raise FileNotFoundError(f"Missing source USD: {usd}")
    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(usd))
    unexpected = set(missing) - set(manifest.get("runtime_dependencies", []))
    if unexpected:
        raise FileNotFoundError(f"Missing source dependencies for {source}: {sorted(unexpected)}")
    files = {source / name for name in ("parameters.yaml", "metadata.json", "asset.json")}
    for value in [*(layer.realPath for layer in layers), *assets]:
        if value:
            files.add(Path(Ar.SplitPackageRelativePathOuter(value)[0]))
    for name in manifest.get("files", []):
        if name.lower().endswith((".json", ".yaml", ".txt", ".md")):
            files.add(source / name)
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(f"Missing source/provenance dependency: {file}")
    return files


def _vertices(path):
    with np.load(path, allow_pickle=False) as data:
        vertices = np.asarray(data["vertices"], dtype=float)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) < 4
        or not np.isfinite(vertices).all()
    ):
        raise ValueError(f"Invalid containment vertices: {path}")
    return np.unique(vertices, axis=0)


def _validate_existing(actual, expected):
    from pxr import Sdf

    for name in FILES:
        if not (actual / name).is_file():
            raise ValueError(f"Incomplete existing bundle; refusing to replace: {actual / name}")
    a, b = _vertices(actual / "containment.npz"), _vertices(expected / "containment.npz")
    if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=1e-10):
        raise ValueError(f"Existing containment differs from source hull: {actual}")
    for name in ("parameters.yaml",):
        if yaml.safe_load((actual / name).read_text()) != yaml.safe_load(
            (expected / name).read_text()
        ):
            raise ValueError(f"Existing parameters differ from source: {actual / name}")
    a_layer = Sdf.Layer.FindOrOpen(str(actual / "asset.usd"))
    b_layer = Sdf.Layer.FindOrOpen(str(expected / "asset.usd"))
    if not a_layer or a_layer.ExportToString() != b_layer.ExportToString():
        raise ValueError(f"Existing USD reference differs from source: {actual / 'asset.usd'}")
    actual_manifest, expected_manifest = (
        _json(actual / "asset.json"),
        _json(expected / "asset.json"),
    )
    for field in ("usd", "parameters", "metadata", "files", "runtime_dependencies"):
        if actual_manifest.get(field) != expected_manifest.get(field):
            raise ValueError(f"Existing manifest differs ({field}): {actual / 'asset.json'}")
    for field in ("source_bundle",):
        if (
            actual_manifest.get("provenance", {}).get(field)
            != expected_manifest["provenance"][field]
        ):
            raise ValueError(f"Existing provenance differs ({field}): {actual / 'asset.json'}")
    # Published derivatives predate the scripts/prepare -> scripts/build_assets move.
    if actual_manifest.get("provenance", {}).get("builder") not in {
        "scripts.prepare.build_track_packing_geometry",
        "scripts.build_assets.build_track_packing_geometry",
    }:
        raise ValueError(f"Unrecognized existing measurement builder: {actual / 'asset.json'}")
    containment = _json(actual / "metadata.json").get("passive", {}).get("containment", {})
    if containment.get("vertices") != "containment.npz" or containment.get("frame") != "asset root":
        raise ValueError(f"Existing containment metadata differs: {actual / 'metadata.json'}")


def prepare(asset_root, *, check=False, config=TASK_CONFIG):
    """Preflight every source and existing bundle before installing anything."""
    from scripts.build_assets.build_track_packing_geometry import build_one

    root = Path(asset_root).absolute()
    recipes = required_recipes(config)
    dependencies = {}
    for recipe in recipes:
        dependencies[recipe] = _source_dependencies(root / recipe.parent)
    report = []
    with tempfile.TemporaryDirectory(prefix="rbench-track-packing-") as temporary:
        staging = Path(temporary) / "assets"
        staged = []
        for recipe in recipes:
            source = root / recipe.parent
            mirror = staging / recipe.parent
            mirror.parent.mkdir(parents=True, exist_ok=True)
            mirror.symlink_to(source.resolve(), target_is_directory=True)
            expected = build_one(staging, staging / recipe)
            relative = derivative(recipe)
            target = root / relative
            # The builder records resolved dependencies. Make those records relative
            # to the eventual destination, not the disposable staging directory.
            manifest = _json(expected / "asset.json")
            manifest["dependencies"] = sorted(
                os.path.relpath((expected / value).resolve(), target).replace("\\", "/")
                for value in manifest.get("dependencies", [])
            )
            (expected / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
            exists = target.exists() or target.is_symlink()
            if exists:
                _validate_existing(target, expected)
            hashes = {
                os.path.relpath(file, root).replace("\\", "/"): hashlib.sha256(
                    file.read_bytes()
                ).hexdigest()
                for file in sorted(dependencies[recipe])
            }
            report.append(
                {
                    "source": recipe.as_posix(),
                    "target": relative.as_posix(),
                    "status": "verified" if exists else "missing" if check else "generated",
                    "source_sha256": hashes,
                }
            )
            if not exists:
                staged.append((expected, target))
        if not check:
            for expected, target in staged:
                # Exclusive creation refuses a destination created since preflight.
                # Never remove or repair an existing directory, even if incomplete.
                target.parent.mkdir(parents=True, exist_ok=True)
                target.mkdir(exist_ok=False)
                try:
                    for name in FILES:
                        with (target / name).open("xb") as stream:
                            stream.write((expected / name).read_bytes())
                except BaseException:
                    shutil.rmtree(target)
                    raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument(
        "--check", action="store_true", help="Validate without installing; missing bundles fail"
    )
    parser.add_argument(
        "--report", type=Path, help="Write source hashes and per-candidate status as JSON"
    )
    args = parser.parse_args()
    try:
        report = prepare(args.asset_root, check=args.check)
    except ImportError as error:
        parser.exit(
            1,
            f"TRACK obstacle assets require the repository's USD dependencies: {error}\nInstall with: pip install -e '.[usd]'\n",
        )
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"TRACK obstacle assets: {error}\n")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    missing = sum(row["status"] == "missing" for row in report)
    generated = sum(row["status"] == "generated" for row in report)
    print(f"Checked {len(report)} candidates: {generated} generated, {missing} missing")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
