"""Select explicit distillation assets while retaining scene wiring and task rules.

Example: python -m scripts.build_assets.select_distillation_attributes --family lamp \
    --design octagonal --texture grain --color sage --output /tmp/distill-demo.yaml
The emitted profile uses paths relative to its own destination. No random sampling.
"""

import argparse
import os
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "assets/catalog/warehouse/distillation_attributes.yaml"
TASK = ROOT / "rbench/task/config/L-DISTILL-01/task.yaml"


def _rebase_paths(value, source_dir, output_dir, parent_key=None):
    """Relocate references, including nested variants, without changing task values."""
    if isinstance(value, list):
        return [_rebase_paths(item, source_dir, output_dir, parent_key) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    path_keys = {
        "asset",
        "usd_path",
        "visual_usd_path",
        "asset_path",
        "hdr",
        "panda_usd",
        "workcell_path",
        "pool",
    }
    for key, item in value.items():
        path = isinstance(item, str) and (
            key in path_keys or (parent_key == "defaults" and Path(item).name != item)
        )
        result[key] = (
            os.path.relpath((source_dir / item).absolute(), output_dir)
            if path
            else _rebase_paths(item, source_dir, output_dir, key)
        )
    return result


def select(source, family, design, texture, color, output):
    catalog = yaml.safe_load(CATALOG.read_text())
    definition = catalog["families"][family]
    record = next(
        (
            r
            for r in definition["combinations"]
            if (r["design"], r["texture"], r["color"]) == (design, texture, color)
        ),
        None,
    )
    if record is None:
        raise ValueError("Unknown design/texture/color combination")
    source, output = Path(source).absolute(), Path(output).absolute()
    if output.exists():
        raise ValueError("Output already exists; choose a new file")
    document = deepcopy(yaml.safe_load(source.read_text()))
    if document.get("task_id") != "L-DISTILL-01" or not document.get("parameters", {}).get(
        "distillation_shutdown"
    ):
        raise ValueError("Source must be a complete shutdown profile")
    entity_ids = [e["entity_id"] for e in document["entities"]]
    if len(entity_ids) != len(set(entity_ids)):
        raise ValueError("Source contains duplicate entity identifiers")
    targets = [e for e in document["entities"] if e["entity_id"] == definition["entity"]]
    if len(targets) != 1:
        raise ValueError("Source must contain exactly one selected entity")
    forbidden = {
        "mass_kg",
        "center_of_mass_m",
        "inertia_diagonal_kg_m2",
        "principal_axes_wxyz",
        "half_size",
        "physics_material",
        "rigid_properties",
    }
    for entity in document["entities"]:
        overrides = entity.get("parameters", {})
        if entity["entity_id"] in ("apparatus", "snuffer", "lamp"):
            if forbidden.intersection(overrides) or {"usd_path", "visual_usd_path"}.intersection(
                overrides
            ):
                raise ValueError(
                    "Source contains physical or USD overrides; use a clean shutdown profile"
                )
            if "parts" in overrides:
                expected = yaml.safe_load((source.parent / entity["asset"]).read_text())[
                    "parameters"
                ]["parts"]
                if entity["entity_id"] == "lamp":
                    expected = expected + [
                        dict(
                            name=n,
                            collision=False,
                            visible=False,
                            half_size=[0.001] * 3,
                            position=[0.0] * 3,
                        )
                        for n in document["parameters"]["flame_source_mesh_points"]
                    ]
                if overrides["parts"] != expected:
                    raise ValueError("Source contains stale part overrides")
    for entity in document["entities"]:
        if entity["entity_id"] != definition["entity"]:
            continue
        recipe = ROOT / record["parameters"]
        entity["asset"] = str(recipe.resolve())
        for key in ("color", "usd_path", "visual_usd_path", "parts"):
            entity.get("parameters", {}).pop(key, None)
        if family == "lamp":
            parts = yaml.safe_load(recipe.read_text())["parameters"]["parts"]
            entity.setdefault("parameters", {})["parts"] = parts + [
                dict(
                    name=name,
                    collision=False,
                    visible=False,
                    half_size=[0.001] * 3,
                    position=[0.0] * 3,
                )
                for name in document["parameters"]["flame_source_mesh_points"]
            ]
    output.parent.mkdir(parents=True, exist_ok=True)
    document = _rebase_paths(document, source.parent, output.parent)
    # Exclusive creation also refuses dangling symlinks and concurrent writers.
    with output.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(document, stream, sort_keys=False)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=TASK)
    parser.add_argument("--family", choices=("assembly", "snuffer", "lamp"), required=True)
    for field in ("design", "texture", "color"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(select(args.source, args.family, args.design, args.texture, args.color, args.output))


if __name__ == "__main__":
    main()
