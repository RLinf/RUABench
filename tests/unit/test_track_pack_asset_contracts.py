"""Asset-pool drift checks; installed packing geometry is verified separately."""

from pathlib import Path

import pytest
import yaml

CONFIG = Path(__file__).resolve().parents[2] / "rbench/task/config"


def definition(task_id):
    return yaml.safe_load((CONFIG / task_id / "task.yaml").read_text())


@pytest.mark.parametrize("group", ["carton", "tray"])
def test_composite_carton_and_tray_candidates_follow_current_atomic_pool(group):
    composite = definition("TRACK-PACK-01")["asset_pool"][group]
    atomic = definition("CARTON-SHIP-01")["asset_pool"][group]
    assert set(composite) == set(atomic)
    for choice in composite:
        actual, expected = composite[choice]["entities"], atomic[choice]["entities"]
        assert set(actual) == set(expected)
        for name in actual:
            assert actual[name]["asset"] == expected[name]["asset"]
            assert actual[name].get("asset_choices") == expected[name].get("asset_choices")


def test_composite_has_no_independent_carton_cargo_pool_or_replacement_entities():
    composite = definition("TRACK-PACK-01")
    atomic = definition("TRACK-CLEAR-01")
    assert composite["parameters"]["packing"]["object_ids"] == []
    assert not any(name.startswith("cargo") for name in composite["asset_pool"])
    assert not any(item["entity_id"].startswith("cargo") for item in composite["entities"])
    ids = atomic["parameters"]["obstacle_placement"]["obstacle_ids"]
    entities = {item["entity_id"]: item for item in atomic["entities"]}
    assert len(ids) == 8 and len(set(ids)) == 8
    assert all(entities[name].get("asset_choices") for name in ids)


def packing_geometry_paths():
    atomic = definition("TRACK-CLEAR-01")
    obstacle_ids = atomic["parameters"]["obstacle_placement"]["obstacle_ids"]
    paths = set()
    for item in atomic["entities"]:
        if item["entity_id"] not in obstacle_ids:
            continue
        for choice in item["asset_choices"]:
            recipe = (CONFIG / "TRACK-CLEAR-01" / choice).resolve()
            source = recipe.parent
            if recipe.is_file():
                usd = yaml.safe_load(recipe.read_text())["parameters"]["usd_path"]
                source = (recipe.parent / usd).resolve().parent
            paths.add(source.parent.parent / (source.parent.name + "_packing") / "v1")
    return sorted(paths)


@pytest.mark.parametrize("directory", packing_geometry_paths(), ids=lambda p: p.parent.name)
def test_installed_atomic_obstacle_asset_has_its_external_packing_geometry(directory):
    # The dataset is external. Missing installation must remain an explicit skip,
    # never be counted as validation that all random obstacle assets fit the box.
    if not directory.exists():
        pytest.skip(f"External packing asset is not installed: {directory}")
    assert (directory / "asset.usd").is_file()
    assert (directory / "containment.npz").is_file()
