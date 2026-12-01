"""Inline and file-backed clutter pools share resolution and validation rules."""

from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf

from rbench.env.scene.scene_types import EntitySpec
from rbench.task.shared.background_clutter import (
    prepare_background_clutter,
    sample_background_clutter,
)
from rbench.task.shared.clutter import prepare_clutter


@pytest.fixture
def pool_files(tmp_path):
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    for color in ("source", "blue"):
        (recipes / f"{color}.yaml").write_text(
            yaml.safe_dump(
                {"asset_id": "usd", "parameters": {"usd_path": f"{color}.usd", "mass": 0.1}}
            )
        )
    declaration = {
        "placement": {
            "table_bounds_xy_m": [[-0.4, -0.6], [0.4, 0.6]],
            "edge_clearance_m": 0.02,
            "minimum_gap_m": 0.01,
        },
        "table_colliders": ["/World/Table"],
        "assets": [
            {
                "name": "bottle",
                "category": "laboratory",
                "instrument_family": "reagent_bottle",
                "asset": "recipes/source.yaml",
                "bounds_m": [[-0.02, -0.02, 0], [0.02, 0.02, 0.1]],
                "functional": False,
                "orientation_wxyz": [1, 0, 0, 0],
                "color_variants": [
                    {"name": color, "asset": f"recipes/{color}.yaml"}
                    for color in ("source", "blue")
                ],
            }
        ],
    }
    (tmp_path / "pool.yaml").write_text(yaml.safe_dump(declaration))
    return tmp_path / "task.yaml", declaration


def prepare(pool, owner, background=False, sources=None):
    spec = {"enabled": True, "profile": "interaction_clutter", "pool": pool, "count": [1, 2]}
    if background:
        spec.update(
            profile="background_clutter",
            regions=[
                {"support": "table", "bounds_xy_m": [[-0.3, -0.4], [0.3, 0.4]], "surface_z_m": 0.8}
            ],
            reserved_xy_m=[],
        )
        return prepare_background_clutter(spec, owner, sources)
    return prepare_clutter(spec, owner, sources, allow_color_variants=True)


@pytest.mark.parametrize("background", [False, True])
def test_inline_pool_matches_file_and_tracks_recipe_sources(pool_files, background):
    owner, declaration = pool_files
    original = deepcopy(declaration)
    sources = []
    inline = prepare(declaration, owner, background, sources)
    external = prepare("pool.yaml", owner, background)
    assert inline == external
    assert declaration == original
    assert {Path(source["path"]) for source in sources} == {
        owner.parent / "recipes/source.yaml",
        owner.parent / "recipes/blue.yaml",
    }
    choices = inline["assets"][0]["color_variants"]
    assert [choice["name"] for choice in choices] == ["source", "blue"]
    assert choices[1]["entity"]["parameters"]["usd_path"] == str(owner.parent / "recipes/blue.usd")


@pytest.mark.parametrize("background", [False, True])
def test_external_pool_keeps_its_own_relative_path_owner(pool_files, background):
    owner, declaration = pool_files
    nested = owner.parent / "nested"
    nested.mkdir()
    external = deepcopy(declaration)
    item = external["assets"][0]
    item["asset"] = "../recipes/source.yaml"
    for variant in item["color_variants"]:
        variant["asset"] = "../" + variant["asset"]
    (nested / "pool.yaml").write_text(yaml.safe_dump(external))
    prepared = prepare("nested/pool.yaml", owner, background)
    item = prepared["assets"][0]
    assert item["entity"]["parameters"]["usd_path"] == str(owner.parent / "recipes/source.usd")
    assert item["color_variants"][1]["entity"]["parameters"]["usd_path"] == str(
        owner.parent / "recipes/blue.usd"
    )


@pytest.mark.parametrize("mixed", [False, True])
def test_background_accepts_inline_pool_lists_and_deduplicates_recipes(pool_files, mixed):
    owner, declaration = pool_files
    pools = [declaration, "pool.yaml"] if mixed else [declaration]
    assert prepare(pools, owner, background=True) == prepare(declaration, owner, background=True)


@pytest.mark.parametrize("make_sequence", [tuple, OmegaConf.create], ids=["tuple", "ListConfig"])
def test_background_accepts_legacy_pool_sequences(pool_files, make_sequence):
    owner, _ = pool_files
    paths = ["pool.yaml"]
    expected_sources = []
    expected = prepare(paths, owner, background=True, sources=expected_sources)

    sources = []
    assert prepare(make_sequence(paths), owner, background=True, sources=sources) == expected
    assert sources == expected_sources


@pytest.mark.parametrize("pool", [None, [], 0, True, [None], ["pool.yaml", 3]])
def test_background_rejects_invalid_pool_types(pool_files, pool):
    owner, _ = pool_files
    with pytest.raises(ValueError, match="pool paths or inline mappings"):
        prepare(pool, owner, background=True)


@pytest.mark.parametrize(("support", "threshold"), [("conveyor", 0.0), ("table", None)])
def test_only_conveyor_clutter_overrides_sleep_threshold(pool_files, support, threshold):
    owner, declaration = pool_files
    settings = prepare(declaration, owner, background=True)
    settings["count"] = [1, 1]
    settings["regions"][0]["support"] = support
    role = "conveyor" if support == "conveyor" else "static"
    surface = EntitySpec(
        support, role, "template/cuboid", (0, 0, 0.7), {"half_size": [0.4, 0.5, 0.1]}
    )
    entities, _ = sample_background_clutter((surface,), settings, seed=0, task_id="TEST")
    _, item = entities
    assert item.parameters["rigid_properties"].get("sleep_threshold") == threshold


@pytest.mark.parametrize("invalid", ["missing_placement", "negative_gap", "non_unit_orientation"])
def test_inline_pool_preserves_declaration_validation(pool_files, invalid):
    owner, declaration = pool_files
    if invalid == "missing_placement":
        del declaration["placement"]
    elif invalid == "negative_gap":
        declaration["placement"]["minimum_gap_m"] = -0.01
    else:
        declaration["assets"][0]["orientation_wxyz"] = [2, 0, 0, 0]
    with pytest.raises(ValueError, match="clutter"):
        prepare(declaration, owner, background=True)
