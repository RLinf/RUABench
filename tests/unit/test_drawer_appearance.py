"""CPU contracts for shared surface sampling and the real drawer resolver."""

import inspect
from copy import deepcopy
from pathlib import Path
from random import Random

import pytest
from omegaconf import OmegaConf

from rbench.env.scene import scene_manager
from rbench.runner import resolve_episode
from rbench.task.registry import create_task


@pytest.fixture
def catalog(monkeypatch):
    value = {
        "pools": {
            "table": ["t0", "t1", "t2"],
            "wall": ["w0", "w1"],
            "floor": ["f0", "f1", "f2", "f3"],
        }
    }
    monkeypatch.setattr(
        scene_manager, "load_material_candidates", lambda settings: (Path("."), value)
    )
    return value


@pytest.mark.parametrize("seed", [0, 1, 13])
def test_independent_surfaces_and_pool_overrides_do_not_advance_caller(catalog, seed):
    settings = {
        "enabled": True,
        "independent_rng": True,
        "surfaces": ["table", "wall", "floor"],
        "pools": {"table": ["t0", "t2"], "wall": ["w1"]},
    }
    caller = Random(seed)
    caller.random()
    before = caller.getstate()
    sampled = scene_manager.sample_appearance(settings, seed, rng=caller)
    assert caller.getstate() == before
    expected = Random(f"{seed}:appearance")
    surfaces = {role: expected.choice(catalog["pools"][role]) for role in settings["surfaces"]}
    for role, values in settings["pools"].items():
        surfaces[role] = Random(f"{seed}:{role}").choice(values)
    assert sampled == {"enabled": True, "seed": seed, "surfaces": surfaces}


def test_restricting_one_pool_keeps_other_surfaces_and_caller_rng(catalog):
    settings = {"enabled": True, "independent_rng": True, "surfaces": ["table", "wall", "floor"]}
    caller = Random(13)
    before = caller.getstate()
    full = scene_manager.sample_appearance(settings, 13, rng=caller)
    settings["pools"] = {"table": ["t1"]}
    restricted = scene_manager.sample_appearance(settings, 13, rng=caller)
    assert restricted["surfaces"]["table"] == "t1"
    for role in ["wall", "floor"]:
        assert restricted["surfaces"][role] == full["surfaces"][role]
    assert caller.getstate() == before


def test_disabled_appearance_performs_no_random_draw(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("disabled appearance must not instantiate a generator")

    monkeypatch.setattr(scene_manager, "Random", unexpected)
    caller = Random(0)
    before = caller.getstate()
    assert scene_manager.sample_appearance({"enabled": False}, 0, rng=caller) == {"enabled": False}
    assert caller.getstate() == before


@pytest.fixture(scope="module")
def resolved_episodes():
    # The sampler tests above are dependency-free. These three integration tests
    # additionally use installed official drawer/room/material metadata, no GPU.
    root = Path(inspect.getfile(resolve_episode)).resolve().parents[1]
    needed = [
        root
        / "assets/models/furniture/three_drawer_cabinet/variants/artvip_passive_sliders/v3/housing.yaml",
        root / "assets/scenes/warehouse/configs/packing_conveyor.yaml",
    ]
    if any(not path.is_file() for path in needed):
        pytest.skip("real resolver contracts require the installed official drawer assets")
    original = scene_manager.sample_appearance
    settings_seen = []

    def resolve(seed, enabled=True):
        def sampled(settings, seed, *, rng):
            selected = OmegaConf.to_container(settings, resolve=True)
            settings_seen.append(deepcopy(selected))
            selected["enabled"] = enabled
            return original(selected, seed, rng=rng)

        from unittest.mock import patch

        with patch.object(scene_manager, "sample_appearance", sampled):
            config = resolve_episode("DRAWER-DISPATCH-01", seed=seed)
        task = create_task(config.task_id, config.task)
        before = task.rng.getstate()
        scene = task.scene_spec()
        assert task.rng.getstate() == before
        return config, task, scene

    rows = {
        (seed, enabled): resolve(seed, enabled) for seed in [0, 1, 18] for enabled in [True, False]
    }
    return rows, resolve(0), settings_seen


def test_actual_drawer_layout_and_rng_are_unchanged_by_appearance_toggle(resolved_episodes):
    rows, _, _ = resolved_episodes
    for seed in [0, 1, 18]:
        on, off = rows[seed, True], rows[seed, False]
        assert on[2].entities == off[2].entities
        assert on[1].sampled["stock_positions"] == off[1].sampled["stock_positions"]
        assert on[1].rng.getstate() == off[1].rng.getstate()
        assert on[0].task._random_state == off[0].task._random_state
        assert on[0].environment.rendering.background == off[0].environment.rendering.background


def test_actual_drawer_inherits_shared_material_pools_and_restores_0_1_0(resolved_episodes):
    rows, restored, settings_seen = resolved_episodes
    first, middle = rows[0, True], rows[1, True]
    assert settings_seen[0]["independent_rng"] is True
    assert settings_seen[0]["enabled"] is True
    assert settings_seen[0]["surfaces"] == ["table", "wall", "floor"]
    for config, _, _ in [first, middle, restored]:
        settings = OmegaConf.to_container(config.environment.rendering.appearance, resolve=True)
        _, materials = scene_manager.load_material_candidates(settings)
        for role, selected in settings["selection"]["surfaces"].items():
            assert selected in settings["pools"].get(role, materials["pools"][role])
    assert (
        first[0].environment.rendering.appearance.selection
        == restored[0].environment.rendering.appearance.selection
    )
    assert (
        first[0].environment.rendering.appearance.selection
        != middle[0].environment.rendering.appearance.selection
    )
    assert first[2].entities == restored[2].entities


def test_same_task_sample_0_1_0_restores_stock_clutter_and_rng(resolved_episodes):
    rows, _, _ = resolved_episodes
    task = create_task("DRAWER-DISPATCH-01", rows[0, True][0].task)
    snapshots = []
    for seed in [0, 1, 0]:
        task.sample_episode(seed)
        before = task.rng.getstate()
        scene = task.scene_spec()
        assert before == task.rng.getstate()
        snapshots.append((scene.entities, deepcopy(task.sampled), before))
    assert snapshots[0] == snapshots[2]
    assert snapshots[0][0] != snapshots[1][0]
