"""Upstream material sampling and C-BOWL-SETS scoring contracts."""

import json
from random import Random

import pytest

from rbench.env.scene import scene_manager
from rbench.runner import load_task_definition


@pytest.fixture
def catalog(monkeypatch):
    pools = {role: [role + str(n) for n in range(5)] for role in ["table", "wall", "floor"]}
    monkeypatch.setattr(
        scene_manager, "load_material_candidates", lambda settings: (None, {"pools": pools})
    )
    return pools


@pytest.mark.parametrize("seed", [0, 1, 18, 99])
def test_independent_materials_use_upstream_appearance_seed(catalog, seed):
    incoming = Random(9876)
    before = incoming.getstate()
    config = {"enabled": True, "independent_rng": True, "surfaces": ["table", "wall", "floor"]}
    result = scene_manager.sample_appearance(config, seed, rng=incoming)
    expected = Random(f"{seed}:appearance")
    assert result["surfaces"] == {
        role: expected.choice(catalog[role]) for role in config["surfaces"]
    }
    assert incoming.getstate() == before


@pytest.mark.parametrize("seed", [0, 1, 18])
def test_pool_override_keeps_unrelated_surfaces_stable(catalog, seed):
    config = {"enabled": True, "independent_rng": True, "surfaces": ["table", "wall", "floor"]}
    normal = scene_manager.sample_appearance(config, seed, rng=Random(10))
    override = {**config, "pools": {"wall": catalog["wall"][:2]}}
    changed = scene_manager.sample_appearance(override, seed, rng=Random(30))
    assert changed["surfaces"]["table"] == normal["surfaces"]["table"]
    assert changed["surfaces"]["floor"] == normal["surfaces"]["floor"]
    assert changed["surfaces"]["wall"] == Random(f"{seed}:wall").choice(catalog["wall"][:2])


def test_disabled_appearance_does_not_consume_task_rng():
    rng = Random(8)
    before = rng.getstate()
    assert scene_manager.sample_appearance({"enabled": False}, 0, rng=rng) == {"enabled": False}
    assert rng.getstate() == before


@pytest.mark.parametrize(
    ("task_id", "profile", "count", "limit"),
    [
        ("C-BOWL-SETS", "background_clutter", 11, 12),
        ("C-BOWL-SETS", "background_clutter", 12, 12),
        ("C-BOWL-SETS", "background_clutter", 13, 12),
        ("W-U02", "background_clutter", 10, 10),
        ("W-U02", "background_clutter", 11, 10),
        ("C-PICKLE-IRON-OXYGEN", "background_clutter", 10, 10),
        ("C-PICKLE-IRON-OXYGEN", "background_clutter", 11, 10),
        ("BALL-REFLECT-01", "interaction_clutter", 10, 10),
        ("BALL-REFLECT-01", "interaction_clutter", 11, 10),
    ],
)
def test_clutter_limit_uses_task_id_for_inherited_variants(
    tmp_path, task_id, profile, count, limit
):
    pool = {
        "assets": [],
        "placement": {
            "table_bounds_xy_m": [[0, 0], [1, 1]],
            "edge_clearance_m": 0.01,
            "minimum_gap_m": 0.01,
        },
    }
    spec = {"enabled": True, "profile": profile, "pool": "pool.yaml", "count": [count, count]}
    if profile == "background_clutter":
        spec["regions"] = [
            {"support": "table_support", "bounds_xy_m": [[0, 0], [1, 1]], "surface_z_m": 0.8}
        ]
        spec["reserved_xy_m"] = []
    if task_id == "C-PICKLE-IRON-OXYGEN":
        spec["pool"] = pool
    else:
        (tmp_path / "pool.yaml").write_text(json.dumps(pool))
    definition = {"task_id": task_id, "variants": {"check": {"distractors": spec}}}
    task_path = tmp_path / "custom.yaml"
    task_path.write_text(json.dumps(definition))

    if count > limit:
        with pytest.raises(ValueError, match=rf"within 1\.\.{limit}$"):
            load_task_definition(task_path, variant="check")
    else:
        loaded = load_task_definition(task_path, variant="check")
        key = "background_clutter" if profile == "background_clutter" else "clutter"
        assert loaded["parameters"][key]["count"] == [count, count]


@pytest.mark.parametrize(
    ("blue", "cream", "expected"),
    [
        ("table", "table", 0),
        ("bottom", "table", 20),
        ("bottom", "bottom", 40),
        ("nested", "table", 45),
        ("nested", "bottom", 65),
        ("nested", "nested", 90),
    ],
)
def test_public_interface_preserves_native_current_credit(blue, cream, expected, monkeypatch):
    from tests.unit.test_bowl_sets_score import episode

    task, state = episode.__wrapped__()
    for color, placement in (("blue", blue), ("cream", cream)):
        large, small = task.pairs[color]
        if placement == "table":
            state["entities"][large]["support_contact_force_w"] = {"table_support": (0, 0, 6.26)}
        elif placement == "bottom":
            state["entities"][small]["grasped"] = True
    state = {**state, "sim_time_s": 0}
    checked = task.check_subtasks(state)
    native = task.evaluate(state)

    def no_repeat(*args, **kwargs):
        raise AssertionError("verify/calculate_score must consume the existing checks")

    monkeypatch.setattr(task, "evaluate", no_repeat)
    monkeypatch.setattr(task, "pair_delivered", no_repeat)
    status, reason = task.verify(state, checked)
    score, metrics = task.calculate_score(checked[0], status)
    assert (status, reason, score, metrics) == (
        native.status,
        native.reason,
        expected,
        native.metrics,
    )


def test_public_interface_shared_dwell_repeats_and_terminal_success():
    from rbench.task.base import TaskStatus
    from tests.unit.test_bowl_sets_score import episode

    task, state = episode.__wrapped__()
    for now, expected in ((0, 90), (0, 90), (0.495, 90), (0.5, 100)):
        current = {**state, "sim_time_s": now}
        checked = task.check_subtasks(current)
        status, reason = task.verify(current, checked)
        score, metrics = task.calculate_score(checked[0], status)
        native = task.evaluate(current)
        assert (status, reason, score, metrics) == (
            native.status,
            native.reason,
            expected,
            native.metrics,
        )
    assert status == TaskStatus.SUCCESS
    # Existing native terminal success remains latched; interface must agree.
    state["entities"]["blue_small"]["position"] = (0.1, 0.33, 0.2)
    checked = task.check_subtasks({**state, "sim_time_s": 1})
    assert task.verify(state, checked)[0] == TaskStatus.SUCCESS
    assert task.calculate_score(checked[0], TaskStatus.SUCCESS)[0] == 100


@pytest.mark.parametrize("failure", ["timeout", "bowl_lost", "shipping_window_missed"])
def test_public_interface_native_failure_priority_and_partial_credit(failure):
    from rbench.task.base import TaskStatus
    from tests.unit.test_bowl_sets_score import episode

    task, state = episode.__wrapped__()
    state["entities"]["blue_small"]["grasped"] = True
    if failure == "bowl_lost":
        state["entities"]["cream_small"]["position"] = (0.1, -0.33, 0.2)
    if failure == "shipping_window_missed":
        for name in ("blue_tray", "blue_large", "blue_small"):
            x, _, z = state["entities"][name]["position"]
            state["entities"][name]["position"] = (x, task.config.departure_y_m + 0.001, z)
    current = {**state, "sim_time_s": task.config.timeout_s if failure == "timeout" else 0}
    checked = task.check_subtasks(current)
    native = task.evaluate(current)
    status, reason = task.verify(current, checked)
    score, metrics = task.calculate_score(checked[0], status)
    assert (status, reason, score, metrics) == (
        TaskStatus.FAILURE,
        failure,
        native.score,
        native.metrics,
    )
