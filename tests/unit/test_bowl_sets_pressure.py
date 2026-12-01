"""Pressure cases use explicit CPU poses/forces, not robot exploit evidence."""

from copy import deepcopy
from math import cos, pi, sin

import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_bowl_sets_score import episode as baseline_episode


@pytest.fixture
def episode():
    return baseline_episode.__wrapped__()


@pytest.mark.parametrize("share", [0, 0.01, 0.49, 0.5, 0.500001, 0.51, 1])
def test_nesting_requires_dominant_reported_upward_support(episode, share):
    task, state = episode
    small = state["entities"]["blue_small"]
    weight = task.parts["blue_small"].parameters["mass_kg"] * 9.81
    small["support_contact_force_w"] = {
        "blue_large": (0, 0, weight * share),
        "blue_tray": (0, 0, weight * (1 - share)),
    }
    large_weight = task.parts["blue_large"].parameters["mass_kg"] * 9.81
    state["entities"]["blue_large"]["support_contact_force_w"] = {
        "blue_tray": (0, 0, large_weight + weight * share)
    }
    if share < 1:
        state["contact_points"].append(
            (
                "/World/Objects/blue_small/body/collision",
                "/World/Objects/blue_tray/ContactGeometry/floor_000",
                (0.1, 0.33, 0.8442),
                (0, 0, 1),
            )
        )
    assert task.nested("blue", state) is (share > 0.5)
    task.evaluate({**state, "sim_time_s": 0})
    result = task.evaluate({**state, "sim_time_s": 0.5})
    assert result.score == (100 if share > 0.5 else 65)
    assert result.status == (TaskStatus.SUCCESS if share > 0.5 else TaskStatus.RUNNING)


@pytest.mark.parametrize("color", ["blue", "cream"])
def test_current_credit_requires_release_of_both_bowls(episode, color):
    task, state = episode
    large, small = task.pairs[color]
    for name in (large, small):
        changed = deepcopy(state)
        changed["entities"][name]["grasped"] = True
        assert not task.nested_on_tray(color, changed)


@pytest.mark.parametrize("tilt", [pi / 4 - 1e-6, pi / 4, pi / 4 + 1e-6])
def test_small_axis_alignment_boundary(episode, tilt):
    task, state = episode
    state["entities"]["blue_small"]["rotation"] = (
        (cos(tilt), 0, sin(tilt)),
        (0, 1, 0),
        (-sin(tilt), 0, cos(tilt)),
    )
    assert task.nested("blue", state) is (tilt < pi / 4)


def test_wrong_named_support_cannot_nest(episode):
    task, state = episode
    state["entities"]["blue_small"]["support_contact_force_w"] = {"cream_large": (0, 0, 3.14)}
    assert not task.nested("blue", state)


def test_foreign_loaded_contact_restarts_current_state_stability(episode):
    task, state = episode
    assert task.evaluate({**state, "sim_time_s": 0}).score == 90
    pulse = deepcopy(state)
    pulse["contact_points"].append(
        (
            "/World/Objects/blue_small/body/collision",
            "/World/Objects/foreign/body",
            (0.1, 0.33, 0.854),
            (1, 0, 0),
        )
    )
    assert task.evaluate({**pulse, "sim_time_s": 0.495}).score == 65
    assert task.evaluate({**state, "sim_time_s": 0.5}).score == 90
    assert task.since == 0.5
    assert task.evaluate({**state, "sim_time_s": 0.995}).status == TaskStatus.RUNNING
    assert task.evaluate({**state, "sim_time_s": 1}).score == 100


def test_repeat_evaluation_does_not_advance_joint_dwell(episode):
    task, state = episode
    for _ in range(25):
        result = task.evaluate({**state, "sim_time_s": 0})
        assert (result.status, result.score) == (TaskStatus.RUNNING, 90)
    assert task.since == 0


def test_departure_failure_wins_over_simultaneous_success(episode):
    task, state = episode
    task.evaluate({**state, "sim_time_s": 0})
    y = task.config.departure_y_m + 0.001
    for name in ("blue_tray", "blue_large", "blue_small"):
        x, _, z = state["entities"][name]["position"]
        state["entities"][name]["position"] = (x, y, z)
    assert all(task.pair_delivered(color, state) for color in task.pairs)
    result = task.evaluate({**state, "sim_time_s": 0.5})
    assert (result.status, result.reason) == (TaskStatus.FAILURE, "shipping_window_missed")
    assert result.score < 100


@pytest.mark.parametrize("seed", [0, 16, 18, 99])
def test_native_feed_sampling_keeps_trays_clear_of_bowls(monkeypatch, seed):
    from omegaconf import OmegaConf

    from rbench.env.scene.scene_types import EntitySpec
    from rbench.task.registry import task_config_path
    from rbench.task.shared.background_clutter import entity_bounds
    from rbench.task.tasks import bowl_sets

    config = OmegaConf.load(task_config_path("C-BOWL-SETS")).parameters
    config.entities = []  # Normal resolution embeds declarations here; this fixture supplies them below.
    entities = [
        EntitySpec(
            "conveyor",
            "conveyor",
            "template/cuboid",
            (0.1, 0, 0.82),
            {"half_size": (0.14, 2.05, 0.02)},
        )
    ]
    for color, (large, small) in bowl_sets.BowlSetsTask.pairs.items():
        for name, radius in [(large, 0.08), (small, 0.055)]:
            entities.append(
                EntitySpec(
                    name,
                    "movable",
                    "template/cuboid",
                    (0.1, 0, 0.8482),
                    {"half_size": (radius, radius, 0.03)},
                )
            )
        entities.append(
            EntitySpec(
                color + "_tray",
                "movable_container",
                "template/cuboid",
                (0.1, -0.4, 0.8435),
                {"half_size": (0.12, 0.135, 0.003)},
            )
        )
    monkeypatch.setattr(bowl_sets, "configured_entities", lambda *args: tuple(entities))
    task = bowl_sets.BowlSetsTask(config)
    task.sample_episode(seed)
    tail = min(entity_bounds(task.parts[n])[0][1] for pair in task.pairs.values() for n in pair)
    for name, band in zip(task.sampled["tray_order"], config.tray_feed_y_m, strict=True):
        low, high = entity_bounds(task.parts[name])
        assert high[1] <= tail - 0.01 + 1e-10
        assert band[0] <= task.parts[name].position[1] <= band[1]
        tail = low[1]


def test_low_normal_force_without_competing_support_is_not_rejected_by_weight(episode):
    # Tangential/friction support is absent from this normal-only channel.
    # Preserve the original 0.02 N contact floor, rather than inventing an mg gate.
    task, state = episode
    state["entities"]["blue_small"]["support_contact_force_w"] = {"blue_large": (0, 0, 0.1)}
    assert task.nested("blue", state)
