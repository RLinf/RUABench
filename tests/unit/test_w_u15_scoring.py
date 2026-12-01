from math import sqrt

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.registry import task_config_path
from rbench.task.shared.rules import RuleInstance, item_seated
from rbench.task.tasks.w_u15 import Task

UP = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
DOWN = ((-1, 0, 0), (0, 1, 0), (0, 0, -1))


@pytest.fixture
def episode():
    definition = OmegaConf.load(task_config_path("W-U15"))
    config = definition.parameters
    config.tray_styles = ["white"]
    config.pickup_jitter_m = [0.0, 0.0]
    config.entities = definition.entities
    for spec in config.entities:
        if "asset_id" not in spec:
            spec.asset_id = "template/slider" if spec.role == "mechanism" else "template/compound"
    task = Task(config)
    parts = {}
    for spec in task.definitions:
        if spec.entity_id.startswith(("part", "carrier")):
            parts[spec.entity_id] = {
                "position": list(spec.position),
                "rotation": UP,
                "velocity": [0, 0, 0],
                "half_size": spec.parameters["half_size"],
                "support_contact_n": {},
                "contact_force_n": {"robot_n": 0},
            }
    state = {"entities": parts, **task.state_fields()}
    return task, state


def place(task, state, index, slot):
    item = state["entities"][f"part{index}"]
    root = state["entities"]["carrier0"]["position"]
    offset = task.bindings[slot]["offset"]
    item["position"] = [root[0], root[1] + offset[1], root[2] + 0.028]
    item["support_contact_n"] = {"carrier0": 0.5}
    return item


def observe(task, state, now):
    state["sim_time_s"] = now
    task.update(state, 0.0)
    state.update(task.state_fields())
    return task.evaluate(state).status


@pytest.mark.parametrize(
    ("style", "dx", "dy", "fits"),
    [
        ("white", 0.050, 0.0, True),
        ("blue", 0.077, 0.0, False),
        ("letter_tray", 0.082, 0.0, True),
        ("letter_tray", 0.084, 0.0, False),
        ("storage_tray", 0.079, 0.0, True),
        ("storage_tray", 0.081, 0.0, False),
        ("storage_tray", 0.0, 0.0545, False),
        ("storage_tray", 0.0, -0.0545, True),
        ("custom", 0.05, 0.0, True),
        ("custom", 0.09, 0.0, False),
    ],
)
def test_tile_footprint_uses_selected_tray(episode, style, dx, dy, fits):
    task, state = episode
    state["rule"]["tray_style"] = style
    binding = task.bindings[1]
    item = place(task, state, 0, 1)
    item["position"][0] += dx
    item["position"][1] += dy
    assert item_seated(state, "part0", binding) is fits


def test_rotated_corner_overhangs_inner_wall(episode):
    task, state = episode
    item = place(task, state, 0, 2)
    item["position"][0] += 0.068
    assert item_seated(state, "part0", task.bindings[2])
    a = sqrt(0.5)
    item["rotation"] = ((a, -a, 0), (a, a, 0), (0, 0, 1))
    assert not item_seated(state, "part0", task.bindings[2])


@pytest.mark.parametrize("release_time", [0.0, 0.9])
def test_early_release_requires_removal_and_reseating(episode, release_time):
    task, state = episode
    ordered = RuleInstance.solve(task.instance)
    unused = next(i for i in range(4) if i not in {i for i, _ in ordered})
    hidden = state["entities"][f"part{unused}"]
    hidden["rotation"] = DOWN
    assert observe(task, state, 0.0) == TaskStatus.RUNNING
    early = place(task, state, *ordered[0])
    assert observe(task, state, release_time) == TaskStatus.RUNNING
    hidden["rotation"] = UP
    assert observe(task, state, 1.0) == TaskStatus.RUNNING
    assert observe(task, state, 1.25) == TaskStatus.RUNNING
    assert len(task.revealed) == 4
    for index, slot in ordered[1:]:
        place(task, state, index, slot)
    assert observe(task, state, 1.5) == TaskStatus.RUNNING
    assert observe(task, state, 2.0) == TaskStatus.RUNNING
    early["support_contact_n"] = {}
    assert observe(task, state, 2.1) == TaskStatus.RUNNING
    early["support_contact_n"] = {"carrier0": 0.5}
    assert observe(task, state, 2.7) == TaskStatus.RUNNING
    early["position"][2] += 0.12
    assert observe(task, state, 2.8) == TaskStatus.RUNNING
    place(task, state, *ordered[0])
    assert observe(task, state, 2.9) == TaskStatus.RUNNING
    assert observe(task, state, 3.4) == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    ("field", "value"),
    [("grasped", True), ("contact_force_n", {"robot_n": 0.6}), ("velocity", [0.12, 0, 0])],
)
def test_passing_through_tray_during_inspection_is_recoverable(episode, field, value):
    task, state = episode
    ordered = RuleInstance.solve(task.instance)
    early = place(task, state, *ordered[0])
    early[field] = value
    assert observe(task, state, 0.0) == TaskStatus.RUNNING
    assert observe(task, state, 0.8) == TaskStatus.RUNNING
    assert len(task.revealed) == 4
    early.update(grasped=False, velocity=[0, 0, 0], contact_force_n={"robot_n": 0})
    for i, slot in ordered[1:]:
        place(task, state, i, slot)
    assert observe(task, state, 1.0) == TaskStatus.RUNNING
    assert observe(task, state, 1.5) == TaskStatus.SUCCESS


def score_at(task, state, now):
    observe(task, state, now)
    return task.evaluate(state)


def reveal_all(task, state):
    score_at(task, state, 0.0)
    assert score_at(task, state, 0.25).score == 20


def test_revealed_points_are_per_identity_held_and_reset(episode):
    from unittest.mock import Mock

    task, state = episode
    state["entities"]["part2"]["rotation"] = DOWN
    state["entities"]["part3"]["rotation"] = DOWN
    assert score_at(task, state, 0.0).score == 0
    assert score_at(task, state, 0.249).score == 0
    result = score_at(task, state, 0.25)
    assert result.score == result.metrics["score_revealed"] == 10
    assert result.metrics["subtask_revealed"] is False
    assert result.metrics["score_completion_adjustment"] == 0
    assert [result.metrics[f"part{i}_revealed"] for i in range(4)] == [True, True, False, False]
    state["entities"]["part0"]["rotation"] = DOWN
    assert score_at(task, state, 0.5).score == 10
    task.reset(Mock(), None)
    assert score_at(task, state, 0.0).score == 0


def test_independent_selected_and_position_scores_withdraw_and_recover(episode):
    task, state = episode
    reveal_all(task, state)
    hundreds, tens, units = RuleInstance.solve(task.instance)
    unused = next(i for i in range(4) if i not in {k for k, _ in (hundreds, tens, units)})
    place(task, state, unused, 0)
    place(task, state, *units)
    score_at(task, state, 0.3)
    assert score_at(task, state, 0.799).score == 20
    r = score_at(task, state, 0.8)
    assert r.score == 40
    assert r.metrics["score_selected"] == 5
    assert r.metrics["score_positions"] == 15
    assert r.metrics["subtask_revealed"] is True
    assert r.metrics["subtask_selected"] is False
    assert r.metrics["subtask_positions"] is False
    assert r.metrics["subtask_success"] is False
    assert r.metrics["slot2_correct"] and not r.metrics[f"part{unused}_selected"]

    # Wrong numerical position still earns placement credit for a selected digit.
    place(task, state, hundreds[0], 1)
    score_at(task, state, 1.0)
    assert score_at(task, state, 1.5).score == 45
    state["entities"][f"part{units[0]}"]["grasped"] = True
    assert score_at(task, state, 1.6).score == 25
    state["entities"][f"part{units[0]}"]["grasped"] = False
    state["entities"][f"part{unused}"]["position"][0] += 0.4
    place(task, state, *hundreds)
    place(task, state, *tens)
    score_at(task, state, 2.0)
    final = score_at(task, state, 2.5)
    assert final.status == TaskStatus.SUCCESS and final.score == 100
    assert all(final.metrics[f"subtask_{key}"] for key in task.subtask_weights)
    assert final.metrics["score_completion_adjustment"] == 0
    assert [
        final.metrics[k]
        for k in ("score_revealed", "score_selected", "score_positions", "score_success")
    ] == [20, 15, 45, 20]


@pytest.mark.parametrize("failure", ["object_lost", "extra_tile", "missed_window"])
def test_failed_companion_tile_preserves_other_trays_on_the_same_frame(episode, failure):
    task, state = episode
    reveal_all(task, state)
    hundreds, tens, units = RuleInstance.solve(task.instance)
    place(task, state, *units)
    score_at(task, state, 0.3)
    assert score_at(task, state, 0.8).score == 40
    if failure == "object_lost":
        state["entities"][f"part{tens[0]}"]["position"][2] = 0.5
    elif failure == "extra_tile":
        place(task, state, hundreds[0], 0)
        place(task, state, tens[0], 0)
    else:
        task.config.departure_y_m = -2.0
    result = score_at(task, state, 1.0)
    assert (result.status, result.reason, result.score) == (TaskStatus.FAILURE, failure, 40)
    assert result.metrics["score_success"] == 0 and result.metrics["slot2_correct"]
    assert result.metrics["subtask_success"] is False
    assert result.metrics["score_completion_adjustment"] == 0
