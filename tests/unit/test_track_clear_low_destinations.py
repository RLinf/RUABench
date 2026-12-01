"""Observed-state regressions for the two allowed low-obstacle destinations."""

from copy import deepcopy
from itertools import product
from math import cos, pi, sin

import numpy as np
import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_track_clear_scoring import make_episode, recover


def ready_episode():
    task, state = make_episode(3)
    for name in task.remove_ids:
        recover(state, name)
    task.travel = task._supported_travel = 2 * pi
    return task, state


def boxed_episode():
    task, state = ready_episode()
    low = state["entities"]["low"]
    task.recovery_vertices = {
        n: np.array(
            list(
                product(
                    *[
                        (-h, h)
                        for h in ((0.012, 0.008, 0.004) if n == "low" else (0.01, 0.01, 0.02))
                    ]
                )
            )
        )
        for n in task.obstacle_ids
    }
    for n in task.obstacle_ids:
        state["entities"][n].update(
            grasped=False, contact_force_n={"robot_n": 0}, rotation=np.eye(3)
        )
    low.update(
        position=[0.4, 0.2, 0.804],
        half_size=[0.012, 0.008, 0.004],
        rotation=np.eye(3),
        support_contact_n={"recovery": 0.1},
        support_contact_force_w={"recovery": [0, 0, 0.1]},
    )
    return task, state


@pytest.mark.parametrize("yaw", [0, pi / 4, pi / 2])
def test_low_in_rotated_bin_scores_and_completes_without_joining_high_cargo(yaw):
    task, state = boxed_episode()
    low, box = state["entities"]["low"], state["entities"]["recovery"]
    c, s = cos(yaw), sin(yaw)
    box["rotation"] = low["rotation"] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    low["position"] = np.asarray(box["position"]) + box["rotation"] @ [0.14, 0.09, 0.004]
    # Keep the tall objects within the rotated box as well.
    for name in task.remove_ids:
        state["entities"][name]["position"] = [0.4, 0.2, 0.82]
    assert task.low_obstacles_in_place(state) and task.placement_intact(state)
    assert "low" not in task.remove_ids and len(task.remove_ids) == 3
    assert task.evaluate(state).metrics["score_low_in_place"] == 10
    state["sim_time_s"] = 0.5
    result = task.evaluate(state)
    assert result.status == TaskStatus.SUCCESS and result.score == 100


@pytest.mark.parametrize(
    "change",
    [
        {"position": [0.565, 0.2, 0.804]},  # Center inside; full footprint protrudes.
        {"position": [0.4, 0.2, 0.79]},
        {"position": [0.4, 0.2, 0.95]},
        {"position": [float("nan"), 0.2, 0.804]},
        {"rotation": [[float("nan"), 0, 0], [0, 1, 0], [0, 0, 1]]},
        {"grasped": True},
        {"contact_force_n": {"left_finger_n": 0.08}},
        {"contact_force_n": {"robot_n": 0.05}},
        {"contact_force_n": {"robot_n": float("nan")}},
        {"velocity": [0.025, 0, 0]},
        {"velocity": [float("nan"), 0, 0]},
        {"support_contact_n": {"table": 0.1}, "support_contact_force_w": {"table": [0, 0, 0.1]}},
        {"support_contact_n": {}},
        {"support_contact_n": {"recovery": float("inf")}},
        {"support_contact_force_w": {}},
        {"support_contact_force_w": {"recovery": [0.1, 0, 0]}},
        {"support_contact_force_w": {"recovery": [0, 0, -0.1]}},
        {"support_contact_force_w": {"recovery": [float("nan"), 0, 0.1]}},
        {"support_contact_force_w": {"recovery": [0, 0, float("inf")]}},
    ],
)
def test_box_destination_rejects_invalid_containment_release_and_support(change):
    task, state = boxed_episode()
    state["entities"]["low"].update(change)
    assert not task.low_obstacles_in_place(state)
    for now in [0, 0.5, 1]:
        state["sim_time_s"] = now
        result = task.evaluate(state)
        assert result.status != TaskStatus.SUCCESS
        assert result.metrics["score_low_in_place"] == 0


def stacked_episode():
    task, state = boxed_episode()
    entities = state["entities"]
    entities["low"].update(
        position=[0.4, 0.2, 0.844],
        support_contact_n={"high0": 0.1},
        support_contact_force_w={"high0": [0, 0, 0.1]},
    )
    entities["high0"]["support_contact_force_w"] = {"recovery": [0, 0, 1]}
    return task, state


def test_low_can_be_supported_by_a_recovered_high_part():
    task, state = stacked_episode()
    assert task.low_obstacles_in_place(state)
    assert task.evaluate(state).metrics["score_low_in_place"] == 10
    state["sim_time_s"] = 0.5
    assert task.evaluate(state).status == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "change",
    [
        {"support_contact_force_w": {}},
        {"support_contact_force_w": {"recovery": [1, 0, 0]}},
        {"support_contact_n": {"table": 1}},
        {"position": [0.8, 0.2, 0.82]},
        {"grasped": True},
        {"velocity": [0.025, 0, 0]},
        {"contact_force_n": {"robot_n": 0.1}},
    ],
)
def test_invalid_supporting_object_cannot_validate_low(change):
    task, state = stacked_episode()
    state["entities"]["high0"].update(change)
    assert not task.low_obstacles_in_place(state)


def test_low_on_low_requires_a_real_root_and_all_lows_remain_safe():
    task, state = boxed_episode()
    entities = state["entities"]
    entities["low2"] = deepcopy(entities["low"])
    entities["low2"].update(
        position=[0.4, 0.2, 0.812],
        support_contact_n={"low": 0.1},
        support_contact_force_w={"low": [0, 0, 0.1]},
    )
    task.recovery_vertices["low2"] = task.recovery_vertices["low"]
    task.low_ids += ("low2",)
    task.obstacle_ids += ("low2",)
    assert task.low_obstacles_in_place(state)
    entities["low"].update(
        support_contact_n={"low2": 0.1},
        support_contact_force_w={"low2": [0, 0, 0.1]},
    )
    assert not task.low_obstacles_in_place(state)  # Cyclic reports have no bin root.


def test_loss_of_box_support_revokes_low_credit_and_restarts_final_dwell():
    task, state = boxed_episode()
    low = state["entities"]["low"]
    assert task.evaluate(state).score == 90
    low["support_contact_n"] = {}
    state["sim_time_s"] = 0.4
    assert task.evaluate(state).score == 80
    low["support_contact_n"] = {"recovery": 0.1}
    for now, status in [
        (0.5, TaskStatus.RUNNING),
        (0.99, TaskStatus.RUNNING),
        (1.0, TaskStatus.SUCCESS),
    ]:
        state["sim_time_s"] = now
        assert task.evaluate(state).status == status


def test_contact_grace_cannot_accept_low_relocated_to_loose_table_space():
    task, state = boxed_episode()
    state["entities"]["low"].update(position=[0.8, 0.2, 0.804], support_contact_n={})
    assert not task.placement_intact(state)
    assert not task.low_obstacles_in_place(state)


def test_exact_hull_accepts_rotated_low_without_invented_box_corners():
    task, state = boxed_episode()
    vertices = [
        (x, y, z)
        for x, y in [(0.02, 0), (0, 0.02), (-0.02, 0), (0, -0.02)]
        for z in (-0.004, 0.004)
    ]
    task.recovery_vertices["low"] = np.asarray(vertices)
    c, s = cos(pi / 4), sin(pi / 4)
    state["entities"]["low"].update(
        position=[0.555, 0.2, 0.804],
        half_size=[0.02, 0.02, 0.004],
        rotation=np.asarray([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    )
    assert task.low_obstacles_in_place(state)


@pytest.mark.parametrize("field", ["grasped", "contact_force_n"])
def test_new_bin_destination_requires_observed_release_evidence(field):
    task, state = boxed_episode()
    state["entities"]["low"].pop(field)
    assert not task.low_obstacles_in_place(state)


@pytest.mark.parametrize(
    "change",
    [
        {"contact_force_n": {"robot_n": -1}},
        {"contact_force_n": {"robot_n": 0, "right_finger_n": float("nan")}},
        {"contact_force_n": {"robot_n": 0, "hand_max_n": -1}},
        {"support_contact_n": {"recovery": -1}},
    ],
)
def test_new_bin_destination_rejects_negative_or_hidden_invalid_contacts(change):
    task, state = boxed_episode()
    state["entities"]["low"].update(change)
    assert not task.low_obstacles_in_place(state)


@pytest.mark.parametrize(
    "force,accepted", [(0, False), (0.001, False), (0.0011, True), (0.00537, True)]
)
def test_lightweight_low_needs_real_support_without_the_legacy_five_millinewton_cutoff(
    force, accepted
):
    task, state = boxed_episode()
    state["entities"]["low"].update(
        support_contact_n={"recovery": force},
        support_contact_force_w={"recovery": [0, 0, force]},
    )
    assert task.low_obstacles_in_place(state) == accepted


def test_real_stack_is_not_rejected_by_an_arbitrary_ten_cm_center_limit():
    task, state = stacked_episode()
    task.recovery_vertices["high0"] = np.array(
        list(product(*[(-h, h) for h in (0.01, 0.01, 0.06)]))
    )
    state["entities"]["high0"]["position"] = [0.4, 0.2, 0.86]
    state["entities"]["low"]["position"] = [0.4, 0.2, 0.924]
    assert task.low_obstacles_in_place(state)


def test_unrooted_fake_force_cannot_jump_an_air_gap():
    task, state = stacked_episode()
    state["entities"]["low"]["position"] = [0.4, 0.2, 0.86]
    assert not task.low_obstacles_in_place(state)
