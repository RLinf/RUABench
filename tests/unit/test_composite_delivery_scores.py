from types import SimpleNamespace

import numpy as np
import pytest

from rbench.task.base import TaskStatus
from rbench.task.tasks.carton_ship import CartonShipTask
from rbench.task.tasks.order_carton_laptop import OrderCartonLaptopTask


def test_distractor_checked_in_carton_frame_when_order_is_correct():
    task = object.__new__(OrderCartonLaptopTask)
    task.current_order = ("cargo3", "cargo2")
    task.parts = {
        "base": SimpleNamespace(
            parameters={"interior_half_size": [0.2, 0.1, 0.15], "support_height_m": 0.01}
        )
    }
    task.clutter_centers = {"prop": np.array([0, 0, 0.03])}
    task.cargo_ready = lambda name, state: True
    task.returned = lambda name, state: True
    base = {"position": [1.0, 2.0, 0.8], "rotation": [[0, -1, 0], [1, 0, 0], [0, 0, 1]]}
    prop = {"position": [1, 2.14, 0.8], "rotation": np.eye(3)}
    state = {"entities": {"base": base, "prop": prop}}
    assert not task.packed(state)
    prop["position"] = [1.14, 2, 0.8]
    assert task.packed(state)
    prop["position"] = [1, 2, 1.2]
    assert task.packed(state)


def test_expert_waits_for_native_shipping_dwell_before_dispatching_another_push():
    task = object.__new__(OrderCartonLaptopTask)
    task.since = 7.5
    task.loaded = lambda state: True
    pending = {
        "skill": "wait",
        "condition": {
            "name": "dispatch_order_action",
            "step": {"skill": "move", "linear_axis": "x"},
        },
    }
    step = task.expert_step(pending, {})
    assert step["skill"] == "wait" and step["condition"]["elapsed_s"] > 0


def test_due_order_change_cancels_earlier_dwell_without_revealing_next_order():
    task = object.__new__(OrderCartonLaptopTask)
    task._schedule = SimpleNamespace(revision=("cargo3", "cargo0"), change_at_s=10.0)
    task._refresh_mass = lambda: None
    task.delivery_committed = False
    task.order_version = 0
    task.current_order = ("cargo3", "cargo2")
    task.since = 8.3
    task._apply_due_order(9.999)
    assert task.since == 8.3 and task.order_version == 0
    task._apply_due_order(10.0)
    assert task.since is None and task.order_version == 1
    assert task.state_fields()["current_order"] == ["cargo3", "cargo0"]


def test_near_shoulder_fold_moves_along_the_same_flap(monkeypatch):
    task = object.__new__(OrderCartonLaptopTask)
    task.config = SimpleNamespace(fold=SimpleNamespace(approach_m=0.06, surface_clearance_m=0.013))
    task.parts = {"panda": SimpleNamespace(position=(-0.56, 0.0, 0.852))}
    task._over_tray = lambda state: False
    point = [-0.352, 0.062, 1.144]
    monkeypatch.setattr(CartonShipTask, "expert_target", lambda *args: point)
    rotation = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    west = {"position": [-0.352, 0.135, 0.995]}
    state = {"entities": {"base": {"rotation": rotation}, "west": west}}
    step = {"target_id": "west"}
    shifted = task.expert_target("flap_outside", state, {}, step)
    assert 0 < shifted[0] - point[0] <= 0.055 + 1e-9
    assert shifted[1:] == point[1:]
    west["position"][0] += 0.12
    assert task.expert_target("flap_outside", state, {}, step) == point


def test_carton_partial_credit_counts_each_current_item_and_keeps_the_full_check_false():
    from rbench.task.base import TaskResult
    from scripts.reports.task_subtasks import native_score_breakdown

    task = object.__new__(OrderCartonLaptopTask)
    task.current_order = ("cargo3", "cargo2")
    task._score_metrics = {"packed_count": 1}
    subtasks = dict.fromkeys(task.subtask_weights, False)
    score, metrics = task.calculate_score(subtasks, TaskStatus.RUNNING)
    assert score == 20
    result = TaskResult(TaskStatus.RUNNING, metrics=metrics, score=score)
    assert native_score_breakdown(result, task.subtask_weights)["ordered_goods"] == {
        "score": 20,
        "weight": 40,
        "passed": False,
    }


@pytest.mark.parametrize("dx,accepted", [(0.00199, True), (0.00201, False)])
def test_tray_numeric_tolerance_is_a_distance_in_metres(dx, accepted):
    task = object.__new__(OrderCartonLaptopTask)
    task.config = SimpleNamespace(
        shipping_boundary=SimpleNamespace(
            polygon_xy_m=[[-0.16, -0.20], [0.16, -0.20], [0.16, 0.20], [-0.16, 0.20]]
        )
    )
    assert task.tray_contains_xy((0.16 + dx, 0)) is accepted


def test_fold_approach_uses_finger_contact_on_the_requested_flap(monkeypatch):
    task = object.__new__(OrderCartonLaptopTask)
    monkeypatch.setattr(CartonShipTask, "expert_condition", lambda *args: False)
    task.order_version = 0
    state = {
        "entities": {
            "east": {"contact_force_n": {"robot_n": 24.1}},
            "south": {"contact_force_n": {"left_finger_n": 14.5}},
        }
    }
    for target, expected in (("south", True), ("east", False)):
        assert (
            task.expert_condition("flap_contact_or_closed", state, {}, {"target_id": target})
            is expected
        )
    assert not task.expert_condition("flap_closed", state, {}, {"target_id": "south"})


@pytest.mark.parametrize("hand_xy,high_approach", [((0, 0), True), ((0.2, 0), False)])
def test_spray_can_approach_after_returning_cancelled_good(monkeypatch, hand_xy, high_approach):
    task = object.__new__(OrderCartonLaptopTask)
    task.order_version = 1
    task.since = None
    task.current_order = ("cargo2", "cargo3")
    task.home_positions = {"cargo0": (0, 0, 0.8)}
    monkeypatch.setattr(CartonShipTask, "expert_step", lambda self, step, state: step)
    step = {"skill": "grasp", "support_id": "table_support", "object_id": "cargo2", "settings": {}}
    state = {
        "robot": {"finger_mid_position": (*hand_xy, 1.3)},
        "entities": {"cargo2": {"rotation": np.eye(3), "grasp_position": (0.0, -0.10, 0.96)}},
    }
    settings = task.expert_step(step, state)["settings"]
    if high_approach:
        assert settings["pre_grasp_waypoints_m"] == ((0.0, -0.10, 1.20),)
        assert settings["descent_linear_axis"] == "z"
    else:
        assert settings == {}
