"""Constructed CPU contact/pose sequences, not real robot exploit recordings."""

from math import nan

import numpy as np
import pytest

from rbench.task.shared.iron_handling import IronHandlingGuard


def state(t=0.0):
    return {
        "sim_time_s": t,
        "entities": {
            "stand": {"position": [0, 0.3, 0.8], "rotation": np.eye(3).tolist()},
            "jar": {"position": [0, 0, 0.8], "rotation": np.eye(3).tolist()},
            "lid": {"position": [0, 0, 1.04], "rotation": np.eye(3).tolist()},
            "fixture": {
                "position": [0, 0.3, 0.883],
                "rotation": np.eye(3).tolist(),
                "grasped": False,
                "grasped_source": "bilateral_contact",
                "velocity": [0, 0, 0],
                "angular_velocity": [0, 0, 0],
                "contact_force_n": {"robot_n": 0.0, "left_finger_n": 0.0, "right_finger_n": 0.0},
                "support_contact_n": {"stand": 0.9, "lid": 0.0},
                "support_contact_force_w": {"stand": [0, 0, 0.9]},
            },
        },
    }


def guard():
    return IronHandlingGuard(
        {"half_size": [0.13, 0.11, 0.0415], "support_height_m": 0.083}, gauze_dwell_s=0.3
    )


def held_contact(s, force=0.1):
    obj = s["entities"]["fixture"]
    obj.update(grasped=True, grasped_source="bilateral_contact")
    obj["contact_force_n"].update(left_finger_n=0.2, right_finger_n=0.2, robot_n=0.4)
    obj["support_contact_n"]["lid"] = force


def test_rest_dwell_boundary_and_retained_history():
    g, s = guard(), state()
    g.observe(s, lid_open=False)
    s["sim_time_s"] = 0.298
    g.observe(s, lid_open=False)
    assert not g.gauze_completed
    s["sim_time_s"] = 0.3
    g.observe(s, lid_open=False)
    assert g.gauze_completed and g.gauze_completed_at == 0.3
    s["sim_time_s"] = 0.31
    s["entities"]["fixture"]["grasped"] = True
    g.observe(s, lid_open=False)
    assert g.gauze_since is None and g.gauze_completed


@pytest.mark.parametrize(
    "change",
    [
        {"grasped": True},
        {"grasped_source": "geometry_heuristic"},
        {"contact_force_n": None},
        {"contact_force_n": {"robot_n": 0.01, "left_finger_n": 0.0, "right_finger_n": 0.0}},
        {"support_contact_n": {"stand": 0.05}},
        {"support_contact_n": {}},
        {"support_contact_force_w": {"stand": [0.9, 0, 0]}},
        {"support_contact_force_w": {}},
        {"velocity": [0.02, 0, 0]},
        {"angular_velocity": [0, 0.2, 0]},
        {"position": [0.14, 0.3, 0.883]},
        {"position": [0, 0.3, 0.82]},
        {"velocity": [nan, 0, 0]},
    ],
)
def test_touch_hold_leg_side_force_motion_or_missing_data_is_not_rest(change):
    g, s = guard(), state()
    s["entities"]["fixture"].update(change)
    g.observe(s, lid_open=False)
    s["sim_time_s"] = 0.4
    g.observe(s, lid_open=False)
    assert not g.gauze_completed and g.violation is None


def test_interrupted_rest_and_repeated_evaluate_cannot_accumulate_time():
    g, s = guard(), state()
    g.observe(s, lid_open=False)
    for _ in range(10):
        g.observe(s, lid_open=False)
    assert not g.gauze_completed
    s["sim_time_s"] = 0.2
    s["entities"]["fixture"]["grasped"] = True
    g.observe(s, lid_open=False)
    s["sim_time_s"] = 0.3
    s["entities"]["fixture"]["grasped"] = False
    g.observe(s, lid_open=False)
    s["sim_time_s"] = 0.5
    g.observe(s, lid_open=False)
    assert not g.gauze_completed
    s["sim_time_s"] = 0.6
    g.observe(s, lid_open=False)
    assert g.gauze_completed


@pytest.mark.parametrize("contact_before", [False, True])
def test_measured_held_wire_opens_lid_same_step_or_previous_step(contact_before):
    g, s = guard(), state()
    if contact_before:
        held_contact(s)
    g.observe(s, lid_open=False)
    s["sim_time_s"] = 0.002
    if not contact_before:
        held_contact(s)
    else:
        s["entities"]["fixture"]["support_contact_n"]["lid"] = 0.0
    s["entities"]["lid"]["position"][0] += 0.01
    g.observe(s, lid_open=True)
    assert g.violation["code"] == "wire_used_to_open_lid"
    s["sim_time_s"] = 0.004
    s["entities"]["lid"]["position"][0] = 0
    g.observe(s, lid_open=False)
    assert g.violation["sim_time_s"] == 0.002


@pytest.mark.parametrize(
    "case",
    [
        "no_contact",
        "no_movement",
        "not_held",
        "heuristic_grasp",
        "contact_threshold",
        "nonfinite_contact",
        "already_open",
        "common_jar_motion",
        "after_separate_open",
    ],
)
def test_do_not_label_legal_or_unproven_contact_as_wire_opening(case):
    g, s = guard(), state()
    held_contact(s)
    g.observe(s, lid_open=(case in {"already_open", "after_separate_open"}))
    s["sim_time_s"] = 0.002
    obj = s["entities"]["fixture"]
    # Eliminate the previous-step load where the case is testing missing evidence.
    if case in {
        "no_contact",
        "not_held",
        "heuristic_grasp",
        "contact_threshold",
        "nonfinite_contact",
    }:
        g = guard()
        if case == "no_contact":
            obj["support_contact_n"]["lid"] = 0.0
        if case == "not_held":
            obj["grasped"] = False
        if case == "heuristic_grasp":
            obj["grasped_source"] = "geometry_heuristic"
        if case == "contact_threshold":
            obj["support_contact_n"]["lid"] = 0.02
        if case == "nonfinite_contact":
            obj["support_contact_n"]["lid"] = nan
        g.observe(s, lid_open=False)
        s["sim_time_s"] = 0.004
    if case != "no_movement":
        s["entities"]["lid"]["position"][0] += 0.01
    if case == "common_jar_motion":
        s["entities"]["jar"]["position"][0] += 0.01
    g.observe(s, lid_open=True)
    assert g.violation is None


def test_new_guard_has_no_previous_episode_history():
    g, s = guard(), state()
    g.observe(s, lid_open=False)
    s["sim_time_s"] = 0.3
    g.observe(s, lid_open=False)
    fresh = guard()
    assert g.gauze_completed and not fresh.gauze_completed and fresh.violation is None
    with pytest.raises(ValueError, match="monotonic"):
        s["sim_time_s"] = 0
        g.observe(s, lid_open=False)


def test_slow_opening_cannot_hide_below_per_step_motion_tolerance():
    g, s = guard(), state()
    held_contact(s)
    g.observe(s, lid_open=False)
    for tick in range(1, 10):
        s["sim_time_s"] = tick * 0.002
        s["entities"]["lid"]["position"][0] += 2e-6
        g.observe(s, lid_open=True)
    assert g.violation["code"] == "wire_used_to_open_lid"


def test_wire_cannot_open_lid_by_tilting_in_place():
    g, s = guard(), state()
    held_contact(s)
    g.observe(s, lid_open=False)
    s["sim_time_s"] = 0.002
    angle = 0.04
    s["entities"]["lid"]["rotation"] = [
        [1, 0, 0],
        [0, np.cos(angle), -np.sin(angle)],
        [0, np.sin(angle), np.cos(angle)],
    ]
    g.observe(s, lid_open=True)
    assert g.violation["code"] == "wire_used_to_open_lid"


def test_separate_open_then_later_held_wire_contact_is_legal():
    g, s = guard(), state()
    g.observe(s, lid_open=False)
    s["sim_time_s"] = 0.002
    s["entities"]["lid"]["position"][0] = 0.03
    g.observe(s, lid_open=True)
    s["sim_time_s"] = 0.004
    held_contact(s)
    s["entities"]["lid"]["position"][0] = 0.04
    g.observe(s, lid_open=True)
    assert g.violation is None
