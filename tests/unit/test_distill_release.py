"""Distillation release is measured contact, not hand-frame distance.

State probes exercise the actual evaluator; process probes exercise actual
update/model/evaluate with visual emission disabled, without native physics.
"""

from copy import deepcopy

import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_distill_scoring_stress import episode, hold


@pytest.mark.parametrize("distance", [0, 0.001, 0.05, 0.099, 0.1, 1.0])
@pytest.mark.parametrize("schema", ["panda", "dexterous", "minimal_contact"])
def test_hand_distance_does_not_change_a_valid_seated_released_cap(distance, schema):
    task, state = episode(hand_kind="dexterous" if schema == "dexterous" else "panda")
    cap = state["entities"]["snuffer"]
    hand = [cap["position"][0] + distance, cap["position"][1], cap["position"][2]]
    state["robot"] = {"finger_mid_position": hand, "hand_position": hand}
    if schema == "dexterous":
        del state["robot"]["finger_mid_position"]
    elif schema == "minimal_contact":
        cap["contact_force_n"] = {"robot_n": 0}
    assert hold(task, state) == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "kind", ["no_hand_fields", "no_robot_block", "none_hand", "nan_hand", "infinite_grasp_point"]
)
def test_unused_robot_pose_fields_are_not_scoring_requirements(kind):
    task, state = episode()
    if kind == "no_robot_block":
        del state["robot"]
    elif kind == "no_hand_fields":
        state["robot"] = {}
    elif kind == "none_hand":
        state["robot"] = {"finger_mid_position": None, "hand_position": None}
    elif kind == "nan_hand":
        state["robot"] = {"finger_mid_position": [float("nan")] * 3}
    else:
        state["entities"]["snuffer"]["grasp_position"] = [float("inf")] * 3
    assert hold(task, state) == TaskStatus.SUCCESS


def test_legacy_minimum_withdrawal_setting_is_inert_for_scoring():
    task, state = episode()
    task.config.minimum_withdrawal_m = 1000.0
    state["robot"] = {}
    assert hold(task, state) == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "force,accepted", [(0, True), (0.029, True), (0.03, False), (0.031, False)]
)
def test_existing_robot_contact_threshold_remains_independent_of_hand_distance(force, accepted):
    task, state = episode()
    cap = state["entities"]["snuffer"]
    state["robot"] = {"hand_position": list(cap["position"])}
    cap["contact_force_n"] = {"robot_n": force}
    assert (hold(task, state) == TaskStatus.SUCCESS) is accepted


@pytest.mark.parametrize("bad", [None, "missing_total", float("nan"), float("inf"), -1.0])
def test_close_hand_does_not_allow_unknown_contact_to_masquerade_as_release(bad):
    task, state = episode()
    cap = state["entities"]["snuffer"]
    state["robot"] = {}
    if bad is None:
        cap["contact_force_n"] = None
    elif bad == "missing_total":
        cap["contact_force_n"] = {"left_finger_n": 0, "right_finger_n": 0}
    else:
        cap["contact_force_n"] = {"robot_n": bad}
    assert hold(task, state) == TaskStatus.RUNNING


@pytest.mark.parametrize(
    "interruption", ["support_zero", "robot_contact", "grasped", "unknown_contact"]
)
def test_contact_or_support_break_requires_a_fresh_full_dwell(interruption):
    task, state = episode()
    state["robot"] = {}
    clean = deepcopy(state["entities"]["snuffer"])
    for i in range(139):
        state["sim_time_s"] = i * 0.005
        assert task.evaluate(state).status == TaskStatus.RUNNING
    cap = state["entities"]["snuffer"]
    if interruption == "support_zero":
        cap["support_contact_n"]["lamp"] = 0
        cap["support_contact_force_w"]["lamp"] = [0, 0, 0]
    elif interruption == "robot_contact":
        cap["contact_force_n"]["robot_n"] = 0.1
    elif interruption == "grasped":
        cap["grasped"] = True
    else:
        cap["contact_force_n"] = None
    state["sim_time_s"] = 0.695
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["entities"]["snuffer"] = clean
    for i in range(140, 280):
        state["sim_time_s"] = i * 0.005
        assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 1.405
    assert task.evaluate(state).status == TaskStatus.SUCCESS


def test_current_frame_seal_break_cannot_use_near_hand_or_previous_seating_to_complete():
    task, state = episode(xy=0.00229)
    state["robot"] = {}
    cap = state["entities"]["snuffer"]
    for i in range(140):
        state["sim_time_s"] = i * 0.005
        assert task.evaluate(state).status == TaskStatus.RUNNING
    cap["position"][0] += 0.00002
    cap["velocity"][0] = 0.004
    state["sim_time_s"] = 0.7
    assert task.evaluate(state).status == TaskStatus.RUNNING
    cap["position"][0] -= 0.00002
    cap["velocity"][0] = 0
    for i in range(141, 281):
        state["sim_time_s"] = i * 0.005
        assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 1.41
    assert task.evaluate(state).status == TaskStatus.SUCCESS


def process_episode():
    task, state = episode()
    task.reset_state()
    task.model.advance(90.0, covered=False)
    task.latest = task.model.observe()
    state["robot"] = {}
    # Rendering is not an input to process or scoring.
    task.visual_commands_at_capture = lambda _state: ()
    return task, state


def test_real_process_still_requires_extinction_tail_settling_and_final_dwell():
    task, state = process_episode()
    first_actual_stopped = None
    first_success = None
    for step in range(1, 3001):
        t = 90 + step * 0.01
        state["sim_time_s"] = t
        task.update(state, 0.01)
        result = task.evaluate(state)
        obs = task.latest
        if obs["flame_on"] or not result.metrics["collection_complete"]:
            assert result.status != TaskStatus.SUCCESS
        if result.metrics["collection_candidate"] and first_actual_stopped is None:
            first_actual_stopped = t
        if result.status == TaskStatus.SUCCESS:
            first_success = t
            assert not obs["flame_on"]
            assert 1.8 <= obs["receiver_ml"] <= 2.2
            assert result.metrics["collection_complete"]
            assert result.metrics["collection_volume_span_ml"] <= 0.001
            break
    assert first_actual_stopped is not None
    assert first_success is not None
    assert first_success - first_actual_stopped >= 0.7 - 1e-9


def test_two_short_cover_intervals_do_not_replace_continuous_snuffing():
    task, state = process_episode()
    cap = state["entities"]["snuffer"]
    for step in range(1, 60):
        state["sim_time_s"] = 90 + step * 0.01
        cap["position"][0] = 0.01 if step == 30 else 0
        task.update(state, 0.01)
        assert task.latest["flame_on"]
        assert task.evaluate(state).status != TaskStatus.SUCCESS
