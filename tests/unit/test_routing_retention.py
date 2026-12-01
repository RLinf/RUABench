"""W-U12 chronological rule probes, independent from native physics rollouts.

Use real task.update button observations; poses/contact histories are scripted.
Small ballistic bounces are analytic examples, not observed Isaac episodes.
"""

from copy import deepcopy
from math import cos, sin, sqrt

import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_routing_scoring_stress import at_local, episode

DT = 0.005
START = 31.0


def actual_press_episode(*, pressed=True, start=START, yaw=0):
    task, state = episode(yaw=yaw)
    task.press_count = 0
    task.armed = [True, True]
    task._mapping = 1
    task.first_probe = None
    task.angle_target = 0
    task.last_gate = None
    state["sim_time_s"] = start
    for i in (0, 1):
        state["entities"][f"button{i}"] = dict(
            displacement_m=0,
            contact_force_n=dict(left_finger_n=0, right_finger_n=0),
        )
    if pressed:
        press_button(task, state)
    return task, state


def press_button(task, state):
    button = state["entities"]["button0"]
    button["displacement_m"] = 0.008
    button["contact_force_n"]["left_finger_n"] = 0.2
    task.update(state, DT)
    assert task.press_count == 1
    button["displacement_m"] = 0
    button["contact_force_n"]["left_finger_n"] = 0


def tick(task, state, elapsed, *, start=START):
    state["sim_time_s"] = start + elapsed
    task.update(state, DT)
    return task.evaluate(state)


def run_interval(task, state, first, last, *, start=START):
    result = None
    for index in range(round(first / DT), round(last / DT) + 1):
        result = tick(task, state, index * DT, start=start)
    return result


def support(state, value):
    ball = state["entities"]["ball"]
    ball["support_contact_n"] = {"slot0": value}
    ball["support_contact_force_w"] = {"slot0": [0, 0, value]}


@pytest.mark.parametrize("yaw", [0, 1.5707963267948966])
def test_real_button_event_and_contained_rolling_trajectory_complete(yaw):
    task, state = actual_press_episode(yaw=yaw)
    ball = state["entities"]["ball"]
    for index in range(111):
        t = index * DT
        at_local(state, (-0.04 + 0.12 * t, 0, 0.0184))
        ball["velocity"] = [0.12 * cos(yaw), 0.12 * sin(yaw), 0]
        ball["angular_velocity"] = [-0.12 / 0.014 * sin(yaw), 0.12 / 0.014 * cos(yaw), 0]
        result = tick(task, state, t)
        if t < 0.5:
            assert result.status == TaskStatus.RUNNING
    assert result.status == TaskStatus.SUCCESS


@pytest.mark.parametrize("axis,sign", [(0, -1), (0, 1), (1, -1), (1, 1)])
@pytest.mark.parametrize("overlap,accepted", [(0.0009, True), (0.0011, False)])
def test_local_receiver_inner_envelope_tolerance_is_preserved(axis, sign, overlap, accepted):
    task, state = actual_press_episode(yaw=0.63)
    offset = [0, 0, 0.0184]
    offset[axis] = sign * ([0.0737, 0.058][axis] + overlap)
    at_local(state, offset)
    result = run_interval(task, state, 0, 0.6)
    assert (result.status == TaskStatus.SUCCESS) is accepted


def test_small_ballistic_bounce_preserves_residence_but_needs_final_supported_segment():
    task, state = actual_press_episode()
    ball = state["entities"]["ball"]
    initial_vertical_speed = sqrt(2 * 9.81 * 0.002)
    for index in range(128):
        t = index * DT
        if 0.49 <= t < 0.535:
            flight = t - 0.49
            height = max(0, initial_vertical_speed * flight - 0.5 * 9.81 * flight * flight)
            at_local(state, (0, 0, 0.0184 + height))
            ball["velocity"] = [0, 0, initial_vertical_speed - 9.81 * flight]
            support(state, 0)
        else:
            at_local(state, (0, 0, 0.0184))
            ball["velocity"] = [0, 0, 0]
            support(state, 0.147)
        result = tick(task, state, t)
        if t < 0.635 - 1e-9:
            assert result.status == TaskStatus.RUNNING, (t, result)
    assert result.status == TaskStatus.SUCCESS


def test_single_missing_support_sample_does_not_erase_half_second_residence():
    task, state = actual_press_episode()
    for index in range(122):
        t = index * DT
        support(state, 0 if index == 99 else 0.147)
        result = tick(task, state, t)
        if t < 0.6 - 1e-9:
            assert result.status == TaskStatus.RUNNING
    assert result.status == TaskStatus.SUCCESS


@pytest.mark.parametrize("exit_offset", [(0.09, 0, 0.0184), (0, 0, 0.06)])
def test_confirmed_spatial_exit_restarts_residence(exit_offset):
    task, state = actual_press_episode()
    assert run_interval(task, state, 0, 0.48).status == TaskStatus.RUNNING
    at_local(state, exit_offset)
    support(state, 0)
    assert tick(task, state, 0.485).status == TaskStatus.RUNNING
    at_local(state, (0, 0, 0.0184))
    support(state, 0.147)
    assert run_interval(task, state, 0.49, 0.98).status == TaskStatus.RUNNING
    assert tick(task, state, 0.995).status == TaskStatus.SUCCESS


def test_airborne_above_bin_is_never_success_without_a_landing():
    task, state = actual_press_episode()
    at_local(state, (0, 0, 0.025))
    support(state, 0)
    assert run_interval(task, state, 0, 0.8).status == TaskStatus.RUNNING


def test_fast_pass_through_does_not_accumulate_a_capture():
    task, state = actual_press_episode()
    ball = state["entities"]["ball"]
    for index in range(101):
        t = index * DT
        at_local(state, (-0.10 + t, 0, 0.028))
        ball["velocity"] = [1, 0, 0]
        support(state, 0)
        assert tick(task, state, t).status != TaskStatus.SUCCESS


def test_button_displacement_without_actual_hand_contact_is_not_a_press():
    task, state = actual_press_episode(pressed=False)
    state["entities"]["button0"]["displacement_m"] = 0.008
    assert run_interval(task, state, 0, 0.6).status != TaskStatus.SUCCESS
    assert task.press_count == 0


def test_missing_button_history_cannot_be_replaced_by_final_ball_pose():
    task, state = actual_press_episode(pressed=False)
    assert run_interval(task, state, 0, 0.6).status != TaskStatus.SUCCESS


def test_pre_release_frames_do_not_count_toward_residence():
    task, state = actual_press_episode(start=29.0)
    assert run_interval(task, state, 0, 0.995, start=29.0).status != TaskStatus.SUCCESS
    assert run_interval(task, state, 1, 1.495, start=29.0).status == TaskStatus.RUNNING
    assert tick(task, state, 1.505, start=29.0).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("kind", ["grasped", "whole_robot", "dexterous_hand"])
def test_direct_ball_handling_history_cannot_be_erased_by_releasing_in_bin(kind):
    task, state = actual_press_episode()
    ball = state["entities"]["ball"]
    clean = deepcopy(ball)
    if kind == "grasped":
        ball["grasped"] = True
    elif kind == "whole_robot":
        ball["contact_force_n"]["robot_n"] = 0.3
    else:
        ball["contact_force_n"] = dict(robot_n=0.3, hand_max_n=0.3, by_link_n={"thumb": 0.3})
    # Production update runs every physics step; evaluate may be less frequent.
    state["sim_time_s"] = START - DT
    task.update(state, DT)
    state["entities"]["ball"] = clean
    assert run_interval(task, state, 0, 0.8).status != TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "bad", [None, float("nan"), float("inf"), -1.0, "missing_total", "missing_grasp"]
)
def test_unknown_contact_is_not_permanent_illegal_manipulation_evidence(bad):
    task, state = actual_press_episode()
    ball = state["entities"]["ball"]
    clean = deepcopy(ball)
    if bad is None:
        ball["contact_force_n"] = None
    elif bad == "missing_total":
        del ball["contact_force_n"]["robot_n"]
    elif bad == "missing_grasp":
        del ball["grasped"]
    else:
        ball["contact_force_n"]["robot_n"] = bad
    assert tick(task, state, 0).status == TaskStatus.RUNNING
    state["entities"]["ball"] = clean
    assert run_interval(task, state, 0.005, 0.6).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("field", ["position", "velocity"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_horizontal_measurement_cannot_pass_after_speed_gate_removal(field, value):
    task, state = actual_press_episode()
    ball = state["entities"]["ball"]
    clean = deepcopy(ball)
    ball[field][0] = value
    assert tick(task, state, 0).status == TaskStatus.RUNNING
    state["entities"]["ball"] = clean
    assert run_interval(task, state, 0.005, 0.6).status == TaskStatus.SUCCESS


def test_residence_starts_at_actual_landing_not_earlier_airborne_hover():
    task, state = actual_press_episode()
    at_local(state, (0, 0, 0.025))
    support(state, 0)
    assert run_interval(task, state, 0, 0.6).status == TaskStatus.RUNNING
    at_local(state, (0, 0, 0.0184))
    support(state, 0.147)
    assert run_interval(task, state, 0.605, 1.1).status == TaskStatus.RUNNING
    assert tick(task, state, 1.11).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("bottom_offset,accepted", [(0.0029, True), (0.0031, False)])
def test_final_low_placement_has_separate_three_mm_gate(bottom_offset, accepted):
    task, state = actual_press_episode()
    at_local(state, (0, 0, 0.0184 + bottom_offset))
    result = run_interval(task, state, 0, 0.6)
    assert (result.status == TaskStatus.SUCCESS) is accepted


@pytest.mark.parametrize("kind", ["missing_support", "nonfinite_support", "missing_robot"])
def test_unknown_measurement_resets_residence_instead_of_counting_unobserved_time(kind):
    task, state = actual_press_episode()
    assert run_interval(task, state, 0, 0.48).status == TaskStatus.RUNNING
    clean = deepcopy(state["entities"]["ball"])
    ball = state["entities"]["ball"]
    if kind == "missing_support":
        ball["support_contact_n"] = {}
        ball["support_contact_force_w"] = {}
    elif kind == "nonfinite_support":
        ball["support_contact_n"]["slot0"] = float("nan")
    else:
        ball["contact_force_n"] = None
    assert tick(task, state, 0.485).status == TaskStatus.RUNNING
    state["entities"]["ball"] = clean
    assert run_interval(task, state, 0.49, 0.98).status == TaskStatus.RUNNING
    assert tick(task, state, 0.995).status == TaskStatus.SUCCESS


def declared_contact_entities(ball_root=None, robot_root=None):
    result = [
        dict(
            entity_id="ball",
            role="movable",
            asset_id="template/compound",
            position=[0, 0, 0],
            parameters={},
        ),
        dict(
            entity_id="panda",
            role="robot",
            asset_id="robot/panda",
            position=[0, 0, 0],
            parameters={},
        ),
    ]
    for entity, root in zip(result, (ball_root, robot_root), strict=True):
        if root is not None:
            entity["prim_path"] = root
    return result


@pytest.mark.parametrize("custom_paths", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_physical_ball_robot_contact_pair_is_latched_without_current_force(custom_paths, reverse):
    task, state = actual_press_episode(pressed=False)
    ball_root = "/World/Task_custom_ball" if custom_paths else "/World/Objects/ball"
    robot_root = "/World/CellArm" if custom_paths else "/World/Robot"
    task.config.entities = declared_contact_entities(ball_root, robot_root)
    press_button(task, state)
    # These are post-localization scene roots and the authored ball collider.
    pair = [ball_root + "/ContactSphere", robot_root + "/panda_leftfinger"]
    state["contact_pairs"] = [list(reversed(pair)) if reverse else pair]
    task.update(state, DT)
    state["contact_pairs"] = []
    assert run_interval(task, state, 0, 0.7).status == TaskStatus.FAILURE
    assert task.terminal.reason == "ball_manipulated"


@pytest.mark.parametrize(
    "pair",
    [
        ["/World/Objects/ball_other/ContactSphere", "/World/Robot/panda_leftfinger"],
        ["/World/Objects/ball/ContactSphere", "/World/RobotDecoration/collider"],
        ["/World/Objects/ball/ContactSphere", "/World/Objects/slot0/GeneratedBin"],
        ["/World/Objects/button0/moving/Source", "/World/Robot/panda_leftfinger"],
    ],
)
def test_contact_matching_does_not_confuse_neighbor_names_or_non_ball_objects(pair):
    task, state = actual_press_episode()
    state["contact_pairs"] = [pair]
    assert run_interval(task, state, 0, 0.6).status == TaskStatus.SUCCESS


def test_accumulated_robot_contact_history_cannot_be_erased_by_current_zero_force():
    task, state = actual_press_episode()
    state["robot_contact_history"] = {
        "ball": dict(
            first_time_s=30.8,
            last_time_s=30.8,
            physics_steps=1,
            last_pair=["/World/Objects/ball/ContactSphere", "/World/Robot/panda_leftfinger"],
        )
    }
    task.update(state, DT)
    del state["robot_contact_history"]
    assert run_interval(task, state, 0, 0.7).status == TaskStatus.FAILURE
    assert task.terminal.reason == "ball_manipulated"


@pytest.mark.parametrize("steps", [float("nan"), float("inf")])
def test_nonfinite_accumulated_contact_count_is_not_proof_of_manipulation(steps):
    task, state = actual_press_episode()
    state["robot_contact_history"] = {"ball": dict(physics_steps=steps)}
    task.update(state, DT)
    del state["robot_contact_history"]
    assert run_interval(task, state, 0, 0.6).status == TaskStatus.SUCCESS


def test_build_scene_enables_ball_collider_reports_even_when_override_disables_them():
    from rbench.env.scene.scene_types import SceneBuilder, configured_entities

    task, _ = actual_press_episode()
    definitions = declared_contact_entities()
    definitions[0]["parameters"] = dict(robot_contact=False, collider_contacts=False)
    task.config.entities = definitions
    task._clutter_entities = configured_entities(task.task_id, task.config.entities)
    task.track_index = None
    builder = SceneBuilder()
    task.build_scene(builder)
    ball = next(e for e in builder.entities if e.entity_id == "ball")
    assert ball.parameters["robot_contact"] is True
    assert ball.parameters["collider_contacts"] is True


@pytest.mark.parametrize("previous", ["success", "manipulated"])
def test_episode_sampling_resets_success_retention_handling_and_button_history(
    previous, monkeypatch
):
    from rbench.task.shared import clutter

    task, state = actual_press_episode()
    if previous == "manipulated":
        state["entities"]["ball"]["grasped"] = True
    assert run_interval(task, state, 0, 0.6).status == (
        TaskStatus.SUCCESS if previous == "success" else TaskStatus.FAILURE
    )
    state["entities"]["ball"]["grasped"] = False
    task.config.probe_mapping = True
    task.config.button_colors = [[1, 0, 0], [0, 0, 1]]
    task.config.entities = declared_contact_entities() + [
        dict(
            entity_id="track",
            role="static",
            asset_id="template/compound",
            position=[0, 0, 0],
            parameters={"usd_path": "unused-reset-fixture.usd"},
        )
    ]
    monkeypatch.setattr(
        clutter, "sample_clutter", lambda entities, *_args, **_kwargs: (entities, {})
    )
    task.sample_episode(7)
    assert task.terminal is None
    assert task.since is None
    assert task._support_since is None
    assert not task._ball_manipulated
    assert task.press_count == 0
    task.target_branch = -1
    assert tick(task, state, 0).status == TaskStatus.RUNNING
    press_button(task, state)
    assert run_interval(task, state, 0.005, 0.5).status == TaskStatus.RUNNING
    assert tick(task, state, 0.51).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("displacement", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_button_displacement_cannot_create_a_physical_press(displacement):
    task, state = actual_press_episode(pressed=False)
    button = state["entities"]["button0"]
    button["displacement_m"] = displacement
    button["contact_force_n"]["left_finger_n"] = 0.2
    assert run_interval(task, state, 0, 0.6).status == TaskStatus.RUNNING
    assert task.press_count == 0


@pytest.mark.parametrize("displacement", [float("nan"), float("inf"), -float("inf")])
def test_unknown_button_displacement_does_not_rearm_a_previously_pressed_button(displacement):
    task, state = actual_press_episode()
    assert not task.armed[0]
    button = state["entities"]["button0"]
    button["displacement_m"] = displacement
    button["contact_force_n"]["left_finger_n"] = 0.2
    task.update(state, DT)
    assert not task.armed[0]
    button["displacement_m"] = 0.008
    task.update(state, DT)
    assert task.press_count == 1
    # A later real release can rearm it normally; the unknown frame is not fatal.
    button["displacement_m"] = 0.0
    button["contact_force_n"]["left_finger_n"] = 0
    task.update(state, DT)
    assert task.armed[0]
    button["displacement_m"] = 0.008
    button["contact_force_n"]["left_finger_n"] = 0.2
    task.update(state, DT)
    assert task.press_count == 2
