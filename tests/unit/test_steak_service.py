from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from omegaconf import OmegaConf

from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment
from rbench.task.base import TaskStatus
from rbench.task.registry import tasks
from rbench.task.tasks.steak_service import SteakServiceTask
from scripts.reports.task_subtasks import assess, native_score_breakdown

UPRIGHT = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
TILTED = ((1, 0, 0), (0, 0.707, -0.707), (0, 0.707, 0.707))
INVERTED = ((1, 0, 0), (0, -1, 0), (0, 0, -1))


def body(position, support=None, *, grasped=False, rotation=UPRIGHT, extents=(0.034, 0.027, 0.004)):
    return {
        "position": position,
        "rotation": rotation,
        "extents": extents,
        "velocity": (0, 0, 0),
        "grasped": grasped,
        "support_contact_n": {support: 0.21} if support else {},
        "support_contact_force_w": {support: (0, 0, 0.21)} if support else {},
    }


@pytest.fixture
def episode():
    task = object.__new__(SteakServiceTask)
    task.config = SimpleNamespace(
        target_id="steak",
        retained_ids=("food1", "food2", "food3"),
        initial_temperature_c=4,
        ambient_temperature_c=22,
        temperature_limit_c=10,
        warming_time_constant_s=240,
        cooling_time_constant_s=180,
        door_ids=("cold_door",),
        door_open_angle_rad=0.14,
        door_closed_angle_rad=0.05,
        hotplate_temperature_c=175,
        heating_time_constant_s=6,
        cooking_scale=3800,
        cooked_range=(0.55, 1.25),
        table_contact_dwell_s=0.1,
        required_dwell_s=0.5,
        timeout_s=120,
        tabletop=SimpleNamespace(
            footprints_xy_m=SimpleNamespace(cabinet=[((-0.212, -0.156), (0.210, 0.150))])
        ),
        upper_shelf=SimpleNamespace(ceiling_m=0.385),
    )
    task.config.get = vars(task.config).get
    task.definitions = ()
    task.shelf_bounds = (
        ((-0.18, -0.149), (0.18, 0.10), 0.014, 0.283),
        ((-0.189, -0.116), (0.189, 0.106), 0.287, 0.385),
    )
    task.pan_geometry = ((0, 0), 0.1235**2, 0.061, 0.00344)
    task.steak_weight_n = 0.022 * 9.81
    task.tray_radius_m = 0.10
    task.serving_outlines = (
        ((-0.034, -0.027), (0.034, -0.027), (0.034, 0.027), (-0.034, 0.027)),
        ((-0.093, -0.094), (0.093, -0.094), (0.093, 0.094), (-0.093, 0.094)),
    )
    task.reset_state()
    state = {
        "sim_time_s": 0.0,
        "contact_pairs": [],
        "entities": {
            "cabinet": body((-0.10, 0.41, 0.855)),
            "cold_door": {**body((-0.304, 0.251, 1.055)), "angle_rad": 0.0},
            "food1": body((-0.2, 0.42, 0.9), "cabinet"),
            "food2": body((-0.1, 0.41, 1.17), "cabinet"),
            "food3": body((0.01, 0.39, 1.17), "cabinet"),
            "steak": body((-0.17, 0.37, 0.875), "prep_tray"),
            "prep_tray": body((-0.17, 0.37, 0.87), "cabinet"),
            "spatula": body((0.1, -0.4, 0.84)),
            "hotplate": body((0.12, -0.24, 0.80)),
            "plate": body((0.20, 0.02, 0.80)),
        },
    }
    return task, state


def take_out(task, state, angle=1.85):
    state["entities"]["cold_door"]["angle_rad"] = angle
    task.update(state, 0.005)
    state["entities"]["prep_tray"] = body((-0.16, 0.10, 0.87), extents=(0.063, 0.079, 0.014))
    state["entities"]["steak"] = body((-0.16, 0.10, 0.873), "prep_tray")
    task.update(state, 0.005)


def place_in_pan(state):
    state["entities"]["steak"] = body((0.12, -0.24, 0.86444), "hotplate")


def close_cabinet(task, state):
    state["entities"]["cold_door"]["angle_rad"] = 0.0
    task.update(state, 0.005)


def tilt_tray(task, state, rotation=TILTED):
    state["entities"]["prep_tray"] = body((0.12, -0.15, 0.91), rotation=rotation)
    state["entities"]["steak"] = body((0.12, -0.18, 0.90), "prep_tray")
    task.update(state, 0.005)


def cook(task, state):
    take_out(task, state)
    assert task.evaluate(state).score == 15
    close_cabinet(task, state)
    assert task.evaluate(state).score == 25
    tilt_tray(task, state)
    place_in_pan(state)
    task.update(state, 0.005)
    assert task.evaluate(state).score == 45
    while task.doneness < 0.55:
        task.update(state, 0.05)
        state["sim_time_s"] += 0.05
    assert task.cooked
    assert task.evaluate(state).score == 65


def lift(task, state, position=(0.12, -0.24, 0.91), *, grasped=True):
    state["entities"]["spatula"]["grasped"] = grasped
    state["entities"]["steak"] = body(position, "spatula")
    task.update(state, 0.005)


def serve(task, state, *, delivery_at=None):
    cook(task, state)
    if delivery_at is not None:
        state["sim_time_s"] = delivery_at
        task.update(state, 0.0)
    lift(task, state)
    state["entities"]["steak"] = body((0.20, 0.02, 0.81), "plate")


@pytest.mark.parametrize(
    ("start", "expected", "score"),
    [
        (119.51, TaskStatus.FAILURE, 0.90),
        (119.50, TaskStatus.SUCCESS, 1.0),
    ],
)
def test_full_progress_and_deadline(episode, start, expected, score):
    task, state = episode
    serve(task, state, delivery_at=start)
    assert task.evaluate(state).score == 90
    state["sim_time_s"] = 120
    result = task.evaluate(state)
    assert result.status == expected
    assert result.score == round(score * 100)
    assert result.metrics["score"] == score


def test_closing_door_cannot_credit_steak_already_poured(episode):
    task, state = episode
    take_out(task, state)
    place_in_pan(state)
    task.update(state, 0.005)
    state["entities"]["cold_door"]["angle_rad"] = 0.0
    task.update(state, 0.005)
    assert task.evaluate(state).score == 15
    assert not task.retrieved_and_closed
    assert not task.poured


def test_pan_rim_contact_does_not_cook_steak(episode):
    task, state = episode
    take_out(task, state)
    state["entities"]["cold_door"]["angle_rad"] = 0.0
    task.update(state, 0.005)
    state["entities"]["steak"] = body((0.12, -0.24, 0.91), "hotplate")
    task.update(state, 30)
    assert task.doneness == 0
    assert task.evaluate(state).metrics["score"] == 0.25


def test_upper_shelf_warms_and_peak_persists_after_closing(episode):
    task, state = episode
    assert task.in_cabinet(state, "food2")
    task.update(state, 120)
    assert task.temperatures["food2"] == 4
    state["entities"]["cold_door"]["angle_rad"] = 1.85
    task.update(state, 97)
    assert task.peak_temperatures["food2"] < 10
    task.update(state, 1)
    assert task.peak_temperatures["food2"] > 10
    state["entities"]["cold_door"]["angle_rad"] = 0
    task.update(state, 180)
    assert task.temperatures["food2"] < 10
    assert task.evaluate(state).reason == "remaining_food_overheated"


def test_plate_overlap_and_release_revoke_delivery(episode):
    task, state = episode
    serve(task, state)
    state["entities"]["steak"]["position"] = (0.285, 0.02, 0.81)
    assert task.evaluate(state).metrics["score"] == 0.90
    state["entities"]["steak"]["position"] = (0.30, 0.02, 0.81)
    state["sim_time_s"] += 0.49
    assert task.evaluate(state).score == 65
    state["entities"]["steak"]["position"] = (0.20, 0.02, 0.81)
    state["sim_time_s"] += 0.05
    assert task.evaluate(state).status == TaskStatus.RUNNING


def test_reset_clears_finished_progress_and_temperature(episode):
    task, state = episode
    initial = deepcopy(state)
    serve(task, state)
    task.evaluate(state)
    task.peak_temperatures["food2"] = 11
    assert task.evaluate(state).status == TaskStatus.FAILURE
    task.reset_state()
    assert not task.source_accessible
    assert task.cabinet_ready(initial)
    assert task.evaluate(initial).metrics["score"] == 0
    assert task.peak_temperatures["food2"] == 4


def test_airborne_flip_has_no_seared_face(episode):
    task, state = episode
    take_out(task, state)
    state["entities"]["cold_door"]["angle_rad"] = 0.0
    task.update(state, 0.005)
    state["entities"]["steak"] = body((0.12, -0.24, 0.95), rotation=INVERTED)
    task.update(state, 0.005)
    assert not task.seared_faces
    tilt_tray(task, state)
    place_in_pan(state)
    task.update(state, 0.005)
    assert task.poured
    assert task.seared_faces == {0}
    state["entities"]["steak"]["rotation"] = INVERTED
    task.update(state, 0.005)
    assert task.evaluate(state).reason == "steak_seared_both_sides"


@pytest.mark.parametrize("angle", [0, 0.05, 0.10, 0.14])
def test_loaded_tray_extraction_needs_a_physically_open_door(episode, angle):
    task, state = episode
    take_out(task, state, angle=angle)
    close_cabinet(task, state)
    assert task.evaluate(state).score == 0


def test_loaded_tray_must_clear_the_front_with_its_full_extent(episode):
    task, state = episode
    state["entities"]["cold_door"]["angle_rad"] = 1.85
    task.update(state, 0.005)
    assert task.source_accessible
    state["entities"]["prep_tray"] = body((-0.16, 0.20, 0.87), extents=(0.063, 0.079, 0.014))
    state["entities"]["steak"] = body((-0.16, 0.20, 0.875), "prep_tray")
    task.update(state, 0.005)
    assert task.evaluate(state).score == 0


def test_ajar_door_warms_retained_food(episode):
    task, state = episode
    state["entities"]["cold_door"]["angle_rad"] = 0.10
    task.update(state, 98)
    assert task.open_time_s == 98
    assert task.evaluate(state).reason == "remaining_food_overheated"


def test_center_inside_is_insufficient_for_food_overhanging_shelf(episode):
    task, state = episode
    food = state["entities"]["food1"]
    food["position"] = (-0.10, 0.27, 0.9)
    assert not task.in_cabinet(state, "food1")
    assert not task.cabinet_ready(state)


@pytest.mark.parametrize(
    "interruption", ["flat_tray", "late_landing", "reopened", "spatula", "far_tray", "table"]
)
def test_pan_contact_without_a_current_tray_pour_cannot_earn_points(episode, interruption):
    task, state = episode
    take_out(task, state)
    close_cabinet(task, state)
    tilt_tray(task, state, UPRIGHT if interruption == "flat_tray" else TILTED)
    if interruption == "late_landing":
        state["sim_time_s"] += 1.01
    if interruption == "reopened":
        state["entities"]["cold_door"]["angle_rad"] = 0.10
    if interruption == "far_tray":
        state["entities"]["prep_tray"]["position"] = (-0.32, -0.50, 0.91)
        task.update(state, 0.005)
    if interruption == "spatula":
        state["entities"]["steak"] = body((0.12, -0.24, 0.91), "spatula")
        task.update(state, 0.005)
    if interruption == "table":
        state["contact_pairs"] = [("/World/Objects/steak/Collider", "/World/Workcell/table_slab")]
        task.update(state, 0.005)
        state["contact_pairs"] = []
    place_in_pan(state)
    task.update(state, 0.10)
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "steak_panned_before_tray_transfer"
    assert result.score == 25


@pytest.mark.parametrize(
    "case", ["distant", "ungrasped", "stale", "tray_between", "side_contact", "unknown_contact"]
)
def test_plate_credit_requires_current_spatula_transport_and_real_support(episode, case):
    task, state = episode
    cook(task, state)
    lift(
        task,
        state,
        position=(0.20, 0.02, 0.91) if case == "distant" else (0.12, -0.24, 0.91),
        grasped=case != "ungrasped",
    )
    if case == "stale":
        state["sim_time_s"] += 1.01
    if case == "tray_between":
        state["entities"]["steak"] = body((0.20, 0.02, 0.87), "prep_tray")
        task.update(state, 0.005)
    state["entities"]["steak"] = body((0.20, 0.02, 0.81), "plate")
    if case == "side_contact":
        state["entities"]["steak"]["support_contact_force_w"]["plate"] = (0.21, 0, 0)
    if case == "unknown_contact":
        del state["contact_pairs"]
    assert task.evaluate(state).score == 65


def test_continuous_spatula_support_allows_slow_transport_and_release(episode):
    task, state = episode
    cook(task, state)
    lift(task, state)
    for position in [(0.13, -0.16, 0.91), (0.18, -0.08, 0.91), (0.20, 0.02, 0.91)]:
        state["sim_time_s"] += 0.8
        lift(task, state, position)
    steak = body((0.20, 0.02, 0.81), "plate")
    steak["support_contact_n"]["spatula"] = 0.08
    state["entities"]["steak"] = steak
    assert task.evaluate(state).score == 65
    state["sim_time_s"] += 0.02
    del steak["support_contact_n"]["spatula"]
    assert task.evaluate(state).score == 90
    state["sim_time_s"] += 0.51
    assert task.evaluate(state).score == 100


def test_terminal_snapshot_and_temperature_stay_frozen(episode):
    task, state = episode
    state["entities"]["steak"]["grasped"] = True
    terminal = task.evaluate(state)
    assert terminal.reason == "direct_steak_grasp"
    state["entities"]["cold_door"]["angle_rad"] = 1.85
    assert task.update(state, 120) == ()
    assert task.open_time_s == 0
    assert task.evaluate(state) is terminal


def test_removing_retained_food_fails_even_below_temperature_limit(episode):
    task, state = episode
    take_out(task, state)
    state["entities"]["food1"] = body((0.16, 0.10, 0.87))
    task.update(state, 0.005)
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "remaining_food_removed"
    assert result.metrics["remaining_peak_c"] < 10
    assert result.score == 15


def test_cabinet_must_stay_closed_through_stability_window(episode):
    task, state = episode
    serve(task, state)
    assert task.evaluate(state).score == 90
    state["sim_time_s"] += 0.49
    state["entities"]["cold_door"]["angle_rad"] = 0.10
    assert task.evaluate(state).metrics["stable_s"] == 0
    state["sim_time_s"] += 0.02
    state["entities"]["cold_door"]["angle_rad"] = 0.0
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] += 0.50
    assert task.evaluate(state).status == TaskStatus.SUCCESS


def test_table_contact_dwell_is_continuous(episode):
    task, state = episode
    contact = [("/World/Objects/steak/collision", "/World/Workcell/TableSupport")]
    for time, pairs in [(1, contact), (1.09, contact), (1.095, []), (1.10, contact)]:
        state.update(sim_time_s=time, contact_pairs=pairs)
        task.update(state, 0.005)
        assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 1.20
    task.update(state, 0.005)
    assert task.evaluate(state).reason == "steak_touched_table"


def test_overcooking_terminates_with_earned_process_points(episode):
    task, state = episode
    cook(task, state)
    task.update(state, 40)
    result = task.evaluate(state)
    assert result.reason == "steak_overcooked"
    assert result.score == 65


@pytest.mark.parametrize("support", [None, "cabinet"])
def test_extraction_requires_open_cabinet_with_loaded_tray_supported_inside(episode, support):
    task, state = episode
    state["entities"]["prep_tray"] = body((-0.17, 0.37, 0.87), support)
    if support is None:
        state["entities"]["cold_door"]["angle_rad"] = 1.85
    task.update(state, 0.005)
    state["entities"]["prep_tray"] = body((-0.16, 0.10, 0.87))
    state["entities"]["steak"] = body((-0.16, 0.10, 0.873), "prep_tray")
    state["entities"]["cold_door"]["angle_rad"] = 1.85
    task.update(state, 0.005)
    close_cabinet(task, state)
    assert not task.source_accessible
    assert task.evaluate(state).score == 0


def test_unloading_before_extraction_clears_source_history(episode):
    task, state = episode
    state["entities"]["cold_door"]["angle_rad"] = 1.85
    task.update(state, 0.005)
    assert task.source_accessible
    state["entities"]["steak"] = body((-0.17, 0.37, 0.90))
    task.update(state, 0.005)
    state["entities"]["prep_tray"] = body((-0.16, 0.10, 0.87))
    state["entities"]["steak"] = body((-0.16, 0.10, 0.873), "prep_tray")
    task.update(state, 0.005)
    assert not task.source_accessible
    assert task.evaluate(state).score == 0


def test_registered_task_uses_native_scoring_hooks_once(episode, monkeypatch):
    task, state = episode
    assert tasks()[task.task_id] is SteakServiceTask
    assert sum(task.subtask_weights.values()) == 100
    take_out(task, state)
    check = Mock(wraps=task.check_subtasks)
    verify = Mock(wraps=task.verify)
    score = Mock(wraps=task.calculate_score)
    monkeypatch.setattr(task, "check_subtasks", check)
    monkeypatch.setattr(task, "verify", verify)
    monkeypatch.setattr(task, "calculate_score", score)
    monkeypatch.setattr(task, "update", Mock(side_effect=AssertionError("physics advanced")))
    assert task.evaluate(state).score == 15
    assert check.call_count == verify.call_count == score.call_count == 1
    assert check.call_args.args[0] is state
    assert verify.call_args.args[0] is state
    assert score.call_args.args[0] is verify.call_args.args[1][0]


@pytest.mark.parametrize("outcome", [TaskStatus.RUNNING, TaskStatus.FAILURE, TaskStatus.SUCCESS])
def test_native_report_reads_current_and_earned_scores(episode, outcome, monkeypatch):
    task, state = episode
    serve(task, state)
    assert task.evaluate(state).score == 90
    if outcome == TaskStatus.FAILURE:
        state["sim_time_s"] += 0.1
        state["entities"]["steak"] = body((0.34, 0.02, 0.77))
    elif outcome == TaskStatus.SUCCESS:
        state["sim_time_s"] += 0.5
    result = task.evaluate(state)
    assert result.status == outcome
    assert (
        result.score
        == {TaskStatus.RUNNING: 90, TaskStatus.FAILURE: 65, TaskStatus.SUCCESS: 100}[outcome]
    )
    monkeypatch.setattr(task, "evaluate", Mock(side_effect=AssertionError("evaluated twice")))
    monkeypatch.setattr(task, "check_subtasks", Mock(side_effect=AssertionError("checked twice")))
    rows = native_score_breakdown(result, task.subtask_weights)
    report = assess(task.task_id, task, state, result)
    assert report["native_score"] == report["subtotal_score"] + report["completion_adjustment"]
    assert report["native_score"] == result.score
    assert list(task.subtask_weights) == [group["id"] for group in report["groups"]]
    for group in report["groups"]:
        key = group["id"]
        assert rows[key] == {field: group[field] for field in ("weight", "passed", "score")}
        assert group["checks"]["当前条件"] == result.metrics[f"current_subtask_{key}"]
    assert not result.metrics["current_subtask_tray_retrieved"]
    assert rows["tray_retrieved"]["passed"]
    assert rows["served"]["passed"] is (outcome != TaskStatus.FAILURE)
    assert rows["native"]["passed"] is (outcome == TaskStatus.SUCCESS)


def test_sdk_exports_partial_score_and_one_time_success_reward(episode):
    task, state = episode
    take_out(task, state)
    partial = task.evaluate(state)
    close_cabinet(task, state)
    state["entities"]["steak"]["grasped"] = True
    failure = task.evaluate(state)
    task.reset_state()
    state["entities"]["prep_tray"] = body((-0.17, 0.37, 0.87), "cabinet")
    state["entities"]["steak"] = body((-0.17, 0.37, 0.875), "prep_tray")
    serve(task, state)
    assert task.evaluate(state).score == 90
    state["sim_time_s"] += 0.5
    success = task.evaluate(state)
    env = object.__new__(RBenchEnvironment)
    env.config = OmegaConf.create({"environment": {"simulation": {"physics_hz": 200}}})
    env.renderer, env.steps = None, 0
    env.slots = [
        EnvironmentSlot(i, 0, None, None, None, Path("."), None, result=result)
        for i, result in enumerate((partial, failure, success))
    ]
    info = env._info()
    assert info["score"].dtype == np.int64
    assert info["score"].tolist() == [15, 25, 100]
    assert info["success"].tolist() == [False, False, True]
    assert env._reward(info["success"]).tolist() == [0.0, 0.0, 1.0]
    assert env._reward(info["success"]).tolist() == [0.0, 0.0, 0.0]


def test_expert_abort_keeps_earned_score(episode, monkeypatch):
    task, state = episode
    take_out(task, state)
    partial = task.evaluate(state)
    monkeypatch.setattr(task, "evaluate", Mock(side_effect=AssertionError("rescored on abort")))
    slot = SimpleNamespace(
        task=task,
        result=partial,
        expert=SimpleNamespace(failure="planner stopped"),
        motion=SimpleNamespace(status="idle"),
        state=state,
    )
    env = SimpleNamespace(event=Mock(), finish_slot=Mock())
    RBenchEnvironment._check_expert_failure(env, slot, now=3.0)
    assert (slot.result.status, slot.result.reason, slot.result.score) == (
        TaskStatus.FAILURE,
        "planner stopped",
        15,
    )
    assert slot.result.metrics == partial.metrics
    env.finish_slot.assert_called_once_with(slot, "expert_failed")


@pytest.mark.parametrize("terminal", [TaskStatus.SUCCESS, TaskStatus.FAILURE])
def test_public_scoring_methods_keep_the_terminal_result(episode, terminal, monkeypatch):
    task, state = episode
    serve(task, state)
    task.evaluate(state)
    state["sim_time_s"] += 0.5 if terminal == TaskStatus.SUCCESS else 0.1
    if terminal == TaskStatus.FAILURE:
        state["entities"]["steak"] = body((0.34, 0.02, 0.77))
    result = task.evaluate(state)
    assert result.status == terminal
    metrics = dict(result.metrics)

    # Contradict the terminal observation and make rechecking geometry an error.
    state["sim_time_s"] = task.config.timeout_s + 1
    state["entities"]["steak"] = body((0.20, 0.02, 0.81), "plate")
    monkeypatch.setattr(task, "served", Mock(side_effect=AssertionError("terminal rechecked")))
    monkeypatch.setattr(
        task, "cabinet_ready", Mock(side_effect=AssertionError("terminal rechecked"))
    )
    checked = task.check_subtasks(state)
    status, reason = task.verify(state, checked)
    score, details = task.calculate_score(checked[0], status)
    assert (status, reason, score, details) == (result.status, result.reason, result.score, metrics)
    assert checked[0] == {key: result.metrics[f"subtask_{key}"] for key in task.subtask_weights}
    details["doneness"] = -1
    assert result.metrics == metrics
    assert task.evaluate(state) is result


@pytest.mark.parametrize("stage", ["initial", "retrieved", "closed", "poured", "cooked", "served"])
def test_every_stage_matches_native_report_and_repeated_scoring(episode, stage):
    task, state = episode
    if stage in {"retrieved", "closed", "poured"}:
        take_out(task, state)
    if stage in {"closed", "poured"}:
        close_cabinet(task, state)
    if stage == "poured":
        tilt_tray(task, state)
        place_in_pan(state)
        task.update(state, 0.005)
    if stage == "cooked":
        cook(task, state)
    if stage == "served":
        serve(task, state)
    expected = {
        "initial": 0,
        "retrieved": 15,
        "closed": 25,
        "poured": 45,
        "cooked": 65,
        "served": 90,
    }[stage]
    result = task.evaluate(state)
    for _ in range(3):
        checked = task.check_subtasks(state)
        status, reason = task.verify(state, checked)
        score, details = task.calculate_score(checked[0], status)
        assert score == expected
        assert (status, reason, details) == (result.status, result.reason, result.metrics)
        report = assess(task.task_id, task, state, result)
        assert report["native_score"] == report["subtotal_score"] + report["completion_adjustment"]
    assert task.evaluate(state).metrics == result.metrics


@pytest.mark.parametrize("terminal", [TaskStatus.SUCCESS, TaskStatus.FAILURE])
def test_reset_context_clears_terminal_score_and_history(episode, terminal):
    task, state = episode
    initial = deepcopy(state)
    serve(task, state)
    task.evaluate(state)
    if terminal == TaskStatus.FAILURE:
        state["entities"]["steak"]["grasped"] = True
    else:
        state["sim_time_s"] += 0.5
    assert task.evaluate(state).status == terminal
    tray = SimpleNamespace(
        entity_id="prep_tray",
        role="movable_container",
        position=initial["entities"]["prep_tray"]["position"],
        parameters={"initial_orientation_wxyz": (1, 0, 0, 0)},
    )
    task.definitions = (tray,)
    context = Mock()
    task.reset(context, None)
    context.set_initial_pose.assert_called_once_with(tray.entity_id, tray.position, (1, 0, 0, 0))
    result = task.evaluate(initial)
    assert result.status == TaskStatus.RUNNING and result.score == 0
    assert not task.source_accessible and not task.tray_retrieved
    assert not task.poured and not task.cooked
    assert not task.spatula_lifted and not task.plate_delivery
    assert task.pour_contact_at is task.pan_support_at is task.spatula_support_at is None
    assert all(not result.metrics[f"subtask_{key}"] for key in task.subtask_weights)


def test_round_plate_does_not_inherit_square_corner_serving_credit(episode):
    from math import cos, pi, sin

    task, state = episode
    serve(task, state)
    plate = state["entities"]["plate"]["position"]
    state["entities"]["steak"]["position"] = (plate[0] + 0.08, plate[1] + 0.08, 0.81)
    assert task.served(state)
    task.serving_outlines = (
        task.serving_outlines[0],
        tuple((0.094 * cos(2 * pi * i / 64), 0.094 * sin(2 * pi * i / 64)) for i in range(64)),
    )
    assert not task.served(state)
