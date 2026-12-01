from copy import deepcopy

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.drawer_dispatch import DrawerDispatchTask


def test_native_score_matches_existing_drawer_partial_metrics():
    task, state = scene()
    result = task.evaluate(state)
    assert type(result.score) is int
    assert result.score == result.metrics["score_total"] == 50
    state["sim_time_s"] = 0.7
    stable = task.evaluate(state)
    assert stable.score == stable.metrics["score_total"] == 75
    state["entities"]["tray"]["position"][1] = 0.65
    assert task.evaluate(state).score == 100


def test_drawer_native_failure_keeps_partial_and_reaches_sdk_info():
    from pathlib import Path

    from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment

    task, state = scene()
    task.evaluate(state)
    state["sim_time_s"] = 240
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE and result.score == 75
    env = object.__new__(RBenchEnvironment)
    env.config = OmegaConf.create({"environment": {"simulation": {"physics_hz": 200}}})
    env.renderer, env.steps = None, 0
    env.slots = [EnvironmentSlot(0, 0, None, None, None, Path("."), None, result=result)]
    assert env._info()["score"].tolist() == [75]
    assert env._info()["success"].tolist() == [False]
    state["entities"]["tray"]["position"][1] = 0.9
    assert task.evaluate(state).score == 75


def scene():
    task = object.__new__(DrawerDispatchTask)
    task.config = OmegaConf.create(
        dict(
            tray_inner_half_size_m=[0.108, 0.138],
            tray_wall_height_m=0.054,
            lost_height_m=0.6,
            departure_y_m=0.65,
            required_dwell_s=0.6,
            timeout_s=240,
        )
    )
    task.stock = {"tube": ("tube", 2), "carton": ("carton", 3), "extra": ("carton", 1)}
    task.geometry = {}
    task.reset_state()
    entities = {
        "tray": dict(
            position=[0, 0.6, 0.8],
            rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            floor_z=0.8,
            velocity=[0, 0.004, 0],
            support_contact_n={"conveyor": 1},
            support_contact_force_w={"conveyor": [0, 0, 1]},
            angular_velocity=[0, 0, 0],
            contact_force_n={"robot_n": 0},
        )
    }
    for name, x in [("tube", -0.04), ("carton", 0.04), ("extra", 0.5)]:
        entities[name] = dict(
            position=[x, 0.6, 0.82],
            rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            half_size=[0.02, 0.02, 0.02],
            velocity=[0, 0.004, 0],
            support_contact_n={"tray": 1},
            support_contact_force_w={"tray": [0, 0, 1]},
            angular_velocity=[0, 0, 0],
            contact_force_n={"robot_n": 0},
        )
    return task, dict(sim_time_s=0, entities=entities)


def depart(task, state):
    task.evaluate(state)
    state["sim_time_s"] += 0.7
    for e in state["entities"].values():
        e["position"][1] += 0.05
    return task.evaluate(state).status


def test_loaded_tray_must_physically_depart():
    task, state = scene()
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 1
    assert task.evaluate(state).status == TaskStatus.RUNNING
    assert depart(task, state) == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "fault", ["wrong_number", "extra_cargo", "held", "unsupported", "robot_contact", "stopped_tray"]
)
def test_invalid_shipment_cannot_pass(fault):
    task, state = scene()
    e = state["entities"]
    if fault == "wrong_number":
        task.stock["carton"] = ("carton", 2)
    elif fault == "extra_cargo":
        e["extra"]["position"][0] = 0
    elif fault == "held":
        e["tube"]["grasped"] = True
    elif fault == "unsupported":
        e["carton"]["support_contact_n"] = {}
    elif fault == "robot_contact":
        e["tray"]["contact_force_n"]["robot_n"] = 1
    elif fault == "stopped_tray":
        for item in e.values():
            item["velocity"] = [0, 0, 0]
    assert depart(task, state) == TaskStatus.FAILURE


def test_dropped_non_target_is_failure():
    task, state = scene()
    state["entities"]["extra"]["position"][2] = 0.5
    assert task.evaluate(state).status == TaskStatus.FAILURE


def progress_flags(result):
    keys = ("carton_3_loaded", "cylinder_loaded", "correct_cargo_loaded", "shipment_dispatched")
    return {key: bool(result.metrics["subtask_" + key]) for key in keys}


def move_to_departure(state):
    delta = 0.65 - state["entities"]["tray"]["position"][1]
    for item in state["entities"].values():
        item["position"][1] += delta


def test_partial_goals_are_parallel_and_loading_is_not_dispatch():
    task, state = scene()
    result = task.evaluate(state)
    assert result.status == TaskStatus.RUNNING
    assert progress_flags(result) == dict(
        carton_3_loaded=True,
        cylinder_loaded=True,
        correct_cargo_loaded=False,
        shipment_dispatched=False,
    )
    state["sim_time_s"] = 0.7
    result = task.evaluate(state)
    assert result.status == TaskStatus.RUNNING
    assert progress_flags(result) == dict(
        carton_3_loaded=True,
        cylinder_loaded=True,
        correct_cargo_loaded=True,
        shipment_dispatched=False,
    )
    assert {"aboard_count", "stable_s", "tray_y_m"} <= result.metrics.keys()
    assert all(type(value) in (int, float) for value in result.metrics.values())
    assert all(
        type(value) is float for key, value in result.metrics.items() if key.startswith("subtask_")
    )


@pytest.mark.parametrize("loaded", ["carton", "tube"])
def test_either_target_can_be_loaded_first_without_an_order_rule(loaded):
    task, state = scene()
    other = "tube" if loaded == "carton" else "carton"
    state["entities"][other]["position"][0] = 0.5
    result = task.evaluate(state)
    flags = progress_flags(result)
    assert flags["carton_3_loaded"] == (loaded == "carton")
    assert flags["cylinder_loaded"] == (loaded == "tube")
    assert not flags["correct_cargo_loaded"] and not flags["shipment_dispatched"]


@pytest.mark.parametrize("extra_is_tube", [False, True])
def test_extra_cargo_does_not_erase_partial_carton_but_blocks_correct_load(extra_is_tube):
    task, state = scene()
    state["entities"]["extra"]["position"][0] = 0
    if extra_is_tube:
        task.stock["extra"] = ("tube", 6)
    task.evaluate(state)
    state["sim_time_s"] = 1
    result = task.evaluate(state)
    flags = progress_flags(result)
    assert result.status == TaskStatus.RUNNING
    assert flags["carton_3_loaded"]
    assert flags["cylinder_loaded"] == (not extra_is_tube)
    assert not flags["correct_cargo_loaded"] and not flags["shipment_dispatched"]
    move_to_departure(state)
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert not progress_flags(result)["shipment_dispatched"]


def test_either_cylindrical_stock_identity_can_complete_its_goal():
    task, state = scene()
    state["entities"]["tube"]["position"][0] = 0.5
    task.stock["extra"] = ("tube", 6)
    state["entities"]["extra"]["position"][0] = -0.04
    task.evaluate(state)
    state["sim_time_s"] = 0.7
    result = task.evaluate(state)
    assert progress_flags(result)["cylinder_loaded"]
    assert progress_flags(result)["correct_cargo_loaded"]
    move_to_departure(state)
    result = task.evaluate(state)
    assert result.status == TaskStatus.SUCCESS
    assert progress_flags(result)["shipment_dispatched"]


@pytest.mark.parametrize("fault", ["held", "unsupported", "finger_contact", "relative_speed"])
def test_item_goal_requires_released_supported_settled_contact(fault):
    task, state = scene()
    item = state["entities"]["carton"]
    if fault == "held":
        item["grasped"] = True
    elif fault == "unsupported":
        item["support_contact_n"] = {}
    elif fault == "finger_contact":
        item["contact_force_n"]["left_finger_n"] = 0.2
    else:
        item["velocity"][0] = 0.1
    result = task.evaluate(state)
    flags = progress_flags(result)
    assert not flags["carton_3_loaded"]
    assert flags["cylinder_loaded"]
    assert not flags["correct_cargo_loaded"] and not flags["shipment_dispatched"]


@pytest.mark.parametrize("fault", ["grasped", "robot_contact", "no_conveyor_support"])
def test_correct_cargo_goal_requires_the_original_tray_ready_predicate(fault):
    task, state = scene()
    task.evaluate(state)
    state["sim_time_s"] = 0.7
    tray = state["entities"]["tray"]
    if fault == "grasped":
        tray["grasped"] = True
    elif fault == "robot_contact":
        tray["contact_force_n"]["robot_n"] = 0.2
    else:
        tray["support_contact_n"] = {}
    result = task.evaluate(state)
    flags = progress_flags(result)
    assert flags["carton_3_loaded"] and flags["cylinder_loaded"]
    assert not flags["correct_cargo_loaded"] and not flags["shipment_dispatched"]
    assert result.metrics["stable_s"] == 0


def test_early_loss_keeps_partial_diagnostics_but_has_priority_over_departure():
    task, state = scene()
    task.evaluate(state)
    state["sim_time_s"] = 0.7
    state["entities"]["extra"]["position"][2] = 0.5
    move_to_departure(state)
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "parcel_or_tray_lost"
    flags = progress_flags(result)
    assert flags["carton_3_loaded"] and flags["cylinder_loaded"]
    assert flags["correct_cargo_loaded"]
    assert not flags["shipment_dispatched"]
    assert all(type(value) is float for value in result.metrics.values())
    assert result.metrics["score_total"] == 75.0
    assert result.metrics["score_shipment_dispatched"] == 0.0


def test_running_goals_are_revoked_after_a_target_leaves_and_dwell_restarts():
    task, state = scene()
    task.evaluate(state)
    state["sim_time_s"] = 0.7
    assert progress_flags(task.evaluate(state))["correct_cargo_loaded"]
    state["entities"]["carton"]["position"][0] = 0.5
    state["sim_time_s"] = 1
    flags = progress_flags(task.evaluate(state))
    assert not flags["carton_3_loaded"] and not flags["correct_cargo_loaded"]
    state["entities"]["carton"]["position"][0] = 0.04
    state["sim_time_s"] = 2
    assert not progress_flags(task.evaluate(state))["correct_cargo_loaded"]
    state["sim_time_s"] = 2.7
    assert progress_flags(task.evaluate(state))["correct_cargo_loaded"]


@pytest.mark.parametrize("success", [False, True])
def test_terminal_progress_freezes_with_the_original_result_until_reset(success):
    task, state = scene()
    task.evaluate(state)
    state["sim_time_s"] = 0.7
    move_to_departure(state)
    if not success:
        state["entities"]["extra"]["position"][2] = 0.5
    result = task.evaluate(state)
    expected = deepcopy(result.metrics)
    assert result.status == (TaskStatus.SUCCESS if success else TaskStatus.FAILURE)
    state["entities"]["carton"]["position"][0] = 0.5
    state["sim_time_s"] = 10
    assert task.evaluate(state) is result
    assert result.metrics == expected
    task.reset_state()
    assert task.terminal is None and task.loaded_since is None
    _, state = scene()
    result = task.evaluate(state)
    assert result.status == TaskStatus.RUNNING
    assert not progress_flags(result)["correct_cargo_loaded"]
    assert not progress_flags(result)["shipment_dispatched"]
    assert result.metrics["score_total"] == 50.0


def test_subtask_helper_is_read_only_and_does_not_infer_dispatch_from_position():
    task, state = scene()
    before = deepcopy(state)
    aboard, ready = task.cargo(state)
    move_to_departure(state)
    after_move = deepcopy(state)
    flags = task.subtask_metrics(state, aboard, ready, 1)
    assert all(type(value) is bool for value in flags.values())
    assert flags["correct_cargo_loaded"] and not flags["shipment_dispatched"]
    assert state == after_move
    assert task.loaded_since is None and task.terminal is None
    assert before != state  # Only this test's explicit departure move changed it.


@pytest.mark.parametrize("fault", ["stopped", "not_enough_dwell"])
def test_reaching_departure_alone_does_not_complete_shipment_subgoal(fault):
    task, state = scene()
    task.evaluate(state)
    state["sim_time_s"] = 0.1 if fault == "not_enough_dwell" else 0.7
    if fault == "stopped":
        for item in state["entities"].values():
            item["velocity"] = [0, 0, 0]
    move_to_departure(state)
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "incorrect_or_unstable_shipment"
    assert not progress_flags(result)["shipment_dispatched"]


def test_current_subtasks_award_25_points_each_and_100_requires_dispatch():
    task, state = scene()
    for name in task.stock:
        state["entities"][name]["position"][0] = 0.5
    assert task.evaluate(state).metrics["score_total"] == 0.0
    state["entities"]["carton"]["position"][0] = 0.04
    result = task.evaluate(state)
    assert result.metrics["score_total"] == 25.0
    assert result.metrics["score_carton_3_loaded"] == 25.0
    state["entities"]["tube"]["position"][0] = -0.04
    result = task.evaluate(state)
    assert result.metrics["score_total"] == 50.0
    assert result.metrics["score_cylinder_loaded"] == 25.0
    state["sim_time_s"] = 0.7
    result = task.evaluate(state)
    assert result.status == TaskStatus.RUNNING
    assert result.metrics["score_total"] == 75.0
    assert result.metrics["score_correct_cargo_loaded"] == 25.0
    assert result.metrics["score_shipment_dispatched"] == 0.0
    move_to_departure(state)
    result = task.evaluate(state)
    assert result.status == TaskStatus.SUCCESS
    assert result.metrics["score_total"] == result.metrics["score_max"] == 100.0
    assert all(result.metrics["score_" + name] == 25.0 for name in progress_flags(result))
    assert {"aboard_count", "stable_s", "tray_y_m"} <= result.metrics.keys()


def test_scores_revoke_without_repeat_rewards_and_reset_clears_progress():
    task, state = scene()
    task.evaluate(state)
    for time in (0.7, 1.0, 2.0):
        state["sim_time_s"] = time
        assert task.evaluate(state).metrics["score_total"] == 75.0
    state["entities"]["carton"]["position"][0] = 0.5
    assert task.evaluate(state).metrics["score_total"] == 25.0
    state["entities"]["carton"]["position"][0] = 0.04
    state["sim_time_s"] = 3.0
    assert task.evaluate(state).metrics["score_total"] == 50.0
    state["sim_time_s"] = 3.7
    assert task.evaluate(state).metrics["score_total"] == 75.0
    move_to_departure(state)
    assert task.evaluate(state).metrics["score_total"] == 100.0
    task.reset_state()
    _, empty_state = scene()
    for name in task.stock:
        empty_state["entities"][name]["position"][0] = 0.5
    result = task.evaluate(empty_state)
    assert result.status == TaskStatus.RUNNING
    assert result.metrics["score_total"] == 0.0
    assert result.metrics["score_max"] == 100.0


def test_timeout_freezes_partial_score_and_cannot_become_a_100_point_shipment():
    task, state = scene()
    task.evaluate(state)
    state["sim_time_s"] = task.config.timeout_s
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "dispatch_timeout"
    assert result.metrics["score_total"] == 75.0
    assert result.metrics["score_shipment_dispatched"] == 0.0
    move_to_departure(state)
    assert task.evaluate(state) is result
    assert result.metrics["score_total"] == 75.0


def test_scoring_helper_is_pure_and_has_only_flat_float_metrics():
    task, state = scene()
    aboard, ready = task.cargo(state)
    flags = task.subtask_metrics(state, aboard, ready, 1)
    before = deepcopy(flags)
    metrics = task.subtask_score_metrics(flags)
    assert flags == before
    assert all(type(value) is float for value in metrics.values())
    assert set(metrics) == {"subtask_" + name for name in flags} | {
        "score_" + name for name in flags
    } | {"score_total", "score_max"}
    assert metrics["score_total"] == 75.0
    assert metrics["score_max"] == 100.0
    assert task.loaded_since is None and task.terminal is None


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("height", [0.82, 0.95])
def test_non_stock_background_extra_cannot_ship_or_earn_full_score(held, height):
    task, state = scene()
    item = deepcopy(state["entities"]["carton"])
    item["position"][0] = 0
    item["position"][2] = height
    item["grasped"] = held
    state["entities"]["background_clutter_0"] = item
    task.evaluate(state)
    state["sim_time_s"] = 0.7
    result = task.evaluate(state)
    assert result.metrics["aboard_count"] == 3
    assert result.metrics["score_total"] == 50.0
    assert not progress_flags(result)["correct_cargo_loaded"]
    move_to_departure(state)
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "incorrect_or_unstable_shipment"
    assert result.metrics["score_total"] < 100


def test_background_tools_outside_tray_or_on_floor_do_not_change_original_drop_rule():
    task, state = scene()
    item = deepcopy(state["entities"]["extra"])
    item["position"] = [-0.3, -0.5, 0.2]
    state["entities"]["background_clutter_0"] = item
    assert depart(task, state) == TaskStatus.SUCCESS


def test_background_extra_removal_revokes_blocker_and_restarts_dwell():
    task, state = scene()
    item = deepcopy(state["entities"]["carton"])
    item["position"][0] = 0
    state["entities"]["background_clutter_0"] = item
    task.evaluate(state)
    state["sim_time_s"] = 0.7
    assert task.evaluate(state).metrics["score_total"] == 50.0
    item["position"][0] = -0.3
    assert task.evaluate(state).metrics["score_total"] == 50.0
    state["sim_time_s"] = 1.4
    assert task.evaluate(state).metrics["score_total"] == 75.0
    move_to_departure(state)
    assert task.evaluate(state).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("support_z", [None, -1.0, 0.0, 0.1])
@pytest.mark.parametrize("on_tray", [False, True])
def test_real_upward_force_is_required_in_addition_to_scalar_contact(support_z, on_tray):
    task, state = scene()
    entity = state["entities"]["tray" if on_tray else "carton"]
    support = "conveyor" if on_tray else "tray"
    entity["support_contact_force_w"] = {} if support_z is None else {support: [2, 2, support_z]}
    task.evaluate(state)
    state["sim_time_s"] = 0.7
    result = task.evaluate(state)
    assert not progress_flags(result)["correct_cargo_loaded"]
    assert progress_flags(result)["carton_3_loaded"] == on_tray
    move_to_departure(state)
    assert task.evaluate(state).status == TaskStatus.FAILURE


@pytest.mark.parametrize("spin", [None, [0.2, 0, 0], [0, -0.21, 0], [0, 0, 0.3]])
def test_relative_angular_velocity_must_be_observed_and_below_limit(spin):
    task, state = scene()
    if spin is None:
        del state["entities"]["carton"]["angular_velocity"]
    else:
        state["entities"]["carton"]["angular_velocity"] = spin
    result = task.evaluate(state)
    assert not progress_flags(result)["carton_3_loaded"]
    assert depart(task, state) == TaskStatus.FAILURE


def test_relative_not_absolute_spin_is_checked_without_an_upright_bowl_rule():
    task, state = scene()
    for item in state["entities"].values():
        item["angular_velocity"] = [0.5, -0.5, 0.5]
    state["entities"]["carton"]["angular_velocity"][0] += 0.199
    assert depart(task, state) == TaskStatus.SUCCESS


@pytest.mark.parametrize("missing_target", ["tube", "carton"])
def test_two_items_with_an_unknown_background_replacement_are_not_correct_cargo(missing_target):
    task, state = scene()
    state["entities"][missing_target]["position"][0] = 0.5
    unknown = deepcopy(state["entities"]["carton"])
    unknown["position"][0] = 0
    state["entities"]["background_clutter_0"] = unknown
    aboard, ready = task.cargo(state)
    assert len(aboard) == 2 and not ready
    flags = task.subtask_metrics(state, aboard, ready, 1)
    assert not flags["correct_cargo_loaded"]
    assert flags["carton_3_loaded"] == (missing_target != "carton")
    assert flags["cylinder_loaded"] == (missing_target != "tube")
    assert depart(task, state) == TaskStatus.FAILURE
    assert task.terminal.metrics["score_total"] < 100


def test_missing_tray_angular_observation_is_not_assumed_stationary():
    task, state = scene()
    del state["entities"]["tray"]["angular_velocity"]
    assert depart(task, state) == TaskStatus.FAILURE


def test_observed_upward_forces_just_above_threshold_can_pass_original_dispatch_gates():
    task, state = scene()
    for name in ("carton", "tube"):
        state["entities"][name]["support_contact_force_w"]["tray"][2] = 0.100001
    state["entities"]["tray"]["support_contact_force_w"]["conveyor"][2] = 0.100001
    assert depart(task, state) == TaskStatus.SUCCESS


@pytest.mark.parametrize("target", ["carton", "tray"])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("rate", [float("nan"), float("inf")])
def test_nonfinite_angular_observations_cannot_be_scored_as_stable(target, axis, rate):
    task, state = scene()
    state["entities"][target]["angular_velocity"][axis] = rate
    assert depart(task, state) == TaskStatus.FAILURE
    assert task.terminal.metrics["score_total"] < 100


@pytest.mark.parametrize(
    "departure_time,status,reason,score",
    [
        (239.995, TaskStatus.SUCCESS, "correct_parcels_dispatched", 100.0),
        (240.0, TaskStatus.SUCCESS, "correct_parcels_dispatched", 100.0),
        (240.005, TaskStatus.FAILURE, "dispatch_timeout", 75.0),
    ],
)
def test_first_departure_observation_respects_inclusive_runtime_budget(
    departure_time, status, reason, score
):
    task, state = scene()
    state["sim_time_s"] = departure_time - 1.0
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = departure_time
    move_to_departure(state)
    result = task.evaluate(state)
    assert result.status == status
    assert result.reason == reason
    assert result.metrics["score_total"] == score
    assert progress_flags(result)["correct_cargo_loaded"]
    assert progress_flags(result)["shipment_dispatched"] == (status == TaskStatus.SUCCESS)


@pytest.mark.parametrize("crossing_time", [239.995, 240.0, 240.005])
def test_continuous_200hz_deadline_history_preserves_original_terminal_result(crossing_time):
    task, state = scene()
    first_terminal = None
    first_terminal_time = None
    # Same integer-step clock as the runtime. All positions/contacts here are
    # controlled CPU fixtures, not a newly recorded physical trajectory.
    for step in range(47876, 48002):
        now = step * 0.005
        desired_y = 0.65 - 0.004 * (crossing_time - now)
        delta = desired_y - state["entities"]["tray"]["position"][1]
        for item in state["entities"].values():
            item["position"][1] += delta
        state["sim_time_s"] = now
        result = task.evaluate(state)
        if first_terminal is None and result.status != TaskStatus.RUNNING:
            first_terminal = result
            first_terminal_time = now
        if first_terminal is not None:
            assert result is first_terminal
    assert first_terminal_time == pytest.approx(min(crossing_time, 240.0))
    if crossing_time <= 240.0:
        assert result.status == TaskStatus.SUCCESS
        assert result.metrics["score_total"] == 100.0
    else:
        assert result.status == TaskStatus.FAILURE
        assert result.reason == "dispatch_timeout"
        assert result.metrics["score_total"] == 75.0
        assert not progress_flags(result)["shipment_dispatched"]


def test_missing_deadline_sample_cannot_convert_late_dispatch_into_success():
    task, state = scene()
    state["sim_time_s"] = 239.0
    task.evaluate(state)
    state["sim_time_s"] = 239.999999999
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] += 0.005
    move_to_departure(state)
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "dispatch_timeout"
    assert result.metrics["score_total"] == 75.0
    assert progress_flags(result)["correct_cargo_loaded"]
    assert not progress_flags(result)["shipment_dispatched"]


def test_stock_loss_still_has_priority_over_a_late_dispatch_timeout():
    task, state = scene()
    task.evaluate(state)
    state["sim_time_s"] = 240.005
    move_to_departure(state)
    state["entities"]["extra"]["position"][2] = 0.5
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "parcel_or_tray_lost"
    assert result.metrics["score_total"] == 75.0
    assert not progress_flags(result)["shipment_dispatched"]
