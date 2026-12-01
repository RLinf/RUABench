"""Independent geometry, hand-schema and thermal boundary scoring regressions."""

from math import cos, radians, sin

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.distillation_shutdown import DistillationShutdownTask, cap_seating
from rbench.task.tasks.distillation_shutdown_model import DistillationShutdownModel


def episode(*, xy=0, height=0, tilt=0, hand_kind="panda", support=0.3):
    angle = radians(tilt)
    rotation = [[cos(angle), 0, sin(angle)], [0, 1, 0], [-sin(angle), 0, cos(angle)]]
    cap = dict(
        position=[xy - 0.012 * sin(angle), 0, 1.099 - 0.012 * cos(angle) + height],
        rotation=rotation,
        velocity=[0, 0, 0],
        angular_velocity=[0, 0, 0],
        grasped=False,
        support_contact_n={"lamp": support},
        support_contact_force_w={"lamp": [0, 0, support]},
        contact_force_n=dict(robot_n=0, left_finger_n=0, right_finger_n=0),
    )
    robot = {"finger_mid_position": [0.3, 0, 1.2], "hand_position": [0.3, 0, 1.2]}
    if hand_kind == "dexterous":
        robot = {"hand_position": [0.3, 0, 1.2], "release_ready": True}
        cap["contact_force_n"] = dict(robot_n=0, hand_max_n=0, hand_n=0, by_link_n={})
    task = object.__new__(DistillationShutdownTask)
    task.config = OmegaConf.create(
        dict(
            receiver_min_ml=1.8,
            receiver_max_ml=2.2,
            required_dwell_s=0.7,
            cap_ledge_m=0.012,
            lamp_collar_top_m=0.099,
            cap_xy_tolerance_m=0.0023,
            cap_z_tolerance_m=0.003,
        )
    )
    task.since = None
    task.failure = ""
    # Inject process observations to isolate scoring, not to simulate energy balance.
    task.latest = DistillationShutdownModel().observe()
    task.latest.update(receiver_ml=2.0, pending_ml_upper_bound=0.0, settled=True, flame_on=False)
    task.seating = cap_seating(
        cap,
        {"position": [0, 0, 1]},
        ledge_m=0.012,
        collar_top_m=0.099,
        xy_tolerance_m=0.0023,
        height_tolerance_m=0.003,
    )
    return task, dict(
        sim_time_s=0, robot=robot, entities={"snuffer": cap, "lamp": {"position": [0, 0, 1]}}
    )


def hold(task, state):
    for step in range(145):
        state["sim_time_s"] = step * 0.005
        result = task.evaluate(state)
    return result.status


@pytest.mark.parametrize("hand_kind", ["panda", "dexterous"])
def test_robot_hand_schema_does_not_change_valid_task_outcome(hand_kind):
    task, state = episode(hand_kind=hand_kind)
    assert hold(task, state) == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "xy,accepted", [(0, True), (0.0022, True), (0.0023, True), (0.00231, False), (0.0031, False)]
)
def test_cap_horizontal_seating_boundary_is_preserved(xy, accepted):
    task, state = episode(xy=xy)
    assert (hold(task, state) == TaskStatus.SUCCESS) is accepted


@pytest.mark.parametrize(
    "height,accepted", [(-0.0031, False), (-0.0029, True), (0.0029, True), (0.0031, False)]
)
def test_cap_height_seating_boundary_is_preserved(height, accepted):
    task, state = episode(height=height)
    assert (hold(task, state) == TaskStatus.SUCCESS) is accepted


@pytest.mark.parametrize("tilt,accepted", [(0, True), (9, True), (11, False), (90, False)])
def test_cap_orientation_boundary_is_preserved(tilt, accepted):
    task, state = episode(tilt=tilt)
    assert (hold(task, state) == TaskStatus.SUCCESS) is accepted


@pytest.mark.parametrize("support", [0, 0.005, 0.0499, 0.05])
def test_insufficient_upward_support_is_not_success(support):
    task, state = episode(support=support)
    assert hold(task, state) != TaskStatus.SUCCESS


def test_side_contact_does_not_replace_upward_support():
    task, state = episode()
    state["entities"]["snuffer"]["support_contact_force_w"] = {"lamp": [0.3, 0, 0]}
    assert hold(task, state) != TaskStatus.SUCCESS


@pytest.mark.parametrize("hand_kind", ["panda", "dexterous"])
def test_still_held_cap_is_not_success(hand_kind):
    task, state = episode(hand_kind=hand_kind)
    state["entities"]["snuffer"]["grasped"] = True
    assert hold(task, state) != TaskStatus.SUCCESS


@pytest.mark.parametrize("hand_kind", ["panda", "dexterous"])
def test_hand_still_contacting_cap_is_not_success(hand_kind):
    task, state = episode(hand_kind=hand_kind)
    contact = state["entities"]["snuffer"]["contact_force_n"]
    contact["robot_n"] = 0.1
    contact["left_finger_n" if hand_kind == "panda" else "hand_max_n"] = 0.1
    assert hold(task, state) != TaskStatus.SUCCESS


@pytest.mark.parametrize("hand_kind", ["panda", "dexterous"])
def test_close_hand_without_contact_does_not_prevent_success(hand_kind):
    task, state = episode(hand_kind=hand_kind)
    for key in ("finger_mid_position", "hand_position"):
        if key in state["robot"]:
            state["robot"][key] = list(state["entities"]["snuffer"]["position"])
    assert hold(task, state) == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "volume,expected",
    [
        (1.79999, TaskStatus.RUNNING),
        (1.8, TaskStatus.SUCCESS),
        (2.2, TaskStatus.SUCCESS),
        (2.20001, TaskStatus.FAILURE),
    ],
)
def test_collection_volume_boundary_is_preserved(volume, expected):
    task, state = episode()
    task.latest["receiver_ml"] = volume
    assert hold(task, state) == expected


def test_predicted_liquid_does_not_override_observed_stable_collection():
    task, state = episode()
    task.latest.update(receiver_ml=2.195, pending_ml_upper_bound=0.009)
    assert hold(task, state) == TaskStatus.SUCCESS


def test_legacy_forecast_based_settled_flag_does_not_gate_completion():
    task, state = episode()
    task.latest["settled"] = False
    assert hold(task, state) == TaskStatus.SUCCESS


def test_historical_process_failure_cannot_be_erased_by_final_pose():
    task, state = episode()
    task.latest["failure"] = "insufficient_boiler_residue"
    assert hold(task, state) == TaskStatus.FAILURE


def test_actual_thermal_tail_can_overfill_after_visually_valid_collection():
    model = DistillationShutdownModel()
    at_cover = None
    for step in range(14000):
        observation = model.advance(0.01, covered=step >= 10000)
        if step == 10000:
            at_cover = observation
    assert 1.8 < at_cover["receiver_ml"] < 2.2
    assert not at_cover["settled"]
    assert observation["settled"]
    assert observation["receiver_ml"] > 2.2


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_lamp_contact_cannot_cover_flame(value):
    task, state = episode()
    cap = state["entities"]["snuffer"]
    cap["support_contact_n"]["lamp"] = value
    seating = cap_seating(
        cap,
        {"position": [0, 0, 1]},
        ledge_m=0.012,
        collar_top_m=0.099,
        xy_tolerance_m=0.0023,
        height_tolerance_m=0.003,
    )
    assert not seating["covered"]


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_upward_support_cannot_score(value):
    task, state = episode()
    state["entities"]["snuffer"]["support_contact_force_w"]["lamp"][2] = value
    assert hold(task, state) != TaskStatus.SUCCESS


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("hand_kind", ["panda", "dexterous"])
def test_unused_nonfinite_hand_position_does_not_change_contact_based_release(value, hand_kind):
    task, state = episode(hand_kind=hand_kind)
    for key in ("finger_mid_position", "hand_position"):
        if key in state["robot"]:
            state["robot"][key][0] = value
    assert hold(task, state) == TaskStatus.SUCCESS


def test_missing_whole_robot_measurement_cannot_certify_release():
    task, state = episode()
    del state["entities"]["snuffer"]["contact_force_n"]["robot_n"]
    assert hold(task, state) != TaskStatus.SUCCESS


def test_missing_lamp_support_vector_cannot_certify_seating():
    task, state = episode()
    state["entities"]["snuffer"]["support_contact_force_w"] = {}
    assert hold(task, state) != TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "axis,before,after",
    [(0, 0.00229, 0.00231), (1, 0.00229, 0.00231), (2, 0.00299, 0.00301), (2, -0.00299, -0.00301)],
)
def test_current_seating_must_be_valid_on_last_dwell_frame(axis, before, after):
    """Physics runs between update() caching seating and evaluate().

    A 20 um displacement in a 5 ms step is below the speed limit but crosses
    the actual seating boundary; the previous physics frame must not certify it.
    """
    task, state = episode()
    cap = state["entities"]["snuffer"]
    lamp = state["entities"]["lamp"] = {"position": [0, 0, 1]}
    cap["position"][axis] += before
    kwargs = dict(
        ledge_m=0.012, collar_top_m=0.099, xy_tolerance_m=0.0023, height_tolerance_m=0.003
    )
    task.seating = cap_seating(cap, lamp, **kwargs)
    assert task.seating["covered"]
    task.since = 0.0
    cap["position"][axis] += after - before
    cap["velocity"][axis] = (after - before) / 0.005
    assert not cap_seating(cap, lamp, **kwargs)["covered"]
    state["sim_time_s"] = 0.705
    assert task.evaluate(state).status != TaskStatus.SUCCESS


@pytest.mark.parametrize("currently_seated", [False, True])
def test_expert_seating_condition_reads_current_physics_state(currently_seated):
    task, state = episode()
    task.seating["covered"] = not currently_seated
    if not currently_seated:
        state["entities"]["snuffer"]["position"][0] += 0.0024
    assert task.expert_condition("cap_seated", state, None, {}) is currently_seated


def test_newly_seated_cap_can_start_dwell_despite_previous_uncovered_frame():
    task, state = episode()
    task.seating["covered"] = False
    assert hold(task, state) == TaskStatus.SUCCESS
