"""Execution-policy regressions; final task predicates are deliberately untouched."""

import copy
import json
from pathlib import Path

import pytest

from rbench.experts.manipulation import Manipulation, PickPlaceSettings
from rbench.motion.types import MotionFeedback
from rbench.task.tasks.carton_ship import CartonShipTask
from rbench.task.tasks.track_pack import TrackPackTask

FIXTURE = Path(__file__).parents[1] / "fixtures/track_pack_prelower_native.json"


def native_case(*, compensate=True):
    data = json.loads(FIXTURE.read_text())
    settings = {
        **data["settings"],
        "placement_single_rotation_offset": True,
        "placement_prediction_limit_s": 0,
        "placement_prelower_bias_limit_m": 0.02 if compensate else 0,
    }
    skill = Manipulation("base", "tray", operation="place", settings=settings)
    skill.phase = skill.command_phase = "prelower"
    return skill, data["state"]


def completed(command_id):
    return MotionFeedback(command_id=command_id, status="succeeded")


def test_native_loaded_sag_requests_compensation_without_claiming_arrival():
    skill, state = native_case()
    plain, _ = native_case(compensate=False)
    nominal = plain.advance(state, feedback=completed(1))
    adjusted = skill.advance(state, feedback=completed(1))
    assert skill.phase == plain.phase == "prelower"
    delta = tuple(adjusted.pose.position_m[i] - nominal.pose.position_m[i] for i in range(3))
    assert delta == pytest.approx(skill._prelower_bias)
    assert 0.004 < delta[2] < 0.007  # recorded ~10.5 mm sag, gain 0.5
    assert all(abs(x) <= 0.02 for x in delta)
    assert adjusted.arrival_position_tolerance_m is None  # no impossible measured TCP gate


def test_same_completed_command_does_not_integrate_again():
    skill, state = native_case()
    skill.advance(state, feedback=completed(1))
    before = skill._prelower_bias
    for _ in range(5):
        skill.advance(state, feedback=completed(1))
    assert skill._prelower_bias == before
    skill.advance(state, feedback=MotionFeedback(command_id=2, status="executing"))
    assert skill._prelower_bias == before
    skill.advance(
        state, feedback=MotionFeedback(command_id=2, status="succeeded", matches_phase=False)
    )
    assert skill._prelower_bias == before


def test_compensation_is_bounded_and_cannot_make_stationary_failed_geometry_pass():
    skill, state = native_case()
    for command_id in range(1, 21):
        skill.advance(state, feedback=completed(command_id))
        assert skill.phase == "prelower"
        assert all(abs(x) <= 0.02 for x in skill._prelower_bias)
    assert skill._prelower_bias[2] == 0.02
    skill._phase("prelower", state["sim_time_s"])
    assert skill._prelower_bias == (0, 0, 0)
    assert skill._prelower_bias_command is None


def test_only_improved_measured_geometry_allows_descent():
    skill, state = native_case()
    skill.advance(state, feedback=completed(1))
    # Explicit synthetic response to the upward command, not a claim of physics
    # success: measured hand AND held carton rise 6 mm with unchanged grasp.
    improved = copy.deepcopy(state)
    for key in ("hand_position", "finger_mid_position"):
        improved["robot"][key][2] += 0.006
    improved["entities"]["base"]["position"][2] += 0.006
    skill.advance(improved, feedback=completed(2))
    assert skill.phase == "lower"
    assert state["entities"]["base"]["support_contact_n"]["tray"] == 0
    # Entering descent is not placement completion or task success.


def test_current_tray_target_removes_prediction_lead_only():
    skill, state = native_case(compensate=False)
    current = skill.advance(state)
    old = Manipulation(
        "base",
        "tray",
        operation="place",
        settings={
            **json.loads(FIXTURE.read_text())["settings"],
            "placement_single_rotation_offset": True,
        },
    )
    old.phase = "prelower"
    predicted = old.advance(state)
    velocity = state["entities"]["tray"]["velocity"]
    assert current.pose.position_m[1] - predicted.pose.position_m[1] == pytest.approx(-velocity[1])
    assert skill.settings.placement_entry_clearance_m == 0.04
    assert skill.settings.placement_tolerance_m == 0.008


@pytest.mark.parametrize("limit", [-0.001, 0.021, float("inf"), float("nan")])
def test_compensation_rejects_invalid_bound(limit):
    with pytest.raises(ValueError):
        PickPlaceSettings(placement_prelower_bias_limit_m=limit)


def policy_task(cls):
    task = object.__new__(cls)
    task.packing = {"expert_stage_empty_carton": True}
    task.cargo_ids = ("cargo0",)
    return task


def test_final_loaded_delivery_preserves_declared_completion_and_timeout():
    step = {
        "skill": "place",
        "object_id": "base",
        "target_id": "tray",
        "until": {"name": "carton_on_tray"},
        "timeout_s": 50,
        "settings": {"placement_prediction_limit_s": 0, "placement_prelower_bias_limit_m": 0.02},
    }
    original = copy.deepcopy(step)
    actual = policy_task(TrackPackTask).expert_step(step, {"entities": {}})
    assert actual["until"] == {"name": "carton_on_tray"}
    assert actual["timeout_s"] == 50
    assert actual["settings"]["transport_height_m"] == 1.28
    assert actual["settings"]["use_measured_bottom_offset"] is True
    assert actual["settings"]["placement_prelower_bias_limit_m"] == 0.02
    assert step == original
    atomic = policy_task(CartonShipTask).expert_step(step, {"entities": {}})
    assert atomic["until"] == {"name": "carton_packing_ready"}
    assert atomic["timeout_s"] == 110


def test_final_delivery_does_not_disable_loaded_pickup_wrist_branch():
    state = {"entities": {"north": {"orientation_wxyz": (1, 0, 0, 0)}}}
    step = {"skill": "grasp", "object_id": "base", "settings": {}}
    actual = policy_task(TrackPackTask).expert_step(step, state)
    atomic = policy_task(CartonShipTask).expert_step(step, state)
    assert actual["settings"] == atomic["settings"]
    assert actual["settings"]["transport_height_m"] == 1.28


@pytest.mark.parametrize("opening", [0.07, 0.08])
def test_obstacle_pickup_keeps_approach_clearance_and_lifts_before_transfer(opening):
    from types import SimpleNamespace

    task = policy_task(TrackPackTask)
    task.track = SimpleNamespace(
        expert_manipulation_settings=lambda step: {
            "pre_grasp_width_m": 0.043,
            "release_width_m": 0.043,
            "gripper_yaw_rad": 0.7,
            "symmetric_grasp_yaw": True,
        },
    )
    step = {"skill": "grasp", "object_id": "cargo0", "settings": {"pre_grasp_width_m": opening}}
    settings = task.expert_manipulation_settings(step)
    assert settings["pre_grasp_width_m"] == opening
    assert settings["lift_linear_axis"] == "z"
    assert "world_grasp_offset_m" not in settings  # retain the authored grasp height
    assert settings["gripper_yaw_rad"] == 0.7
    assert settings["release_width_m"] == 0.043
    assert settings["grasp_tolerance_m"] == 0.003
