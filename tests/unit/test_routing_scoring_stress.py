"""Routing scoring boundary probes using measured ball/bin dimensions.

Synthetic states isolate evaluator semantics; they are not native rollouts.
The shallow bin's 22 mm rim is below the top of a resting 28 mm ball.
"""

from copy import deepcopy
from math import cos, sin

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.registry import task_config_path
from rbench.task.tasks.w_u12 import Task


def episode(yaw=0.0, target=0):
    task = object.__new__(Task)
    task.config = OmegaConf.create(
        dict(
            required_dwell_s=0.5,
            release_s=30.0,
            probe_release_delay_s=5.0,
            reception=dict(inner_half_size_m=[0.0877, 0.0720], floor_m=0.0044, ball_radius_m=0.014),
        )
    )
    task.terminal = None
    task.since = None
    task.press_count = 1
    task.target_branch = -1 if target == 0 else 1
    rotation = [[cos(yaw), -sin(yaw), 0], [sin(yaw), cos(yaw), 0], [0, 0, 1]]
    entities = {
        f"slot{i}": dict(
            position=[0.34, (-1 if i == 0 else 1) * 0.215, 0.8],
            rotation=deepcopy(rotation),
            velocity=[0, 0, 0],
            half_size=[0.095, 0.080, 0.011],
            floor_z=0.807,
        )
        for i in (0, 1)
    }
    entities["table_support"] = dict(
        position=[0, 0, 0.775],
        floor_z=0.8,
        half_size=[0.4, 1.75, 0.025],
        rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        velocity=[0, 0, 0],
    )
    entities["ball"] = dict(
        position=[0.34, entities[f"slot{target}"]["position"][1], 0.8184],
        rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        velocity=[0, 0, 0],
        angular_velocity=[0, 0, 0],
        half_size=[0.014] * 3,
        extents=[0.014] * 3,
        grasped=False,
        support_contact_n={f"slot{target}": 0.147},
        support_contact_force_w={f"slot{target}": [0, 0, 0.147]},
        contact_force_n=dict(robot_n=0, left_finger_n=0, right_finger_n=0),
    )
    return task, dict(sim_time_s=31.0, entities=entities)


def test_ball_records_whole_robot_contacts_for_release_evidence():
    config = OmegaConf.load(task_config_path("W-U12"))
    ball = next(entity for entity in config.entities if entity.entity_id == "ball")
    assert ball.get("parameters", {}).get("robot_contact") is True


def sample(task, state, now):
    state["sim_time_s"] = now
    return task.evaluate(state).status


def hold(task, state, start=31.0, duration=0.6):
    status = None
    for step in range(round(duration / 0.005) + 1):
        status = sample(task, state, start + step * 0.005)
    return status


def at_local(state, offset, slot=0):
    target = state["entities"][f"slot{slot}"]
    rotation = target["rotation"]
    state["entities"]["ball"]["position"] = [
        target["position"][j] + sum(rotation[j][k] * offset[k] for k in range(3)) for j in range(3)
    ]


@pytest.mark.parametrize("yaw", [0.0, -1.5707963267948966, 0.71])
@pytest.mark.parametrize("offset", [(0, 0), (0.05, 0), (0, 0.04), (0.05, 0.04)])
def test_resting_ball_inside_shallow_bin_scores_even_above_rim(yaw, offset):
    task, state = episode(yaw)
    at_local(state, (*offset, 0.0184))
    assert hold(task, state) == TaskStatus.SUCCESS


@pytest.mark.parametrize("target", [0, 1])
def test_selected_target_branch_scores(target):
    task, state = episode(target=target)
    assert hold(task, state) == TaskStatus.SUCCESS


@pytest.mark.parametrize("offset", [(0.11, 0, 0.0184), (0, 0.095, 0.0184), (0, 0, 0.05)])
def test_external_or_rim_supported_ball_does_not_score(offset):
    task, state = episode()
    at_local(state, offset)
    assert hold(task, state) != TaskStatus.SUCCESS


@pytest.mark.parametrize("force", [0.1, 2.0])
def test_finger_still_supporting_ball_cannot_score(force):
    task, state = episode()
    state["entities"]["ball"]["contact_force_n"]["left_finger_n"] = force
    assert hold(task, state) != TaskStatus.SUCCESS


def test_grasped_ball_cannot_score():
    task, state = episode()
    state["entities"]["ball"]["grasped"] = True
    assert hold(task, state) != TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "velocity,expected", [([0.2, 0, 0], TaskStatus.SUCCESS), ([0, 0, -0.2], TaskStatus.RUNNING)]
)
def test_horizontal_rolling_is_allowed_but_vertical_motion_is_not_final_support(velocity, expected):
    task, state = episode()
    state["entities"]["ball"]["velocity"] = velocity
    assert hold(task, state) == expected


def test_side_contact_without_upward_support_cannot_score():
    task, state = episode()
    state["entities"]["ball"]["support_contact_force_w"] = {"slot0": [0.147, 0, 0]}
    assert hold(task, state) != TaskStatus.SUCCESS


@pytest.mark.parametrize("contact_id", ["slot1", "table_support"])
def test_single_transient_contact_is_not_terminal(contact_id):
    task, state = episode()
    ball = state["entities"]["ball"]
    ball["position"][2] = 0.84
    ball["support_contact_n"] = {contact_id: 0.011}
    ball["support_contact_force_w"] = {contact_id: [0.011, 0, 0]}
    assert sample(task, state, 31.0) == TaskStatus.RUNNING
    ball["position"][2] = 0.8184
    ball["support_contact_n"] = {"slot0": 0.147}
    ball["support_contact_force_w"] = {"slot0": [0, 0, 0.147]}
    assert hold(task, state, start=31.005) == TaskStatus.SUCCESS


def test_settled_ball_in_wrong_bin_fails():
    task, state = episode()
    at_local(state, (0, 0, 0.0184), slot=1)
    ball = state["entities"]["ball"]
    ball["support_contact_n"] = {"slot1": 0.147}
    ball["support_contact_force_w"] = {"slot1": [0, 0, 0.147]}
    assert hold(task, state, duration=1.0) == TaskStatus.FAILURE


def test_missing_support_is_not_success():
    task, state = episode()
    state["entities"]["ball"]["support_contact_n"] = {}
    state["entities"]["ball"]["support_contact_force_w"] = {}
    assert hold(task, state) != TaskStatus.SUCCESS


def test_missing_hand_contact_evidence_does_not_mean_released():
    task, state = episode()
    state["entities"]["ball"]["contact_force_n"] = None
    assert hold(task, state) != TaskStatus.SUCCESS


def test_centered_spherical_ball_can_spin_without_invalidating_routing():
    task, state = episode()
    state["entities"]["ball"]["angular_velocity"] = [0, 0, 1.0]
    assert hold(task, state) == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "contact",
    [
        dict(robot_n=0, left_finger_n=0, right_finger_n=0),
        dict(robot_n=0, hand_max_n=0, hand_n=0, by_link_n={"thumb": 0, "index": 0}),
    ],
)
def test_released_hand_contact_schemas_are_equivalent(contact):
    task, state = episode()
    state["entities"]["ball"]["contact_force_n"] = contact
    assert hold(task, state) == TaskStatus.SUCCESS


def test_dexterous_contact_does_not_disappear_from_release_check():
    task, state = episode()
    state["entities"]["ball"]["contact_force_n"] = dict(
        robot_n=0.3, hand_max_n=0.3, hand_n=0.3, by_link_n={"thumb": 0.3}
    )
    assert hold(task, state) != TaskStatus.SUCCESS


@pytest.mark.parametrize("target", [0, 1])
def test_wrong_destination_follows_selected_target(target):
    task, state = episode(target=target)
    other = 1 - target
    at_local(state, (0, 0, 0.0184), slot=other)
    ball = state["entities"]["ball"]
    ball["support_contact_n"] = {f"slot{other}": 0.147}
    ball["support_contact_force_w"] = {f"slot{other}": [0, 0, 0.147]}
    assert hold(task, state, duration=0.2) == TaskStatus.FAILURE


def test_wrong_destination_dwell_resets_after_departure():
    task, state = episode()
    ball = state["entities"]["ball"]
    at_local(state, (0, 0, 0.0184), slot=1)
    ball["support_contact_n"] = {"slot1": 0.147}
    ball["support_contact_force_w"] = {"slot1": [0, 0, 0.147]}
    assert hold(task, state, duration=0.1) == TaskStatus.RUNNING
    ball["support_contact_n"] = {}
    ball["support_contact_force_w"] = {}
    assert sample(task, state, 31.105) == TaskStatus.RUNNING
    ball["support_contact_n"] = {"slot1": 0.147}
    ball["support_contact_force_w"] = {"slot1": [0, 0, 0.147]}
    assert hold(task, state, start=31.11, duration=0.1) == TaskStatus.RUNNING
    assert sample(task, state, 31.27) == TaskStatus.FAILURE


def test_failure_dwell_does_not_carry_from_bin_to_table():
    task, state = episode()
    ball = state["entities"]["ball"]
    at_local(state, (0, 0, 0.0184), slot=1)
    ball["support_contact_n"] = {"slot1": 0.147}
    ball["support_contact_force_w"] = {"slot1": [0, 0, 0.147]}
    assert hold(task, state, duration=0.1) == TaskStatus.RUNNING
    ball["position"] = [0, 0, 0.814]
    ball["support_contact_n"] = {"table_support": 0.147}
    ball["support_contact_force_w"] = {"table_support": [0, 0, 0.147]}
    assert hold(task, state, start=31.105, duration=0.1) == TaskStatus.RUNNING
    assert sample(task, state, 31.265) == TaskStatus.FAILURE
    assert task.terminal.reason == "missed_route"


def test_support_dropout_restarts_final_support_segment_but_preserves_residence():
    task, state = episode()
    ball = state["entities"]["ball"]
    assert hold(task, state, duration=0.49) == TaskStatus.RUNNING
    ball["support_contact_n"] = {"slot0": 0.0}
    ball["support_contact_force_w"] = {"slot0": [0, 0, 0]}
    assert sample(task, state, 31.495) == TaskStatus.RUNNING
    ball["support_contact_n"] = {"slot0": 0.147}
    ball["support_contact_force_w"] = {"slot0": [0, 0, 0.147]}
    assert sample(task, state, 31.5) == TaskStatus.RUNNING
    assert sample(task, state, 31.595) == TaskStatus.RUNNING
    assert sample(task, state, 31.605) == TaskStatus.SUCCESS


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
@pytest.mark.parametrize("field", ["support_contact_n", "contact_force_n"])
def test_invalid_contact_sensor_values_cannot_score(value, field):
    task, state = episode()
    key = "slot0" if field == "support_contact_n" else "robot_n"
    state["entities"]["ball"][field][key] = value
    assert hold(task, state) != TaskStatus.SUCCESS


def test_missing_whole_robot_measurement_is_not_proof_of_release():
    task, state = episode()
    del state["entities"]["ball"]["contact_force_n"]["robot_n"]
    assert hold(task, state) != TaskStatus.SUCCESS


def test_missing_support_direction_is_not_upward_evidence():
    task, state = episode()
    state["entities"]["ball"]["support_contact_force_w"] = {}
    assert hold(task, state) != TaskStatus.SUCCESS


@pytest.mark.parametrize("axis,sign", [(0, -1), (0, 1), (1, -1), (1, 1)])
def test_ball_resting_at_table_edge_is_confirmed_missed_route(axis, sign):
    """A sphere's contact point is below its center, not its outside envelope.

    COM 2 mm inside a horizontal tabletop is a valid resting contact even
    though the 14 mm sphere extends over its edge.
    """
    task, state = episode()
    ball = state["entities"]["ball"]
    table = state["entities"]["table_support"]
    ball["position"] = [0, 0, table["floor_z"] + 0.014]
    ball["position"][axis] = sign * (table["half_size"][axis] - 0.002)
    ball["support_contact_n"] = {"table_support": 0.147}
    ball["support_contact_force_w"] = {"table_support": [0, 0, 0.147]}
    assert hold(task, state, duration=0.2) == TaskStatus.FAILURE
    assert task.terminal.reason == "missed_route"
