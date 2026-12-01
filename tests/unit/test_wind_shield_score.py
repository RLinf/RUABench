from math import nextafter

import pytest
from omegaconf import OmegaConf

from rbench.runner import resolve_episode
from rbench.task.base import TaskStatus
from rbench.task.registry import create_task
from rbench.task.tasks.wind_shield import WindShieldTask, coverage_samples

UP = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


@pytest.fixture
def episode():
    task = WindShieldTask.__new__(WindShieldTask)
    task.config = OmegaConf.create(
        {
            "ball_ids": ["ball0", "ball1"],
            "ball_displacement_limit_m": 0.0,
            "required_dwell_s": 2,
            "wind_start_s": 40,
            "floor_z_m": 1,
            "wind_field": {
                "length_m": 1,
                "spread": 0,
                "speed_m_s": 2,
                "decay_length_m": 1,
                "air_density_kg_m3": 1.2,
                "drag_coefficient": 0.5,
            },
        }
    )
    task.rotor = {"speed_rad_s": 10, "axis": (1, 0, 0), "part_id": "rotor"}
    task.rotor_pivot = (0, 0, 0)
    task.outlet_local = {"position_m": (0, 0, 0), "direction": (1, 0, 0)}
    task.outlet_radius = 0.2
    task.jet_direction = (1, 0, 0)
    task.wind_direction = (1, 0)
    task.shield_ids = ("shield",)
    task.shield_boxes = {"shield": (((-0.005, -0.2, 0), (0.005, 0.2, 0.2)),)}
    task.origins = {"ball0": (0.1, -0.1, 1.01), "ball1": (0.1, 0.1, 1.01)}
    task.since = None
    task.reset_state()
    entities = {
        "table_support": {"floor_z": 1},
        "fan": {"position": (-0.2, 0, 1.01), "rotation": UP},
        "shield": {
            "position": (0, 0, 1),
            "rotation": UP,
            "velocity": (0, 0, 0),
            "support_contact_n": {"table_support": 1},
        },
    }
    for name, position in task.origins.items():
        entities[name] = {
            "position": position,
            "half_size": (0.01, 0.01, 0.01),
            "velocity": (0, 0, 0),
        }
    return task, {"sim_time_s": 0, "entities": entities}


def observe(task, state, now):
    state["sim_time_s"] = now
    task.update(state, 0.005)
    return task.evaluate(state)


def test_screening_before_wind_and_joint_success_after_two_seconds(episode):
    task, state = episode
    assert observe(task, state, 0).score == 30
    assert observe(task, state, 39.999).score == 30
    assert observe(task, state, 40).score == 30
    assert observe(task, state, 41.999).score == 30
    result = observe(task, state, 42)
    assert result.status == TaskStatus.SUCCESS
    assert result.score == 100
    assert result.metrics["score_completion_adjustment"] == 0


@pytest.mark.parametrize(("name", "axis", "time"), [("ball0", 0, 1), ("ball1", 2, 41)])
def test_any_observed_displacement_fails_before_and_after_wind(episode, name, axis, time):
    task, state = episode
    observe(task, state, 0)
    ball = state["entities"][name]
    position = list(ball["position"])
    position[axis] = nextafter(position[axis], float("inf"))
    ball["position"] = position
    result = observe(task, state, time)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "protected_ball_moved"


@pytest.mark.parametrize("time", [1, 41])
@pytest.mark.parametrize(
    "evidence",
    [
        {"grasped": True},
        {"contact_force_n": {"robot_n": 0.001}},
        {"contact_force_n": {"left_finger_n": 0.001}},
        {"contact_force_n": {"robot_n": 0}, "robot_contact_load_n": 0.04},
    ],
)
def test_robot_contact_fails_even_when_balls_stay_in_place(episode, time, evidence):
    task, state = episode
    assert observe(task, state, 0).score == 30
    if time > 40:
        assert observe(task, state, 40).score == 30
    ball = state["entities"]["ball0"]
    ball.update(evidence)
    result = observe(task, state, time)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "protected_ball_manually_held"
    assert result.score == 30
    for key in evidence:
        ball.pop(key)
    assert observe(task, state, time + 1).reason == "protected_ball_manually_held"
    task.reset_state()
    assert observe(task, state, 0).status == TaskStatus.RUNNING


def test_pre_step_robot_force_stops_new_points_even_if_released_by_evaluation(episode):
    task, state = episode
    ball = state["entities"]["ball1"]
    ball["robot_contact_load_n"] = 0.001
    task.update(state, 0.005)
    ball["robot_contact_load_n"] = 0
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "protected_ball_manually_held"
    assert result.score == 0


def test_each_ball_scores_independently_but_success_needs_joint_window(episode):
    task, state = episode
    task.shield_boxes["shield"] = (((-0.005, -0.04, 0), (0.005, 0.04, 0.2)),)
    state["entities"]["shield"]["position"] = (0, -0.1, 1)
    assert observe(task, state, 40).score == 15
    assert observe(task, state, 42).score == 45
    state["entities"]["shield"]["position"] = (0, 0.1, 1)
    assert observe(task, state, 42.1).score == 60
    result = observe(task, state, 44.1)
    assert result.score == 90
    assert result.status == TaskStatus.RUNNING
    task.shield_boxes["shield"] = (((-0.005, -0.2, 0), (0.005, 0.2, 0.2)),)
    state["entities"]["shield"]["position"] = (0, 0, 1)
    observe(task, state, 45)
    assert observe(task, state, 46.999).status == TaskStatus.RUNNING
    assert observe(task, state, 47).status == TaskStatus.SUCCESS


def test_historical_displacement_failure_keeps_prior_credit(episode):
    task, state = episode
    assert observe(task, state, 0).score == 30
    ball = state["entities"]["ball0"]
    starting_position = ball["position"]
    ball["position"] = (0.1001, -0.1, 1.01)
    assert observe(task, state, 1).reason == "protected_ball_moved"
    ball["position"] = starting_position
    result = observe(task, state, 2)
    assert result.status == TaskStatus.FAILURE
    assert result.score == 30


def test_reset_uses_settled_position_before_first_physics_step(episode):
    task, state = episode
    assert observe(task, state, 0).status == TaskStatus.RUNNING
    task.reset_state()
    ball = state["entities"]["ball0"]
    ball["position"] = (0.1, -0.1, 1.009999)
    assert observe(task, state, 0).status == TaskStatus.RUNNING
    task.update(state, 0.005)
    ball["position"] = (0.1, -0.1, 1.01)
    assert task.evaluate(state).reason == "protected_ball_moved"


def test_curved_panel_feet_block_lowest_rays_to_both_balls():
    episode = resolve_episode(
        {"task": "WIND-SHIELD-01", "seed": 1, "asset_combination": "fan_wood"}
    )
    task = create_task("WIND-SHIELD-01", episode.task)
    panel = {"position": (0, 0, 0), "rotation": UP}
    for lateral in (-0.066, 0.066):
        assert all(
            coverage_samples(
                panel, (0.24, lateral, 0.018), task.shield_boxes["shield"], 0.018, (1, 0)
            )
        )


def test_tilted_wind_uses_same_coverage_for_subtasks_and_success(episode):
    task, state = episode
    # At ball height the horizontal rays pass underneath this panel. With the
    # fan tipped down, the upstream rays cross the panel above its lower edge.
    task.shield_boxes["shield"] = (((-0.005, -0.2, 0.04), (0.005, 0.2, 0.2)),)
    diagonal = 0.5**0.5
    state["entities"]["fan"].update(
        position=(-0.2, 0, 1.31),
        rotation=((diagonal, 0, diagonal), (0, 1, 0), (-diagonal, 0, diagonal)),
    )
    assert observe(task, state, 40).score == 30
    result = observe(task, state, 42)
    assert result.status == TaskStatus.SUCCESS
    assert result.score == 100
    assert result.metrics["score_completion_adjustment"] == 0
