"""Scripted physics observations exercise the production composite predicates."""

from itertools import product
from math import cos, pi, sin
from types import SimpleNamespace as NS

import numpy as np
import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.track_pack import TrackPackTask, _RecoveryTrack


def body(pos, support=None):
    return dict(
        position=list(pos),
        velocity=[0, 0, 0],
        angular_velocity=[0, 0, 0],
        rotation=np.eye(3).tolist(),
        half_size=[0.01] * 3,
        grasped=False,
        contact_force_n={"robot_n": 0},
        support_contact_n={support: 100} if support else {},
        support_contact_force_w={support: [0, 0, 100]} if support else {},
    )


def scene(count=3):
    task = object.__new__(TrackPackTask)
    task.config = OmegaConf.create(
        dict(
            required_dwell_s=2.0,
            packing_dwell_s=0.2,
            shipping_y_m=0.25,
            closed_angle_tolerance_rad=0.175,
            closed_rate_tolerance_rad_s=0.08,
            belt_speed_m_s=0.004,
        )
    )
    task.cargo_ids = tuple(f"high{i}" for i in range(count))
    task.parts = {
        "base": NS(parameters={"interior_half_size": [0.12, 0.09, 0.1], "support_height_m": 0.005}),
        **{n: NS(parameters={}) for n in task.cargo_ids},
    }
    task.tray = NS(parameters={"interior_half_size": [0.16, 0.13, 0.03], "support_height_m": 0.02})
    task.mass_kg = 1
    task.packing = True
    task.corners = {"base": list(product([-0.12, 0.12], [-0.09, 0.09], [0, 0.005]))}
    task.hinges = {}
    for name in ("east", "west", "north", "south"):
        task.hinges[name] = NS(measure=lambda base, panel: (panel["angle"], 0, (1, 0, 0)))
        task.corners[name] = [(0, 0, 0)]
        task.parts[name] = NS(
            parameters=dict(
                parts=[{"position": [0, 0, 0]}],
                mass_kg=0.01,
                hinge_friction_nm=0.01,
                hinge_inertia_kg_m2=0.01,
                hinge_damping_nm_s=0.01,
            )
        )
    task.cargo_corners = {
        n: np.array(list(product([-0.01, 0.01], repeat=3))) for n in task.cargo_ids
    }
    task.cargo_bounds = {}
    task.since = None
    task._reset_packing_score()
    task._reset_composite()
    track = object.__new__(_RecoveryTrack)
    track.config = OmegaConf.create(
        dict(
            center_xy_m=[-0.46, -0.49],
            track_radius_m=0.2,
            drive_speed_m_s=0.013,
            drive_force_limit_n=0.25,
            required_laps=1,
            required_dwell_s=0.5,
        )
    )
    track.reset_state()
    track.since = None
    track.carton = task
    track.obstacle_ids = (*task.cargo_ids, "low")
    track.remove_ids = task.cargo_ids
    track.low_ids = ("low",)
    track.origins = {"low": [-0.46, -0.29, 0.82]}
    task.track = track
    entities = {
        "base": body([0, 0.2, 0.82], "tray"),
        "tray": dict(body([0, 0.2, 0.8]), floor_z=0.82),
        "low": body([-0.46, -0.29, 0.82], "track"),
        "track": dict(body([-0.46, -0.49, 0.81]), floor_z=0.81),
        "cart": body([-0.26, -0.49, 0.83]),
    }
    for i, name in enumerate(task.cargo_ids):
        entities[name] = body([-0.06 + 0.04 * i, 0.2, 0.845])
    for name in task.hinges:
        entities[name] = dict(body([0, 0.2, 0.9]), angle=0.0)
    for i in range(4):
        entities[f"wheel{i}"] = body([-0.26, -0.49, 0.82], "track")
    return task, dict(sim_time_s=0.0, entities=entities)


def observe(task, state, now):
    state["sim_time_s"] = now
    # Production track and carton updates run on every supplied physical sample.
    task.update(state, 0.005)
    return task.evaluate(state)


def move_shipment(task, state, delta):
    for name in ("tray", *task.corners, *task.cargo_ids):
        state["entities"][name]["position"][1] += delta


@pytest.mark.parametrize("count", [3, 4])
@pytest.mark.parametrize("first", ["shipment", "patrol"])
def test_both_completion_orders(count, first):
    task, state = scene(count)
    if first == "patrol":
        task.track.travel = 2 * pi
        state["entities"]["east"]["angle"] = 0.7
    observe(task, state, 0)
    result = observe(task, state, 0.21)
    assert result.metrics["score_packed"] == 40
    if first == "shipment":
        observe(task, state, 2.01)
        assert task.shipment_complete and not task.track_complete
        move_shipment(task, state, 0.06)
        assert observe(task, state, 3).status == TaskStatus.RUNNING
        task.track.travel = 2 * pi
        observe(task, state, 3.1)
        result = observe(task, state, 3.61)
    else:
        observe(task, state, 0.51)
        assert task.track_complete and not task.shipment_complete
        state["entities"]["east"]["angle"] = 0
        observe(task, state, 1)
        result = observe(task, state, 3.01)
    assert (result.status, result.score) == (TaskStatus.SUCCESS, 100)
    assert sum(v for k, v in result.metrics.items() if k.startswith("score_")) == 100


def test_starting_shipment_before_line_is_not_completing_it_on_time():
    task, state = scene()
    observe(task, state, 0)
    observe(task, state, 0.21)
    move_shipment(task, state, 0.06)
    result = observe(task, state, 1)
    assert result.reason == "missed_carton_shipment"
    assert result.metrics["score_packed"] == 40 and not task.shipment_complete


@pytest.mark.parametrize("fault", ["cargo", "flap", "support", "wheel", "low"])
def test_shipment_history_does_not_mask_current_failure(fault):
    task, state = scene()
    observe(task, state, 0)
    observe(task, state, 0.21)
    observe(task, state, 2.01)
    assert task.shipment_complete
    move_shipment(task, state, 0.06)
    task.track.travel = 2 * pi
    if fault == "cargo":
        state["entities"]["high0"]["position"][0] = 0.3
    elif fault == "flap":
        state["entities"]["east"]["angle"] = 0.7
    elif fault == "support":
        state["entities"]["base"]["support_contact_n"] = {}
    elif fault == "wheel":
        for i in (0, 2):
            state["entities"][f"wheel{i}"]["support_contact_n"] = {}
    else:
        state["entities"]["low"]["support_contact_n"] = {}
    observe(task, state, 3)
    result = observe(task, state, 4)
    assert result.status == TaskStatus.RUNNING
    assert result.metrics["score_shipped"] == 10 and result.score < 100


def test_patrol_success_does_not_mask_low_part_removed_later():
    task, state = scene()
    task.track.travel = 2 * pi
    state["entities"]["east"]["angle"] = 0.7
    observe(task, state, 0)
    observe(task, state, 0.51)
    assert task.track_complete
    state["entities"]["low"]["support_contact_n"] = {"base": 1}
    state["entities"]["east"]["angle"] = 0
    observe(task, state, 1)
    assert observe(task, state, 3.01).status == TaskStatus.RUNNING


def test_low_obstacles_may_move_beyond_eight_mm_while_supported():
    task, state = scene()
    state["entities"]["low"]["position"] = [-0.46, -0.69, 0.82]
    task.track.travel = 2 * pi
    observe(task, state, 0)
    observe(task, state, 0.21)
    assert observe(task, state, 2.01).status == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "fault", ["nan", "missing_cargo_force", "missing_box_force", "held", "replacement"]
)
def test_invalid_or_replaced_cargo_never_completes(fault):
    task, state = scene()
    task.track.travel = 2 * pi
    cargo = state["entities"]["high0"]
    if fault == "nan":
        cargo["position"][0] = float("nan")
    elif fault == "missing_cargo_force":
        del cargo["contact_force_n"]
    elif fault == "missing_box_force":
        del state["entities"]["base"]["contact_force_n"]
    elif fault == "held":
        cargo["grasped"] = True
    else:
        cargo["position"][0] = -0.5
        state["entities"]["replacement"] = body([0, 0.2, 0.845])
    observe(task, state, 0)
    observe(task, state, 0.21)
    result = observe(task, state, 2.01)
    assert result.status != TaskStatus.SUCCESS and result.score < 100


def test_noncentral_cargo_fully_inside_can_succeed():
    task, state = scene()
    state["entities"]["high0"]["position"][0] = -0.105
    task.track.travel = 2 * pi
    observe(task, state, 0)
    observe(task, state, 0.21)
    assert observe(task, state, 2.01).status == TaskStatus.SUCCESS


def test_supported_travel_starts_before_packing_and_is_shared_with_success():
    task, state = scene()
    # Keep a high obstacle out of the carton while the train progresses.
    state["entities"]["high0"]["position"][0] = -0.5
    track = task.track
    for i in range(170):
        theta = i * 0.04
        state["entities"]["cart"]["position"] = [
            -0.46 + 0.2 * cos(theta),
            -0.49 + 0.2 * sin(theta),
            0.83,
        ]
        observe(task, state, i * 0.005)
    assert track.travel > 2 * pi
    assert not track.recovery_complete
    state["entities"]["high0"]["position"][0] = -0.06
    observe(task, state, 1)
    observe(task, state, 1.21)
    assert observe(task, state, 3.01).status == TaskStatus.SUCCESS


def test_airborne_travel_does_not_count_for_score_or_success():
    task, state = scene()
    for i in range(4):
        state["entities"][f"wheel{i}"]["support_contact_n"] = {}
    for i in range(170):
        theta = i * 0.04
        state["entities"]["cart"]["position"] = [
            -0.46 + 0.2 * cos(theta),
            -0.49 + 0.2 * sin(theta),
            0.9,
        ]
        result = observe(task, state, i * 0.005)
    assert task.track.travel == 0 and result.metrics["score_patrol"] == 0
    for i in range(4):
        state["entities"][f"wheel{i}"]["support_contact_n"] = {"track": 1}
    assert observe(task, state, 3.0).status == TaskStatus.RUNNING


def test_reset_drops_both_completion_events_and_earned_scores():
    task, state = scene()
    observe(task, state, 0)
    observe(task, state, 0.21)
    observe(task, state, 2.01)
    assert task.shipment_complete
    task._reset_packing_score()
    task._reset_composite()
    task.track.reset_state()
    assert not task.shipment_complete and not task.track_complete
    assert not task.credited_cargo and task._patrol_points == 0
    assert sum(task.subtask_scores().values()) == 0


@pytest.mark.parametrize("bad_force", [float("inf"), float("nan")])
@pytest.mark.parametrize("support", ["wheel0", "low"])
def test_nonfinite_support_does_not_confirm_patrol(bad_force, support):
    task, state = scene()
    task.track.travel = 2 * pi
    state["entities"][support]["support_contact_n"]["track"] = bad_force
    for now in (0, 0.21, 2.01):
        result = observe(task, state, now)
        assert result.status != TaskStatus.SUCCESS
    assert not task.track_complete


def test_public_scores_and_state_fields_match_composite_result():
    task, state = scene()
    task.track.travel = 2 * pi
    for now in (0, 0.21, 2.01):
        result = observe(task, state, now)
        scores = task.subtask_scores()
        assert sum(scores.values()) == result.score
        assert all(result.metrics[f"score_{key}"] == value for key, value in scores.items())
    fields = task.state_fields()
    assert fields["track_complete"] and fields["shipment_complete"]
    assert fields["shipping_progress"]["success_achieved"]


def test_contact_gap_guard_uses_cargo_velocity_relative_to_carton():
    task, state = scene()
    for name in (*task.cargo_ids, *task.corners, "tray"):
        state["entities"][name]["velocity"] = [0, 0.04, 0]
    assert task.track.placement_intact(state)
    state["entities"]["high0"]["velocity"] = [0.1, 0.04, 0]
    assert not task.track.placement_intact(state)


def test_failure_frame_cannot_newly_award_low_obstacle_points():
    task, state = scene()
    state["entities"]["low"]["grasped"] = True
    observe(task, state, 0)
    result = observe(task, state, 0.21)
    assert result.metrics["score_packed"] == 40
    assert result.metrics["score_low_safe"] == 0
    state["entities"]["low"]["grasped"] = False
    state["entities"]["cart"]["support_contact_n"] = {"high0": 1}
    result = observe(task, state, 0.3)
    assert result.status == TaskStatus.FAILURE
    assert result.metrics["score_low_safe"] == 0
    assert result.metrics["score_packed"] == 40


@pytest.mark.parametrize("part", ["cart", "wheel0", "wheel1", "wheel2", "wheel3"])
def test_background_prop_collision_fails_without_becoming_cargo(part):
    task, state = scene()
    original = task.cargo_ids
    task.track.background_collision_ids = ("background_clutter_0",)
    observe(task, state, 0)
    observe(task, state, 0.21)
    state["entities"][part]["support_contact_n"]["background_clutter_0"] = 0.03
    result = observe(task, state, 0.3)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "train_hit_obstacle"
    assert result.metrics["score_packed"] == 40
    assert task.cargo_ids == original
    assert "background_clutter_0" not in task.track.obstacle_ids
