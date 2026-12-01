"""Adversarial F-DEV-01 states; these are scorer tests, not physical rollouts.

The compact cup uses the authored 200 ml cup's 24 collision wall boxes and
cylindrical bottom. Dimensions are metres, independently recorded from the asset.
"""

from copy import deepcopy
from math import cos, pi, radians, sin

import numpy as np
import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.registry import task_config_path
from rbench.task.tasks.f_dev_01 import Task

CUP_HALF = (0.0353625590565596, 0.0336786276729139, 0.051813273342944464)
WALL_RADIUS = 0.029984288412874878
FLOOR = 0.809
QUANTITIES = dict(
    flow_ml_s=9.6,
    supply_ml=288.0,
    target_ml=200.0,
    minimum_ml=176.0,
    maximum_ml=208.0,
    overflow_ml=240.0,
    stop_tail_s=0.5,
)


def cup_parts():
    parts = [
        dict(
            name="collision_floor",
            shape="cylinder",
            half_size=[
                WALL_RADIUS,
                WALL_RADIUS,
                0.0011514060742876548,
            ],
            position=[0, 0, -0.05066186726865681],
        )
    ]
    for i in range(24):
        a = i * pi / 12
        parts.append(
            dict(
                name=f"collision_wall_{i}",
                half_size=[0.0025258970754685425, 0.0042000961654826445, 0.05066186726865681],
                position=[WALL_RADIUS * cos(a), WALL_RADIUS * sin(a), 0.0011514060742876548],
                orientation_wxyz=[cos(a / 2), 0, 0, sin(a / 2)],
            )
        )
    return parts


def make_task():
    definition = OmegaConf.load(task_config_path("F-DEV-01"))
    config = OmegaConf.create(OmegaConf.to_container(definition.parameters, resolve=True))
    config.pickup_jitter_m = [0, 0]
    config.timeout_s = 90
    vessel = dict(
        shape="cylinder",
        inner_radius_m=0.027458391337406334,
        floor_m=-0.04951046119436916,
        rim_m=CUP_HALF[2],
        section_area_m2=0.0023686454224761846,
    )
    config.entities = [
        dict(
            entity_id="work0",
            role="movable",
            asset_id="template/compound",
            position=[0, 0, FLOOR + CUP_HALF[2]],
            parameters=dict(
                half_size=list(CUP_HALF),
                parts=cup_parts(),
                liquid_vessel=vessel,
                support_contacts=["home", "station", "dest0"],
                mass_kg=0.3342498438639754,
            ),
        ),
        dict(
            entity_id="dest0",
            role="container",
            asset_id="template/open_box",
            position=[0, 0, 0.801],
            parameters=dict(half_size=[0.1072, 0.1072], support_height_m=0.008),
        ),
        *[
            dict(
                entity_id=name,
                role="static",
                asset_id="template/cuboid",
                position=[0, 0, 0.8],
                parameters={},
            )
            for name in ("home", "station")
        ],
        *[
            dict(
                entity_id=f"button{i}",
                role="mechanism",
                asset_id="template/slider",
                position=[0, 0, 0.9],
                parameters={},
            )
            for i in range(2)
        ],
    ]
    return Task(config)


def rotation(yaw=0, tilt=0):
    a, b = radians(yaw), radians(tilt)
    return np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]]) @ np.array(
        [[cos(b), 0, sin(b)], [0, 1, 0], [-sin(b), 0, cos(b)]]
    )


def state(x=0.0, y=0.0, yaw=0.0, tilt=0.0):
    r = rotation(yaw, tilt)
    return dict(
        sim_time_s=0.0,
        robot={},
        entities={
            "work0": dict(
                position=[x, y, FLOOR + CUP_HALF[2]],
                rotation=r.tolist(),
                half_size=list(CUP_HALF),
                extents=(abs(r) @ CUP_HALF).tolist(),
                velocity=[0, 0, 0],
                angular_velocity=[0, 0, 0],
                grasped=False,
                support_contact_n={"dest0": 3.3},
                support_contact_force_w={"dest0": [0, 0, 3.3]},
                contact_force_n=dict(robot_n=0, left_finger_n=0, right_finger_n=0),
            ),
            "dest0": dict(
                position=[0, 0, 0.801],
                rotation=np.eye(3).tolist(),
                velocity=[0, 0, 0],
                half_size=[0.1072, 0.1072],
                floor_z=FLOOR,
            ),
            "home": dict(position=[0.2, 0, 0.8]),
        },
        rays={"supply": dict(position=[0, 0, 0.8], entity_id=None, part_id=None)},
    )


def model_sample(*, delivered=False, receiver=0, capacity=240.0, presses=()):
    return dict(
        items=[dict(delivered=delivered, p=[0, 0, 0.9], upright=1.0, capacity_ml=capacity)],
        receiver=receiver,
        presses=presses,
    )


def fill_and_stop(task):
    task.model.advance(20.0, model_sample(presses=[0]))
    task.model.advance(0.5, model_sample(presses=[1]))
    assert task.model.items[0]["volume"] == pytest.approx(194.4)


def settled_result(task, sample):
    sample = deepcopy(sample)
    task.evaluate(sample)
    sample["sim_time_s"] += 0.6
    return task.evaluate(sample)


@pytest.mark.parametrize("yaw", range(0, 360, 30))
@pytest.mark.parametrize("xy", [(0, 0), (0.060, 0), (0.060, -0.060)])
def test_upright_cup_inside_rim_is_yaw_invariant(yaw, xy):
    task = make_task()
    fill_and_stop(task)
    assert settled_result(task, state(*xy, yaw=yaw)).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("xy", [(0.074, 0), (-0.074, 0), (0, 0.074), (0, -0.074)])
def test_cup_overlapping_inner_wall_is_not_delivered(xy):
    task = make_task()
    fill_and_stop(task)
    assert settled_result(task, state(*xy)).status != TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "forces",
    [
        dict(robot_n=3.2, left_finger_n=0, right_finger_n=0),
        dict(robot_n=3.2, hand_max_n=3.2, by_link_n={"palm": 3.2}),
        dict(robot_n=0.2, left_finger_n=0.2, right_finger_n=0),
    ],
)
def test_hand_supported_cup_does_not_count_as_released(forces):
    task = make_task()
    fill_and_stop(task)
    sample = state()
    sample["entities"]["work0"].update(
        contact_force_n=forces,
        support_contact_n={"dest0": 0.011},
        support_contact_force_w={"dest0": [0, 0, 0.011]},
    )
    assert settled_result(task, sample).status != TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "field,value", [("grasped", True), ("angular_velocity", [0, 0, 2]), ("velocity", [0.2, 0, 0])]
)
def test_unreleased_or_unstable_cup_does_not_finish(field, value):
    task = make_task()
    fill_and_stop(task)
    sample = state()
    sample["entities"]["work0"][field] = value
    assert settled_result(task, sample).status != TaskStatus.SUCCESS


def test_side_contact_is_not_upward_support():
    task = make_task()
    fill_and_stop(task)
    sample = state()
    sample["entities"]["work0"]["support_contact_force_w"]["dest0"] = [3.3, 0, 0]
    assert settled_result(task, sample).status != TaskStatus.SUCCESS


@pytest.mark.parametrize("height", [0.03, -0.03])
def test_floating_or_embedded_cup_does_not_finish(height):
    task = make_task()
    fill_and_stop(task)
    sample = state()
    sample["entities"]["work0"]["position"][2] += height
    assert settled_result(task, sample).status != TaskStatus.SUCCESS


def test_empty_cup_temporarily_on_tray_can_be_refilled():
    task = make_task()
    sample = state()
    first = task.evaluate(sample)
    assert first.status == TaskStatus.RUNNING
    assert not task.model.failure
    fill_and_stop(task)
    assert settled_result(task, sample).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("volume", [176 - 1e-9, 176, 208, 208 + 1e-9])
def test_volume_boundary_accepts_only_roundoff(volume):
    task = make_task()
    fill_and_stop(task)
    task.model.items[0]["volume"] = volume
    assert settled_result(task, state()).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("volume", [175.9, 208.1])
def test_material_fill_error_is_not_success(volume):
    task = make_task()
    fill_and_stop(task)
    task.model.items[0]["volume"] = volume
    assert settled_result(task, state()).status != TaskStatus.SUCCESS


@pytest.mark.parametrize("updates", [dict(valid_stop=False), dict(on=True), dict(flow=0.2)])
def test_stop_and_tail_requirements_survive_geometry_fix(updates):
    task = make_task()
    fill_and_stop(task)
    for key, value in updates.items():
        setattr(task.model, key, value)
    assert settled_result(task, state()).status != TaskStatus.SUCCESS


def test_no_success_before_dwell():
    task = make_task()
    fill_and_stop(task)
    sample = state()
    assert task.evaluate(sample).status == TaskStatus.RUNNING
    sample["sim_time_s"] = 0.49
    assert task.evaluate(sample).status == TaskStatus.RUNNING


def test_real_spill_remains_terminal():
    task = make_task()
    fill_and_stop(task)
    task.model.advance(0.005, model_sample(receiver=-1, capacity=190.0))
    result = task.evaluate(state())
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "spilled"


def test_real_overflow_remains_terminal():
    task = make_task()
    task.model.advance(25.1, model_sample(presses=[0]))
    result = task.evaluate(state())
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "overflow"


def test_capacity_roundoff_is_not_irreversible_spill():
    task = make_task()
    fill_and_stop(task)
    task.model.advance(0.005, model_sample(receiver=-1, capacity=194.4 - 1.1e-8))
    assert not task.model.failure
    assert settled_result(task, state()).status == TaskStatus.SUCCESS


def collision_vertices():
    """Independent dense surface sample, never uses scorer extent helpers."""
    points = []
    for part in cup_parts():
        half = part["half_size"]
        w, _, _, z = part.get("orientation_wxyz", [1, 0, 0, 0])
        r = np.array([[1 - 2 * z * z, -2 * z * w, 0], [2 * z * w, 1 - 2 * z * z, 0], [0, 0, 1]])
        if part.get("shape") == "cylinder":
            local = [
                [half[0] * cos(a), half[0] * sin(a), height]
                for a in np.linspace(0, 2 * pi, 721)
                for height in (-half[2], half[2])
            ]
        else:
            from itertools import product

            local = list(product(*[(-h, h) for h in half]))
        points.extend((np.asarray(local) @ r.T + part["position"]).tolist())
    return np.asarray(points)


@pytest.mark.parametrize("yaw", [0, 45, 90, 135])
@pytest.mark.parametrize("tilt", [3, 8])
def test_small_tilt_on_real_collision_floor_is_accepted(yaw, tilt):
    task = make_task()
    fill_and_stop(task)
    sample = state(0.035, -0.02, yaw=yaw, tilt=tilt)
    vertices = collision_vertices() @ rotation(yaw, tilt).T
    sample["entities"]["work0"]["position"][2] = FLOOR - float(vertices[:, 2].min())
    assert settled_result(task, sample).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("frame_yaw", [35, 90, 180])
def test_containment_is_evaluated_in_receiver_coordinates(frame_yaw):
    task = make_task()
    fill_and_stop(task)
    sample = state(0.060, -0.040, yaw=45)
    frame = rotation(frame_yaw)
    translation = np.array([0.3, -0.2, 0.4])
    for name in ("work0", "dest0"):
        entity = sample["entities"][name]
        entity["position"] = (frame @ entity["position"] + translation).tolist()
        entity["rotation"] = (frame @ entity["rotation"]).tolist()
    cup = sample["entities"]["work0"]
    cup["extents"] = (abs(np.array(cup["rotation"])) @ CUP_HALF).tolist()
    sample["entities"]["dest0"]["floor_z"] += translation[2]
    assert settled_result(task, sample).status == TaskStatus.SUCCESS


def test_repeated_sub_epsilon_losses_cannot_hide_real_cumulative_spill():
    task = make_task()
    fill_and_stop(task)
    small_loss = 0.6e-6
    current = task.model.items[0]["volume"]
    task.model.advance(0.005, model_sample(receiver=-1, capacity=current - small_loss))
    assert not task.model.failure
    current = task.model.items[0]["volume"]
    task.model.advance(0.005, model_sample(receiver=-1, capacity=current - small_loss))
    assert task.model.failure == "spilled"
    assert task.model.observe()["cup_spill_ml"] == pytest.approx(2 * small_loss)
    assert task.evaluate(state()).status == TaskStatus.FAILURE


def test_missed_stream_diagnostics_are_separate_from_cup_loss():
    task = make_task()
    task.model.advance(5.0, model_sample(receiver=-1, presses=[0]))
    task.model.advance(20.0, model_sample())
    task.model.advance(0.5, model_sample(presses=[1]))
    observation = task.model.observe()
    assert observation["missed_stream_ml"] == pytest.approx(48.0)
    assert observation["cup_spill_ml"] == 0.0
    assert task.model.items[0]["volume"] == pytest.approx(194.4)
    assert settled_result(task, state()).status == TaskStatus.SUCCESS


def test_temporary_contact_gap_requires_resettling_without_latching_failure():
    task = make_task()
    fill_and_stop(task)
    sample = state()
    assert task.evaluate(sample).status == TaskStatus.RUNNING
    sample["sim_time_s"] = 0.49
    assert task.evaluate(sample).status == TaskStatus.RUNNING
    sample["entities"]["work0"]["support_contact_n"]["dest0"] = 0.0
    sample["entities"]["work0"]["support_contact_force_w"]["dest0"] = [0, 0, 0]
    sample["sim_time_s"] = 0.495
    assert task.evaluate(sample).status == TaskStatus.RUNNING
    assert not task.model.failure
    sample["entities"]["work0"]["support_contact_n"]["dest0"] = 3.3
    sample["entities"]["work0"]["support_contact_force_w"]["dest0"] = [0, 0, 3.3]
    sample["sim_time_s"] = 0.5
    assert task.evaluate(sample).status == TaskStatus.RUNNING
    sample["sim_time_s"] = 1.01
    assert task.evaluate(sample).status == TaskStatus.SUCCESS


def test_over_capacity_pose_without_advance_cannot_finish_and_can_be_corrected():
    task = make_task()
    fill_and_stop(task)
    sample = state(tilt=60)
    vertices = collision_vertices() @ rotation(tilt=60).T
    sample["entities"]["work0"]["position"][2] = FLOOR - float(vertices[:, 2].min())
    assert settled_result(task, sample).status != TaskStatus.SUCCESS
    assert not task.model.failure
    # No update has integrated this transient pose yet. Evaluation must reject
    # insufficient current capacity, without inventing historical fluid loss.
    assert task.sample(sample)["items"][0]["capacity_ml"] < task.model.items[0]["volume"]
    corrected = state()
    corrected["sim_time_s"] = 0.7
    assert settled_result(task, corrected).status == TaskStatus.SUCCESS


WALL_AND_CORNER_DIRECTIONS = (
    ("left", (-1, 0)),
    ("right", (1, 0)),
    ("front", (0, -1)),
    ("back", (0, 1)),
    ("left_front", (-1, -1)),
    ("left_back", (-1, 1)),
    ("right_front", (1, -1)),
    ("right_back", (1, 1)),
)


def boundary_location(vertices, direction, overlap_m):
    """Place sampled collision surfaces at the rim, independent of scorer code."""
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    return tuple(
        0.0952 - high[axis] + overlap_m
        if sign > 0
        else -0.0952 - low[axis] - overlap_m
        if sign < 0
        else 0.0
        for axis, sign in enumerate(direction)
    )


@pytest.mark.parametrize("yaw", [0, 7.5, 15, 22.5, 45, 90, 123, 359])
@pytest.mark.parametrize("overlap_m", [0.0, 0.0004, 0.0009])
def test_all_four_walls_and_corners_accept_touching_cup_without_safety_margin(yaw, overlap_m):
    task = make_task()
    fill_and_stop(task)
    vertices = collision_vertices() @ rotation(yaw).T
    for location, direction in WALL_AND_CORNER_DIRECTIONS:
        xy = boundary_location(vertices, direction, overlap_m)
        task.since = None
        result = settled_result(task, state(*xy, yaw=yaw))
        assert result.status == TaskStatus.SUCCESS, (location, yaw, overlap_m, result.metrics)
        assert result.metrics["work0_inside"] == 1.0
        assert result.metrics["work0_margin_m"] == pytest.approx(-overlap_m, abs=1e-9)


@pytest.mark.parametrize("yaw", [0, 7.5, 15, 22.5, 45, 90, 123, 359])
def test_all_four_walls_and_corners_still_reject_clear_rim_overlap(yaw):
    task = make_task()
    fill_and_stop(task)
    vertices = collision_vertices() @ rotation(yaw).T
    for location, direction in WALL_AND_CORNER_DIRECTIONS:
        xy = boundary_location(vertices, direction, 0.003)
        task.since = None
        result = settled_result(task, state(*xy, yaw=yaw))
        assert result.status != TaskStatus.SUCCESS, (location, yaw, result.metrics)
        assert result.metrics["work0_inside"] == 0.0
        assert result.metrics["work0_margin_m"] == pytest.approx(-0.003, abs=1e-9)


@pytest.mark.parametrize("tilt", [20.1, 25, 30, 35])
def test_supported_leaning_cup_with_retained_target_volume_can_finish(tilt):
    task = make_task()
    fill_and_stop(task)
    sample = state(tilt=tilt)
    vertices = collision_vertices() @ rotation(tilt=tilt).T
    sample["entities"]["work0"]["position"] = [
        0.0952 - float(vertices[:, 0].max()),
        0,
        FLOOR - float(vertices[:, 2].min()),
    ]
    measured = task.sample(sample)
    assert measured["items"][0]["capacity_ml"] > 194.4
    task.model.advance(0.1, measured)
    assert task.model.items[0]["volume"] == pytest.approx(194.4)
    assert task.model.cup_spill_ml == 0
    assert not task.model.failure
    assert settled_result(task, sample).status == TaskStatus.SUCCESS


def test_lean_past_actual_liquid_capacity_still_fails_even_after_righting():
    task = make_task()
    fill_and_stop(task)
    sample = state(tilt=36)
    vertices = collision_vertices() @ rotation(tilt=36).T
    sample["entities"]["work0"]["position"][2] = FLOOR - float(vertices[:, 2].min())
    measured = task.sample(sample)
    assert measured["items"][0]["capacity_ml"] < 194.4
    task.model.advance(0.1, measured)
    assert task.model.cup_spill_ml > 1
    assert task.model.failure == "spilled"
    assert settled_result(task, state()).status == TaskStatus.FAILURE


@pytest.mark.parametrize("tilt", [20.1, 25])
def test_stream_through_tilted_opening_to_floor_is_caught(tilt):
    task = make_task()
    vessel = task.vessel_geometry("work0")
    a = radians(tilt)
    local_x = vessel["inner_radius_m"] * 0.85
    local_z = vessel["floor_m"]
    origin = task.config.flow_origin_m
    sample = state(tilt=tilt)
    sample["entities"]["work0"]["position"] = [
        origin[0] - cos(a) * local_x - sin(a) * local_z,
        origin[1],
        0.9,
    ]
    sample["rays"]["supply"] = dict(
        entity_id="work0",
        part_id="collision_floor",
        position=[origin[0], origin[1], 0.9 - sin(a) * local_x + cos(a) * local_z],
    )
    measured = task.sample(sample)
    # Actual ray_enters_cylinder must agree that this vertical stream clears
    # the circular top opening; its bottom point is within the floor disk.
    assert measured["receiver"] == 0
    assert abs(local_x) < vessel["inner_radius_m"]
    measured["presses"] = [0]
    task.model.advance(0.1, measured)
    assert task.model.items[0]["volume"] == pytest.approx(0.96)
    assert task.model.missed_stream_ml == 0
