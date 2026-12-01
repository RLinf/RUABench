from math import cos, radians, sin
from types import SimpleNamespace

import pytest

from rbench.task.tasks.w_u01 import PARK_DWELL_S, PARK_MAX_DRIFT_M, CuttingTask


def make_task():
    task = object.__new__(CuttingTask)
    task.config = SimpleNamespace()
    task.specs = {
        "plate": SimpleNamespace(parameters={"mass_kg": 0.5, "half_size": (0.1, 0.1, 0.043)}),
        "banana_left": SimpleNamespace(parameters={"mass_kg": 0.1476225}),
        "banana_right": SimpleNamespace(parameters={"mass_kg": 0.1476225}),
        "knife": SimpleNamespace(parameters={}),
    }
    task.paths = {name: f"/World/{name}" for name in task.specs}
    task.started = True
    task.board_loaded = task.released = task.cut_complete = False
    task.reset_parking()
    return task


def state(
    time, *, table=5.0, belt=0.0, angle=0.0, x=-0.32, y=0.0, held=False, robot_n=0.0, payload=()
):
    c, s = cos(radians(angle)), sin(radians(angle))
    return {
        "sim_time_s": time,
        "entities": {
            "plate": {
                "position": (x, y, 0.8),
                "velocity": (0, 0, 0),
                "angular_velocity": (0, 0, 0),
                "extents": (0.10, 0.10, 0.04),
                "grasped": held,
                "contact_force_n": {"robot_n": robot_n},
                "rotation": ((1, 0, 0), (0, c, -s), (0, s, c)),
                "support_contact_n": {"table_support": abs(table), "conveyor": abs(belt)},
                "support_contact_force_w": {
                    "table_support": (0.0, 0.0, table),
                    "conveyor": (0.0, 0.0, belt),
                },
            },
            "table_support": {"surface_bounds_w": ((-0.4, -1.75, 0.75), (0.4, 1.75, 0.8))},
            "conveyor": {"surface_bounds_w": ((-0.04, -2.05, 0.80), (0.24, 2.05, 0.84))},
            "conveyor_rail_left": {
                "surface_bounds_w": ((-0.065, -2.05, 0.79), (-0.04, 2.05, 0.86))
            },
            "conveyor_rail_right": {"surface_bounds_w": ((0.24, -2.05, 0.79), (0.265, 2.05, 0.86))},
            **{
                name: {"center_of_mass_w": (x, y, 0.84)} if name in payload else {}
                for name in ("banana_left", "banana_right")
            },
            "knife": {},
        },
    }


def test_parked_bowl_can_overhang_table_when_steadily_supported():
    task = make_task()
    task.update(state(0.0, x=-0.372), 0.005)
    task.update(state(0.495, x=-0.372), 0.005)
    assert not task.plate_parked
    task.update(state(0.5, x=-0.372), 0.005)
    assert task.plate_parked
    assert task.expert_condition("plate_parked", state(0.5), {}, {})
    task.update(state(0.51, table=0.0), 0.005)
    assert task.plate_parked


@pytest.mark.parametrize(
    "bad_inputs",
    [
        {"table": 0.0, "belt": 5.0},
        {"table": 1.0},
        {"table": -5.0},
        {"angle": 3.1},
        {"held": True},
    ],
)
def test_parked_requires_table_support_and_a_released_upright_resting_bowl(bad_inputs):
    task = make_task()
    task.update_parking(state(0.0, **bad_inputs))
    task.update_parking(state(0.5, **bad_inputs))
    assert not task.plate_parked


def test_losing_support_restarts_parking_dwell():
    task = make_task()
    for time, force in [(0.0, 5.0), (0.495, 0.0), (0.5, 5.0), (0.995, 5.0)]:
        task.update(state(time, table=force), 0.005)
        assert not task.plate_parked
    task.update(state(1.0), 0.005)
    assert task.plate_parked


def test_low_drift_survives_and_larger_drift_restarts_dwell():
    task = make_task()
    task.update(state(0.0), 0.005)
    task.update(state(0.49, x=-0.314), 0.005)
    assert not task.plate_parked
    task.update(state(0.5, x=-0.313), 0.005)
    assert not task.plate_parked
    task.update(state(0.995, x=-0.313), 0.005)
    assert task.plate_parked


@pytest.mark.parametrize("delta, expected", [(-0.001, False), (0.0, True), (0.001, True)])
@pytest.mark.parametrize("payload", [(), ("banana_left",), ("banana_left", "banana_right")])
def test_table_must_support_at_least_70_percent_of_current_weight(delta, expected, payload):
    task = make_task()
    limit = 0.70 * (0.5 + len(payload) * 0.1476225) * 9.81
    for time in (0.0, 0.5):
        task.update_parking(state(time, table=limit + delta, payload=payload))
    assert task.plate_parked is expected


def test_short_load_average_filters_contact_jitter_during_dwell():
    task = make_task()
    for step in range(101):
        task.update_parking(state(step * 0.005, table=3.1 if step % 2 == 0 else 4.3))
    assert task.plate_parked


def test_load_shortfall_cannot_be_hidden_by_earlier_high_force():
    task = make_task()
    for step in range(101):
        task.update_parking(state(step * 0.005, table=5.4 if step < 70 else 3.1))
    assert not task.plate_parked


@pytest.mark.parametrize("key, speed", [("velocity", 0.1), ("angular_velocity", 0.8)])
def test_parking_ignores_impact_before_bowl_stops(key, speed):
    task = make_task()
    impact = state(0.0, table=25.0)
    impact["entities"]["plate"][key] = (0.0, 0.0, speed)
    task.update_parking(impact)
    assert not task.parking_load_history
    for time in (0.005, 0.505):
        task.update_parking(state(time, table=3.2))
    assert not task.plate_parked


def test_payload_change_restarts_parking_window():
    task = make_task()
    for time, payload, table in (
        (0.0, ("banana_left", "banana_right"), 7.8),
        (0.49, ("banana_left", "banana_right"), 7.8),
        (0.5, (), 4.9),
        (0.99, (), 4.9),
    ):
        task.update_parking(state(time, table=table, payload=payload))
        assert not task.plate_parked
    task.update_parking(state(1.0, table=4.9))
    assert task.plate_parked


def test_intact_banana_counts_both_halves_even_with_one_bowl_contact():
    task = make_task()
    sample = state(0.0)
    sample["entities"]["banana_left"] = {
        "support_contact_force_w": {"plate": (0, 0, 2.9)},
        "connections": {"cut_seam": True},
    }
    assert task.bowl_payload(sample) == ("banana_left", "banana_right")
    sample["entities"]["banana_left"]["connections"]["cut_seam"] = False
    assert task.bowl_payload(sample) == ("banana_left",)


def test_payload_includes_a_stacked_half_but_ignores_nearby_banana():
    task = make_task()
    sample = state(0.0, payload=("banana_left",))
    sample["entities"]["banana_right"] = {"center_of_mass_w": (-0.30, 0, 0.905)}
    assert task.bowl_payload(sample) == ("banana_left",)
    sample["contact_pairs"] = [("/World/banana_left/collider", "/World/banana_right/collider")]
    assert task.bowl_payload(sample) == ("banana_left", "banana_right")
    sample["entities"]["banana_right"]["center_of_mass_w"] = (-0.22, 0, 0.815)
    assert task.bowl_payload(sample) == ("banana_left",)


@pytest.mark.parametrize("angle, expected", [(2.9, True), (3.0, True), (3.1, False)])
def test_vertical_alignment_boundary(angle, expected):
    assert make_task().parking_pose_valid(state(0.0, angle=angle)) == expected


@pytest.mark.parametrize(
    "x, y, expected",
    [
        (-0.399, 0, True),
        (-0.401, 0, False),
        (-0.066, 0, True),
        (-0.064, 0, False),
        (0.266, 0, True),
        (0.264, 0, False),
        (-0.2, 1.749, True),
        (-0.2, 1.751, False),
    ],
)
def test_bowl_origin_must_be_on_exposed_tabletop(x, y, expected):
    assert make_task().parking_pose_valid(state(0.0, x=x, y=y)) is expected


def test_tilt_restarts_parking_dwell():
    task = make_task()
    for time, angle in ((0.0, 0), (0.495, 3.1), (0.5, 0), (0.995, 0)):
        task.update(state(time, angle=angle), 0.005)
        assert not task.plate_parked
    task.update(state(1.0), 0.005)
    assert task.plate_parked


@pytest.mark.parametrize("force, expected", [(0.009, True), (0.01, False), (0.011, False)])
def test_robot_contact_boundary(force, expected):
    assert make_task().parking_pose_valid(state(0.0, robot_n=force)) == expected


@pytest.mark.parametrize("delta, expected", [(-0.0001, True), (0.0, True), (0.0001, False)])
def test_drift_boundary(delta, expected):
    task = make_task()
    task.update(state(0.0), 0.005)
    task.update(state(PARK_DWELL_S, y=PARK_MAX_DRIFT_M + delta), 0.005)
    assert task.plate_parked == expected


@pytest.mark.parametrize("duration, expected", [(0.495, False), (0.5, True), (0.505, True)])
def test_dwell_boundary(duration, expected):
    task = make_task()
    task.update(state(0.0), 0.005)
    task.update(state(duration), 0.005)
    assert task.plate_parked == expected
