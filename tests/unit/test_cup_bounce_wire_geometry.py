"""Real wire gaps must admit retained balls without admitting wall penetration."""

import json
from math import cos, sin
from pathlib import Path

import numpy as np
import pytest
import yaml

from rbench.task.tasks.cup_bounce import CupBounceTask
from tests.unit.test_cup_bounce_stages import BASKET_FLOOR_PAIR, body, scene

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "rbench/task/config/CUP-BOUNCE-01/task.yaml").read_text())
PARAMETERS = next(e for e in CONFIG["entities"] if e["entity_id"] == "collector")["parameters"]
NATIVE = json.loads((ROOT / "tests/fixtures/cup_bounce_wire_edges.json").read_text())


def prepared():
    task, state = scene()
    task.collector_bounds = PARAMETERS["interior_bounds_xy_m"]
    task.collector_contact_tolerance = PARAMETERS["interior_contact_tolerance_m"]
    task.collector_wire_capsules = task._wire_capsules(PARAMETERS["interior_wire_capsules_m"])
    state["entities"]["collector"] = dict(body([0, 0, 0.8]), floor_z=0.804)
    state["contact_pairs"] = [BASKET_FLOOR_PAIR]
    return task, state


@pytest.mark.parametrize("case", NATIVE["cases"], ids=lambda c: c["name"])
def test_real_native_edge_observations_are_classified_by_wire_geometry(case):
    task, state = prepared()
    ball = body(case["position_m"], "collector")
    ball["half_size"] = [NATIVE["radius_m"]] * 3
    ball["velocity"] = case["velocity_m_s"]
    ball["support_contact_force_w"]["collector"] = case["support_force_w_n"]
    state["entities"]["ball"] = ball
    assert bool(task.ball_collected(state)) is case["expected"]


@pytest.mark.parametrize("yaw", [0, 0.7, 1.57])
@pytest.mark.parametrize(
    "local,expected",
    [
        ([0.08087276265, 0.01696331214, 0.0219999671], True),  # Measured seed 0.
        ([0.081875, 0.01715, 0.022], True),  # Rests between two actual wires.
        ([0.0808, 0.0085, 0.022], True),  # Existing 1 mm contact allowance.
        ([0.0815, 0.0085, 0.022], False),  # Penetrates a wire, although a gap fits.
        ([0.084, 0.01715, 0.022], False),
        ([0.120, 0.01715, 0.022], False),  # Outside branch can be far from every wire.
        ([-0.090, 0, 0.022], True),  # On the floor, inside the low lip.
        ([-0.103, 0, 0.022], False),  # The floor extends outward below the lip.
        ([0, 0, 0.065], False),  # Above the rim still fails the floor check.
    ],
)
def test_local_wire_clearance_and_other_retention_guards(local, expected, yaw):
    task, state = prepared()
    rotation = np.array([[cos(yaw), -sin(yaw), 0], [sin(yaw), cos(yaw), 0], [0, 0, 1]])
    origin = np.array([0.3, -0.2, 0.8])
    state["entities"]["collector"].update(position=origin.tolist(), rotation=rotation.tolist())
    ball = body((origin + rotation @ local).tolist(), "collector")
    ball["half_size"] = [0.018] * 3
    state["entities"]["ball"] = ball
    assert bool(task.ball_collected(state)) is expected


@pytest.mark.parametrize("fault", ["held", "unsupported", "moving"])
def test_legal_gap_does_not_bypass_release_support_or_stability(fault):
    task, state = prepared()
    ball = body([0.081875, 0.01715, 0.822], "collector")
    ball["half_size"] = [0.018] * 3
    state["entities"]["ball"] = ball
    assert task.ball_collected(state)
    if fault == "held":
        ball["grasped"] = True
    elif fault == "unsupported":
        ball["support_contact_force_w"] = {}
    else:
        ball["velocity"] = [0.026, 0, 0]
    assert not task.ball_collected(state)


def test_frozen_rectangular_configuration_keeps_its_original_rule():
    task, state = prepared()
    task.collector_wire_capsules = task._wire_capsules(None)
    ball = body([0.081875, 0.01715, 0.822], "collector")
    ball["half_size"] = [0.018] * 3
    state["entities"]["ball"] = ball
    assert not task.ball_collected(state)


def test_wire_can_support_ball_without_its_own_floor_contact():
    task, state = prepared()
    ball = body([0.081875, 0.01715, 0.822], "collector")
    ball["half_size"] = [0.018] * 3
    state["entities"]["ball"] = ball
    assert task.ball_collected(state)
    ball_shape, floor = BASKET_FLOOR_PAIR
    state["contact_pairs"] = [
        (ball_shape, "/World/Objects/collector/Visual/BasketWire_029/BasketWire_029"),
        ("/World/Objects/reflector/Collision", floor),
    ]
    assert task.ball_collected(state)
    # Another object's floor contact cannot replace the ball's basket contact.
    state["contact_pairs"] = state["contact_pairs"][1:]
    assert not task.ball_collected(state)


@pytest.mark.parametrize(
    "value", [[], [[0] * 7], [[0, 0, 0, 0, 0, 1, -0.1]], [[0, 0, 0, 0, 0, 1, float("nan")]]]
)
def test_invalid_wire_measurement_is_rejected(value):
    with pytest.raises(ValueError, match="collector wires require"):
        CupBounceTask._wire_capsules(value)
