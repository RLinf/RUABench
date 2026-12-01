"""Scripted boundary states against exact analytic sloped triangles, not rollouts."""

from math import sqrt

import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_routing_native_geometry import synthetic_cavity
from tests.unit.test_routing_retention import actual_press_episode, run_interval, tick
from tests.unit.test_routing_scoring_stress import at_local


def wall_episode(*, yaw=0, target=0, axis=0, sign=1, gap=0, force=0):
    task, state = actual_press_episode(yaw=yaw)
    task.target_branch = -1 if target == 0 else 1
    task.config.reception.floor_m = 0
    task.config.reception.rim_m = 0.022
    task.config.reception.contact_tolerance_m = 0.001
    task.config.reception.collision_mesh = "analytic-test-fixture"
    task.__dict__["_receiver_cavity"] = synthetic_cavity()
    # Tangency to a sloped wall, 7 mm above the flat floor, below the rim.
    center = [0, 0, 0.021]
    center[axis] = sign * ([0.1, 0.08][axis] + 0.5 * center[2] - (0.014 + gap) * sqrt(1.25))
    at_local(state, center, slot=target)
    ball = state["entities"]["ball"]
    ball["support_contact_n"] = {f"slot{target}": abs(force)}
    ball["support_contact_force_w"] = {f"slot{target}": [0, 0, force]}
    return task, state


@pytest.mark.parametrize("yaw", [0, 0.63, -1.5707963267948966])
@pytest.mark.parametrize("target", [0, 1])
@pytest.mark.parametrize("axis,sign", [(0, -1), (0, 1), (1, -1), (1, 1)])
@pytest.mark.parametrize("force", [0, 0.001, -0.006, 0.147])
def test_sloped_wall_capture_does_not_require_upward_force_or_flat_floor(
    yaw, target, axis, sign, force
):
    task, state = wall_episode(yaw=yaw, target=target, axis=axis, sign=sign, force=force)
    assert run_interval(task, state, 0, 0.495).status == TaskStatus.RUNNING
    result = tick(task, state, 0.5)
    assert result.status == TaskStatus.SUCCESS
    assert result.metrics[f"slot{target}_surface_contact"] == 1
    assert result.metrics[f"slot{target}_bottom_error_m"] == pytest.approx(0.007)


@pytest.mark.parametrize(
    "gap,accepted", [(-0.0009, True), (-0.0011, False), (0.0009, True), (0.0011, False)]
)
def test_geometric_contact_uses_existing_one_mm_tolerance(gap, accepted):
    task, state = wall_episode(gap=gap)
    assert (run_interval(task, state, 0, 0.6).status == TaskStatus.SUCCESS) is accepted


def test_containment_margin_is_not_mistaken_for_distance_to_surface():
    task, state = wall_episode()
    at_local(state, [0, 0, 0.025])
    checks = task._receiver_checks(state["entities"]["ball"], state["entities"]["slot0"], "slot0")
    assert checks["inside"]
    assert not checks["surface_contact"]
    assert run_interval(task, state, 0, 0.8).status == TaskStatus.RUNNING


@pytest.mark.parametrize("has_collision_mesh", [True, False])
def test_force_near_nominal_floor_only_counts_without_a_collision_mesh(has_collision_mesh):
    task, state = wall_episode(force=0.147)
    # Within the nominal floor tolerance, but 2 mm above the collider.
    at_local(state, [0, 0, 0.016])
    if not has_collision_mesh:
        del task.config.reception["collision_mesh"]
    checks = task._receiver_checks(state["entities"]["ball"], state["entities"]["slot0"], "slot0")
    assert checks["inside"] and checks["supported"]
    assert not checks["surface_contact"]
    result = run_interval(task, state, 0, 0.6)
    assert result.status == (TaskStatus.RUNNING if has_collision_mesh else TaskStatus.SUCCESS)


def test_outside_wall_cannot_capture_even_with_fabricated_support_force():
    task, state = wall_episode(force=0.147)
    at_local(state, [0.12, 0, 0.021])
    assert run_interval(task, state, 0, 0.8).status == TaskStatus.RUNNING


def test_wrong_receiver_uses_same_weak_force_geometry_evidence():
    task, state = wall_episode(target=1)
    task.target_branch = -1
    assert run_interval(task, state, 0, 0.145).status == TaskStatus.RUNNING
    result = tick(task, state, 0.15)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "wrong_branch"


def test_wall_contact_must_be_continuous_at_completion():
    task, state = wall_episode()
    position = list(state["entities"]["ball"]["position"])
    assert run_interval(task, state, 0, 0.48).status == TaskStatus.RUNNING
    at_local(state, [0, 0, 0.025])
    assert run_interval(task, state, 0.485, 0.6).status == TaskStatus.RUNNING
    state["entities"]["ball"]["position"] = position
    assert run_interval(task, state, 0.605, 0.70).status == TaskStatus.RUNNING
    assert tick(task, state, 0.705).status == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "case",
    [
        "no_press",
        "before_release",
        "grasped",
        "robot_touch",
        "fast_vertical",
        "missing_support",
        "invalid_force",
    ],
)
def test_geometry_does_not_skip_process_release_or_observation_guards(case):
    task, state = wall_episode()
    ball = state["entities"]["ball"]
    start = 31.0
    if case == "no_press":
        task.press_count = 0
    elif case == "before_release":
        start = 29.0
    elif case == "grasped":
        ball["grasped"] = True
    elif case == "robot_touch":
        ball["contact_force_n"]["robot_n"] = 0.3
    elif case == "fast_vertical":
        ball["velocity"][2] = 0.2
    elif case == "missing_support":
        ball["support_contact_n"] = {}
        ball["support_contact_force_w"] = {}
    else:
        ball["support_contact_force_w"]["slot0"][2] = float("nan")
    assert run_interval(task, state, 0, 0.6, start=start).status != TaskStatus.SUCCESS
