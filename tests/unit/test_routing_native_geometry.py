"""Native corner snapshots replayed through the production routing evaluator.

Source: native-20261123/route-distill/run-v2/results.json, final t=6 s
frames, converted into receiver-local coordinates. These tests hold each
measured snapshot for a scripted dwell; they are NOT complete native rollouts.
The sixth snapshot has negative measured upward force. Its real collider
contact is valid landing evidence even when that force cannot prove support.
Robot-free native fixture establishes robot_n=0 by scene construction.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from rbench.env.scene.assets import asset_root
from rbench.task.base import TaskStatus
from rbench.task.registry import task_config_path
from tests.unit.test_routing_retention import actual_press_episode, run_interval, support, tick
from tests.unit.test_routing_scoring_stress import at_local

NATIVE_CORNERS = {
    "inside_corner": {
        "position": [0.075442128, 0.058517265, 0.01766969],
        "rotation": [
            [-0.217162296, -0.868892449, 0.444821852],
            [0.881522935, 0.021146921, 0.471667417],
            [-0.419234876, 0.494549037, 0.761356307],
        ],
        "velocity": [5.8388e-05, -6.34e-07, 7.546e-06],
        "spin": [-0.000229732, -0.000209951, 0.001574567],
        "force": [-0.00763888, 0.007927087, 0.142350391],
    },
    "corner_border": {
        "position": [0.075442068, 0.058517551, 0.01766963],
        "rotation": [
            [-0.076945395, -0.991674983, 0.103247929],
            [0.996514938, -0.073146512, 0.040094456],
            [-0.032208443, 0.105973188, 0.993847222],
        ],
        "velocity": [2.5116e-05, 8.6874e-05, -9.509e-06],
        "spin": [0.001438265, -0.00128955, -0.001611499],
        "force": [-0.009904562, -0.146622926, 0.020498326],
    },
    "corner_pos_neg": {
        "position": [0.075348282, -0.058589831, 0.017533195],
        "rotation": [
            [0.74819114, -0.356317417, 0.559685646],
            [0.538045885, 0.819431716, -0.197581287],
            [-0.388222551, 0.448965074, 0.80480662],
        ],
        "velocity": [6.995e-06, -4.8189e-05, -5.9104e-05],
        "spin": [0.000400891, -0.002070862, 0.001902469],
        "force": [-0.001996705, -0.000445192, 0.157129526],
    },
    "corner_neg_pos": {
        "position": [-0.075239301, 0.058766365, 0.017685246],
        "rotation": [
            [-0.371883141, -0.762176937, -0.5298955],
            [0.805228619, -0.548877506, 0.224366553],
            [-0.461854735, -0.343248882, 0.817844976],
        ],
        "velocity": [-4.44e-07, -5.31e-07, -1.6793e-05],
        "spin": [0.000504124, 0.000950148, -3.8012e-05],
        "force": [0.001262473, 0.001477052, 0.147667676],
    },
    "corner_neg_neg": {
        "position": [-0.075200462, -0.058580566, 0.017599058],
        "rotation": [
            [0.875703825, -0.213402223, -0.433130816],
            [-0.017154905, 0.882715315, -0.469594915],
            [0.482543803, 0.418656382, 0.769336283],
        ],
        "velocity": [1.369e-06, 5.2e-07, -1.106e-06],
        "spin": [-6.8445e-05, 0.000100377, 4.418e-06],
        "force": [-0.001101747, -0.001169008, 0.145855397],
    },
    "yaw90_corner_neg_neg": {
        "position": [-0.075204164, -0.05870285, 0.017598045],
        "rotation": [
            [-0.238294238, -0.877780085, -0.415593554],
            [0.87123341, -0.004118474, -0.490851718],
            [0.429148258, -0.479046119, 0.765732744],
        ],
        "velocity": [3.807e-06, -5.179e-06, -9.21e-07],
        "spin": [0.000171647, 0.000110337, -0.000354591],
        "force": [0.145302266, -0.004170153, -0.006234157],
    },
}


def native_episode(name="inside_corner", *, yaw=0):
    task, state = actual_press_episode(yaw=yaw)
    pytest.importorskip("pxr.Usd", reason="native mesh replay requires offline USD")
    config = OmegaConf.load(task_config_path("W-U12")).parameters
    mesh = Path(config.reception.collision_mesh)
    if not mesh.is_absolute():
        mesh = asset_root() / mesh
    if not mesh.is_file():
        pytest.skip("native routing receiver asset is not downloaded")
    task.config.reception = deepcopy(config.reception)
    task.config.capture = deepcopy(config.capture)
    sample = NATIVE_CORNERS[name]
    ball = state["entities"]["ball"]
    target = state["entities"]["slot0"]
    frame = np.asarray(target["rotation"])
    at_local(state, sample["position"])
    ball["rotation"] = (frame @ np.asarray(sample["rotation"])).tolist()
    ball["velocity"] = (frame @ sample["velocity"]).tolist()
    ball["angular_velocity"] = (frame @ sample["spin"]).tolist()
    force = frame @ sample["force"]
    ball["support_contact_n"] = {"slot0": float(np.linalg.norm(force))}
    ball["support_contact_force_w"] = {"slot0": force.tolist()}
    return task, state


@pytest.mark.parametrize("name", NATIVE_CORNERS)
@pytest.mark.parametrize("yaw", [0, -np.pi / 2, 0.63])
def test_native_corner_geometry_is_inside_sloped_receiver(name, yaw):
    task, state = native_episode(name, yaw=yaw)
    checks = task._receiver_checks(state["entities"]["ball"], state["entities"]["slot0"], "slot0")
    assert checks["inside"], checks
    assert task.reception["contact_tolerance_m"] == pytest.approx(0.001)


@pytest.mark.parametrize("name", list(NATIVE_CORNERS)[:-1])
@pytest.mark.parametrize("yaw", [0, -np.pi / 2, 0.63])
def test_supported_native_corner_snapshot_completes_after_dwell(name, yaw):
    task, state = native_episode(name, yaw=yaw)
    assert run_interval(task, state, 0, 0.495).status == TaskStatus.RUNNING
    assert run_interval(task, state, 0.5, 0.605).status == TaskStatus.SUCCESS


def test_native_edge_snapshot_captures_despite_negative_measured_upward_force():
    task, state = native_episode("yaw90_corner_neg_neg", yaw=-np.pi / 2)
    result = run_interval(task, state, 0, 0.6)
    assert result.status == TaskStatus.SUCCESS
    assert result.metrics["slot0_surface_contact"] == 1
    assert result.metrics["slot0_supported"] == 0


@pytest.mark.parametrize(
    "offset", [(0.1, 0, 0.0184), (-0.1, 0, 0.0184), (0, 0.085, 0.0184), (0, -0.085, 0.0184)]
)
@pytest.mark.parametrize("yaw", [0, 0.63])
def test_ball_crossing_actual_wall_cannot_complete_with_contact(offset, yaw):
    task, state = native_episode(yaw=yaw)
    at_local(state, offset)
    assert run_interval(task, state, 0, 0.8).status == TaskStatus.RUNNING


def test_short_contact_loss_in_native_corner_needs_new_final_support_interval():
    task, state = native_episode()
    original = deepcopy(state["entities"]["ball"])
    assert run_interval(task, state, 0, 0.48).status == TaskStatus.RUNNING
    # Scripted in-bin flight away from walls, not a recorded bounce trajectory.
    support(state, 0)
    at_local(state, [0, 0, 0.025])
    assert run_interval(task, state, 0.485, 0.53).status == TaskStatus.RUNNING
    state["entities"]["ball"] = original
    assert run_interval(task, state, 0.535, 0.63).status == TaskStatus.RUNNING
    assert tick(task, state, 0.64).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("field", ["position", "rotation", "velocity", "robot_n", "support_vector"])
def test_invalid_corner_observation_cannot_complete_and_restarts_residence(field):
    task, state = native_episode()
    assert run_interval(task, state, 0, 0.48).status == TaskStatus.RUNNING
    ball = state["entities"]["ball"]
    clean = deepcopy(ball)
    if field == "rotation":
        ball[field][0][0] = float("nan")
    elif field in ("position", "velocity"):
        ball[field][0] = float("nan")
    elif field == "robot_n":
        del ball["contact_force_n"]["robot_n"]
    else:
        del ball["support_contact_force_w"]
    assert tick(task, state, 0.485).status == TaskStatus.RUNNING
    state["entities"]["ball"] = clean
    assert run_interval(task, state, 0.49, 0.98).status == TaskStatus.RUNNING
    assert run_interval(task, state, 0.985, 1.005).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("force", [0, -0.15])
def test_native_collider_contact_replaces_unreliable_upward_force(force):
    task, state = native_episode()
    ball = state["entities"]["ball"]
    ball["support_contact_n"] = {"slot0": abs(force)}
    ball["support_contact_force_w"] = {"slot0": [0, 0, force]}
    assert run_interval(task, state, 0, 0.6).status == TaskStatus.SUCCESS


def synthetic_cavity():
    """Ten analytic triangles: floor and four outward-sloping finite walls."""
    from rbench.task.shared.cavity import SphereCavity

    # x walls satisfy |x| - z / 2 = .1; y walls satisfy |y| - z / 2 = .08.
    lower = [(-0.1, -0.08, 0), (0.1, -0.08, 0), (0.1, 0.08, 0), (-0.1, 0.08, 0)]
    upper = [
        (-0.111, -0.091, 0.022),
        (0.111, -0.091, 0.022),
        (0.111, 0.091, 0.022),
        (-0.111, 0.091, 0.022),
    ]
    quads = [lower]
    for i in range(4):
        j = (i + 1) % 4
        quads.append([lower[i], lower[j], upper[j], upper[i]])
    triangles = [triangle for a, b, c, d in quads for triangle in [(a, b, c), (a, c, d)]]
    return SphereCavity(np.asarray(triangles), radius=0.014, tolerance=0.001)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("axis,half", [(0, 0.1), (1, 0.08)])
@pytest.mark.parametrize("penetration", [0.0009, 0.0011])
def test_triangle_wall_distance_preserves_one_mm_tolerance(sign, axis, half, penetration):
    cavity = synthetic_cavity()
    # The closest sphere-wall point is below the rim and above the floor.
    # The analytic perpendicular distance to x-z/2=half is
    # (half + z/2 - x) / sqrt(1.25), independent of triangle subdivision.
    center = [0, 0, 0.014]
    center[axis] = sign * (half + 0.007 - (0.014 - penetration) * np.sqrt(1.25))
    margin = cavity.margin(center, floor_m=0, rim_m=0.022)
    assert margin == pytest.approx(-penetration, abs=1e-9)


@pytest.mark.parametrize("penetration,accepted", [(0.0009, True), (0.0011, False)])
@pytest.mark.parametrize("yaw", [0, 0.63])
def test_production_capture_uses_triangle_contact_tolerance(penetration, accepted, yaw):
    task, state = actual_press_episode(yaw=yaw)
    task.config.reception.floor_m = 0
    task.config.reception.rim_m = 0.022
    task.config.reception.contact_tolerance_m = 0.001
    task.config.reception.collision_mesh = "analytic-test-fixture"
    task.__dict__["_receiver_cavity"] = synthetic_cavity()
    x = 0.107 - (0.014 - penetration) * np.sqrt(1.25)
    at_local(state, (x, 0, 0.014))
    result = run_interval(task, state, 0, 0.8)
    assert (result.status == TaskStatus.SUCCESS) is accepted


@pytest.mark.parametrize(
    "center", [(0.13, 0, 0.014), (-0.13, 0, 0.014), (0, 0.11, 0.014), (0, -0.11, 0.014)]
)
def test_sphere_outside_wall_is_not_inside_even_when_far_from_surface(center):
    assert synthetic_cavity().margin(center, floor_m=0, rim_m=0.022) < -0.001


@pytest.mark.parametrize("center", [(float("nan"), 0, 0.014), (0, float("inf"), 0.014)])
def test_triangle_cavity_invalid_center_cannot_establish_containment(center):
    assert not synthetic_cavity().margin(center, floor_m=0, rim_m=0.022) >= -0.001


def test_finite_rim_distance_does_not_extend_wall_above_its_mesh():
    # Closest point is the top edge (.111, 0, .022), not the infinite
    # sloped plane. A shallow-bin bounce can have its center above the rim.
    margin = synthetic_cavity().margin((0.105, 0, 0.035), floor_m=0, rim_m=0.022)
    assert margin == pytest.approx(np.hypot(0.006, 0.013) - 0.014, abs=1e-9)
