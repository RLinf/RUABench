from math import dist, pi
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import read_write

from rbench.env.scene.objects import _rotation_matrix
from rbench.env.scene.scene_types import BodyWrenchCommand, VisualCommand
from rbench.runner import resolve_episode
from rbench.task.registry import create_task
from rbench.task.tasks.wind_shield import coverage_samples


@pytest.fixture(params=["current", "fan_wood"])
def episode(request):
    cfg = resolve_episode("WIND-SHIELD-01", seed=0, asset_combination=request.param)
    task = create_task("WIND-SHIELD-01", cfg.task)
    task.sample_episode(0)
    entities = {
        e.entity_id: {
            "position": list(e.position),
            "rotation": _rotation_matrix(
                e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
            ),
            "velocity": [0, 0, 0],
            "half_size": e.parameters.get("half_size", [0.1, 0.1, 0.1]),
            "grasped": False,
            "contact_force_n": {},
        }
        for e in task.definitions
    }
    return task, {"sim_time_s": 0, "entities": entities}


def test_fan_is_free_and_startup_only_animates_collision_free_rotor(episode):
    task, state = episode
    fan = next(e for e in task.definitions if e.entity_id == "fan")
    assert fan.role == "movable"
    assert fan.parameters["rigid_properties"]["create_body"]
    assert fan.parameters["mass_kg"] == 1.2
    rotor = next(p for p in fan.parameters["parts"] if p["name"] == task.rotor["part_id"])
    assert not rotor["collision"]
    for time in (task.config.wind_start_s - 0.01, task.config.wind_start_s + 0.3):
        state["sim_time_s"] = time
        commands = task.update(state, 0.005)
        assert all(
            c.entity_id in task.config.ball_ids
            for c in commands
            if isinstance(c, BodyWrenchCommand)
        )
        visual = next(c for c in commands if isinstance(c, VisualCommand))
        assert visual.entity_id == "fan" and visual.part_id == task.rotor["part_id"]
        rotation = _rotation_matrix(visual.orientation_wxyz)
        pivot = task.rotor_pivot
        rotated = [
            sum(rotation[i][j] * pivot[j] for j in range(3)) + visual.translation[i]
            for i in range(3)
        ]
        assert rotated == pytest.approx(pivot, abs=1e-12)


def test_wind_outlet_tracks_translated_rotated_and_tipped_fan(episode):
    task, state = episode
    state["sim_time_s"] = task.config.wind_start_s + 0.2
    task.update(state, 0.005)
    old_outlet = list(task.outlet)
    fan = state["entities"]["fan"]
    fan["position"] = [fan["position"][i] + (0.12, -0.08, 0)[i] for i in range(3)]
    task.update(state, 0.005)
    assert task.outlet == pytest.approx([old_outlet[i] + (0.12, -0.08, 0)[i] for i in range(3)])
    fan["rotation"] = _rotation_matrix((0.5, 0.5, 0.5, 0.5))
    task.update(state, 0.005)
    local = task.outlet_local
    expected = [
        sum(fan["rotation"][i][j] * local["direction"][j] for j in range(3)) for i in range(3)
    ]
    assert task.jet_direction == pytest.approx(expected)
    downwind = [task.outlet[i] + 0.2 * task.jet_direction[i] for i in range(3)]
    upwind = [task.outlet[i] - 0.2 * task.jet_direction[i] for i in range(3)]
    assert dist(task.local_air_velocity(downwind), (0, 0, 0)) > 0
    assert task.local_air_velocity(upwind) == (0, 0, 0)


def test_tipped_outlet_coverage_uses_full_wind_direction():
    shield = {"position": [0, 0, 0], "rotation": _rotation_matrix((1, 0, 0, 0))}
    boxes = [([-0.1, -0.1, 0.15], [0.1, 0.1, 0.17])]
    assert all(coverage_samples(shield, [0, 0, 0], boxes, 0.018, [0, 0, -1]))
    assert not any(coverage_samples(shield, [0, 0, 0], boxes, 0.018, [0, 0, 1]))


def test_source_rotor_hub_stays_fixed_in_usd_animation(episode):
    from rbench.env.scene.assets import apply_instance_physics, bind_reference
    from rbench.env.scene.objects import SceneObject

    Usd = pytest.importorskip("pxr.Usd")
    from pxr import Gf, UsdGeom, UsdPhysics

    task, state = episode
    fan = next(e for e in task.definitions if e.entity_id == "fan")
    source = Usd.Stage.Open(fan.parameters["usd_path"])
    original = source.GetRootLayer().ExportToString()
    stage = Usd.Stage.CreateInMemory()
    bind_reference(stage, "/Fan", fan.parameters["usd_path"], position=fan.position)
    apply_instance_physics(stage, "/Fan", fan.parameters, dynamic=True)
    assert not UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath("/Fan")).GetKinematicEnabledAttr().Get()
    rotor = stage.GetPrimAtPath("/Fan/" + task.rotor["part_id"])
    pivot = Gf.Vec3d(*task.rotor_pivot)
    initial = UsdGeom.XformCache().GetLocalToWorldTransform(rotor).Transform(pivot)
    visual_inputs, previous = {}, {}
    for angle in (0, pi / 2, pi, 3 * pi / 2):
        state["sim_time_s"] = task.config.wind_start_s + angle / task.rotor["speed_rad_s"]
        visual = next(c for c in task.update(state, 0.005) if isinstance(c, VisualCommand))
        previous = SceneObject.update_visual(stage, "/Fan", visual, visual_inputs, previous)
        actual = UsdGeom.XformCache().GetLocalToWorldTransform(rotor).Transform(pivot)
        assert (actual - initial).GetLength() < 1e-6
    assert source.GetRootLayer().ExportToString() == original


def test_protection_rechecks_post_step_fan_pose_before_success(episode):
    task, state = episode
    up = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    task.outlet_local = {"position_m": (0, 0, 0), "direction": (1, 0, 0)}
    task.outlet_radius = 0.2
    with read_write(task.config):
        task.config.wind_field.spread = 0
        task.config.wind_field.length_m = 1
        task.config.required_dwell_s = 2
        task.config.table_bounds_xy_m = [-1, 1, -1, 1]
    task.shield_ids = ("shield",)
    task.shield_boxes = {"shield": (((-0.005, -0.2, 0), (0.005, 0.2, 0.2)),)}
    entities = state["entities"]
    entities["table_support"]["floor_z"] = 1
    entities["fan"].update(position=(-0.2, -0.09999, 1.01), rotation=up)
    entities["shield"].update(
        position=(0, 0, 1), rotation=up, support_contact_n={"table_support": 1}
    )
    for name, y in zip(task.config.ball_ids, (-0.1, 0.1)):
        position = (0.1, y, 1.01)
        task.origins[name] = position
        entities[name].update(position=position, half_size=(0.01, 0.01, 0.01))

    start = task.config.wind_start_s
    state["sim_time_s"] = start
    assert task.evaluate(state).status == "running"
    state["sim_time_s"] = start + 1.995
    task.update(state, 0.005)
    assert all(task.process["air_speed_m_s"])

    # The final physics step moves one ball outside the jet's radius without
    # changing its position, so the old pose cannot complete the dwell.
    entities["fan"]["position"] = (-0.2, -0.10001, 1.01)
    state["sim_time_s"] = start + 2
    assert task.evaluate(state).status == "running"
    assert task.since is None
    assert task.process["air_speed_m_s"][1] == 0


@pytest.mark.parametrize("offset", [-1, 1])
def test_direct_ball_grasp_fails_before_or_after_wind(episode, offset):
    task, state = episode
    state["sim_time_s"] = task.config.wind_start_s + offset
    ball = state["entities"][task.config.ball_ids[0]]
    ball["grasped"] = True
    result = task.evaluate(state)
    assert result.status == "failure"
    assert result.reason == "protected_ball_manually_held"
    ball["grasped"] = False
    assert task.evaluate(state).reason == "protected_ball_manually_held"


def test_opposing_contact_load_cannot_cancel_on_one_robot_link(episode):
    task, state = episode
    # Two opposed samples from one robot link sum to zero as vectors.
    # The larger sample belongs to a shield and must be excluded.
    data = np.array([[-0.02], [0.02], [9.81]])
    counts = np.array([[0, 0, 1, 2]])
    starts = np.array([[0, 0, 2, 0]])
    view = SimpleNamespace(
        filter_count=4, get_contact_data=lambda **kwargs: (data, None, None, None, counts, starts)
    )
    sensor = SimpleNamespace(contact_physx_view=view, _sim_physics_dt=0.005, num_bodies=1)
    first, second = task.config.ball_ids
    objects = {
        first: SimpleNamespace(contact=sensor, contact_index=0, robot_filter_count=1),
        second: SimpleNamespace(contact=None),
    }
    state["entities"][first]["contact_force_n"] = {"robot_n": 0}
    task.read_ball_robot_contacts(objects, state["entities"], {})
    assert state["entities"][first]["robot_contact_load_n"] == pytest.approx(0.04)
    assert task.evaluate(state).reason == "protected_ball_manually_held"
