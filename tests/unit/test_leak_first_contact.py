"""First-water-contact contract tests for the default two-parcel task.

Synthetic production-sampler/model snapshots, not native physical episodes.
The geometry assertions use authored parcel dimensions and the water layer;
no scoring helper supplies the expected pass/fail result.
"""

from math import cos, pi, sin

import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_leak_scoring_stress import episode as episode
from tests.unit.test_leak_scoring_stress import observe, place, puddle_scene


def in_pool(task, state, index, *, pose="edge", penetration_m=0.0001):
    item = place(state, index)
    radius = task.model.radius
    hx, hy, hz = item["half_size"]
    ox, oy = task.config.flow_origin_m[:2]
    if pose == "edge":
        item["position"] = [ox + radius + hx - penetration_m, oy, 0.8 + hz]
    elif pose == "corner":
        yaw = 0.47
        a, b = hx + (radius - penetration_m) / 2**0.5, hy + (radius - penetration_m) / 2**0.5
        place(state, index, yaw=yaw)
        item["position"] = [
            ox + cos(yaw) * a - sin(yaw) * b,
            oy + sin(yaw) * a + cos(yaw) * b,
            0.8 + hz,
        ]
    else:
        angle = -pi / 6
        c, s = cos(angle), sin(angle)
        item["rotation"] = ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
        low_toe_x = -c * hx - s * hz
        extent_z = abs(s) * hx + c * hz
        item["position"] = [ox + radius - low_toe_x - penetration_m, oy, 0.8 + extent_z]
        item["extents"] = [c * hx + abs(s) * hz, hy, extent_z]
    item.update(
        grasped=True,
        contact_force_n={"robot_n": 2.8},
        support_contact_n={},
        support_contact_force_w={},
    )
    return item


def under_stream(task, state, index):
    item = state["entities"][f"work{index}"]
    ox, oy = task.config.flow_origin_m[:2]
    item["position"] = [ox, oy, 0.98]
    item.update(
        grasped=True,
        contact_force_n={"robot_n": 2.8},
        support_contact_n={},
        support_contact_force_w={},
    )
    state["rays"]["supply"].update(
        position=[ox, oy, item["position"][2] + item["half_size"][2]],
        entity_id=f"work{index}",
        part_id="PackageBody",
    )
    return item


def assert_wet_failure(task, result, index, source):
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "quality_failure"
    assert task.model.items[index]["wet_contact"] is True
    assert task.model.items[index]["wet_source"] == source


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("pose", ["edge", "corner", "tilt"])
@pytest.mark.parametrize("dt", [0.001, 0.005, 0.02])
def test_one_physics_frame_of_actual_pool_contact_fails(episode, index, pose, dt):
    task, state = episode
    puddle_scene(task, state)
    in_pool(task, state, index, pose=pose)
    result = observe(task, state, dt, dt=dt)
    assert_wet_failure(task, result, index, "pool")
    # This is far below the previous accumulated-damage threshold of 1.0.
    assert task.model.items[index]["wet"] < 0.01
    assert task.model.items[1 - index].get("wet_contact", False) is False


@pytest.mark.parametrize("index", [0, 1])
def test_removing_water_and_delivering_cannot_erase_first_contact(episode, index):
    task, state = episode
    puddle_scene(task, state)
    in_pool(task, state, index)
    assert_wet_failure(task, observe(task, state, 0.005), index, "pool")
    item = place(state, index)
    item.update(
        grasped=False,
        contact_force_n={"robot_n": 0.0},
        support_contact_n={f"dest{index}": 2.8},
        support_contact_force_w={f"dest{index}": [0.0, 0.0, 2.8]},
    )
    task.model.pool = task.model.flow = 0.0
    for now in (0.1, 0.8, 1.4):
        assert_wet_failure(task, observe(task, state, now), index, "pool")


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("radius", [0.012, 0.05, 0.2])
def test_zero_water_is_dry_even_when_a_residual_radius_remains(episode, index, radius):
    task, state = episode
    puddle_scene(task, state, pool_ml=0.0)
    task.model.radius = radius
    item = state["entities"][f"work{index}"]
    item["position"] = [*task.config.flow_origin_m[:2], 0.8 + item["half_size"][2]]
    result = observe(task, state, 0.005)
    assert result.status != TaskStatus.FAILURE
    assert task.model.items[index].get("wet_contact", False) is False
    assert task.model.items[index]["wet"] == 0.0


@pytest.mark.parametrize("index", [0, 1])
def test_lifted_parcel_above_water_without_a_stream_hit_remains_dry(episode, index):
    task, state = episode
    puddle_scene(task, state)
    item = state["entities"][f"work{index}"]
    item["position"] = [
        task.config.flow_origin_m[0] + 0.06,
        task.config.flow_origin_m[1],
        0.82 + item["half_size"][2],
    ]
    result = observe(task, state, 0.005)
    assert result.status != TaskStatus.FAILURE
    assert task.model.items[index].get("wet_contact", False) is False


@pytest.mark.parametrize("index", [0, 1])
def test_post_physics_first_pool_contact_fails_in_the_same_evaluation(episode, index):
    task, state = episode
    puddle_scene(task, state)
    assert observe(task, state, 0.0).status == TaskStatus.RUNNING
    assert task.since == 0.0
    in_pool(task, state, index)
    state["sim_time_s"] = 0.61
    # No model.advance: the parcel first touches water in the latest physics
    # snapshot, after the process model already advanced for this step.
    assert_wet_failure(task, task.evaluate(state), index, "pool")


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("flow", [2.0, 0.00001])
def test_supply_hits_the_parcel_top_with_actual_flow_and_fails(episode, index, flow):
    task, state = episode
    task.model.on = False
    task.model.pool = 0.0
    task.model.flow = flow
    under_stream(task, state, index)
    sample = task.sample(state)
    assert sample["items"][index]["stream_hit"] is True
    assert sample["items"][1 - index]["stream_hit"] is False
    # The valve is already shut: this is residual stream, which still wets.
    assert sample["valve_opening"] == 0.0
    assert_wet_failure(task, task.evaluate(state), index, "stream")


@pytest.mark.parametrize("index", [0, 1])
def test_a_ray_hit_without_water_flow_is_not_wetting(episode, index):
    task, state = episode
    task.model.flow = task.model.pool = 0.0
    task.model.on = False
    under_stream(task, state, index)
    assert task.sample(state)["items"][index]["stream_hit"] is True
    assert observe(task, state, 0.005).status != TaskStatus.FAILURE
    assert task.model.items[index].get("wet_contact", False) is False


@pytest.mark.parametrize("index", [0, 1])
def test_stream_occluded_by_another_entity_does_not_wet_the_parcel(episode, index):
    task, state = episode
    task.model.flow = 2.0
    task.model.on = False
    under_stream(task, state, index)
    state["rays"]["supply"].update(entity_id="catchsite", part_id="surface")
    assert task.sample(state)["items"][index]["stream_hit"] is False
    assert task.evaluate(state).status != TaskStatus.FAILURE
    assert task.model.items[index].get("wet_contact", False) is False


@pytest.mark.parametrize("index", [0, 1])
def test_simultaneous_pool_and_stream_contact_preserves_both_sources(episode, index):
    task, state = episode
    puddle_scene(task, state)
    item = under_stream(task, state, index)
    item["position"][2] = 0.8 + item["half_size"][2]
    state["rays"]["supply"]["position"][2] = 0.8 + 2 * item["half_size"][2]
    task.model.flow = 0.3
    assert_wet_failure(task, task.evaluate(state), index, "pool_and_stream")


def test_both_parcels_contacting_water_in_one_snapshot_are_both_recorded(episode):
    task, state = episode
    puddle_scene(task, state)
    for index, offset in enumerate((-0.06, 0.06)):
        item = state["entities"][f"work{index}"]
        item["position"] = [
            task.config.flow_origin_m[0] + offset,
            task.config.flow_origin_m[1],
            0.8 + item["half_size"][2],
        ]
    result = observe(task, state, 0.005)
    for index in (0, 1):
        assert_wet_failure(task, result, index, "pool")


@pytest.mark.parametrize("index", [0, 1])
def test_new_episode_clears_contact_history_and_still_requires_placement_dwell(episode, index):
    task, state = episode
    puddle_scene(task, state)
    in_pool(task, state, index)
    assert_wet_failure(task, observe(task, state, 0.005), index, "pool")
    task._reset_process(7)
    for i in (0, 1):
        item = place(state, i)
        item.update(
            grasped=False,
            contact_force_n={"robot_n": 0.0},
            support_contact_n={f"dest{i}": 2.8},
            support_contact_force_w={f"dest{i}": [0.0, 0.0, 2.8]},
        )
        assert task.model.items[i].get("wet_contact", False) is False
    assert observe(task, state, 0.0).status == TaskStatus.RUNNING
    assert observe(task, state, 0.59).status == TaskStatus.RUNNING
    assert observe(task, state, 0.61).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("index", [0, 1])
def test_first_flow_generated_in_current_step_wets_a_hit_parcel(episode, index):
    task, state = episode
    task.model.flow = task.model.pool = 0.0
    under_stream(task, state, index)
    state["entities"]["valve"]["angle_rad"] = task.config.valve_open_rad
    result = observe(task, state, 0.005)
    assert task.model.flow > 0.0
    assert_wet_failure(task, result, index, "stream")


@pytest.mark.parametrize("index", [0, 1])
def test_spreading_during_a_step_cannot_erase_initial_water_contact(episode, index):
    task, state = episode
    puddle_scene(task, state)
    task.model.radius = 0.03
    item = state["entities"][f"work{index}"]
    # A 50 mL residual pool initially 30 mm in radius is 17.68 mm deep.
    # Spreading over this step lowers it below the parcel's 16.5 mm bottom.
    # The physical contact at the beginning of the step must still latch.
    item["position"] = [
        task.config.flow_origin_m[0] + 0.02,
        task.config.flow_origin_m[1],
        0.8165 + item["half_size"][2],
    ]
    assert 50e-6 / (pi * 0.03**2) > 0.0165
    result = observe(task, state, 0.1, dt=0.1)
    assert task.model.pool * 1e-6 / (pi * task.model.radius**2) < 0.0165
    assert_wet_failure(task, result, index, "pool")


def test_tiny_shared_water_inventory_records_both_hits_before_absorption(episode):
    task, state = episode
    puddle_scene(task, state, pool_ml=0.000001)
    task.model.radius = 0.1
    for index, offset in enumerate((-0.055, 0.055)):
        item = state["entities"][f"work{index}"]
        item["position"] = [
            task.config.flow_origin_m[0] + offset,
            task.config.flow_origin_m[1],
            0.8 + item["half_size"][2],
        ]
    result = observe(task, state, 0.005)
    for index in (0, 1):
        assert_wet_failure(task, result, index, "pool")
    assert task.model.pool == 0.0
