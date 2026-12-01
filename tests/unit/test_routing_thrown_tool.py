"""Motion provenance checks with explicit post-physics states and contact steps."""

from copy import deepcopy

import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_routing_indirect_contact import chain, contact_reader, inject
from tests.unit.test_routing_retention import DT, actual_press_episode, run_interval


def tracked_reader(native=False, root="/World"):
    reader = contact_reader(native, root)
    states = {
        name: dict(velocity=[0.0, 0.0, 0.0], angular_velocity=[0.0, 0.0, 0.0], grasped=False)
        for name in reader.movable_paths
    }
    reader.motion_reader = states.__getitem__
    reader.static_paths = (root + "/Table",)
    return reader, states


def step(reader, time, pairs):
    reader.begin_step(time)
    inject(reader, pairs)
    return reader.get_robot_indirect_contacts()


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("delay", [0.005, 0.5, 5.0])
def test_released_tool_impact_is_latched_even_when_impact_stops_tool(native, delay):
    reader, states = tracked_reader(native)
    states["tool"]["velocity"] = [1.0, 0.0, 0.0]
    first, hit = chain()
    assert "ball" not in step(reader, 1.0, [first])
    states["tool"]["velocity"] = [0.0, 0.0, 0.0]
    history = step(reader, 1.0 + delay, [hit])
    assert history["ball"]["via_entity_ids"] == ["tool"]
    assert history["ball"]["first_time_s"] == 1.0 + delay
    assert step(reader, 2.0 + delay, [])["ball"]["physics_steps"] == 1
    task, state = actual_press_episode()
    state["robot_indirect_contact_history"] = history
    task.update(state, DT)
    state.pop("robot_indirect_contact_history")
    assert run_interval(task, state, 0, 0.7).status == TaskStatus.FAILURE
    assert task.terminal.reason == "ball_manipulated"


@pytest.mark.parametrize("native", [False, True])
def test_between_snapshot_launch_and_hit_survive_next_step_flush(native):
    reader, states = tracked_reader(native)
    states["tool"]["velocity"] = [2.0, 0.0, 0.0]
    reader.begin_step(1.0)
    inject(reader, [chain()[0]])
    reader.begin_step(1.005)  # flush launch, without any observation
    inject(reader, [])
    reader.begin_step(1.01)
    inject(reader, [chain()[1]])
    reader.begin_step(1.015)  # flush impact, without any observation
    assert reader.get_robot_indirect_contacts()["ball"]["physics_steps"] == 1


@pytest.mark.parametrize("native", [False, True])
def test_throw_transfers_through_second_moving_tool(native):
    reader, states = tracked_reader(native)
    states["tool"]["velocity"] = [1.0, 0.0, 0.0]
    step(reader, 1.0, [chain()[0]])
    states["tool2"]["velocity"] = [1.0, 0.0, 0.0]
    step(reader, 1.1, [("/World/Objects/tool/tip", "/World/Objects/tool2/handle")])
    states["tool2"]["velocity"] = [0.0, 0.0, 0.0]
    history = step(reader, 1.2, [("/World/Objects/tool2/tip", "/World/Objects/ball/sphere")])
    assert history["ball"]["via_entity_ids"] == ["tool", "tool2"]


@pytest.mark.parametrize("native", [False, True])
def test_released_tool_stably_on_table_expires_but_old_ball_evidence_does_not(native):
    reader, states = tracked_reader(native)
    states["tool"]["velocity"] = [1.0, 0.0, 0.0]
    step(reader, 1.0, [chain()[0]])
    states["tool"]["velocity"] = [0.0, 0.0, 0.0]
    support = [("/World/Objects/tool/base", "/World/Table/top")]
    step(reader, 1.01, support)
    step(reader, 1.12, support)
    assert "tool" not in reader._moving_tools
    # An independent ball reaching this now settled object is not a throw.
    assert "ball" not in step(reader, 1.2, [chain()[1]])


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("condition", ["airborne", "short_bounce", "rotating", "invalid"])
def test_apex_brief_support_spin_or_missing_motion_does_not_erase_launch(native, condition):
    reader, states = tracked_reader(native)
    states["tool"]["velocity"] = [1.0, 0.0, 0.0]
    step(reader, 1.0, [chain()[0]])
    states["tool"]["velocity"] = [0.0, 0.0, 0.0]
    if condition == "rotating":
        states["tool"]["angular_velocity"] = [0.0, 0.0, 1.0]
    if condition == "invalid":
        states["tool"]["velocity"] = [float("nan"), 0.0, 0.0]
    support = [] if condition == "airborne" else [("/World/Objects/tool/base", "/World/Table/top")]
    step(reader, 1.01, support)
    step(reader, 1.05 if condition == "short_bounce" else 1.3, support)
    assert "ball" in step(reader, 1.4, [chain()[1]])


@pytest.mark.parametrize("native", [False, True])
def test_stationary_robot_touch_does_not_mark_unrelated_later_collision(native):
    reader, states = tracked_reader(native)
    step(reader, 1.0, [chain()[0]])
    assert reader._moving_tools == {}
    states["tool"]["velocity"] = [1.0, 0.0, 0.0]
    assert "ball" not in step(reader, 1.1, [chain()[1]])


@pytest.mark.parametrize("native", [False, True])
def test_grasped_motionless_object_remains_tracked_until_supported_settle(native):
    reader, states = tracked_reader(native)
    states["tool"]["grasped"] = True
    step(reader, 1.0, [chain()[0]])
    states["tool"]["grasped"] = False
    step(reader, 1.5, [])
    assert "ball" in step(reader, 2.0, [chain()[1]])


@pytest.mark.parametrize("native", [False, True])
def test_reset_clears_launch_and_repeated_reads_do_not_age_or_duplicate_it(native):
    reader, states = tracked_reader(native)
    states["tool"]["velocity"] = [1.0, 0.0, 0.0]
    step(reader, 1.0, [chain()[0]])
    original = deepcopy(reader._moving_tools)
    for _ in range(10):
        reader.get_robot_indirect_contacts()
    assert reader._moving_tools == original
    reader.reset_history()
    assert reader._moving_tools == {}
    assert "ball" not in step(reader, 0.005, [chain()[1]])


@pytest.mark.parametrize("native", [False, True])
def test_foreign_environment_and_static_bridge_cannot_relay_a_throw(native):
    root = "/World/envs/env_1"
    reader, states = tracked_reader(native, root)
    states["tool"]["velocity"] = [1.0, 0.0, 0.0]
    step(reader, 1.0, [chain(root)[0]])
    pairs = chain("/World/envs/env_10") + [
        (root + "/Objects/tool/tip", root + "/Table/top"),
        (root + "/Table/top", root + "/Objects/ball/sphere"),
    ]
    assert "ball" not in step(reader, 1.1, pairs)
