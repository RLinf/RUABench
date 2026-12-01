"""High cargo recovery uses actual geometry and release, not contact-force gates."""

from itertools import product

import numpy as np
import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_track_clear_low_destinations import boxed_episode


def stacked_episode():
    task, state = boxed_episode()
    for index, name in enumerate(task.remove_ids):
        state["entities"][name].update(
            position=[0.4, 0.2, 0.82 + 0.04 * index],
            support_contact_n={},
            support_contact_force_w={},
        )
    # Return the low to the track so it does not share the high stack's geometry.
    state["entities"]["low"].update(
        position=[0.2, 0, 0.82],
        support_contact_n={"track": 1},
        support_contact_force_w={"track": [0, 0, 1]},
    )
    return task, state


def test_high_stack_above_rim_scores_and_finishes_without_any_contact_force():
    task, state = stacked_episode()
    assert all(task.recovered(state, n) for n in task.remove_ids)
    assert task.placement_intact(state)
    first = task.evaluate(state)
    assert first.metrics["score_high_recovered"] == 60
    assert first.status == TaskStatus.RUNNING
    state["sim_time_s"] = 0.49
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 0.5
    assert task.evaluate(state).status == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "change",
    [
        {"grasped": True},
        {"contact_force_n": {}},
        {"contact_force_n": {"robot_n": 0.05}},
        {"velocity": [0, 0, 0.025]},
        {"position": [0.4, 0.2, 1.1]},  # No geometric connection to the box/stack.
        {"position": [0.56, 0.2, 0.90]},  # Above rim but beside the lower stack.
        {"position": [0.575, 0.2, 0.82]},  # Body extends outside the opening.
        {"position": [0.4, 0.2, 0.79]},
        {"position": [float("nan"), 0.2, 0.90]},
    ],
)
def test_stack_acceptance_still_requires_legal_geometry_and_released_rest(change):
    task, state = stacked_episode()
    state["entities"][task.remove_ids[-1]].update(change)
    assert not task.recovered(state, task.remove_ids[-1])
    assert not task.placement_intact(state)
    for now in (0, 0.5, 1):
        state["sim_time_s"] = now
        assert task.evaluate(state).status != TaskStatus.SUCCESS


def test_held_lower_object_cannot_validate_an_above_rim_stack():
    task, state = stacked_episode()
    state["entities"][task.remove_ids[0]]["grasped"] = True
    assert not task.recovered(state, task.remove_ids[-1])


def test_floating_group_above_box_does_not_root_itself():
    task, state = stacked_episode()
    for name in task.remove_ids:
        state["entities"][name]["position"][2] += 0.2
    assert not any(task.recovered(state, n) for n in task.remove_ids)


def test_low_speed_at_flight_apex_cannot_replace_the_final_observation_interval():
    task, state = stacked_episode()
    task.evaluate(state)
    top = state["entities"][task.remove_ids[-1]]
    top["velocity"] = [0, 0, -0.1]
    state["sim_time_s"] = 0.1
    assert task.evaluate(state).status == TaskStatus.RUNNING
    top["velocity"] = [0, 0, 0]
    for now, expected in [
        (0.2, TaskStatus.RUNNING),
        (0.69, TaskStatus.RUNNING),
        (0.71, TaskStatus.SUCCESS),
    ]:
        state["sim_time_s"] = now
        assert task.evaluate(state).status == expected


def test_measured_nonrectangular_shape_does_not_gain_fictitious_rotated_corners():
    task, state = stacked_episode()
    name = task.remove_ids[0]
    # A diamond prism's true hull fits near the rim; its enclosing cuboid does not.
    task.recovery_vertices[name] = np.array(
        [
            [x, y, z]
            for (x, y), z in product([(0.02, 0), (0, 0.02), (-0.02, 0), (0, -0.02)], [-0.02, 0.02])
        ]
    )
    c = 2**-0.5
    state["entities"][name].update(
        position=[0.4 + 0.155, 0.2, 0.82],
        rotation=[[c, -c, 0], [c, c, 0], [0, 0, 1]],
    )
    assert task.recovered(state, name)
