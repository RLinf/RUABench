from itertools import product
from math import cos, pi, sin
from types import SimpleNamespace

import numpy as np
import pytest

from rbench.task.base import TaskStatus
from rbench.task.tasks.track_clear import TrackClearTask


@pytest.fixture
def episode():
    task = object.__new__(TrackClearTask)
    task.recovery_interior = (0.17, 0.12, 0.02)
    task.obstacle_ids = task.remove_ids = ("obstacle0",)
    task.low_ids = ()
    task.recovery_vertices = {
        "obstacle0": np.array(list(product((-0.032, 0.032), (-0.018, 0.018), (-0.019, 0.019))))
    }
    box = {"position": (-0.16, 0.45, 0.80), "floor_z": 0.806}
    obj = {
        "position": (-0.16, 0.45, 0.825),
        "velocity": (0, 0, 0),
        "half_size": (0.032, 0.018, 0.019),
        "extents": (0.037, 0.03, 0.019),
        "support_contact_n": {"recovery": 1.5},
        "rotation": np.eye(3),
        "grasped": False,
        "contact_force_n": {"robot_n": 0},
    }
    return task, {"entities": {"recovery": box, "obstacle0": obj}}


@pytest.mark.parametrize("yaw", [0, pi / 3])
@pytest.mark.parametrize(
    ("local_x", "local_y", "accepted"),
    [
        (0.1399, 0.1039, True),  # Whole measured hull fits with contact tolerance.
        (-0.1399, 0.1039, True),
        (0.1399, -0.1039, True),
        (0.1401, 0.0, False),
        (0.0, -0.1041, False),
        (0.16, 0.11, False),  # Center alone is insufficient.
    ],
)
def test_recovery_uses_the_whole_bin_opening(episode, yaw, local_x, local_y, accepted):
    task, state = episode
    box, obj = state["entities"]["recovery"], state["entities"]["obstacle0"]
    c, s = cos(yaw), sin(yaw)
    box["rotation"] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    obj["rotation"] = box["rotation"]
    x, y, _ = box["position"]
    obj["position"] = (x + c * local_x - s * local_y, y + s * local_x + c * local_y, 0.825)
    assert task.cleared(state) == accepted
    assert task.placement_intact(state) == accepted
    assert task.expert_condition("recovered", state, None, {"object_id": "obstacle0"}) == accepted


@pytest.mark.parametrize(
    "change",
    [
        {"grasped": True},
        {"contact_force_n": {"left_finger_n": 0.08}},
        {"velocity": (0.025, 0, 0)},
        {"position": (-0.16, 0.45, 0.92)},
    ],
)
def test_center_in_bin_still_requires_release_stability_and_height(episode, change):
    task, state = episode
    state["entities"]["obstacle0"].update(change)
    assert not task.cleared(state)
    assert not task.placement_intact(state)


def test_high_recovery_does_not_require_contact_reports(episode):
    task, state = episode
    state["entities"]["obstacle0"]["support_contact_n"] = {}
    assert task.placement_intact(state)
    assert task.cleared(state)


def test_final_success_requires_a_full_dwell_inside_the_rim(episode):
    task, state = episode
    task.config = SimpleNamespace(required_dwell_s=0.5)
    task._track_center = (0, 0)
    task._track_radius = 0.2
    task.travel = task._lap_angle_required = 2 * pi
    task.since = None
    task.collisions = 0
    task.process = {}
    entities = state["entities"]
    entities["cart"] = {"position": (0.2, 0, 0.85)}
    for i in range(4):
        entities[f"wheel{i}"] = {"support_contact_n": {"track": 1.0}}
    box_x, box_y, _ = entities["recovery"]["position"]
    for time, local_x, status in [
        (0.0, 0.1399, TaskStatus.RUNNING),
        (0.4, 0.1401, TaskStatus.RUNNING),  # Leaving the rim resets the dwell.
        (0.5, 0.1399, TaskStatus.RUNNING),
        (0.9, 0.1399, TaskStatus.RUNNING),
        (1.0, 0.1399, TaskStatus.SUCCESS),
    ]:
        state["sim_time_s"] = time
        entities["obstacle0"]["position"] = (box_x + local_x, box_y, 0.825)
        assert task.evaluate(state).status == status
