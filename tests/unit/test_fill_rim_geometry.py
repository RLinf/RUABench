"""Independent asset-box SAT oracle for cup portions above the receiver rim.

Bin wall/rim bounds measured from ribbed_tote_molded_polymer_ivory/v1 USD.
This tests scoring states; it does not claim a physical rollout reached them.
"""

import numpy as np
import pytest

from rbench.task.base import TaskStatus
from tests.unit.test_fill_scoring_stress import (
    FLOOR,
    collision_vertices,
    cup_parts,
    fill_and_stop,
    make_task,
    rotation,
    settled_result,
    state,
)


def bin_wall_boxes():
    boxes = []
    for axis in (0, 1):
        for sign in (-1, 1):
            for inner, outer, cross, z0, z1 in (
                (0.0976, 0.1040, 0.1040, 0.0064, 0.0992),
                (0.0952, 0.1064, 0.1072, 0.0984, 0.1064),
            ):
                low = np.array([-cross, -cross, z0])
                high = np.array([cross, cross, z1])
                low[axis], high[axis] = (inner, outer) if sign > 0 else (-outer, -inner)
                boxes.append((low, high))
    return boxes


def obb_intersects_box(center, orient, half, low, high):
    """Independent separating-axis test, including the nine edge cross axes."""
    other_center = (low + high) / 2
    other_half = (high - low) / 2
    axes = [*np.eye(3), *orient.T]
    axes.extend(np.cross(a, b) for a in np.eye(3) for b in orient.T)
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm < 1e-9:
            continue
        axis = axis / norm
        extent = np.abs(axis @ orient) @ half + np.abs(axis) @ other_half
        if abs(axis @ (center - other_center)) >= extent - 1e-8:
            return False
    return True


def intersects_receiver_wall(sample):
    cup = sample["entities"]["work0"]
    orient = np.array(cup["rotation"])
    root = np.array(cup["position"]) - np.array(sample["entities"]["dest0"]["position"])
    for part in cup_parts():
        w, _, _, z = part.get("orientation_wxyz", (1, 0, 0, 0))
        local = np.array([[1 - 2 * z * z, -2 * z * w, 0], [2 * z * w, 1 - 2 * z * z, 0], [0, 0, 1]])
        # Conservatively enclosing the cylinder bottom cannot hide a collision.
        center = root + orient @ part["position"]
        for low, high in bin_wall_boxes():
            if obb_intersects_box(center, orient @ local, np.array(part["half_size"]), low, high):
                return True
    return False


def leaning_state(tilt, yaw, extra):
    verts = collision_vertices() @ rotation(tilt=tilt).T
    root = np.array([0.0952 - verts[:, 0].max() + extra, 0, FLOOR - verts[:, 2].min()])
    sample = state(yaw=yaw, tilt=tilt)
    sample["entities"]["work0"]["position"] = (rotation(yaw) @ root).tolist()
    return sample


@pytest.mark.parametrize("tilt", [30, 35])
@pytest.mark.parametrize("yaw", [0, 90, 180, 270])
@pytest.mark.parametrize("extra", [0.0011, 0.002])
def test_above_rim_cup_projection_does_not_reject_collision_free_delivery(tilt, yaw, extra):
    task = make_task()
    fill_and_stop(task)
    sample = leaning_state(tilt, yaw, extra)
    assert not intersects_receiver_wall(sample)
    task.model.advance(0.1, task.sample(sample))
    assert task.model.items[0]["volume"] == pytest.approx(194.4)
    assert not task.model.failure
    assert settled_result(task, sample).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("yaw", [0, 90, 180, 270])
def test_real_rim_intersection_is_not_accepted_when_upper_projection_is_allowed(yaw):
    task = make_task()
    fill_and_stop(task)
    sample = leaning_state(30, yaw, 0.006)
    assert intersects_receiver_wall(sample)
    task.model.advance(0.1, task.sample(sample))
    assert settled_result(task, sample).status != TaskStatus.SUCCESS
