from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.c_tr_01 import ConveyorPickTask, cavity_contains


def parcel(y):
    return {
        "position": [0.0, y, 0.86],
        "half_size": [0.02] * 3,
        "velocity": [0.0] * 3,
        "grasped": False,
        "support_contact_n": {"conveyor": 1.0, "receiver": 0.0},
        "contact_force_n": {"net_contact_n": 1.0, "left_finger_n": 0.0, "right_finger_n": 0.0},
    }


@pytest.fixture
def episode():
    task = object.__new__(ConveyorPickTask)
    task.config = OmegaConf.create(
        {
            "numbered_parcels": True,
            "required_dwell_s": 0.3,
            "receiver_cavity": {"half_size_m": [0.09824, 0.09824], "rim_bottom_m": 0.0984},
        }
    )
    task.target_parcel = "parcel_1"
    task.parcels = [SimpleNamespace(entity_id=f"parcel_{i}") for i in range(2)]
    task.entities = {
        "conveyor": SimpleNamespace(
            position=[0.0, 0.0, 0.82], parameters={"half_size": [0.14, 2.05, 0.02]}
        )
    }
    task.reset(None, None)
    state = {
        "sim_time_s": 0.0,
        "entities": {
            "parcel_0": parcel(-0.1),
            "parcel_1": parcel(0.1),
            "receiver": {"position": [0.4, 0.0, 0.80], "half_size": [0.088] * 2, "floor_z": 0.808},
        },
    }
    return task, state


def grip(item, left, right):
    item["grasped"] = left > 0.1 and right > 0.1
    item["contact_force_n"].update(left_finger_n=left, right_finger_n=right)


def lift(item):
    item["position"][2] += 0.04
    item["support_contact_n"]["conveyor"] = 0.0


def place(item):
    item["position"] = [0.4, 0.0, 0.828]
    item["support_contact_n"].update(receiver=1.0, conveyor=0.0)


@pytest.mark.parametrize(
    "which,fingers", [("parcel_0", (2, 2)), ("parcel_1", (1, 0)), ("parcel_1", (0, 0))]
)
def test_wrong_number_touch_or_natural_departure_earn_no_pickup(episode, which, fingers):
    task, state = episode
    obj = state["entities"][which]
    assert task.evaluate(state).score == 0
    grip(obj, *fingers)
    assert task.evaluate(state).score == 0
    lift(obj)
    assert task.evaluate(state).score == 0


def test_physical_interception_then_rejudge_current_placement_and_retention(episode):
    task, state = episode
    target, other = state["entities"]["parcel_1"], state["entities"]["parcel_0"]
    grip(target, 1, 1)
    assert task.evaluate(state).score == 0
    target["support_contact_n"]["conveyor"] = 0.0
    assert task.evaluate(state).score == 0  # no lift or carry yet
    lift(target)
    grip(other, 1, 1)
    assert task.evaluate(state).score == 35
    grip(other, 0, 0)
    assert task.evaluate(state).score == 50
    place(target)
    assert task.evaluate(state).score == 75
    target["support_contact_n"]["receiver"] = 0.0
    assert (
        task.evaluate(state).score == 50
    )  # gripper force alone cannot stand in for basket support
    target["support_contact_n"]["receiver"] = 1.0
    grip(target, 0, 0)
    assert task.evaluate(state).score == 90
    target["position"][0] += 0.11
    assert task.evaluate(state).score == 50
    task.reset(None, None)
    assert task.evaluate(state).score == 0


def test_native_delivery_is_full_even_without_pickup_evidence(episode):
    task, state = episode
    obj = state["entities"]["parcel_1"]
    place(obj)
    result = task.evaluate(state)
    assert result.status == TaskStatus.RUNNING and result.score == 40
    state["sim_time_s"] = 0.30
    result = task.evaluate(state)
    assert result.reason == "delivered" and result.score == 100
    assert not result.metrics["subtask_target_intercepted"]
    assert result.metrics["score_target_intercepted"] == 0
    assert result.metrics["subtask_finish"] and result.metrics["score_finish"] == 10
    assert result.metrics["score_completion_adjustment"] == 50
    for key, weight in task.subtask_weights.items():
        assert result.metrics[f"score_{key}"] == weight * result.metrics[f"subtask_{key}"]
    assert sum(v for k, v in result.metrics.items() if k.startswith("score_")) == 100


def test_cavity_accepts_physical_edge_settle_with_measured_extent_margin():
    receiver = {
        "position": [0.0, 0.0, 0.8],
        "floor_z": 0.808,
    }
    parcel = {
        "position": [0.017916, 0.0, 0.8304],
        "half_size": [0.08, 0.0325, 0.0225],
        "extents": [0.080424, 0.033546, 0.022651],
    }
    geometry = {
        "half_size_m": [0.09824, 0.09824],
        "rim_bottom_m": 0.0984,
        "containment_tolerance_m": 0.001,
    }

    assert cavity_contains(parcel, receiver, geometry)


def test_cavity_edge_margin_is_xy_only_and_optional():
    receiver = {"position": [0.0, 0.0, 0.8], "floor_z": 0.808}
    parcel = {
        "position": [0.017916, 0.0, 0.8304],
        "half_size": [0.08, 0.0325, 0.0225],
        "extents": [0.080424, 0.033546, 0.022651],
    }
    geometry = {"half_size_m": [0.09824, 0.09824], "rim_bottom_m": 0.0984}

    assert not cavity_contains(parcel, receiver, geometry)
    geometry["containment_tolerance_m"] = 0.001
    assert cavity_contains(parcel, receiver, geometry)

    parcel["position"][2] = 0.876
    assert not cavity_contains(parcel, receiver, geometry)
