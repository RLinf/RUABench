"""Isolate W-U17's released-contact gate; controlled CPU inputs, no physics.

Dimensions match the declared official110mm rod/channel metadata. Lid opening
is isolated here; the independent audit exercises actual opening/timer logic.
"""

from types import SimpleNamespace

import pytest

from rbench.task.tasks.w_u17 import Task


@pytest.fixture
def released_pair():
    task = Task.__new__(Task)
    task.config = SimpleNamespace(carrier_speed_m_s=0.009)
    task.instance = {
        "kind": "length",
        "labels": [""],
        "lengths": [0.11],
        "channel_lengths": [0.11],
    }
    task.carriers = [
        SimpleNamespace(
            entity_id="carrier0",
            parameters={"channel_half_size": [0.059, 0.018], "support_height_m": 0.008},
        )
    ]
    task.revealed = {"carrier0": 0.0}
    task.lid_clear = lambda state, carrier_id: True
    rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    contacts = {"robot_n": 0.0, "left_finger_n": 0.0, "right_finger_n": 0.0}
    state = {
        "entities": {
            "part0": {
                "position": [0.0, 0.0, 0.876],
                "rotation": rotation,
                "half_size": [0.055, 0.014, 0.018],
                "velocity": [0.0, 0.009, 0.0],
                "contact_force_n": dict(contacts),
                "support_contact_n": {"carrier0": 1.0},
            },
            "carrier0": {
                "position": [0.0, 0.0, 0.85],
                "rotation": rotation,
                "velocity": [0.0, 0.009, 0.0],
                "contact_force_n": dict(contacts),
                "support_contact_n": {"belt_support": 1.0},
            },
        }
    }
    return task, state


@pytest.mark.parametrize("field", ["robot_n", "left_finger_n", "right_finger_n"])
@pytest.mark.parametrize(
    "force, expected",
    [
        (0.0, True),
        (0.000999, True),
        (0.001, False),
        (0.001001, False),
        (float("inf"), False),
        (float("nan"), False),
    ],
)
def test_released_contact_is_valid_for_every_observed_component(
    released_pair, field, force, expected
):
    task, state = released_pair
    state["entities"]["part0"]["contact_force_n"][field] = force
    assert task.seated(state, "part0", 0) is expected


def test_missing_robot_contact_evidence_does_not_certify_release(released_pair):
    task, state = released_pair
    state["entities"]["part0"]["contact_force_n"].pop("robot_n")
    assert task.seated(state, "part0", 0) is False


@pytest.mark.parametrize(
    "force,grasped,expected",
    [
        ({"robot_n": 0.0, "net_contact_n": 0.2}, False, True),
        ({"robot_n": 0.0, "net_contact_n": 0.2}, True, False),
        ({"robot_n": 0.1, "net_contact_n": 0.2}, False, False),
        ({"robot_n": 0.0, "net_contact_n": 0.0}, False, False),
        ({"net_contact_n": 0.2}, False, False),
    ],
)
def test_expert_can_park_released_lid_with_aggregate_table_contact(force, grasped, expected):
    task = Task.__new__(Task)
    task.definitions = [
        SimpleNamespace(
            entity_id="lid",
            parameters={"parts": [{"position": (0, 0, 0), "half_size": (0.1, 0.1, 0.01)}]},
        )
    ]
    task.expert_target = lambda *_: {"position": (0.2, 0.3, 0.8), "floor_z": 0.8}
    lid = {
        "position": (0.2, 0.3, 0.81),
        "rotation": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        "velocity": (0, 0, 0),
        "grasped": grasped,
        "contact_force_n": force,
        "support_contact_n": {},
    }
    assert (
        task.expert_condition("lid_parked", {"entities": {"lid": lid}}, {}, {"object_id": "lid"})
        is expected
    )
