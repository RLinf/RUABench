"""Existing process gates consume real multi-group contact evidence without fake fingers."""

from types import SimpleNamespace

import pytest

from rbench.env.scene.contacts import contact_engagement_n, measure_hand_contacts
from rbench.task.tasks.basket_recovery import BasketRecoveryTask
from rbench.task.tasks.cup_search import CupSearchTask
from rbench.task.tasks.lid_prop import LidPropTask
from rbench.task.tasks.w_u01 import release_evidence


@pytest.fixture(params=[False, True], ids=["single_digit", "index_middle"])
def contact_item(request):
    contact = measure_hand_contacts(
        [(0.3, 0, 0), (0.2, 0, 0), (0.4 if request.param else 0, 0, 0)],
        (0, 0, 1),
        {
            "contact_link_names": ("index_tip", "index_middle", "middle_tip"),
            "contact_link_groups": {
                "index_tip": "index",
                "index_middle": "index",
                "middle_tip": "middle",
            },
        },
    )
    return {
        "grasped": contact_engagement_n(contact) > 0.1,
        "contact_force_n": contact,
        "position": (0, 0, 0.9),
        "half_size": (0.02, 0.02, 0.02),
    }, request.param


def test_cutting_release_still_requires_blade_contact_and_multi_group_hold(contact_item):
    item, engaged = contact_item
    identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    banana = {
        "position": (0, 0, 0.9),
        "rotation": identity,
        "support_contact_n": {"cutting_board": 0.03},
        "support_contact_force_w": {"cutting_board": (0, 0, 0.03)},
    }
    knife = {**item, "rotation": ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), "velocity": (0, 0, -0.01)}
    state = {
        "entities": {
            "knife": knife,
            "banana_left": banana,
            "banana_right": banana,
            "cutting_board": {"position": (0, 0, 0.8), "rotation": identity},
        },
        "contact_pairs": [("/knife/blade", "/left/body")],
    }
    args = (
        {"knife": "/knife", "banana_left": "/left", "banana_right": "/right"},
        {"blade_contact_local_m": (0, 0, 0), "blade_colliders": ["blade"]},
        {"seam_local_m": (0, 0, 0)},
    )
    assert release_evidence(state, *args)["eligible"] is engaged
    state["contact_pairs"] = []
    assert not release_evidence(state, *args)["eligible"]


def test_projectile_catch_registers_index_middle_hold(contact_item):
    item, engaged = contact_item
    task = SimpleNamespace(
        head_angle=lambda now: 0.0,
        sampled={"shots": []},
        released={"ball"},
        caught=set(),
        missed=set(),
        recovered=lambda state, name: False,
        config=SimpleNamespace(pickup_bounds_xy_m=(-1, 1, -1, 1)),
    )
    BasketRecoveryTask.update(task, {"sim_time_s": 1, "entities": {"ball": item}}, 0.01)
    assert ("ball" in task.caught) is engaged
    assert not task.missed


def test_turntable_capture_allows_index_middle_hold_before_departure(contact_item):
    item, engaged = contact_item
    task = SimpleNamespace(
        config={"fail_ball_escape": True}, ball_captured=False, ball_escaped=False
    )
    state = {
        "entities": {
            "ball": item,
            "turntable": {"position": (0, 0, 0.8), "half_size": (0.2, 0.2, 0.02)},
        }
    }
    CupSearchTask.check_escape(task, state)
    assert task.ball_captured is engaged
    item["position"] = (0.5, 0, 0.9)
    CupSearchTask.check_escape(task, state)
    assert task.ball_escaped is not engaged


def test_lid_pinch_timer_sees_index_middle_hold(contact_item):
    item, engaged = contact_item
    item["support_contact_n"] = {"lid": 2.1}
    task = SimpleNamespace(
        support_seen=False,
        used_props=set(),
        supported=lambda state: True,
        bearing_props=lambda state: set(),
        removal_started=True,
        pinch_s=0.0,
    )
    LidPropTask.update(task, {"entities": {"tool": item}}, 0.2)
    assert task.pinch_s == (0.2 if engaged else 0.0)
