from types import SimpleNamespace

import pytest

from rbench.env.scene.contacts import (
    contact_engagement_n,
    measure_hand_contacts,
    merge_hand_contacts,
)
from rbench.env.scene.mechanisms import Slider
from rbench.env.scene.objects import SceneObject
from rbench.task.shared.predicates import (
    grasp_contact_n,
    hand_release_ready,
    max_hand_contact_n,
    placed,
)

HAND = {
    "contact_link_names": ("thumb_tip", "index_tip", "index_middle", "palm"),
    "contact_link_groups": {
        "thumb_tip": "thumb",
        "index_tip": "index",
        "index_middle": "index",
        "palm": "palm",
    },
    "release_ready": True,
}


def force(*values):
    return [(value, 0.0, 0.0) for value in values]


def scene_object(vectors=None):
    spec = SimpleNamespace(
        parameters={"half_size": (0.02, 0.02, 0.02)},
        position=(0, 0, 0.02),
        role="object",
    )
    body = SimpleNamespace(
        _rbench_state_cache=(
            [[0, 0, 0.02]],
            [[0] * 6],
            [[1, 0, 0, 0]],
            [[0] * 6],
        )
    )
    contact = (
        SimpleNamespace(_rbench_state_cache=([[vectors]], [[[0, 0, 1]]]))
        if vectors is not None
        else None
    )
    return SceneObject(spec, None, "/World/Object", body=body, contact=contact)


def test_panda_measurements_remain_identical_and_exclude_supports():
    result = measure_hand_contacts(force(0.2, 0.3, 8, 0.4), (0, 0, 9), robot_filter_count=1)
    assert result == {
        "left_finger_n": 0.2,
        "right_finger_n": 0.3,
        "net_contact_n": 9,
        "robot_n": 0.9,
    }
    assert contact_engagement_n(result) == 0.2


def test_dexterous_forces_name_real_links_without_two_finger_aliases():
    result = measure_hand_contacts(
        force(0.3, 0.4, 0, 0, 20, 0.5), (0, 0, 20), HAND, robot_filter_count=1
    )
    assert "left_finger_n" not in result and "right_finger_n" not in result
    assert result["by_link_n"]["index_tip"] == 0.4
    assert result["by_link_force_w"]["thumb_tip"] == [0.3, 0, 0]
    assert result["hand_n"] == pytest.approx(0.7)
    assert result["robot_n"] == pytest.approx(1.2)
    assert grasp_contact_n(result) == 0.3


@pytest.mark.parametrize("forces", [(0, 5, 5, 0), (8, 0, 0, 0), (0, 0, 0, 8)])
def test_one_digit_or_palm_alone_does_not_count_as_grasp(forces):
    result = measure_hand_contacts(force(*forces), (0, 0, 1), HAND)
    assert contact_engagement_n(result) == 0


@pytest.mark.parametrize("forces", [(0.3, 0.4, 0, 0), (0, 0.4, 0, 0.3)])
def test_thumb_or_palm_and_finger_supply_engagement_evidence(forces):
    result = measure_hand_contacts(force(*forces), (0, 0, 1), HAND)
    assert contact_engagement_n(result) == 0.3


def test_index_middle_contacts_do_not_require_thumb_or_palm():
    hand = {
        "contact_link_names": ("index_tip", "index_middle", "middle_tip", "palm"),
        "contact_link_groups": {
            "index_tip": "index",
            "index_middle": "index",
            "middle_tip": "middle",
            "palm": "palm",
        },
    }
    result = measure_hand_contacts(force(0.3, 0.2, 0.4, 0), (0, 0, 1), hand)
    assert contact_engagement_n(result) == 0.3
    assert scene_object(force(0.3, 0.2, 0.4, 0)).get_state(hand)["grasped"]


def test_missing_sensor_does_not_invent_dexterous_grasp():
    result = scene_object().get_state(HAND)
    assert result["grasped"] is False
    assert result["grasped_source"] == "unavailable"


def test_panda_geometry_fallback_is_retained():
    result = scene_object().get_state({"finger_gap": 0.02, "finger_mid_position": [0, 0, 0.02]})
    assert result["grasped"] is True
    assert result["grasped_source"] == "geometry_heuristic"


def test_named_support_follows_all_hand_filters_not_first_two():
    obj = scene_object(force(0, 0, 0, 0, 2.5))
    obj.support_names = ("tray",)
    result = obj.get_state(HAND)
    assert result["support_contact_n"] == {"tray": 2.5}
    assert result["grasped"] is False
    assert result["grasped_source"] == "multi_link_contact"


def test_explicit_support_indices_preserve_multiple_collider_sum():
    obj = scene_object(force(0, 0, 0, 0, 2, 3))
    obj.support_names = ("tray",)
    obj.support_filter_indices = {"tray": (4, 5)}
    assert obj.get_state(HAND)["support_contact_n"] == {"tray": 5}


def test_jointed_part_merge_keeps_actual_link_names_and_parent_net_force():
    own = measure_hand_contacts(force(0, 0, 0, 0.2), (0, 0, 1), HAND)
    part = measure_hand_contacts(force(0.4, 0.3, 0, 0), (0, 0, 4), HAND)
    merged = merge_hand_contacts(own, part)
    assert merged["net_contact_n"] == 1
    assert merged["hand_n"] == pytest.approx(0.9)
    assert merged["by_link_n"]["thumb_tip"] == 0.4
    assert "left_finger_n" not in merged


def test_bad_filter_mapping_is_rejected():
    with pytest.raises(ValueError, match="filters"):
        measure_hand_contacts(force(1, 1), (0, 0, 1), HAND)
    with pytest.raises(ValueError, match="groups"):
        measure_hand_contacts(
            force(1, 1, 1, 1), (0, 0, 1), {"contact_link_names": HAND["contact_link_names"]}
        )


def test_open_pose_is_not_a_substitute_for_released_object():
    target = {"position": (0, 0, 0), "half_size": (0.2, 0.2, 0.2), "floor_z": 0}
    obj = scene_object(force(0.2, 0, 0, 0))
    item = obj.get_state(HAND)
    assert hand_release_ready(HAND)
    assert not item["grasped"]
    assert max_hand_contact_n(item["contact_force_n"]) == 0.2
    assert not placed(item, target)
    item["contact_force_n"] = measure_hand_contacts(force(0, 0, 0, 0), (0, 0, 1), HAND)
    assert placed(item, target)


def test_release_readiness_preserves_panda_width_threshold():
    assert not hand_release_ready({"finger_gap": 0.074, "release_ready": True})
    assert hand_release_ready({"finger_gap": 0.075})
    assert not hand_release_ready({"release_ready": False})
    assert not hand_release_ready({})


def test_slider_contact_uses_same_multi_link_contract():
    obj = scene_object(force(0, 0, 0, 0.7))
    obj.__class__ = Slider
    obj.axis = (0, 0, 1)
    result = obj._get_joint_state(HAND)
    assert max_hand_contact_n(result["contact_force_n"]) == 0.7
    assert "left_finger_n" not in result["contact_force_n"]


@pytest.mark.parametrize("open_hand", [False, True])
@pytest.mark.parametrize("touching_robot", [False, True])
def test_hanging_task_preserves_upstream_robot_clearance_and_optional_open_hand(
    monkeypatch, open_hand, touching_robot
):
    from rbench.task.tasks import w_u07

    monkeypatch.setattr(w_u07, "_handle_touches_peg", lambda *args: True)
    monkeypatch.setattr(w_u07, "_cup_touches_tray", lambda *args: False)
    monkeypatch.setattr(w_u07, "threaded_geometry", lambda *args: {"threaded": True})
    obj = {"link_velocity": [0, 0, 0], "velocity": [0, 0, 0]}
    state = {
        "robot": {"release_ready": open_hand},
        "entities": {"part0": obj, "carrier0": obj},
        "assembly": {"paths": {"part0": "/cup"}, "robot_path": "/robot"},
        "contact_pairs": [("/cup/collider", "/robot/palm")] if touching_robot else [],
    }
    # Current upstream removed hand opening from the overall success gate.
    assert w_u07._released_hanging_stable(state, obj, obj, {}, {}) is not touching_robot
    evidence = w_u07.hanging_evidence(state, {}, {}, require_open_gripper=True)
    assert evidence["released_stable"] is (open_hand and not touching_robot)
    evidence = w_u07.hanging_evidence(state, {}, {}, require_open_gripper=False)
    assert evidence["released_stable"] is not touching_robot
