"""Deadline and reset contracts with explicitly controlled CPU goal conflicts."""

from copy import deepcopy

import pytest

from tests.integration.test_iron_handling_native import create, rest, state


@pytest.mark.parametrize(
    "offset, expected", [(-0.002, "success"), (0.0, "success"), (0.002, "failure")]
)
def test_success_respects_episode_deadline(offset, expected):
    task = create()
    s = rest(task)
    task.latest["success"] = True  # Goal/deadline priority isolation, not real chemistry proof.
    s["sim_time_s"] = task.config.timeout_s + offset
    result = task.evaluate(s)
    assert str(result.status) == expected
    if expected == "failure":
        assert result.score == 15 and not task._native_score_report["confirmed_violations"]
    else:
        assert result.score == 100


def test_confirmed_lid_push_stays_zero_even_after_deadline():
    task = create()
    s = rest(task)
    item = s["entities"]["fixture"]
    item.update(grasped=True, position=[0, 0, 1.04])
    item["contact_force_n"].update(robot_n=0.4, left_finger_n=0.2, right_finger_n=0.2)
    item["support_contact_n"]["lid"] = 0.1
    s["sim_time_s"] = task.config.timeout_s - 0.002
    task.update(s, 0.002)
    after = deepcopy(s)
    after["sim_time_s"] += 0.004
    after["entities"]["lid"]["position"][0] += 0.01
    after["entities"]["lid"]["support_contact_n"]["jar"] = 0.0
    task.latest["success"] = True
    result = task.evaluate(after)
    assert str(result.status) == "failure" and result.reason == "wire_used_to_open_lid"
    assert result.score == 0


@pytest.mark.parametrize("offset", [0.0, 0.0025])
@pytest.mark.parametrize("inside_at_deadline", [False, True])
def test_deadline_scores_current_jar_occupancy(offset, inside_at_deadline):
    task = create()
    dt = 0.005
    deadline_frame = task.config.timeout_s + offset
    previous = state(deadline_frame - dt)
    fixture = previous["entities"]["fixture"]
    fixture["support_contact_n"].clear()
    fixture["support_contact_force_w"].clear()
    inside = [-0.121, 0, 0.904]
    outside = [0, 0, 0.904]
    fixture["position"] = outside if inside_at_deadline else inside
    task.update(previous, dt)
    assert task.flags["in_jar"] is not inside_at_deadline

    current = deepcopy(previous)
    current["sim_time_s"] = deadline_frame
    current["entities"]["fixture"]["position"] = inside if inside_at_deadline else outside
    result = task.evaluate(current)

    assert str(result.status) == "failure"
    assert result.reason == "reaction_target_not_reached"
    expected_points = 20 if inside_at_deadline else 0
    assert result.metrics["score_r3"] == result.score == expected_points
    assert task.state_fields()["process"]["in_jar"] is inside_at_deadline
