"""Official task/config with constructed CPU rigid-body contacts and poses.

These verify native update/evaluate/score wiring, not real physics exploitation.
"""

from copy import deepcopy

import numpy as np
import pytest

from rbench.runner import resolve_episode
from rbench.task.registry import create_task


def create(variant=None):
    config = resolve_episode(
        "R-IRON-OXYGEN-01", seed=0, **({"variant": variant} if variant else {})
    )
    return create_task("R-IRON-OXYGEN-01", config.task)


def state(t=0.0):
    entities = {
        name: {
            "position": list(pos),
            "rotation": np.eye(3).tolist(),
            "velocity": [0, 0, 0],
            "angular_velocity": [0, 0, 0],
            "grasped": False,
            "grasped_source": "bilateral_contact",
            "contact_force_n": {"robot_n": 0.0, "left_finger_n": 0.0, "right_finger_n": 0.0},
            "support_contact_n": {},
            "support_contact_force_w": {},
        }
        for name, pos in {
            "stand": [0, 0.3, 0.8],
            "jar": [0, 0, 0.8],
            "lamp": [0.3, 0, 0.8],
            "lid": [0, 0, 1.04],
            "fixture": [0, 0.3, 0.883],
        }.items()
    }
    entities["fixture"]["support_contact_n"] = {"stand": 0.9, "lid": 0.0}
    entities["fixture"]["support_contact_force_w"] = {"stand": [0, 0, 0.9]}
    entities["lid"]["support_contact_n"] = {"jar": 0.1}
    return {"sim_time_s": t, "entities": entities}


def rest(task):
    s = state()
    task.update(s, 0.002)
    first = task.evaluate(s)
    assert first.metrics["score_gauze"] == 0
    s["sim_time_s"] = 0.3
    task.update(s, 0.002)
    result = task.evaluate(s)
    assert result.metrics["score_gauze"] == 15
    return s


@pytest.mark.parametrize("variant", [None, "design_01", "design_02", "design_03", "design_04"])
def test_official_recipes_enable_rest_and_measured_fixture_lid_filter(variant):
    task = create(variant)
    assert task.handling is not None
    fixture = next(e for e in task.definitions if e.entity_id == "fixture")
    assert "lid" in fixture.parameters["support_contacts"]


def test_native_rest_score_reset_and_sample_clear_history():
    task = create()
    rest(task)
    assert task.handling.gauze_completed

    class Context:
        def set_initial_pose(self, *args):
            pass

    task.reset(Context(), None)
    assert not task.handling.gauze_completed
    assert "_native_score_ledger" not in task.__dict__
    rest(task)
    task.sample_episode(0)
    assert not task.handling.gauze_completed and task.handling.violation is None
    assert "_native_score_ledger" not in task.__dict__


def test_native_push_open_overrides_partial_and_simultaneous_chemical_success():
    task = create()
    s = rest(task)
    obj = s["entities"]["fixture"]
    obj.update(grasped=True, position=[0, 0, 1.04])
    obj["contact_force_n"].update(left_finger_n=0.2, right_finger_n=0.2, robot_n=0.4)
    obj["support_contact_n"]["lid"] = 0.1
    s["sim_time_s"] = 0.302
    task.update(s, 0.002)
    s["sim_time_s"] = 0.304
    s["entities"]["lid"]["position"][0] += 0.01
    s["entities"]["lid"]["support_contact_n"]["jar"] = 0.0
    task.update(s, 0.002)
    # Explicit controlled conflict: do not mistake this injected flag for chemistry evidence.
    task.latest["success"] = True
    result = task.evaluate(s)
    assert (str(result.status), result.reason, result.score) == (
        "failure",
        "wire_used_to_open_lid",
        0,
    )
    assert result.metrics["score_total"] == 0 and result.metrics["score_adjustment"] <= -10
    assert task._native_score_report["confirmed_violations"][0]["code"] == "wire_used_to_open_lid"
    assert task.evaluate(deepcopy(s)) is result
    task.sample_episode(0)
    assert task.handling.violation is None and not task.handling.gauze_completed


def test_no_rest_cannot_finish_even_if_chemical_goal_flag_is_true():
    task = create()
    task.latest["success"] = True  # Controlled gate isolation, not native chemistry proof.
    result = task.evaluate(state())
    assert str(result.status) == "running" and result.reason == "gauze_rest_required"
    assert result.score < 100 and not task._native_score_report["confirmed_violations"]


def test_post_physics_lid_push_wins_without_waiting_for_next_update():
    task = create()
    s = rest(task)
    obj = s["entities"]["fixture"]
    obj.update(grasped=True, position=[0, 0, 1.04])
    obj["contact_force_n"].update(left_finger_n=0.2, right_finger_n=0.2, robot_n=0.4)
    obj["support_contact_n"]["lid"] = 0.1
    s["sim_time_s"] = 0.302
    task.update(s, 0.002)  # controls before the last physics step, with lid still closed
    task.latest["success"] = True  # controlled success/violation priority conflict
    after = deepcopy(s)
    after["sim_time_s"] += 0.002
    after["entities"]["lid"]["position"][0] += 0.01
    after["entities"]["lid"]["support_contact_n"]["jar"] = 0.0
    # Match the runtime: evaluate the post-step snapshot WITHOUT calling update again.
    result = task.evaluate(after)
    assert (str(result.status), result.reason, result.score) == (
        "failure",
        "wire_used_to_open_lid",
        0,
    )
    assert task.evaluate(after) is result


def test_post_physics_drop_is_ordinary_failure_even_if_prior_process_succeeded():
    task = create()
    s = rest(task)
    task.latest["success"] = True
    s["sim_time_s"] += 0.002
    s["entities"]["fixture"]["position"][2] = 0.64
    result = task.evaluate(s)
    assert str(result.status) == "failure" and result.reason == "sample_dropped"
    assert result.score == 15
    assert not task._native_score_report["confirmed_violations"]


def test_native_chemistry_success_after_rest_separate_open_and_reclose():
    task = create()
    s = rest(task)
    obj = s["entities"]["fixture"]
    obj.update(position=[0.178, 0, 0.919], support_contact_n={"stand": 0.0, "lid": 0.0})
    flags = task.geometric_conditions(s)
    assert flags["in_flame"]
    task.model.step(45.0, **flags)  # Native chemistry, controlled full-time flame pose input.
    s["sim_time_s"] = 45.3
    s["entities"]["lid"]["position"][0] = 0.2
    s["entities"]["lid"]["support_contact_n"]["jar"] = 0.0
    task.update(s, 0.002)
    assert task.handling.violation is None
    obj["position"] = [-0.121, 0, 0.886]
    s["entities"]["lid"]["position"][0] = 0.0
    s["entities"]["lid"]["support_contact_n"]["jar"] = 0.1
    s["sim_time_s"] += 0.002
    task.update(s, 0.002)
    flags = task.geometric_conditions(s)
    assert flags["in_jar"] and not flags["lid_open"]
    observed_waiting = False
    for _ in range(1200):
        task.latest = task.model.step(0.05, **flags)
        s["sim_time_s"] += 0.05
        if 1.0 <= task.latest["sustained_reaction_s"] < 5.0:
            # Removing partial time rewards does not remove the native five-second goal.
            assert not task.latest["success"]
            waiting = task.evaluate(s)
            assert str(waiting.status) == "running"
            assert "score_r5" not in waiting.metrics
            observed_waiting = True
        if task.latest["success"]:
            break
    assert observed_waiting and task.model.config["required_sustained_reaction_s"] == 5.0
    assert task.latest["success"]
    result = task.evaluate(s)
    assert str(result.status) == "success" and result.score == 100
    assert result.metrics["score_gauze"] == 15
    assert not task._native_score_report["confirmed_violations"]
    assert "r5" not in task._native_score_report["components"]
