from math import cos, radians, sin
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench.evaluation.native import task_score
from rbench.runtime.environment import RBenchEnvironment
from rbench.task.base import TaskStatus
from rbench.task.tasks import w_u07, water_cup_rescue


@pytest.fixture
def release(monkeypatch):
    mug = {
        "handle_hole_outline_xz_m": [(-0.01, -0.01), (0.01, -0.01), (0.01, 0.01), (-0.01, 0.01)],
        "handle_hole_center_m": (0.0, 0.0, 0.0),
        "handle_half_thickness_m": 0.005,
        "handle_colliders": ["handle"],
    }
    rack = {
        "target_peg": {
            "start_m": (0.0, -0.03, 0.0),
            "axis": (0.0, 1.0, 0.0),
            "length_m": 0.065,
            "radius_m": 0.004,
            "collider": "peg",
        },
        "tray_colliders": ["tray"],
    }
    monkeypatch.setattr(w_u07.Task, "mug_info", property(lambda task: mug))
    monkeypatch.setattr(w_u07.Task, "rack_info", property(lambda task: rack))
    monkeypatch.setattr(w_u07.Task, "_rack_for_evaluation", lambda task: rack)
    task = w_u07.Task.__new__(w_u07.Task)
    task.config = OmegaConf.create({"required_dwell_s": 0.5, "departure_y_m": 0.65})
    task.cup_initial_position = (0.0, 0.0, 0.81)
    task.current, task.since, task.completed = {}, {}, {}
    task.outcome = None
    rotation = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    state = {
        "entities": {
            "part0": {
                "position": (0.0, 0.0, 1.0),
                "rotation": rotation,
                "link_velocity": (0.0, 0.0, 0.0),
            },
            "carrier0": {
                "position": (0.0, 0.0, 1.0),
                "rotation": rotation,
                "velocity": (0.0, 0.0, 0.0),
            },
        },
        "assembly": {
            "paths": {"part0": "/World/Cup", "carrier0": "/World/Rack"},
            "robot_path": "/World/Robot",
        },
        "robot": {"finger_mid_position": (0.0, -0.3, 1.0)},
        "contact_pairs": [("/World/Cup/handle", "/World/Rack/peg")],
    }
    task.pickup_baseline_z = 0.80
    return task, state


def observe(task, state, now):
    state["sim_time_s"] = now
    return task.evaluate(state).status


@pytest.mark.parametrize("finger_gap", [0.05, 0.06, None])
def test_contact_free_cup_passes_without_panda_opening(release, finger_gap):
    task, state = release
    if finger_gap is not None:
        state["robot"]["finger_gap"] = finger_gap

    assert task.expert_condition("hook_released", state, {}, {})
    assert observe(task, state, 0.0) == TaskStatus.RUNNING
    assert observe(task, state, 0.5) == TaskStatus.RUNNING
    assert observe(task, state, 2.495) == TaskStatus.RUNNING
    assert observe(task, state, 2.5) == TaskStatus.SUCCESS


@pytest.mark.parametrize("object_path", ["/World/Cup/body", "/World/Rack/peg", "/World/Tray/tray"])
@pytest.mark.parametrize(("contact_time", "earned"), [(0.25, 0), (1.0, 55)])
def test_non_finger_robot_contact_resets_both_timers(release, object_path, contact_time, earned):
    task, state = release
    state["robot"]["finger_gap"] = 0.08
    state["assembly"]["paths"]["tray0"] = "/World/Tray"
    assert observe(task, state, 0.0) == TaskStatus.RUNNING
    if earned:
        assert observe(task, state, 0.5) == TaskStatus.RUNNING
        assert "released_hook" in task.since

    state["contact_pairs"].append(("/World/Robot/link_4/collider", object_path))
    assert not task.expert_condition("hook_released", state, {}, {})
    for now in (contact_time, 3.75):
        result = task.evaluate(dict(state, sim_time_s=now))
        assert result.status == TaskStatus.RUNNING
        assert result.score == earned
        assert not task.since

    state["contact_pairs"].pop()
    assert observe(task, state, 4.0) == TaskStatus.RUNNING
    assert observe(task, state, 4.5) == TaskStatus.RUNNING
    assert observe(task, state, 6.495) == TaskStatus.RUNNING
    result = task.evaluate(dict(state, sim_time_s=6.5))
    assert result.status == TaskStatus.SUCCESS
    assert result.score == 100


def test_dropped_cup_revokes_hanging_credit_until_rehang_qualifies(release):
    task, state = release
    assert observe(task, state, 0.0) == TaskStatus.RUNNING
    assert observe(task, state, 0.5) == TaskStatus.RUNNING
    milestone = {"part_0_slot_0": 0.5}
    assert task.completed == milestone

    cup = state["entities"]["part0"]
    hanging_position = cup["position"]
    hanging_contacts = state["contact_pairs"]
    cup["position"] = (0.0, 0.0, 0.50)
    state["contact_pairs"] = []
    assert observe(task, state, 1.0) == TaskStatus.RUNNING
    assert not task.since
    assert not task.completed
    dropped = task.evaluate(state)
    assert dropped.score == dropped.metrics["score_cup_hanging"] == 0

    cup["position"] = hanging_position
    state["contact_pairs"] = hanging_contacts
    assert observe(task, state, 1.5) == TaskStatus.RUNNING
    assert task.evaluate(state).score == 0
    assert observe(task, state, 2.0) == TaskStatus.RUNNING
    assert task.evaluate(state).score == 55
    assert task.completed == {"part_0_slot_0": 2.0}
    assert observe(task, state, 3.995) == TaskStatus.RUNNING
    assert observe(task, state, 4.0) == TaskStatus.SUCCESS
    assert task.evaluate(state).score == 100


def test_dropped_cup_after_departure_fails_the_window(release):
    task, state = release
    assert observe(task, state, 0.0) == TaskStatus.RUNNING
    assert observe(task, state, 0.5) == TaskStatus.RUNNING

    state["entities"]["part0"]["position"] = (0.0, 0.0, 0.50)
    state["entities"]["carrier0"]["position"] = (0.0, 0.651, 1.0)
    state["contact_pairs"] = []
    assert observe(task, state, 1.0) == TaskStatus.FAILURE
    assert task.outcome.reason == "missed_window"
    assert task.outcome.score == 0
    assert not task.completed
    assert task_score(task.outcome, task.subtask_weights)["points"] == {
        "cup_picked_up": 0,
        "cup_hanging": 0,
        "completion": 0,
    }


def test_hanging_score_keeps_unobserved_pickup_separate_at_success(release):
    task, state = release
    assert observe(task, state, 0.0) == TaskStatus.RUNNING
    hanging = task.evaluate(dict(state, sim_time_s=0.5))
    score = task_score(hanging, task.subtask_weights)
    assert score["points"] == {"cup_picked_up": 0, "cup_hanging": 55, "completion": 0}
    assert score["checks"] == {"cup_picked_up": False, "cup_hanging": True, "completion": False}
    assert score["completion_adjustment"] == 0

    success = task.evaluate(dict(state, sim_time_s=2.5))
    assert task.evaluate(dict(state, sim_time_s=3.0)) is success
    final = task_score(success, task.subtask_weights)
    assert final["points"] == {"cup_picked_up": 0, "cup_hanging": 55, "completion": 30}
    assert final["checks"] == {"cup_picked_up": False, "cup_hanging": True, "completion": True}
    assert final["completion_adjustment"] == 15
    assert sum(final["points"].values()) + final["completion_adjustment"] == final["total"] == 100


def test_shallow_hook_keeps_credit_until_peg_clears_the_handle(release):
    task, state = release
    assert observe(task, state, 0.0) == TaskStatus.RUNNING
    assert task.evaluate(dict(state, sim_time_s=0.5)).score == 55
    cup = state["entities"]["part0"]
    tip_y = 0.035

    # The tip still crosses the midplane by 0.8 mm, below the 1 mm dwell gate.
    cup["position"] = (0.0, tip_y - 0.0008, 1.0)
    assert task.evaluate(dict(state, sim_time_s=0.505)).score == 55
    assert not task.since

    # The tip can retreat past the midplane and still sit inside the thick handle.
    cup["position"] = (0.0, tip_y + 0.0008, 1.0)
    state["contact_pairs"] = []
    assert task.evaluate(dict(state, sim_time_s=0.510)).score == 55

    # A side/tip touch alone cannot preserve credit after full withdrawal.
    cup["position"] = (0.0, tip_y + 0.0051, 1.0)
    state["contact_pairs"] = [("/World/Cup/handle", "/World/Rack/peg")]
    assert task.evaluate(dict(state, sim_time_s=0.515)).score == 0


def test_hook_only_lift_earns_full_success_score(release):
    task, state = release
    for now, status, score in [
        (0.0, TaskStatus.RUNNING, 0),
        (0.5, TaskStatus.RUNNING, 55),
        (2.495, TaskStatus.RUNNING, 55),
        (2.5, TaskStatus.SUCCESS, 100),
        (3.0, TaskStatus.SUCCESS, 100),
    ]:
        assert observe(task, state, now) == status
        result = task.evaluate(state)
        assert result.score == score
    assert result.metrics["score_cup_picked_up"] == 0
    assert result.metrics["score_cup_hanging"] == 55
    assert result.metrics["score_completion"] == 30
    assert result.metrics["score_completion_adjustment"] == 15
    assert "cup_picked_up" not in task.completed


def test_cup_contact_with_independent_tray_blocks_hanging(release):
    task, state = release
    state["assembly"]["paths"]["tray0"] = "/World/Tray"
    state["contact_pairs"].append(("/World/Cup/body", "/World/Tray/tray"))
    assert observe(task, state, 0.0) == TaskStatus.RUNNING
    assert observe(task, state, 2.5) == TaskStatus.RUNNING
    assert not task.completed

    state["contact_pairs"].pop()
    assert observe(task, state, 3.0) == TaskStatus.RUNNING
    assert observe(task, state, 3.5) == TaskStatus.RUNNING
    assert observe(task, state, 5.5) == TaskStatus.SUCCESS


@pytest.fixture
def transported_cup(release):
    task, state = release
    task.config.tray_variant = "U01"
    task.config.carrier_speed_m_s = 0.009
    task._clear_operation()
    rack = state["entities"]["carrier0"]
    rack["support_contact_force_w"] = {"tray0": (0.0, 0.0, 4.0)}
    state["entities"]["tray0"] = {
        "position": (0.0, 0.0, 0.8),
        "rotation": rack["rotation"],
        "support_contact_force_w": {"conveyor": (0.0, 0.0, 7.0)},
    }
    state["assembly"]["paths"]["tray0"] = "/World/Tray"
    return task, state


@pytest.mark.parametrize(
    ("tilt_deg", "rack_speed", "rack_support", "belt_support", "passes"),
    [
        (4.9, 0.009, 4.0, 7.0, True),
        (5, 0.009, 4.0, 7.0, False),
        (5.1, 0.009, 4.0, 7.0, False),
        (96, 0.009, 4.0, 7.0, False),
        (0, 0.0, 4.0, 7.0, False),
        (0, 0.009, 0.0, 7.0, False),
        (0, 0.009, 4.0, 0.0, False),
    ],
)
def test_rack_transport_gates_hanging(
    transported_cup, tilt_deg, rack_speed, rack_support, belt_support, passes
):
    task, state = transported_cup
    cup, rack, tray = (state["entities"][name] for name in ("part0", "carrier0", "tray0"))
    c, s = cos(radians(tilt_deg)), sin(radians(tilt_deg))
    cup["rotation"] = rack["rotation"] = ((1, 0, 0), (0, c, -s), (0, s, c))
    rack["support_contact_force_w"]["tray0"] = (2.0, 0.0, rack_support)
    tray["support_contact_force_w"]["conveyor"] = (2.0, 0.0, belt_support)
    for step in range(301):
        now = step / 100
        cup["position"] = rack["position"] = (0.0, rack_speed * now, 1.0)
        tray["position"] = (0.0, 0.009 * now, 0.8)
        result = task.evaluate(dict(state, sim_time_s=now))
    assert task.rack_transport["valid"] is passes
    assert result.status == (TaskStatus.SUCCESS if passes else TaskStatus.RUNNING)
    assert result.score == (100 if passes else 0)


def test_rack_slipping_on_moving_tray_clears_dwell_but_keeps_hanging_points(transported_cup):
    task, state = transported_cup
    cup, rack, tray = (state["entities"][name] for name in ("part0", "carrier0", "tray0"))
    for step in range(301):
        now = step / 100
        cup["position"] = rack["position"] = (0.0, 0.009 * min(now, 1.0), 1.0)
        tray["position"] = (0.0, 0.009 * now, 0.8)
        result = task.evaluate(dict(state, sim_time_s=now))
    assert result.status == TaskStatus.RUNNING
    assert result.score == 55
    assert not task.since


@pytest.mark.parametrize(
    ("tray_speed", "rack_speed", "qualifies"),
    [
        (0.0, 0.0, False),
        (-0.009, -0.009, False),
        (0.00449, 0.00451, False),
        (0.00451, 0.00449, False),
        (0.00451, 0.00451, True),
    ],
)
def test_rack_and_tray_each_need_forward_progress(
    transported_cup, tray_speed, rack_speed, qualifies
):
    task, state = transported_cup
    cup, rack, tray = (state["entities"][name] for name in ("part0", "carrier0", "tray0"))
    for step in range(301):
        now = step / 100
        cup["position"] = rack["position"] = (0.0, rack_speed * now, 1.0)
        tray["position"] = (0.0, tray_speed * now, 0.8)
        result = task.evaluate(dict(state, sim_time_s=now))
    assert result.status == (TaskStatus.SUCCESS if qualifies else TaskStatus.RUNNING)
    assert result.score == (100 if qualifies else 0)


def test_stopped_tray_and_rack_restart_dwell_on_resuming(transported_cup):
    task, state = transported_cup
    cup, rack, tray = (state["entities"][name] for name in ("part0", "carrier0", "tray0"))
    for now, distance, expected_score in (
        (0.0, 0.0, 0),
        (0.25, 0.00225, 0),
        (0.75, 0.00675, 55),
        (1.0, 0.00675, 55),
        (2.0, 0.00675, 55),
        (2.25, 0.009, 55),
        (2.75, 0.0135, 55),
        (4.75, 0.0315, 100),
    ):
        cup["position"] = rack["position"] = (0.0, distance, 1.0)
        tray["position"] = (0.0, distance, 0.8)
        result = task.evaluate(dict(state, sim_time_s=now))
        assert result.score == expected_score
        if now == 2.0:
            assert not task.since
    assert result.status == TaskStatus.SUCCESS


def test_detachment_revokes_hanging_points_even_if_transport_is_invalid(transported_cup):
    task, state = transported_cup
    cup, rack, tray = (state["entities"][name] for name in ("part0", "carrier0", "tray0"))
    for time in (0.0, 0.25, 0.75):
        distance = task.config.carrier_speed_m_s * time
        cup["position"] = rack["position"] = (0.0, distance, 1.0)
        tray["position"] = (0.0, distance, 0.8)
        assert observe(task, state, time) == TaskStatus.RUNNING
    assert task.evaluate(state).score == 55

    rack["support_contact_force_w"].clear()
    cup["position"] = (0.0, 0.0, 0.5)
    assert observe(task, state, 1.0) == TaskStatus.RUNNING
    assert task.evaluate(state).score == 0
    assert not task.completed


@pytest.mark.parametrize(
    ("rise_mm", "left_n", "right_n", "neighbor", "expected_score"),
    [
        (19, 0.11, 0.11, None, 0),
        (20, 0.11, 0.11, None, 15),
        (21, 0.11, 0.11, None, 15),
        (21, 0.09, 0.11, None, 0),
        (21, 0.1, 0.11, None, 0),
        (21, 0.11, 0.09, None, 0),
        (21, 0.11, 0.1, None, 0),
        (21, 0.0, 0.0, "/World/Rack/peg", 0),
        (21, 0.11, 0.11, "/World/Rack/peg", 15),
        (21, 0.11, 0.11, "/World/Table/collider", 15),
    ],
)
def test_pickup_score_boundaries(release, rise_mm, left_n, right_n, neighbor, expected_score):
    task, state = release
    cup = state["entities"]["part0"]
    cup["position"] = (0.0, 0.0, task.pickup_baseline_z + rise_mm / 1000)
    cup["contact_force_n"] = {"left_finger_n": left_n, "right_finger_n": right_n}
    cup["grasped"] = min(left_n, right_n) > 0.1
    state["contact_pairs"] = (
        [("/World/Robot/finger", "/World/Cup/body")] if left_n or right_n else []
    )
    if neighbor:
        state["contact_pairs"].append((neighbor, "/World/Cup/body"))
    assert task.evaluate(dict(state, sim_time_s=0.0)).score == expected_score


def test_robot_pickup_is_awarded_once_and_kept_during_rehang(release):
    task, state = release
    cup = state["entities"]["part0"]
    cup["contact_force_n"] = {"left_finger_n": 1.0, "right_finger_n": 1.0}
    state["contact_pairs"] = [("/World/Robot/finger", "/World/Cup/body")]
    cup["grasped"] = True
    pickup_z = task.pickup_baseline_z + task.pickup_rise_m
    cup["position"] = (0.0, 0.0, pickup_z)
    assert task.evaluate(dict(state, sim_time_s=0.4)).score == 15
    assert task.evaluate(dict(state, sim_time_s=0.5)).score == 15
    assert task.completed["cup_picked_up"] == 0.4

    cup["grasped"] = False
    cup["contact_force_n"] = None
    state["contact_pairs"] = [("/World/Cup/handle", "/World/Rack/peg")]
    cup["position"] = state["entities"]["carrier0"]["position"]
    assert task.evaluate(dict(state, sim_time_s=1.0)).score == 15
    assert task.evaluate(dict(state, sim_time_s=1.5)).score == 70

    state["contact_pairs"] = []
    cup["position"] = (0.0, 0.0, 0.5)
    assert task.evaluate(dict(state, sim_time_s=2.0)).score == 15
    cup["position"] = state["entities"]["carrier0"]["position"]
    state["contact_pairs"] = [("/World/Cup/handle", "/World/Rack/peg")]
    assert task.evaluate(dict(state, sim_time_s=3.0)).score == 15
    assert task.evaluate(dict(state, sim_time_s=3.495)).score == 15
    assert task.evaluate(dict(state, sim_time_s=3.5)).score == 70
    result = task.evaluate(dict(state, sim_time_s=5.5))
    assert result.status == TaskStatus.SUCCESS
    assert result.score == 100


def test_overspeed_restarts_dwell_without_revoking_hanging_points(release):
    task, state = release
    cup = state["entities"]["part0"]
    assert observe(task, state, 0.0) == TaskStatus.RUNNING
    assert observe(task, state, 0.5) == TaskStatus.RUNNING
    assert task.evaluate(state).score == 55

    cup["link_velocity"] = (0.051, 0.0, 0.0)
    assert observe(task, state, 1.0) == TaskStatus.RUNNING
    assert not task.since
    assert task.evaluate(state).score == 55

    cup["link_velocity"] = (0.0, 0.0, 0.0)
    for time in (1.5, 2.0, 2.5, 3.995):
        assert observe(task, state, time) == TaskStatus.RUNNING
        assert task.evaluate(state).score == 55
    assert observe(task, state, 4.0) == TaskStatus.SUCCESS
    assert task.evaluate(state).score == 100


def test_first_control_update_captures_the_settled_height_once(transported_cup):
    task, state = transported_cup
    task.config.start_after_s = 0.0
    task.config.carrier_speed_m_s = 0.009
    task.last_speed = None
    task.pickup_baseline_z = None
    state["sim_time_s"] = 0.0
    cup = state["entities"]["part0"]
    cup["position"] = (0.0, 0.0, 0.813)
    task.update(state, 0.005)
    assert task.pickup_baseline_z == 0.813
    cup["position"] = (0.0, 0.0, 0.840)
    task.update(dict(state, sim_time_s=0.005), 0.005)
    assert task.pickup_baseline_z == 0.813


def test_expert_abort_reports_current_w_u07_score(release, monkeypatch):
    task, state = release
    assert observe(task, state, 0.0) == TaskStatus.RUNNING
    assert observe(task, state, 0.5) == TaskStatus.RUNNING
    before = task.evaluate(state)
    assert before.score == 55
    slot = SimpleNamespace(
        task=task,
        state=state,
        result=before,
        expert=SimpleNamespace(failure="planner_failed"),
        motion=SimpleNamespace(status="failed"),
    )
    env = RBenchEnvironment.__new__(RBenchEnvironment)
    outcomes = []
    monkeypatch.setattr(env, "event", lambda *args, **kwargs: None)
    monkeypatch.setattr(env, "finish_slot", lambda _, outcome: outcomes.append(outcome))
    env._check_expert_failure(slot, now=0.5)
    assert outcomes == ["expert_failed"]
    assert slot.result == before


def test_water_cup_rescue_retains_its_opening_threshold(release):
    example, state = release
    task = water_cup_rescue.Task.__new__(water_cup_rescue.Task)
    task.paths = {"cup": "/World/Cup", "rack": "/World/Rack"}
    task.robot_path = "/World/Robot"
    task.mug_info = example.mug_info
    task.racks = {"peg": example.rack_info}
    state["entities"]["cup"] = state["entities"]["part0"]
    state["entities"]["rack"] = state["entities"]["carrier0"]
    state["robot"]["finger_gap"] = 0.0749
    assert task.evidence(state, "cup", "peg")["supported"]
    assert not task.evidence(state, "cup", "peg")["released_stable"]
    state["robot"]["finger_gap"] = 0.075
    assert task.evidence(state, "cup", "peg")["released_stable"]
