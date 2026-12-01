"""Production stage predicates on scripted measured states, not robot rollouts."""

from copy import deepcopy

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.cup_bounce import CupBounceTask
from rbench.task.tasks.cup_search import Task as SearchTask

BASKET_FLOOR_PAIR = (
    "/World/Objects/ball/ContactSphere",
    "/World/Objects/collector/Visual/Floor/Cube_001",
)


def body(position, support=None):
    return dict(
        position=list(position),
        velocity=[0, 0, 0],
        angular_velocity=[0, 0, 0],
        rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        half_size=[0.02] * 3,
        grasped=False,
        contact_force_n={"robot_n": 0},
        support_contact_n={support: 1} if support else {},
        support_contact_force_w={support: [0, 0, 1]} if support else {},
    )


def scene():
    task = object.__new__(CupBounceTask)
    task.config = OmegaConf.create(dict(ball_id="ball", release_start_s=1.0, required_dwell_s=0.6))
    task.board_ids = ["reflector"]
    task.clearing_ids = ()
    task.collector_interior = [0.1, 0.1]
    task.collector_bounds = [[-0.1, 0.1], [-0.1, 0.1]]
    task.collector_contact_tolerance = 0.0
    task.loading_position = [-0.15, -0.09, 0.94]
    task.reset_state()
    search = object.__new__(SearchTask)
    search.config = OmegaConf.create(
        dict(
            required_dwell_s=0.5,
            angular_speed_rad_s=0.06,
            drive_damping_nm_s=0.12,
            drive_torque_limit_nm=0.025,
            fail_ball_escape=True,
        )
    )
    search.clearing_ids = ()
    search.hidden_cup = "cup0"
    search.reset_state()
    task.search = search
    entities = {
        "ball": body([0.08, 0.4, 0.87], "turntable"),
        "turntable": dict(
            body([0, 0.4, 0.835]), angle_rad=0, angular_velocity_rad_s=0, floor_z=0.847
        ),
        "ramp": body([-0.15, -0.1, 0.913]),
        "collector": dict(body([0.2, -0.44, 0.8]), floor_z=0.81),
        "reflector": body([-0.28, -0.57, 0.8], "table_support"),
        "table_support": {"floor_z": 0.8},
        "cup0": body([0.08, 0.4, 0.90], "turntable"),
        "cup1": body([-0.08, 0.4, 0.90], "turntable"),
        "pad0": dict(body([-0.33, 0.28, 0.8]), floor_z=0.8),
        "pad1": dict(body([-0.33, 0.52, 0.8]), floor_z=0.8),
    }
    entities["turntable"]["half_size"] = [0.18, 0.18, 0.012]
    return task, dict(
        sim_time_s=0.0,
        entities=entities,
        robot_contact_history={},
        robot_indirect_contact_history={},
    )


def observe(task, state, now, update=True):
    state["sim_time_s"] = now
    if update:
        task.update(state, 0.005)
    return task.evaluate(state)


def find_and_capture(task, state):
    for i in range(2):
        cup = state["entities"][f"cup{i}"]
        cup.update(grasped=True, contact_force_n={"robot_n": 1})
        observe(task, state, 0.03 * i)
        cup["position"][2] += 0.12
        observe(task, state, 0.03 * i + 0.01)
        pad = f"pad{i}"
        cup.update(body([*state["entities"][pad]["position"][:2], 0.83], pad))
        observe(task, state, 0.03 * i + 0.02)
    ball = state["entities"]["ball"]
    ball.update(
        grasped=True, contact_force_n={"robot_n": 1, "left_finger_n": 0.3, "right_finger_n": 0.3}
    )
    state["robot_contact_history"] = {"ball": {"physics_steps": 7}}
    result = observe(task, state, 0.1)
    assert result.metrics["score_revealed"] == result.metrics["score_captured"] == 10


def load(task, state):
    find_and_capture(task, state)
    state["entities"]["ball"].update(body(task.loading_position, "ramp"))
    assert observe(task, state, 0.2).metrics["score_loaded"] == 0
    assert observe(task, state, 0.5).metrics["score_loaded"] == 20


def land(task, state, now=1.2):
    state["entities"]["ball"].update(body([0.2, -0.44, 0.83], "collector"))
    state["contact_pairs"] = [BASKET_FLOOR_PAIR]
    return observe(task, state, now)


@pytest.mark.parametrize("bounce", [False, True])
def test_full_chronology_supports_both_legal_paths(bounce):
    task, state = scene()
    load(task, state)
    assert observe(task, state, 1.0).status == TaskStatus.RUNNING
    assert task.release_verified
    if bounce:
        state["entities"]["ball"]["support_contact_n"] = {"reflector": 0.1}
        observe(task, state, 1.1)
    assert land(task, state).status == TaskStatus.RUNNING
    assert observe(task, state, 1.79).status == TaskStatus.RUNNING
    result = observe(task, state, 1.81)
    assert (result.status, result.score) == (TaskStatus.SUCCESS, 100)
    assert result.metrics["score_bounce"] == (20 if bounce else 0)
    assert sum(v for k, v in result.metrics.items() if k.startswith("score_")) == 100


@pytest.mark.parametrize(
    "shortcut", ["direct_basket", "pass_over_ramp", "held_on_ramp", "removed_at_gate"]
)
def test_cannot_skip_or_revoke_the_ramp_handoff(shortcut):
    task, state = scene()
    if shortcut == "removed_at_gate":
        load(task, state)
    else:
        find_and_capture(task, state)
    ball = state["entities"]["ball"]
    if shortcut in {"direct_basket", "removed_at_gate"}:
        ball.update(body([0.2, -0.44, 0.83], "collector"))
    else:
        ball.update(body(task.loading_position, "ramp" if shortcut == "held_on_ramp" else None))
        ball["grasped"] = shortcut == "held_on_ramp"
    result = observe(task, state, 1.0)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "ball_not_loaded_before_release"
    assert result.metrics["score_collected"] == 0


@pytest.mark.parametrize(
    "evidence", ["grasp", "force", "robot_contact_history", "robot_indirect_contact_history"]
)
def test_post_gate_manipulation_fails_and_keeps_only_earlier_credit(evidence):
    task, state = scene()
    load(task, state)
    before = observe(task, state, 1.0).score
    if evidence == "grasp":
        state["entities"]["ball"]["grasped"] = True
    elif evidence == "force":
        state["entities"]["ball"]["contact_force_n"]["robot_n"] = 0.001
    else:
        count = state[evidence].get("ball", {}).get("physics_steps", 0)
        state[evidence] = {"ball": {"physics_steps": count + 1}}
    result = observe(task, state, 1.1, update=False)
    assert result.reason == "ball_manipulated_after_release"
    assert result.score == before
    assert land(task, state) == result


def test_held_board_impact_then_release_does_not_earn_bounce():
    task, state = scene()
    load(task, state)
    observe(task, state, 1.0)
    board = state["entities"]["reflector"]
    board["grasped"] = True
    state["entities"]["ball"]["support_contact_n"] = {"reflector": 0.1}
    observe(task, state, 1.1)
    board["grasped"] = False
    result = observe(task, state, 1.11)
    assert result.metrics["score_bounce"] == 0
    # Native indirect history is the separate evidence that makes the episode fail.
    state["robot_indirect_contact_history"] = {"ball": {"physics_steps": 1}}
    assert observe(task, state, 1.12).status == TaskStatus.FAILURE


def test_cups_and_ball_must_be_ready_throughout_final_dwell():
    task, state = scene()
    load(task, state)
    observe(task, state, 1.0)
    cup = state["entities"]["cup0"]
    cup["support_contact_n"] = {}
    land(task, state)
    assert observe(task, state, 2.0).status == TaskStatus.RUNNING
    cup["support_contact_n"] = {"pad0": 1}
    assert observe(task, state, 2.1).status == TaskStatus.RUNNING
    assert observe(task, state, 2.69).status == TaskStatus.RUNNING
    assert observe(task, state, 2.71).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("fault", ["no_force", "missing_history", "nan", "side_support", "outside"])
def test_incomplete_or_invalid_landing_evidence_cannot_succeed(fault):
    task, state = scene()
    load(task, state)
    observe(task, state, 1.0)
    ball = state["entities"]["ball"]
    ball.update(body([0.2, -0.44, 0.83], "collector"))
    if fault == "no_force":
        del ball["contact_force_n"]
    elif fault == "missing_history":
        del state["robot_contact_history"]
    elif fault == "nan":
        ball["position"][0] = float("nan")
    elif fault == "side_support":
        ball["support_contact_force_w"]["collector"] = [1, 0, 0]
    else:
        ball["position"][0] += 0.081
    for now in (1.2, 1.81):
        result = observe(task, state, now)
        assert result.status != TaskStatus.SUCCESS
        assert result.metrics["score_collected"] == 0


def test_task_local_reset_does_not_change_other_environment_history():
    a, sa = scene()
    b, sb = scene()
    load(a, sa)
    load(b, sb)
    observe(b, sb, 1.0)
    saved = deepcopy(sb)
    a.reset_state()
    assert sb == saved and b.release_contact_counts == (7, 0)
    land(b, sb)
    assert observe(b, sb, 1.81).status == TaskStatus.SUCCESS
    assert not any(a._score_history.values()) and a.release_contact_counts is None


def test_brief_regrasp_before_gate_restarts_loading_confirmation():
    task, state = scene()
    load(task, state)
    state["robot_contact_history"]["ball"]["physics_steps"] += 1
    result = observe(task, state, 0.9)
    assert not task.loaded and result.metrics["score_loaded"] == 20
    assert observe(task, state, 1.0).reason == "ball_not_loaded_before_release"


def test_paired_live_snapshot_carries_independent_stage_contact_histories():
    from types import SimpleNamespace as NS

    from rbench.env.world import IsaacWorld

    world = object.__new__(IsaacWorld)
    world.robot = NS(get_state=dict)
    world.steps, world.physics_dt, world.profiled = 200, 0.005, False
    contacts = NS(
        get_pairs=list,
        point_pairs=(),
        loaded_point_paths=(),
        movable_paths={"ball": "ball"},
        get_robot_contacts=lambda: {"ball": {"physics_steps": 7}},
        get_robot_indirect_contacts=lambda: {"ball": {"physics_steps": 1}},
    )
    world.scene = NS(
        rays=None, contact_pairs=contacts, get_state_pair=lambda robot, offset: ({}, {})
    )
    raw, local = world.get_state_pair((2, 0, 0), include_contact_history=False)
    assert local["robot_contact_history"]["ball"]["physics_steps"] == 7
    assert local["robot_indirect_contact_history"]["ball"]["physics_steps"] == 1
    local["robot_contact_history"]["ball"]["physics_steps"] = 0
    assert raw["robot_contact_history"]["ball"]["physics_steps"] == 7


@pytest.mark.parametrize(
    ("x", "y", "accepted"),
    [
        (0, 0, True),
        (-0.082, 0, True),
        (-0.103, 0, False),
        (0.079, 0, True),
        (0, -0.0799, True),
        (0, 0.082, False),
    ],
)
@pytest.mark.parametrize("yaw", [0.0, 0.7, 1.57])
def test_wire_basket_uses_measured_asymmetric_local_bounds(x, y, accepted, yaw):
    import math

    import numpy as np

    task, state = scene()
    task.collector_bounds = [[-0.101, 0.0978], [-0.0978, 0.0978]]
    task.collector_contact_tolerance = 0.001
    rotation = np.array(
        [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
    )
    basket = state["entities"]["collector"]
    basket["rotation"] = rotation.tolist()
    ball = state["entities"]["ball"]
    ball.update(
        body((np.asarray(basket["position"]) + rotation @ [x, y, 0.028]).tolist(), "collector")
    )
    ball["half_size"] = [0.018] * 3
    state["contact_pairs"] = [BASKET_FLOOR_PAIR]
    assert bool(task.ball_collected(state)) == accepted


def test_native_landing_observations_match_geometric_acceptance():
    import json
    from pathlib import Path

    data = json.loads(
        (Path(__file__).parents[1] / "fixtures/cup_bounce_native_landing.json").read_text()
    )
    task, state = scene()
    task.collector_bounds = data["collector_bounds_xy_m"]
    task.collector_contact_tolerance = data["contact_tolerance_m"]
    state["entities"]["collector"] = dict(body([0, 0, 0]), floor_z=data["collector_floor_height_m"])
    # These historical samples contain support forces but no collider paths.
    state["contact_pairs"] = [BASKET_FLOOR_PAIR]
    accepted = 0
    for case in data["cases"]:
        ball = body(case["final_local_position"], "collector")
        ball["half_size"] = [data["ball_radius_m"]] * 3
        ball["velocity"] = case["final_velocity"]
        ball["support_contact_force_w"]["collector"] = case["final_support_force"]
        state["entities"]["ball"] = ball
        expected = not any(key in case["case"] for key in ("negative_x_outer", "flyover"))
        assert bool(task.ball_collected(state)) == expected, case["case"]
        accepted += expected
    assert accepted == 12


@pytest.mark.parametrize("history_key", CupBounceTask._history_keys)
def test_missing_history_breaks_continuous_loading_confirmation(history_key):
    task, state = scene()
    load(task, state)
    saved = state.pop(history_key)
    observe(task, state, 0.9)
    assert not task.loaded
    state[history_key] = saved
    result = observe(task, state, 1.0)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "ball_not_loaded_before_release"
    assert result.metrics["score_loaded"] == 20


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "held_before",
        "moving_before",
        "unsupported_before",
        "held_at_impact",
        "missing_release",
        "stale",
        "infinite_force",
    ],
)
def test_supported_board_recoil_does_not_erase_a_valid_new_impact(fault):
    task, state = scene()
    load(task, state)
    observe(task, state, 1.0)
    board = state["entities"]["reflector"]
    if fault == "held_before":
        board["grasped"] = True
    elif fault == "moving_before":
        board["velocity"] = [0.1, 0, 0]
    elif fault == "unsupported_before":
        board["support_contact_n"] = {}
    observe(task, state, 1.55)
    board["grasped"] = fault == "held_at_impact"
    # Measured CPU PhysX board recoil from a real 18 mm sphere impact.
    board["velocity"] = [-0.09127654880285263, -0.12511755526065826, 0.006035498809069395]
    if fault == "missing_release":
        board.pop("contact_force_n")
    state["entities"]["ball"]["support_contact_n"] = {
        "reflector": float("inf") if fault == "infinite_force" else 9.04
    }
    result = observe(task, state, 1.60 if fault == "stale" else 1.555)
    assert result.metrics["score_bounce"] == (20 if fault is None else 0)
