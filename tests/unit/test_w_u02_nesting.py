import json
from math import cos, radians, sin
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment
from rbench.task.base import BaseTask, TaskStatus
from rbench.task.tasks.w_u02 import Task

UP = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
ZERO = (0, 0, 0)
BASE = "/World/part0"
FLOOR = "/World/carrier5/body_floor/collision_0"
WALL = "/World/carrier5/body_wall_1/collision_0"


@pytest.fixture
def episode():
    task = object.__new__(Task)
    task.config = SimpleNamespace(required_dwell_s=0.5, departure_y_m=0.65)
    task.paths = {
        name: f"/World/{name}" for name in ("part0", "part1", "part2", "carrier5", "conveyor")
    }
    task.robot_path = "/World/Robot"
    task.slots = [{"entity_id": "carrier5", "floor_part": "body_floor", "moving": False}]
    task.goals = [(i, 0) for i in range(3)]
    task.outcome = None
    task.current, task.completed, task.since, task.accepted = {}, {}, {}, {}
    task._settle_anchors = {}
    state = {
        "entities": {
            "carrier5": {"position": (0, 0, 0.8), "rotation": UP, "velocity": ZERO},
            "conveyor": {"position": (0, 0, 0.8)},
        },
        "contact_pairs": [],
        "contact_points": [(BASE, FLOOR, (0.060, 0.036, 0.805), (0, 0, 1))],
        "sim_time_s": 0,
    }
    for i, parent in enumerate(("carrier5", "part0", "part1")):
        bowl = f"part{i}"
        state["entities"][bowl] = {
            "position": (0.060, 0.036, 0.8051 + i * 0.008),
            "rotation": UP,
            "velocity": ZERO,
            "link_velocity": ZERO,
        }
        contact = task.paths[parent] + ("/body_floor/collision_0" if i == 0 else "")
        state["contact_pairs"].append((task.paths[bowl], contact))
    return task, state


def evaluate(episode, now):
    task, state = episode
    state["sim_time_s"] = now
    return task.evaluate(state).status


def test_floor_and_wall_can_share_support_at_tray_edge(episode):
    task, state = episode
    state["contact_pairs"].append(("/World/part0", "/World/carrier5/body_wall_1/collision_0"))
    assert evaluate(episode, 0) == TaskStatus.RUNNING
    assert all(task.current.values())
    assert evaluate(episode, 0.5) == TaskStatus.SUCCESS


def test_all_stages_can_earn_full_score_in_the_same_window(episode):
    task, state = episode
    assert evaluate(episode, 0) == TaskStatus.RUNNING
    state["sim_time_s"] = 0.49
    assert task.evaluate(state).score == 0
    state["sim_time_s"] = 0.5
    result = task.evaluate(state)
    assert result.status == TaskStatus.SUCCESS
    assert result.reason == "assembly_complete"
    assert result.score == 100
    assert result.metrics == {
        "score_large_bowl": 20,
        "score_middle_bowl": 35,
        "score_small_bowl": 35,
        "score_completion": 10,
    }
    assert task.evaluate({}) is result


def test_a_step_checks_geometry_and_stability_once(episode, monkeypatch):
    task, state = episode
    shared_evaluate = Mock(wraps=BaseTask.evaluate)
    placement = Mock(wraps=task._placement)
    stability = Mock(wraps=task._placement_stable)
    monkeypatch.setattr(BaseTask, "evaluate", shared_evaluate)
    monkeypatch.setattr(task, "_placement", placement)
    monkeypatch.setattr(task, "_placement_stable", stability)

    assert evaluate(episode, 0) == TaskStatus.RUNNING
    shared_evaluate.assert_called_once_with(task, state)
    assert placement.call_count == stability.call_count == 3
    assert list(task.since.values()) == [0, 0, 0]


@pytest.mark.parametrize(
    ("small_z", "reason", "completed"),
    [
        (0.649, "object_lost", {}),
        (0.805, "missed_window", {"part_0_slot_0": 0.5, "part_1_slot_0": 0.5}),
    ],
)
def test_early_failure_keeps_valid_points_and_original_timer_order(
    episode, small_z, reason, completed
):
    task, state = episode
    state["entities"]["part2"]["grasped"] = True
    assert evaluate(episode, 0) == TaskStatus.RUNNING
    state["entities"]["part2"]["position"] = (0.06, 0.651, small_z)
    state["contact_pairs"].append((task.paths["part2"], task.paths["conveyor"]))
    state["sim_time_s"] = 0.5

    result = task.evaluate(state)
    assert (result.status, result.reason, result.score) == (TaskStatus.FAILURE, reason, 55)
    assert task.completed == completed
    assert task.evaluate({}) is result


def test_wu02_partial_score_is_an_integer_in_sdk_and_episode_json(episode, tmp_path):
    task, state = episode
    state["entities"]["part2"]["grasped"] = True
    assert evaluate(episode, 0) == TaskStatus.RUNNING
    state["sim_time_s"] = 0.5
    result = task.evaluate(state)

    env = object.__new__(RBenchEnvironment)
    env._manual = True
    env.expert_enabled = False
    env.factory = None
    env.seeds = (0,)
    env.config = OmegaConf.create(
        {
            "task_id": task.task_id,
            "run": {
                "mode": "offline",
                "max_env_steps": 200,
                "max_sim_time_s": 1,
                "control_hz": 20,
                "max_lag_s": 0.25,
            },
            "environment": {
                "scene": {"kind": "warehouse"},
                "simulation": {"physics_hz": 200},
                "camera": {"frequency_hz": 20},
            },
        }
    )
    env.renderer = None
    env.steps = 100
    slot = EnvironmentSlot(0, 0, task, None, None, tmp_path, log=True, result=result)
    slot.metrics.start = 1.0
    slot.state = {**state, "contact_pair_history": []}
    env.slots = [slot]

    info = env._info()
    assert info["score"].dtype.kind == "i"
    assert info["score"].tolist() == [55]
    env._archive_before_reset(slot)
    report_path = tmp_path / "episodes" / slot.episode_id / "result.json"
    archived_score = json.loads(report_path.read_text())["task_result"]["score"]
    assert type(archived_score) is int and archived_score == 55
    recorded = json.loads((report_path.parent / "episode_metrics.json").read_text())
    assert recorded["status"] == "unresolved"  # SDK reset during an unfinished episode
    assert recorded["task_score"]["total"] == 55
    assert sum(recorded["task_score"]["points"].values()) == 55


@pytest.mark.parametrize(("first_outside", "score"), [(0, 0), (1, 20), (2, 55)])
def test_each_stage_requires_every_bowl_below_it_inside_the_tray(episode, first_outside, score):
    task, state = episode
    state["entities"]["carrier5"]["position"] = (0.1, -0.1, 0.8)
    state["contact_points"] = [(BASE, FLOOR, (0.16, -0.04, 0.805), (0, 0, 1))]
    for i in range(3):
        item = state["entities"][f"part{i}"]
        item["position"] = (0.16, -0.030 if i >= first_outside else -0.040, item["position"][2])
    assert all(task.placement_good(state, i, 0) for i in (1, 2))
    assert evaluate(episode, 0) == TaskStatus.RUNNING
    state["sim_time_s"] = 0.5
    result = task.evaluate(state)
    assert result.status == TaskStatus.RUNNING
    assert result.score == score


def test_broken_middle_support_revokes_points_and_restarts_upper_timers(episode):
    task, state = episode
    small = state["entities"]["part2"]
    small["grasped"] = True
    assert evaluate(episode, 0) == TaskStatus.RUNNING
    state["sim_time_s"] = 0.5
    assert task.evaluate(state).score == 55

    middle_contact = state["contact_pairs"].pop(1)
    small["grasped"] = False
    state["sim_time_s"] = 0.6
    assert task.placement_good(state, 2, 0)
    result = task.evaluate(state)
    assert result.score == 20
    assert "part_1_slot_0" in task.completed
    assert not task.current["part_2_slot_0"]

    state["contact_pairs"].append(middle_contact)
    state["sim_time_s"] = 0.7
    assert task.evaluate(state).score == 20
    state["sim_time_s"] = 1.19
    assert task.evaluate(state).score == 20
    state["sim_time_s"] = 1.2
    assert task.evaluate(state).score == 100


@pytest.mark.parametrize(
    ("xy", "accepted"),
    [
        ((0.105, 0), True),
        ((0.108, 0), False),
        ((0, 0.065), True),
        ((0, 0.066), False),
        ((0.101, 0.064), False),
    ],
)
def test_base_foot_center_must_fit_inside_tray(episode, xy, accepted):
    task, state = episode
    state["entities"]["part0"]["position"] = (*xy, 0.805)
    assert task.placement_good(state, 0, 0) is accepted


@pytest.mark.parametrize(
    ("angle_deg", "expected_points"), [(33, 20), (89, 20), (90, 0), (91, 0), (180, 0)]
)
def test_base_with_inward_wall_contact_scores_only_when_opening_faces_up(
    episode, angle_deg, expected_points
):
    task, state = episode
    angle = radians(angle_deg)
    c = 0.0 if angle_deg == 90 else cos(angle)
    s = sin(angle)
    base = state["entities"]["part0"]
    base.update(
        position=(0.005, 0.057, 0.818),
        rotation=((1, 0, 0), (0, c, -s), (0, s, c)),
    )
    state["contact_pairs"][0] = (BASE, WALL)
    state["contact_points"] = [(BASE, WALL, (0.005, 0.070, 0.822), (0, -1, 0))]
    assert evaluate(episode, 0) == TaskStatus.RUNNING
    state["sim_time_s"] = 0.5
    assert task.evaluate(state).metrics["score_large_bowl"] == expected_points


def test_base_above_the_rim_can_score_with_stable_internal_contact(episode):
    task, state = episode
    base = state["entities"]["part0"]
    base["position"] = (0.060, 0.036, 0.82752)
    state["contact_pairs"][0] = (BASE, WALL)
    state["contact_points"] = [(BASE, WALL, (0.060, 0.070, 0.822), (0, -1, 0))]
    assert evaluate(episode, 0) == TaskStatus.RUNNING
    state["sim_time_s"] = 0.5
    assert task.evaluate(state).metrics["score_large_bowl"] == 20


def test_outer_wall_contact_does_not_count_as_inside_contact(episode):
    task, state = episode
    state["contact_pairs"][0] = (BASE, WALL)
    state["contact_points"] = [(BASE, WALL, (0.060, 0.076, 0.822), (0, 1, 0))]
    assert not task.placement_good(state, 0, 0)
    assert evaluate(episode, 0) == TaskStatus.RUNNING
    state["sim_time_s"] = 0.5
    assert task.evaluate(state).score == 0


def test_contact_under_outer_rim_does_not_count_as_inside_floor(episode):
    task, state = episode
    state["contact_points"] = [(BASE, FLOOR, (0.060, 0.073, 0.805), (0, 0, 1))]
    assert not task.placement_good(state, 0, 0)


@pytest.mark.parametrize("i", [1, 2])
@pytest.mark.parametrize(
    ("angle", "accepted"), [(44, True), (45, False), (46, False), (180, False)]
)
def test_upper_bowl_tilt_must_be_below_45_degrees(episode, i, angle, accepted):
    task, state = episode
    c, s = cos(radians(angle)), sin(radians(angle))
    state["entities"][f"part{i}"]["rotation"] = ((1, 0, 0), (0, c, -s), (0, s, c))
    assert task.placement_good(state, i, 0) is accepted


def test_nesting_uses_the_lower_bowls_frame_for_foot_height(episode):
    task, state = episode
    large, middle = (state["entities"][name] for name in ("part0", "part1"))
    c, s = cos(radians(33)), sin(radians(33))
    large["rotation"] = ((1, 0, 0), (0, c, -s), (0, s, c))
    x, y, z = large["position"]
    middle["position"] = (x, y + 0.045 * c - 0.040 * s, z + 0.045 * s + 0.040 * c)
    assert middle["position"][2] - z > 0.045
    assert task.placement_good(state, 1, 0)


def test_offset_stack_can_score_with_contact_and_without_force_data(episode):
    task, state = episode
    for i, x in enumerate((0.0, 0.045, 0.085)):
        bowl = state["entities"][f"part{i}"]
        bowl["position"] = (x, 0.036, bowl["position"][2])
    state["contact_points"] = [(BASE, FLOOR, (0, 0.036, 0.805), (0, 0, 1))]
    assert evaluate(episode, 0) == TaskStatus.RUNNING
    assert evaluate(episode, 0.5) == TaskStatus.SUCCESS
    assert task.outcome.score == 100


def test_flat_seating_uses_the_moved_trays_frame(episode):
    task, state = episode
    tray, base = (state["entities"][name] for name in ("carrier5", "part0"))
    c, s = cos(radians(12)), sin(radians(12))
    rotated = ((1, 0, 0), (0, c, -s), (0, s, c))
    tray.update(position=(0.18, -0.10, 0.8), rotation=rotated)
    base.update(
        position=(0.240, -0.10 + 0.036 * c - 0.0052 * s, 0.8 + 0.036 * s + 0.0052 * c),
        rotation=rotated,
    )
    state["contact_points"] = [(BASE, FLOOR, base["position"], (0, -s, c))]
    assert task.placement_good(state, 0, 0)


def test_cloned_environment_uses_local_tray_contact_points(episode):
    task, state = episode
    namespace = "/World/envs/env_1"
    offset = (2, 4, 1)
    for item in state["entities"].values():
        item["position"] = tuple(a + b for a, b in zip(item["position"], offset))
    state["contact_pairs"] = [
        (namespace + target.removeprefix("/World"), namespace + support.removeprefix("/World"))
        for target, support in state["contact_pairs"]
    ]
    state["contact_points"] = [
        (
            namespace + target.removeprefix("/World"),
            namespace + support.removeprefix("/World"),
            tuple(a + b for a, b in zip(point, offset)),
            normal,
        )
        for target, support, point, normal in state["contact_points"]
    ]
    state["robot"] = {}
    local = RBenchEnvironment._local_state(state, offset, namespace=namespace)
    assert local["contact_points"][0][:2] == (BASE, FLOOR)
    assert local["contact_points"][0][2] == pytest.approx((0.060, 0.036, 0.805))
    assert local["contact_points"][0][3] == (0, 0, 1)
    assert evaluate((task, local), 0) == TaskStatus.RUNNING
    assert evaluate((task, local), 0.5) == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "defect",
    [
        "no_tray_contact",
        "no_bowl_contact",
        "rim",
        "outside",
        "wrong_parent",
        "grasp",
    ],
)
def test_invalid_placement_never_starts_dwell(episode, defect):
    task, state = episode
    small = state["entities"]["part2"]
    if defect == "no_tray_contact":
        state["contact_points"] = []
    if defect == "no_bowl_contact":
        state["contact_pairs"].pop(2)
    if defect == "rim":
        small["position"] = (0.060, 0.036, 0.874)
    if defect == "outside":
        small["position"] = (0.115, 0.036, 0.822)
    if defect == "wrong_parent":
        state["contact_pairs"][2] = ("/World/part2", "/World/part0")
    if defect == "grasp":
        small["grasped"] = True
    assert evaluate(episode, 0) == TaskStatus.RUNNING
    assert evaluate(episode, 0.6) == TaskStatus.RUNNING
    assert not all(task.current.values())


def test_slow_slide_resets_the_shared_success_window(episode):
    task, state = episode
    assert evaluate(episode, 0) == TaskStatus.RUNNING
    for step in range(1, 12):
        for i in range(3):
            item = state["entities"][f"part{i}"]
            item["position"] = (0.060 + step * 0.002, *item["position"][1:])
            item["link_velocity"] = item["velocity"] = (0.020, 0, 0)
        assert evaluate(episode, step * 0.1) == TaskStatus.RUNNING
    assert len(task.completed) < 3
    state["contact_pairs"].pop(0)
    state["contact_points"].clear()
    assert evaluate(episode, 1.2) == TaskStatus.RUNNING
