from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from rbench.evaluation.native import task_score
from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment
from rbench.task.base import TaskStatus
from rbench.task.registry import task_config_path
from rbench.task.shared.assembly import AssemblyTask
from rbench.task.tasks.w_u03 import RecessGeometry, Task


@pytest.fixture
def episode():
    task = object.__new__(Task)
    task.config = OmegaConf.load(task_config_path("W-U03")).parameters
    goals = [(i, i) for i in range(3)]
    slots = [{"entity_id": f"carrier{i}", "moving": True, "source": False} for i in range(3)]
    task._set_entities([], slots, goals, [], 0)
    task._l_piece_id = "part2"
    state = {
        "entities": {
            **{f"part{i}": {"role": "movable", "position": [0, 0, 0.85]} for i in range(3)},
            **{f"carrier{i}": {"role": "mechanism", "position": [0, 0, 0.85]} for i in range(3)},
            "distractor_l_equal": {"role": "movable", "position": [0, 0, 0.82]},
            "clutter0": {"role": "movable", "position": [0, 0, 0.82]},
            "floor": {"role": "fixture", "position": [0, 0, 0]},
        }
    }

    def evaluate(now, good):
        state["sim_time_s"] = now
        return task.evaluate(state, placement_checks=dict(zip(goals, good, strict=True)))

    return task, state, evaluate


def test_past_old_departure_position_a_part_can_be_reseated(episode):
    task, state, evaluate = episode
    assert evaluate(0.0, [True, True, False]).status == TaskStatus.RUNNING
    assert evaluate(0.5, [True, True, False]).status == TaskStatus.RUNNING
    assert "part_0_slot_0" in task.completed

    state["entities"]["carrier0"]["position"][1] = 0.70
    assert evaluate(0.6, [False, True, True]).status == TaskStatus.RUNNING
    assert "part_0_slot_0" not in task.since
    assert evaluate(1.1, [False, True, True]).status == TaskStatus.RUNNING
    assert evaluate(2.0, [True, True, True]).status == TaskStatus.RUNNING
    assert evaluate(2.495, [True, True, True]).status == TaskStatus.RUNNING
    assert evaluate(2.5, [True, True, True]).status == TaskStatus.SUCCESS


def test_score_recomputes_after_disturbance_and_reaches_full_at_success(episode):
    task, _, evaluate = episode
    assert evaluate(0.0, [True, False, False]).score == 0
    assert evaluate(0.495, [True, False, False]).score == 0
    assert evaluate(0.5, [True, True, False]).score == 30
    assert evaluate(1.0, [True, True, False]).score == 60

    partial = evaluate(1.005, [False, True, False])
    assert partial.score == 30
    detail = task_score(partial, task.subtask_weights)
    assert detail["points"] == {
        "part_0_placed": 0,
        "part_1_placed": 30,
        "part_2_placed": 0,
        "completion": 0,
    }
    assert detail["checks"] == {name: points > 0 for name, points in detail["points"].items()}
    assert "part_0_slot_0" in task.completed
    assert evaluate(2.0, [True, True, False]).score == 30
    assert evaluate(2.495, [True, True, False]).score == 30
    assert evaluate(2.5, [True, True, True]).score == 60
    assert evaluate(2.995, [True, True, True]).score == 60

    result = evaluate(3.0, [True, True, True])
    assert (result.status, result.reason, result.score) == (
        TaskStatus.SUCCESS,
        "assembly_complete",
        100,
    )
    final = task_score(result, task.subtask_weights)
    assert final["points"] == task.subtask_weights
    assert final["points"]["completion"] == 10
    assert final["completion_adjustment"] == 0
    assert evaluate(3.005, [False, False, False]) is result


def test_l_piece_rim_check_follows_the_part_when_target_indices_change(episode, monkeypatch):
    task, state, _ = episode
    task._l_piece_id = "part0"
    task.paths = {name: f"/World/{name}" for name in state["entities"]}
    state["contact_pairs"] = []
    for i in (0, 2):
        state["entities"][f"part{i}"].update(rotation=np.eye(3), link_velocity=[0, 0, 0])
        state["entities"][f"carrier{i}"].update(
            rotation=np.eye(3), velocity=[0, 0, 0], floor_z=0.85
        )
        state["contact_pairs"].append(
            (task.paths[f"part{i}"], task.paths[f"carrier{i}"] + "/body_floor")
        )

    geometry = SimpleNamespace(
        projected_overlap=lambda *args: (1.0, 0.0),
        rim_colliders=(),
        contact_skin=0.0,
        rim=0.010,
        support=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.012]]),
    )
    monkeypatch.setattr(task, "_recess_geometry", lambda i, j: geometry)

    assert not task.placement_good(state, 0, 0)
    assert task._seating_status["part0"] == "L-piece above rim"
    assert task.placement_good(state, 2, 2)
    state["entities"]["part0"]["rotation"] = Rotation.from_euler("y", 4, degrees=True).as_matrix()
    assert not task.placement_good(state, 0, 0)
    assert task._seating_status["part0"] == "L-piece tilted"


@pytest.mark.parametrize("i, angles", [(0, (0, 2.9)), (0, (0, 4.1)), (1, (20, 4.1))])
def test_tool_scores_when_released_in_the_slot_despite_tilt_or_height(
    episode, monkeypatch, i, angles
):
    task, state, _ = episode
    part_id, slot_id = f"part{i}", f"carrier{i}"
    task.paths = {part_id: "/World/Tool", slot_id: "/World/Slot"}
    state["contact_pairs"] = [("/World/Tool", "/World/Slot/body_floor")]
    item, slot = state["entities"][part_id], state["entities"][slot_id]
    item["link_velocity"] = slot["velocity"] = [0, 0.009, 0]
    slot.update(rotation=np.eye(3), floor_z=0.85)
    geometry = SimpleNamespace(
        projected_overlap=lambda *args: (1.0, 0.0),
        rim_colliders=(),
        contact_skin=0.0,
        rim=0.010,
        support=np.array([[x, 0, z] for x in (-0.08, 0.08) for z in (0, 0.003)]),
    )
    monkeypatch.setattr(task, "_recess_geometry", lambda i, j: geometry)
    rotation = Rotation.from_euler("xy", angles, degrees=True)
    item["rotation"] = rotation.as_matrix()
    item["position"][2] = slot["floor_z"] - rotation.apply(geometry.support)[:, 2].min()
    other_goals = {goal: False for goal in task.goals if goal != (i, i)}

    def evaluate(now):
        state["sim_time_s"] = now
        return task.evaluate(state, placement_checks=other_goals)

    assert evaluate(0.0).score == 0
    assert evaluate(0.495).score == 0
    assert evaluate(0.5).score == 30
    assert task._seating_status[part_id] == "seated"


@pytest.mark.parametrize(
    "width_m, offset_m, reason",
    [
        (0.04, 0.001996, "seated"),
        (0.04, 0.002, "seated"),
        (0.04, 0.002004, "insufficient projected overlap"),
        (0.10, 0.00499, "seated"),
        (0.10, 0.005, "seated"),
        (0.10, 0.00501, "insufficient projected overlap"),
    ],
)
def test_projection_limits_control_dwell_score(episode, monkeypatch, width_m, offset_m, reason):
    task, state, _ = episode
    task.paths = {"part2": "/World/Piece", "carrier2": "/World/Slot"}
    state["contact_pairs"] = [("/World/Piece", "/World/Slot/body_floor")]
    opening = np.array([[0, 0], [width_m, 0], [width_m, 0.04], [0, 0.04]])
    points = np.column_stack((opening, np.zeros(4)))
    geometry = RecessGeometry(points, np.array([[0, 1, 2], [0, 2, 3]]), opening, 0.01)
    monkeypatch.setattr(task, "_recess_geometry", lambda i, j: geometry)
    item, slot = state["entities"]["part2"], state["entities"]["carrier2"]
    rotation = Rotation.from_euler("z", 12, degrees=True).as_matrix()
    slot.update(rotation=rotation, velocity=[0, 0.009, 0], floor_z=0.85)
    item.update(rotation=rotation, link_velocity=[0, 0.009, 0])
    other_goals = {(0, 0): False, (1, 1): False}

    def evaluate(time, offset=offset_m):
        state["sim_time_s"] = time
        slot["position"][1] = time * 0.009
        item["position"] = np.asarray(slot["position"]) + rotation @ [offset, 0, 0]
        return task.evaluate(state, placement_checks=other_goals)

    assert evaluate(0.0).score == 0
    assert evaluate(0.495).score == 0
    assert evaluate(0.5).score == (30 if reason == "seated" else 0)
    assert task._seating_status["part2"] == reason
    if width_m == 0.10 and reason == "seated":
        assert evaluate(0.505, 0.00501).score == 0
        assert task._seating_status["part2"] == "insufficient projected overlap"
        assert evaluate(0.510).score == 0
        assert evaluate(1.005).score == 0
        assert evaluate(1.010).score == 30


@pytest.mark.parametrize(
    "wall",
    ["basket_002/geometry", "body_floor/OriginalTray/Source/Collisions/east/geometry"],
)
def test_touching_only_the_outer_box_rim_resets_dwell(episode, monkeypatch, wall):
    task, state, _ = episode
    task.paths = {"part0": "/World/Tool", "carrier0": "/World/Slot/moving"}
    contacts = state["contact_pairs"] = [
        ("/World/Tool/Collision", "/World/Slot/moving/body_floor/Lining"),
        ("/World/Tool/Collision", "/World/Slot/moving/MatchedInsert/ClearanceCell000"),
        ("/World/Tool/Collision", f"/World/Slot/moving_other/{wall}"),
        ("/World/OtherTool/Collision", f"/World/Slot/moving/{wall}"),
    ]
    item, slot = state["entities"]["part0"], state["entities"]["carrier0"]
    item["link_velocity"] = slot["velocity"] = [0, 0.009, 0]
    slot["floor_z"] = 0.85
    geometry = SimpleNamespace(
        projected_overlap=lambda *args: (1.0, 0.0),
        rim_colliders={wall},
        contact_skin=0.0,
        rim=0.010,
    )
    monkeypatch.setattr(task, "_recess_geometry", lambda i, j: geometry)
    other_goals = {(1, 1): False, (2, 2): False}

    def evaluate(now):
        state["sim_time_s"] = now
        return task.evaluate(state, placement_checks=other_goals)

    assert evaluate(0.0).score == 0
    assert evaluate(0.5).score == 30
    contacts.append((f"/World/Slot/moving/{wall}", "/World/Tool/Collision"))
    assert evaluate(0.505).score == 0
    assert task._seating_status["part0"] == "box rim contact"
    contacts.pop()
    assert evaluate(0.510).score == 0
    assert evaluate(1.005).score == 0
    assert evaluate(1.010).score == 30


def test_upward_inner_ledge_support_resets_dwell_but_lateral_wall_contact_does_not(
    episode, monkeypatch
):
    task, state, _ = episode
    task.paths = {"part0": "/World/Tool", "carrier0": "/World/Slot"}
    state["contact_pairs"] = [
        ("/World/Tool/Collision", "/World/Slot/body_floor/Lining"),
        ("/World/Tool/Collision", "/World/Slot/MatchedInsert/ClearanceCell"),
    ]
    item, slot = state["entities"]["part0"], state["entities"]["carrier0"]
    item["link_velocity"] = slot["velocity"] = [0, 0.009, 0]
    slot["floor_z"] = 0.85
    slot["rotation"] = np.eye(3)
    geometry = SimpleNamespace(
        projected_overlap=lambda *args: (0.99, 0.0),
        rim_colliders=(),
        contact_skin=0.0,
        rim=0.010,
    )
    monkeypatch.setattr(task, "_recess_geometry", lambda i, j: geometry)
    points = [([0, 0, 0.85], [0, 0, 1]), ([0.04, 0, 0.86], [1, 0, 0])]
    item["support_contact_points_w"] = {"carrier0": points}

    def evaluate(now):
        state["sim_time_s"] = now
        return task.evaluate(state, placement_checks={(1, 1): False, (2, 2): False})

    assert evaluate(0.0).score == 0
    assert evaluate(0.5).score == 30
    points[1] = ([0.04, 0, 0.86], [0, 0, 1])
    assert evaluate(0.505).score == 0
    assert task._seating_status["part0"] == "inner ledge support"
    points[1] = ([0.04, 0, 0.86], [1, 0, 0])
    assert evaluate(0.510).score == 0
    assert evaluate(1.005).score == 0
    assert evaluate(1.010).score == 30


def test_projected_overlap_counts_overlaid_meshes_once_and_respects_a_concave_slot():
    opening = 0.04 * np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]])
    # The smaller mesh covers a point already in the large square's projection.
    # Its reversed winding must not subtract it or count it a second time.
    square = np.array([[0, 0, 0], [0.08, 0, 0], [0.08, 0.08, 0], [0, 0.08, 0]])
    overlay = square.copy() / 2
    overlay[:, 2] = 0.008
    faces = np.array([[0, 1, 2], [0, 2, 3], [6, 5, 4], [7, 6, 4]])
    geometry = RecessGeometry(np.vstack((square, overlay)), faces, opening, 0.01)
    position = {"position": [0, 0, 0], "rotation": np.eye(3)}

    assert geometry.projected_overlap(position, position) == pytest.approx((0.75, 0.0))


def test_sdk_exposes_current_score_separately_from_success_reward(episode):
    _, _, evaluate = episode
    evaluate(0.0, [True, True, False])
    results = [evaluate(0.5, [True, True, True]), evaluate(1.0, [True, True, True])]
    env = object.__new__(RBenchEnvironment)
    env.config = OmegaConf.create({"environment": {"simulation": {"physics_hz": 200}}})
    env.renderer = None
    env.steps = 0
    env.slots = [
        EnvironmentSlot(i, 0, None, None, None, Path("."), None, result=result)
        for i, result in enumerate(results)
    ]

    info = env._info()
    assert info["score"].tolist() == [60, 100]
    assert env._reward(info["success"]).tolist() == [0.0, 1.0]
    assert env._reward(info["success"]).tolist() == [0.0, 0.0]


def test_after_a_target_drops_the_other_parts_can_still_complete(episode):
    task, state, evaluate = episode
    assert evaluate(0.0, [True, False, False]).status == TaskStatus.RUNNING
    assert evaluate(0.5, [True, False, False]).status == TaskStatus.RUNNING

    state["entities"]["part0"]["position"][2] = 0.649
    assert evaluate(0.6, [False, True, True]).status == TaskStatus.RUNNING
    assert "part_0_slot_0" not in task.since
    assert evaluate(1.1, [False, True, True]).status == TaskStatus.RUNNING
    assert set(task.completed) == {"part_0_slot_0", "part_1_slot_1", "part_2_slot_2"}
    assert not task.current["part_0_slot_0"]

    state["entities"]["part0"]["position"][2] = 0.85
    assert evaluate(2.0, [True, True, True]).status == TaskStatus.RUNNING
    assert evaluate(2.495, [True, True, True]).status == TaskStatus.RUNNING
    assert evaluate(2.5, [True, True, True]).status == TaskStatus.SUCCESS


def test_configured_object_loss_still_fails_in_shared_evaluator(episode, monkeypatch):
    task, state, evaluate = episode
    monkeypatch.setattr(Task, "object_loss_z_m", AssemblyTask.object_loss_z_m)
    evaluate(0.0, [True, False, False])
    assert evaluate(0.5, [True, False, False]).score == 30
    state["entities"]["part0"]["position"][2] = 0.649
    result = evaluate(0.6, [False, True, True])
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "object_lost"
    assert result.score == 0
    assert task_score(result, task.subtask_weights)["points"] == dict.fromkeys(
        task.subtask_weights, 0
    )


@pytest.mark.parametrize("name", ["distractor_l_equal", "clutter0", "carrier0"])
def test_non_targets_are_ignored_by_shared_drop_rule(episode, name, monkeypatch):
    monkeypatch.setattr(Task, "object_loss_z_m", AssemblyTask.object_loss_z_m)
    _, state, evaluate = episode
    assert evaluate(0.0, [True, True, True]).status == TaskStatus.RUNNING
    state["entities"][name]["position"][2] = 0.649
    assert evaluate(0.5, [True, True, True]).status == TaskStatus.SUCCESS


def test_configured_departure_still_fails_in_shared_evaluator(episode):
    task, state, evaluate = episode
    task.config.departure_y_m = 0.65
    state["entities"]["carrier0"]["position"][1] = 0.651
    result = evaluate(0.0, [False, True, True])
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "missed_window"
