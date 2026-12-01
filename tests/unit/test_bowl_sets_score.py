from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench.env.world import IsaacWorld
from rbench.evaluation.native import task_score
from rbench.runtime.environment import RBenchEnvironment
from rbench.task.base import TaskStatus
from rbench.task.registry import task_config_path
from rbench.task.shared.scoring import task_score_weights
from rbench.task.tasks.bowl_sets import BowlSetsTask
from scripts.reports.task_subtasks import assess


@pytest.fixture
def episode():
    task = BowlSetsTask.__new__(BowlSetsTask)
    task.config = OmegaConf.load(task_config_path(task.task_id)).parameters
    task.config.timeout_s = 10
    outline = [tuple(point) for point in task.config.tray_interior_outline_xy_m]
    task.tray_interior_edges = tuple(zip(outline, outline[1:] + outline[:1]))
    task.outcome = task.since = None
    task.parts = {}
    entities = {}
    contacts = []
    for (color, (large, small)), y in zip(task.pairs.items(), (0.33, -0.33)):
        tray = f"{color}_tray"
        for name, height in ((tray, 0.843), (large, 0.845), (small, 0.854)):
            entities[name] = {
                "position": (0.1, y, height),
                "rotation": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
                "velocity": (0, 0.012, 0),
                "angular_velocity": (0, 0, 0),
            }
        task.parts[large] = SimpleNamespace(
            prim_path=None, parameters={"mass_kg": 0.32, "half_size": (0.08, 0.08, 0.03)}
        )
        task.parts[small] = SimpleNamespace(prim_path=None, parameters={"mass_kg": 0.32})
        task.parts[tray] = SimpleNamespace(prim_path=None)
        entities[large]["support_contact_force_w"] = {tray: (0, 0, 6.26)}
        entities[small]["support_contact_force_w"] = {large: (0, 0, 3.13)}
        entities[tray]["support_contact_force_w"] = {"conveyor": (0, 0, 8.13)}
        contacts.append(
            (
                f"/World/Objects/{large}/body_000/collision_0",
                f"/World/Objects/{tray}/ContactGeometry/floor_000",
                (0.1, y, 0.8442),
                (0, 0, 1),
            )
        )
    return task, {"entities": entities, "contact_points": contacts}


@pytest.mark.parametrize(
    ("blue", "cream", "points"),
    [
        ("table", "table", 0),
        ("bottom", "table", 20),
        ("table", "bottom", 20),
        ("bottom", "bottom", 40),
        ("nested", "table", 45),
        ("nested", "bottom", 65),
        ("nested", "nested", 90),
    ],
)
def test_bowl_sets_native_score(episode, blue, cream, points):
    task, state = episode
    for color, placement in (("blue", blue), ("cream", cream)):
        large, small = task.pairs[color]
        if placement == "table":
            state["entities"][large]["support_contact_force_w"] = {"table_support": (0, 0, 6.26)}
            assert task.nested(color, state)
        elif placement == "bottom":
            state["entities"][small]["grasped"] = True
    result = task.evaluate({**state, "sim_time_s": 0})
    assert result.status == TaskStatus.RUNNING
    assert result.score == points
    expected = {
        "blue_bottom_placed": 20 if blue != "table" else 0,
        "blue_nested": 25 if blue == "nested" else 0,
        "cream_bottom_placed": 20 if cream != "table" else 0,
        "cream_nested": 25 if cream == "nested" else 0,
        "both_sets_stable": 0,
    }
    breakdown = task_score(result, task_score_weights(task))
    assert breakdown["points"] == expected
    assert breakdown["checks"] == {name: value > 0 for name, value in expected.items()}
    assert breakdown["completion_adjustment"] == 0
    for color, placement in (("blue", blue), ("cream", cream)):
        assert result.metrics[f"score_{color}_bottom_placed"] == (0 if placement == "table" else 20)
        assert result.metrics[f"score_{color}_nested"] == (25 if placement == "nested" else 0)


def test_bowl_sets_success_requires_half_second_of_shared_stability(episode):
    task, state = episode
    assert task.evaluate({**state, "sim_time_s": 0}).score == 90
    before = task.evaluate({**state, "sim_time_s": 0.495})
    assert (before.status, before.score) == (TaskStatus.RUNNING, 90)
    after = task.evaluate({**state, "sim_time_s": 0.5})
    assert (after.status, after.score) == (TaskStatus.SUCCESS, 100)
    breakdown = task_score(after, task_score_weights(task))
    expected = {
        "blue_bottom_placed": 20,
        "cream_bottom_placed": 20,
        "blue_nested": 25,
        "cream_nested": 25,
        "both_sets_stable": 10,
    }
    assert breakdown["points"] == breakdown["weights"] == expected
    assert all(breakdown["checks"].values())
    assert after.metrics["score_both_sets_stable"] == 10


def test_bowl_sets_live_snapshot_preserves_loaded_contacts(episode):
    task, state = episode
    namespace = "/World/envs/env_1"
    contacts = SimpleNamespace(
        point_pairs=(),
        loaded_point_paths=(
            namespace + "/Objects/blue_large/",
            namespace + "/Objects/cream_large/",
        ),
        points=[
            (
                namespace + bowl.removeprefix("/World"),
                namespace + tray.removeprefix("/World"),
                (x + 2, y, z),
                normal,
            )
            for bowl, tray, (x, y, z), normal in state["contact_points"]
        ],
        get_pairs=list,
    )
    world = IsaacWorld.__new__(IsaacWorld)
    world.scene = SimpleNamespace(
        rays=None,
        contact_pairs=contacts,
        get_state_pair=lambda robot, offset: ({}, state["entities"]),
    )
    world.robot = SimpleNamespace(get_state=dict)
    world.namespace = namespace
    world.profiled = False
    world.physics_dt = 0.005
    world.steps = 0
    runtime = RBenchEnvironment.__new__(RBenchEnvironment)
    runtime.expert_enabled = False
    slot = SimpleNamespace(
        world=world, task=task, offset=(2, 0, 0), start_step=0, local_contact_pairs={}
    )

    initial = runtime.snapshot_slot(slot, include_contact_history=False, evaluate=True)
    assert (initial.status, initial.score) == (TaskStatus.RUNNING, 90)

    world.steps = 100
    settled = runtime.snapshot_slot(slot, include_contact_history=False, evaluate=True)
    assert (settled.status, settled.score) == (TaskStatus.SUCCESS, 100)


def test_bowl_sets_timeout_preserves_partial_score(episode):
    task, state = episode
    state["entities"]["blue_small"]["grasped"] = True
    result = task.evaluate({**state, "sim_time_s": task.config.timeout_s})
    assert (result.status, result.reason, result.score) == (TaskStatus.FAILURE, "timeout", 65)
    breakdown = task_score(result, task_score_weights(task))
    assert breakdown["points"] == {
        "blue_bottom_placed": 20,
        "blue_nested": 0,
        "cream_bottom_placed": 20,
        "cream_nested": 25,
        "both_sets_stable": 0,
    }
    report = assess(task.task_id, task, state, result)
    assert report["subtotal_score"] == result.score
    assert {row["id"]: row["score"] for row in report["groups"]} == breakdown["points"]
    assert {row["id"]: row["passed"] for row in report["groups"]} == breakdown["checks"]
