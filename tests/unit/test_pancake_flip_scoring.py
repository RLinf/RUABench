from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench.env.scene.objects import _grasped
from rbench.task.base import TaskStatus
from rbench.task.tasks.pancake_flip import PancakeFlipTask

IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def square(extent):
    return [[-extent, -extent], [extent, -extent], [extent, extent], [-extent, extent]]


@pytest.fixture
def task():
    task = PancakeFlipTask.__new__(PancakeFlipTask)
    task.config = OmegaConf.create(
        {
            "cooking_mode": "single_side",
            "cooked_range": [0.55, 1.25],
            "required_dwell_s": 0.6,
            "physical_serving_geometry": {
                "food_outline": square(0.025),
                "plate_outline": square(0.10),
            },
        }
    )
    task.since = None
    task.reset_state()
    task.origins = {"spatula": (0, -0.3, 0.9)}
    task.definitions = (
        SimpleNamespace(
            entity_id="spatula",
            parameters={
                "mass_kg": 0.1,
                "initial_orientation_wxyz": (1, 0, 0, 0),
            },
        ),
    )
    return task


def frame(
    t=0.0, *, instrument=False, touched=False, served=False, docked=False, fingers=(0.0, 0.0)
):
    forces = dict(zip(("left_finger_n", "right_finger_n"), fingers))
    food = {
        "position": (0, 0, 0.90),
        "rotation": IDENTITY,
        "velocity": (0, 0, 0),
        "grasped": _grasped(forces, 0, 0),
        "grasped_source": "bilateral_contact",
        "contact_force_n": forces,
        "support_contact_n": {"spatula": 1.0 if touched else 0.0, "plate": 1.0 if served else 0.0},
    }
    spatula = {
        "position": (0, -0.3, 0.9),
        "orientation_wxyz": (1, 0, 0, 0),
        "velocity": (0, 0, 0),
        "grasped": instrument,
        "contact_force_n": {"robot_n": 1.0 if instrument else 0.0},
        "support_contact_force_w": {"tool_pad": (0, 0, 0.8 if docked else 0.0)},
    }
    return {
        "sim_time_s": t,
        "contact_pairs": [],
        "entities": {
            "pancake": food,
            "plate": {"position": (0, 0, 0.89), "rotation": IDENTITY},
            "spatula": spatula,
        },
    }


def test_legitimate_tool_scores_and_current_conditions(task):
    task.cook[0] = 0.55
    assert task.evaluate(frame(docked=True)).score == 0  # Ambient heating; initial tool at home.
    assert task.evaluate(frame(1, instrument=True, touched=True)).score == 25
    task.scooped = True
    assert task.evaluate(frame(2, instrument=True, touched=True)).score == 50
    plated = task.evaluate(frame(3, served=True))
    assert plated.score == 75 and plated.metrics["score_served"] == 25
    assert task.evaluate(frame(4, served=True, docked=True)).score == 90
    assert task.evaluate(frame(4.2, docked=True)).score == 65  # Removed from plate.
    assert task.evaluate(frame(5, served=True, docked=True)).status == TaskStatus.RUNNING
    ready = task.evaluate(frame(6, served=True, docked=True))
    assert ready.status == TaskStatus.SUCCESS and ready.score == 100
    assert ready.metrics["score_native"] == 10


def test_direct_grasp_freezes_previous_score_and_outranks_success(task):
    task.cook[0] = 0.70
    task.scooped = True
    assert task.evaluate(frame(1, instrument=True, touched=True)).score == 50
    bad = task.evaluate(frame(2, served=True, docked=True, fingers=(0.2, 1.4)))
    assert bad.status == TaskStatus.FAILURE and bad.reason == "direct_pancake_grasp"
    assert (
        bad.score == 50
        and bad.metrics["score_served"] == bad.metrics["score_utensil_returned"] == 0
    )
    assert bad.metrics["direct_grasp_first_s"] == 2 and bad.metrics["direct_grasp_right_n"] == 1.4
    assert task.evaluate(frame(4, served=True, docked=True)) == bad
    task.reset_state()
    assert task.evaluate(frame(docked=True)).score == 0
    assert not task.evaluate(frame(docked=True)).metrics["direct_grasp_seen"]


def test_grasp_on_first_step_and_same_tick_dwell_completion(task):
    at_start = task.evaluate(frame(0.0, fingers=(0.11, 0.11)))
    assert at_start.status == TaskStatus.FAILURE and at_start.score == 0
    task.reset_state()
    task.cook[0] = 0.70
    task.scooped = True
    assert task.evaluate(frame(1.0, served=True, docked=True)).score == 90
    bad = task.evaluate(frame(2.0, served=True, docked=True, fingers=(0.2, 0.2)))
    assert bad.status == TaskStatus.FAILURE and bad.score == 90 and bad.metrics["score_native"] == 0
    assert bad.metrics["subtask_native"] is False and bad.metrics["subtask_served"] is True
    assert bad.metrics["score_completion_adjustment"] == 0


@pytest.mark.parametrize("fingers", [(0.0, 0.8), (0.7, 0.0), (0.1, 0.7)])
def test_single_finger_or_threshold_does_not_disqualify_valid_tool_use(task, fingers):
    task.cook[0] = 0.6
    result = task.evaluate(frame(1, instrument=True, touched=True, fingers=fingers))
    assert result.status == TaskStatus.RUNNING and result.score == 25


@pytest.mark.parametrize("forces", [None, {}, {"left_finger_n": 0.8}])
def test_proximity_estimate_without_bilateral_measurements_cannot_disqualify(task, forces):
    state = frame(1, instrument=True, touched=True)
    food = state["entities"]["pancake"]
    food["grasped"] = _grasped(None, 0.02, 0.03)
    food["grasped_source"] = "geometry_heuristic"
    food["contact_force_n"] = forces
    task.cook[0] = 0.7
    result = task.evaluate(state)
    assert result.status == TaskStatus.RUNNING and result.score == 25
    assert not result.metrics["direct_grasp_seen"]


def test_overcooked_steak_loses_doneness_credit(task):
    task.scooped = True
    task.cook[0] = 1.26
    result = task.evaluate(frame(instrument=True))
    assert result.reason == "steak_overcooked"
    assert result.metrics["score_cooked"] == 0 and result.score == 25
