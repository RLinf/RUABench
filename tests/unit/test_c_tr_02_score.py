from random import Random
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.c_tr_02 import SortTask, StablePlacement


@pytest.fixture
def episode():
    task = SortTask.__new__(SortTask)
    task.config = OmegaConf.create(
        {
            "required_dwell_s": 0.3,
            "source_rim_height_m": 0.102,
            "pickup_jitter_m": [0, 0],
            "timed_carton_intercept": False,
        }
    )
    task.goals = (("red", "box_a"), ("blue", "box_b"), ("red2", "box_a"), ("blue2", "box_b"))
    task.tube_ids = {"blue", "blue2"}
    task.completed = set()
    task.grasped_ids = set()
    task.carton_for = {name: "source" for name, _ in task.goals}
    task.extraction_since = {}
    task.conditions = {name: StablePlacement(name, target, 0.3) for name, target in task.goals}
    task.reset_scores()
    entities = {
        "source": {
            "position": (0, 0, 1),
            "rotation": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            "rim_height_m": 0.1,
        },
        "box_a": {"position": (-0.3, 0, 1), "half_size": (0.1, 0.1, 0.1), "floor_z": 1},
        "box_b": {"position": (0.3, 0, 1), "half_size": (0.1, 0.1, 0.1), "floor_z": 1},
    }
    for name, _ in task.goals:
        entities[name] = {
            "position": (0, 0, 1.01),
            "half_size": (0.01, 0.01, 0.01),
            "extents": (0.01, 0.01, 0.01),
            "velocity": (0, 0, 0),
            "rotation": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            "source_box_contact_n": 0.0,
            "grasped": False,
        }
    return task, {"sim_time_s": 0, "entities": entities}


def extract(task, state, name):
    item = state["entities"][name]
    item.update(
        position=(0, 0, 1.12),
        grasped=True,
        contact_force_n={"left_finger_n": 0.11, "right_finger_n": 0.11, "net_contact_n": 0.22},
    )
    task.evaluate(state)
    state["sim_time_s"] += 0.1
    result = task.evaluate(state)
    item.update(
        grasped=False,
        contact_force_n={"left_finger_n": 0, "right_finger_n": 0, "net_contact_n": 0.22},
    )
    return result


def test_distinct_extractions_are_five_then_four_per_shape(episode):
    task, state = episode
    assert task.evaluate(state).score == 0
    for name, expected in [("red2", 5), ("red", 9), ("blue2", 14), ("blue", 18)]:
        assert extract(task, state, name).score == expected
        assert extract(task, state, name).score == expected


def test_each_correct_placement_adds_eighteen_after_dwell(episode):
    task, state = episode
    for name, _ in task.goals:
        extract(task, state, name)
    assert task.evaluate(state).score == 18
    start = state["sim_time_s"]
    for i, (name, target) in enumerate(task.goals):
        obj = state["entities"][name]
        obj.update(position=(*state["entities"][target]["position"][:2], 1.01), grasped=False)
        state["sim_time_s"] = start + i
        assert task.evaluate(state).score == 18 + 18 * i
        state["sim_time_s"] = start + i + 0.299
        assert task.evaluate(state).score == 18 + 18 * i
        state["sim_time_s"] = start + i + 0.301
        result = task.evaluate(state)
        assert result.score == (100 if i == 3 else 18 + 18 * (i + 1))
    assert result.status == TaskStatus.SUCCESS
    assert result.metrics["score_native"] == 10
    assert result.metrics["score_completion_adjustment"] == 0


def test_placement_interruption_restarts_dwell_and_credit_survives_removal(episode):
    task, state = episode
    obj = state["entities"]["red"]
    obj["position"] = (-0.3, 0, 1.01)
    task.evaluate(state)
    state["sim_time_s"] = 0.2
    obj["grasped"] = True
    assert task.evaluate(state).score == 0
    obj["grasped"] = False
    state["sim_time_s"] = 0.25
    task.evaluate(state)
    state["sim_time_s"] = 0.549
    assert task.evaluate(state).score == 0
    state["sim_time_s"] = 0.551
    assert task.evaluate(state).score == 18
    obj["position"] = (0, 0, 1.01)
    assert task.evaluate(state).score == 18
    state["entities"]["blue"]["position"] = (0, 0, 0)
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.score == 18
    assert not result.metrics["current_subtask_native"]


def test_native_success_does_not_require_extraction_history(episode):
    task, state = episode
    for name, target in task.goals:
        state["entities"][name]["position"] = (*state["entities"][target]["position"][:2], 1.01)
    task.evaluate(state)
    state["sim_time_s"] = 0.301
    result = task.evaluate(state)
    assert result.score == 100
    assert not result.metrics["subtask_grasp_parcel_first"]
    assert result.metrics["score_completion_adjustment"] == 18


def test_reset_clears_grasp_and_placement_credit(episode):
    task, state = episode
    assert extract(task, state, "red").score == 5
    context = SimpleNamespace(
        entity_specs={
            name: SimpleNamespace(position=(0, 0, 1), parameters={}) for name, _ in task.goals
        },
        set_initial_pose=lambda *args: None,
        set_state_reader=lambda reader: None,
    )
    task.reset(context, Random(0))
    state["entities"]["red"]["grasped"] = False
    assert task.evaluate(state).score == 0
    assert not task.completed


@pytest.mark.parametrize("bottom", [0.099999, 0.1, 0.100001])
def test_entire_object_must_clear_source_rim(episode, bottom):
    task, state = episode
    obj = state["entities"]["red"]
    obj.update(
        position=(0, 0, 1 + bottom + 0.01),
        source_box_contact_n=0,
        contact_force_n={"left_finger_n": 0.11, "right_finger_n": 0.11},
    )
    task.evaluate(state)
    state["sim_time_s"] = 0.1
    result = task.evaluate(state)
    assert result.score == (5 if bottom > 0.1 else 0)


@pytest.mark.parametrize("force", [0, 0.019999, 0.02, 0.020001])
def test_source_contact_magnitude_limit(episode, force):
    task, state = episode
    obj = state["entities"]["red"]
    obj.update(
        position=(0, 0, 1.12),
        source_box_contact_n=force,
        contact_force_n={"left_finger_n": 0.11, "right_finger_n": 0.11},
    )
    task.evaluate(state)
    state["sim_time_s"] = 0.1
    assert task.evaluate(state).score == (5 if force <= 0.02 else 0)


@pytest.mark.parametrize("force", [0.099999, 0.1, 0.100001])
def test_each_finger_must_apply_force(episode, force):
    task, state = episode
    obj = state["entities"]["red"]
    obj.update(
        position=(0, 0, 1.12), contact_force_n={"left_finger_n": force, "right_finger_n": 0.11}
    )
    task.evaluate(state)
    state["sim_time_s"] = 0.1
    assert task.evaluate(state).score == (5 if force > 0.1 else 0)


def test_extraction_needs_continuous_dwell_and_resets_on_support(episode):
    task, state = episode
    obj = state["entities"]["red"]
    obj.update(
        position=(0, 0, 1.12), contact_force_n={"left_finger_n": 0.11, "right_finger_n": 0.11}
    )
    task.evaluate(state)
    state["sim_time_s"] = 0.095
    assert task.evaluate(state).score == 0
    obj["source_box_contact_n"] = 0.03
    task.evaluate(state)
    obj["source_box_contact_n"] = 0
    state["sim_time_s"] = 0.1
    task.evaluate(state)
    state["sim_time_s"] = 0.195
    assert task.evaluate(state).score == 0
    state["sim_time_s"] = 0.2
    assert task.evaluate(state).score == 5


def test_missing_source_contact_data_cannot_award_extraction(episode):
    task, state = episode
    obj = state["entities"]["red"]
    obj.pop("source_box_contact_n")
    obj.update(position=(0, 0, 1.12), contact_force_n={"left_finger_n": 1, "right_finger_n": 1})
    task.evaluate(state)
    state["sim_time_s"] = 1
    assert task.evaluate(state).score == 0


def test_source_contact_reader_includes_opposing_wall_and_flap_loads(episode):
    import numpy as np

    task, state = episode
    task.carton_for = {"red": "source"}
    # Normal magnitudes remain positive even for opposing normals.
    data = (
        np.array([[1.0], [1.0], [0.005]]),
        None,
        None,
        None,
        np.array([[0, 0, 2, 1]]),
        np.array([[0, 0, 0, 2]]),
    )
    sensor = SimpleNamespace(
        contact_physx_view=SimpleNamespace(get_contact_data=lambda **kwargs: data),
        _sim_physics_dt=0.005,
        num_bodies=1,
    )
    parcel = SimpleNamespace(
        contact=sensor, contact_index=0, support_filter_indices={"source": (2, 3)}
    )
    scene = SimpleNamespace(get=lambda name: parcel)
    task.read_extraction_state(scene, state["entities"], {})
    assert state["entities"]["red"]["source_box_contact_n"] == 2.005
    assert state["entities"]["source"]["rim_height_m"] == 0.102


@pytest.mark.parametrize("interruption", ["left_finger_n", "right_finger_n", "below_rim"])
def test_extraction_dwell_restarts_after_grip_or_height_interruption(episode, interruption):
    task, state = episode
    obj = state["entities"]["red"]
    obj.update(position=(0, 0, 1.12), contact_force_n={"left_finger_n": 1, "right_finger_n": 1})
    task.evaluate(state)
    state["sim_time_s"] = 0.095
    if interruption == "below_rim":
        obj["position"] = (0, 0, 1.09)
    else:
        obj["contact_force_n"][interruption] = 0.1
    assert task.evaluate(state).score == 0
    obj.update(position=(0, 0, 1.12), contact_force_n={"left_finger_n": 1, "right_finger_n": 1})
    state["sim_time_s"] = 0.1
    task.evaluate(state)
    state["sim_time_s"] = 0.195
    assert task.evaluate(state).score == 0
    state["sim_time_s"] = 0.2
    assert task.evaluate(state).score == 5


def test_extraction_geometry_uses_source_frame_and_full_rotated_object(episode):
    from math import cos, sin

    import numpy as np

    task, state = episode
    angle = 0.4
    rotation = np.array([[cos(angle), 0, sin(angle)], [0, 1, 0], [-sin(angle), 0, cos(angle)]])
    source = state["entities"]["source"]
    source.update(position=(0.2, 0.3, 1.2), rotation=rotation.tolist())
    obj = state["entities"]["red"]
    obj.update(
        half_size=(0.06, 0.01, 0.01),
        rotation=(rotation @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])).tolist(),
        contact_force_n={"left_finger_n": 1, "right_finger_n": 1},
    )
    # A long parcel rotated vertically still reaches below the rim.
    obj["position"] = (np.array(source["position"]) + rotation @ [0, 0, 0.15]).tolist()
    task.evaluate(state)
    state["sim_time_s"] = 0.1
    assert task.evaluate(state).score == 0
    obj["position"] = (np.array(source["position"]) + rotation @ [0, 0, 0.17]).tolist()
    task.evaluate(state)
    state["sim_time_s"] = 0.2
    assert task.evaluate(state).score == 5


def test_tube_axial_roll_does_not_change_extraction_height(episode):
    from math import cos, sin

    task, state = episode
    obj = state["entities"]["blue"]
    angle = 0.7
    obj.update(
        position=(0, 0, 1.126),
        half_size=(0.09, 0.025, 0.025),
        rotation=((1, 0, 0), (0, cos(angle), -sin(angle)), (0, sin(angle), cos(angle))),
        contact_force_n={"left_finger_n": 1, "right_finger_n": 1},
    )
    task.evaluate(state)
    state["sim_time_s"] = 0.1
    assert task.evaluate(state).score == 5
